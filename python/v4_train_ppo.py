"""
V4 B580 PPO Trainer derived from upstream `pukey-ai` V9 (`3c5293d`) on Intel Arc B580 XPU:
- Exact Rust V9 `SnapshotBank` (RecentCrisis TTL=20, 4-bucket MilestoneRewind/Survival, 256 ExploreRandom,
  9-tree CRN Twins, empirical p75+2 Dynamic Prefix with Critic bootstrap)
- Exact 4-head Inner/Outer GAE (`v_rounds` gamma=1.0, `v_round` turn-gamma=0.99 or LP-conditioned, `p_clear`, `p_nd`)
- Exact per-phase advantage standardization strictly over multi-choice steps (`legal_count > 1`)
- Exact `has_clear_signal` & `has_nd_signal` gating + round-uniform stratified MC Critic replay
- Periodic development eval (`seed=20000`) via native Rust `CpuNet` + automatic `best.pukey` sealing
"""

import argparse
import ctypes as C
import json
import math
import os
from pathlib import Path
import time

os.environ.setdefault("MKL_THREADING_LAYER", "SEQUENTIAL")
from device_utils import setup_runtime_dlls, resolve_device, is_accel, sync_device, empty_cache, supports_bf16
setup_runtime_dlls()

import numpy as np
import torch
import torch.nn.functional as F

from v4_cpu import CpuNet
from v4_curriculum import add_options, from_counts, from_counts_safe
from v4_model import (
    NUM_ACTIONS,
    OBS_DIM,
    STUDENT_256,
    TEACHER_512,
    PolicyValueNet,
    hl_gauss_targets,
)

ROOT = Path(__file__).resolve().parent
DLL_PATH = Path(os.environ.get("PUKEY_BRIDGE_DLL", str(ROOT.parent / "rust" / "bridge" / "target" / "release" / "v4_bridge.dll")))
TARGET_KL = 0.02
EVAL_SEED = 20_000


def load_v9_bridge():
    lib = C.CDLL(str(DLL_PATH))
    lib.v4_blas_backend.argtypes = [C.c_char_p, C.c_size_t]
    lib.v4_blas_backend.restype = C.c_size_t
    lib.v4_v9_new.argtypes = [C.c_size_t, C.c_size_t, C.c_float, C.c_uint64, C.c_uint8]
    lib.v4_v9_new.restype = C.c_void_p
    lib.v4_v9_free.argtypes = [C.c_void_p]
    lib.v4_v9_begin_update.argtypes = [C.c_void_p, C.c_void_p, C.c_void_p, C.c_void_p]
    lib.v4_v9_step.argtypes = [
        C.c_void_p, C.c_size_t, C.c_void_p, C.c_void_p,
        C.c_void_p, C.c_void_p, C.c_void_p, C.c_void_p,
        C.c_void_p, C.c_void_p, C.c_void_p, C.c_void_p,
    ]
    lib.v4_v9_step.restype = C.c_size_t
    lib.v4_v9_set_trunc_bootstrap.argtypes = [
        C.c_void_p, C.c_size_t, C.c_void_p, C.c_void_p, C.c_void_p, C.c_void_p,
    ]
    lib.v4_v9_finish_rollout.argtypes = [
        C.c_void_p, C.c_void_p, C.c_void_p, C.c_void_p, C.c_void_p,
        C.c_void_p, C.c_void_p, C.c_void_p,
    ]
    lib.v4_ppo_config.argtypes = [C.c_void_p,C.c_uint8,C.c_void_p,C.c_void_p]
    lib.v4_ppo_config.restype = None
    lib.v4_v9_sample_mc.argtypes = [
        C.c_void_p, C.c_size_t,
        C.c_void_p, C.c_void_p,
        C.c_void_p, C.c_void_p, C.c_void_p, C.c_void_p,
        C.c_void_p, C.c_void_p,
    ]
    lib.v4_v9_save_bank.argtypes = [C.c_void_p, C.c_char_p]
    lib.v4_v9_save_bank.restype = C.c_int
    lib.v4_eval_cpu.argtypes = [
        C.c_char_p, C.c_uint64, C.c_size_t, C.c_uint8, C.c_uint32, C.c_void_p,
    ]
    lib.v4_eval_cpu.restype = C.c_int
    lib.v4_eval_pool_new.argtypes = [
        C.c_size_t, C.c_uint64, C.c_void_p, C.c_void_p, C.c_void_p,
    ]
    lib.v4_eval_pool_new.restype = C.c_void_p
    lib.v4_eval_pool_step.argtypes = [
        C.c_void_p, C.c_void_p, C.c_void_p, C.c_void_p,
    ]
    lib.v4_eval_pool_step.restype = C.c_size_t
    lib.v4_eval_pool_stats.argtypes = [C.c_void_p, C.c_void_p]
    lib.v4_eval_pool_free.argtypes = [C.c_void_p]
    return lib


def make_adamw(module: torch.nn.Module, lr: float) -> torch.optim.AdamW:
    decay, no_decay = [], []
    for name, p in module.named_parameters():
        if not p.requires_grad:
            continue
        if p.ndim <= 1 or "ln" in name or name.endswith(".bias"):
            no_decay.append(p)
        else:
            decay.append(p)
    return torch.optim.AdamW(
        [
            {"params": decay, "weight_decay": 1e-4},
            {"params": no_decay, "weight_decay": 0.0},
        ],
        lr=lr,
        eps=1e-5,
        fused=next(module.parameters()).is_accel(device),
    )


def build_greedy_group_tables(device: torch.device):
    """Exact 36-group incidence matrices matching `pukey_engine::select_greedy_action`."""
    groups = (
        [(i, 1) for i in range(9)]
        + [(9 + fam * 3, 3) for fam in range(5)]
        + [(i, 1) for i in range(24, 44)]
        + [(44, 3), (47, 1)]
    )
    mat = torch.zeros((len(groups), NUM_ACTIONS), dtype=torch.float32)
    for g, (s, l) in enumerate(groups):
        mat[g, s : s + l] = 1.0
    return mat.t().contiguous().to(device), mat.bool().to(device)


def select_greedy_action_gpu(
    lp: torch.Tensor, mask: torch.Tensor, g_mat_t: torch.Tensor, g_bool: torch.Tensor
) -> torch.Tensor:
    """Bit-faithful GPU vectorized 2-stage hierarchical greedy selection."""
    lp_f = lp.float()
    probs = lp_f.exp().masked_fill(~mask, 0.0)
    g_prob = probs @ g_mat_t
    g_legal = (mask.float() @ g_mat_t) > 0.0
    best_g = g_prob.masked_fill(~g_legal, -1.0).argmax(dim=-1)
    win_mask = g_bool[best_g] & mask
    return lp_f.masked_fill(~win_mask, float("-inf")).argmax(dim=-1)


def eval_gpu(
    lib,
    net: PolicyValueNet,
    device: torch.device,
    episodes: int,
    g_mat_t: torch.Tensor,
    g_bool: torch.Tensor,
    use_bf16: bool = False,
    seed: int = EVAL_SEED,
) -> dict:
    obs_pin = torch.empty((episodes, OBS_DIM), dtype=torch.float32, pin_memory=is_accel(device))
    mask_pin = torch.empty((episodes, NUM_ACTIONS), dtype=torch.bool, pin_memory=is_accel(device))
    act_pin = torch.empty(episodes, dtype=torch.int64, pin_memory=is_accel(device))
    obs_gpu = torch.empty((episodes, OBS_DIM), dtype=torch.float32, device=device)
    mask_gpu = torch.empty((episodes, NUM_ACTIONS), dtype=torch.bool, device=device)

    t0 = time.perf_counter()
    n_act_c = C.c_size_t(0)
    pool = lib.v4_eval_pool_new(
        episodes, seed, obs_pin.data_ptr(), mask_pin.data_ptr(), C.byref(n_act_c)
    )
    assert pool, "v4_eval_pool_new failed"
    try:
        n_act = int(n_act_c.value)
        net.eval()
        with torch.no_grad():
            while n_act > 0:
                og = obs_gpu[:n_act]
                mg = mask_gpu[:n_act]
                og.copy_(obs_pin[:n_act], non_blocking=True)
                mg.copy_(mask_pin[:n_act], non_blocking=True)
                with torch.amp.autocast(device.type, dtype=torch.bfloat16, enabled=use_bf16):
                    lp = net.actor(og, mg)
                acts = select_greedy_action_gpu(lp, mg, g_mat_t, g_bool)
                act_pin[:n_act].copy_(acts, non_blocking=False)
                n_act = int(
                    lib.v4_eval_pool_step(
                        pool, act_pin.data_ptr(), obs_pin.data_ptr(), mask_pin.data_ptr()
                    )
                )
        stats = np.zeros(6, dtype=np.float64)
        lib.v4_eval_pool_stats(pool, stats.ctypes.data)
    finally:
        lib.v4_eval_pool_free(pool)

    elapsed = time.perf_counter() - t0
    return {
        "clear_rate": float(stats[0]),
        "mean_round": float(stats[1]),
        "zero_death_rate": float(stats[2]),
        "decisions": int(stats[3]),
        "native_steps": int(stats[4]),
        "elapsed_s": float(elapsed),
    }


def eval_pukey(lib, pukey_path: Path, episodes: int, use_search: bool = False) -> dict:
    stats = np.zeros(6, dtype=np.float64)
    rc = lib.v4_eval_cpu(
        str(pukey_path).encode("utf-8"),
        EVAL_SEED,
        episodes,
        1 if use_search else 0,
        0,
        stats.ctypes.data,
    )
    assert rc == 0, f"v4_eval_cpu rc={rc}"
    return {
        "clear_rate": float(stats[0]),
        "mean_round": float(stats[1]),
        "zero_death_rate": float(stats[2]),
        "decisions": int(stats[3]),
        "native_steps": int(stats[4]),
        "elapsed_s": float(stats[5]),
    }


def is_better(cand: dict, best: dict | None) -> bool:
    if best is None:
        return True
    key_c = (round(cand["clear_rate"], 6), round(cand["zero_death_rate"], 6), cand["mean_round"])
    key_b = (round(best["clear_rate"], 6), round(best["zero_death_rate"], 6), best["mean_round"])
    return key_c > key_b


def train(args):
    lib = load_v9_bridge()
    device = resolve_device(args.device)
    mkl = args.rollout_backend == "mkl"
    stage = torch.device("cpu") if mkl else device
    frozen = None
    arch = TEACHER_512 if args.arch == "teacher" else STUDENT_256
    use_bf16 = args.bf16 and is_accel(device)
    use_actor_bf16 = args.actor_bf16 and is_accel(device)
    torch.manual_seed(args.seed)

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    log_path = out_dir / "train_log.jsonl"

    net = PolicyValueNet(arch, args.critic_mode, args.ablate_zero_v4_obs).to(device)
    if args.resume:
        ckpt = torch.load(args.resume, map_location=device, weights_only=True)
        net.load_state_dict(ckpt["state_dict"])
        print(f"Resumed weights from {args.resume}", flush=True)

    opt_a = make_adamw(net.actor, args.lr)
    opt_c = make_adamw(net.critic, args.lr)

    n = args.envs
    steps = args.rollout_steps
    batch_n = n * steps
    mb = args.minibatch_size
    mc_cap_batch = max(1, batch_n // 2)
    total_updates = max(1, math.ceil(args.steps / batch_n))
    warmup_updates = 0 if total_updates < 10 else int(min(20, max(1, round(total_updates * 0.05))))
    lr_min = args.lr * 0.05

    na, nc, nt = net.param_count()
    print(
        f"V4 PPO | arch={args.arch} ({nt:,} params) actor={'bf16' if use_actor_bf16 else 'fp32'} "
        f"critic={'bf16' if use_bf16 else 'fp32'} rollout={args.rollout_backend} eval={'xpu' if args.eval_gpu else 'cpu'} "
        f"envs={n} rollout_steps={steps} batch={batch_n} mb={mb} updates={total_updates} "
        f"lr={args.lr} wd=1e-4 ent={args.ent_start}->{args.ent_end}",
        flush=True,
    )

    eng = lib.v4_v9_new(n, steps, 0.95, args.seed + 1_000_000, args.smoke)
    weights = np.full(6, 1/6, dtype=np.float32) if args.hazard_curriculum else None
    lib.v4_ppo_config(eng, args.lp_cond_gamma, None if weights is None else weights.ctypes.data, None)

    def critic(x):
        if frozen is not None:
            return frozen(x)[1][:,:4].T
        with torch.amp.autocast(device.type, dtype=torch.bfloat16, enabled=use_bf16):
            if args.critic_mode == "v4":
                return net.critic.rows(x)[:,:4].T
            _, v, r, c, d = net.critic(x)
            return torch.stack((v,r.sigmoid(),c.sigmoid(),d.sigmoid()))

    g_mat_t, g_bool = build_greedy_group_tables(device)

    # Pre-allocated double-buffered pinned CPU staging buffers (zero Rust aliasing)
    obs_pin = torch.empty((n, OBS_DIM), dtype=torch.float32, pin_memory=is_accel(device))
    obs_pin_next = torch.empty((n, OBS_DIM), dtype=torch.float32, pin_memory=is_accel(device))
    mask_pin = torch.empty((n, NUM_ACTIONS), dtype=torch.bool, pin_memory=is_accel(device))
    ch_pin = torch.empty(n, dtype=torch.float32, pin_memory=is_accel(device))
    act_pin = torch.empty(n, dtype=torch.int64, pin_memory=is_accel(device))
    crit_pin = torch.empty((4, n), dtype=torch.float32, pin_memory=is_accel(device))
    trunc_obs_pin = torch.empty((n, OBS_DIM), dtype=torch.float32, pin_memory=is_accel(device))
    tcrit_pin = torch.empty((4, n), dtype=torch.float32, pin_memory=is_accel(device))

    adv_pin = torch.empty(batch_n, dtype=torch.float32, pin_memory=is_accel(device))
    ret_pin = torch.empty(batch_n, dtype=torch.float32, pin_memory=is_accel(device))
    stats_arr = np.zeros(12, dtype=np.float64)

    # MC Critic replay staging buffers
    rnd_obs_pin = torch.empty((mc_cap_batch, OBS_DIM), dtype=torch.float32, pin_memory=is_accel(device))
    rnd_y_pin = torch.empty(mc_cap_batch, dtype=torch.float32, pin_memory=is_accel(device))
    ep_obs_pin = torch.empty((mc_cap_batch, OBS_DIM), dtype=torch.float32, pin_memory=is_accel(device))
    ep_vr_pin = torch.empty(mc_cap_batch, dtype=torch.float32, pin_memory=is_accel(device))
    ep_clr_pin = torch.empty(mc_cap_batch, dtype=torch.float32, pin_memory=is_accel(device))
    ep_nd_pin = torch.empty(mc_cap_batch, dtype=torch.float32, pin_memory=is_accel(device))
    ep_y05_pin = torch.empty_like(ep_nd_pin)
    mc_counts = np.zeros(2, dtype=np.uintp)

    # Pre-allocated rollout tensors (pinned host staging when MKL rollout is used for async H2D)
    pin_roll = mkl and is_accel(device)
    buf_obs = torch.empty((steps, n, OBS_DIM), dtype=torch.float32, device=stage, pin_memory=pin_roll)
    buf_mask = torch.empty((steps, n, NUM_ACTIONS), dtype=torch.bool, device=stage, pin_memory=pin_roll)
    buf_ch = torch.empty((steps, n), dtype=torch.float32, device=stage, pin_memory=pin_roll)
    buf_act = torch.empty((steps, n), dtype=torch.int64, device=stage, pin_memory=pin_roll)
    buf_lp = torch.empty((steps, n), dtype=torch.float32, device=stage, pin_memory=pin_roll)

    best_eval = None
    t_start = time.perf_counter()

    try:
        for upd in range(total_updates):
            progress = upd / max(1, total_updates)
            if warmup_updates > 0 and upd < warmup_updates:
                cur_lr = lr_min + (args.lr - lr_min) * ((upd + 1) / warmup_updates)
            else:
                decay_steps = max(1, total_updates - warmup_updates)
                t_c = min(1.0, max(0.0, (upd - warmup_updates) / decay_steps))
                cur_lr = lr_min + (args.lr - lr_min) * 0.5 * (1.0 + math.cos(math.pi * t_c))
            cur_ent = args.ent_start + (args.ent_end - args.ent_start) * progress
            for opt in (opt_a, opt_c):
                for pg in opt.param_groups:
                    pg["lr"] = cur_lr

            # 1. Rollout phase
            t_r0 = time.perf_counter()
            net.eval()
            if mkl:
                # Refresh only between updates. Keep all per-step staging and sampling on CPU.
                frozen = CpuNet(net.pack_pukey())
            lib.v4_v9_begin_update(eng, obs_pin.data_ptr(), mask_pin.data_ptr(), ch_pin.data_ptr())
            with torch.no_grad():
                for t in range(steps):
                    buf_obs[t].copy_(obs_pin, non_blocking=True)
                    buf_mask[t].copy_(mask_pin, non_blocking=True)
                    buf_ch[t].copy_(ch_pin, non_blocking=True)
                    og = buf_obs[t]
                    mg = buf_mask[t]
                    if mkl:
                        lp, rows = frozen(og, mg)
                        crit_stacked = rows[:, :4].T
                    else:
                        with torch.amp.autocast(device.type, dtype=torch.bfloat16, enabled=use_actor_bf16):
                            lp = net.actor(og, mg)
                        lp = lp.float()
                        crit_stacked = critic(og)
                    probs = lp.exp()
                    acts = torch.multinomial(probs, 1).squeeze(1)
                    chosen_lp = lp.gather(1, acts.unsqueeze(1)).squeeze(1)
                    buf_act[t].copy_(acts)
                    buf_lp[t].copy_(chosen_lp)
                    act_pin.copy_(acts, non_blocking=True)
                    crit_pin.copy_(crit_stacked, non_blocking=False)

                    n_trunc = lib.v4_v9_step(
                        eng, t, obs_pin.data_ptr(), act_pin.data_ptr(),
                        crit_pin[0].data_ptr(), crit_pin[1].data_ptr(),
                        crit_pin[2].data_ptr(), crit_pin[3].data_ptr(),
                        obs_pin_next.data_ptr(), mask_pin.data_ptr(), ch_pin.data_ptr(),
                        trunc_obs_pin.data_ptr(),
                    )
                    obs_pin, obs_pin_next = obs_pin_next, obs_pin
                    if n_trunc > 0:
                        tg = trunc_obs_pin[:n_trunc].to(stage, non_blocking=True)
                        tc_view = tcrit_pin.view(-1)[:4*n_trunc].view(4,n_trunc)
                        tc_view.copy_(critic(tg))
                        lib.v4_v9_set_trunc_bootstrap(
                            eng, t, tc_view[0].data_ptr(), tc_view[1].data_ptr(),
                            tc_view[2].data_ptr(), tc_view[3].data_ptr(),
                        )

                # Bootstrap value at end of rollout
                crit_pin.copy_(critic(obs_pin.to(stage)))
                if frozen is not None:
                    frozen.close()
                    frozen = None

            lib.v4_v9_finish_rollout(
                eng, crit_pin[0].data_ptr(), crit_pin[1].data_ptr(),
                crit_pin[2].data_ptr(), crit_pin[3].data_ptr(),
                adv_pin.data_ptr(), ret_pin.data_ptr(), stats_arr.ctypes.data,
            )
            lib.v4_v9_sample_mc(
                eng, mc_cap_batch,
                rnd_obs_pin.data_ptr(), rnd_y_pin.data_ptr(),
                ep_obs_pin.data_ptr(), ep_vr_pin.data_ptr(), ep_clr_pin.data_ptr(), ep_nd_pin.data_ptr(), ep_y05_pin.data_ptr(),
                mc_counts.ctypes.data,
            )
            n_rnd, n_ep = int(mc_counts[0]), int(mc_counts[1])
            if args.hazard_curriculum and (upd+1) % 100 == 0:
                counts = np.zeros(7, dtype=np.uint64)
                lib.v4_ppo_config(eng,args.lp_cond_gamma,None,counts.ctypes.data)
                if counts[0]:
                    weights = from_counts_safe(counts, prev_weights=weights) if args.damped_curriculum else from_counts(counts)
                    lib.v4_ppo_config(eng,args.lp_cond_gamma,weights.ctypes.data,None)
                    print("fresh hazard", counts.tolist(), weights.tolist(), flush=True)
            roll_s = time.perf_counter() - t_r0

            # 2. PPO Update phase (exact upstream losses & KL gate)
            t_u0 = time.perf_counter()
            flat_obs = buf_obs.to(device, non_blocking=pin_roll).view(batch_n, OBS_DIM)
            flat_mask = buf_mask.to(device, non_blocking=pin_roll).view(batch_n, NUM_ACTIONS)
            flat_ch = buf_ch.to(device, non_blocking=pin_roll).view(batch_n)
            flat_act = buf_act.to(device, non_blocking=pin_roll).view(batch_n)
            flat_old_lp = buf_lp.to(device, non_blocking=pin_roll).view(batch_n)
            adv_t = adv_pin.to(device, non_blocking=True)
            ret_t = ret_pin.to(device, non_blocking=True)
            tgt_probs = hl_gauss_targets(ret_t, net.critic.bin_edges) if args.critic_mode == "stock" else None

            rnd_obs_g = rnd_obs_pin[:n_rnd].to(device, non_blocking=True) if n_rnd > 0 else None
            rnd_y_g = rnd_y_pin[:n_rnd].to(device, non_blocking=True) if n_rnd > 0 else None
            if n_ep > 0:
                ep_obs_g = ep_obs_pin[:n_ep].to(device, non_blocking=True)
                ep_vr_probs_g = None
                ep_clr_g = ep_clr_pin[:n_ep].to(device, non_blocking=True)
                ep_y05_g = ep_y05_pin[:n_ep].to(device, non_blocking=True)
                ep_ret_g = ep_vr_pin[:n_ep].to(device, non_blocking=True)
                if args.critic_mode == "stock":
                    ep_vr_probs_g = hl_gauss_targets(ep_ret_g, net.critic.bin_edges)
                ep_nd_g = ep_nd_pin[:n_ep].to(device, non_blocking=True)
            else:
                ep_obs_g = ep_vr_probs_g = ep_clr_g = ep_nd_g = None

            net.train()
            actor_stopped = False
            pg_acc = torch.zeros((), dtype=torch.float32, device=device)
            vf_acc = torch.zeros((), dtype=torch.float32, device=device)
            rnd_acc = torch.zeros((), dtype=torch.float32, device=device)
            clr_acc = torch.zeros((), dtype=torch.float32, device=device)
            nd_acc = torch.zeros((), dtype=torch.float32, device=device)
            ent_acc = torch.zeros((), dtype=torch.float32, device=device)
            kl_acc = torch.zeros((), dtype=torch.float32, device=device)
            a_cnt = c_cnt = r_cnt = e_cnt = 0
            n_mb = batch_n // mb

            for _ep in range(args.epochs):
                perm = torch.randperm(batch_n, device=device)
                ep_kl_acc = torch.zeros((), dtype=torch.float32, device=device)
                ep_kl_n = 0
                for k in range(n_mb):
                    idx = perm[k * mb : (k + 1) * mb]
                    b_obs = flat_obs[idx]
                    b_mask = flat_mask[idx]
                    b_ch = flat_ch[idx]
                    b_ch_sum = b_ch.sum().clamp_min(1.0)

                    if not actor_stopped:
                        opt_a.zero_grad(set_to_none=True)
                        with torch.amp.autocast(device.type, dtype=torch.bfloat16, enabled=use_actor_bf16):
                            lp_new = net.actor(b_obs, b_mask)
                        lp_new_f = lp_new.float()
                        new_lp = lp_new_f.gather(1, flat_act[idx].unsqueeze(1)).squeeze(1)
                        log_r = new_lp - flat_old_lp[idx]
                        ratio = log_r.exp()
                        approx_kl = (((ratio - 1.0) - log_r) * b_ch).sum() / b_ch_sum
                        s1 = ratio * adv_t[idx]
                        s2 = ratio.clamp(0.8, 1.2) * adv_t[idx]
                        p_loss = -(torch.minimum(s1, s2) * b_ch).sum() / b_ch_sum
                        ent = -((lp_new_f.exp() * lp_new_f.masked_fill(~b_mask, 0.0)).sum(-1) * b_ch).sum() / b_ch_sum
                        a_loss = p_loss - cur_ent * ent
                        a_loss.backward()
                        torch.nn.utils.clip_grad_norm_(net.actor.parameters(), 0.5, error_if_nonfinite=args.smoke)
                        opt_a.step()

                        kl_d = approx_kl.detach()
                        ep_kl_acc.add_(kl_d)
                        ep_kl_n += 1
                        kl_acc.add_(kl_d)
                        pg_acc.add_(p_loss.detach())
                        ent_acc.add_(ent.detach())
                        a_cnt += 1

                    # Fused Critic update (TD + round MC + episode stratified MC)
                    opt_c.zero_grad(set_to_none=True)
                    parts = [b_obs]
                    r_lo = (k * n_rnd) // n_mb
                    r_hi = ((k + 1) * n_rnd) // n_mb
                    e_lo = (k * n_ep) // n_mb
                    e_hi = ((k + 1) * n_ep) // n_mb
                    sl_r = r_hi - r_lo
                    sl_e = e_hi - e_lo
                    if sl_r > 0:
                        parts.append(rnd_obs_g[r_lo:r_hi])
                    if sl_e > 0:
                        parts.append(ep_obs_g[e_lo:e_hi])
                    cat_obs = parts[0] if len(parts) == 1 else torch.cat(parts, dim=0)

                    if args.critic_mode == "v4":
                        with torch.amp.autocast(device.type, dtype=torch.bfloat16, enabled=use_bf16):
                            all_vl, all_z, all_heads = net.critic.raw(cat_obs)
                        # Single-pass fused Hybrid V4 Critic (exact Stock 0.5*TD + 0.5*MC HL-Gauss + V4 twin heads & END05).
                        td_w = 0.5 if sl_e > 0 else 1.0
                        td_loss, _ = net.critic.loss_from_raw(
                            all_vl[:mb], all_z[:, :mb], all_heads[:, :mb], b_obs,
                            ret=ret_t[idx], td_weight=td_w, add_prior=True,
                        )
                        c_loss = td_loss
                        off = mb
                        if sl_r > 0:
                            r_loss, _ = net.critic.loss_from_raw(
                                all_vl[off : off + sl_r], all_z[:, off : off + sl_r], all_heads[:, off : off + sl_r],
                                rnd_obs_g[r_lo:r_hi], yr=rnd_y_g[r_lo:r_hi], add_prior=False,
                            )
                            c_loss = c_loss + r_loss
                            rnd_acc.add_(r_loss.detach())
                            r_cnt += 1
                            off += sl_r
                        if sl_e > 0:
                            sl = slice(e_lo, e_hi)
                            mc, (_, _, cl, nd) = net.critic.loss_from_raw(
                                all_vl[off : off + sl_e], all_z[:, off : off + sl_e], all_heads[:, off : off + sl_e],
                                ep_obs_g[sl], ret=ep_ret_g[sl], yc=ep_clr_g[sl], ynd=ep_nd_g[sl], y05=ep_y05_g[sl],
                                mc_v_weight=0.5, add_prior=False,
                            )
                            c_loss = c_loss + mc
                            clr_acc.add_(cl.detach())
                            nd_acc.add_(nd.detach())
                            e_cnt += 1
                    else:
                        with torch.amp.autocast(device.type, dtype=torch.bfloat16, enabled=use_bf16):
                            all_vl, all_rl, all_cl, all_nl = net.critic.forward_logits(cat_obs)
                        td_vlp = F.log_softmax(all_vl[:mb], dim=-1)
                        td_loss = -(tgt_probs[idx] * td_vlp).sum(-1).mean()
                        c_loss = (0.5 if sl_e > 0 else 1.0) * td_loss
                        off = mb
                        if sl_r > 0:
                            r_loss = F.binary_cross_entropy_with_logits(all_rl[off : off + sl_r], rnd_y_g[r_lo:r_hi])
                            c_loss = c_loss + r_loss
                            rnd_acc.add_(r_loss.detach())
                            r_cnt += 1
                            off += sl_r
                        if sl_e > 0:
                            mc_vlp = F.log_softmax(all_vl[off : off + sl_e], dim=-1)
                            mc_v_loss = -(ep_vr_probs_g[e_lo:e_hi] * mc_vlp).sum(-1).mean()
                            cl_loss = F.binary_cross_entropy_with_logits(all_cl[off : off + sl_e], ep_clr_g[e_lo:e_hi])
                            nd_loss = F.binary_cross_entropy_with_logits(all_nl[off : off + sl_e], ep_nd_g[e_lo:e_hi])
                            c_loss = c_loss + 0.5 * mc_v_loss + cl_loss + nd_loss
                            clr_acc.add_(cl_loss.detach())
                            nd_acc.add_(nd_loss.detach())
                            e_cnt += 1

                    c_loss.backward()
                    torch.nn.utils.clip_grad_norm_(net.critic.parameters(), 0.5, error_if_nonfinite=args.smoke)
                    opt_c.step()
                    vf_acc.add_(td_loss.detach())
                    c_cnt += 1

                if not actor_stopped and ep_kl_n > 0 and (float(ep_kl_acc.item()) / ep_kl_n) > 1.5 * TARGET_KL:
                    actor_stopped = True

            steps_done = (upd + 1) * batch_n

            if args.smoke:
                with torch.no_grad():
                    bad = None
                    if args.critic_mode == "v4":
                        from v4_model import remaining
                        v, _, c, d, _, _ = net.critic.rows(flat_obs).T
                        rem = remaining(flat_obs)
                        bad = int((~((0<=d)&(d<=c)&(c<=1)&(rem*c<=v)&(v<=rem-1+c))).sum())
                        assert bad == 0
                    assert a_cnt and c_cnt and all(torch.isfinite(p).all() for p in net.parameters())
                    net.export_pukey(out_dir / "latest.pukey")
                    torch.save({"state_dict":net.state_dict()},out_dir/"latest.pt")
                    with CpuNet(out_dir/"latest.pukey") as check:
                        assert torch.isfinite(check(flat_obs)[1]).all()
                    print(f"smoke update={upd+1} gradients=finite polytope_violations={bad} MC={n_ep} WT2=PASS",flush=True)
                continue
            if (upd + 1) % args.eval_every == 0 or (upd + 1) == total_updates:
                sync_device(device)
                upd_s = time.perf_counter() - t_u0
                pg_v, vf_v, rnd_v, clr_v, nd_v, ent_v, kl_v = (
                    torch.stack((pg_acc, vf_acc, rnd_acc, clr_acc, nd_acc, ent_acc, kl_acc))
                    .cpu()
                    .tolist()
                )
                latest_pukey = out_dir / "latest.pukey"
                if args.eval_gpu:
                    ev = eval_gpu(
                        lib, net, device, args.eval_episodes, g_mat_t, g_bool, use_bf16=args.eval_bf16
                    )
                else:
                    net.export_pukey(latest_pukey)
                    ev = eval_pukey(lib, latest_pukey, args.eval_episodes, use_search=False)
                is_best = is_better(ev, best_eval)
                torch.save({"state_dict": net.state_dict(), "update": upd + 1, "steps": steps_done, "eval": ev}, out_dir / "latest.pt")
                if is_best:
                    best_eval = ev
                    net.export_pukey(out_dir / "best.pukey")
                    torch.save({"state_dict": net.state_dict(), "update": upd + 1, "steps": steps_done, "eval": ev}, out_dir / "best.pt")
                    (out_dir / "best_metrics.json").write_text(json.dumps(ev, indent=2), encoding="utf-8")
                    lib.v4_v9_save_bank(eng, str(out_dir / "snapshot_bank.jsonl").encode("utf-8"))
                elapsed = time.perf_counter() - t_start
                sps = steps_done / max(elapsed, 1e-6)
                rec = {
                    "update": upd + 1,
                    "steps": steps_done,
                    "elapsed_s": round(elapsed, 1),
                    "sps": round(sps, 1),
                    "lr": round(cur_lr, 7),
                    "ent_c": round(cur_ent, 5),
                    "clear_pct": round(ev["clear_rate"] * 100, 2),
                    "zd_pct": round(ev["zero_death_rate"] * 100, 2),
                    "mean_round": round(ev["mean_round"], 2),
                    "eval_s": round(ev["elapsed_s"], 2),
                    "best": is_best,
                    "gates": [int(stats_arr[1]), int(stats_arr[2])],
                    "bank": [int(stats_arr[3]), int(stats_arr[4]), int(stats_arr[5])],
                    "cliff": int(stats_arr[6]),
                    "pg": round(pg_v / max(a_cnt, 1), 4),
                    "vf": round(vf_v / max(c_cnt, 1), 4),
                    "rnd": round(rnd_v / max(r_cnt, 1), 4),
                    "clr": round(clr_v / max(e_cnt, 1), 4),
                    "nd": round(nd_v / max(e_cnt, 1), 4),
                    "kl": round(kl_v / max(a_cnt, 1), 5),
                    "ent": round(ent_v / max(a_cnt, 1), 4),
                    "roll_s": round(roll_s, 2),
                    "upd_s": round(upd_s, 2),
                }
                with open(log_path, "a", encoding="utf-8") as f:
                    f.write(json.dumps(rec) + "\n")
                star = " *BEST*" if is_best else ""
                print(
                    f"[u={upd+1:4d}/{total_updates} {steps_done/1e6:5.2f}M {sps:7.0f}s/s] "
                    f"eval({args.eval_episodes}): clr={rec['clear_pct']:5.2f}% zd={rec['zd_pct']:5.2f}% "
                    f"R={rec['mean_round']:5.2f} ({rec['eval_s']:.1f}s) | "
                    f"g={rec['gates']} cliff={rec['cliff']:2d} bank={rec['bank']} | "
                    f"vf={rec['vf']:.3f} rnd={rec['rnd']:.3f} clr={rec['clr']:.3f} kl={rec['kl']:.4f} ent={rec['ent']:.3f}{star}",
                    flush=True,
                )
            elif (upd + 1) % 25 == 0:
                elapsed = time.perf_counter() - t_start
                sps = steps_done / max(elapsed, 1e-6)
                print(
                    f"  .. u={upd+1:4d}/{total_updates} {steps_done/1e6:5.2f}M {sps:7.0f}s/s "
                    f"roll={roll_s:.2f}s g=[{int(stats_arr[1])},{int(stats_arr[2])}] "
                    f"cliff={int(stats_arr[6]):2d} bank=[{int(stats_arr[3])},{int(stats_arr[4])},{int(stats_arr[5])}] "
                    f"fresh_R={stats_arr[10]:.1f} fresh_clr={stats_arr[11]*100:.1f}%",
                    flush=True,
                )

        if args.smoke:
            return
        # Save final bank + run MKL Expectimax Search verification on best.pukey
        lib.v4_v9_save_bank(eng, str(out_dir / "snapshot_bank.jsonl").encode("utf-8"))
        best_pukey = out_dir / "best.pukey"
        if best_pukey.exists() and args.search_eval_episodes > 0:
            print(f"\nRunning MKL Expectimax Search on best.pukey ({args.search_eval_episodes} unseen episodes)...", flush=True)
            sev = eval_pukey(lib, best_pukey, args.search_eval_episodes, use_search=True)
            (out_dir / "best_search_metrics.json").write_text(json.dumps(sev, indent=2), encoding="utf-8")
            print(
                f"SEARCH({args.search_eval_episodes}): clr={sev['clear_rate']*100:.2f}% "
                f"zd={sev['zero_death_rate']*100:.2f}% mean_R={sev['mean_round']:.2f} "
                f"({sev['decisions']/max(sev['elapsed_s'],1e-6):.1f} dec/s, {sev['elapsed_s']:.1f}s)",
                flush=True,
            )
    finally:
        if frozen is not None:
            frozen.close()
        lib.v4_v9_free(eng)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--arch", choices=["student", "teacher"], default="student")
    p.add_argument("--bf16", action="store_true")
    p.add_argument("--actor-bf16", action="store_true", help="Plan 2 accel: run actor forward/backward in BF16 autocast with FP32 PPO loss")
    p.add_argument("--eval-bf16", action="store_true", help="Plan 1 accel: run --eval-gpu actor forward in BF16 autocast")
    p.add_argument("--fast-xpu", action="store_true", help="Apply Plan 1+2 lossless B580 XPU acceleration preset (1024x128, mb=8192, xpu rollout, eval-gpu, bf16+actor-bf16)")
    p.add_argument("--steps", type=int, default=35_000_000)
    p.add_argument("--envs", type=int, default=None)
    p.add_argument("--rollout-steps", type=int, default=None)
    p.add_argument("--minibatch-size", type=int, default=None)
    p.add_argument("--epochs", type=int, default=3)
    p.add_argument("--lr", type=float, default=3e-4)
    p.add_argument("--ent-start", type=float, default=0.03)
    p.add_argument("--ent-end", type=float, default=0.01)
    p.add_argument("--eval-every", type=int, default=None)
    p.add_argument("--eval-episodes", type=int, default=256)
    p.add_argument("--eval-gpu", action="store_true")
    p.add_argument("--search-eval-episodes", type=int, default=64)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--resume", type=str, default=None)
    p.add_argument("--out-dir", type=str, default=str(ROOT / "runs" / "ppo_student_35m"))
    add_options(p)
    p.add_argument("--device", default="auto")
    p.add_argument("--rollout-backend", choices=["xpu", "mkl"], default=None)
    args = p.parse_args()
    if args.fast_xpu and not args.smoke:
        args.bf16 = True
        if args.rollout_backend is None:
            args.rollout_backend = "xpu"
        if args.envs is None:
            args.envs = 1024
        if args.rollout_steps is None:
            args.rollout_steps = 128
        if args.minibatch_size is None:
            args.minibatch_size = 8192
        if args.eval_every is None:
            args.eval_every = 100
    else:
        if args.rollout_backend is None:
            args.rollout_backend = "xpu"
        if args.envs is None:
            args.envs = 256
        if args.rollout_steps is None:
            args.rollout_steps = 256
        if args.minibatch_size is None:
            args.minibatch_size = 4096
        if args.eval_every is None:
            args.eval_every = 50
    if args.smoke:
        args.device = "cpu"
        args.arch = "student"
        args.rollout_backend = "mkl"
        args.envs, args.rollout_steps, args.steps = 4, 32, 256
        args.minibatch_size, args.epochs = 128, 1
        args.out_dir = ROOT/".tmp"/"ppo_smoke"
        torch.set_num_threads(1)
    if args.envs*args.rollout_steps % args.minibatch_size:
        p.error("minibatch-size must divide rollout size")
    train(args)


if __name__ == "__main__":
    main()
