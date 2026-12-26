"""
Stage-2 AlphaZero Policy+Value Iteration (PVI) Trainer for Intel Arc B580 XPU.
V4 extensions to upstream `pukey-ai` V9 `distill.rs` (`3c5293d`, MIT OR Apache-2.0):
  1. 20-thread batched MKL policy rollout (80% clean + 20% Uniform Exploring Starts + 1/4 SnapshotBank/CRN)
  2. Round-balanced + bust-boosted 2-epoch BF16 Critic refit BEFORE search
  3. Parallel MKL Belief Expectimax Search (Anchor + Cliff + Harvested DAgger with 0.99 conf gate)
  4. Decayed DAgger pool (0.70) + Stratified 3-pool FP32 Actor distillation (45% DAgger / 45% RU Anchor / 10% RU Shop)
  5. Fixed development validation (seed=9200000) + Track-B Cliff rescue benchmark + best `.pukey` sealing
"""

import argparse
import ctypes as C
import gc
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

from v4_curriculum import add_options, from_counts, from_counts_safe, late_band_retention_ok, promotion, calibrate_hybrid
from v4_autopsy import run_autopsy, run_autopsy_gpu, run_autopsy_policy_gpu_loaded
from v4_model import (
    NUM_ACTIONS,
    OBS_DIM,
    STUDENT_256,
    TEACHER_512,
    PolicyValueNet,
    hl_gauss_targets,
)

ROOT = Path(__file__).resolve().parent
PVI_DLL = Path(os.environ.get("PUKEY_PVI_DLL", str(ROOT.parent / "rust" / "pvi_bridge" / "target" / "release" / "v4_pvi_bridge.dll")))
DISTILL_VAL_SEED = 9_200_000


def load_pvi_bridge():
    lib = C.CDLL(str(PVI_DLL))
    lib.pvi_engine_new.argtypes = [C.c_char_p, C.c_uint64, C.c_uint8]
    lib.v4_pvi_config.argtypes = [C.c_void_p, C.c_uint8, C.c_void_p, C.c_uint8, C.c_float, C.c_float, C.c_float, C.c_uint8]
    lib.v4_pvi_config.restype = None
    lib.v4_pairs.argtypes = [C.c_char_p, C.c_size_t, C.c_uint64, C.c_uint8, C.c_void_p]
    lib.v4_pairs.restype = C.c_int
    lib.v4_promotion.argtypes = [C.c_double]*4
    lib.v4_promotion.restype = C.c_int
    lib.pvi_engine_new.restype = C.c_void_p
    lib.pvi_engine_free.argtypes = [C.c_void_p]
    lib.pvi_engine_save_bank.argtypes = [C.c_void_p, C.c_char_p]
    lib.pvi_engine_save_bank.restype = C.c_int

    lib.pvi_collect_and_build_mc.argtypes = [
        C.c_void_p, C.c_char_p, C.c_size_t, C.c_uint64, C.c_void_p,
    ]
    lib.pvi_collect_and_build_mc.restype = C.c_int
    lib.pvi_collect_gpu_start.argtypes = [
        C.c_void_p, C.c_char_p, C.c_size_t, C.c_uint64,
        C.c_size_t, C.c_size_t, C.c_size_t, C.c_size_t,
    ]
    lib.pvi_collect_gpu_start.restype = C.c_void_p
    lib.pvi_collect_gpu_poll.argtypes = [C.c_void_p, C.c_void_p, C.c_void_p, C.c_size_t, C.c_uint64]
    lib.pvi_collect_gpu_poll.restype = C.c_size_t
    lib.pvi_collect_gpu_complete.argtypes = [C.c_void_p, C.c_void_p, C.c_size_t]
    lib.pvi_collect_gpu_finish.argtypes = [C.c_void_p, C.c_void_p]
    lib.pvi_collect_gpu_finish.restype = C.c_int
    lib.pvi_copy_mc.restype = None
    lib.pvi_copy_mc.argtypes = [C.c_void_p]*8

    lib.pvi_run_search.argtypes = [
        C.c_void_p, C.c_char_p, C.c_size_t, C.c_uint64, C.c_void_p,
    ]
    lib.pvi_run_search.restype = C.c_int
    lib.pvi_search_gpu_start.argtypes = [
        C.c_void_p, C.c_char_p, C.c_size_t, C.c_uint64,
        C.c_size_t, C.c_size_t, C.c_size_t, C.c_size_t,
    ]
    lib.pvi_search_gpu_start.restype = C.c_void_p
    lib.pvi_search_gpu_poll.argtypes = [C.c_void_p, C.c_void_p, C.c_size_t, C.c_uint64]
    lib.pvi_search_gpu_poll.restype = C.c_size_t
    lib.pvi_search_gpu_complete.argtypes = [C.c_void_p, C.c_void_p, C.c_size_t]
    lib.pvi_search_gpu_finish.argtypes = [C.c_void_p, C.c_void_p]
    lib.pvi_search_gpu_finish.restype = C.c_int
    lib.pvi_search_ensemble_gpu_start.argtypes = [
        C.c_void_p, C.c_char_p, C.c_size_t, C.c_uint64,
        C.c_uint8, C.c_size_t, C.c_float, C.c_float, C.c_float,
        C.c_size_t, C.c_size_t, C.c_size_t,
    ]
    lib.pvi_search_ensemble_gpu_start.restype = C.c_void_p
    lib.pvi_search_ensemble_gpu_poll.argtypes = [C.c_void_p, C.c_void_p, C.c_size_t, C.c_uint64]
    lib.pvi_search_ensemble_gpu_poll.restype = C.c_size_t
    lib.pvi_search_ensemble_gpu_complete.argtypes = [C.c_void_p, C.c_void_p, C.c_size_t]
    lib.pvi_search_ensemble_gpu_finish.argtypes = [C.c_void_p, C.c_void_p]
    lib.pvi_search_ensemble_gpu_finish.restype = C.c_int
    lib.pvi_copy_actor_data.restype = None
    lib.pvi_copy_actor_data.argtypes = [C.c_void_p]*8

    lib.pvi_eval_cpu.argtypes = [C.c_char_p, C.c_uint64, C.c_size_t, C.c_uint8, C.c_void_p]
    lib.pvi_eval_cpu.restype = C.c_int
    lib.pvi_build_cliff_bench.argtypes = [C.c_char_p, C.c_size_t, C.c_uint64, C.c_char_p]
    lib.pvi_build_cliff_bench.restype = C.c_int
    lib.pvi_eval_cliff.argtypes = [C.c_char_p, C.c_char_p, C.c_void_p]
    lib.pvi_eval_cliff.restype = C.c_int
    lib.pvi_autopsy_policy_gpu_start.argtypes = [
        C.c_char_p, C.c_uint64, C.c_size_t,
        C.c_size_t, C.c_size_t, C.c_size_t, C.c_size_t,
    ]
    lib.pvi_autopsy_policy_gpu_start.restype = C.c_void_p
    lib.pvi_autopsy_policy_gpu_poll.argtypes = [C.c_void_p, C.c_void_p, C.c_void_p, C.c_size_t, C.c_uint64]
    lib.pvi_autopsy_policy_gpu_poll.restype = C.c_size_t
    lib.pvi_autopsy_policy_gpu_complete.argtypes = [C.c_void_p, C.c_void_p, C.c_size_t]
    lib.pvi_autopsy_policy_gpu_finish.argtypes = [C.c_void_p, C.c_void_p]
    lib.pvi_autopsy_policy_gpu_finish.restype = C.c_int
    lib.pvi_eval_cliff_gpu_start.argtypes = [
        C.c_char_p, C.c_char_p,
        C.c_size_t, C.c_size_t, C.c_size_t, C.c_size_t,
    ]
    lib.pvi_eval_cliff_gpu_start.restype = C.c_void_p
    lib.pvi_eval_cliff_gpu_poll.argtypes = [C.c_void_p, C.c_void_p, C.c_void_p, C.c_size_t, C.c_uint64]
    lib.pvi_eval_cliff_gpu_poll.restype = C.c_size_t
    lib.pvi_eval_cliff_gpu_complete.argtypes = [C.c_void_p, C.c_void_p, C.c_size_t]
    lib.pvi_eval_cliff_gpu_finish.argtypes = [C.c_void_p, C.c_void_p]
    lib.pvi_eval_cliff_gpu_finish.restype = C.c_int
    lib.pvi_collect_student_states.argtypes = [
        C.c_char_p, C.c_char_p, C.c_size_t, C.c_uint64, C.c_size_t,
        C.c_void_p, C.c_void_p, C.c_void_p, C.c_void_p, C.c_void_p,
    ]
    lib.pvi_collect_student_states.restype = C.c_ssize_t
    return lib


def make_adamw(module: torch.nn.Module, lr: float, device: torch.device) -> torch.optim.AdamW:
    decay, no_decay = [], []
    for name, p in module.named_parameters():
        if not p.requires_grad:
            continue
        if p.ndim <= 1 or "ln" in name or name.endswith(".bias"):
            no_decay.append(p)
        else:
            decay.append(p)
    kw = {"fused": True} if is_accel(device) else {}
    return torch.optim.AdamW(
        [
            {"params": decay, "weight_decay": 1e-4},
            {"params": no_decay, "weight_decay": 0.0},
        ],
        lr=lr,
        eps=1e-5,
        **kw,
    )


def run_search_gpu_pumped(
    lib, eng, pukey_path: Path, net: PolicyValueNet, device: torch.device,
    critic_mode: str, use_bf16: bool, anchor_eps: int, iter_seed: int,
    target_batch: int = 1024, max_batch: int = 4096, min_gpu_batch: int = 8,
    n_workers: int = 32, timeout_us: int = 1500,
) -> np.ndarray:
    """KataGo-style Python-GPU-Pump + Rust Multi-Worker Dynamic Micro-Batcher."""
    obs_pin = torch.empty((max_batch, OBS_DIM), dtype=torch.float32, pin_memory=True)
    rows_pin = torch.empty((max_batch, 6), dtype=torch.float32, pin_memory=True)
    obs_gpu = torch.empty((max_batch, OBS_DIM), dtype=torch.float32, device=device)

    job = lib.pvi_search_gpu_start(
        eng, str(pukey_path).encode("utf-8"), anchor_eps, iter_seed,
        target_batch, max_batch, min_gpu_batch, n_workers,
    )
    assert job, "pvi_search_gpu_start failed"
    s_stats = np.zeros(12, dtype=np.float64)
    net.critic.eval()
    # Always run GPU search leaf evaluation in FP32 (`max_abs_diff < 3e-6` vs CPU MKL; BF16 drifts up to 6% on p_clear!)
    try:
        with torch.no_grad():
            while True:
                n = int(lib.pvi_search_gpu_poll(job, obs_pin.data_ptr(), max_batch, timeout_us))
                if n == 0:
                    break
                og = obs_gpu[:n]
                og.copy_(obs_pin[:n], non_blocking=True)
                if critic_mode == "v4":
                    out_rows = net.critic.rows(og).float()
                else:
                    _, v, r, c, d = net.critic(og)
                    z = torch.zeros_like(v)
                    out_rows = torch.stack((v, r.sigmoid(), c.sigmoid(), d.sigmoid(), z, z), dim=-1).float()
                rows_pin[:n].copy_(out_rows, non_blocking=False)
                lib.pvi_search_gpu_complete(job, rows_pin.data_ptr(), n)
    finally:
        rc = lib.pvi_search_gpu_finish(job, s_stats.ctypes.data)
    assert rc == 0, f"pvi_search_gpu_finish rc={rc}"
    return s_stats


def _eval_critic_rows_fp32(critic, critic_mode: str, og: torch.Tensor) -> torch.Tensor:
    if critic_mode == "v4":
        return critic.rows(og).float()
    _, v, r, c, d = critic(og)
    z = torch.zeros_like(v)
    return torch.stack((v, r.sigmoid(), c.sigmoid(), d.sigmoid(), z, z), dim=-1).float()


def _parse_teacher_critic_spec(spec: str) -> tuple[str, str, Path]:
    parts = spec.split(":", 2)
    if len(parts) != 3 or parts[0] not in ("student", "teacher") or parts[1] not in ("stock", "v4"):
        raise ValueError(f"Invalid --teacher-critic spec '{spec}', expected arch:critic_mode:pt_path")
    return parts[0], parts[1], Path(parts[2])


def run_search_ensemble_gpu_pumped(
    lib, eng, pukey_path: Path, net: PolicyValueNet, critic_mode: str,
    frozen_critics: list[tuple[torch.nn.Module, str]], device: torch.device,
    anchor_eps: int, iter_seed: int,
    deep_flags: int = 1, lam_lp0: float = 0.8, lam_lp1: float = 0.5, lam_lp2: float = 0.0,
    target_batch: int = 1024, max_batch: int = 4096, n_workers: int = 32, timeout_us: int = 1500,
) -> np.ndarray:
    """V4.3/V4.5 Heterogeneous K-Critic Ensemble Search Oracle (CUDA/XPU/CPU)."""
    k = 1 + len(frozen_critics)
    assert k >= 2
    obs_pin = torch.empty((max_batch, OBS_DIM), dtype=torch.float32, pin_memory=True)
    rows_pin = torch.empty((max_batch, k, 6), dtype=torch.float32, pin_memory=True)
    obs_gpu = torch.empty((max_batch, OBS_DIM), dtype=torch.float32, device=device)

    job = lib.pvi_search_ensemble_gpu_start(
        eng, str(pukey_path).encode("utf-8"), anchor_eps, iter_seed,
        int(deep_flags), k, lam_lp0, lam_lp1, lam_lp2,
        target_batch, max_batch, n_workers,
    )
    assert job, "pvi_search_ensemble_gpu_start failed"
    s_stats = np.zeros(12, dtype=np.float64)
    net.critic.eval()
    all_critics = [(net.critic, critic_mode), *frozen_critics]
    try:
        with torch.no_grad():
            while True:
                n = int(lib.pvi_search_ensemble_gpu_poll(job, obs_pin.data_ptr(), max_batch, timeout_us))
                if n == 0:
                    break
                og = obs_gpu[:n]
                og.copy_(obs_pin[:n], non_blocking=True)
                stacked = torch.stack([_eval_critic_rows_fp32(c, cm, og) for c, cm in all_critics], dim=1)
                rows_pin[:n].copy_(stacked, non_blocking=False)
                lib.pvi_search_ensemble_gpu_complete(job, rows_pin.data_ptr(), n)
    finally:
        rc = lib.pvi_search_ensemble_gpu_finish(job, s_stats.ctypes.data)
    assert rc == 0, f"pvi_search_ensemble_gpu_finish rc={rc}"
    return s_stats


def run_collect_gpu_pumped(
    lib, eng, pukey_path: Path, net: PolicyValueNet, device: torch.device,
    pol_eps: int, iter_seed: int,
    target_batch: int = 1024, max_batch: int = 2048, min_gpu_batch: int = 4,
    n_workers: int = 32, timeout_us: int = 500,
) -> np.ndarray:
    """Lossless FP32 B580 XPU Dynamic Micro-Batcher for Fresh + Bank policy collection."""
    obs_pin = torch.empty((max_batch, OBS_DIM), dtype=torch.float32, pin_memory=True)
    mask_pin = torch.empty((max_batch, NUM_ACTIONS), dtype=torch.uint8, pin_memory=True)
    lp_pin = torch.empty((max_batch, NUM_ACTIONS), dtype=torch.float32, pin_memory=True)
    obs_gpu = torch.empty((max_batch, OBS_DIM), dtype=torch.float32, device=device)
    mask_gpu = torch.empty((max_batch, NUM_ACTIONS), dtype=torch.uint8, device=device)

    job = lib.pvi_collect_gpu_start(
        eng, str(pukey_path).encode("utf-8"), pol_eps, iter_seed,
        target_batch, max_batch, min_gpu_batch, n_workers,
    )
    assert job, "pvi_collect_gpu_start failed"
    mc_stats = np.zeros(25, dtype=np.float64)
    was_training = net.actor.training
    net.actor.eval()
    try:
        with torch.no_grad():
            while True:
                n = int(lib.pvi_collect_gpu_poll(job, obs_pin.data_ptr(), mask_pin.data_ptr(), max_batch, timeout_us))
                if n == 0:
                    break
                og = obs_gpu[:n]
                mg = mask_gpu[:n]
                og.copy_(obs_pin[:n], non_blocking=True)
                mg.copy_(mask_pin[:n], non_blocking=True)
                lp_out = net.actor(og, mg.bool()).float()
                lp_pin[:n].copy_(lp_out, non_blocking=False)
                lib.pvi_collect_gpu_complete(job, lp_pin.data_ptr(), n)
    finally:
        if was_training:
            net.actor.train()
        rc = lib.pvi_collect_gpu_finish(job, mc_stats.ctypes.data)
    assert rc == 0, f"pvi_collect_gpu_finish rc={rc}"
    return mc_stats


def eval_cliff_gpu_pumped(
    lib, pukey_path: Path, cliff_path: Path | None, net: PolicyValueNet, device: torch.device,
    target_batch: int = 1024, max_batch: int = 2048, min_gpu_batch: int = 4,
    n_workers: int = 32, timeout_us: int = 500,
) -> dict | None:
    if cliff_path is None or not cliff_path.exists():
        return None
    obs_pin = torch.empty((max_batch, OBS_DIM), dtype=torch.float32, pin_memory=True)
    mask_pin = torch.empty((max_batch, NUM_ACTIONS), dtype=torch.uint8, pin_memory=True)
    lp_pin = torch.empty((max_batch, NUM_ACTIONS), dtype=torch.float32, pin_memory=True)
    obs_gpu = torch.empty((max_batch, OBS_DIM), dtype=torch.float32, device=device)
    mask_gpu = torch.empty((max_batch, NUM_ACTIONS), dtype=torch.uint8, device=device)

    job = lib.pvi_eval_cliff_gpu_start(
        str(pukey_path).encode("utf-8"), str(cliff_path).encode("utf-8"),
        target_batch, max_batch, min_gpu_batch, n_workers,
    )
    if not job:
        return None
    st = np.zeros(4, dtype=np.float64)
    was_training = net.actor.training
    net.actor.eval()
    try:
        with torch.no_grad():
            while True:
                n = int(lib.pvi_eval_cliff_gpu_poll(job, obs_pin.data_ptr(), mask_pin.data_ptr(), max_batch, timeout_us))
                if n == 0:
                    break
                og = obs_gpu[:n]
                mg = mask_gpu[:n]
                og.copy_(obs_pin[:n], non_blocking=True)
                mg.copy_(mask_pin[:n], non_blocking=True)
                lp_out = net.actor(og, mg.bool()).float()
                lp_pin[:n].copy_(lp_out, non_blocking=False)
                lib.pvi_eval_cliff_gpu_complete(job, lp_pin.data_ptr(), n)
    finally:
        if was_training:
            net.actor.train()
        rc = lib.pvi_eval_cliff_gpu_finish(job, st.ctypes.data)
    if rc != 0:
        return None
    return {
        "rescue_clear": float(st[0]),
        "clean_rescue": float(st[1]),
        "count": int(st[2]),
        "elapsed_s": float(st[3]),
    }


def eval_pukey_pvi(lib, pukey_path: Path, episodes: int, seed: int = DISTILL_VAL_SEED, use_search: bool = False) -> dict:
    st = np.zeros(8, dtype=np.float64)
    rc = lib.pvi_eval_cpu(str(pukey_path).encode("utf-8"), seed, episodes, 1 if use_search else 0, st.ctypes.data)
    assert rc == 0, f"pvi_eval_cpu rc={rc}"
    return {
        "clear_rate": float(st[0]),
        "mean_round": float(st[1]),
        "zero_death_rate": float(st[2]),
        "mean_lp": float(st[3]),
        "turns_per_round": float(st[4]),
        "decisions": int(st[5]),
        "native_steps": int(st[6]),
        "elapsed_s": float(st[7]),
    }


def eval_cliff(lib, pukey_path: Path, cliff_path: Path | None) -> dict | None:
    if cliff_path is None or not cliff_path.exists():
        return None
    st = np.zeros(4, dtype=np.float64)
    rc = lib.pvi_eval_cliff(str(pukey_path).encode("utf-8"), str(cliff_path).encode("utf-8"), st.ctypes.data)
    if rc != 0:
        return None
    return {
        "rescue_clear": float(st[0]),
        "clean_rescue": float(st[1]),
        "count": int(st[2]),
        "elapsed_s": float(st[3]),
    }


def is_better(cand: dict, best: dict | None) -> bool:
    if best is None:
        return True
    kc = (round(cand["clear_rate"], 6), round(cand["zero_death_rate"], 6), cand["mean_round"])
    kb = (round(best["clear_rate"], 6), round(best["zero_death_rate"], 6), best["mean_round"])
    return kc > kb


def build_round_stratified_perm(indices: np.ndarray, rounds: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    """Exact upstream round-uniform stratified index permutation across active rounds 1..=99."""
    if len(indices) == 0:
        return np.empty(0, dtype=np.int64)
    buckets = []
    for r in range(100):
        m = rounds == r
        if np.any(m):
            b = indices[m].copy()
            rng.shuffle(b)
            buckets.append(b)
    if not buckets:
        return indices.copy()
    max_len = max(len(b) for b in buckets)
    target = min(max_len, int(np.median([len(b) for b in buckets]) * 4 + 1))
    out = []
    for b in buckets:
        reps = target // len(b)
        rem = target % len(b)
        for _ in range(reps):
            out.append(b)
        if rem > 0:
            out.append(b[:rem])
    perm = np.concatenate(out)
    rng.shuffle(perm)
    return perm


def cyclic_take(arr: np.ndarray, cursor: int, count: int) -> tuple[np.ndarray, int]:
    n = len(arr)
    idx = (np.arange(count, dtype=np.int64) + cursor) % n
    return arr[idx], int((cursor + count) % n)


def train_pvi(args):
    lib = load_pvi_bridge()
    device = resolve_device(args.device)
    arch = TEACHER_512 if args.arch == "teacher" else STUDENT_256
    use_bf16 = args.bf16 and is_accel(device)
    use_actor_bf16 = args.actor_bf16 and is_accel(device)
    torch.manual_seed(args.seed)
    rng = np.random.default_rng(args.seed ^ 0x9e37_79b9)

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    log_path = out_dir / "pvi_log.jsonl"
    cliff_path = Path(args.cliff_bench) if args.cliff_bench else None

    net = PolicyValueNet(arch,args.critic_mode,args.ablate_zero_v4_obs).to(device)
    if args.resume:
        ckpt = torch.load(args.resume, map_location=device, weights_only=True)
        net.load_state_dict(ckpt["state_dict"])
    print(f"V4 PVI | loaded {args.resume or 'smoke init'} arch={args.arch} device={device} critic_bf16={use_bf16}", flush=True)

    # THEORY19-T3: optional frozen Iter-0 base Actor for long-horizon (48-iter) drift bounding
    base_actor = None
    if args.kl_base_anchor > 0.0:
        import copy
        if args.kl_base_ckpt:
            tmp_base = PolicyValueNet(arch, args.critic_mode, args.ablate_zero_v4_obs).to(device)
            bckpt = torch.load(args.kl_base_ckpt, map_location=device, weights_only=True)
            tmp_base.load_state_dict(bckpt["state_dict"])
            base_actor = tmp_base.actor.eval()
            del tmp_base, bckpt
        else:
            base_actor = copy.deepcopy(net.actor).to(device).eval()
        for p_b in base_actor.parameters():
            p_b.requires_grad_(False)
        print(f"V4 PVI | THEORY19-T3 frozen base KL anchor={args.kl_base_anchor} from {args.kl_base_ckpt or args.resume}", flush=True)

    # THEORY19-T2: optional frozen heterogeneous teacher Critics for V4.3 Ensemble Search Oracle
    frozen_teacher_critics: list[tuple[torch.nn.Module, str]] = []
    for spec in (args.teacher_critic or []):
        t_arch_name, t_cmode, t_path = _parse_teacher_critic_spec(spec)
        t_arch = TEACHER_512 if t_arch_name == "teacher" else STUDENT_256
        t_net = PolicyValueNet(t_arch, t_cmode, False).to(device)
        t_ckpt = torch.load(t_path, map_location=device, weights_only=True)
        t_net.load_state_dict(t_ckpt["state_dict"])
        t_critic = t_net.critic.eval()
        for p_c in t_critic.parameters():
            p_c.requires_grad_(False)
        frozen_teacher_critics.append((t_critic, t_cmode))
        del t_net, t_ckpt
    if frozen_teacher_critics:
        print(
            f"V4 PVI | Ensemble Teacher K={1 + len(frozen_teacher_critics)} "
            f"(1 live + {len(frozen_teacher_critics)} frozen, search_mode={args.search_mode}, "
            f"lam=[{args.ens_lam_lp0}, {args.ens_lam_lp1}, {args.ens_lam_lp2}])",
            flush=True,
        )

    opt_a = make_adamw(net.actor, args.lr, device)
    opt_c = make_adamw(net.critic, args.lr, device)

    bank_in = str(args.snapshot_bank).encode("utf-8") if args.snapshot_bank else b""
    eng = lib.pvi_engine_new(bank_in, args.seed, args.smoke)
    tmp_pukey = out_dir / "_iter_model.pukey"
    best_pukey = out_dir / "best.pukey"
    best_pt = out_dir / "best.pt"
    t_start = time.perf_counter()

    use_gpu_policy = bool(args.gpu_policy) and is_accel(device)

    def validate(path):
        # A single pass supplies both the paired vectors and the aggregate metrics.
        if use_gpu_policy:
            return run_autopsy_policy_gpu_loaded(
                lib, path, net, device, args.eval_episodes, DISTILL_VAL_SEED,
                target_batch=args.gpu_batch_target, max_batch=min(args.gpu_batch_max, 2048),
                min_gpu_batch=4, n_workers=args.gpu_workers,
            )
        if args.eval_gpu and is_accel(device):
            return run_autopsy_gpu(net, device, args.eval_episodes, DISTILL_VAL_SEED, use_bf16=False, label=str(path))
        return run_autopsy(path, args.eval_episodes, DISTILL_VAL_SEED, 0)

    def run_cliff(path):
        if use_gpu_policy:
            return eval_cliff_gpu_pumped(
                lib, path, cliff_path, net, device,
                target_batch=args.gpu_batch_target, max_batch=min(args.gpu_batch_max, 2048),
                min_gpu_batch=4, n_workers=args.gpu_workers,
            )
        return eval_cliff(lib, path, cliff_path)

    def save_best(iteration, metrics, scale, b0_scale):
        # Rename individual files, then publish the metrics commit marker last.
        pending = out_dir / "_best.pt"
        torch.save(dict(state_dict=net.state_dict(), iter=iteration, eval=metrics,
                        actor=opt_a.state_dict(), critic=opt_c.state_dict(),
                        c_cal=scale, b0_cal=b0_scale), pending)
        pending_wt = out_dir / "_best.pukey"
        net.export_pukey(pending_wt)
        pending_wt.replace(best_pukey)
        pending.replace(best_pt)
        marker = out_dir / "_best.json"
        marker.write_text(json.dumps(dict(metrics, iteration=iteration, c_cal=scale, b0_cal=b0_scale)), encoding="utf-8")
        marker.replace(out_dir/"best_metrics.json")

    def calibration(path, iteration, previous_c, previous_b0):
        if args.search_mode not in ("v4", "v43", "v44", "v45") or args.critic_mode == "stock":
            return previous_c, previous_b0, 0, None
        pairs = np.empty((args.calibration_pairs, 4), dtype=np.float32)
        rc = lib.v4_pairs(os.fsencode(path), len(pairs), 0x4000000000000000 + args.seed*1000000 +
                          iteration*10000, args.lp_cond_gamma, pairs.ctypes.data)
        if rc:
            raise RuntimeError(f"calibration failed {rc}")
        return calibrate_hybrid(pairs, previous_c, previous_b0)

    try:
        if best_pt.exists() and not args.smoke:
            raise FileExistsError("choose a fresh output directory to preserve the champion")
        c_cal = args.c_cal
        b0_cal = args.b0_cal
        net.export_pukey(tmp_pukey)
        base_ev = validate(tmp_pukey)
        base_cf = run_cliff(tmp_pukey)
        if args.promotion_fsm and not args.smoke and (not base_cf or base_cf["count"] != 512):
            raise ValueError("FSM requires fixed 512 cliff snapshots")
        best_cf = base_cf
        save_best(0, base_ev, c_cal, b0_cal)
        weights = np.full(6, 1/6, dtype=np.float32) if args.hazard_curriculum else None
        lr_factor = 1.0
        best_ev = base_ev
        ema_sd = (
            {k: v.detach().clone() for k, v in net.state_dict().items()}
            if args.ema_decay > 0.0
            else None
        )

        def update_ema():
            if ema_sd is None:
                return
            d = args.ema_decay
            with torch.no_grad():
                for k, v in net.state_dict().items():
                    if v.is_floating_point():
                        ema_sd[k].mul_(d).add_(v.detach(), alpha=1.0 - d)
                    else:
                        ema_sd[k].copy_(v)

        cf_str = f" cliff={base_cf['rescue_clear']*100:.1f}%({base_cf['clean_rescue']*100:.1f}%cln)" if base_cf else ""
        print(
            f"[iter= 0/{args.iters}] baseline eval({args.eval_episodes}): "
            f"clr={base_ev['clear_rate']*100:5.2f}% zd={base_ev['zero_death_rate']*100:5.2f}% "
            f"R={base_ev['mean_round']:5.2f} lp={base_ev['mean_lp']:.2f} t/R={base_ev['turns_per_round']:.2f} "
            f"({base_ev['elapsed_s']:.1f}s){cf_str}",
            flush=True,
        )

        total_epochs = max(1, args.iters * args.epochs)
        global_epoch = 0

        for it in range(args.iters):
            iter_seed = args.seed + it * 100_000
            search_code = 2 if args.search_mode in ("v43", "v44", "v45") else (1 if args.search_mode == "v4" else 0)
            lib.v4_pvi_config(eng, args.lp_cond_gamma, None if weights is None else weights.ctypes.data,
                              search_code, c_cal, b0_cal, args.r_min, args.hindsight_replay)
            net.export_pukey(tmp_pukey)

            # 1. Policy collection + round-balanced unique MC schedule
            if use_gpu_policy:
                mc_stats = run_collect_gpu_pumped(
                    lib, eng, tmp_pukey, net, device, args.policy_episodes, iter_seed,
                    target_batch=args.gpu_batch_target, max_batch=min(args.gpu_batch_max, 2048),
                    min_gpu_batch=4, n_workers=args.gpu_workers,
                )
            else:
                mc_stats = np.zeros(25, dtype=np.float64)
                rc = lib.pvi_collect_and_build_mc(
                    eng, str(tmp_pukey).encode("utf-8"), args.policy_episodes, iter_seed, mc_stats.ctypes.data
                )
                assert rc == 0, f"pvi_collect_and_build_mc rc={rc}"
            n_u = int(mc_stats[0])
            l0, l1 = int(mc_stats[1]), int(mc_stats[2])
            cliff_r = int(mc_stats[3])
            pol_clr, pol_nd, dt_pol = float(mc_stats[4]), float(mc_stats[5]), float(mc_stats[11])

            # 2. Critic Refit BEFORE Search (exact 2 epochs, BF16 Critic, round-balanced MC)
            t_ref0 = time.perf_counter()
            vf_v = rb_v = cb_v = nd_v = 0.0
            if n_u > 0 and (l0 + l1) > 0:
                mc_obs = np.empty((n_u, OBS_DIM), dtype=np.float32)
                mc_ret = np.empty(n_u, dtype=np.float32)
                mc_yr = np.empty(n_u, dtype=np.float32)
                mc_yc = np.empty(n_u, dtype=np.float32)
                mc_ynd = np.empty(n_u, dtype=np.float32)
                mc_y05 = np.empty_like(mc_ynd)
                mc_sched = np.empty(l0 + l1, dtype=np.int64)
                lib.pvi_copy_mc(
                    eng, mc_obs.ctypes.data, mc_ret.ctypes.data, mc_yr.ctypes.data,
                    mc_yc.ctypes.data, mc_ynd.ctypes.data, mc_y05.ctypes.data, mc_sched.ctypes.data,
                )
                # Stream minibatches from CPU -> XPU to avoid multi-GB Windows WDDM virtual commit spikes.
                obs_cpu = torch.from_numpy(mc_obs)
                ret_cpu = torch.from_numpy(mc_ret)
                yr_cpu = torch.from_numpy(mc_yr)
                yc_cpu = torch.from_numpy(mc_yc)
                ynd_cpu = torch.from_numpy(mc_ynd)
                y05_cpu = torch.from_numpy(mc_y05)

                c_prog = it / max(1, args.iters)
                c_cos = 0.5 * (1.0 + math.cos(math.pi * min(1.0, max(0.0, c_prog))))
                lr_scale = math.sqrt(2.0) if args.critic_batch_size >= 4096 else 1.0
                c_lr = (args.lr * 0.1 + (args.lr - args.lr * 0.1) * c_cos) * lr_scale
                for pg in opt_c.param_groups:
                    pg["lr"] = c_lr

                net.critic.train()
                vf_acc = torch.zeros((), device=device)
                rb_acc = torch.zeros((), device=device)
                cb_acc = torch.zeros((), device=device)
                nd_acc = torch.zeros((), device=device)
                c_steps = 0
                cmb = min(args.critic_batch_size, n_u)
                for s_lo, s_hi in ((0, l0), (l0, l0 + l1)):
                    ep_idx = torch.from_numpy(mc_sched[s_lo:s_hi])
                    for pos in range(0, len(ep_idx), cmb):
                        idx = ep_idx[pos : pos + cmb]
                        b_obs = obs_cpu[idx].to(device)
                        b_ret = ret_cpu[idx].to(device)
                        b_yr = yr_cpu[idx].to(device)
                        b_yc = yc_cpu[idx].to(device)
                        b_ynd = ynd_cpu[idx].to(device)
                        opt_c.zero_grad(set_to_none=True)
                        if args.critic_mode == "v4":
                            b_y05 = y05_cpu[idx].to(device)
                            with torch.amp.autocast(device.type,dtype=torch.bfloat16,enabled=use_bf16):
                                loss, (v_loss,r_loss,cl_loss,nd_loss) = net.critic.loss(
                                    b_obs, b_ret, b_yr, b_yc, b_ynd, b_y05)
                        else:
                            with torch.amp.autocast(device.type, dtype=torch.bfloat16, enabled=use_bf16):
                                vl, rl, cl, nl = net.critic.forward_logits(b_obs)
                            tp = hl_gauss_targets(b_ret, net.critic.bin_edges)
                            v_loss = -(tp * F.log_softmax(vl, dim=-1)).sum(-1).mean()
                            r_loss = F.binary_cross_entropy_with_logits(rl, b_yr)
                            cl_loss = F.binary_cross_entropy_with_logits(cl, b_yc)
                            nd_loss = F.binary_cross_entropy_with_logits(nl, b_ynd)
                            loss = v_loss + r_loss + cl_loss + nd_loss
                        loss.backward()
                        torch.nn.utils.clip_grad_norm_(net.critic.parameters(), 0.5, error_if_nonfinite=args.smoke)
                        opt_c.step()
                        update_ema()
                        vf_acc.add_(v_loss.detach())
                        rb_acc.add_(r_loss.detach())
                        cb_acc.add_(cl_loss.detach())
                        nd_acc.add_(nd_loss.detach())
                        c_steps += 1
                sync_device(device)
                vf_v, rb_v, cb_v, nd_v = [x / max(c_steps, 1) for x in torch.stack((vf_acc, rb_acc, cb_acc, nd_acc)).cpu().tolist()]
                del obs_cpu, ret_cpu, yr_cpu, yc_cpu, ynd_cpu, y05_cpu, mc_obs, mc_ret, mc_yr, mc_yc, mc_ynd, mc_y05, mc_sched
                gc.collect()
                empty_cache(device)
            dt_ref = time.perf_counter() - t_ref0

            # Export refitted Critic before search
            net.export_pukey(tmp_pukey)

            # 3. Parallel Belief Expectimax Search Oracle (CPU, B580 XPU, or V4.3 K-Critic Ensemble)
            if frozen_teacher_critics and args.gpu_search and is_accel(device):
                d_flags = 93 if args.search_mode == "v45" else (29 if args.search_mode == "v44" else (1 if args.search_mode == "v43" else 0))
                s_stats = run_search_ensemble_gpu_pumped(
                    lib, eng, tmp_pukey, net, args.critic_mode, frozen_teacher_critics, device,
                    args.anchor_episodes, iter_seed,
                    deep_flags=d_flags,
                    lam_lp0=args.ens_lam_lp0, lam_lp1=args.ens_lam_lp1, lam_lp2=args.ens_lam_lp2,
                    target_batch=args.gpu_batch_target, max_batch=args.gpu_batch_max,
                    n_workers=args.gpu_workers,
                )
            elif args.gpu_search and is_accel(device):
                s_stats = run_search_gpu_pumped(
                    lib, eng, tmp_pukey, net, device, args.critic_mode, use_bf16,
                    args.anchor_episodes, iter_seed,
                    target_batch=args.gpu_batch_target, max_batch=args.gpu_batch_max,
                    min_gpu_batch=args.gpu_min_batch, n_workers=args.gpu_workers,
                )
            else:
                s_stats = np.zeros(10, dtype=np.float64)
                rc = lib.pvi_run_search(
                    eng, str(tmp_pukey).encode("utf-8"), args.anchor_episodes, iter_seed, s_stats.ctypes.data
                )
                assert rc == 0, f"pvi_run_search rc={rc}"
            n_dag, n_anc, dag_new = int(s_stats[0]), int(s_stats[1]), int(s_stats[2])
            srch_clr, srch_nd, cliff_clr = float(s_stats[3]), float(s_stats[4]), float(s_stats[5])
            dag_dis, cache_hit, skips, dt_srch = float(s_stats[6]), float(s_stats[7]), int(s_stats[8]), float(s_stats[9])

            # 4. Stratified 3-Pool FP32 Actor Distillation (45% DAgger / 45% RU Anchor / 10% RU Shop)
            t_act0 = time.perf_counter()
            ce_v = ent_v = 0.0
            tot_a = n_dag + n_anc
            if tot_a > 0:
                a_obs = np.empty((tot_a, OBS_DIM), dtype=np.float32)
                a_mask = np.empty((tot_a, NUM_ACTIONS), dtype=np.uint8)
                a_pi = np.empty((tot_a, NUM_ACTIONS), dtype=np.float32)
                a_snr = np.empty(tot_a, dtype=np.float32)
                a_pw = np.empty(tot_a, dtype=np.float32)
                a_rnd = np.empty(tot_a, dtype=np.uint8)
                a_shp = np.empty(tot_a, dtype=np.uint8)
                lib.pvi_copy_actor_data(
                    eng, a_obs.ctypes.data, a_mask.ctypes.data, a_pi.ctypes.data,
                    a_pw.ctypes.data, a_snr.ctypes.data, a_rnd.ctypes.data, a_shp.ctypes.data,
                )
                obs_g = torch.from_numpy(a_obs).to(device)
                mask_g = torch.from_numpy(a_mask.astype(bool)).to(device)
                pi_g = torch.from_numpy(a_pi).to(device)
                if not np.isfinite(a_snr).all() or (a_snr < .1).any() or (a_snr > 3).any():
                    raise RuntimeError("invalid SNR weights")
                if args.snr_gate:
                    a_pw *= a_snr
                # THEORY19-T3: gated mild power-sharpening strictly on high-SNR search targets (gamma in [1.0, 1.25])
                if args.target_sharpen > 1.0:
                    hi_snr = torch.from_numpy((a_snr >= 1.5).astype(bool)).to(device)
                    if hi_snr.any():
                        p_hi = pi_g[hi_snr].clamp_min(1e-12).pow(args.target_sharpen)
                        p_hi = p_hi.masked_fill(~mask_g[hi_snr], 0.0)
                        p_hi = p_hi / p_hi.sum(dim=-1, keepdim=True).clamp_min(1e-12)
                        pi_g[hi_snr] = p_hi
                pw_g = torch.from_numpy(a_pw).to(device)
                del a_obs, a_mask, a_pi, a_pw
                # V4.2 + THEORY19-T3: KL Trust-Region (prev Actor + optional frozen Base Champion Actor)
                prev_lp_g = base_lp_g = kl_w_g = None
                if args.kl_anchor > 0.0 or base_actor is not None:
                    net.actor.eval()
                    chunks_p = []
                    chunks_b = []
                    with torch.no_grad():
                        for pos in range(0, tot_a, max(256, args.batch_size)):
                            bo = obs_g[pos:pos+max(256, args.batch_size)]
                            bm_c = mask_g[pos:pos+max(256, args.batch_size)]
                            if args.kl_anchor > 0.0:
                                chunks_p.append(net.actor(bo, bm_c))
                            if base_actor is not None:
                                chunks_b.append(base_actor(bo, bm_c))
                    if chunks_p:
                        prev_lp_g = torch.cat(chunks_p, dim=0)
                    if chunks_b:
                        base_lp_g = torch.cat(chunks_b, dim=0)
                    kl_w_g = torch.from_numpy(np.where(a_rnd >= 15, 2.0, 1.0).astype(np.float32)).to(device)

                idx_all = np.arange(tot_a, dtype=np.int64)
                is_dag_arr = idx_all < n_dag
                is_shp_arr = a_shp != 0
                dag_c_idx = idx_all[is_dag_arr & (~is_shp_arr)]
                anc_c_idx = idx_all[(~is_dag_arr) & (~is_shp_arr)]
                shp_idx = idx_all[is_shp_arr]

                mb = max(2, args.batch_size)
                steps_per_ep = max(1, math.ceil(tot_a / mb))
                has_d, has_ac, has_s = len(dag_c_idx) > 0, len(anc_c_idx) > 0, len(shp_idx) > 0
                if has_d and has_ac and has_s:
                    s_take = min(max(1, mb * 10 // 100), mb - 2)
                    d_take = min(max(1, mb * 45 // 100), mb - s_take - 1)
                    ac_take = mb - d_take - s_take
                elif has_d and has_ac:
                    d_take = max(1, mb // 2); ac_take = max(1, mb - d_take); s_take = 0
                elif has_d and has_s:
                    d_take = max(1, mb // 2); s_take = max(1, mb - d_take); ac_take = 0
                elif has_ac and has_s:
                    s_take = min(max(1, mb * 15 // 100), mb - 1); ac_take = mb - s_take; d_take = 0
                else:
                    d_take = min(mb, len(dag_c_idx)) if has_d else 0
                    ac_take = min(mb, len(anc_c_idx)) if has_ac else 0
                    s_take = min(mb, len(shp_idx)) if has_s else 0

                net.actor.train()
                for _ep in range(args.epochs):
                    prog = global_epoch / total_epochs
                    cos = 0.5 * (1.0 + math.cos(math.pi * min(1.0, max(0.0, prog))))
                    cur_lr = lr_factor * (args.lr * 0.1 + (args.lr - args.lr * 0.1) * cos)
                    global_epoch += 1
                    for pg in opt_a.param_groups:
                        pg["lr"] = cur_lr

                    d_perm = rng.permutation(dag_c_idx) if d_take > 0 else np.empty(0, dtype=np.int64)
                    ac_perm = build_round_stratified_perm(anc_c_idx, a_rnd[anc_c_idx], rng) if ac_take > 0 else np.empty(0, dtype=np.int64)
                    s_perm = build_round_stratified_perm(shp_idx, a_rnd[shp_idx], rng) if s_take > 0 else np.empty(0, dtype=np.int64)
                    dc = acc = sc = 0
                    batches_idx = []
                    for _ in range(steps_per_ep):
                        parts = []
                        if d_take > 0:
                            tk, dc = cyclic_take(d_perm, dc, d_take); parts.append(tk)
                        if ac_take > 0:
                            tk, acc = cyclic_take(ac_perm, acc, ac_take); parts.append(tk)
                        if s_take > 0:
                            tk, sc = cyclic_take(s_perm, sc, s_take); parts.append(tk)
                        batches_idx.append(np.concatenate(parts))
                    ep_idx_t = torch.from_numpy(np.concatenate(batches_idx)).to(device)
                    step_len = d_take + ac_take + s_take

                    ce_acc = torch.zeros((), device=device)
                    ent_acc = torch.zeros((), device=device)
                    for st_i in range(steps_per_ep):
                        idx = ep_idx_t[st_i * step_len : (st_i + 1) * step_len]
                        bm = mask_g[idx]
                        opt_a.zero_grad(set_to_none=True)
                        with torch.amp.autocast(device.type, dtype=torch.bfloat16, enabled=use_actor_bf16):
                            lp = net.actor(obs_g[idx], bm)
                        lp_f = lp.float()
                        ce_elem = -(pi_g[idx] * lp_f).masked_fill(~bm, 0.0).sum(-1)
                        bw = pw_g[idx]
                        ce_loss = (ce_elem * bw).sum() / bw.sum().clamp_min(1e-6)
                        if prev_lp_g is not None:
                            plp = prev_lp_g[idx]
                            pp = plp.exp().masked_fill(~bm, 0.0)
                            kl_elem = (pp * (plp - lp_f)).masked_fill(~bm, 0.0).sum(-1)
                            kw = kl_w_g[idx]
                            ce_loss = ce_loss + args.kl_anchor * ((kl_elem * kw).sum() / kw.sum().clamp_min(1e-6))
                        if base_lp_g is not None:
                            blp = base_lp_g[idx]
                            bp = blp.exp().masked_fill(~bm, 0.0)
                            bkl_elem = (bp * (blp - lp_f)).masked_fill(~bm, 0.0).sum(-1)
                            kw = kl_w_g[idx]
                            ce_loss = ce_loss + args.kl_base_anchor * ((bkl_elem * kw).sum() / kw.sum().clamp_min(1e-6))
                        ent = -(lp_f.exp() * lp_f).masked_fill(~bm, 0.0).sum(-1).mean()
                        ce_loss.backward()
                        torch.nn.utils.clip_grad_norm_(net.actor.parameters(), 0.5, error_if_nonfinite=args.smoke)
                        opt_a.step()
                        update_ema()
                        ce_acc.add_(ce_loss.detach())
                        ent_acc.add_(ent.detach())
                    sync_device(device)
                    ce_v, ent_v = [x / steps_per_ep for x in torch.stack((ce_acc, ent_acc)).cpu().tolist()]
                del obs_g, mask_g, pi_g, pw_g, prev_lp_g, base_lp_g, kl_w_g
                gc.collect()
                empty_cache(device)
            dt_act = time.perf_counter() - t_act0

            # 5. Validate & seal best (evaluate EMA weights when enabled)
            raw_sd = None
            if ema_sd is not None:
                raw_sd = {k: v.detach().clone() for k, v in net.state_dict().items()}
                net.load_state_dict(ema_sd)
            latest_pukey = out_dir / "latest.pukey"
            net.export_pukey(latest_pukey)
            ev = validate(latest_pukey)
            cf = run_cliff(latest_pukey)
            if args.promotion_fsm and not args.smoke and (not cf or cf["count"] != 512):
                raise ValueError("missing candidate cliff result")
            cur_lr = opt_a.param_groups[0]["lr"]
            candidate_cal, candidate_b0, n_pairs, ucb = calibration(latest_pukey, it, c_cal, b0_cal)
            if args.promotion_fsm:
                status, evidence = promotion(best_ev, ev, best_cf, cf)
                delta = cf["rescue_clear"]-best_cf["rescue_clear"] if cf and best_cf else math.nan
                code = lib.v4_promotion(evidence["clear_plus"], evidence["clear_minus"], evidence["nd_plus"], delta)
                if status != {-1:"ROLLBACK", 0:"HOLD", 1:"PROMOTE"}[code]:
                    raise RuntimeError("promotion decision drift")
            else:
                status, evidence = ("PROMOTE" if is_better(ev, best_ev) else "HOLD"), {}
            late_ok, late_champ, late_cand = late_band_retention_ok(best_ev, ev, max_drop=0.005)
            late_veto = False
            if args.late_guard and status == "PROMOTE" and not late_ok:
                status = "HOLD"
                late_veto = True
            is_best = status == "PROMOTE"
            torch.save({"state_dict": net.state_dict(), "iter": it+1, "eval": ev,
                        "c_cal": candidate_cal, "b0_cal": candidate_b0}, out_dir/"latest.pt")
            c_cal, b0_cal = candidate_cal, candidate_b0
            if is_best:
                best_ev, best_cf = ev, cf
                save_best(it+1, ev, c_cal, b0_cal)
            if raw_sd is not None and status != "ROLLBACK":
                net.load_state_dict(raw_sd)
            if status == "ROLLBACK":
                best = torch.load(best_pt, map_location=device, weights_only=True)
                net.load_state_dict(best["state_dict"])
                if ema_sd is not None:
                    for k, v in net.state_dict().items():
                        ema_sd[k].copy_(v)
                opt_a.load_state_dict(best["actor"])
                opt_c.load_state_dict(best["critic"])
                c_cal = best["c_cal"]
                b0_cal = best.get("b0_cal", 0.0)
                lr_factor *= .6
                for group in opt_a.param_groups:
                    group["lr"] = cur_lr * .6
            if args.hazard_curriculum:
                if args.damped_curriculum:
                    weights = from_counts_safe(mc_stats[12:19].astype(np.int64), prev_weights=weights)
                else:
                    weights = from_counts(mc_stats[12:19].astype(np.int64))
                    if not np.allclose(weights, mc_stats[19:25], rtol=0, atol=2e-7):
                        raise RuntimeError("curriculum weights disagree across the bridge")
            snr = [float(a_snr.min()),float(a_snr.max())] if tot_a else []
            print(f"{status} w_snr={snr} c_cal={c_cal:.5g} b0_cal={b0_cal:.5g} pairs={n_pairs} UCB={ucb} lr_factor={lr_factor}",flush=True)
            if args.smoke:
                assert n_u and tot_a and c_steps and math.isfinite(ce_v+vf_v)
                assert n_pairs >= 2 and math.isfinite(c_cal) and math.isfinite(b0_cal)
                print(f"smoke refit={c_steps} MC={n_u} search_rows={tot_a} gradients=finite clean_counts={mc_stats[12:19].tolist()}")
                from v4_verify import test_v4_hazard_curriculum_and_promotion_fsm
                test_v4_hazard_curriculum_and_promotion_fsm()

            rec = {
                "status": status, "evidence": evidence, "w_snr": snr, "lr_factor": lr_factor,
                "c_cal": c_cal, "b0_cal": b0_cal, "calibration_n": n_pairs, "ucb": ucb,
                "late_veto": late_veto, "late_surv": late_cand,
                "clean_counts": mc_stats[12:19].astype(int).tolist(),
                "next_weights": None if weights is None else weights.tolist(),
                "iter": it + 1,
                "elapsed_s": round(time.perf_counter() - t_start, 1),
                "pol_clr": round(ev["clear_rate"] * 100, 2),
                "pol_zd": round(ev["zero_death_rate"] * 100, 2),
                "pol_R": round(ev["mean_round"], 2),
                "pol_lp": round(ev["mean_lp"], 3),
                "t_per_R": round(ev["turns_per_round"], 2),
                "cliff_rescue": round(cf["rescue_clear"] * 100, 2) if cf else None,
                "col_clr": round(pol_clr, 1),
                "srch_clr": round(srch_clr, 1),
                "srch_zd": round(srch_nd, 1),
                "cliff_r": cliff_r,
                "dag_new": dag_new,
                "dag_pool": n_dag,
                "dag_dis": round(dag_dis, 1),
                "ce": round(ce_v, 4),
                "ent": round(ent_v, 3),
                "vf": round(vf_v, 3),
                "rbce": round(rb_v, 3),
                "cbce": round(cb_v, 3),
                "ndbce": round(nd_v, 3),
                "dt_pol": round(dt_pol, 1),
                "dt_ref": round(dt_ref, 1),
                "dt_srch": round(dt_srch, 1),
                "dt_act": round(dt_act, 1),
                "dt_ev": round(ev["elapsed_s"], 1),
                "best": is_best,
            }
            with open(log_path, "a", encoding="utf-8") as f:
                f.write(json.dumps(rec) + "\n")
            star = " *BEST*" if is_best else ""
            cfs = f" cf={rec['cliff_rescue']:.1f}%" if cf else ""
            print(
                f"[iter={it+1:2d}/{args.iters}] col={pol_clr:4.1f}% srch={srch_clr:4.1f}%/{srch_nd:4.1f}% "
                f"dag={dag_new:5d}/{n_dag:6d}(dis={dag_dis:4.1f}%) | "
                f"eval({args.eval_episodes}): clr={rec['pol_clr']:5.2f}% zd={rec['pol_zd']:5.2f}% "
                f"R={rec['pol_R']:5.2f} t/R={rec['t_per_R']:.2f}{cfs} | "
                f"ce={ce_v:.4f} vf={vf_v:.3f} [{dt_pol:.0f}/{dt_ref:.0f}/{dt_srch:.0f}/{dt_act:.0f}/{ev['elapsed_s']:.0f}s]{star}",
                flush=True,
            )

        lib.pvi_engine_save_bank(eng, str(out_dir / "snapshot_bank.jsonl").encode("utf-8"))
        if tmp_pukey.exists():
            tmp_pukey.unlink()
    finally:
        lib.pvi_engine_free(eng)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--arch", choices=["student", "teacher"], default="teacher")
    p.add_argument("--bf16", action="store_true")
    p.add_argument("--actor-bf16", action="store_true", help="Run actor distillation forward/backward in BF16 autocast with FP32 CE/KL loss")
    p.add_argument("--eval-gpu", action="store_true", help="Plan 1 accel: run 512-ep per-episode autopsy validation on B580 XPU GPU")
    p.add_argument("--device", type=str, default="auto")
    p.add_argument("--resume", type=str)
    p.add_argument("--snapshot-bank", type=str, default=None)
    p.add_argument("--cliff-bench", type=str, default=None)
    p.add_argument("--iters", type=int, default=16)
    p.add_argument("--policy-episodes", type=int, default=1600)
    p.add_argument("--anchor-episodes", type=int, default=64)
    p.add_argument("--epochs", type=int, default=4)
    p.add_argument("--batch-size", type=int, default=2048)
    p.add_argument("--critic-batch-size", type=int, default=4096)
    p.add_argument("--lr", type=float, default=8e-5)
    p.add_argument("--eval-episodes", type=int, default=512)
    p.add_argument("--seed", type=int, default=401)
    p.add_argument("--out-dir", type=str)
    add_options(p)
    p.add_argument("--search-mode", choices=["stock", "v4", "v43", "v44", "v45"], default="stock")
    p.add_argument("--teacher-critic", action="append", default=None,
                   help="V4.3 THEORY19-T2 frozen anchor critic(s) arch:critic_mode:pt_path combined with live Critic")
    p.add_argument("--ens-lam-lp0", type=float, default=0.8)
    p.add_argument("--ens-lam-lp1", type=float, default=0.5)
    p.add_argument("--ens-lam-lp2", type=float, default=0.0)
    p.add_argument("--snr-gate", action="store_true")
    p.add_argument("--promotion-fsm", action="store_true")
    p.add_argument("--r-min", type=float, default=.05)
    p.add_argument("--c-cal", type=float, default=1.)
    p.add_argument("--b0-cal", type=float, default=0.)
    p.add_argument("--calibration-pairs", type=int, default=64)
    p.add_argument("--hindsight-replay", action="store_true",
                   help="V4.2 R1-R14 pre-death forced-L2 hindsight replay with high-SNR filter")
    p.add_argument("--kl-anchor", type=float, default=0.0,
                   help="V4.2 KL trust-region coefficient (2x weight on R15-R99)")
    p.add_argument("--kl-base-anchor", type=float, default=0.0,
                   help="THEORY19-T3 frozen Iter-0 base Actor KL anchor (bounds 48-iter cumulative drift)")
    p.add_argument("--kl-base-ckpt", type=str, default=None,
                   help="Optional checkpoint path for frozen Iter-0 base Actor (defaults to --resume)")
    p.add_argument("--target-sharpen", type=float, default=1.0,
                   help="THEORY19-T3 gated high-SNR target power sharpening gamma in [1.0, 1.25]")
    p.add_argument("--ema-decay", type=float, default=0.0,
                   help="V4.2 shadow EMA decay (e.g. 0.99) for smoothed validation & sealing")
    p.add_argument("--late-guard", action="store_true",
                   help="V4.2 Guardrail #4: block PROMOTE if R15-R99 retention drops >0.5%")
    p.add_argument("--gpu-search", action="store_true",
                   help="Lossless B580 XPU Dynamic Micro-Batcher for search leaf critic evaluation")
    p.add_argument("--gpu-policy", action="store_true",
                   help="Optional B580 XPU Dynamic Micro-Batcher for FP32 policy rollouts (default off: 20-thread MKL CPU is faster for pure policy)")
    p.add_argument("--gpu-batch-target", type=int, default=1024)
    p.add_argument("--gpu-batch-max", type=int, default=4096)
    p.add_argument("--gpu-min-batch", type=int, default=8)
    p.add_argument("--gpu-workers", type=int, default=32)
    args = p.parse_args()
    if args.smoke:
        torch.set_num_threads(1)
        args.device, args.arch = "cpu", "student"
        args.iters = args.epochs = 1
        args.batch_size = args.critic_batch_size = 32
        args.eval_episodes, args.policy_episodes, args.anchor_episodes = 2, 2, 0
        args.calibration_pairs = 4
        args.out_dir = ROOT/".tmp"/"pvi_smoke"
        args.snapshot_bank = args.cliff_bench = None
        args.search_mode, args.critic_mode = "v4", "v4"
        args.snr_gate = args.promotion_fsm = args.lp_cond_gamma = args.hazard_curriculum = True
        args.hindsight_replay = args.late_guard = True
        args.kl_anchor = 0.05
        args.ema_decay = 0.99
        prior = ROOT/".tmp"/"ppo_smoke"/"latest.pt"
        if prior.exists() and not args.resume and "critic.head_a.0.weight" in torch.load(prior,map_location="cpu",weights_only=True)["state_dict"]:
            args.resume = prior
    elif not args.resume or not args.out_dir:
        p.error("--resume and --out-dir required")
    if args.promotion_fsm and not args.smoke and args.eval_episodes != 512:
        p.error("the fixed promotion cohort contains 512 seed pairs")
    # THEORY17-T2: V4/V4.3 search natively supports both twin (`v4`) and Stock (`stock`, via `b0_cal` floor) critics.
    if args.snr_gate and args.search_mode not in ("v4", "v43", "v44", "v45"):
        p.error("SNR requires V4/V4.3/V4.4/V4.5 search")
    if args.teacher_critic and not args.gpu_search:
        p.error("--teacher-critic ensemble teacher requires --gpu-search")
    if not (1.0 <= args.target_sharpen <= 1.25):
        p.error("THEORY19-T3 guard: --target-sharpen must be within [1.0, 1.25] (well below 1.694 lock-in threshold)")
    if not (0 < args.r_min <= 2.5 and 0 < args.c_cal < math.inf and 0 <= args.b0_cal < math.inf and 2 <= args.calibration_pairs <= 10000):
        p.error("require 0 < r_min <= 2.5, positive finite c_cal, non-negative finite b0_cal and valid sample count")
    train_pvi(args)


if __name__ == "__main__":
    main()
