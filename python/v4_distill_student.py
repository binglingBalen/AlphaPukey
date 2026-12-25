"""
Stage-3 Stationary Teacher (TEACHER_512) -> Student (STUDENT_256) DAgger Distillation.
Adapted from upstream `pukey-ai` V9 `student_distill.rs` (`3c5293d`, MIT OR Apache-2.0):
  - Multi-round stationary DAgger (`300k`-state ring buffer from Teacher + Student + SnapshotBank)
  - Frozen Teacher labels (`pi`, 65-bin `v_probs`, `p_round`, `p_clear`, `p_nd`)
  - FP32 Student Actor CE/KL with 30% SoulShop + round-uniform stratification
  - Student Critic HL-Gauss KL + 3 BCE heads, cosine LR `1.0x -> 0.05x`, `wd=1e-4`
  - Stock or twin-conditional soft targets and PUKEYWT2 export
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

from v4_model import NUM_ACTIONS, OBS_DIM, STUDENT_256, TEACHER_512, PolicyValueNet
from v4_train_pvi import (
    build_round_stratified_perm,
    cyclic_take,
    eval_cliff,
    eval_pukey_pvi,
    is_better,
    load_pvi_bridge,
    make_adamw,
)

STUDENT_VAL_SEED = 9_300_000
MAX_DATASET = 300_000


def label_with_teacher(
    teacher: PolicyValueNet, obs_np: np.ndarray, mask_np: np.ndarray, device: torch.device, chunk: int = 4096
):
    n = len(obs_np)
    t_pi = np.empty((n, NUM_ACTIONS), dtype=np.float32)
    t_vp = np.empty((n, 65), dtype=np.float32)
    t_pr = np.empty(n, dtype=np.float32)
    t_pc = np.empty(n, dtype=np.float32)
    t_pnd = np.empty(n, dtype=np.float32)
    t_end = np.zeros(n, dtype=np.float32)
    teacher.eval()
    with torch.no_grad():
        for lo in range(0, n, chunk):
            hi = min(n, lo + chunk)
            og = torch.from_numpy(obs_np[lo:hi]).to(device)
            mg = torch.from_numpy(mask_np[lo:hi].astype(bool)).to(device)
            lp = teacher.actor(og, mg)
            t_pi[lo:hi] = lp.exp().masked_fill(~mg, 0.0).cpu().numpy()
            if teacher.critic_mode == "v4":
                vl, _, heads = teacher.critic.raw(og)
                _, pr, pc, pnd, end = heads.mean(0).unbind(-1)
                t_end[lo:hi] = end.cpu().numpy()
            else:
                vl, rl, cl, nl = teacher.critic.forward_logits(og)
                pr, pc, pnd = rl.sigmoid(), cl.sigmoid(), nl.sigmoid()
            t_vp[lo:hi] = F.softmax(vl, dim=-1).cpu().numpy()
            t_pr[lo:hi] = pr.cpu().numpy()
            t_pc[lo:hi] = pc.cpu().numpy()
            t_pnd[lo:hi] = pnd.cpu().numpy()
    return t_pi, t_vp, t_pr, t_pc, t_pnd, t_end


def distill_student(args):
    lib = load_pvi_bridge()
    device = resolve_device(args.device)
    torch.manual_seed(args.seed)
    rng = np.random.default_rng(args.seed ^ 0x51a9_7700)

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    log_path = out_dir / "student_distill_log.jsonl"
    cliff_path = Path(args.cliff_bench) if args.cliff_bench else None

    teacher = PolicyValueNet(TEACHER_512, args.critic_mode, args.ablate_zero_v4_obs).to(device)
    t_ckpt = torch.load(args.teacher, map_location=device, weights_only=True)
    teacher.load_state_dict(t_ckpt["state_dict"])
    teacher.eval()
    for p in teacher.parameters():
        p.requires_grad_(False)

    student = PolicyValueNet(STUDENT_256, args.critic_mode, args.ablate_zero_v4_obs).to(device)
    if args.resume_student:
        s_ckpt = torch.load(args.resume_student, map_location=device, weights_only=True)
        student.load_state_dict(s_ckpt["state_dict"])

    opt_a = make_adamw(student.actor, args.lr, device)
    opt_c = make_adamw(student.critic, args.lr, device)

    teacher_pukey = out_dir / "_teacher.pukey"
    roll_pukey = out_dir / "_rollout.pukey"
    best_pukey = Path(args.export_pukey) if args.export_pukey else (out_dir / "student_v4.pukey")
    teacher.export_pukey(teacher_pukey)
    t_ev = eval_pukey_pvi(lib, teacher_pukey, args.eval_episodes, STUDENT_VAL_SEED, False)
    print(
        f"Stage-3 Student Distill | Teacher eval({args.eval_episodes}): "
        f"clr={t_ev['clear_rate']*100:.2f}% zd={t_ev['zero_death_rate']*100:.2f}% R={t_ev['mean_round']:.2f}",
        flush=True,
    )

    bank_bytes = str(args.snapshot_bank).encode("utf-8") if args.snapshot_bank else b""
    max_per_round = max(4096, MAX_DATASET // max(1, min(args.rounds, 4)))
    ds_obs = ds_mask = ds_rnd = ds_shp = ds_pi = ds_vp = ds_pr = ds_pc = ds_pnd = None
    best_ev = None
    total_epochs = max(1, args.rounds * args.epochs)
    g_ep = 0
    t0 = time.perf_counter()

    for rnd in range(args.rounds):
        src_pukey = teacher_pukey if (rnd == 0 and not args.resume_student) else roll_pukey
        if src_pukey == roll_pukey:
            student.export_pukey(roll_pukey)

        obs_b = np.empty((max_per_round, OBS_DIM), dtype=np.float32)
        msk_b = np.empty((max_per_round, NUM_ACTIONS), dtype=np.uint8)
        dec_b = np.empty(max_per_round, dtype=np.uint8)
        rnd_b = np.empty(max_per_round, dtype=np.uint8)
        shp_b = np.empty(max_per_round, dtype=np.uint8)
        got = int(
            lib.pvi_collect_student_states(
                str(src_pukey).encode("utf-8"), bank_bytes, args.episodes,
                args.seed + rnd * 100_000, max_per_round,
                obs_b.ctypes.data, msk_b.ctypes.data, dec_b.ctypes.data,
                rnd_b.ctypes.data, shp_b.ctypes.data,
            )
        )
        assert got > 0, f"pvi_collect_student_states failed: {got}"
        obs_b, msk_b, rnd_b, shp_b = obs_b[:got], msk_b[:got], rnd_b[:got], shp_b[:got]
        pi_b, vp_b, pr_b, pc_b, pnd_b, end_b = label_with_teacher(teacher, obs_b, msk_b, device)

        ds_end = end_b if ds_obs is None else np.concatenate([ds_end, end_b])[-MAX_DATASET:]
        if ds_obs is None:
            ds_obs, ds_mask, ds_rnd, ds_shp = obs_b, msk_b, rnd_b, shp_b
            ds_pi, ds_vp, ds_pr, ds_pc, ds_pnd = pi_b, vp_b, pr_b, pc_b, pnd_b
        else:
            ds_obs = np.concatenate([ds_obs, obs_b])[-MAX_DATASET:]
            ds_mask = np.concatenate([ds_mask, msk_b])[-MAX_DATASET:]
            ds_rnd = np.concatenate([ds_rnd, rnd_b])[-MAX_DATASET:]
            ds_shp = np.concatenate([ds_shp, shp_b])[-MAX_DATASET:]
            ds_pi = np.concatenate([ds_pi, pi_b])[-MAX_DATASET:]
            ds_vp = np.concatenate([ds_vp, vp_b])[-MAX_DATASET:]
            ds_pr = np.concatenate([ds_pr, pr_b])[-MAX_DATASET:]
            ds_pc = np.concatenate([ds_pc, pc_b])[-MAX_DATASET:]
            ds_pnd = np.concatenate([ds_pnd, pnd_b])[-MAX_DATASET:]

        n_ds = len(ds_obs)
        obs_g = torch.from_numpy(ds_obs).to(device)
        msk_g = torch.from_numpy(ds_mask.astype(bool)).to(device)
        pi_g = torch.from_numpy(ds_pi).to(device)
        vp_g = torch.from_numpy(ds_vp).to(device)
        pr_g = torch.from_numpy(ds_pr).to(device)
        pc_g = torch.from_numpy(ds_pc).to(device)
        pnd_g = torch.from_numpy(ds_pnd).to(device)
        end_g = torch.from_numpy(ds_end).to(device)

        idx_all = np.arange(n_ds, dtype=np.int64)
        shp_idx = idx_all[ds_shp != 0]
        cmb_idx = idx_all[ds_shp == 0]
        mb = min(args.batch_size, n_ds)
        steps_ep = max(1, math.ceil(n_ds / mb))

        student.train()
        a_kl = a_top1 = c_l = 0.0
        for _ep in range(args.epochs):
            prog = g_ep / total_epochs
            cos = 0.5 * (1.0 + math.cos(math.pi * min(1.0, max(0.0, prog))))
            cur_lr = args.lr * 0.05 + (args.lr - args.lr * 0.05) * cos
            g_ep += 1
            for opt in (opt_a, opt_c):
                for pg in opt.param_groups:
                    pg["lr"] = cur_lr

            # 30% Shop + 70% Combat round-uniform actor schedule
            s_take = min(max(1, mb * 30 // 100), mb - 1) if (len(shp_idx) > 0 and len(cmb_idx) > 0) else 0
            c_take = mb - s_take
            c_perm = build_round_stratified_perm(cmb_idx, ds_rnd[cmb_idx], rng) if c_take > 0 else np.empty(0, dtype=np.int64)
            s_perm = build_round_stratified_perm(shp_idx, ds_rnd[shp_idx], rng) if s_take > 0 else np.empty(0, dtype=np.int64)
            cc = sc = 0
            a_batches = []
            for _ in range(steps_ep):
                ps = []
                if c_take > 0:
                    tk, cc = cyclic_take(c_perm, cc, c_take); ps.append(tk)
                if s_take > 0:
                    tk, sc = cyclic_take(s_perm, sc, s_take); ps.append(tk)
                a_batches.append(np.concatenate(ps))
            a_idx_t = torch.from_numpy(np.concatenate(a_batches)).to(device)
            c_idx_t = torch.from_numpy(build_round_stratified_perm(idx_all, ds_rnd, rng)).to(device)

            kl_acc = torch.zeros((), device=device)
            t1_acc = torch.zeros((), device=device)
            cl_acc = torch.zeros((), device=device)
            for st_i in range(steps_ep):
                idx = a_idx_t[st_i * mb : (st_i + 1) * mb]
                bm = msk_g[idx]
                opt_a.zero_grad(set_to_none=True)
                lp = student.actor(obs_g[idx], bm)
                bp = pi_g[idx]
                ce = -(bp * lp).masked_fill(~bm, 0.0).sum(-1).mean()
                ce.backward()
                torch.nn.utils.clip_grad_norm_(student.actor.parameters(), 0.5)
                opt_a.step()
                with torch.no_grad():
                    t_ent = -(bp * bp.clamp_min(1e-12).log()).masked_fill(~bm, 0.0).sum(-1).mean()
                    kl_acc.add_((ce - t_ent).clamp_min(0.0))
                    t1_acc.add_((lp.argmax(-1) == bp.argmax(-1)).float().mean())

                c_lo = (st_i * mb) % len(c_idx_t)
                cidx = c_idx_t[c_lo : c_lo + mb]
                if len(cidx) < 2:
                    cidx = c_idx_t[:mb]
                opt_c.zero_grad(set_to_none=True)
                if args.critic_mode == "v4":
                    vl, z = student.critic.forward_logits(obs_g[cidx])
                    pc = pc_g[cidx]
                    cond = (pnd_g[cidx] / pc.clamp_min(1e-8)).clamp(0, 1)
                    labels = torch.stack((pc, cond, pr_g[cidx], end_g[cidx]), dim=-1)
                    scalars = F.binary_cross_entropy_with_logits(z, labels.expand_as(z), reduction="none")
                    conditional = (scalars[:,:,1] * pc).sum() / (2*pc.sum()).clamp_min(1)
                    fail = -(vp_g[cidx] * vl.log_softmax(-1)).sum(-1)
                    failure = ((1-pc)*fail).sum() / (1-pc).sum().clamp_min(1)
                    loss_c = (failure + conditional + scalars[:,:,0].mean()
                              + scalars[:,:,2].mean() + .25*scalars[:,:,3].mean())
                else:
                    vl, rl, cl, nl = student.critic.forward_logits(obs_g[cidx])
                    v_l = -(vp_g[cidx] * F.log_softmax(vl, dim=-1)).sum(-1).mean()
                    r_l = F.binary_cross_entropy_with_logits(rl, pr_g[cidx])
                    c_l1 = F.binary_cross_entropy_with_logits(cl, pc_g[cidx])
                    n_l = F.binary_cross_entropy_with_logits(nl, pnd_g[cidx])
                    loss_c = v_l + r_l + c_l1 + n_l
                loss_c.backward()
                torch.nn.utils.clip_grad_norm_(student.critic.parameters(), 0.5)
                opt_c.step()
                cl_acc.add_(loss_c.detach())

            sync_device(device)
            a_kl, a_top1, c_l = [x / steps_ep for x in torch.stack((kl_acc, t1_acc, cl_acc)).cpu().tolist()]
        del obs_g, msk_g, pi_g, vp_g, pr_g, pc_g, pnd_g, end_g

        student.export_pukey(roll_pukey)
        ev = eval_pukey_pvi(lib, roll_pukey, args.eval_episodes, STUDENT_VAL_SEED, False)
        cf = eval_cliff(lib, roll_pukey, cliff_path)
        is_b = is_better(ev, best_ev)
        if is_b:
            best_ev = ev
            student.export_pukey(best_pukey)
            torch.save({"state_dict": student.state_dict(), "round": rnd + 1, "eval": ev}, out_dir / "best_student.pt")
            (out_dir / "best_student_metrics.json").write_text(json.dumps(ev, indent=2), encoding="utf-8")

        rec = {
            "round": rnd + 1, "dataset": n_ds, "elapsed_s": round(time.perf_counter() - t0, 1),
            "clr": round(ev["clear_rate"] * 100, 2), "zd": round(ev["zero_death_rate"] * 100, 2),
            "R": round(ev["mean_round"], 2), "t_per_R": round(ev["turns_per_round"], 2),
            "cliff": round(cf["rescue_clear"] * 100, 2) if cf else None,
            "kl": round(a_kl, 4), "top1": round(a_top1 * 100, 2), "c_loss": round(c_l, 4), "best": is_b,
        }
        with open(log_path, "a", encoding="utf-8") as f:
            f.write(json.dumps(rec) + "\n")
        star = " *BEST*" if is_b else ""
        print(
            f"[round={rnd+1}/{args.rounds} ds={n_ds:6d}] eval({args.eval_episodes}): "
            f"clr={rec['clr']:5.2f}% zd={rec['zd']:5.2f}% R={rec['R']:5.2f} t/R={rec['t_per_R']:.2f} | "
            f"kl={rec['kl']:.4f} top1={rec['top1']:.1f}% c_loss={rec['c_loss']:.3f}{star}",
            flush=True,
        )

    for tmp in (teacher_pukey, roll_pukey):
        if tmp.exists():
            tmp.unlink()


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--teacher", type=str, required=True)
    p.add_argument("--resume-student", type=str, default=None)
    p.add_argument("--device", type=str, default="auto")
    p.add_argument("--rounds", type=int, default=8)
    p.add_argument("--episodes", type=int, default=512)
    p.add_argument("--epochs", type=int, default=6)
    p.add_argument("--batch-size", type=int, default=2048)
    p.add_argument("--lr", type=float, default=1e-3)
    p.add_argument("--eval-episodes", type=int, default=1024)
    p.add_argument("--seed", type=int, default=700_000)
    p.add_argument("--snapshot-bank", type=str, default=None)
    p.add_argument("--cliff-bench", type=str, default=None)
    p.add_argument("--export-pukey", type=str, default=None)
    p.add_argument("--out-dir", type=str, required=True)
    p.add_argument("--critic-mode", choices=["stock","v4"], default="v4")
    p.add_argument("--ablate-zero-v4-obs", action="store_true")
    distill_student(p.parse_args())


if __name__ == "__main__":
    main()
