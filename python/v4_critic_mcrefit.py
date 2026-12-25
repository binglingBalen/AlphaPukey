"""
Zero-Risk Frozen-Actor On-Policy Monte Carlo Critic Refit + Blind Search Showdown.
Freezes `net.actor` byte-for-byte (0.00% policy drift guaranteed) and refits ONLY `net.critic`
on clean on-policy Monte Carlo rollouts collected by the frozen actor, then blind-seals on seed=20000.
Never modifies any existing sealed experiment directory.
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

from v4_autopsy import print_summary, run_autopsy_search_gpu
from v4_eprocess import paired_eprocess
from v4_model import OBS_DIM, STUDENT_256, TEACHER_512, PolicyValueNet, hl_gauss_targets
from v4_train_pvi import load_pvi_bridge, make_adamw


def mcrefit_critic(
    pt_in: Path,
    arch_name: str,
    out_dir: Path,
    tag: str,
    rounds: int = 3,
    episodes_per_round: int = 2000,
    critic_batch_size: int = 8192,
    lr_start: float = 2e-4,
    lr_end: float = 2e-5,
    seed: int = 990_000,
    device_str: str = "auto",
    use_bf16: bool = True,
) -> tuple[Path, Path, list[dict]]:
    out_dir.mkdir(parents=True, exist_ok=True)
    lib = load_pvi_bridge()
    device = resolve_device(device_str)
    arch = TEACHER_512 if arch_name == "teacher" else STUDENT_256
    bf16 = use_bf16 and is_accel(device)

    net = PolicyValueNet(arch, "stock", False).to(device)
    ckpt = torch.load(pt_in, map_location=device, weights_only=True)
    net.load_state_dict(ckpt["state_dict"])

    # Freeze Actor completely & keep exact checksum for byte-level verification
    actor_before = {k: v.detach().cpu().clone() for k, v in net.actor.state_dict().items()}
    for p in net.actor.parameters():
        p.requires_grad_(False)
    net.actor.eval()

    opt_c = make_adamw(net.critic, lr_start, device)
    tmp_pukey = out_dir / f"_{tag}_frozen.pukey"
    net.export_pukey(tmp_pukey)

    log_rows = []
    t0 = time.perf_counter()
    try:
        for r in range(rounds):
            iter_seed = seed + r * 100_000
            eng = lib.pvi_engine_new(b"", iter_seed, False)
            try:
                lib.v4_pvi_config(eng, True, None, True, 1.0, 0.01, 0.05, False)
                mc_stats = np.zeros(25, dtype=np.float64)
                rc = lib.pvi_collect_and_build_mc(
                    eng, str(tmp_pukey).encode("utf-8"), episodes_per_round, iter_seed, mc_stats.ctypes.data
                )
                assert rc == 0, f"pvi_collect_and_build_mc rc={rc}"
                n_u, l0, l1 = int(mc_stats[0]), int(mc_stats[1]), int(mc_stats[2])
                pol_clr, pol_nd, dt_pol = float(mc_stats[4]), float(mc_stats[5]), float(mc_stats[11])

                t_ref = time.perf_counter()
                mc_obs = np.empty((n_u, OBS_DIM), dtype=np.float32)
                mc_ret = np.empty(n_u, dtype=np.float32)
                mc_yr = np.empty(n_u, dtype=np.float32)
                mc_yc = np.empty(n_u, dtype=np.float32)
                mc_ynd = np.empty(n_u, dtype=np.float32)
                mc_y05 = np.empty(n_u, dtype=np.float32)
                mc_sched = np.empty(l0 + l1, dtype=np.int64)
                lib.pvi_copy_mc(
                    eng, mc_obs.ctypes.data, mc_ret.ctypes.data, mc_yr.ctypes.data,
                    mc_yc.ctypes.data, mc_ynd.ctypes.data, mc_y05.ctypes.data, mc_sched.ctypes.data,
                )
            finally:
                lib.pvi_engine_free(eng)

            obs_cpu = torch.from_numpy(mc_obs)
            ret_cpu = torch.from_numpy(mc_ret)
            yr_cpu = torch.from_numpy(mc_yr)
            yc_cpu = torch.from_numpy(mc_yc)
            ynd_cpu = torch.from_numpy(mc_ynd)

            prog = r / max(1, rounds - 1) if rounds > 1 else 1.0
            cos = 0.5 * (1.0 + math.cos(math.pi * prog))
            c_lr = lr_end + (lr_start - lr_end) * cos
            for pg in opt_c.param_groups:
                pg["lr"] = c_lr

            net.critic.train()
            vf_acc = torch.zeros((), device=device)
            rb_acc = torch.zeros((), device=device)
            cb_acc = torch.zeros((), device=device)
            nd_acc = torch.zeros((), device=device)
            c_steps = 0
            cmb = min(critic_batch_size, n_u)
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
                    with torch.amp.autocast(device.type, dtype=torch.bfloat16, enabled=bf16):
                        vl, rl, cl, nl = net.critic.forward_logits(b_obs)
                    tp = hl_gauss_targets(b_ret, net.critic.bin_edges)
                    v_loss = -(tp * F.log_softmax(vl, dim=-1)).sum(-1).mean()
                    r_loss = F.binary_cross_entropy_with_logits(rl, b_yr)
                    cl_loss = F.binary_cross_entropy_with_logits(cl, b_yc)
                    nd_loss = F.binary_cross_entropy_with_logits(nl, b_ynd)
                    loss = v_loss + r_loss + cl_loss + nd_loss
                    loss.backward()
                    torch.nn.utils.clip_grad_norm_(net.critic.parameters(), 0.5)
                    opt_c.step()
                    vf_acc.add_(v_loss.detach())
                    rb_acc.add_(r_loss.detach())
                    cb_acc.add_(cl_loss.detach())
                    nd_acc.add_(nd_loss.detach())
                    c_steps += 1
            sync_device(device)
            vf_v, rb_v, cb_v, nd_v = [x / max(c_steps, 1) for x in torch.stack((vf_acc, rb_acc, cb_acc, nd_acc)).cpu().tolist()]
            dt_ref = time.perf_counter() - t_ref

            row = {
                "round": r + 1,
                "episodes": episodes_per_round,
                "unique_states": n_u,
                "lr": round(c_lr, 7),
                "pol_clr_pct": round(pol_clr, 2),
                "pol_zd_pct": round(pol_nd, 2),
                "vf": round(vf_v, 4),
                "rbce": round(rb_v, 4),
                "cbce": round(cb_v, 4),
                "ndbce": round(nd_v, 4),
                "dt_pol_s": round(dt_pol, 1),
                "dt_ref_s": round(dt_ref, 2),
            }
            log_rows.append(row)
            print(
                f"[MCREFIT {tag} r={r+1}/{rounds}] n_u={n_u} pol={row['pol_clr_pct']:.2f}%/{row['pol_zd_pct']:.2f}% "
                f"vf={vf_v:.4f} rbce={rb_v:.4f} cbce={cb_v:.4f} ndbce={nd_v:.4f} "
                f"({dt_pol:.1f}s+{dt_ref:.1f}s)",
                flush=True,
            )
            del obs_cpu, ret_cpu, yr_cpu, yc_cpu, ynd_cpu, mc_obs, mc_ret, mc_yr, mc_yc, mc_ynd, mc_y05, mc_sched
            gc.collect()
            empty_cache(device)
    finally:
        if tmp_pukey.exists():
            tmp_pukey.unlink()

    # Verify actor is 100% byte-identical
    for k, v0 in actor_before.items():
        v1 = net.actor.state_dict()[k].detach().cpu()
        assert torch.equal(v0, v1), f"Actor drifted on key {k}!"
    print(f"[MCREFIT {tag}] Actor byte-identity verified 100% PASS in {time.perf_counter()-t0:.1f}s.", flush=True)

    out_pt = out_dir / f"{tag}.pt"
    out_pukey = out_dir / f"{tag}.pukey"
    torch.save({"state_dict": net.state_dict(), "mcrefit_log": log_rows, "source": str(pt_in)}, out_pt)
    net.export_pukey(out_pukey)
    (out_dir / f"{tag}_log.json").write_text(json.dumps(log_rows, indent=2), encoding="utf-8")
    return out_pt, out_pukey, log_rows


def main():
    root = Path(__file__).resolve().parent / "experiments" / "V4_CHAMPION_180M"
    out_dir = root / "surgical_v4_plus"
    out_dir.mkdir(parents=True, exist_ok=True)

    stu_pt = root / "student_256" / "best_student.pt"
    stu_pukey = root / "student_256" / "student_v4_180m.pukey"
    stu_base_srch = json.loads((root / "student_256" / "autopsy_search_256.json").read_text(encoding="utf-8"))

    tea_pt = root / "ppo_180m" / "best.pt"

    results = {}

    # 1. Baseline Student-256 under V3-Math Search (search_mode=2) for exact comparison vs V4.2 Search (96.09%/84.38%)
    j_stu_v3m = out_dir / "student_orig_v3math_search_256.json"
    if not j_stu_v3m.exists():
        print("\n=== [1/4] Student-256 (Orig) V3-Math Search (256 eps, seed=20000) ===", flush=True)
        s = run_autopsy_search_gpu(
            stu_pukey, stu_pt, "student", "stock", 256, 20000,
            search_mode=2, c_cal=1.0, r_min=0.05, lp_gamma=True, b0_cal=0.0,
        )
        print_summary(s)
        j_stu_v3m.write_text(json.dumps(s, indent=2), encoding="utf-8")
    results["student_orig_v3math_256"] = json.loads(j_stu_v3m.read_text(encoding="utf-8"))

    # 2. Frozen-Actor Pure On-Policy MC Critic Refit on Student-256 (4 x 1,400 = 5,600 eps)
    stu_ref_pt = out_dir / "student_256_mcrefit.pt"
    stu_ref_pk = out_dir / "student_256_mcrefit.pukey"
    if not stu_ref_pk.exists():
        print("\n=== [2/4] Student-256 Frozen-Actor MC Critic Refit (4 x 1,400 = 5,600 eps) ===", flush=True)
        mcrefit_critic(
            stu_pt, "student", out_dir, "student_256_mcrefit",
            rounds=4, episodes_per_round=1400, lr_start=1.5e-4, lr_end=1.5e-5, seed=990_000,
        )

    j_stu_ref_v4 = out_dir / "student_mcrefit_v4search_256.json"
    if not j_stu_ref_v4.exists():
        print("\n=== [2b/4] Student-256 (MC-Refit) V4.2 Search (256 eps, seed=20000) ===", flush=True)
        s = run_autopsy_search_gpu(
            stu_ref_pk, stu_ref_pt, "student", "stock", 256, 20000,
            search_mode=3, c_cal=1.0, r_min=0.05, lp_gamma=True, b0_cal=0.01,
        )
        print_summary(s)
        rep_c = paired_eprocess(stu_base_srch["per_ep_clear"], s["per_ep_clear"])
        rep_z = paired_eprocess(stu_base_srch["per_ep_zd"], s["per_ep_zd"])
        print(f"Paired vs Orig Student V4.2 Search | Clear: {rep_c.delta*100:+.2f}% (+{rep_c.plus}/-{rep_c.minus}) | ZD: {rep_z.delta*100:+.2f}% (+{rep_z.plus}/-{rep_z.minus})", flush=True)
        j_stu_ref_v4.write_text(json.dumps(s, indent=2), encoding="utf-8")
    results["student_mcrefit_v4search_256"] = json.loads(j_stu_ref_v4.read_text(encoding="utf-8"))

    j_stu_ref_v3m = out_dir / "student_mcrefit_v3math_search_256.json"
    if not j_stu_ref_v3m.exists():
        print("\n=== [3/4] Student-256 (MC-Refit) V3-Math Search (256 eps, seed=20000) ===", flush=True)
        s = run_autopsy_search_gpu(
            stu_ref_pk, stu_ref_pt, "student", "stock", 256, 20000,
            search_mode=2, c_cal=1.0, r_min=0.05, lp_gamma=True, b0_cal=0.0,
        )
        print_summary(s)
        j_stu_ref_v3m.write_text(json.dumps(s, indent=2), encoding="utf-8")
    results["student_mcrefit_v3math_256"] = json.loads(j_stu_ref_v3m.read_text(encoding="utf-8"))

    # 4. Frozen-Actor Pure On-Policy MC Critic Refit on Teacher-512 (4 x 1,200 = 4,800 eps)
    tea_ref_pt = out_dir / "teacher_512_mcrefit.pt"
    tea_ref_pk = out_dir / "teacher_512_mcrefit.pukey"
    if not tea_ref_pk.exists():
        print("\n=== [4/4] Teacher-512 Frozen-Actor MC Critic Refit (4 x 1,200 = 4,800 eps) ===", flush=True)
        mcrefit_critic(
            tea_pt, "teacher", out_dir, "teacher_512_mcrefit",
            rounds=4, episodes_per_round=1200, lr_start=1.5e-4, lr_end=1.5e-5, seed=995_000,
        )

    j_tea_ref_v4 = out_dir / "teacher_mcrefit_v4search_256.json"
    if not j_tea_ref_v4.exists():
        print("\n=== [4b/4] Teacher-512 (MC-Refit) V4.2 Search (256 eps, seed=20000) ===", flush=True)
        s = run_autopsy_search_gpu(
            tea_ref_pk, tea_ref_pt, "teacher", "stock", 256, 20000,
            search_mode=3, c_cal=1.0, r_min=0.05, lp_gamma=True, b0_cal=0.01,
        )
        print_summary(s)
        j_tea_ref_v4.write_text(json.dumps(s, indent=2), encoding="utf-8")
    results["teacher_mcrefit_v4search_256"] = json.loads(j_tea_ref_v4.read_text(encoding="utf-8"))

    summary = {
        k: {
            "clear_pct": round(v["clear_rate"] * 100.0, 2),
            "clears": v["clears"],
            "zd_pct": round(v["zero_death_rate"] * 100.0, 2),
            "mean_round": round(v["mean_round"], 2),
            "reasons": v["reasons"],
            "elapsed_s": round(v["elapsed_s"], 1),
        }
        for k, v in results.items()
    }
    summary["student_orig_v4search_256"] = {
        "clear_pct": round(stu_base_srch["clear_rate"] * 100.0, 2),
        "clears": stu_base_srch["clears"],
        "zd_pct": round(stu_base_srch["zero_death_rate"] * 100.0, 2),
        "mean_round": round(stu_base_srch["mean_round"], 2),
        "reasons": stu_base_srch["reasons"],
        "elapsed_s": round(stu_base_srch["elapsed_s"], 1),
    }
    (out_dir / "SURGICAL_SUMMARY.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print("\n=== SURGICAL MC-REFIT SHOWDOWN COMPLETE ===", flush=True)
    print(json.dumps(summary, indent=2), flush=True)


if __name__ == "__main__":
    main()
