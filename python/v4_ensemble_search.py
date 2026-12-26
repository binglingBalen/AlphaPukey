"""
V4.3 Heterogeneous Multi-Critic Pairwise-Difference LCB Ensemble & Deep Early-Round Search (THEORY19-T1 + T2).
Drives `pvi_autopsy_ensemble_gpu_*` on Intel Arc B580 XPU:
  - Evaluates K heterogeneous Critics (e.g. Student-256 + Teacher-512 MC-Refit + HiFi-256) in one pass
  - Shared executable continuation tree locked by ensemble mean (zero independent-max distortion)
  - Exact Pairwise-Difference LCB at root: rank(a) = mean(U_k(a) - U_k(o)) - lam(LP) * std(U_k(a) - U_k(o))
  - Two-stage cascade: full K-Critic ensemble strictly in R1-R14, LP=0, R98-99; fast single-model in safe R15-R97
  - Also reports empirical cross-model leaf utility correlation matrix rho across all evaluated R1-R14 leaves!
"""

import argparse
import ctypes as C
import json
import os
from pathlib import Path
import time

os.environ.setdefault("MKL_THREADING_LAYER", "SEQUENTIAL")
from device_utils import setup_runtime_dlls, resolve_device, is_accel, sync_device, empty_cache, supports_bf16
setup_runtime_dlls()

import numpy as np
import torch

from v4_autopsy import PVI_DLL, _summarize_rows, print_summary
from v4_eprocess import paired_eprocess
from v4_model import OBS_DIM, STUDENT_256, TEACHER_512, PolicyValueNet


def parse_model_spec(spec: str) -> tuple[str, str, Path]:
    """Parse `arch:critic_mode:path_to_pt`, e.g. `student:stock:path/to/best_student.pt`."""
    parts = spec.split(":", 2)
    if len(parts) != 3 or parts[0] not in ("student", "teacher") or parts[1] not in ("stock", "v4"):
        raise ValueError(f"Invalid --critic spec '{spec}', expected arch:critic_mode:pt_path")
    return parts[0], parts[1], Path(parts[2])


def load_critic(arch_name: str, critic_mode: str, pt_path: Path, device: torch.device):
    arch = TEACHER_512 if arch_name == "teacher" else STUDENT_256
    net = PolicyValueNet(arch, critic_mode, False).to(device)
    ckpt = torch.load(pt_path, map_location=device, weights_only=True)
    net.load_state_dict(ckpt["state_dict"])
    net.critic.eval()
    return net.critic, critic_mode


def eval_critic_rows(critic, critic_mode: str, og: torch.Tensor) -> torch.Tensor:
    if critic_mode == "v4":
        return critic.rows(og).float()
    _, v, r, c, d = critic(og)
    z = torch.zeros_like(v)
    return torch.stack((v, r.sigmoid(), c.sigmoid(), d.sigmoid(), z, z), dim=-1).float()


def run_ensemble_search_gpu(
    actor_pukey: Path,
    critic_specs: list[tuple[str, str, Path]],
    episodes: int,
    seed: int,
    deep_early: bool = True,
    lam_lp0: float = 0.8,
    lam_lp1: float = 0.5,
    lam_lp2: float = 0.0,
    c_cal: float = 1.0,
    b0_cal: float = 0.01,
    r_min: float = 0.05,
    lp_gamma: bool = True,
    v44_coverage: bool = False,
    v44_ens_cache: bool = False,
    v44_all_pairs: bool = False,
    v44_deep_r14: bool = False,
    v45_upgrades: bool = False,
    target_batch: int = 1024,
    max_batch: int = 4096,
    n_workers: int = 32,
    timeout_us: int = 1500,
) -> dict:
    device = resolve_device("auto")
    k = len(critic_specs)
    assert k >= 2, "Ensemble requires at least 2 critics"

    # Lossless GPU safe-band acceleration: if one critic matches `actor_pukey`,
    # permute it to slot 0 (ensemble mean & pairwise-diff LCB are permutation-symmetric)
    # so Rust routes R15-R97 single-critic batches (>=8 leaves) to GPU slot 0 (bit-identical FP32).
    actor_res = actor_pukey.resolve()
    actor_pt_res = actor_pukey.with_suffix(".pt").resolve()
    match_idx = None
    for i, (_a, _m, cp) in enumerate(critic_specs):
        c_res = cp.resolve()
        if c_res == actor_pt_res or (
            actor_res.name.startswith("student_")
            and c_res.parent == actor_res.parent
            and c_res.name == "best_student.pt"
        ):
            match_idx = i
            break
    use_gpu_single = (match_idx is not None) and (device.type != "cpu")
    perm = list(range(k))
    if use_gpu_single and match_idx != 0:
        perm[0], perm[match_idx] = perm[match_idx], perm[0]
    run_specs = [critic_specs[i] for i in perm]
    inv_perm = [0] * k
    for new_i, old_i in enumerate(perm):
        inv_perm[old_i] = new_i

    critics = [load_critic(a, m, p, device) for a, m, p in run_specs]

    lib = C.CDLL(str(PVI_DLL))
    lib.pvi_autopsy_ensemble_gpu_start.argtypes = [
        C.c_char_p, C.c_uint64, C.c_size_t, C.c_uint8,
        C.c_float, C.c_float, C.c_float, C.c_uint8,
        C.c_size_t, C.c_float, C.c_float, C.c_float,
        C.c_size_t, C.c_size_t, C.c_size_t,
    ]
    lib.pvi_autopsy_ensemble_gpu_start.restype = C.c_void_p
    lib.pvi_autopsy_ensemble_gpu_poll.argtypes = [C.c_void_p, C.c_void_p, C.c_size_t, C.c_uint64]
    lib.pvi_autopsy_ensemble_gpu_poll.restype = C.c_size_t
    lib.pvi_autopsy_ensemble_gpu_complete.argtypes = [C.c_void_p, C.c_void_p, C.c_size_t]
    lib.pvi_autopsy_ensemble_gpu_finish.argtypes = [C.c_void_p, C.c_void_p]
    lib.pvi_autopsy_ensemble_gpu_finish.restype = C.c_int

    obs_pin = torch.empty((max_batch, OBS_DIM), dtype=torch.float32, pin_memory=True)
    rows_pin = torch.empty((max_batch, k, 6), dtype=torch.float32, pin_memory=True)
    obs_gpu = torch.empty((max_batch, OBS_DIM), dtype=torch.float32, device=device)
    rows_out = np.zeros((episodes, 8), dtype=np.int32)

    # Track empirical cross-model leaf utility correlation (streaming sufficient stats)
    sum_u = np.zeros(k, dtype=np.float64)
    sum_uu = np.zeros((k, k), dtype=np.float64)
    n_leaves_tot = 0

    deep_flags = (
        (1 if deep_early else 0)
        | (2 if use_gpu_single else 0)
        | (4 if v44_coverage else 0)
        | (8 if v44_ens_cache else 0)
        | (16 if v44_all_pairs else 0)
        | (32 if v44_deep_r14 else 0)
        | (64 if v45_upgrades else 0)
    )
    t0 = time.perf_counter()
    job = lib.pvi_autopsy_ensemble_gpu_start(
        str(actor_pukey).encode("utf-8"), seed, episodes, deep_flags,
        c_cal, b0_cal, r_min, 1 if lp_gamma else 0,
        k, lam_lp0, lam_lp1, lam_lp2,
        target_batch, max_batch, n_workers,
    )
    assert job, "pvi_autopsy_ensemble_gpu_start failed"
    try:
        with torch.no_grad():
            while True:
                n = int(lib.pvi_autopsy_ensemble_gpu_poll(job, obs_pin.data_ptr(), max_batch, timeout_us))
                if n == 0:
                    break
                og = obs_gpu[:n]
                og.copy_(obs_pin[:n], non_blocking=True)
                per_k = [eval_critic_rows(c, cm, og) for c, cm in critics]
                stacked = torch.stack(per_k, dim=1)  # [n, k, 6]
                rows_pin[:n].copy_(stacked, non_blocking=False)
                lib.pvi_autopsy_ensemble_gpu_complete(job, rows_pin.data_ptr(), n)

                # Update streaming empirical utility correlation stats (CPU, ~0.05 ms/batch)
                arr = rows_pin[:n].numpy()  # [n, k, 6]: v, r, c, d, e05, _
                u = 40.0 * arr[:, :, 2] + 8.0 * arr[:, :, 3] + 3.0 * arr[:, :, 1] + 0.20 * arr[:, :, 0] - 2.0 * arr[:, :, 4]
                sum_u += u.sum(axis=0, dtype=np.float64)
                sum_uu += u.T.astype(np.float64) @ u.astype(np.float64)
                n_leaves_tot += n
    finally:
        rc = lib.pvi_autopsy_ensemble_gpu_finish(job, rows_out.ctypes.data)
    elapsed = time.perf_counter() - t0
    assert rc == 0, f"pvi_autopsy_ensemble_gpu_finish rc={rc}"

    mode_name = f"v43_{'deep_' if deep_early else ''}ens_k{k}"
    summary = _summarize_rows(rows_out, str(actor_pukey), episodes, seed, mode_name, elapsed)
    summary["ensemble"] = {
        "k": k,
        "deep_early": deep_early,
        "lambdas": [lam_lp0, lam_lp1, lam_lp2],
        "critics": [f"{a}:{m}:{p}" for a, m, p in critic_specs],
        "leaves_evaluated": n_leaves_tot,
    }
    if n_leaves_tot > 1:
        mean_u = sum_u / n_leaves_tot
        cov = sum_uu / n_leaves_tot - np.outer(mean_u, mean_u)
        sd = np.sqrt(np.maximum(np.diag(cov), 1e-12))
        corr = cov / np.outer(sd, sd)
        idx_arr = np.array(inv_perm, dtype=np.intp)
        corr = corr[np.ix_(idx_arr, idx_arr)]
        sd = sd[idx_arr]
        summary["ensemble"]["leaf_utility_corr"] = [[round(float(x), 4) for x in row] for row in corr]
        summary["ensemble"]["leaf_utility_std"] = [round(float(x), 4) for x in sd]
    summary["ensemble"]["gpu_single_slot0"] = use_gpu_single
    summary["ensemble"]["v45"] = {
        "complementary_coverage": v44_coverage,
        "ensemble_leaf_cache": v44_ens_cache,
        "all_pairs_lcb": v44_all_pairs,
        "deep_r14_frontier": v44_deep_r14,
        "v45_upgrades": v45_upgrades,
    }
    return summary


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--actor-pukey", type=str, required=True)
    p.add_argument("--critic", action="append", required=True, help="arch:critic_mode:pt_path (repeat K>=2 times)")
    p.add_argument("--episodes", type=int, default=512)
    p.add_argument("--seed", type=int, default=20_000)
    p.add_argument("--deep-early", action=argparse.BooleanOptionalAction, default=True)
    p.add_argument("--lam-lp0", type=float, default=0.8)
    p.add_argument("--lam-lp1", type=float, default=0.5)
    p.add_argument("--lam-lp2", type=float, default=0.0)
    p.add_argument("--c-cal", type=float, default=1.0)
    p.add_argument("--b0-cal", type=float, default=0.01)
    p.add_argument("--r-min", type=float, default=0.05)
    p.add_argument("--v44-coverage", action="store_true")
    p.add_argument("--v44-ens-cache", action="store_true")
    p.add_argument("--v44-all-pairs", action="store_true")
    p.add_argument("--v44-deep-r14", action="store_true")
    p.add_argument("--v44-full", action="store_true")
    p.add_argument("--v45-full", action="store_true")
    p.add_argument("--out-json", type=str, default=None)
    p.add_argument("--compare-json", type=str, default=None)
    args = p.parse_args()

    cov = args.v44_coverage or args.v44_full or args.v45_full
    ec = args.v44_ens_cache or args.v44_full or args.v45_full
    ap = args.v44_all_pairs or args.v44_full or args.v45_full
    dr = args.v44_deep_r14 or args.v44_full or args.v45_full
    v45 = args.v45_full

    specs = [parse_model_spec(s) for s in args.critic]
    s = run_ensemble_search_gpu(
        Path(args.actor_pukey), specs, args.episodes, args.seed,
        deep_early=args.deep_early, lam_lp0=args.lam_lp0, lam_lp1=args.lam_lp1, lam_lp2=args.lam_lp2,
        c_cal=args.c_cal, b0_cal=args.b0_cal, r_min=args.r_min,
        v44_coverage=cov, v44_ens_cache=ec, v44_all_pairs=ap, v44_deep_r14=dr, v45_upgrades=v45,
    )
    print_summary(s)
    if "leaf_utility_corr" in s["ensemble"]:
        print("Empirical Leaf Utility Correlation Matrix:", s["ensemble"]["leaf_utility_corr"])
        print("Empirical Leaf Utility Std:", s["ensemble"]["leaf_utility_std"])
    if args.out_json:
        Path(args.out_json).parent.mkdir(parents=True, exist_ok=True)
        Path(args.out_json).write_text(json.dumps(s, indent=2), encoding="utf-8")
        print(f"Saved ensemble autopsy JSON -> {args.out_json}")
    if args.compare_json:
        base = json.loads(Path(args.compare_json).read_text(encoding="utf-8"))
        n_cmp = min(len(base["per_ep_clear"]), len(s["per_ep_clear"]))
        rep_c = paired_eprocess(base["per_ep_clear"][:n_cmp], s["per_ep_clear"][:n_cmp])
        rep_z = paired_eprocess(base["per_ep_zd"][:n_cmp], s["per_ep_zd"][:n_cmp])
        print(f"Paired e-Process Clear (n={n_cmp}):      delta={rep_c.delta*100:+.2f}% (+{rep_c.plus}/-{rep_c.minus}) sign_p={rep_c.sign_p:.4g} e+={rep_c.e_plus:.2f} -> {rep_c.decision}")
        print(f"Paired e-Process Zero-Death (n={n_cmp}): delta={rep_z.delta*100:+.2f}% (+{rep_z.plus}/-{rep_z.minus}) sign_p={rep_z.sign_p:.4g} e+={rep_z.e_plus:.2f} -> {rep_z.decision}")


if __name__ == "__main__":
    main()
