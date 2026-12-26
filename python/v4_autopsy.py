"""
V3 Per-Episode Autopsy & THEORY15-T3 Hazard / THEORY16-T3 Paired e-Process Reporter.
Outputs exact breakdown of Clear / Zero-Death / NormalLoss / END05_Overkill / END06_CoolOff
across round bands (R1-9, R10-14, R15-26, R27-55, R56-97, R98-99), plus saves per-seed arrays
for strict same-seed paired e-process A/B comparisons.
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

from v4_eprocess import paired_eprocess

ROOT = Path(__file__).resolve().parent
PVI_DLL = Path(os.environ.get("PUKEY_PVI_DLL", str(ROOT.parent / "rust" / "pvi_bridge" / "target" / "release" / "v4_pvi_bridge.dll")))
BRIDGE_DLL = Path(os.environ.get("PUKEY_BRIDGE_DLL", str(ROOT.parent / "rust" / "bridge" / "target" / "release" / "v4_bridge.dll")))
REASON_NAMES = {0: "Clear", 1: "NormalLoss", 2: "END05_Overkill", 3: "END06_CoolOff"}
BANDS = [(1, 9), (10, 14), (15, 26), (27, 55), (56, 97), (98, 99)]
_BRIDGE_CACHE = None


def _summarize_rows(rows: np.ndarray, label: str, episodes: int, seed: int, mode_name: str, elapsed: float) -> dict:
    clr = rows[:, 0]
    zd = rows[:, 1]
    fr = rows[:, 2]
    lp = rows[:, 3]
    busts = rows[:, 4]
    rsn = rows[:, 5]
    decs = rows[:, 6]
    turns = rows[:, 7]

    reason_counts = {REASON_NAMES[k]: int((rsn == k).sum()) for k in range(4)}
    bands_out = []
    for lo, hi in BANDS:
        entered = int(((fr >= lo) | (clr == 1)).sum())
        died = int(((clr == 0) & (fr >= lo) & (fr <= hi)).sum())
        died_e05 = int(((clr == 0) & (fr >= lo) & (fr <= hi) & (rsn == 2)).sum())
        died_e06 = int(((clr == 0) & (fr >= lo) & (fr <= hi) & (rsn == 3)).sum())
        bands_out.append({
            "band": f"R{lo}-{hi}",
            "entered": entered,
            "died": died,
            "hazard_pct": round(100.0 * died / max(entered, 1), 2),
            "end05": died_e05,
            "end06": died_e06,
        })

    fail_mask = clr == 0
    fail_rounds, fail_cnts = np.unique(fr[fail_mask], return_counts=True)
    top_rounds = sorted(
        [(int(r), int(c), int(((rsn == 2) & (fr == r)).sum())) for r, c in zip(fail_rounds, fail_cnts)],
        key=lambda x: -x[1],
    )[:12]

    cleared_rounds_tot = int(np.where(clr == 1, 99, np.maximum(0, fr - 1)).sum())
    return {
        "pukey": label,
        "seed": seed,
        "episodes": episodes,
        "mode": mode_name,
        "elapsed_s": round(elapsed, 2),
        "clear_rate": float(clr.mean()),
        "clears": int(clr.sum()),
        "zero_death_rate": float(zd.mean()),
        "zero_deaths": int(zd.sum()),
        "mean_round": float(fr.mean()),
        "mean_lp": float(lp.mean()),
        "mean_busts": float(busts.mean()),
        "turns_per_round": round(float(turns.sum()) / max(cleared_rounds_tot, 1), 2),
        "mean_decisions": round(float(decs.mean()), 1),
        "reasons": reason_counts,
        "bands": bands_out,
        "top_death_rounds": [{"round": r, "deaths": c, "end05": e} for r, c, e in top_rounds],
        "per_ep_clear": clr.tolist(),
        "per_ep_zd": zd.tolist(),
        "per_ep_round": fr.tolist(),
        "per_ep_reason": rsn.tolist(),
    }


def _load_bridge_eval():
    global _BRIDGE_CACHE
    if _BRIDGE_CACHE is None:
        lib = C.CDLL(str(BRIDGE_DLL))
        lib.v4_eval_pool_new.argtypes = [C.c_size_t, C.c_uint64, C.c_void_p, C.c_void_p, C.c_void_p]
        lib.v4_eval_pool_new.restype = C.c_void_p
        lib.v4_eval_pool_step.argtypes = [C.c_void_p, C.c_void_p, C.c_void_p, C.c_void_p]
        lib.v4_eval_pool_step.restype = C.c_size_t
        lib.v4_eval_pool_rows.argtypes = [C.c_void_p, C.c_void_p]
        lib.v4_eval_pool_free.argtypes = [C.c_void_p]
        _BRIDGE_CACHE = lib
    return _BRIDGE_CACHE


def run_autopsy_gpu(net, device, episodes: int, seed: int, use_bf16: bool = False, label: str = "gpu_net") -> dict:
    """Plan-1 accelerated per-episode exact autopsy using B580 XPU GPU batched actor inference."""
    import torch
    from v4_model import NUM_ACTIONS, OBS_DIM

    lib = _load_bridge_eval()
    groups = (
        [(i, 1) for i in range(9)]
        + [(9 + fam * 3, 3) for fam in range(5)]
        + [(i, 1) for i in range(24, 44)]
        + [(44, 3), (47, 1)]
    )
    mat = torch.zeros((len(groups), NUM_ACTIONS), dtype=torch.float32)
    for g, (s, l) in enumerate(groups):
        mat[g, s : s + l] = 1.0
    g_mat_t = mat.t().contiguous().to(device)
    g_bool = mat.bool().to(device)

    pin = is_accel(device)
    obs_pin = torch.empty((episodes, OBS_DIM), dtype=torch.float32, pin_memory=pin)
    mask_pin = torch.empty((episodes, NUM_ACTIONS), dtype=torch.bool, pin_memory=pin)
    act_pin = torch.empty(episodes, dtype=torch.int64, pin_memory=pin)
    obs_gpu = torch.empty((episodes, OBS_DIM), dtype=torch.float32, device=device)
    mask_gpu = torch.empty((episodes, NUM_ACTIONS), dtype=torch.bool, device=device)

    rows = np.zeros((episodes, 8), dtype=np.int32)
    t0 = time.perf_counter()
    n_act_c = C.c_size_t(0)
    pool = lib.v4_eval_pool_new(episodes, seed, obs_pin.data_ptr(), mask_pin.data_ptr(), C.byref(n_act_c))
    assert pool, "v4_eval_pool_new failed"
    try:
        n_act = int(n_act_c.value)
        was_training = net.training
        net.eval()
        with torch.no_grad():
            while n_act > 0:
                og = obs_gpu[:n_act]
                mg = mask_gpu[:n_act]
                og.copy_(obs_pin[:n_act], non_blocking=True)
                mg.copy_(mask_pin[:n_act], non_blocking=True)
                with torch.amp.autocast(device.type, dtype=torch.bfloat16, enabled=use_bf16 and pin):
                    lp = net.actor(og, mg)
                lp_f = lp.float()
                probs = lp_f.exp().masked_fill(~mg, 0.0)
                g_prob = probs @ g_mat_t
                g_legal = (mg.float() @ g_mat_t) > 0.0
                best_g = g_prob.masked_fill(~g_legal, -1.0).argmax(dim=-1)
                win_mask = g_bool[best_g] & mg
                acts = lp_f.masked_fill(~win_mask, float("-inf")).argmax(dim=-1)
                act_pin[:n_act].copy_(acts, non_blocking=False)
                n_act = int(lib.v4_eval_pool_step(pool, act_pin.data_ptr(), obs_pin.data_ptr(), mask_pin.data_ptr()))
        if was_training:
            net.train()
        lib.v4_eval_pool_rows(pool, rows.ctypes.data)
    finally:
        lib.v4_eval_pool_free(pool)
    elapsed = time.perf_counter() - t0
    return _summarize_rows(rows, label, episodes, seed, "policy", elapsed)


def run_autopsy_policy_gpu_loaded(
    lib, pukey: Path, net, device, episodes: int, seed: int,
    target_batch: int = 1024, max_batch: int = 2048, min_gpu_batch: int = 4,
    n_workers: int = 32, timeout_us: int = 500,
) -> dict:
    """Lossless FP32 B580 XPU Dynamic Micro-Batcher policy autopsy using an already-loaded `net`."""
    import torch
    from v4_model import NUM_ACTIONS, OBS_DIM

    obs_pin = torch.empty((max_batch, OBS_DIM), dtype=torch.float32, pin_memory=True)
    mask_pin = torch.empty((max_batch, NUM_ACTIONS), dtype=torch.uint8, pin_memory=True)
    lp_pin = torch.empty((max_batch, NUM_ACTIONS), dtype=torch.float32, pin_memory=True)
    obs_gpu = torch.empty((max_batch, OBS_DIM), dtype=torch.float32, device=device)
    mask_gpu = torch.empty((max_batch, NUM_ACTIONS), dtype=torch.uint8, device=device)
    rows = np.zeros((episodes, 8), dtype=np.int32)

    was_training = net.actor.training
    net.actor.eval()
    t0 = time.perf_counter()
    job = lib.pvi_autopsy_policy_gpu_start(
        str(pukey).encode("utf-8"), seed, episodes,
        target_batch, max_batch, min_gpu_batch, n_workers,
    )
    assert job, "pvi_autopsy_policy_gpu_start failed"
    try:
        with torch.no_grad():
            while True:
                n = int(lib.pvi_autopsy_policy_gpu_poll(job, obs_pin.data_ptr(), mask_pin.data_ptr(), max_batch, timeout_us))
                if n == 0:
                    break
                og = obs_gpu[:n]
                mg = mask_gpu[:n]
                og.copy_(obs_pin[:n], non_blocking=True)
                mg.copy_(mask_pin[:n], non_blocking=True)
                lp_out = net.actor(og, mg.bool()).float()
                lp_pin[:n].copy_(lp_out, non_blocking=False)
                lib.pvi_autopsy_policy_gpu_complete(job, lp_pin.data_ptr(), n)
    finally:
        if was_training:
            net.actor.train()
        rc = lib.pvi_autopsy_policy_gpu_finish(job, rows.ctypes.data)
    elapsed = time.perf_counter() - t0
    assert rc == 0, f"pvi_autopsy_policy_gpu_finish rc={rc}"
    return _summarize_rows(rows, str(pukey), episodes, seed, "policy", elapsed)


def run_autopsy_policy_gpu(
    pukey: Path, pt_path: Path, arch: str, critic_mode: str, episodes: int, seed: int,
    target_batch: int = 1024, max_batch: int = 2048, min_gpu_batch: int = 4,
    n_workers: int = 32, timeout_us: int = 500,
) -> dict:
    """Lossless FP32 B580 XPU Dynamic Micro-Batcher policy autopsy from checkpoint files."""
    import torch
    from v4_model import STUDENT_256, TEACHER_512, PolicyValueNet

    device = resolve_device("auto")
    net_arch = TEACHER_512 if arch == "teacher" else STUDENT_256
    net = PolicyValueNet(net_arch, critic_mode, False).to(device)
    ckpt = torch.load(pt_path, map_location=device, weights_only=True)
    net.load_state_dict(ckpt["state_dict"])

    lib = C.CDLL(str(PVI_DLL))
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

    return run_autopsy_policy_gpu_loaded(
        lib, pukey, net, device, episodes, seed,
        target_batch, max_batch, min_gpu_batch, n_workers, timeout_us,
    )


def run_autopsy_search_gpu(
    pukey: Path, pt_path: Path, arch: str, critic_mode: str, episodes: int, seed: int,
    search_mode: int, c_cal=1.0, r_min=0.05, lp_gamma=True, b0_cal=0.0,
    use_bf16=False, target_batch=1024, max_batch=4096, min_gpu_batch=8, n_workers=32, timeout_us=1500,
) -> dict:
    """Lossless B580 XPU Dynamic Micro-Batcher search autopsy (same exact search tree as CPU)."""
    import torch
    from v4_model import OBS_DIM, STUDENT_256, TEACHER_512, PolicyValueNet

    device = resolve_device("auto")
    net_arch = TEACHER_512 if arch == "teacher" else STUDENT_256
    net = PolicyValueNet(net_arch, critic_mode, False).to(device)
    ckpt = torch.load(pt_path, map_location=device, weights_only=True)
    net.load_state_dict(ckpt["state_dict"])
    net.critic.eval()

    lib = C.CDLL(str(PVI_DLL))
    lib.pvi_autopsy_gpu_start.argtypes = [
        C.c_char_p, C.c_uint64, C.c_size_t, C.c_uint8,
        C.c_float, C.c_float, C.c_float, C.c_uint8,
        C.c_size_t, C.c_size_t, C.c_size_t, C.c_size_t,
    ]
    lib.pvi_autopsy_gpu_start.restype = C.c_void_p
    lib.pvi_autopsy_gpu_poll.argtypes = [C.c_void_p, C.c_void_p, C.c_size_t, C.c_uint64]
    lib.pvi_autopsy_gpu_poll.restype = C.c_size_t
    lib.pvi_autopsy_gpu_complete.argtypes = [C.c_void_p, C.c_void_p, C.c_size_t]
    lib.pvi_autopsy_gpu_finish.argtypes = [C.c_void_p, C.c_void_p]
    lib.pvi_autopsy_gpu_finish.restype = C.c_int

    obs_pin = torch.empty((max_batch, OBS_DIM), dtype=torch.float32, pin_memory=True)
    rows_pin = torch.empty((max_batch, 6), dtype=torch.float32, pin_memory=True)
    obs_gpu = torch.empty((max_batch, OBS_DIM), dtype=torch.float32, device=device)
    rows = np.zeros((episodes, 8), dtype=np.int32)

    t0 = time.perf_counter()
    job = lib.pvi_autopsy_gpu_start(
        str(pukey).encode("utf-8"), seed, episodes, search_mode,
        c_cal, b0_cal, r_min, lp_gamma,
        target_batch, max_batch, min_gpu_batch, n_workers,
    )
    assert job, "pvi_autopsy_gpu_start failed"
    try:
        with torch.no_grad():
            while True:
                n = int(lib.pvi_autopsy_gpu_poll(job, obs_pin.data_ptr(), max_batch, timeout_us))
                if n == 0:
                    break
                og = obs_gpu[:n]
                og.copy_(obs_pin[:n], non_blocking=True)
                with torch.amp.autocast(device.type if device.type != "cpu" else "cpu", dtype=torch.bfloat16, enabled=use_bf16):
                    if critic_mode == "v4":
                        out_rows = net.critic.rows(og).float()
                    else:
                        _, v, r, c, d = net.critic(og)
                        z = torch.zeros_like(v)
                        out_rows = torch.stack((v, r.sigmoid(), c.sigmoid(), d.sigmoid(), z, z), dim=-1).float()
                rows_pin[:n].copy_(out_rows, non_blocking=False)
                lib.pvi_autopsy_gpu_complete(job, rows_pin.data_ptr(), n)
    finally:
        rc = lib.pvi_autopsy_gpu_finish(job, rows.ctypes.data)
    elapsed = time.perf_counter() - t0
    assert rc == 0, f"pvi_autopsy_gpu_finish rc={rc}"
    mode_name = {0: "policy", 1: "stock_search", 2: "v3_math_search", 3: "v4_search", 4: "v43_deep_search", 5: "v45_search"}[search_mode]
    return _summarize_rows(rows, str(pukey), episodes, seed, mode_name, elapsed)


def run_autopsy(pukey: Path, episodes: int, seed: int, search_mode: int, c_cal=1., r_min=.05, lp_gamma=True, b0_cal=0.) -> dict:
    lib = C.CDLL(str(PVI_DLL))
    lib.pvi_autopsy_cpu.argtypes = [C.c_char_p, C.c_uint64, C.c_size_t, C.c_uint8, C.c_void_p, C.c_float, C.c_float, C.c_float, C.c_uint8]
    lib.pvi_autopsy_cpu.restype = C.c_int

    rows = np.zeros((episodes, 8), dtype=np.int32)
    t0 = time.perf_counter()
    rc = lib.pvi_autopsy_cpu(str(pukey).encode("utf-8"), seed, episodes, search_mode, rows.ctypes.data, c_cal, b0_cal, r_min, lp_gamma)
    elapsed = time.perf_counter() - t0
    assert rc == 0, f"pvi_autopsy_cpu rc={rc}"
    mode_name = {0: "policy", 1: "stock_search", 2: "v3_math_search", 3: "v4_search", 4: "v43_deep_search", 5: "v45_search"}[search_mode]
    return _summarize_rows(rows, str(pukey), episodes, seed, mode_name, elapsed)


def print_summary(s: dict):
    n = s["episodes"]
    print(
        f"=== AUTOPSY [{s['mode'].upper()}] n={n} seed={s['seed']} ({s['elapsed_s']:.1f}s) ===\n"
        f"Clear: {s['clear_rate']*100:.2f}% ({s['clears']}/{n}) | "
        f"Zero-Death: {s['zero_death_rate']*100:.2f}% ({s['zero_deaths']}/{n}) | "
        f"Mean R: {s['mean_round']:.2f} | Mean LP: {s['mean_lp']:.2f} | t/R: {s['turns_per_round']:.2f}\n"
        f"Reasons: {s['reasons']}"
    )
    print("Round-Band Hazard Breakdown (THEORY15-T3):")
    for b in s["bands"]:
        print(f"  {b['band']:7s} | entered={b['entered']:4d} died={b['died']:3d} ({b['hazard_pct']:5.2f}%) | END05={b['end05']:2d} END06={b['end06']:2d}")
    print("Top Death Rounds:", [(x["round"], x["deaths"], f"e05={x['end05']}") for x in s["top_death_rounds"][:8]])


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--pukey", type=str, required=True)
    p.add_argument("--episodes", type=int, default=2000)
    p.add_argument("--seed", type=int, default=20_000)
    p.add_argument("--search", action="store_true")
    p.add_argument("--c-cal", type=float, default=1.)
    p.add_argument("--b0-cal", type=float, default=0.)
    p.add_argument("--r-min", type=float, default=.05)
    p.add_argument("--lp-cond-gamma", action=argparse.BooleanOptionalAction, default=True)
    p.add_argument("--v4-search", action="store_true")
    p.add_argument("--v43-deep", action="store_true", help="THEORY19-T1: V4.3 deep R1-R11 Turn-3 intra-round settlement search")
    p.add_argument("--v45", action="store_true", help="V4.5 full solver: FamRule Bellman DP, early BoardReroll guard, R1-R9 Turn-4, lossless DAG dedup")
    p.add_argument("--math-search", action="store_true")
    p.add_argument("--gpu-search", action="store_true", help="Use B580 XPU Dynamic Micro-Batcher for search leaf eval")
    p.add_argument("--gpu-policy", action="store_true", help="Use B580 XPU Dynamic Micro-Batcher for FP32 policy autopsy")
    p.add_argument("--pt", type=str, default=None, help="Matching .pt checkpoint for --gpu-search / --gpu-policy (defaults to pukey with .pt)")
    p.add_argument("--arch", choices=["student", "teacher"], default="teacher")
    p.add_argument("--critic-mode", choices=["stock", "v4"], default="stock")
    p.add_argument("--out-json", type=str, default=None)
    p.add_argument("--compare-json", type=str, default=None, help="Compare paired e-process against baseline autopsy JSON")
    args = p.parse_args()

    mode = 5 if args.v45 else 4 if args.v43_deep else 3 if args.v4_search else 2 if args.math_search else (1 if args.search else 0)
    if not (0 < args.c_cal < float("inf") and 0 <= args.b0_cal < float("inf") and 0 < args.r_min <= 2.5 and args.episodes > 0):
        p.error("require 0 < r_min <= 2.5, positive finite c_cal, non-negative finite b0_cal and valid sample count")
    if args.gpu_search and mode > 0:
        pt_path = Path(args.pt) if args.pt else Path(args.pukey).with_suffix(".pt")
        s = run_autopsy_search_gpu(
            Path(args.pukey), pt_path, args.arch, args.critic_mode, args.episodes, args.seed,
            mode, args.c_cal, args.r_min, args.lp_cond_gamma, args.b0_cal,
        )
    elif args.gpu_policy and mode == 0:
        pt_path = Path(args.pt) if args.pt else Path(args.pukey).with_suffix(".pt")
        s = run_autopsy_policy_gpu(
            Path(args.pukey), pt_path, args.arch, args.critic_mode, args.episodes, args.seed,
        )
    else:
        s = run_autopsy(Path(args.pukey), args.episodes, args.seed, mode, args.c_cal, args.r_min, args.lp_cond_gamma, args.b0_cal)
    print_summary(s)
    if args.out_json:
        Path(args.out_json).write_text(json.dumps(s, indent=2), encoding="utf-8")
        print(f"Saved autopsy JSON -> {args.out_json}")
    if args.compare_json:
        base = json.loads(Path(args.compare_json).read_text(encoding="utf-8"))
        rep_c = paired_eprocess(base["per_ep_clear"], s["per_ep_clear"])
        rep_z = paired_eprocess(base["per_ep_zd"], s["per_ep_zd"])
        print(f"Paired e-Process Clear:      delta={rep_c.delta*100:+.2f}% (+{rep_c.plus}/-{rep_c.minus}) sign_p={rep_c.sign_p:.4g} e+={rep_c.e_plus:.2f} -> {rep_c.decision}")
        print(f"Paired e-Process Zero-Death: delta={rep_z.delta*100:+.2f}% (+{rep_z.plus}/-{rep_z.minus}) sign_p={rep_z.sign_p:.4g} e+={rep_z.e_plus:.2f} -> {rep_z.decision}")


if __name__ == "__main__":
    main()
