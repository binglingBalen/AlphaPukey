"""V4 six-band scheduler, THEORY18-R1 anti-forgetting gate, hybrid calibration, and promotion FSM."""
from fractions import Fraction
import math
import numpy as np
from v4_eprocess import paired_eprocess, epistemic_error_ucb, fit_hybrid_radius


def compute_hazard_weights(autopsy_bands, alpha=0.65, eps=0.005):
    if len(autopsy_bands) != 6 or not 0 <= alpha <= 1 or not eps > 0:
        raise ValueError("six bands, 0 <= alpha <= 1 and eps > 0 required")
    counts = np.asarray([(b["died"], b["entered"]) for b in autopsy_bands], dtype=float)
    d, n = counts.T
    if not np.isfinite(counts).all() or (d < 0).any() or (d > n).any():
        raise ValueError("invalid autopsy counts")
    h = d / np.maximum(1, n) + eps
    return np.asarray((1-alpha)/6 + alpha*h/h.sum(), dtype=np.float32)


def damped_hazard_weights(autopsy_bands, prev_weights=None, late_floor=0.08, damping=0.5, alpha=0.65, eps=0.005):
    """
    THEORY18-T3 + R1 anti-forgetting damped hazard curriculum:
    Enforces a minimum late-band quota (`late_floor` on bands 2..5) and EMA damping against
    the 2-cycle oscillation proven in THEORY18-T3 L2354.
    """
    if not (0.0 <= late_floor <= 0.24) or not (0.0 <= damping <= 1.0):
        raise ValueError("late_floor in [0, 0.24] and damping in [0, 1] required")
    raw = compute_hazard_weights(autopsy_bands, alpha=alpha, eps=eps).astype(np.float64)
    mins = np.array([0.0, 0.0, late_floor, late_floor, late_floor, late_floor], dtype=np.float64)
    floored = np.maximum(raw, mins)
    extra = float((floored - raw).sum())
    surplus = float(np.maximum(0.0, raw - mins).sum())
    if extra > 0.0 and surplus > 1e-12:
        scale = max(0.0, surplus - extra) / surplus
        mask = raw > mins
        floored[mask] = mins[mask] + (raw[mask] - mins[mask]) * scale
    if prev_weights is not None:
        prev = np.asarray(prev_weights, dtype=np.float64)
        if prev.shape != (6,) or not np.isfinite(prev).all() or (prev < 0).any():
            raise ValueError("invalid prev_weights")
        out = damping * prev + (1.0 - damping) * floored
    else:
        out = floored
    out /= out.sum()
    return out.astype(np.float32)


def from_counts(counts):
    n, *deaths = counts.tolist()
    bands = []
    for d in deaths:
        bands.append(dict(entered=n, died=d))
        n -= d
    return compute_hazard_weights(bands)


def from_counts_safe(counts, prev_weights=None, late_floor=0.08, damping=0.5):
    n, *deaths = counts.tolist()
    bands = []
    for d in deaths:
        bands.append(dict(entered=n, died=d))
        n -= d
    return damped_hazard_weights(bands, prev_weights=prev_weights, late_floor=late_floor, damping=damping)


def anti_forgetting_bounds(h_ref, deltas, rho_target=None):
    """
    THEORY18-R1 L2414-2423 exact per-factor non-negative truncated anti-forgetting lower bounds:
      L_abs = prod_i max(0, 1 - H_i - delta_i)
      L_rel = prod_i max(0, 1 - delta_i / (1 - H_i))  (REJECTED if any H_i == 1, incl. 0/0).
    Uses exact Fraction arithmetic so boundary equality and 0/0 rejection are bit-exact.
    """
    if not h_ref or len(h_ref) != len(deltas):
        raise ValueError("non-empty matched h_ref and deltas required")
    H = []
    D = []
    for h, d in zip(h_ref, deltas):
        if isinstance(h, float) and not math.isfinite(h):
            raise ValueError("non-finite H_ref")
        if isinstance(d, float) and not math.isfinite(d):
            raise ValueError("non-finite delta")
        hf = h if isinstance(h, Fraction) else Fraction(str(h))
        df = d if isinstance(d, Fraction) else Fraction(str(d))
        if hf < 0 or hf > 1 or df < 0:
            raise ValueError("require H_i in [0, 1] and delta_i >= 0")
        H.append(hf)
        D.append(df)
    p0 = Fraction(1)
    l_abs = Fraction(1)
    for hf, df in zip(H, D):
        p0 *= (1 - hf)
        l_abs *= max(Fraction(0), 1 - hf - df)
    if p0 == 0:
        return dict(p0=Fraction(0), l_abs=l_abs, l_rel=None, certified=False, status="REJECT_ZERO_REF")
    l_rel = Fraction(1)
    for hf, df in zip(H, D):
        l_rel *= max(Fraction(0), 1 - df / (1 - hf))
    assert l_rel == l_abs / p0
    if rho_target is None:
        return dict(p0=p0, l_abs=l_abs, l_rel=l_rel, certified=None, status="OK")
    rho = rho_target if isinstance(rho_target, Fraction) else Fraction(str(rho_target))
    ok = l_rel >= rho
    return dict(p0=p0, l_abs=l_abs, l_rel=l_rel, certified=ok, status="CERTIFIED" if ok else "UNDECIDED")


def power_law_budget_check(A, B, kappa, rho_exp, h_ref, deltas, q_min_explore, q_max, budget=Fraction(1)):
    """
    THEORY18-R1 L2423 curriculum engineering admission gate:
    Checks kappa_i > 0, B_i > 0, rho_i > 0, probability-domain thresholds, irreducible floor
    feasibility, and total minimum budget <= budget.
    """
    m = len(A)
    if m == 0 or any(len(x) != m for x in (B, kappa, rho_exp, h_ref, deltas, q_min_explore, q_max)):
        return dict(feasible=False, reason="DIMENSION_MISMATCH")
    B_tot = budget if isinstance(budget, Fraction) else Fraction(str(budget))
    if B_tot <= 0:
        return dict(feasible=False, reason="INVALID_BUDGET")
    q_mins = []
    for i in range(m):
        ai = Fraction(str(A[i]))
        bi = Fraction(str(B[i]))
        ki = Fraction(str(kappa[i]))
        ri = Fraction(str(rho_exp[i]))
        hi = Fraction(str(h_ref[i]))
        di = Fraction(str(deltas[i]))
        qlo = Fraction(str(q_min_explore[i]))
        qhi = Fraction(str(q_max[i]))
        if ki <= 0 or bi <= 0 or ri <= 0 or ai < 0 or hi < 0 or hi > 1 or di < 0 or qlo < 0 or qhi < qlo:
            return dict(feasible=False, reason=f"INVALID_PARAM_SEG_{i}")
        thresh = hi + di
        if thresh >= 1:
            q_risk = Fraction(0)
        elif ai == 0:
            q_risk = Fraction(0)
        else:
            # Solve A_i / (kappa_i * q + B_i)^rho_i <= thresh (supports rho_i == 1 exact Fraction, else float pow)
            if thresh <= 0:
                return dict(feasible=False, reason=f"IRREDUCIBLE_INFEASIBLE_SEG_{i}")
            if ri == 1:
                q_risk = max(Fraction(0), (ai / thresh - bi) / ki)
            else:
                val = (float(ai) / float(thresh)) ** (1.0 / float(ri)) - float(bi)
                q_risk = max(Fraction(0), Fraction(str(round(val / float(ki), 12))))
        req = max(qlo, q_risk)
        if req > qhi:
            return dict(feasible=False, reason=f"SEG_CAP_EXCEEDED_{i}")
        q_mins.append(req)
    total_min = sum(q_mins, Fraction(0))
    if total_min > B_tot:
        return dict(feasible=False, reason="BUDGET_EXCEEDED", q_mins=q_mins, total_min=total_min)
    return dict(feasible=True, reason="FEASIBLE", q_mins=q_mins, total_min=total_min)


def late_band_retention_ok(champ, cand, max_drop=0.005):
    """
    V4.2 Guardrail #4 (THEORY18-R1): verify R15-R99 conditional survival does not degrade
    beyond `max_drop` when early-round focus / hindsight replay is active.
    """
    if not champ or not cand or "bands" not in champ or "bands" not in cand:
        return True, None, None
    cb, nb = champ["bands"], cand["bands"]
    if len(cb) < 6 or len(nb) < 6:
        return True, None, None
    c_ent, n_ent = int(cb[2].get("entered", 0)), int(nb[2].get("entered", 0))
    if c_ent <= 0 or n_ent <= 0:
        return True, None, None
    c_surv = int(champ["clears"]) / c_ent
    n_surv = int(cand["clears"]) / n_ent
    return (n_surv >= c_surv - max_drop), c_surv, n_surv


def promotion(champ, cand, old_cliff, new_cliff):
    def report(key):
        a, b = champ[key], cand[key]
        if not a or len(a) != len(b) or not set(a+b) <= {0,1}:
            raise ValueError("invalid pair data")
        return paired_eprocess(a, b)
    if any(champ[k] != cand[k] for k in ("seed", "mode", "episodes")):
        raise ValueError("mismatched pair cohort")
    c, d = report("per_ep_clear"), report("per_ep_zd")
    if c.n_pairs != d.n_pairs or c.n_pairs != cand["episodes"]:
        raise ValueError("incomplete cohort")
    cliff_ok = old_cliff is not None and new_cliff is not None and (
        new_cliff["rescue_clear"] - old_cliff["rescue_clear"] >= -.015)
    if c.e_minus >= 10:
        status = "ROLLBACK"
    elif c.e_plus >= 10 or (c.e_minus < 2 and d.e_plus >= 10 and cliff_ok):
        status = "PROMOTE"
    else:
        status = "HOLD"
    return status, dict(clear_plus=c.e_plus, clear_minus=c.e_minus, nd_plus=d.e_plus)


def calibrate(rows, previous):
    # Legacy multiplicative wrapper preserved for #01b parity tests.
    rows = np.asarray(rows, dtype=np.float64)
    if rows.size == 0:
        return previous, 0, None
    rows = rows[~np.isnan(rows).all(1)]
    if not np.isfinite(rows).all():
        raise ValueError("non-finite paired returns")
    if len(rows) < 16:
        return previous, len(rows), None
    v, a, b, sigma = rows.T
    _, radius = epistemic_error_ucb(v+2, a+2, b+2, span=72.8)
    rms = float(np.sqrt(np.mean(sigma**2)))
    if rms <= 1e-9:
        raise ValueError("degenerate twin heads")
    clamped = min(4.0, max(0.25, radius / rms))
    return 0.5 * previous + 0.5 * clamped, len(rows), radius


def calibrate_hybrid(rows, prev_c, prev_b0=0.0):
    """THEORY17-T2 + R1 hybrid (c_cal, b0_cal) calibration using predictable-center Empirical Bernstein UCB."""
    rows = np.asarray(rows, dtype=np.float64)
    if rows.size == 0:
        return prev_c, prev_b0, 0, None
    rows = rows[~np.isnan(rows).all(1)]
    if not np.isfinite(rows).all():
        raise ValueError("non-finite paired returns")
    if len(rows) < 16:
        return prev_c, prev_b0, len(rows), None
    v, a, b, sigma = rows.T
    return fit_hybrid_radius((v + 2).tolist(), (a + 2).tolist(), (b + 2).tolist(), sigma.tolist(),
                             prev_c=prev_c, prev_b0=prev_b0, span=72.8, min_pairs=16)


def add_options(parser):
    parser.add_argument("--ablate-zero-v4-obs", action="store_true")
    parser.add_argument("--critic-mode", choices=["stock","v4"], default="v4")
    parser.add_argument("--lp-cond-gamma", action="store_true")
    parser.add_argument("--hazard-curriculum", action="store_true")
    parser.add_argument("--damped-curriculum", action="store_true",
                        help="THEORY18-T3+R1 damped anti-forgetting hazard curriculum (late floor + EMA)")
    parser.add_argument("--smoke", action="store_true")
