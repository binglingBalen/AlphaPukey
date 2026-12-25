"""
Original Math-Seat Statistical & Calibration Toolkit (THEORY16-T1, THEORY16-T3, THEORY17-T2).
Provides:
  1. Anytime-valid paired e-process (`paired_eprocess`) for same-seed A/B search & model comparison
     (Beta-Binomial mixture martingale over discordant pairs, FWER-safe via alpha-spending).
  2. Exact conditional two-sided sign test (`exact_sign_test_p`) and paired Wilson delta summary.
  3. Paired-rollout unbiased epistemic Critic error U-statistic & Empirical Bernstein UCB
     (`epistemic_error_ucb`, THEORY17-T2) + conservative optimal KL temperature
     `tau_star = 2 * W / log(d / r)` with `r >= d` safe fallback gate (THEORY16-T1).
"""

from dataclasses import dataclass, field
from fractions import Fraction
import math
from typing import Any, Iterable, Sequence


def _log_binom_pmf(k: int, n: int, p: float) -> float:
    if p <= 0.0:
        return 0.0 if k == 0 else float("-inf")
    if p >= 1.0:
        return 0.0 if k == n else float("-inf")
    return math.lgamma(n + 1) - math.lgamma(k + 1) - math.lgamma(n - k + 1) + k * math.log(p) + (n - k) * math.log(1.0 - p)


def exact_sign_test_p(plus: int, minus: int) -> float:
    """Exact two-sided binomial sign test p-value conditional on discordant pairs m = plus + minus."""
    m = plus + minus
    if m == 0:
        return 1.0
    k = min(plus, minus)
    # Sum exact probabilities in log-space for numerical stability up to large m
    log_p = [_log_binom_pmf(i, m, 0.5) for i in range(k + 1)]
    mx = max(log_p)
    tail = math.exp(mx) * sum(math.exp(x - mx) for x in log_p)
    return min(1.0, 2.0 * tail)


def _log_mix_e_directional(wins: int, losses: int, grid: Sequence[float]) -> float:
    """Log e-value for H0: theta <= 0.5 vs H1: theta > 0.5 using uniform mixture over `grid`."""
    m = wins + losses
    if m == 0:
        return 0.0
    # Under H0 worst-case boundary theta = 0.5: likelihood ratio is 2^m * theta^w * (1-theta)^l
    log_terms = [
        m * math.log(2.0) + wins * math.log(th) + losses * math.log(1.0 - th)
        for th in grid
    ]
    mx = max(log_terms)
    return mx + math.log(sum(math.exp(x - mx) for x in log_terms) / len(grid))


@dataclass(frozen=True)
class PairedEvalReport:
    n_pairs: int
    n_unresolved: int
    rate_a: float
    rate_b: float
    delta: float
    plus: int   # B won, A lost
    minus: int  # A won, B lost
    sign_p: float
    e_plus: float     # Anytime-valid e-value for B > A (reject H0 at >= 1/alpha)
    e_minus: float    # Anytime-valid e-value for A > B
    e_two_sided: float
    decision: str     # "B_WINS", "A_WINS", or "INCONCLUSIVE"
    alpha: float


def paired_eprocess(
    outcomes_a: Sequence[int],
    outcomes_b: Sequence[int],
    alpha: float = 0.05,
    n_unresolved: int = 0,
    theta_grid: Sequence[float] = (0.55, 0.60, 0.65, 0.70, 0.75, 0.80, 0.85, 0.90),
) -> PairedEvalReport:
    """
    Anytime-valid paired sequential e-process (THEORY16-T3).
    Valid at ANY stopping time without p-hacking inflation; if `n_unresolved > 0`, applies
    the conservative worst-case envelope (assuming all unresolved pairs could favor the rival).
    """
    assert len(outcomes_a) == len(outcomes_b), "paired sequences must have equal length"
    n = len(outcomes_a)
    plus = sum(1 for a, b in zip(outcomes_a, outcomes_b) if b > a)
    minus = sum(1 for a, b in zip(outcomes_a, outcomes_b) if a > b)
    rate_a = sum(outcomes_a) / max(n, 1)
    rate_b = sum(outcomes_b) / max(n, 1)

    # Conservative envelope under unresolved pairs (THEORY16-T3)
    log_ep = _log_mix_e_directional(plus, minus + n_unresolved, theta_grid)
    log_em = _log_mix_e_directional(minus, plus + n_unresolved, theta_grid)
    e_plus = math.exp(min(log_ep, 500.0))
    e_minus = math.exp(min(log_em, 500.0))
    e_two = 0.5 * (e_plus + e_minus)
    thresh = 1.0 / alpha
    if 0.5 * e_plus >= thresh:
        dec = "B_WINS"
    elif 0.5 * e_minus >= thresh:
        dec = "A_WINS"
    else:
        dec = "INCONCLUSIVE"

    return PairedEvalReport(
        n_pairs=n,
        n_unresolved=n_unresolved,
        rate_a=rate_a,
        rate_b=rate_b,
        delta=rate_b - rate_a,
        plus=plus,
        minus=minus,
        sign_p=exact_sign_test_p(plus, minus),
        e_plus=e_plus,
        e_minus=e_minus,
        e_two_sided=e_two,
        decision=dec,
        alpha=alpha,
    )


def epistemic_error_ucb(
    v_hat: Sequence[float],
    y1: Sequence[float],
    y2: Sequence[float],
    delta: float = 0.05,
    span: float = 1.0,
) -> tuple[float, float]:
    """
    Unbiased paired-rollout epistemic MSE U-statistic & Empirical Bernstein UCB (THEORY17-T2).
    For independent rollouts Y^(1), Y^(2) from the same state s with E[Y|s] = Q*(s):
      E[(v_hat - Y1)(v_hat - Y2) | s] = (v_hat - Q*)^2  (exact separation of epistemic vs aleatoric!)
    Returns (mse_hat, r_ucb) where r_ucb = sqrt(max(0, mse_ucb)).
    """
    n = len(v_hat)
    assert n == len(y1) == len(y2) and n >= 2
    zs = [(v - a) * (v - b) for v, a, b in zip(v_hat, y1, y2)]
    mean_z = sum(zs) / n
    var_z = sum((z - mean_z) ** 2 for z in zs) / (n - 1)
    # Range of z = (v - y1)(v - y2) for v, y in [0, span] is [-span^2/4, span^2] -> width 1.25*span^2
    b_width = 1.25 * (span ** 2)
    log_term = math.log(2.0 / delta)
    rad = math.sqrt(2.0 * var_z * log_term / n) + (7.0 * b_width * log_term) / (3.0 * (n - 1))
    mse_ucb = max(0.0, mean_z + rad)
    return mean_z, math.sqrt(mse_ucb)


def optimal_kl_tau(d_gap: float, r_err: float, value_scale: float = 1.0) -> float | None:
    """
    Conservative optimal KL temperature (THEORY16-T1):
      tau* = 2 * W / log(d / r)  when d > r > 0, else None (safe fallback to prior pi_0!).
    """
    if d_gap <= 0.0 or r_err >= d_gap:
        return None
    r_eff = max(r_err, 1e-9)
    return (2.0 * value_scale) / math.log(d_gap / r_eff)


def epistemic_mse_bernstein_ucb(
    v_hat: Sequence[float],
    y1: Sequence[float],
    y2: Sequence[float],
    delta: float = 0.05,
    span: float = 72.8,
) -> tuple[float, float]:
    """
    THEORY17-T2 + THEORY17-R1 L1927-1933 fixed-design predictable-center Empirical Bernstein UCB
    over exact normalized domain X_i = Z_i / span^2 in [-1/4, 1], L = 5/4, psi(lam) = -log(1-lam)-lam.
    Evaluates a fixed finite betting grid with exact Bonferroni split and returns (mse_hat, r_ucb).
    """
    n = len(v_hat)
    assert n == len(y1) == len(y2) and n >= 2 and span > 0.0 and 0.0 < delta < 1.0
    inv_s2 = 1.0 / (span * span)
    xs = [max(-0.25, min(1.0, ((v - a) * (v - b)) * inv_s2)) for v, a, b in zip(v_hat, y1, y2)]
    mean_x = sum(xs) / n
    # Predictable running-mean center a_i (strictly F_{i-1}-measurable, clipped to [-1/4, 1]).
    L = 1.25
    sum_sq = 0.0
    run_sum = 0.0
    for i, x in enumerate(xs):
        a_i = 0.0 if i == 0 else max(-0.25, min(1.0, run_sum / i))
        d = (x - a_i) / L
        sum_sq += d * d
        run_sum += x
    lam_grid = (0.10, 0.25, 0.45, 0.65, 0.80)
    log_term = math.log(len(lam_grid) / delta)
    best_x_ucb = 1.0
    for lam in lam_grid:
        psi = -math.log(1.0 - lam) - lam
        bound_x = mean_x + (L / (lam * n)) * (log_term + psi * sum_sq)
        if bound_x < best_x_ucb:
            best_x_ucb = bound_x
    mse_hat = mean_x * span * span
    mse_ucb = max(0.0, min(1.0, best_x_ucb) * span * span)
    return mse_hat, math.sqrt(mse_ucb)


def fit_hybrid_radius(
    v_hat: Sequence[float],
    y1: Sequence[float],
    y2: Sequence[float],
    sigma: Sequence[float],
    prev_c: float = 1.0,
    prev_b0: float = 0.0,
    delta: float = 0.05,
    span: float = 72.8,
    min_pairs: int = 16,
) -> tuple[float, float, int, float | None]:
    """
    THEORY17-T2 + R1 additive-multiplicative hybrid radius calibration:
      r(s) = clamp(sqrt(b0_cal + (c_cal * r_raw)^2), r_min, 2.5).
    Prevents collapse on zero-disagreement common-mode bias states (`r_raw -> 0`).
    Returns (new_c_cal, new_b0_cal, n_valid, ucb_or_none).
    """
    n = len(v_hat)
    if n < min_pairs:
        return prev_c, prev_b0, n, None
    _, r_ucb = epistemic_mse_bernstein_ucb(v_hat, y1, y2, delta=delta, span=span)
    sig2 = [s * s for s in sigma]
    rms = math.sqrt(sum(sig2) / n)
    if rms <= 1e-9:
        # Degenerate zero-disagreement heads: keep c_cal and absorb common-mode floor into b0_cal.
        b0_tgt = min(4.0, max(0.0, r_ucb * r_ucb))
        return prev_c, 0.5 * prev_b0 + 0.5 * b0_tgt, n, r_ucb
    c_tgt = min(4.0, max(0.25, r_ucb / rms))
    b0_tgt = 0.0
    # Estimate common-mode residual from low-disagreement half when enough pairs exist.
    order = sorted(range(n), key=lambda i: sigma[i])
    half = n // 2
    if half >= 8:
        lo = order[:half]
        _, r_lo = epistemic_mse_bernstein_ucb(
            [v_hat[i] for i in lo],
            [y1[i] for i in lo],
            [y2[i] for i in lo],
            delta=min(0.25, delta),
            span=span,
        )
        l_lo = sum(sig2[i] for i in lo) / half
        resid = r_lo * r_lo - (c_tgt * c_tgt) * l_lo
        if resid > 0.0 and l_lo < 0.25 * rms * rms:
            b0_tgt = min(2.25, resid)
    if c_tgt >= 4.0 and r_ucb * r_ucb > 16.0 * rms * rms:
        b0_tgt = max(b0_tgt, min(2.25, r_ucb * r_ucb - 16.0 * rms * rms))
    return 0.5 * prev_c + 0.5 * c_tgt, 0.5 * prev_b0 + 0.5 * b0_tgt, n, r_ucb


# ---------------------------------------------------------------------------
# THEORY17-T3 + THEORY17-R1 Exact 5-API Arbitrary-Correlation FWER e-Process
# (Zero third-party deps; exact integer/Fraction comparisons)
# ---------------------------------------------------------------------------

T17_LAMBDAS: tuple[Fraction, ...] = tuple(Fraction(j, 32) for j in (1, 2, 4, 8, 16, 24))


@dataclass(frozen=True)
class TestSpec:
    family_id: str
    test_id: str
    locked_candidate: str
    locked_baseline: str
    endpoint: str
    direction: str          # "plus" | "minus" | "two_sided"
    margin: Fraction        # z in (-1, 1)
    pool_plan: str
    root_order_id: str
    alpha: Fraction
    weight: Fraction
    max_pairs: int
    looks: tuple[int, ...]
    spending_mode: str      # "fixed_family" | "online_inverse_square" | "exploratory"
    reuse_class: str        # "fresh_unseen" | "reused_exploratory"
    threshold: Fraction


@dataclass
class PrefixCounts:
    n: int = 0
    both_win: int = 0
    both_lose: int = 0
    plus: int = 0           # armA (candidate) won, armB (baseline) lost
    minus: int = 0          # armB (baseline) won, armA (candidate) lost
    unresolved: int = 0
    cost_a: Fraction = Fraction(0)
    cost_b: Fraction = Fraction(0)


@dataclass
class FamilyLedger:
    specs: dict[str, TestSpec] = field(default_factory=dict)
    family_used_weight: dict[str, Fraction] = field(default_factory=dict)
    seen_identity: set[tuple[str, str, str, str, str]] = field(default_factory=set)
    pairs: dict[str, dict[int, tuple[str, int | None, int | None, int, Fraction, Fraction]]] = field(default_factory=dict)
    first_crossing: dict[str, tuple[int, str]] = field(default_factory=dict)


def _exact_t17_evalue(
    plus: int, minus: int, ties: int, margin: Fraction = Fraction(0)
) -> Fraction:
    """Exact THEORY17-T3 L1587-1589 one-sided mixture e-value in pure Fraction."""
    if plus == 0 and minus == 0 and (margin == 0 or ties == 0):
        return Fraction(1)
    denom = Fraction(1) + margin
    total = Fraction(0)
    for lam in T17_LAMBDAS:
        f_plus = Fraction(1) + lam * (Fraction(1) - margin) / denom
        f_minus = Fraction(1) + lam * (Fraction(-1) - margin) / denom
        f_tie = Fraction(1) - lam * margin / denom
        if f_plus <= 0 or f_minus <= 0 or f_tie <= 0:
            continue
        term = (f_plus ** plus) * (f_minus ** minus) * (f_tie ** ties)
        total += term
    return total / Fraction(len(T17_LAMBDAS))


def register(
    ledger: FamilyLedger,
    family_id: str,
    test_id: str,
    locked_candidate: str,
    locked_baseline: str,
    endpoint: str,
    direction: str = "plus",
    margin: Fraction | float = Fraction(0),
    pool_plan: str = "paired_fixed",
    root_order_id: str = "default",
    alpha_num: int = 1,
    alpha_den: int = 20,
    weight_num: int = 1,
    weight_den: int = 1,
    max_pairs: int = 256,
    looks: Sequence[int] = (),
    spending_mode: str = "fixed_family",
    reuse_class: str = "fresh_unseen",
) -> TestSpec | str:
    """API 1/5 (THEORY17-R1 L1903): Lock version, family alpha budget, and reject duplicate reuse."""
    if not family_id or not test_id or test_id in ledger.specs:
        return "REJECT"
    if alpha_num <= 0 or alpha_den <= 0 or weight_num <= 0 or weight_den <= 0 or max_pairs <= 0:
        return "REJECT"
    if direction not in ("plus", "minus", "two_sided"):
        return "REJECT"
    alpha = Fraction(alpha_num, alpha_den)
    weight = Fraction(weight_num, weight_den)
    z = margin if isinstance(margin, Fraction) else Fraction(str(margin))
    if not (Fraction(0) < alpha < Fraction(1)) or not (Fraction(-1) < z < Fraction(1)):
        return "REJECT"
    ident = (family_id, locked_candidate, locked_baseline, endpoint, root_order_id)
    if ident in ledger.seen_identity:
        return "REJECT"
    used = ledger.family_used_weight.get(family_id, Fraction(0))
    if used + weight > Fraction(1):
        return "REJECT"
    eff_alpha = alpha * weight * (Fraction(1, 2) if direction == "two_sided" else Fraction(1))
    thresh = Fraction(1) / eff_alpha
    spec = TestSpec(
        family_id=family_id,
        test_id=test_id,
        locked_candidate=locked_candidate,
        locked_baseline=locked_baseline,
        endpoint=endpoint,
        direction=direction,
        margin=z,
        pool_plan=pool_plan,
        root_order_id=root_order_id,
        alpha=alpha,
        weight=weight,
        max_pairs=max_pairs,
        looks=tuple(sorted(set(looks))),
        spending_mode=spending_mode,
        reuse_class=reuse_class,
        threshold=thresh,
    )
    ledger.specs[test_id] = spec
    ledger.family_used_weight[family_id] = used + weight
    ledger.seen_identity.add(ident)
    ledger.pairs[test_id] = {}
    return spec


def ingest(
    ledger: FamilyLedger,
    spec: TestSpec,
    pair_index: int,
    root_id: str,
    arm_a: int | None,
    arm_b: int | None,
    known_at: int = 0,
    cost_a: Fraction | int | float = 0,
    cost_b: Fraction | int | float = 0,
) -> tuple[PrefixCounts, int, tuple[Fraction, Fraction]] | str:
    """API 2/5 (THEORY17-R1 L1903): Idempotent per-pair ingestion with conflict detection."""
    if spec.test_id not in ledger.specs or pair_index < 0 or pair_index >= spec.max_pairs:
        return "CONFLICT"
    if arm_a not in (None, 0, 1) or arm_b not in (None, 0, 1):
        return "CONFLICT"
    ca = cost_a if isinstance(cost_a, Fraction) else Fraction(str(cost_a))
    cb = cost_b if isinstance(cost_b, Fraction) else Fraction(str(cost_b))
    store = ledger.pairs[spec.test_id]
    rec = (root_id, arm_a, arm_b, int(known_at), ca, cb)
    if pair_index in store:
        old = store[pair_index]
        if old[0] != root_id:
            return "CONFLICT"
        # Allow upgrading unresolved (None) to resolved, reject contradicting resolved values.
        if (old[1] is not None and arm_a is not None and old[1] != arm_a) or (
            old[2] is not None and arm_b is not None and old[2] != arm_b
        ):
            return "CONFLICT"
        if old != rec and (old[1] is None or old[2] is None):
            store[pair_index] = (
                root_id,
                arm_a if arm_a is not None else old[1],
                arm_b if arm_b is not None else old[2],
                max(old[3], int(known_at)),
                max(old[4], ca),
                max(old[5], cb),
            )
    else:
        store[pair_index] = rec

    counts = PrefixCounts()
    max_idx = max(store.keys()) if store else -1
    for idx in range(max_idx + 1):
        counts.n += 1
        if idx not in store:
            counts.unresolved += 1
            continue
        _, a, b, _, c_a, c_b = store[idx]
        counts.cost_a += c_a
        counts.cost_b += c_b
        if a is None or b is None:
            counts.unresolved += 1
        elif a == 1 and b == 1:
            counts.both_win += 1
        elif a == 0 and b == 0:
            counts.both_lose += 1
        elif a == 1 and b == 0:
            counts.plus += 1
        else:
            counts.minus += 1
    return counts, counts.unresolved, (counts.cost_a, counts.cost_b)


def bound(spec: TestSpec, counts: PrefixCounts, ledger: FamilyLedger | None = None) -> dict[str, Any]:
    """API 3/5 (THEORY17-R1 L1903): Exact Fraction conservative e-bounds under unresolved pairs."""
    ties = counts.both_win + counts.both_lose
    e_low_plus = _exact_t17_evalue(counts.plus, counts.minus + counts.unresolved, ties, spec.margin)
    e_low_minus = _exact_t17_evalue(counts.minus, counts.plus + counts.unresolved, ties, -spec.margin)
    n_den = max(1, counts.n)
    emp_lo = Fraction(counts.plus - counts.minus - counts.unresolved, n_den)
    emp_hi = Fraction(counts.plus - counts.minus + counts.unresolved, n_den)
    fc = ledger.first_crossing.get(spec.test_id) if ledger is not None else None
    if ledger is not None and fc is None and spec.reuse_class == "fresh_unseen":
        if e_low_plus >= spec.threshold:
            fc = (counts.n, "PASS_DIRECTION")
            ledger.first_crossing[spec.test_id] = fc
        elif e_low_minus >= spec.threshold:
            fc = (counts.n, "STOP_LOSS")
            ledger.first_crossing[spec.test_id] = fc
    return {
        "E_low_plus": e_low_plus,
        "E_low_minus": e_low_minus,
        "threshold": spec.threshold,
        "empirical_delta_interval": (emp_lo, emp_hi),
        "first_crossing": fc,
    }


def decide(spec: TestSpec, counts: PrefixCounts, ledger: FamilyLedger) -> str:
    """API 4/5 (THEORY17-R1 L1903): Budget-aware anytime-valid decision locking first_crossing."""
    if spec.test_id not in ledger.specs:
        return "INVALID"
    if spec.reuse_class != "fresh_unseen":
        return "EXPLORATORY_ONLY"
    b = bound(spec, counts, ledger)
    fc = b["first_crossing"]
    if fc is not None:
        return fc[1]
    if counts.n >= spec.max_pairs and counts.unresolved == 0:
        return "INCONCLUSIVE"
    return "HOLD"


def bridge18(
    spec: TestSpec,
    simultaneous_envelope: dict[str, Any] | None,
) -> tuple[Fraction, Fraction] | str:
    """
    API 5/5 (THEORY17-T3 L1745-1752 & L1768): Exact R18 -> R99 conversion envelope:
      Delta_99 in [Delta_18 - s_A * u_A + s_B * l_B,  Delta_18 - s_A * l_A + s_B * u_B].
    Returns 'EARLY_ONLY' if verified simultaneous tail bounds are missing or invalid.
    """
    if not simultaneous_envelope:
        return "EARLY_ONLY"
    req = ("delta_18", "s_a", "s_b", "l_a", "u_a", "l_b", "u_b")
    if any(k not in simultaneous_envelope for k in req):
        return "EARLY_ONLY"
    f = lambda k: (
        simultaneous_envelope[k]
        if isinstance(simultaneous_envelope[k], Fraction)
        else Fraction(str(simultaneous_envelope[k]))
    )
    d18, sa, sb, la, ua, lb, ub = (f(k) for k in req)
    if not (0 <= sa <= 1 and 0 <= sb <= 1 and 0 <= la <= ua <= 1 and 0 <= lb <= ub <= 1):
        return "EARLY_ONLY"
    lo = d18 - sa * ua + sb * lb
    hi = d18 - sa * la + sb * ub
    return (lo, hi)


if __name__ == "__main__":
    # Self-test verifying THEORY16-T3, THEORY17-T2, THEORY17-T3 & THEORY17-R1 invariants
    rep = paired_eprocess([1]*200 + [0]*56, [1]*200 + [1]*16 + [0]*40)
    assert rep.plus == 16 and rep.minus == 0 and rep.decision == "B_WINS", rep
    rep0 = paired_eprocess([1]*200 + [0]*56, [1]*200 + [0]*56)
    assert rep0.decision == "INCONCLUSIVE" and rep0.e_two_sided == 1.0, rep0
    assert optimal_kl_tau(0.05, 0.06) is None
    assert abs(optimal_kl_tau(0.20, 0.05, 1.0) - 2.0 / math.log(4.0)) < 1e-12

    # THEORY17-T3 L1774 exact minimal vectors: K=2 (thresh=40) & K=4 (thresh=80)
    led = FamilyLedger()
    s2 = register(led, "fam2", "arm1", "candA", "base", "clear", weight_num=1, weight_den=2)
    assert isinstance(s2, TestSpec) and s2.threshold == Fraction(40)
    assert decide(s2, PrefixCounts(n=8, plus=8), led) == "HOLD"
    assert decide(s2, PrefixCounts(n=12, plus=10, unresolved=2), led) == "HOLD"
    assert decide(s2, PrefixCounts(n=10, plus=10), led) == "PASS_DIRECTION"
    s4 = register(led, "fam4", "arm4", "candB", "base", "clear", weight_num=1, weight_den=4)
    assert isinstance(s4, TestSpec) and s4.threshold == Fraction(80)
    assert decide(s4, PrefixCounts(n=10, plus=10), led) == "HOLD"
    assert decide(s4, PrefixCounts(n=11, plus=11), led) == "PASS_DIRECTION"
    # THEORY17-T3 L1749 bridge18 exact Fraction check
    iv = bridge18(s2, dict(delta_18="0.005", s_a="0.965", s_b="0.960", l_a="0", u_a="0.007", l_b="0", u_b="0.007"))
    assert iv == (Fraction(-351, 200000), Fraction(293, 25000)), iv
    print("v4_eprocess.py self-test PASSED:", rep, "bridge18=", iv)
