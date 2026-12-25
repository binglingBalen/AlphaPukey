# Certifiable Decision Optimization under Partial Information and Limited Computational Budgets

**Authors**: 冰凌Balen, Neon Astra  
**Accompanying Codebase**: `AlphaPukey` (V3 → V4 → V4.2 → V4.3)  
**Benchmark Environment**: *PUKEY GODDESS SHOT TRICK* — Ver.1.0.2 Hard 99-Round Challenge Mode  
**Full Chinese Monograph**: [certifiable-decision-optimization-zh.md](certifiable-decision-optimization-zh.md)  
**Theorem-to-Code Audit Map**: [theorem-to-code-map.md](theorem-to-code-map.md)

---

## Abstract

Long-horizon imperfect-information games under strict computational budgets expose three coupled failure modes: (1) noisy neural leaf evaluations suffer from model-level common-mode bias that breaks naive max/ensemble selection, (2) shallow lookahead misses lethal intra-round settlements in low-margin early rounds, and (3) repeated policy-value iteration (PVI) and frequent evaluation peeking cause cumulative drift, entropy blow-up, and statistical false positives. We unify five rounds of independently audited mathematical results (`THEORY15`–`THEORY19`) into an 11-chapter framework for **certifiable decision optimization**, paired with deterministic contract tests and large-scale held-out ablations (`seed = 20000+`). On 512 unseen Ver.1.0.2 Hard 99-round episodes, our V4.3 solver lifts clear rate from **96.48% (494/512)** to **98.05% (502/512)**—cutting total losses by **44.4%** with **100.00% (502/502) retention across Rounds 15–99** and zero overkill/cool-off failures.

---

## Chapter Overview & Core Audited Theorems

1. **Ch. 1 — Unified Imperfect-Information Model (`THEORY15-T1`)**: Exact chain-rule clear probability $P(S_{99})=\prod_{j=1}^{99}(1-h_j)$ without independence assumptions. Removing double-counted bust penalties eliminates exact preference reversals (e.g., Round-98 zero-LP counterexample with true regret $7/10$).
2. **Ch. 2 — Policy Differences, Shared Continuations & Joint Dominance (`THEORY19-T2`)**: Lock a single executable continuation tree via ensemble mean utility at internal `Max` nodes, then rank root actions by pairwise-difference LCB relative to the canonical greedy prior $o$:
   $$\mathrm{rank}(a) = \bar\Delta(a) - \lambda(\mathrm{LP})\cdot\mathrm{std}_k\big(U_k(a)-U_k(o)\big), \qquad \mathrm{rank}(o)=0.$$
   Immune to common-mode model offsets (exact counterexample: absolute LCB flips $71/100 < 18/25$ under offset $(-0.10, +0.10)$, while pairwise-difference LCB preserves $A$). Under residual correlation $\rho$, ensemble variance shrinks by $v_K = \rho + (1-\rho)/K$ with $K_{\mathrm{eff}} = 1/v_K$.
3. **Ch. 3 — Minimum Necessary Information & Information Relaxation (`THEORY15-T2` / `THEORY16-T2`)**: Separates public optimum $V^{\mathrm{pub}}$, perfect-information upper bound $V^{\mathrm{PI}}$, and sampling error via zero-mean non-anticipative dual penalties, forbidding frozen critics from serving as certified upper bounds.
4. **Ch. 4 — Adaptive Querying & Worst-Case Budget Bounds (`THEORY15-T1-R1`)**: Distinguishes per-leaf vs. batched GPU billing, decision certification vs. full distillation labels, motivating a two-stage cascade that concentrates heavy search exclusively on high-risk states (`R1–R14`, `LP = 0`, `R98–99`).
5. **Ch. 5 — Shared Dependencies, Deduplication & Early Stopping**: Root-local observation deduplication, lock-free multi-worker GPU micro-batching, FP32 safe-band slot-0 routing, and high-confidence `L0` early exit.
6. **Ch. 6 — Joint Extensibility & Lossless State Compression (`THEORY18-T2`)**: A default-deny **12-bit safety mask** (`trick_pair_no_prune_mask`) certifying strictly lossless action commutation in `TrickPhase` iff `mask == 0`.
7. **Ch. 7 — Long-Horizon Resource Value & Safe Policy Replacement (`THEORY17-T1` / `THEORY16-T1`)**: Exact Bellman DP for $k$ free board rerolls ($V_k = \sum_i p_i \max(u_i, V_{k-1})$) and exact policy-difference identity weighted by the new occupancy $d^{\pi'}$.
8. **Ch. 8 — Error-Controlled Finite Search (`THEORY16-T1` / `THEORY17-T2` / `THEORY19-T1`)**:
   - Analytic KL-optimal temperature $\tau^* = 2W / \ln(d/r)$ for $0 < r < d$;
   - Exact hard prior copy ($\mathrm{KL}(\pi\|\pi_0) = 0$) inside the noise zone $d_{\mathrm{gap}} \le \hat r$, using hybrid uncertainty radius $\hat r = \mathrm{clamp}(\sqrt{b_0 + (c r_{\mathrm{raw}})^2}, r_{\min}, 2.5)$;
   - Deep `R1–R11` intra-round Turn-2 → Turn-3 settlement lookahead with zero cost on `R12–R99`.
9. **Ch. 9 — Anytime-Valid Sequential Certification (`THEORY16-T3` / `THEORY17-T3`)**: Mixture paired e-process supermartingales with strict FWER allocation ($80N$ threshold for $N$ frozen candidates across 4 tests at $\alpha = 0.05$; rollbacks never reset error budget).
10. **Ch. 10 — Capacity Allocation & Long-Horizon Drift Control (`THEORY18-T3` / `THEORY19-T3`)**: LP-conditional round-entry discounting ($\gamma = 0.997$ vs. $0.990$), frozen Iter-0 champion base KL anchoring compressing 48-iteration cumulative drift factor from **$20.80$ to $2.706152$ ($7.69\times$)**, and strict high-SNR sharpening guard $\gamma \in [1.0, 1.25]$ safely below the lock-in critical threshold $\gamma^* = 1.69378889$.
11. **Ch. 11 — Empirical Ablations on *PUKEY GODDESS SHOT TRICK***:

| Variant (512 Unseen Seeds `20000..20511`) | Clear Rate | Delta vs V4.2 | Zero-Death | Mean Round | R15–99 Retention |
| --- | :---: | :---: | :---: | :---: | :---: |
| V4.2 Champion Baseline (`student_256`) | 96.48% (494/512) | — | 80.66% | 95.71 | 100.00% |
| Ablation A: `T1` Deep `R1–R11` Only | 96.88% (496/512) | +0.39% (+2) | 82.42% | 96.13 | 99.80% |
| Ablation B: `T2` $K=3$ Pairwise-LCB Only | 97.07% (497/512) | +0.59% (+3) | 78.52% | 96.42 | 99.60% |
| **Ablation C: Full V4.3 (`T1 + T2`, Student Actor)** | **98.05% (502/512)** | **+1.56% (+8)** | 79.69% | 97.15 | **100.00%** |
| Ablation D: Full V4.3 (`T1 + T2`, R1-Iter16 Actor) | 97.66% (500/512) | +1.17% (+6) | 79.69% | **97.30** | 99.40% (3 R99 drift) |
| **V4.3 R3 Final (Iter 48, Single Model Deep!)** | **98.05% (502/512)** | **+1.56% (+8)** | **85.74% (439/512)** | 97.15 | **100.00% (R10–99!)** |

`T1` (+2) and `T2` (+3) exhibit **+3 episodes of super-additive synergy** (+8 total, cutting losses by 44.4%), with measured cross-critic leaf utility correlations $\rho \in [0.9636, 0.9825]$. Across the full 48-iteration Super-Teacher PVI run with `T3` frozen base anchoring, policy entropy remained locked at `0.575–0.581` with zero late-round drift: 2,000-episode unseen pure-policy clear rate climbed monotonically from **92.30%** (R1) → **93.70%** (R2) → **94.90% (1,898/2,000) & 80.45% zero-death** (R3 Final, only 1 overkill / 0 cool-off), while single-model deep search matched our 3-model ensemble at **98.05% (502/512)** and set a record **85.74% (439/512) zero-death rate** with **100.00% (502/502) retention across Rounds 10–99** (union clear with Ablation C: **511/512 = 99.80%**).
