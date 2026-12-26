use std::collections::HashMap;
use std::hash::{BuildHasherDefault, Hasher};

use pukey_sim::action::CardKind;
use pukey_sim::data::NUM_DRINKS;
use pukey_sim::state::TRICK_DOPING;
use pukey_sim::{
    Action, ChallengeState, GLOBAL_DIM, GameData, NUM_ACTIONS, OBS_DIM, Phase, ROUND_TURN_GAMMA,
    Rng, SLOT_DIM, SLOT_FIRST_PICK_OFFSET, SLOT_INTACT_OFFSET, SLOT_P_BUST_OFFSET,
};

use crate::cpu_infer::CpuNet;
use crate::select_greedy_action;

/// Inference backend trait implemented by both LibTorch-free `CpuNet` (`&CpuNet`) and
/// CUDA-Graph `EvalBackend` in `pukey-ai`.
pub trait SearchBackend: Copy {
    fn has_twin(self) -> bool { false }
    fn v4_rows(self, _obs: &[f32], _rows: &mut [[f32;6]]) {
        unreachable!("V4 requires CpuNet")
    }
    /// THEORY19-T2: number of heterogeneous Critics in ensemble (1 = single-model default).
    fn ensemble_k(self) -> usize { 1 }
    /// THEORY19-T2: evaluate `n` leaf observations across all `k` Critics -> `out_rows` of len `n * k`
    /// laid out in row-major `[leaf_idx * k + model_idx]`.
    fn eval_ensemble_rows(self, _obs: &[f32], _n: usize, _k: usize, _out_rows: &mut [[f32; 6]]) {
        unreachable!("eval_ensemble_rows called on single-model backend")
    }
    fn infer_actor_one_tls(self, obs: &[f32], mask: &[bool], out_lp: &mut [f32]);
    fn infer_batch_actor_seq(
        self,
        obs_flat: &[f32],
        mask_flat: &[bool],
        batch: usize,
        out_lp: &mut [f32],
    );
    fn infer_batch_critic_seq(
        self,
        obs_flat: &[f32],
        batch: usize,
        out_v: &mut [f32],
        out_pr: &mut [f32],
        out_pc: &mut [f32],
        out_pnd: &mut [f32],
    );
}

impl SearchBackend for &CpuNet {
    #[inline]
    fn has_twin(self) -> bool { CpuNet::has_twin(self) }
    fn v4_rows(self, obs: &[f32], rows: &mut [[f32;6]]) { self.critic_rows(obs,rows); }
    #[inline]
    fn infer_actor_one_tls(self, obs: &[f32], mask: &[bool], out_lp: &mut [f32]) {
        CpuNet::infer_actor_one_tls(self, obs, mask, out_lp);
    }

    #[inline]
    fn infer_batch_actor_seq(
        self,
        obs_flat: &[f32],
        mask_flat: &[bool],
        batch: usize,
        out_lp: &mut [f32],
    ) {
        CpuNet::infer_batch_actor_seq(self, obs_flat, mask_flat, batch, out_lp);
    }

    #[inline]
    fn infer_batch_critic_seq(
        self,
        obs_flat: &[f32],
        batch: usize,
        out_v: &mut [f32],
        out_pr: &mut [f32],
        out_pc: &mut [f32],
        out_pnd: &mut [f32],
    ) {
        CpuNet::infer_batch_critic_seq(self, obs_flat, batch, out_v, out_pr, out_pc, out_pnd);
    }
}

// Separated Inner (1-round tactical) + Outer (99-round strategic, gamma = 1.0) utility:
// - `v_round` (`W_ROUND = 5.0`): 1-round win prob * turn-speed (`0.99^rem_turns`), resets at round end
// - `v_rounds` (`W_ROUNDS = 0.5`): undiscounted expected remaining rounds cleared (`0..=99`)
// - `p_clear` (`W_CLEAR = 25.0`): P(clear Round 99)
// - `p_nd` (`W_ND = 6.0`): P(clear Round 99 with 0 further busts) — non-saturated across R19..R99
// - LP-aware immediate bust penalty: mild (`2.0`) when spare LP exists (since `p_nd` already drops
//   to `0.0` on any BustLeaf); strict clutch protection (`100.0`) on last life (`lp == 0`).
pub const W_ROUND: f32 = 5.0;
pub const W_ROUNDS: f32 = 0.5;
pub const W_CLEAR: f32 = 25.0;
pub const W_ND: f32 = 6.0;
pub const W_BUST_FATAL: f32 = 100.0;
pub const W_BUST_NONFATAL: f32 = 2.0;
const KL_TAU_COMBAT: f32 = 2.0;
const KL_TAU_MACRO: f32 = 3.0;
const BUST_EPS: f32 = 1e-4;

#[inline]
pub fn w_bust_for_lp(lp: i32) -> f32 {
    if lp <= 0 {
        W_BUST_FATAL
    } else {
        W_BUST_NONFATAL
    }
}

#[inline]
pub fn is_round_won(root_round: usize, root_is_win_shop: bool, st: &ChallengeState) -> bool {
    if root_is_win_shop {
        return false;
    }
    (!st.shop_is_lose && st.phase == Phase::SoulShop) || st.round > root_round
}

#[inline]
fn phase_kl_tau(phase: Phase) -> f32 {
    match phase {
        Phase::TrickPhase | Phase::SelectGlass => KL_TAU_COMBAT,
        _ => KL_TAU_MACRO,
    }
}

const MAX_TRICK_ROOT_EXTRA_PLIES: usize = 3; // Total 4 plies (root + 3 frontier plies)
const MAX_LOOKAHEAD_TRICK_PLIES: usize = 2; // 2 trick plies after BoardReroll / FamSuggest / Discard
const MAX_TURN2_TRICK_PLIES: usize = 1; // 1 fast trick ply on Turn t+1 lookahead
const MAX_TRICK_FRONTIER_PER_PLY: usize = 48;
const MAX_TURN2_FRONTIER: usize = 24;
const MAX_KEPT_MULTISETS: usize = 64;
const RESETTING_SHOT_ROOT_K: usize = 6;
const RESETTING_SHOT_INNER_K: usize = 3;
const FAM_CHANGE_TOP_K: usize = 6;

#[derive(Debug, Clone)]
pub struct SearchDecision {
    pub d_gap: f32,
    pub r_hat: f32,
    pub level: u8,
    pub action: usize,
    pub pi: [f32; NUM_ACTIONS],
    pub root_lp: [f32; NUM_ACTIONS],
    pub disagreed: bool,
    pub low_conf: bool,
    pub has_bust_risk: bool,
}

#[derive(Debug, Clone, Copy)]
pub struct ActionScore {
    pub action: usize,
    pub utility: f32,
    pub prob: f32,
    pub bust: f32,
    pub v_round: f32,
    pub v_rounds: f32,
    pub p_clear: f32,
    pub p_nd: f32,
}

#[derive(Debug, Clone)]
pub struct SearchAdvice {
    pub decision: SearchDecision,
    pub root_v_rounds: f32,
    pub root_v_round: f32,
    pub root_p_clear: f32,
    pub root_p_nd: f32,
    pub candidates: Vec<ActionScore>,
    pub shop_subsets: Vec<(u8, TreeEval)>,
    pub shop_best_subset: Option<Vec<usize>>,
}

#[derive(Default)]
struct SearchTrace {
    candidates: Vec<ActionScore>,
    shop_subsets: Vec<(u8, TreeEval)>,
}

#[derive(Debug, Clone, Copy, Default)]
pub struct TreeEval {
    pub p_end05: f32,
    pub bust: f32,
    pub v_round: f32,
    pub v_rounds: f32,
    pub p_clear: f32,
    pub p_nd: f32,
}

#[derive(Clone, Copy, Default)]
struct MathCtx {
    active: bool,
    round: usize,
    lp: i32,
}

thread_local! {
    static V3_MATH_CTX: std::cell::Cell<MathCtx> = const { std::cell::Cell::new(MathCtx { active: false, round: 1, lp: 0 }) };
}

#[inline]
fn current_math_ctx() -> MathCtx {
    V3_MATH_CTX.with(|c| c.get())
}

struct MathModeGuard(MathCtx);

impl MathModeGuard {
    #[inline]
    fn enter(round: usize, lp: i32) -> Self {
        let prev = V3_MATH_CTX.with(|c| {
            let old = c.get();
            c.set(MathCtx { active: true, round, lp });
            old
        });
        Self(prev)
    }
}

impl Drop for MathModeGuard {
    #[inline]
    fn drop(&mut self) {
        V3_MATH_CTX.with(|c| c.set(self.0));
    }
}

#[derive(Clone, Copy, Debug)]
pub struct V4Config {
    pub c_cal: f32,
    pub b0_cal: f32,
    pub r_min: f32,
    pub lp_gamma: bool,
    pub force_l2: bool,
}

impl V4Config {
    /// THEORY17-T2 + R1 additive-multiplicative hybrid uncertainty radius:
    /// `r(s) = clamp(sqrt(max(0, b0_cal) + (c_cal * r_raw)^2), r_min, 2.5)`.
    /// Preserves non-zero common-mode floor when twin heads agree (`r_raw -> 0`).
    pub fn radius(self, raw: f32) -> f32 {
        let b0 = self.b0_cal.max(0.0);
        let scaled = self.c_cal * raw;
        (b0 + scaled * scaled).sqrt().clamp(self.r_min, 2.5)
    }
}

/// THEORY18-T2 (`T18-2B`) 12-bit no-prune safety mask (bit=1 means risk NOT ruled out).
pub const T18_BIT_SLOT_RENAME: u16 = 1 << 0;
pub const T18_BIT_JOINT_BELIEF: u16 = 1 << 1;
pub const T18_BIT_SLOT_CONFLICT: u16 = 1 << 2;
pub const T18_BIT_RANK_ALCOHOL: u16 = 1 << 3;
pub const T18_BIT_LIMIT_LOCK: u16 = 1 << 4;
pub const T18_BIT_RESET_HAND: u16 = 1 << 5;
pub const T18_BIT_TRICK_TAX: u16 = 1 << 6;
pub const T18_BIT_INFO_OR_RNG: u16 = 1 << 7;
pub const T18_BIT_TERMINAL_PHASE: u16 = 1 << 8;
pub const T18_BIT_CHECK_COST: u16 = 1 << 9;
pub const T18_BIT_APPROX_EQUIV: u16 = 1 << 10;
pub const T18_BIT_UNKNOWN_FALLBACK: u16 = 1 << 11;

/// THEORY18-T2 (`T18-2B`): returns the 12-bit no-prune mask for commuting `(act_a, act_b)`
/// in `TrickPhase`. Only when the returned mask is `0` is reversing `(act_a, act_b)` proven
/// strictly lossless; unknown or unverified pairs default-deny via `T18_BIT_UNKNOWN_FALLBACK`.
pub fn trick_pair_no_prune_mask(
    data: &GameData,
    st: &ChallengeState,
    act_a: usize,
    act_b: usize,
) -> u16 {
    use pukey_sim::state::{
        FAM_LIMIT, FAM_PROHIBITION, FAM_TRICK_TAX, TRICK_COOL_OFF, TRICK_DEMONS_BLESSING,
        TRICK_DOPING,
    };
    let mut m = 0u16;
    let classify = |act: usize| -> Option<(usize, Option<usize>)> {
        match act {
            4 => Some((TRICK_COOL_OFF, None)),
            6 => Some((TRICK_DOPING, None)),
            12..=14 => Some((TRICK_DEMONS_BLESSING, Some(act - 12))),
            _ => None,
        }
    };
    for act in [act_a, act_b] {
        match act {
            2 | 3 | 5 | 7 | 15..=17 => m |= T18_BIT_TERMINAL_PHASE,
            8 => m |= T18_BIT_RESET_HAND | T18_BIT_INFO_OR_RNG,
            9..=11 => m |= T18_BIT_INFO_OR_RNG | T18_BIT_CHECK_COST,
            18..=23 => m |= T18_BIT_INFO_OR_RNG | T18_BIT_SLOT_CONFLICT,
            4 | 6 | 12..=14 => {}
            _ => m |= T18_BIT_UNKNOWN_FALLBACK,
        }
    }
    if st.trick_coin_cost > 0 || st.has_active_fam_rule(FAM_TRICK_TAX) {
        m |= T18_BIT_TRICK_TAX;
    }
    if st.has_active_fam_rule(FAM_PROHIBITION) {
        m |= T18_BIT_LIMIT_LOCK;
    }
    let (Some((ta, sa)), Some((tb, sb))) = (classify(act_a), classify(act_b)) else {
        if m == 0 {
            m |= T18_BIT_UNKNOWN_FALLBACK;
        }
        return m;
    };
    if st.has_active_fam_rule(FAM_LIMIT) && ta != tb {
        m |= T18_BIT_LIMIT_LOCK;
    }
    if let (Some(i), Some(j)) = (sa, sb)
        && i == j
    {
        m |= T18_BIT_SLOT_CONFLICT;
    }
    // DemonsBlessing on a hidden glass reveals its identity -> information barrier (Bit 7).
    for (t, s_opt) in [(ta, sa), (tb, sb)] {
        if t == TRICK_DEMONS_BLESSING
            && let Some(s) = s_opt
            && (s >= 3 || !st.glass_intact[s] || !st.glass_opened[s])
        {
            m |= T18_BIT_INFO_OR_RNG;
        }
    }
    // CoolOff alters player_alcohol & alcohol_max: check rank invariance, usability, END06 & bust.
    if ta == TRICK_COOL_OFF || tb == TRICK_COOL_OFF {
        if ta == TRICK_COOL_OFF && tb == TRICK_COOL_OFF {
            m |= T18_BIT_RANK_ALCOHOL;
        } else {
            let other = if ta == TRICK_COOL_OFF { tb } else { ta };
            let cool_rank = st.effective_rank(data, TRICK_COOL_OFF) as usize;
            let def = &data.active_tricks[TRICK_COOL_OFF];
            let mut after = st.clone();
            after.player_alcohol = (after.player_alcohol + def.primary_value[cool_rank]).max(0);
            after.persistent_alcohol_max_bonus += def.secondary_value[cool_rank];
            after.recompute_player_alcohol_max(data);
            if after.player_alcohol_max <= 0
                || after.player_alcohol >= after.player_alcohol_max
                || after.effective_rank(data, other) != st.effective_rank(data, other)
                || !after.has_usable_active_trick(data, other)
            {
                m |= T18_BIT_RANK_ALCOHOL;
            }
        }
    }
    m
}

/// THEORY17-T1 exact finite-horizon backward Bellman value for `free_left >= 1` free board rerolls
/// given stratified board probabilities `probs` and accept-utilities `utils`. Runs in `<5us`.
pub fn exact_free_reroll_bellman(probs: &[f32], utils: &[f32], free_left: usize) -> f32 {
    if probs.is_empty() || probs.len() != utils.len() || free_left == 0 {
        return f32::NEG_INFINITY;
    }
    let mut v: f32 = probs.iter().zip(utils.iter()).map(|(&p, &u)| p * u).sum();
    for _ in 1..free_left {
        let mut next = 0.0f32;
        for (&p, &u) in probs.iter().zip(utils.iter()) {
            next += p * u.max(v);
        }
        v = next;
    }
    v
}

#[derive(Clone,Copy)]
struct V4Root { lp: i32, level: u8, gamma: f32, gap: f32, radius: f32, force_l2: bool }

/// THEORY19-T1 & T2 + V4.4 (Manuscripts 4, 10, 11, 12, 13, 14) runtime search extension
/// (kept strictly off for `search_mode <= 3`).
/// V4.5-U1: Exact finite-gold multi-reroll Bellman optimal stopping DP for `Phase::FamRuleSuggest`.
/// Given `probs[i]`, post-first-reroll accept utilities `utils[i]`, each proposal's own next-reroll
/// cost `costs[i]`, remaining coins after the first reroll `coins_after_first`, local marginal
/// coin opportunity cost `coin_slope >= 0`, and `max_extra_steps` additional rerolls allowed:
/// solves `V_step = sum_i p_i * max(U_i, V_{step-1} - coin_slope * costs[i])` when affordable.
pub fn exact_fam_reroll_bellman(
    probs: &[f32],
    utils: &[f32],
    costs: &[i32],
    coins_after_first: i32,
    coin_slope: f32,
    max_extra_steps: usize,
) -> f32 {
    if probs.is_empty() || probs.len() != utils.len() || probs.len() != costs.len() {
        return 0.0;
    }
    let mut v: f32 = probs.iter().zip(utils).map(|(&p, &u)| p * u).sum();
    if max_extra_steps == 0 || coins_after_first <= 0 {
        return v;
    }
    let slope = coin_slope.max(0.0);
    for _ in 0..max_extra_steps {
        let mut v_next = 0.0f32;
        for i in 0..probs.len() {
            let c_i = costs[i].max(0);
            let cont = if coins_after_first >= c_i {
                v - slope * (c_i as f32)
            } else {
                f32::NEG_INFINITY
            };
            v_next += probs[i] * utils[i].max(cont);
        }
        if (v_next - v).abs() <= 1e-6 {
            v = v_next;
            break;
        }
        v = v_next;
    }
    v
}

#[derive(Clone, Copy, Debug)]
pub struct V43Opt {
    pub deep_early: bool,
    pub lam_lp0: f32,
    pub lam_lp1: f32,
    pub lam_lp2: f32,
    /// V4.4-U1 (Manuscripts 10, 11, 14): zero root asymmetric-slot omission & complementary
    /// tactical coverage in critical TrickPhase states (R1..=14, LP==0, R98..=99).
    pub complementary_coverage: bool,
    /// V4.4-U2 (Manuscripts 12, 13): cross-step persistent K-Critic ensemble leaf cache
    /// (bit-identical FP32 reuse across turns/tricks within an episode).
    pub ensemble_leaf_cache: bool,
    /// V4.4-U3 (Manuscript 4 + THEORY19-T2): all-pairs relative-value-span pairwise-diff LCB
    /// challenger tournament after the incumbent `pol` safety gate (cancels `pol` noise).
    pub all_pairs_lcb: bool,
    /// V4.4-U4: max round for Turn-3 deep early settlement (11 = V4.3 default, 14 = R1-R14).
    pub deep_early_max_round: usize,
    /// V4.4-U4b: Turn-2 and Turn-3 frontier caps under `deep_early` (V4.3 defaults: 32, 20).
    pub turn2_frontier_cap: usize,
    pub turn3_frontier_cap: usize,
    /// V4.5 upgrades:
    /// - U1: Exact multi-reroll Bellman DP for `FamRuleSuggest` (with local coin shadow price)
    /// - U2: Disable early-round `BoardReroll` fast-exit & ensemble free-reroll Bellman DP
    /// - U3: Full K-Critic ensemble conservative LCB scoring in `SoulShop`
    /// - U4: Probability-weighted frontier ranking + R1-R9 crisis Turn-4 intra-round settlement
    pub v45_upgrades: bool,
}

impl Default for V43Opt {
    fn default() -> Self {
        Self {
            deep_early: false,
            lam_lp0: 0.8,
            lam_lp1: 0.5,
            lam_lp2: 0.0,
            complementary_coverage: false,
            ensemble_leaf_cache: false,
            all_pairs_lcb: false,
            deep_early_max_round: 11,
            turn2_frontier_cap: 32,
            turn3_frontier_cap: 20,
            v45_upgrades: false,
        }
    }
}

impl V43Opt {
    /// Full V4.4 preset combining THEORY19-T1/T2 with Manuscripts 4, 10-14 upgrades.
    pub fn v44_full() -> Self {
        Self {
            deep_early: true,
            lam_lp0: 0.8,
            lam_lp1: 0.5,
            lam_lp2: 0.0,
            complementary_coverage: true,
            ensemble_leaf_cache: true,
            all_pairs_lcb: true,
            deep_early_max_round: 14,
            turn2_frontier_cap: 48,
            turn3_frontier_cap: 28,
            v45_upgrades: false,
        }
    }

    /// Full V4.5 preset adding FamRule multi-reroll Bellman DP, early BoardReroll guard,
    /// SoulShop K-Critic LCB, probability-weighted frontier retention, and R1-R9 crisis Turn-4.
    pub fn v45_full() -> Self {
        Self {
            v45_upgrades: true,
            ..Self::v44_full()
        }
    }
}

thread_local! {
    static V4: std::cell::Cell<Option<V4Root>> = const { std::cell::Cell::new(None) };
    static V43: std::cell::Cell<Option<V43Opt>> = const { std::cell::Cell::new(None) };
}
fn v4_ctx() -> Option<V4Root> { V4.with(|c| c.get()) }
fn v43_opt() -> Option<V43Opt> { V43.with(|c| c.get()) }
#[inline]
fn v45_active() -> bool { v43_opt().is_some_and(|o| o.v45_upgrades) }
struct RestoreV4(Option<V4Root>);
impl Drop for RestoreV4 {
    fn drop(&mut self) { V4.with(|c| c.set(self.0)); }
}
struct RestoreV43(Option<V43Opt>);
impl Drop for RestoreV43 {
    fn drop(&mut self) { V43.with(|c| c.set(self.0)); }
}

pub fn snr_weight(gap: f32, r: f32) -> f32 {
    ((gap-0.5*r).max(0.)/r).clamp(0.1,3.)
}
/// THEORY17-T2: returns `None` (exact hard prior copy, KL==0) when `gap <= r`, else optimal KL tau.
fn v4_tau(gap: f32, r: f32, w: f32) -> Option<f32> {
    if gap <= r {
        None
    } else {
        Some((2.0 * w / (gap / r).ln()).clamp(0.5, 4.0))
    }
}
fn budget(st: &ChallengeState, obs: &[f32], p: f32, r: f32) -> u8 {
    // THEORY19-T1 / V4.4-U4: escalate ALL R1..=deep_early_max_round states to L2 (H=2..3 lookahead)
    // since 100% of remaining 512-ep blind failures occur in early rounds while R15-R99 is 100.0% solved.
    if v43_opt().is_some_and(|o| o.deep_early && st.round <= o.deep_early_max_round) {
        return 2;
    }
    // V4.2: escalate ALL R1-R14 bust-risk roots to L2 (H=2 lookahead) since >96% of failures
    // occur in R1-R14 while R15-R99 is already 99.7%-100% survival.
    if st.lp == 0
        || obs[pukey_sim::GLOBAL_MAX_OVERKILL_OFFSET] > 0.
        || obs[pukey_sim::GLOBAL_COOL_FATAL_OFFSET] > 0.
        || (st.player_alcohol_max - st.player_alcohol <= 8 && st.round <= 18)
        || st.round >= 98
        || r > 1.2
    {
        2
    } else if st.round <= 18
        || board_bust_risk(obs).1 > 0.
        || (st.phase == Phase::SoulShop && (st.round <= 30 || st.lp <= 1 || p < 0.80))
        || p < 0.75
    {
        1
    } else {
        0
    }
}

pub fn select_best_action_v4_cached<B: SearchBackend>(data:&GameData, backend:B, st:&ChallengeState,
                                    cache:&mut LeafCache, cfg:V4Config) -> SearchDecision {
    let mut obs=[0.;OBS_DIM];
    let mut mask=[false;NUM_ACTIONS];
    let mut lp=[0.;NUM_ACTIONS];
    st.write_obs(data,&mut obs);
    st.legal_action_mask(data,&mut mask);
    backend.infer_actor_one_tls(&obs,&mask,&mut lp);
    v4_precomputed(data,backend,st,cache,cfg,&obs,&mask,&lp)
}

/// V4.3 search entry enabling THEORY19-T1 deep early-round (R1-R11 Turn-3 intra-round settlement)
/// and/or THEORY19-T2 shared-tree heterogeneous K-Critic pairwise-difference LCB ensemble.
pub fn select_best_action_v43_cached<B: SearchBackend>(
    data: &GameData,
    backend: B,
    st: &ChallengeState,
    cache: &mut LeafCache,
    cfg: V4Config,
    opt: V43Opt,
) -> SearchDecision {
    let _restore = RestoreV43(V43.with(|c| c.replace(Some(opt))));
    select_best_action_v4_cached(data, backend, st, cache, cfg)
}

#[allow(clippy::too_many_arguments)]
pub fn v43_precomputed<B: SearchBackend>(
    data: &GameData,
    backend: B,
    st: &ChallengeState,
    cache: &mut LeafCache,
    cfg: V4Config,
    opt: V43Opt,
    obs: &[f32; OBS_DIM],
    mask: &[bool; NUM_ACTIONS],
    lp: &[f32; NUM_ACTIONS],
) -> SearchDecision {
    let _restore = RestoreV43(V43.with(|c| c.replace(Some(opt))));
    v4_precomputed(data, backend, st, cache, cfg, obs, mask, lp)
}

#[allow(clippy::too_many_arguments)]
pub fn v4_precomputed<B: SearchBackend>(data:&GameData, backend:B, st:&ChallengeState,cache:&mut LeafCache,
    cfg:V4Config, obs:&[f32;OBS_DIM],mask:&[bool;NUM_ACTIONS],lp:&[f32;NUM_ACTIONS]) -> SearchDecision {
    assert!(cfg.r_min > 0.);
    let pol=crate::select_greedy_action_canonical(st,lp,mask);
    let prob=symmetric_class_prob(st,mask,lp,pol);
    // Bit-exact zero-waste skip: Stock critics always have raw_sigma == 0.0, so skip root Critic forward.
    let radius = if backend.has_twin() {
        let mut row=[[0.;6]];
        backend.v4_rows(obs,&mut row);
        cfg.radius(row[0][5])
    } else {
        cfg.radius(0.0)
    };
    let level = if cfg.force_l2 { 2 } else { budget(st, obs, prob, radius) };
    if level==0 {
        return SearchDecision {action:pol, pi:std::array::from_fn(|i| if mask[i] {lp[i].exp()} else {0.}),
            root_lp:*lp, disagreed:false, low_conf:false, has_bust_risk:false, d_gap:0.,r_hat:radius,level};
    }
    let root=V4Root{lp:st.lp,level,gamma:st.gamma_at_entry(cfg.lp_gamma),gap:0.,radius,force_l2:cfg.force_l2};
    let _restore=RestoreV4(V4.with(|c|c.replace(Some(root))));
    let mut d=select_action_internal(data,backend,st,false,Some((obs,mask,lp)),cache,None);
    d.action=crate::canonical_member(st,d.action,mask);
    d.d_gap=v4_ctx().unwrap().gap;
    d.r_hat=radius;
    d.level=level;
    d
}

impl TreeEval {
    #[inline]
    pub fn utility(self, w_bust: f32) -> f32 {
        if let Some(ctx)=v4_ctx() {
            return crate::cpu_infer::utility_v4(ctx.lp,self.v_rounds,self.v_round,self.p_clear,self.p_nd,self.p_end05);
        }
        let m = current_math_ctx();
        if m.active {
            // THEORY15-T1: exact probability utility with ZERO double-counted `-100*bust` penalty.
            // True lethal branches (lp==0, END06, 50% END05) already set p_clear=0; non-fatal busts set p_nd=0.
            // Keep p_clear dominant (40.0) while preserving Zero-Death cushion (10.0*p_nd) whenever lp > 0.
            if m.lp <= 0 {
                40.0 * self.p_clear + 1.5 * self.v_round + 0.15 * self.v_rounds + 2.0 * self.p_nd
            } else {
                40.0 * self.p_clear + 4.0 * self.v_round + 0.35 * self.v_rounds + 10.0 * self.p_nd
            }
        } else {
            W_ROUND * self.v_round
                + W_ROUNDS * self.v_rounds
                + W_CLEAR * self.p_clear
                + W_ND * self.p_nd
                - w_bust * self.bust
        }
    }
}

#[derive(Clone, Copy)]
struct RootCtx {
    round: usize,
    root_turn: u16,
    turns_elapsed: u16,
    busts: u16,
    is_win_shop: bool,
    w_bust: f32,
    charge_bust: bool,
    crn: u64,
    trip_death_chance: f32,
    root_crisis: bool,
}

impl RootCtx {
    #[inline]
    fn from_state(data: &GameData, state: &ChallengeState) -> Self {
        Self {
            round: state.round,
            root_turn: state.effective_turn_in_round(),
            turns_elapsed: 0,
            busts: state.total_busts,
            is_win_shop: state.phase == Phase::SoulShop && !state.shop_is_lose,
            w_bust: w_bust_for_lp(state.lp),
            charge_bust: true,
            crn: state.root_crn_seed(),
            trip_death_chance: data.trip_death_chance.clamp(0.0, 1.0),
            root_crisis: state.lp <= 0
                || (state.round <= 9 && state.player_alcohol_max - state.player_alcohol <= 8),
        }
    }

    #[inline]
    fn win_turn_disc(self, st: &ChallengeState) -> f32 {
        if self.is_win_shop {
            1.0
        } else {
            let dt = if st.round == self.round {
                st.turn_in_round
                    .saturating_sub(self.root_turn)
                    .max(self.turns_elapsed)
            } else {
                self.turns_elapsed
            };
            v4_ctx().map_or(ROUND_TURN_GAMMA,|c|c.gamma).powi(dt as i32)
        }
    }

    #[inline]
    fn leaf_turn_disc(self, st: &ChallengeState) -> f32 {
        let dt = st
            .turn_in_round
            .saturating_sub(self.root_turn)
            .max(self.turns_elapsed);
        v4_ctx().map_or(ROUND_TURN_GAMMA,|c|c.gamma).powi(dt as i32)
    }
}

struct LeafEvals {
    p_end05: Vec<f32>,
    v_rounds: Vec<f32>,
    v_round: Vec<f32>,
    p_clear: Vec<f32>,
    p_nd: Vec<f32>,
}

enum SearchNode {
    Placeholder,
    Terminal(TreeEval),
    BustLeaf(usize, f32),
    RoundWinLeaf(usize, f32),
    Leaf(usize, f32),
    Frontier(usize),
    Chance(Vec<(f32, f32, SearchNode)>),
    Max(Vec<SearchNode>),
}

pub type SlotSig = (bool, bool, i32, bool, [i64; NUM_DRINKS]);

#[inline]
fn one_hot_action(act: usize) -> [f32; NUM_ACTIONS] {
    let mut pi = [0.0f32; NUM_ACTIONS];
    if act < NUM_ACTIONS {
        pi[act] = 1.0;
    }
    pi
}

/// Returns `(min_bust, max_bust)` across intact unpicked glass slots from observation `p_player_bust`.
pub fn board_bust_risk(obs: &[f32]) -> (f32, f32) {
    let mut min_bust = f32::INFINITY;
    let mut max_bust = 0.0f32;
    let mut any = false;
    for s in 0..3 {
        let base = GLOBAL_DIM + s * SLOT_DIM;
        if obs[base + SLOT_INTACT_OFFSET] > 0.5 && obs[base + SLOT_FIRST_PICK_OFFSET] <= 0.5 {
            let pb = obs[base + SLOT_P_BUST_OFFSET];
            min_bust = min_bust.min(pb);
            max_bust = max_bust.max(pb);
            any = true;
        }
    }
    if any {
        (min_bust, max_bust)
    } else {
        (0.0, 0.0)
    }
}

const LEAF_CACHE_CAP: usize = 131_072;
const ACTOR_CACHE_CAP: usize = 32_768;

/// Zero-overhead identity hasher for pre-mixed 128-bit `obs_hash128` keys, eliminating
/// SipHash overhead on every `LeafCache` lookup and insertion.
#[derive(Default)]
struct IdentityHasher(u64);

impl Hasher for IdentityHasher {
    #[inline]
    fn finish(&self) -> u64 {
        self.0
    }
    #[inline]
    fn write(&mut self, bytes: &[u8]) {
        for &b in bytes {
            self.0 = self.0.wrapping_mul(0x517c_c1b7_2722_0a95) ^ (b as u64);
        }
    }
    #[inline]
    fn write_u128(&mut self, i: u128) {
        self.0 = (i as u64) ^ ((i >> 64) as u64);
    }
}

type FastHashMap<K, V> = HashMap<K, V, BuildHasherDefault<IdentityHasher>>;

/// Exact observation-bit-hash leaf critic cache (`obs_hash128 -> [v_rounds, v_round, p_clear, p_nd]`)
/// and actor-output cache (`obs_hash128 ^ mask_hash -> [f32; NUM_ACTIONS]`) with reusable scratch
/// buffers for zero-allocation `eval_leaves` and `resolve_trick_frontiers` batches.
#[derive(Default)]
pub struct LeafCache {
    map: FastHashMap<u128, [f32; 5]>,
    actor_map: FastHashMap<u128, [f32; NUM_ACTIONS]>,
    ens_k: usize,
    ens_map: FastHashMap<u128, usize>,
    ens_slab: Vec<[f32; 6]>,
    miss_obs: Vec<f32>,
    miss_keys: Vec<u128>,
    miss_map: FastHashMap<u128, usize>,
    leaf_miss_slot: Vec<usize>,
    mv: Vec<f32>,
    mr: Vec<f32>,
    mc: Vec<f32>,
    mnd: Vec<f32>,
    a_miss_obs: Vec<f32>,
    a_miss_mask: Vec<bool>,
    a_miss_keys: Vec<u128>,
    a_miss_map: FastHashMap<u128, usize>,
    a_miss_slot: Vec<usize>,
    a_miss_lp: Vec<f32>,
    pub hits: usize,
    pub total: usize,
    pub ens_hits: usize,
    pub ens_total: usize,
}

impl LeafCache {
    pub fn new() -> Self {
        Self {
            map: FastHashMap::with_capacity_and_hasher(1024, BuildHasherDefault::default()),
            actor_map: FastHashMap::with_capacity_and_hasher(512, BuildHasherDefault::default()),
            ens_k: 0,
            ens_map: FastHashMap::with_capacity_and_hasher(1024, BuildHasherDefault::default()),
            ens_slab: Vec::new(),
            miss_obs: Vec::new(),
            miss_keys: Vec::new(),
            miss_map: FastHashMap::with_capacity_and_hasher(128, BuildHasherDefault::default()),
            leaf_miss_slot: Vec::new(),
            mv: Vec::new(),
            mr: Vec::new(),
            mc: Vec::new(),
            mnd: Vec::new(),
            a_miss_obs: Vec::new(),
            a_miss_mask: Vec::new(),
            a_miss_keys: Vec::new(),
            a_miss_map: FastHashMap::with_capacity_and_hasher(64, BuildHasherDefault::default()),
            a_miss_slot: Vec::new(),
            a_miss_lp: Vec::new(),
            hits: 0,
            total: 0,
            ens_hits: 0,
            ens_total: 0,
        }
    }
}

#[inline]
fn actor_cache_key(obs: &[f32], mask: &[bool]) -> u128 {
    let mut m_bits = 0u64;
    for (i, &ok) in mask.iter().enumerate() {
        if ok {
            m_bits |= 1u64 << i;
        }
    }
    let m_lo = m_bits.wrapping_mul(0xbf58_476d_1ce4_e5b9);
    let m_hi = m_bits.rotate_left(27).wrapping_mul(0x94d0_49bb_1331_11eb);
    obs_hash128(obs) ^ (((m_hi as u128) << 64) | (m_lo as u128))
}

/// Computes a fast 8-lane ILP-parallel 128-bit hash (folded 64x64->128 multiplies over `(f32, f32)`
/// pairs) over exact IEEE-754 bit patterns of `obs` (~11x faster than a serial 1-lane chain).
#[inline]
pub fn obs_hash128(obs: &[f32]) -> u128 {
    const K0: u64 = 0x9e37_79b9_7f4a_7c15;
    const K1: u64 = 0xbf58_476d_1ce4_e5b9;
    const K2: u64 = 0x94d0_49bb_1331_11eb;
    const K3: u64 = 0x517c_c1b7_2722_0a95;
    const K4: u64 = 0xd6e8_feb8_6659_fd93;
    const K5: u64 = 0xa076_1d64_78bd_642f;
    const K6: u64 = 0xe703_7ed1_a0b4_28db;
    const K7: u64 = 0x8ebc_6af0_9c88_c6e3;

    #[inline(always)]
    fn fold_mul(a: u64, b: u64) -> u64 {
        let p = (a as u128).wrapping_mul(b as u128);
        (p as u64) ^ ((p >> 64) as u64)
    }

    let mut s = [K0, K1, K2, K3, K4, K5, K6, K7];
    let (chunks, rem) = obs.as_chunks::<16>();
    for c in chunks {
        let w0 = (c[0].to_bits() as u64) | ((c[1].to_bits() as u64) << 32);
        let w1 = (c[2].to_bits() as u64) | ((c[3].to_bits() as u64) << 32);
        let w2 = (c[4].to_bits() as u64) | ((c[5].to_bits() as u64) << 32);
        let w3 = (c[6].to_bits() as u64) | ((c[7].to_bits() as u64) << 32);
        let w4 = (c[8].to_bits() as u64) | ((c[9].to_bits() as u64) << 32);
        let w5 = (c[10].to_bits() as u64) | ((c[11].to_bits() as u64) << 32);
        let w6 = (c[12].to_bits() as u64) | ((c[13].to_bits() as u64) << 32);
        let w7 = (c[14].to_bits() as u64) | ((c[15].to_bits() as u64) << 32);
        s[0] = fold_mul(s[0] ^ w0, K1);
        s[1] = fold_mul(s[1] ^ w1, K2);
        s[2] = fold_mul(s[2] ^ w2, K3);
        s[3] = fold_mul(s[3] ^ w3, K4);
        s[4] = fold_mul(s[4] ^ w4, K5);
        s[5] = fold_mul(s[5] ^ w5, K6);
        s[6] = fold_mul(s[6] ^ w6, K7);
        s[7] = fold_mul(s[7] ^ w7, K0);
    }
    let (pairs, last) = rem.as_chunks::<2>();
    for (idx, p) in pairs.iter().enumerate() {
        let w = (p[0].to_bits() as u64) | ((p[1].to_bits() as u64) << 32);
        s[idx & 7] = fold_mul(s[idx & 7] ^ w, K1);
    }
    if let Some(&x) = last.first() {
        s[7] = fold_mul(s[7] ^ (x.to_bits() as u64), K2);
    }

    let lo = fold_mul(s[0] ^ s[2].rotate_left(17), K3)
        ^ fold_mul(s[4] ^ s[6].rotate_left(29), K5)
        ^ (obs.len() as u64).wrapping_mul(K0);
    let hi = fold_mul(s[1] ^ s[3].rotate_left(23), K4)
        ^ fold_mul(s[5] ^ s[7].rotate_left(37), K6)
        ^ lo.rotate_left(31);
    ((hi as u128) << 64) | (lo as u128)
}

/// Symmetry-class total probability of `action` under policy log-probs `lp`.
pub fn symmetric_class_prob(
    state: &ChallengeState,
    mask: &[bool],
    lp: &[f32],
    action: usize,
) -> f32 {
    let equiv = symmetric_equiv_actions(state, mask, action);
    let class_lps: Vec<f32> = equiv.iter().map(|&a| lp[a]).collect();
    logsumexp_slice(&class_lps).exp()
}

/// Selects the search-optimal legal action using Expectimax with fast early-exit shortcuts enabled.
pub fn select_best_action<B: SearchBackend>(
    data: &GameData,
    backend: B,
    state: &ChallengeState,
) -> usize {
    let mut cache = LeafCache::new();
    select_action_internal(data, backend, state, true, None, &mut cache, None).action
}

/// Same as `select_best_action`, reusing a caller-owned `LeafCache` across an episode.
pub fn select_best_action_cached<B: SearchBackend>(
    data: &GameData,
    backend: B,
    state: &ChallengeState,
    cache: &mut LeafCache,
) -> usize {
    select_action_internal(data, backend, state, true, None, cache, None).action
}

/// V3-Math Hybrid Searcher fusing THEORY15-T1 (exact clear-prob utility + 4-head feasibility),
/// MATH30-B (danger-triggered deepened R1-R14 lookahead + safe late fast-path), and
/// THEORY16-T1 (noise-aware optimal KL temperature tau* with safe fallback).
pub fn select_best_action_math_cached<B: SearchBackend>(
    data: &GameData,
    backend: B,
    state: &ChallengeState,
    cache: &mut LeafCache,
) -> usize {
    let _g = MathModeGuard::enter(state.round, state.lp);
    select_action_internal(data, backend, state, true, None, cache, None).action
}

/// V3-Math distillation oracle returning full search decision & KL policy `pi`.
pub fn select_action_for_distill_math_cached<B: SearchBackend>(
    data: &GameData,
    backend: B,
    state: &ChallengeState,
    cache: &mut LeafCache,
) -> SearchDecision {
    let _g = MathModeGuard::enter(state.round, state.lp);
    select_action_internal(data, backend, state, false, None, cache, None)
}

/// Computes exact unshort-circuited search targets and KL policy `pi` for distillation & diagnostics.
pub fn select_action_for_distill<B: SearchBackend>(
    data: &GameData,
    backend: B,
    state: &ChallengeState,
) -> SearchDecision {
    let mut cache = LeafCache::new();
    select_action_internal(data, backend, state, false, None, &mut cache, None)
}

/// Same as `select_action_for_distill`, reusing a caller-owned `LeafCache` across an episode.
pub fn select_action_for_distill_cached<B: SearchBackend>(
    data: &GameData,
    backend: B,
    state: &ChallengeState,
    cache: &mut LeafCache,
) -> SearchDecision {
    select_action_internal(data, backend, state, false, None, cache, None)
}

/// Same as `select_action_for_distill_cached`, reusing precomputed root `(obs, mask, lp)` from
/// the anchor confidence gate or DAgger batch to avoid duplicate `write_obs` + actor work.
pub fn select_action_for_distill_precomputed<B: SearchBackend>(
    data: &GameData,
    backend: B,
    state: &ChallengeState,
    obs: &[f32; OBS_DIM],
    mask: &[bool; NUM_ACTIONS],
    lp: &[f32; NUM_ACTIONS],
    cache: &mut LeafCache,
) -> SearchDecision {
    select_action_internal(
        data,
        backend,
        state,
        false,
        Some((obs, mask, lp)),
        cache,
        None,
    )
}

/// Runs full Expectimax search plus root Critic evaluation, returning top-ranked candidate
/// utilities, KL posterior weights, and (when in `Phase::SoulShop`) subset evaluations for live UI.
pub fn advise_cached<B: SearchBackend>(
    data: &GameData,
    backend: B,
    state: &ChallengeState,
    cache: &mut LeafCache,
) -> SearchAdvice {
    let mut obs = [0.0f32; OBS_DIM];
    state.write_obs(data, &mut obs);
    let mut r_vr = [0.0f32; 1];
    let mut r_vrd = [0.0f32; 1];
    let mut r_pc = [0.0f32; 1];
    let mut r_pnd = [0.0f32; 1];
    backend.infer_batch_critic_seq(&obs, 1, &mut r_vr, &mut r_vrd, &mut r_pc, &mut r_pnd);

    let mut mask = [false; NUM_ACTIONS];
    state.legal_action_mask(data, &mut mask);
    let legal_count = mask.iter().filter(|&&b| b).count();
    let mut lp = [0.0f32; NUM_ACTIONS];
    let precomputed = if legal_count > 1 {
        let key = actor_cache_key(&obs, &mask);
        if let Some(&cached_lp) = cache.actor_map.get(&key) {
            lp = cached_lp;
        } else {
            backend.infer_actor_one_tls(&obs, &mask, &mut lp);
            if cache.actor_map.len() >= ACTOR_CACHE_CAP {
                cache.actor_map.clear();
            }
            cache.actor_map.insert(key, lp);
        }
        Some((&obs, &mask, &lp))
    } else {
        None
    };

    let mut trace = SearchTrace::default();
    let decision = select_action_internal(
        data,
        backend,
        state,
        false,
        precomputed,
        cache,
        Some(&mut trace),
    );

    if trace.candidates.is_empty() {
        let w_bust = w_bust_for_lp(state.lp);
        let fallback_ev = TreeEval {
            p_end05: 0.0,
            bust: 0.0,
            v_round: r_vrd[0],
            v_rounds: r_vr[0],
            p_clear: r_pc[0],
            p_nd: r_pnd[0],
        };
        let u = fallback_ev.utility(w_bust);
        for (act, &ok) in mask.iter().enumerate() {
            if ok {
                trace.candidates.push(ActionScore {
                    action: act,
                    utility: u,
                    prob: decision.pi[act],
                    bust: fallback_ev.bust,
                    v_round: fallback_ev.v_round,
                    v_rounds: fallback_ev.v_rounds,
                    p_clear: fallback_ev.p_clear,
                    p_nd: fallback_ev.p_nd,
                });
            }
        }
    }

    trace.candidates.sort_by(|a, b| {
        let a_best = a.action == decision.action;
        let b_best = b.action == decision.action;
        b_best
            .cmp(&a_best)
            .then_with(|| b.prob.total_cmp(&a.prob))
            .then_with(|| b.utility.total_cmp(&a.utility))
    });

    let w_bust = w_bust_for_lp(state.lp);
    let shop_best_subset = if !trace.shop_subsets.is_empty() {
        match Action::from_index(decision.action) {
            Some(Action::LeaveSoulShop) => Some(Vec::new()),
            Some(Action::BuySoulOffer(k)) => trace
                .shop_subsets
                .iter()
                .filter(|&&(sub_mask, _)| (sub_mask & (1u8 << k)) != 0)
                .max_by(|a, b| a.1.utility(w_bust).total_cmp(&b.1.utility(w_bust)))
                .map(|(sub_mask, _)| (0..3).filter(|&s| (*sub_mask & (1 << s)) != 0).collect())
                .or_else(|| Some(vec![k])),
            _ => trace
                .shop_subsets
                .iter()
                .max_by(|a, b| a.1.utility(w_bust).total_cmp(&b.1.utility(w_bust)))
                .map(|(sub_mask, _)| (0..3).filter(|&s| (*sub_mask & (1 << s)) != 0).collect()),
        }
    } else {
        None
    };

    SearchAdvice {
        decision,
        root_v_rounds: r_vr[0],
        root_v_round: r_vrd[0],
        root_p_clear: r_pc[0],
        root_p_nd: r_pnd[0],
        candidates: trace.candidates,
        shop_subsets: trace.shop_subsets,
        shop_best_subset,
    }
}

/// Runs V4.5 single-model Expectimax search (LP-conditional gamma + R1-R11 deep early +
/// FamRule multi-reroll Bellman DP + early BoardReroll guard + R1-R9 crisis Turn-4 sweep +
/// lossless DAG frontier dedup) for the live Steam advisor Mod (`pukey_helper.dll`).
pub fn advise_v45_cached<B: SearchBackend>(
    data: &GameData,
    backend: B,
    state: &ChallengeState,
    cache: &mut LeafCache,
) -> SearchAdvice {
    let root = V4Root {
        lp: state.lp,
        level: 2,
        gamma: state.gamma_at_entry(true),
        gap: 0.0,
        radius: 0.05,
        force_l2: false,
    };
    let _v4_restore = RestoreV4(V4.with(|c| c.replace(Some(root))));
    let opt = V43Opt {
        deep_early: true,
        v45_upgrades: true,
        ..V43Opt::default()
    };
    let _v43_restore = RestoreV43(V43.with(|c| c.replace(Some(opt))));
    advise_cached(data, backend, state, cache)
}

fn select_action_internal<B: SearchBackend>(
    data: &GameData,
    backend: B,
    state: &ChallengeState,
    allow_fast_exit: bool,
    precomputed: Option<(&[f32; OBS_DIM], &[bool; NUM_ACTIONS], &[f32; NUM_ACTIONS])>,
    cache: &mut LeafCache,
    mut trace: Option<&mut SearchTrace>,
) -> SearchDecision {
    let mut mask_buf = [false; NUM_ACTIONS];
    let mask: &[bool; NUM_ACTIONS] = if let Some((_, m, _)) = precomputed {
        m
    } else {
        state.legal_action_mask(data, &mut mask_buf);
        &mask_buf
    };
    let legal: Vec<usize> = mask
        .iter()
        .enumerate()
        .filter_map(|(i, &ok)| ok.then_some(i))
        .collect();
    if legal.len() <= 1 {
        let action = legal.first().copied().unwrap_or(0);
        let pi = if legal.is_empty() {
            [0.0f32; NUM_ACTIONS]
        } else {
            one_hot_action(action)
        };
        let mut root_lp = [-1.0e9f32; NUM_ACTIONS];
        if !legal.is_empty() {
            root_lp[action] = 0.0;
        }
        return SearchDecision {
            d_gap: 0., r_hat: 0., level: 0,
            action,
            pi,
            root_lp,
            disagreed: false,
            low_conf: false,
            has_bust_risk: false,
        };
    }

    let mut obs_buf = [0.0f32; OBS_DIM];
    let mut lp_buf = [0.0f32; NUM_ACTIONS];
    let (obs, lp): (&[f32; OBS_DIM], &[f32; NUM_ACTIONS]) = if let Some((o, _, l)) = precomputed {
        (o, l)
    } else {
        state.write_obs(data, &mut obs_buf);
        let key = actor_cache_key(&obs_buf, mask);
        if let Some(&cached_lp) = cache.actor_map.get(&key) {
            lp_buf = cached_lp;
        } else {
            backend.infer_actor_one_tls(&obs_buf, mask, &mut lp_buf);
            if cache.actor_map.len() >= ACTOR_CACHE_CAP {
                cache.actor_map.clear();
            }
            cache.actor_map.insert(key, lp_buf);
        }
        (&obs_buf, &lp_buf)
    };

    let mctx = current_math_ctx();
    if mctx.active && allow_fast_exit {
        // MATH30-B v1.1 selective fast-path: full search through R18, R98-99, lp==0,
        // overkill/Rule-2/CoolOff danger, and EVERY bust-risk board turn (protecting Zero-Death);
        // fast-path strictly zero-bust safe R19-97 turns.
        let room = state.player_alcohol_max - state.player_alcohol;
        let max_mult = (0..3)
            .filter(|&s| state.glass_intact[s] && state.first_player_pick != Some(s))
            .map(|s| state.glass_mult[s].max(1))
            .max()
            .unwrap_or(1);
        let overkill_danger = state.has_active_fam_rule(2)
            || (max_mult >= 2 && room <= 18)
            || room <= 10;
        let cool_danger = state.player_alcohol_max <= 8;
        if state.round > 18
            && state.round < 98
            && state.lp > 0
            && !overkill_danger
            && !cool_danger
        {
            let pol_act = select_greedy_action(lp, mask);
            let pol_prob = symmetric_class_prob(state, mask, lp, pol_act);
            let skip = if state.phase == Phase::SoulShop {
                state.round > 30 && state.lp >= 2 && pol_prob >= 0.85
            } else {
                let has_bust = state.is_board_phase() && board_bust_risk(obs).1 > 0.0;
                !has_bust
            };
            if skip {
                return SearchDecision {
            d_gap: 0., r_hat: 0., level: 0,
                    action: pol_act,
                    pi: one_hot_action(pol_act),
                    root_lp: *lp,
                    disagreed: false,
                    low_conf: false,
                    has_bust_risk: false,
                };
            }
        }
    }

    let (action, pi) = match state.phase {
        Phase::SelectGlass => search_select_glass(
            data,
            backend,
            state,
            &legal,
            mask,
            lp,
            cache,
            trace.as_deref_mut(),
        ),
        Phase::TrickPhase => search_trick_phase(
            data,
            backend,
            state,
            obs,
            mask,
            lp,
            cache,
            trace.as_deref_mut(),
        ),
        Phase::BoardReroll => search_board_reroll(
            data,
            backend,
            state,
            mask,
            lp,
            allow_fast_exit,
            cache,
            trace.as_deref_mut(),
        ),
        Phase::FamRuleSuggest => {
            search_fam_rule_suggest(data, backend, state, mask, lp, cache, trace.as_deref_mut())
        }
        Phase::DiscardExcess => search_discard_excess(
            data,
            backend,
            state,
            &legal,
            mask,
            lp,
            cache,
            trace.as_deref_mut(),
        ),
        Phase::SoulShop => search_soul_shop(data, backend, state, mask, lp, cache, trace),
        Phase::Terminal { .. } => (legal[0], one_hot_action(legal[0])),
    };

    let pol_act = if v4_ctx().is_some() {crate::select_greedy_action_canonical(state,lp,mask)} else {select_greedy_action(lp,mask)};
    let equiv_chosen = symmetric_equiv_actions(state, mask, action);
    let disagreed = !equiv_chosen.contains(&pol_act);
    // Heuristic DAgger criticality gate: mark states whose symmetry-class policy mass < 0.85
    // as low-confidence for search distillation up-weighting.
    let class_lps: Vec<f32> = equiv_chosen.iter().map(|&a| lp[a]).collect();
    let low_conf = logsumexp_slice(&class_lps).exp() < 0.85;
    let has_bust_risk = state.is_board_phase() && board_bust_risk(obs).1 > 0.0;
    SearchDecision {
        d_gap: 0., r_hat: 0., level: 1,
        action,
        pi,
        root_lp: *lp,
        disagreed,
        low_conf,
        has_bust_risk,
    }
}

#[inline]
fn terminal_or_outcome_node(
    ctx: RootCtx,
    st: &ChallengeState,
    leaf_states: &mut Vec<ChallengeState>,
) -> Option<SearchNode> {
    let bust_flag = if ctx.charge_bust { 1.0 } else { 0.0 };
    if matches!(st.phase, Phase::Terminal { cleared: false }) {
        Some(SearchNode::Terminal(TreeEval {
            p_end05: st.ended_by_trip as u8 as f32,
            bust: bust_flag,
            v_round: 0.0,
            v_rounds: 0.0,
            p_clear: 0.0,
            p_nd: 0.0,
        }))
    } else if matches!(st.phase, Phase::Terminal { cleared: true }) {
        let p_nd = if st.total_busts == ctx.busts {
            1.0
        } else {
            0.0
        };
        Some(SearchNode::Terminal(TreeEval {
            p_end05: 0.0,
            bust: 0.0,
            v_round: ctx.win_turn_disc(st),
            v_rounds: 0.0,
            p_clear: 1.0,
            p_nd,
        }))
    } else if st.total_busts > ctx.busts {
        if st.trip_death_pending && ctx.trip_death_chance > 0.0 {
            let death_eval = TreeEval {
            p_end05: 1.0,
                bust: bust_flag,
                v_round: 0.0,
                v_rounds: 0.0,
                p_clear: 0.0,
                p_nd: 0.0,
            };
            if ctx.trip_death_chance >= 1.0 {
                return Some(SearchNode::Terminal(death_eval));
            }
            let mut survive_st = st.clone();
            survive_st.trip_death_pending = false;
            let idx = leaf_states.len();
            leaf_states.push(survive_st);
            return Some(SearchNode::Chance(vec![
                (ctx.trip_death_chance, 0.0, SearchNode::Terminal(death_eval)),
                (
                    1.0 - ctx.trip_death_chance,
                    0.0,
                    SearchNode::BustLeaf(idx, bust_flag),
                ),
            ]));
        }
        let idx = leaf_states.len();
        leaf_states.push(st.clone());
        Some(SearchNode::BustLeaf(idx, bust_flag))
    } else if is_round_won(ctx.round, ctx.is_win_shop, st) {
        let idx = leaf_states.len();
        leaf_states.push(st.clone());
        Some(SearchNode::RoundWinLeaf(idx, ctx.win_turn_disc(st)))
    } else {
        None
    }
}

/// Gate for adaptive Turn `t+1` lookahead on last-life, immediate-danger, lethal-range, or Doping states.
#[inline]
fn should_expand_second_turn(state: &ChallengeState) -> bool {
    if v43_opt().is_some_and(|o| o.deep_early && state.round <= o.deep_early_max_round) {
        return true;
    }
    if let Some(c) = v4_ctx() {
        if c.force_l2 { return true; }
        if c.level == 2
            && (state.round <= 18
                || state.round >= 98
                || state.lp == 0
                || state.player_alcohol + 8 >= state.player_alcohol_max)
        {
            return true;
        }
    }
    let m = current_math_ctx();
    if m.active
        && (state.round >= 98
            || (state.round <= 18 && state.player_alcohol + 8 >= state.player_alcohol_max)
            || (state.has_active_fam_rule(2)
                && state.player_alcohol + 10 >= state.player_alcohol_max))
    {
        return true;
    }
    state.lp == 0
        || state.pending_doping_casts != [0; 4]
        || state.player_alcohol + 6 >= state.player_alcohol_max
        || state.fam_alcohol + 15 >= state.fam_alcohol_max
        || (state.player_alcohol * 2 >= state.player_alcohol_max
            && state
                .hand
                .iter()
                .any(|c| matches!(c.kind, CardKind::Active(k) if k as usize == TRICK_DOPING)))
}

#[inline]
fn push_leaf(
    ctx: RootCtx,
    leaf_states: &mut Vec<ChallengeState>,
    st: ChallengeState,
) -> SearchNode {
    let disc = ctx.leaf_turn_disc(&st);
    let idx = leaf_states.len();
    leaf_states.push(st);
    SearchNode::Leaf(idx, disc)
}

struct FrontierItem {
    root_idx: usize,
    slot_id: usize,
    state: ChallengeState,
    prev_act: Option<usize>,
    weight: f32,
}

#[inline]
fn reserve_frontier(
    queue: &mut Vec<FrontierItem>,
    frontier_nodes: &mut Vec<SearchNode>,
    root_idx: usize,
    state: ChallengeState,
) -> SearchNode {
    reserve_frontier_weighted(queue, frontier_nodes, root_idx, state, None, 1.0)
}

#[inline]
fn reserve_frontier_weighted(
    queue: &mut Vec<FrontierItem>,
    frontier_nodes: &mut Vec<SearchNode>,
    root_idx: usize,
    state: ChallengeState,
    prev_act: Option<usize>,
    weight: f32,
) -> SearchNode {
    let slot_id = frontier_nodes.len();
    frontier_nodes.push(SearchNode::Placeholder);
    queue.push(FrontierItem {
        root_idx,
        slot_id,
        state,
        prev_act,
        weight,
    });
    SearchNode::Frontier(slot_id)
}

/// THEORY18-T2: Exact public slot equivalence requiring identical local glass attributes AND
/// exact S_3 joint-belief automorphism `slots_jointly_symmetric(i, j)` (never merges same-marginal
/// non-symmetric beliefs).
pub fn slots_are_equivalent(st: &ChallengeState, i: usize, j: usize) -> bool {
    if i == j {
        return i < 3;
    }
    if i >= 3 || j >= 3 {
        return false;
    }
    st.glass_intact[i] == st.glass_intact[j]
        && st.glass_opened[i] == st.glass_opened[j]
        && st.glass_mult[i] == st.glass_mult[j]
        && (st.first_player_pick == Some(i)) == (st.first_player_pick == Some(j))
        && (!st.glass_opened[i] || st.glass_drinks[i] == st.glass_drinks[j])
        && st.belief.slots_jointly_symmetric(i, j)
}

pub fn slot_signature(st: &ChallengeState, slot: usize) -> SlotSig {
    let dist = st.belief.slot_drink_distribution(slot);
    let mut q = [0i64; NUM_DRINKS];
    for (i, &p) in dist.iter().enumerate() {
        q[i] = (p * 1_000_000.0).round() as i64;
    }
    (
        st.glass_intact[slot],
        st.glass_opened[slot],
        st.glass_mult[slot],
        st.first_player_pick == Some(slot),
        q,
    )
}

/// Returns all legal actions sharing the exact S_3 joint-belief symmetry equivalence class with `act`.
fn symmetric_equiv_actions(state: &ChallengeState, mask: &[bool], act: usize) -> Vec<usize> {
    if (9..=23).contains(&act) {
        let family = (act - 9) / 3;
        let base = 9 + family * 3;
        let slot = (act - 9) % 3;
        let equiv: Vec<usize> = (base..base + 3)
            .filter(|&a2| mask[a2] && slots_are_equivalent(state, (a2 - 9) % 3, slot))
            .collect();
        if !equiv.is_empty() {
            return equiv;
        }
    } else if (24..=26).contains(&act) {
        let slot = act - 24;
        let equiv: Vec<usize> = (24..=26)
            .filter(|&a2| mask[a2] && slots_are_equivalent(state, a2 - 24, slot))
            .collect();
        if !equiv.is_empty() {
            return equiv;
        }
    }
    vec![act]
}

fn filter_symmetric_trick_actions(st: &ChallengeState, actions: &[usize]) -> Vec<usize> {
    let mut out = Vec::with_capacity(actions.len());
    let mut seen: Vec<(usize, usize)> = Vec::new();
    for &act in actions {
        if (9..=23).contains(&act) {
            let family = (act - 9) / 3;
            let slot = (act - 9) % 3;
            if seen
                .iter()
                .any(|&(f2, s2)| f2 == family && slots_are_equivalent(st, s2, slot))
            {
                continue;
            }
            seen.push((family, slot));
        }
        out.push(act);
    }
    out
}

fn best_slot_in_range(mask: &[bool], lp: &[f32], range: std::ops::Range<usize>) -> Option<usize> {
    range
        .filter(|&a| mask[a])
        .max_by(|&a, &b| lp[a].total_cmp(&lp[b]))
}

fn trick_root_candidates(
    data: &GameData,
    state: &ChallengeState,
    obs: &[f32],
    lp: &[f32],
    mask: &[bool],
) -> Vec<usize> {
    let mut legal: Vec<usize> = (0..NUM_ACTIONS).filter(|&i| mask[i]).collect();
    legal.sort_by(|&a, &b| lp[b].total_cmp(&lp[a]));
    let dedup = filter_symmetric_trick_actions(state, &legal);

    // V4.4-U1 (Manuscripts 10, 11, 14): exact zero root candidate omission (`R_omit_root == 0`)
    // in high-risk regimes (R1-R14, LP==0, R98-99) — retain EVERY symmetry-inequivalent legal
    // action (excluding guaranteed CoolOff self-destruct when another legal action exists).
    if v43_opt().is_some_and(|o| o.complementary_coverage)
        && (state.round <= 14 || state.lp <= 0 || state.round >= 98)
    {
        let cool_act = Action::UseCoolOff.to_index();
        let cool_fatal = state.cool_off_would_self_destruct(data);
        let filtered: Vec<usize> = dedup
            .iter()
            .copied()
            .filter(|&a| !(cool_fatal && a == cool_act))
            .collect();
        if !filtered.is_empty() {
            return filtered;
        }
        return dedup;
    }

    let mut out: Vec<usize> = dedup.iter().copied().take(4).collect();
    let mut maybe_push = |a: usize| {
        if mask[a] && !out.contains(&a) {
            out.push(a);
        }
    };

    maybe_push(Action::EndTrickPhase.to_index());
    maybe_push(Action::UseDoubleFist.to_index());
    maybe_push(Action::UseBellOfConfusion.to_index());
    maybe_push(Action::UseDoping.to_index());
    maybe_push(Action::UsePukeyKiss.to_index());
    // Ensure every offensive/info trick family in hand is explored via its top-prior slot.
    for r in [9..12, 12..15, 15..18, 21..24] {
        if let Some(a) = best_slot_in_range(mask, lp, r) {
            maybe_push(a);
        }
    }

    let (_, max_bust) = board_bust_risk(obs);
    if max_bust > 0.0 {
        maybe_push(Action::UseResettingShot.to_index());
        for a in 18..21 {
            maybe_push(a);
        }
        if !state.cool_off_would_self_destruct(data) {
            maybe_push(Action::UseCoolOff.to_index());
        }
    }

    filter_symmetric_trick_actions(state, &out)
}

fn trick_inner_candidates(
    data: &GameData,
    state: &ChallengeState,
    obs: &[f32],
    lp: &[f32],
    mask: &[bool],
    is_last_ply: bool,
) -> Vec<usize> {
    let reset_act = Action::UseResettingShot.to_index();
    let mut legal: Vec<usize> = (0..NUM_ACTIONS)
        .filter(|&i| mask[i] && (!is_last_ply || i != reset_act))
        .collect();
    legal.sort_by(|&a, &b| lp[b].total_cmp(&lp[a]));
    let dedup = filter_symmetric_trick_actions(state, &legal);

    let v44_cov = v43_opt().is_some_and(|o| o.complementary_coverage)
        && (state.round <= 14 || state.lp <= 0 || state.round >= 98);
    let mut out: Vec<usize> = dedup.into_iter().take(if v44_cov { 3 } else { 2 }).collect();
    let mut maybe_push = |a: usize| {
        if mask[a] && (!is_last_ply || a != reset_act) && !out.contains(&a) {
            out.push(a);
        }
    };

    maybe_push(Action::EndTrickPhase.to_index());
    // Keep core offensive combo finishers (Blessing -> Bell) while avoiding combinatorial blowup.
    maybe_push(Action::UseBellOfConfusion.to_index());
    if let Some(a) = best_slot_in_range(mask, lp, 12..15) {
        maybe_push(a);
    }
    if v44_cov {
        // V4.4-U1: preserve complementary tactical families on inner plies (info/tempo/reset/defense)
        // so multi-step rescue combos cannot be silently pruned before ensemble evaluation.
        maybe_push(Action::UseDoubleFist.to_index());
        maybe_push(Action::UseDoping.to_index());
        maybe_push(Action::UsePukeyKiss.to_index());
        if !is_last_ply {
            maybe_push(reset_act);
        }
        if !state.cool_off_would_self_destruct(data) {
            maybe_push(Action::UseCoolOff.to_index());
        }
        for r in [9..12, 15..18, 18..21, 21..24] {
            if let Some(a) = best_slot_in_range(mask, lp, r) {
                maybe_push(a);
            }
        }
    }

    let (min_bust, max_bust) = board_bust_risk(obs);
    if max_bust > 0.0 {
        if let Some(a) = best_slot_in_range(mask, lp, 9..12) {
            maybe_push(a);
        }
        for a in 18..21 {
            maybe_push(a);
        }
    }
    if min_bust > 0.0 {
        if !is_last_ply {
            maybe_push(reset_act);
        }
        maybe_push(Action::UsePukeyKiss.to_index());
        if !state.cool_off_would_self_destruct(data) {
            maybe_push(Action::UseCoolOff.to_index());
        }
        if let Some(a) = best_slot_in_range(mask, lp, 15..18) {
            maybe_push(a);
        }
    }
    filter_symmetric_trick_actions(state, &out)
}

/// Exact mandatory-discard dominance: returns all legal actions for card types with
/// `cnt > hand_limit`, which MUST be discarded at least once on every optimal path.
pub fn mandatory_discard_actions(state: &ChallengeState, mask: &[bool]) -> Vec<usize> {
    let keep_target = state.hand_limit as usize;
    if state.phase != Phase::DiscardExcess || state.hand.len() <= keep_target {
        return Vec::new();
    }
    let mut groups: Vec<(CardKind, usize)> = Vec::new();
    for card in &state.hand {
        if let Some(entry) = groups.iter_mut().find(|(k, _)| *k == card.kind) {
            entry.1 += 1;
        } else {
            groups.push((card.kind, 1));
        }
    }
    groups.sort_by_key(|(k, _)| k.type_index());
    groups
        .into_iter()
        .filter_map(|(kind, cnt)| {
            if cnt > keep_target {
                let act = Action::DiscardCardType(kind).to_index();
                mask[act].then_some(act)
            } else {
                None
            }
        })
        .collect()
}

fn expand_glass_decision(
    data: &GameData,
    st: &ChallengeState,
    steps_taken: u8,
    ctx: RootCtx,
    root_idx: usize,
    enable_turn2: bool,
    bufs: &mut SearchTreeBufs,
) -> SearchNode {
    let mut mask = [false; NUM_ACTIONS];
    st.legal_action_mask(data, &mut mask);
    let legal: Vec<usize> = (24..=26).filter(|&a| mask[a]).collect();
    let mut seen_slots: Vec<usize> = Vec::with_capacity(3);
    let mut children = Vec::with_capacity(3);
    for act in legal {
        let slot = act - 24;
        if seen_slots.iter().any(|&s2| slots_are_equivalent(st, s2, slot)) {
            continue;
        }
        seen_slots.push(slot);
        children.push(expand_glass_action(
            data,
            st,
            act,
            steps_taken,
            ctx,
            root_idx,
            enable_turn2,
            bufs,
        ));
    }
    if children.is_empty() {
        push_leaf(ctx, &mut bufs.leaf_states, st.clone())
    } else {
        SearchNode::Max(children)
    }
}

/// Routes a surviving same-round post-Cheer state (`SelectGlass` or `UseBreakthrough`)
/// into Turn `t+1`'s stratified frontier queue when `enable_turn2` is active, or evaluates
/// it directly as a Critic leaf otherwise.
fn post_cheer_node(
    data: &GameData,
    next_st: ChallengeState,
    ctx: RootCtx,
    root_idx: usize,
    enable_turn2: bool,
    bufs: &mut SearchTreeBufs,
) -> SearchNode {
    if enable_turn2 && next_st.phase == Phase::BoardReroll {
        let boards = next_st.deal_stratified_next_boards(data, ctx.crn ^ 0x7777, 0x7777);
        let turn2_ctx = RootCtx {
            turns_elapsed: ctx.turns_elapsed + 1,
            charge_bust: false,
            ..ctx
        };
        let mut ch = Vec::with_capacity(boards.len());
        for (p2, mut b_st) in boards {
            b_st.step(data, Action::AcceptBoard.to_index());
            let r2 = next_st.transition_round_reward(&b_st);
            let n2 = if let Some(term) =
                terminal_or_outcome_node(turn2_ctx, &b_st, &mut bufs.leaf_states)
            {
                term
            } else if b_st.phase == Phase::TrickPhase {
                reserve_frontier_weighted(
                    &mut bufs.turn2_queue,
                    &mut bufs.frontier_nodes,
                    root_idx,
                    b_st,
                    None,
                    p2,
                )
            } else {
                push_leaf(turn2_ctx, &mut bufs.leaf_states, b_st)
            };
            ch.push((p2, r2, n2));
        }
        SearchNode::Chance(ch)
    } else if enable_turn2 && next_st.phase == Phase::FamRuleSuggest {
        let fa_br = next_st.belief_fam_accept_branches(data, ctx.crn ^ 0x7777, 0x7777);
        let turn2_ctx = RootCtx {
            turns_elapsed: ctx.turns_elapsed + 1,
            charge_bust: false,
            ..ctx
        };
        let mut ch = Vec::with_capacity(fa_br.len());
        for (p2, b_st) in fa_br {
            let (r2, n2) = advance_to_trick_frontier_into(
                data, &next_st, b_st, turn2_ctx, root_idx, true, bufs,
            );
            ch.push((p2, r2, n2));
        }
        SearchNode::Chance(ch)
    } else {
        push_leaf(ctx, &mut bufs.leaf_states, next_st)
    }
}

#[allow(clippy::too_many_arguments)]
fn expand_glass_action(
    data: &GameData,
    st: &ChallengeState,
    action: usize,
    steps_taken: u8,
    ctx: RootCtx,
    root_idx: usize,
    enable_turn2: bool,
    bufs: &mut SearchTreeBufs,
) -> SearchNode {
    let branches = st.belief_select_glass_branches(data, action, ctx.crn);
    let mut children = Vec::with_capacity(branches.len());
    for (prob, next_st) in branches {
        let r = st.transition_round_reward(&next_st);
        let node =
            if let Some(term) = terminal_or_outcome_node(ctx, &next_st, &mut bufs.leaf_states) {
                term
            } else if next_st.phase == Phase::SelectGlass && steps_taken < 2 {
                expand_glass_decision(
                    data,
                    &next_st,
                    steps_taken + 1,
                    ctx,
                    root_idx,
                    enable_turn2,
                    bufs,
                )
            } else {
                post_cheer_node(data, next_st, ctx, root_idx, enable_turn2, bufs)
            };
        children.push((prob, r, node));
    }
    SearchNode::Chance(children)
}

fn close_trick_by_end(
    data: &GameData,
    st: &ChallengeState,
    ctx: RootCtx,
    root_idx: usize,
    enable_turn2: bool,
    bufs: &mut SearchTreeBufs,
) -> SearchNode {
    let end_br = st.belief_trick_branches(data, Action::EndTrickPhase.to_index(), ctx.crn, 1);
    let (_, st_glass) = end_br.into_iter().next().expect("EndTrickPhase branch");
    let r = st.transition_round_reward(&st_glass);
    let inner = if let Some(term) = terminal_or_outcome_node(ctx, &st_glass, &mut bufs.leaf_states)
    {
        term
    } else if st_glass.phase == Phase::SelectGlass {
        expand_glass_decision(data, &st_glass, 1, ctx, root_idx, enable_turn2, bufs)
    } else {
        push_leaf(ctx, &mut bufs.leaf_states, st_glass)
    };
    SearchNode::Chance(vec![(1.0, r, inner)])
}

#[derive(Default)]
struct SearchTreeBufs {
    frontier_queue: Vec<FrontierItem>,
    turn2_queue: Vec<FrontierItem>,
    frontier_nodes: Vec<SearchNode>,
    leaf_states: Vec<ChallengeState>,
}

/// Steps `next_st` past `Phase::BoardReroll` (AcceptBoard) and queues it into either
/// `bufs.frontier_queue` or `bufs.turn2_queue` under `root_idx` if it enters `Phase::TrickPhase`.
fn advance_to_trick_frontier_into(
    data: &GameData,
    parent: &ChallengeState,
    mut next_st: ChallengeState,
    ctx: RootCtx,
    root_idx: usize,
    to_turn2: bool,
    bufs: &mut SearchTreeBufs,
) -> (f32, SearchNode) {
    let r1 = parent.transition_round_reward(&next_st);
    if let Some(term) = terminal_or_outcome_node(ctx, &next_st, &mut bufs.leaf_states) {
        return (r1, term);
    }
    if next_st.phase == Phase::BoardReroll {
        let prev = next_st.clone();
        next_st.step(data, Action::AcceptBoard.to_index());
        let r2 = prev.transition_round_reward(&next_st);
        let node =
            if let Some(term) = terminal_or_outcome_node(ctx, &next_st, &mut bufs.leaf_states) {
                term
            } else if next_st.phase == Phase::TrickPhase {
                let q = if to_turn2 {
                    &mut bufs.turn2_queue
                } else {
                    &mut bufs.frontier_queue
                };
                reserve_frontier(q, &mut bufs.frontier_nodes, root_idx, next_st)
            } else {
                push_leaf(ctx, &mut bufs.leaf_states, next_st)
            };
        (r1 + r2, node)
    } else if next_st.phase == Phase::TrickPhase {
        let q = if to_turn2 {
            &mut bufs.turn2_queue
        } else {
            &mut bufs.frontier_queue
        };
        (
            r1,
            reserve_frontier(q, &mut bufs.frontier_nodes, root_idx, next_st),
        )
    } else {
        (r1, push_leaf(ctx, &mut bufs.leaf_states, next_st))
    }
}

fn advance_to_trick_frontier(
    data: &GameData,
    parent: &ChallengeState,
    next_st: ChallengeState,
    ctx: RootCtx,
    root_idx: usize,
    bufs: &mut SearchTreeBufs,
) -> (f32, SearchNode) {
    advance_to_trick_frontier_into(data, parent, next_st, ctx, root_idx, false, bufs)
}

/// Multi-ply iterative batched `TrickPhase` frontier expander using actor-only `SearchBackend`
/// backed by the exact `LeafCache` actor-output cache.
#[allow(clippy::too_many_arguments)]
fn resolve_trick_frontiers<B: SearchBackend>(
    data: &GameData,
    backend: B,
    ctx: RootCtx,
    max_extra_plies: usize,
    frontier_cap: usize,
    enable_turn2: bool,
    bufs: &mut SearchTreeBufs,
    cache: &mut LeafCache,
) {
    let mut current_queue = std::mem::take(&mut bufs.frontier_queue);
    for ply in 0..max_extra_plies {
        if current_queue.is_empty() {
            break;
        }
        let is_last_ply = ply + 1 == max_extra_plies;
        let ply_turn2 = enable_turn2;
        // V4.5-U5a (Manuscript 13 + Transposition DAG): 100% bit-exact lossless tree-internal
        // frontier deduplication BEFORE `frontier_cap` truncation. Any two items at the same
        // ply with identical deterministic state (`eq_ignoring_rng`) and identical `prev_act`
        // produce bit-identical subtrees; redirect duplicates to the canonical slot and sum
        // their probability mass so `frontier_cap` serves strictly unique states.
        if v45_active() && current_queue.len() > 1 {
            let mut dedup_q: Vec<FrontierItem> = Vec::with_capacity(current_queue.len());
            let mut buckets: HashMap<u64, Vec<usize>> = HashMap::with_capacity(current_queue.len());
            for item in current_queue {
                let st = &item.state;
                let bk = ((st.round as u64) << 52)
                    ^ ((st.turn_in_round as u64) << 44)
                    ^ ((st.player_alcohol as u32 as u64) << 32)
                    ^ ((st.fam_alcohol as u32 as u64) << 20)
                    ^ ((st.coins as u32 as u64) << 8)
                    ^ ((st.hand.len() as u64) << 3)
                    ^ (st.lp as u32 as u64)
                    ^ (item.prev_act.map_or(0xFFu64, |a| a as u64).wrapping_mul(0x9e37_79b9));
                let entry = buckets.entry(bk).or_default();
                let mut merged = false;
                for &idx in entry.iter() {
                    if dedup_q[idx].prev_act == item.prev_act
                        && dedup_q[idx].state.eq_ignoring_rng(&item.state)
                    {
                        bufs.frontier_nodes[item.slot_id] = SearchNode::Frontier(dedup_q[idx].slot_id);
                        dedup_q[idx].weight += item.weight;
                        merged = true;
                        break;
                    }
                }
                if !merged {
                    let idx = dedup_q.len();
                    dedup_q.push(item);
                    entry.push(idx);
                }
            }
            current_queue = dedup_q;
        }
        if current_queue.len() > frontier_cap {
            if v45_active() {
                // V4.5-U4a (Manuscripts 4 & 13): preserve highest probability-mass frontiers per root
                // before round-robin truncation so fringe 1% branches never displace core mass.
                current_queue.sort_by(|a, b| b.weight.total_cmp(&a.weight));
            }
            let max_root = current_queue
                .iter()
                .map(|it| it.root_idx)
                .max()
                .unwrap_or(0);
            let mut seen_per_root = vec![0usize; max_root + 1];
            let mut ranked: Vec<(usize, usize, FrontierItem)> = current_queue
                .into_iter()
                .map(|it| {
                    let seq = seen_per_root[it.root_idx];
                    seen_per_root[it.root_idx] += 1;
                    (seq, it.root_idx, it)
                })
                .collect();
            ranked.sort_by_key(|&(seq, r, _)| (seq, r));
            current_queue = ranked.into_iter().map(|(_, _, it)| it).collect();
            for item in current_queue.drain(frontier_cap..) {
                bufs.frontier_nodes[item.slot_id] = if ctx.charge_bust {
                    close_trick_by_end(data, &item.state, ctx, item.root_idx, false, bufs)
                } else {
                    push_leaf(ctx, &mut bufs.leaf_states, item.state)
                };
            }
        }

        let nf = current_queue.len();
        let mut f_obs = vec![0.0f32; nf * OBS_DIM];
        let mut f_mask = vec![false; nf * NUM_ACTIONS];
        let mut f_lp = vec![0.0f32; nf * NUM_ACTIONS];

        cache.a_miss_obs.clear();
        cache.a_miss_mask.clear();
        cache.a_miss_keys.clear();
        cache.a_miss_map.clear();
        cache.a_miss_slot.clear();
        cache.a_miss_slot.resize(nf, usize::MAX);

        for (i, item) in current_queue.iter().enumerate() {
            debug_assert_eq!(item.state.phase, Phase::TrickPhase);
            let obs_dst = &mut f_obs[i * OBS_DIM..(i + 1) * OBS_DIM];
            let mask_dst = &mut f_mask[i * NUM_ACTIONS..(i + 1) * NUM_ACTIONS];
            item.state.write_obs(data, obs_dst);
            item.state.legal_action_mask(data, mask_dst);
            let key = actor_cache_key(obs_dst, mask_dst);
            if let Some(&cached_lp) = cache.actor_map.get(&key) {
                f_lp[i * NUM_ACTIONS..(i + 1) * NUM_ACTIONS].copy_from_slice(&cached_lp);
            } else if let Some(&slot) = cache.a_miss_map.get(&key) {
                cache.a_miss_slot[i] = slot;
            } else {
                let slot = cache.a_miss_keys.len();
                cache.a_miss_map.insert(key, slot);
                cache.a_miss_keys.push(key);
                cache.a_miss_obs.extend_from_slice(obs_dst);
                cache.a_miss_mask.extend_from_slice(mask_dst);
                cache.a_miss_slot[i] = slot;
            }
        }
        let n_miss = cache.a_miss_keys.len();
        if n_miss > 0 {
            cache.a_miss_lp.resize(n_miss * NUM_ACTIONS, 0.0);
            backend.infer_batch_actor_seq(
                &cache.a_miss_obs,
                &cache.a_miss_mask,
                n_miss,
                &mut cache.a_miss_lp,
            );
            for (i, &slot) in cache.a_miss_slot.iter().enumerate() {
                if slot != usize::MAX {
                    f_lp[i * NUM_ACTIONS..(i + 1) * NUM_ACTIONS].copy_from_slice(
                        &cache.a_miss_lp[slot * NUM_ACTIONS..(slot + 1) * NUM_ACTIONS],
                    );
                }
            }
            if cache.actor_map.len() + n_miss > ACTOR_CACHE_CAP {
                cache.actor_map.clear();
            }
            for (slot, &key) in cache.a_miss_keys.iter().enumerate() {
                let mut arr = [0.0f32; NUM_ACTIONS];
                arr.copy_from_slice(&cache.a_miss_lp[slot * NUM_ACTIONS..(slot + 1) * NUM_ACTIONS]);
                cache.actor_map.insert(key, arr);
            }
        }

        let ply_crn = ctx.crn ^ ((ply as u64 + 1).wrapping_mul(0x1000_0000_01b3));
        let mut next_queue: Vec<FrontierItem> = Vec::new();

        for (i, item) in current_queue.into_iter().enumerate() {
            let obs_slice = &f_obs[i * OBS_DIM..(i + 1) * OBS_DIM];
            let lp_slice = &f_lp[i * NUM_ACTIONS..(i + 1) * NUM_ACTIONS];
            let mask_slice = &f_mask[i * NUM_ACTIONS..(i + 1) * NUM_ACTIONS];
            let cands = trick_inner_candidates(
                data,
                &item.state,
                obs_slice,
                lp_slice,
                mask_slice,
                is_last_ply,
            );

            let mut max_children = Vec::with_capacity(cands.len());
            for act in cands {
                // THEORY18-T2 (T18-2B): lossless V4 canonical order pruning when mask == 0.
                if v4_ctx().is_some()
                    && let Some(prev) = item.prev_act
                    && act < prev
                    && trick_pair_no_prune_mask(data, &item.state, prev, act) == 0
                {
                    continue;
                }
                let branches =
                    item.state
                        .belief_trick_branches(data, act, ply_crn, RESETTING_SHOT_INNER_K);
                let mut chance_children = Vec::with_capacity(branches.len());
                for (prob, next_st) in branches {
                    let r = item.state.transition_round_reward(&next_st);
                    let node = if let Some(term) =
                        terminal_or_outcome_node(ctx, &next_st, &mut bufs.leaf_states)
                    {
                        term
                    } else if next_st.phase == Phase::SelectGlass {
                        expand_glass_decision(
                            data,
                            &next_st,
                            1,
                            ctx,
                            item.root_idx,
                            ply_turn2,
                            bufs,
                        )
                    } else if next_st.phase == Phase::TrickPhase {
                        if is_last_ply {
                            close_trick_by_end(data, &next_st, ctx, item.root_idx, ply_turn2, bufs)
                        } else {
                            reserve_frontier_weighted(
                                &mut next_queue,
                                &mut bufs.frontier_nodes,
                                item.root_idx,
                                next_st,
                                Some(act),
                                item.weight * prob,
                            )
                        }
                    } else {
                        post_cheer_node(data, next_st, ctx, item.root_idx, ply_turn2, bufs)
                    };
                    chance_children.push((prob, r, node));
                }
                max_children.push(SearchNode::Chance(chance_children));
            }
            bufs.frontier_nodes[item.slot_id] = SearchNode::Max(max_children);
        }

        current_queue = next_queue;
    }

    for item in current_queue {
        bufs.frontier_nodes[item.slot_id] = if ctx.charge_bust {
            close_trick_by_end(data, &item.state, ctx, item.root_idx, false, bufs)
        } else {
            push_leaf(ctx, &mut bufs.leaf_states, item.state)
        };
    }
}

/// Resolves queued Turn `t+1` frontiers with 1 fast trick ply terminating cleanly at leaves.
/// Sets `charge_bust = false` and `turns_elapsed = ctx.turns_elapsed + 1` so Turn `t+1` remains
/// strictly martingale-consistent with `Leaf` nodes.
fn resolve_turn2_frontiers<B: SearchBackend>(
    data: &GameData,
    backend: B,
    ctx: RootCtx,
    bufs: &mut SearchTreeBufs,
    cache: &mut LeafCache,
) {
    if bufs.turn2_queue.is_empty() {
        return;
    }
    let turn2_ctx = RootCtx {
        turns_elapsed: ctx.turns_elapsed + 1,
        charge_bust: false,
        crn: ctx.crn ^ 0x9e37_79b9_0000_0002,
        ..ctx
    };
    bufs.frontier_queue = std::mem::take(&mut bufs.turn2_queue);
    let m = current_math_ctx();
    let opt_v43 = v43_opt();
    let v43_early = opt_v43.is_some_and(|o| o.deep_early && ctx.round <= o.deep_early_max_round);
    let (t2_plies, t2_frontier, enable_t3, t3_frontier) = if v43_early {
        let o = opt_v43.unwrap();
        // THEORY19-T1 / V4.4-U4: expand early-round Turn 2 (2 plies) and queue unsettled states for Turn 3.
        (2usize, o.turn2_frontier_cap.max(16), true, o.turn3_frontier_cap.max(12))
    } else if v4_ctx().is_some_and(|c| c.force_l2) && ctx.round <= 14 {
        // V4.2 offline R1-R14 pre-death hindsight replay: deep 2-ply H=2 lookahead bounded by 12-bit pruning.
        (2usize, 20usize, false, 20usize)
    } else if v4_ctx().is_some_and(|c| c.level == 2) || (m.active && (m.round <= 9 || m.lp <= 0)) {
        (MAX_TURN2_TRICK_PLIES, 24usize, false, 20usize)
    } else {
        (MAX_TURN2_TRICK_PLIES, MAX_TURN2_FRONTIER, false, 20usize)
    };
    resolve_trick_frontiers(
        data,
        backend,
        turn2_ctx,
        t2_plies,
        t2_frontier,
        enable_t3,
        bufs,
        cache,
    );
    if enable_t3 && !bufs.turn2_queue.is_empty() {
        // THEORY19-T1 / V4.4-U4 / V4.5-U4b: Turn-3 intra-round settlement sweep.
        // In V4.5 R1-R9 crisis states (LP==0 or near-bust), escalate Turn 3 to 2 plies and
        // run a bounded Turn-4 settlement sweep (cap 16, 1 ply) so early rounds settle cleanly.
        let v45_t4 = v45_active() && ctx.round <= 9 && ctx.root_crisis;
        let turn3_ctx = RootCtx {
            turns_elapsed: turn2_ctx.turns_elapsed + 1,
            charge_bust: false,
            crn: ctx.crn ^ 0x9e37_79b9_0000_0003,
            ..ctx
        };
        bufs.frontier_queue = std::mem::take(&mut bufs.turn2_queue);
        resolve_trick_frontiers(
            data,
            backend,
            turn3_ctx,
            if v45_t4 { 2 } else { 1 },
            t3_frontier,
            v45_t4,
            bufs,
            cache,
        );
        if v45_t4 && !bufs.turn2_queue.is_empty() {
            let turn4_ctx = RootCtx {
                turns_elapsed: turn3_ctx.turns_elapsed + 1,
                charge_bust: false,
                crn: ctx.crn ^ 0x9e37_79b9_0000_0004,
                ..ctx
            };
            bufs.frontier_queue = std::mem::take(&mut bufs.turn2_queue);
            resolve_trick_frontiers(data, backend, turn4_ctx, 1, 16, false, bufs, cache);
        }
    }
}

#[allow(clippy::too_many_arguments)]
fn search_select_glass<B: SearchBackend>(
    data: &GameData,
    backend: B,
    state: &ChallengeState,
    legal: &[usize],
    mask: &[bool],
    lp: &[f32],
    cache: &mut LeafCache,
    trace: Option<&mut SearchTrace>,
) -> (usize, [f32; NUM_ACTIONS]) {
    let ctx = RootCtx::from_state(data, state);
    let enable_turn2 = should_expand_second_turn(state);
    let mut seen_slots: Vec<usize> = Vec::with_capacity(3);
    let mut root_branches = Vec::with_capacity(3);
    let mut bufs = SearchTreeBufs::default();
    for (root_idx, &act) in legal.iter().enumerate() {
        let slot = act - 24;
        if seen_slots.iter().any(|&s2| slots_are_equivalent(state, s2, slot)) {
            continue;
        }
        seen_slots.push(slot);
        let node = expand_glass_action(data, state, act, 1, ctx, root_idx, enable_turn2, &mut bufs);
        root_branches.push((act, node));
    }
    resolve_turn2_frontiers(data, backend, ctx, &mut bufs, cache);
    pick_best_from_nodes(
        data,
        backend,
        state,
        ctx,
        mask,
        lp,
        root_branches,
        bufs.leaf_states,
        &bufs.frontier_nodes,
        cache,
        trace,
    )
}

#[allow(clippy::too_many_arguments)]
fn search_trick_phase<B: SearchBackend>(
    data: &GameData,
    backend: B,
    state: &ChallengeState,
    obs: &[f32],
    mask: &[bool],
    lp: &[f32],
    cache: &mut LeafCache,
    trace: Option<&mut SearchTrace>,
) -> (usize, [f32; NUM_ACTIONS]) {
    let ctx = RootCtx::from_state(data, state);
    let enable_turn2 = should_expand_second_turn(state);
    let candidates = trick_root_candidates(data, state, obs, lp, mask);
    let mut bufs = SearchTreeBufs::default();
    let mut root_branches = Vec::with_capacity(candidates.len());

    for (root_idx, act) in candidates.into_iter().enumerate() {
        let branches = state.belief_trick_branches(data, act, ctx.crn, RESETTING_SHOT_ROOT_K);
        let mut children = Vec::with_capacity(branches.len());
        for (prob, next_st) in branches {
            let r = state.transition_round_reward(&next_st);
            let node = if let Some(term) =
                terminal_or_outcome_node(ctx, &next_st, &mut bufs.leaf_states)
            {
                term
            } else if next_st.phase == Phase::TrickPhase {
                reserve_frontier_weighted(
                    &mut bufs.frontier_queue,
                    &mut bufs.frontier_nodes,
                    root_idx,
                    next_st,
                    Some(act),
                    prob,
                )
            } else if next_st.phase == Phase::SelectGlass {
                expand_glass_decision(data, &next_st, 1, ctx, root_idx, enable_turn2, &mut bufs)
            } else {
                post_cheer_node(data, next_st, ctx, root_idx, enable_turn2, &mut bufs)
            };
            children.push((prob, r, node));
        }
        root_branches.push((act, SearchNode::Chance(children)));
    }

    resolve_trick_frontiers(
        data,
        backend,
        ctx,
        MAX_TRICK_ROOT_EXTRA_PLIES,
        MAX_TRICK_FRONTIER_PER_PLY,
        enable_turn2,
        &mut bufs,
        cache,
    );
    resolve_turn2_frontiers(data, backend, ctx, &mut bufs, cache);
    pick_best_from_nodes(
        data,
        backend,
        state,
        ctx,
        mask,
        lp,
        root_branches,
        bufs.leaf_states,
        &bufs.frontier_nodes,
        cache,
        trace,
    )
}

#[allow(clippy::too_many_arguments)]
fn search_board_reroll<B: SearchBackend>(
    data: &GameData,
    backend: B,
    state: &ChallengeState,
    mask: &[bool],
    lp: &[f32],
    allow_fast_exit: bool,
    cache: &mut LeafCache,
    trace: Option<&mut SearchTrace>,
) -> (usize, [f32; NUM_ACTIONS]) {
    let ctx = RootCtx::from_state(data, state);
    let accept_act = Action::AcceptBoard.to_index();
    let reroll_act = Action::RerollBoard.to_index();

    // Heuristic eval-only fast-exit (disabled during distillation and disabled in V4.5 early/LP=0
    // regimes where accepting a passive low-value zero-bust board causes lethal Turn 2-4 snowballs).
    let allow_v45_fast = !(v45_active()
        && v43_opt().is_some_and(|o| state.round <= o.deep_early_max_round || state.lp <= 0));
    if allow_fast_exit && allow_v45_fast && state.free_changes_left == 0 && lp[accept_act] > -0.22 {
        let mut fast_bufs = SearchTreeBufs::default();
        let acc_branches = state.belief_board_reroll_branches(data, accept_act, ctx.crn, 0);
        let (_, acc_st) = acc_branches.into_iter().next().expect("AcceptBoard branch");
        let (acc_r, acc_inner) =
            advance_to_trick_frontier(data, state, acc_st, ctx, 0, &mut fast_bufs);
        let acc_node = SearchNode::Chance(vec![(1.0, acc_r, acc_inner)]);
        resolve_trick_frontiers(
            data,
            backend,
            ctx,
            MAX_LOOKAHEAD_TRICK_PLIES,
            MAX_TRICK_FRONTIER_PER_PLY,
            false,
            &mut fast_bufs,
            cache,
        );
        let leaves = eval_leaves_batch(data, backend, &fast_bufs.leaf_states, cache);
        let acc_eval = eval_tree(&acc_node, &leaves, &fast_bufs.frontier_nodes, ctx.w_bust);
        if acc_eval.bust <= BUST_EPS {
            return (accept_act, one_hot_action(accept_act));
        }
    }

    let mut bufs = SearchTreeBufs::default();

    // Accept branch (`root_idx = 0`)
    let acc_branches = state.belief_board_reroll_branches(data, accept_act, ctx.crn, 0);
    let (_, acc_st) = acc_branches.into_iter().next().expect("AcceptBoard branch");
    let (acc_r, acc_inner) = advance_to_trick_frontier(data, state, acc_st, ctx, 0, &mut bufs);
    let acc_node = SearchNode::Chance(vec![(1.0, acc_r, acc_inner)]);

    // THEORY17-T1: When V4 search has >= 2 free rerolls, free rerolls leave coins/rules/hand
    // invariant; evaluate the 1-step stratified outcomes once and run exact backward Bellman DP
    // across all remaining `free_changes_left` in <5us (exact for any free_changes_left >= 2,
    // saving O(m^2) redundant leaf evaluations). Paid rerolls preserve exact post-payment states
    // so non-concave 50/100/150 coin thresholds (THEORY18-T1) remain exact.
    if v4_ctx().is_some() && state.free_changes_left >= 2 {
        let rer_branches = state.belief_board_reroll_branches(data, reroll_act, ctx.crn, 0x1111);
        let mut rer_outcomes = Vec::with_capacity(rer_branches.len());
        for (r_idx, (prob, next_st)) in rer_branches.into_iter().enumerate() {
            let root_idx = 1 + r_idx;
            let r1 = state.transition_round_reward(&next_st);
            let acc1_br = next_st.belief_board_reroll_branches(data, accept_act, ctx.crn, 0);
            let (_, acc1_st) = acc1_br.into_iter().next().expect("AcceptBoard branch");
            let (r_a1, node_a1) =
                advance_to_trick_frontier(data, &next_st, acc1_st, ctx, root_idx, &mut bufs);
            rer_outcomes.push((prob, r1, SearchNode::Chance(vec![(1.0, r_a1, node_a1)])));
        }
        resolve_trick_frontiers(
            data,
            backend,
            ctx,
            MAX_LOOKAHEAD_TRICK_PLIES,
            MAX_TRICK_FRONTIER_PER_PLY,
            false,
            &mut bufs,
            cache,
        );
        // V4.5-U2b: under K-Critic ensemble, run exact free-reroll Bellman DP per critic with
        // locked stopping policy and pass to conservative pairwise-difference LCB selection.
        if v45_active() && trace.is_none() && backend.ensemble_k() > 1 {
            let opt = v43_opt().unwrap();
            let k = backend.ensemble_k();
            let model_leaves = eval_leaves_batch_ensemble(
                data,
                backend,
                &bufs.leaf_states,
                k,
                cache,
                opt.ensemble_leaf_cache,
            );
            let (acc_mean, acc_per) =
                eval_tree_locked_ensemble(&acc_node, &model_leaves, &bufs.frontier_nodes, ctx.w_bust);
            let acc_u: Vec<f32> = acc_per.iter().map(|e| e.utility(ctx.w_bust)).collect();
            let probs: Vec<f32> = rer_outcomes.iter().map(|(p, _, _)| *p).collect();
            let mut mean_utils = Vec::with_capacity(rer_outcomes.len());
            let mut per_utils = vec![Vec::with_capacity(rer_outcomes.len()); k];
            let mut mean_evs = Vec::with_capacity(rer_outcomes.len());
            for (_, r1, node) in &rer_outcomes {
                let (mut mev, pevs) =
                    eval_tree_locked_ensemble(node, &model_leaves, &bufs.frontier_nodes, ctx.w_bust);
                mev.v_rounds += *r1;
                mean_utils.push(mev.utility(ctx.w_bust));
                mean_evs.push(mev);
                for (m, mut pev) in pevs.into_iter().enumerate() {
                    pev.v_rounds += *r1;
                    per_utils[m].push(pev.utility(ctx.w_bust));
                }
            }
            let rer_u_per: Vec<f32> = (0..k)
                .map(|m| exact_free_reroll_bellman(&probs, &per_utils[m], state.free_changes_left as usize))
                .collect();
            let mut rer_mean = acc_mean;
            if !mean_evs.is_empty() {
                let target_u =
                    exact_free_reroll_bellman(&probs, &mean_utils, state.free_changes_left as usize);
                rer_mean = mean_evs[0];
                let du = target_u - rer_mean.utility(ctx.w_bust);
                rer_mean.v_rounds += du;
            }
            return select_ensemble_from_dedup(
                state,
                ctx,
                mask,
                lp,
                vec![(accept_act, acc_mean, acc_u), (reroll_act, rer_mean, rer_u_per)],
                k,
                opt,
            );
        }
        let leaves = eval_leaves_batch(data, backend, &bufs.leaf_states, cache);
        let acc_ev = eval_tree(&acc_node, &leaves, &bufs.frontier_nodes, ctx.w_bust);
        let eval_outcomes: Vec<(f32, TreeEval)> = rer_outcomes
            .iter()
            .map(|(p, r1, node)| {
                let mut ev = eval_tree(node, &leaves, &bufs.frontier_nodes, ctx.w_bust);
                ev.v_rounds += *r1;
                (*p, ev)
            })
            .collect();
        let add_scaled = |a: TreeEval, b: TreeEval, w: f32| TreeEval {
            p_end05: a.p_end05 + w * b.p_end05,
            bust: a.bust + w * b.bust,
            v_round: a.v_round + w * b.v_round,
            v_rounds: a.v_rounds + w * b.v_rounds,
            p_clear: a.p_clear + w * b.p_clear,
            p_nd: a.p_nd + w * b.p_nd,
        };
        let rer_ev = if eval_outcomes.is_empty() {
            acc_ev
        } else {
            let mut v_ev = TreeEval::default();
            for &(p, ev) in &eval_outcomes {
                v_ev = add_scaled(v_ev, ev, p);
            }
            let extra = (state.free_changes_left as usize).saturating_sub(1);
            for _ in 0..extra {
                let v_u = v_ev.utility(ctx.w_bust);
                let mut next_ev = TreeEval::default();
                for &(p, ev) in &eval_outcomes {
                    let chosen = if ev.utility(ctx.w_bust) >= v_u {
                        ev
                    } else {
                        v_ev
                    };
                    next_ev = add_scaled(next_ev, chosen, p);
                }
                v_ev = next_ev;
            }
            v_ev
        };
        return build_search_policy_traced(
            state,
            mask,
            lp,
            &[(accept_act, acc_ev), (reroll_act, rer_ev)],
            ctx.w_bust,
            trace,
        );
    }

    // Multi-reroll DP (`reroll_depth = 2`, `root_idx = 1 + r_idx`)
    let rer_branches = state.belief_board_reroll_branches(data, reroll_act, ctx.crn, 0x1111);
    let mut rer_children = Vec::with_capacity(rer_branches.len());
    for (r_idx, (prob, next_st)) in rer_branches.into_iter().enumerate() {
        let root_idx = 1 + r_idx;
        let r1 = state.transition_round_reward(&next_st);
        let mut choices = Vec::with_capacity(2);
        let acc1_br = next_st.belief_board_reroll_branches(data, accept_act, ctx.crn, 0);
        let (_, acc1_st) = acc1_br.into_iter().next().expect("AcceptBoard branch");
        let (r_a1, node_a1) =
            advance_to_trick_frontier(data, &next_st, acc1_st, ctx, root_idx, &mut bufs);
        choices.push(SearchNode::Chance(vec![(1.0, r_a1, node_a1)]));

        if next_st.phase == Phase::BoardReroll
            && (next_st.free_changes_left > 0
                || next_st.coins >= next_st.current_board_reroll_cost(data))
        {
            let rr2_branches =
                next_st.belief_board_reroll_branches(data, reroll_act, ctx.crn, 0x2222);
            let mut rr2_children = Vec::with_capacity(rr2_branches.len());
            for (p2, rr2_st) in rr2_branches {
                let (r2, node2) =
                    advance_to_trick_frontier(data, &next_st, rr2_st, ctx, root_idx, &mut bufs);
                rr2_children.push((p2, r2, node2));
            }
            choices.push(SearchNode::Chance(rr2_children));
        }

        rer_children.push((prob, r1, SearchNode::Max(choices)));
    }
    let rer_node = SearchNode::Chance(rer_children);

    resolve_trick_frontiers(
        data,
        backend,
        ctx,
        MAX_LOOKAHEAD_TRICK_PLIES,
        MAX_TRICK_FRONTIER_PER_PLY,
        false,
        &mut bufs,
        cache,
    );
    pick_best_from_nodes(
        data,
        backend,
        state,
        ctx,
        mask,
        lp,
        vec![(accept_act, acc_node), (reroll_act, rer_node)],
        bufs.leaf_states,
        &bufs.frontier_nodes,
        cache,
        trace,
    )
}

#[allow(clippy::too_many_arguments)]
fn search_fam_rule_suggest<B: SearchBackend>(
    data: &GameData,
    backend: B,
    state: &ChallengeState,
    mask: &[bool],
    lp: &[f32],
    cache: &mut LeafCache,
    trace: Option<&mut SearchTrace>,
) -> (usize, [f32; NUM_ACTIONS]) {
    let ctx = RootCtx::from_state(data, state);
    let accept_act = Action::AcceptFamRule.to_index();
    let change_act = Action::ChangeFamRule.to_index();

    let mut bufs = SearchTreeBufs::default();

    // AcceptFamRule -> 4-pattern stratified boards -> 2 trick plies -> SelectGlass (`root_idx = 0`)
    let acc_branches = state.belief_fam_accept_branches(data, ctx.crn, 0x3333);
    let mut acc_children = Vec::with_capacity(acc_branches.len());
    for (prob, next_st) in acc_branches {
        let (r, node) = advance_to_trick_frontier(data, state, next_st, ctx, 0, &mut bufs);
        acc_children.push((prob, r, node));
    }
    let acc_node = SearchNode::Chance(acc_children);

    // ChangeFamRule -> analytical top-K proposals (`root_idx = 1 + p_idx`) -> SAME AcceptFamRule + 4-pattern + 2 trick plies!
    let top_k = if v45_active() { 8 } else { FAM_CHANGE_TOP_K };
    let proposals = state.belief_fam_change_branches(data, ctx.crn, top_k);

    if v45_active() && trace.is_none() && !proposals.is_empty() {
        // V4.5-U1: Exact finite-gold multi-reroll Bellman optimal stopping DP for FamRuleSuggest
        // (absorbs Dionysus `offerV` multi-reroll insight + local coin shadow price probe).
        let coins_after_1 = proposals[0].1.coins;
        let mut prop_probs = Vec::with_capacity(proposals.len());
        let mut prop_costs = Vec::with_capacity(proposals.len());
        let mut prop_nodes = Vec::with_capacity(proposals.len());
        let mut min_pos_cost = i32::MAX;
        for (p_idx, (prob, pst)) in proposals.iter().enumerate() {
            let c_i = pst.current_fam_change_cost();
            if c_i > 0 && c_i < min_pos_cost {
                min_pos_cost = c_i;
            }
            prop_probs.push(*prob);
            prop_costs.push(c_i);
            let r1 = state.transition_round_reward(pst);
            let sub_accept = pst.belief_fam_accept_branches(data, ctx.crn, 0x3333);
            let mut sub_ch = Vec::with_capacity(sub_accept.len());
            for (p2, b_st) in sub_accept {
                let (r2, node) = advance_to_trick_frontier(data, pst, b_st, ctx, 1 + p_idx, &mut bufs);
                sub_ch.push((p2, r2, node));
            }
            prop_nodes.push((r1, SearchNode::Chance(sub_ch)));
        }
        let max_extra = if min_pos_cost < i32::MAX && coins_after_1 >= min_pos_cost {
            ((coins_after_1 / min_pos_cost.max(1)) as usize).min(4)
        } else {
            0
        };
        // 1 extra coin-shadow probe on proposal 0 to measure exact local marginal utility per coin.
        let mut probe_info: Option<(i32, f32, SearchNode)> = None;
        if max_extra > 0 {
            let probe_cost = prop_costs[0].max(min_pos_cost).min(coins_after_1);
            if probe_cost > 0 {
                let mut pst_low = proposals[0].1.clone();
                pst_low.coins = (pst_low.coins - probe_cost).max(0);
                let r1 = state.transition_round_reward(&pst_low);
                let sub_accept = pst_low.belief_fam_accept_branches(data, ctx.crn, 0x3333);
                let mut sub_ch = Vec::with_capacity(sub_accept.len());
                for (p2, b_st) in sub_accept {
                    let (r2, node) = advance_to_trick_frontier(
                        data,
                        &pst_low,
                        b_st,
                        ctx,
                        1 + proposals.len(),
                        &mut bufs,
                    );
                    sub_ch.push((p2, r2, node));
                }
                probe_info = Some((probe_cost, r1, SearchNode::Chance(sub_ch)));
            }
        }
        resolve_trick_frontiers(
            data,
            backend,
            ctx,
            MAX_LOOKAHEAD_TRICK_PLIES,
            MAX_TRICK_FRONTIER_PER_PLY,
            false,
            &mut bufs,
            cache,
        );
        if backend.ensemble_k() > 1 {
            let opt = v43_opt().unwrap();
            let k = backend.ensemble_k();
            let model_leaves = eval_leaves_batch_ensemble(
                data,
                backend,
                &bufs.leaf_states,
                k,
                cache,
                opt.ensemble_leaf_cache,
            );
            let (acc_mean, acc_per) =
                eval_tree_locked_ensemble(&acc_node, &model_leaves, &bufs.frontier_nodes, ctx.w_bust);
            let acc_u: Vec<f32> = acc_per.iter().map(|e| e.utility(ctx.w_bust)).collect();
            let mut mean_utils = Vec::with_capacity(prop_nodes.len());
            let mut per_utils = vec![Vec::with_capacity(prop_nodes.len()); k];
            let mut mean_ev0 = acc_mean;
            for (idx, (r1, node)) in prop_nodes.iter().enumerate() {
                let (mut mev, pevs) =
                    eval_tree_locked_ensemble(node, &model_leaves, &bufs.frontier_nodes, ctx.w_bust);
                mev.v_rounds += *r1;
                if idx == 0 {
                    mean_ev0 = mev;
                }
                mean_utils.push(mev.utility(ctx.w_bust));
                for (m, mut pev) in pevs.into_iter().enumerate() {
                    pev.v_rounds += *r1;
                    per_utils[m].push(pev.utility(ctx.w_bust));
                }
            }
            let mut mean_slope = 0.0f32;
            let mut per_slope = vec![0.0f32; k];
            if let Some((pcost, pr1, pnode)) = probe_info {
                let (mut pmev, ppevs) =
                    eval_tree_locked_ensemble(&pnode, &model_leaves, &bufs.frontier_nodes, ctx.w_bust);
                pmev.v_rounds += pr1;
                mean_slope = ((mean_utils[0] - pmev.utility(ctx.w_bust)) / (pcost as f32)).max(0.0);
                for (m, mut pev) in ppevs.into_iter().enumerate() {
                    pev.v_rounds += pr1;
                    per_slope[m] = ((per_utils[m][0] - pev.utility(ctx.w_bust)) / (pcost as f32)).max(0.0);
                }
            }
            let chg_u_per: Vec<f32> = (0..k)
                .map(|m| {
                    exact_fam_reroll_bellman(
                        &prop_probs,
                        &per_utils[m],
                        &prop_costs,
                        coins_after_1,
                        per_slope[m],
                        max_extra,
                    )
                })
                .collect();
            let chg_mean_u = exact_fam_reroll_bellman(
                &prop_probs,
                &mean_utils,
                &prop_costs,
                coins_after_1,
                mean_slope,
                max_extra,
            );
            let mut chg_mean = mean_ev0;
            chg_mean.v_rounds += chg_mean_u - chg_mean.utility(ctx.w_bust);
            return select_ensemble_from_dedup(
                state,
                ctx,
                mask,
                lp,
                vec![(accept_act, acc_mean, acc_u), (change_act, chg_mean, chg_u_per)],
                k,
                opt,
            );
        } else {
            let leaves = eval_leaves_batch(data, backend, &bufs.leaf_states, cache);
            let acc_ev = eval_tree(&acc_node, &leaves, &bufs.frontier_nodes, ctx.w_bust);
            let mut prop_utils = Vec::with_capacity(prop_nodes.len());
            let mut chg_base_ev = TreeEval::default();
            for ((r1, node), &p) in prop_nodes.iter().zip(&prop_probs) {
                let mut ev = eval_tree(node, &leaves, &bufs.frontier_nodes, ctx.w_bust);
                ev.v_rounds += *r1;
                prop_utils.push(ev.utility(ctx.w_bust));
                chg_base_ev.p_end05 += p * ev.p_end05;
                chg_base_ev.bust += p * ev.bust;
                chg_base_ev.v_round += p * ev.v_round;
                chg_base_ev.v_rounds += p * ev.v_rounds;
                chg_base_ev.p_clear += p * ev.p_clear;
                chg_base_ev.p_nd += p * ev.p_nd;
            }
            let slope = if let Some((pcost, pr1, pnode)) = probe_info {
                let mut pev = eval_tree(&pnode, &leaves, &bufs.frontier_nodes, ctx.w_bust);
                pev.v_rounds += pr1;
                ((prop_utils[0] - pev.utility(ctx.w_bust)) / (pcost as f32)).max(0.0)
            } else {
                0.0
            };
            let bellman_u = exact_fam_reroll_bellman(
                &prop_probs,
                &prop_utils,
                &prop_costs,
                coins_after_1,
                slope,
                max_extra,
            );
            let mut chg_ev = chg_base_ev;
            let base_u = chg_base_ev.utility(ctx.w_bust);
            if bellman_u > base_u {
                chg_ev.v_rounds += bellman_u - base_u;
            }
            return build_search_policy_traced(
                state,
                mask,
                lp,
                &[(accept_act, acc_ev), (change_act, chg_ev)],
                ctx.w_bust,
                None,
            );
        }
    }

    let mut chg_children = Vec::with_capacity(proposals.len());
    for (p_idx, (prob, pst)) in proposals.into_iter().enumerate() {
        let r1 = state.transition_round_reward(&pst);
        let sub_accept = pst.belief_fam_accept_branches(data, ctx.crn, 0x3333);
        let mut sub_ch = Vec::with_capacity(sub_accept.len());
        for (p2, b_st) in sub_accept {
            let (r2, node) = advance_to_trick_frontier(data, &pst, b_st, ctx, 1 + p_idx, &mut bufs);
            sub_ch.push((p2, r2, node));
        }
        chg_children.push((prob, r1, SearchNode::Chance(sub_ch)));
    }
    let chg_node = SearchNode::Chance(chg_children);

    resolve_trick_frontiers(
        data,
        backend,
        ctx,
        MAX_LOOKAHEAD_TRICK_PLIES,
        MAX_TRICK_FRONTIER_PER_PLY,
        false,
        &mut bufs,
        cache,
    );
    pick_best_from_nodes(
        data,
        backend,
        state,
        ctx,
        mask,
        lp,
        vec![(accept_act, acc_node), (change_act, chg_node)],
        bufs.leaf_states,
        &bufs.frontier_nodes,
        cache,
        trace,
    )
}

fn enumerate_kept_multisets(
    counts: &[usize],
    target: usize,
    cap: usize,
) -> Option<Vec<Vec<usize>>> {
    fn dfs(
        idx: usize,
        rem: usize,
        counts: &[usize],
        suf_sum: &[usize],
        cur: &mut Vec<usize>,
        out: &mut Vec<Vec<usize>>,
        cap: usize,
    ) -> bool {
        if idx == counts.len() {
            if rem == 0 {
                if out.len() >= cap {
                    return false;
                }
                out.push(cur.clone());
            }
            return true;
        }
        let max_here = counts[idx].min(rem);
        let min_here = rem.saturating_sub(suf_sum[idx + 1]);
        for take in min_here..=max_here {
            cur.push(take);
            if !dfs(idx + 1, rem - take, counts, suf_sum, cur, out, cap) {
                return false;
            }
            cur.pop();
        }
        true
    }

    let n = counts.len();
    let mut suf_sum = vec![0usize; n + 1];
    for i in (0..n).rev() {
        suf_sum[i] = suf_sum[i + 1] + counts[i];
    }
    if suf_sum[0] < target {
        return None;
    }
    let mut cur = Vec::with_capacity(n);
    let mut out = Vec::new();
    if dfs(0, target, counts, &suf_sum, &mut cur, &mut out, cap) {
        Some(out)
    } else {
        None
    }
}

/// Upper bound on a single non-mirroring unlocked drink derived from `data.drinks`
/// used to gate next-turn danger lookahead during DiscardExcess.
fn max_unlocked_single_drink_alc(data: &GameData, state: &ChallengeState) -> i32 {
    let mut max_drink = 0i32;
    for d_idx in 0..NUM_DRINKS {
        let d = data.drink(d_idx);
        if state.is_drink_unlocked(d_idx) && !d.alcohol_follows_bartender {
            max_drink = max_drink.max(state.preview_fam_drink_delta(d, 1, 1));
        }
    }
    max_drink
}

#[allow(clippy::too_many_arguments)]
fn search_discard_excess<B: SearchBackend>(
    data: &GameData,
    backend: B,
    state: &ChallengeState,
    legal: &[usize],
    mask: &[bool],
    lp: &[f32],
    cache: &mut LeafCache,
    trace: Option<&mut SearchTrace>,
) -> (usize, [f32; NUM_ACTIONS]) {
    let ctx = RootCtx::from_state(data, state);
    let keep_target = state.hand_limit as usize;
    if state.hand.len() <= keep_target {
        let act = legal[0];
        return (act, one_hot_action(act));
    }

    let mandatory = mandatory_discard_actions(state, mask);
    if !mandatory.is_empty() {
        let best_act = mandatory
            .iter()
            .copied()
            .max_by(|&a, &b| lp[a].total_cmp(&lp[b]))
            .unwrap_or(mandatory[0]);
        let mut pi = [0.0f32; NUM_ACTIONS];
        let lps: Vec<f32> = mandatory.iter().map(|&a| lp[a]).collect();
        let lse = logsumexp_slice(&lps);
        for (&a, &v) in mandatory.iter().zip(lps.iter()) {
            pi[a] = (v - lse).exp();
        }
        if let Some(t) = trace {
            let w_bust = w_bust_for_lp(state.lp);
            let mut next_states = Vec::with_capacity(mandatory.len());
            for &act in &mandatory {
                let mut ns = state.clone();
                ns.rng = Rng::new(ctx.crn ^ ((act as u64) + 1));
                ns.step(data, act);
                next_states.push(ns);
            }
            let evals = eval_leaves_batch(data, backend, &next_states, cache);
            for (idx, &act) in mandatory.iter().enumerate() {
                let ev = TreeEval {
            p_end05: evals.p_end05[idx],
                    bust: if next_states[idx].total_busts > ctx.busts {
                        1.0
                    } else {
                        0.0
                    },
                    v_round: evals.v_round[idx],
                    v_rounds: evals.v_rounds[idx],
                    p_clear: evals.p_clear[idx],
                    p_nd: evals.p_nd[idx],
                };
                t.candidates.push(ActionScore {
                    action: act,
                    utility: ev.utility(w_bust),
                    prob: pi[act],
                    bust: ev.bust,
                    v_round: ev.v_round,
                    v_rounds: ev.v_rounds,
                    p_clear: ev.p_clear,
                    p_nd: ev.p_nd,
                });
            }
        }
        return (best_act, pi);
    }

    let mut groups: Vec<(CardKind, usize)> = Vec::new();
    for card in &state.hand {
        if let Some(entry) = groups.iter_mut().find(|(k, _)| *k == card.kind) {
            entry.1 += 1;
        } else {
            groups.push((card.kind, 1));
        }
    }
    groups.sort_by_key(|(k, _)| k.type_index());
    let counts: Vec<usize> = groups.iter().map(|&(_, c)| c).collect();

    if let Some(multisets) = enumerate_kept_multisets(&counts, keep_target, MAX_KEPT_MULTISETS) {
        let max_drink = max_unlocked_single_drink_alc(data, state);
        let bad_buzz_offset: i32 = state
            .hand
            .iter()
            .map(|c| c.kind.alcohol_offset().max(0))
            .sum();
        let fam_rule_pending = state.fam_rule_gauge >= data.fam_rule_gauge_max;
        let frontier_lookahead = fam_rule_pending
            || state.player_alcohol + max_drink + bad_buzz_offset >= state.player_alcohol_max;

        let mut bufs = SearchTreeBufs::default();
        let mut subset_nodes: Vec<(Vec<usize>, SearchNode)> = Vec::with_capacity(multisets.len());

        for (m_idx, kept) in multisets.into_iter().enumerate() {
            let mut root_acts = Vec::new();
            for (i, &(kind, cnt)) in groups.iter().enumerate() {
                if kept[i] < cnt {
                    let act = Action::DiscardCardType(kind).to_index();
                    if mask[act] {
                        root_acts.push(act);
                    }
                }
            }

            let mut next_st = state.clone();
            next_st.rng = Rng::new(ctx.crn ^ 0x4444_0001);
            for (i, &(kind, cnt)) in groups.iter().enumerate() {
                let d_act = Action::DiscardCardType(kind).to_index();
                for _ in 0..(cnt - kept[i]) {
                    next_st.step(data, d_act);
                }
            }
            let r1 = state.transition_round_reward(&next_st);

            let inner = if let Some(term) =
                terminal_or_outcome_node(ctx, &next_st, &mut bufs.leaf_states)
            {
                term
            } else if frontier_lookahead && next_st.phase == Phase::FamRuleSuggest {
                let fa_br = next_st.belief_fam_accept_branches(data, ctx.crn, 0x4444);
                let mut ch = Vec::with_capacity(fa_br.len());
                for (p2, b_st) in fa_br {
                    let (r2, node) =
                        advance_to_trick_frontier(data, &next_st, b_st, ctx, m_idx, &mut bufs);
                    ch.push((p2, r2, node));
                }
                SearchNode::Chance(ch)
            } else if frontier_lookahead && next_st.phase == Phase::BoardReroll {
                let boards = next_st.deal_stratified_next_boards(data, ctx.crn, 0x4444);
                let mut ch = Vec::with_capacity(boards.len());
                for (p2, mut b_st) in boards {
                    b_st.step(data, Action::AcceptBoard.to_index());
                    let r2 = next_st.transition_round_reward(&b_st);
                    let node = if let Some(term) =
                        terminal_or_outcome_node(ctx, &b_st, &mut bufs.leaf_states)
                    {
                        term
                    } else if b_st.phase == Phase::TrickPhase {
                        reserve_frontier(
                            &mut bufs.frontier_queue,
                            &mut bufs.frontier_nodes,
                            m_idx,
                            b_st,
                        )
                    } else {
                        push_leaf(ctx, &mut bufs.leaf_states, b_st)
                    };
                    ch.push((p2, r2, node));
                }
                SearchNode::Chance(ch)
            } else if next_st.phase == Phase::BoardReroll {
                let boards = next_st.deal_stratified_next_boards(data, ctx.crn, 0x4444);
                let mut ch = Vec::with_capacity(boards.len());
                for (p2, b_st) in boards {
                    ch.push((p2, 0.0, push_leaf(ctx, &mut bufs.leaf_states, b_st)));
                }
                SearchNode::Chance(ch)
            } else {
                push_leaf(ctx, &mut bufs.leaf_states, next_st)
            };

            subset_nodes.push((root_acts, SearchNode::Chance(vec![(1.0, r1, inner)])));
        }

        resolve_trick_frontiers(
            data,
            backend,
            ctx,
            MAX_LOOKAHEAD_TRICK_PLIES,
            MAX_TRICK_FRONTIER_PER_PLY,
            false,
            &mut bufs,
            cache,
        );
        let leaves = eval_leaves_batch(data, backend, &bufs.leaf_states, cache);

        let subset_evals: Vec<(Vec<usize>, TreeEval)> = subset_nodes
            .into_iter()
            .map(|(acts, node)| {
                (
                    acts,
                    eval_tree(&node, &leaves, &bufs.frontier_nodes, ctx.w_bust),
                )
            })
            .collect();

        let mut scored = Vec::with_capacity(legal.len());
        for &act in legal {
            let matching: Vec<TreeEval> = subset_evals
                .iter()
                .filter_map(|(acts, ev)| acts.contains(&act).then_some(*ev))
                .collect();
            if !matching.is_empty() {
                scored.push((act, pick_best_eval(&matching, ctx.w_bust)));
            }
        }
        if !scored.is_empty() {
            return build_search_policy_traced(state, mask, lp, &scored, ctx.w_bust, trace);
        }
    }

    let mut leaf_states = Vec::with_capacity(legal.len());
    let mut root_branches = Vec::with_capacity(legal.len());
    for &act in legal {
        let mut next_st = state.clone();
        next_st.rng = Rng::new(ctx.crn);
        next_st.step(data, act);
        let r = state.transition_round_reward(&next_st);
        let node = if let Some(term) = terminal_or_outcome_node(ctx, &next_st, &mut leaf_states) {
            term
        } else {
            push_leaf(ctx, &mut leaf_states, next_st)
        };
        root_branches.push((act, SearchNode::Chance(vec![(1.0, r, node)])));
    }
    pick_best_from_nodes(
        data,
        backend,
        state,
        ctx,
        mask,
        lp,
        root_branches,
        leaf_states,
        &[],
        cache,
        trace,
    )
}

/// Enumerates all affordable `SoulShop` purchase subset bitmasks `0..8` respecting
/// current `coins` (Ver.1.0.2: buying souls never consumes `shop_searches_left`).
fn valid_shop_subsets(data: &GameData, state: &ChallengeState) -> Vec<usize> {
    let mut valid_subsets = Vec::with_capacity(8);
    for sub_mask in 0..8usize {
        let mut valid = true;
        let mut total_cost = 0i32;
        for (slot, offer) in state.shop_offers.iter().enumerate() {
            if (sub_mask & (1 << slot)) != 0 {
                if let Some(s_idx) = offer {
                    total_cost += data.souls[*s_idx].required_coin;
                } else {
                    valid = false;
                    break;
                }
            }
        }
        if valid && total_cost <= state.coins {
            valid_subsets.push(sub_mask);
        }
    }
    valid_subsets
}

/// Uniform SoulShop search across all rounds `1..=99` and all offer categories: enumerates all
/// valid purchase subsets (`<= 8`), evaluates post-shop states via the full-horizon Outer/Inner
/// Critic (`v_rounds`, `v_round`, `p_clear`, `p_nd`), and assigns Pareto-undominated action credit.
#[allow(clippy::too_many_arguments)]
fn search_soul_shop<B: SearchBackend>(
    data: &GameData,
    backend: B,
    state: &ChallengeState,
    root_mask: &[bool],
    lp: &[f32],
    cache: &mut LeafCache,
    trace: Option<&mut SearchTrace>,
) -> (usize, [f32; NUM_ACTIONS]) {
    let ctx = RootCtx::from_state(data, state);
    let leave_act = Action::LeaveSoulShop.to_index();
    let valid_subsets = valid_shop_subsets(data, state);

    if valid_subsets.is_empty() {
        let act = select_greedy_action(lp, root_mask);
        return (act, one_hot_action(act));
    }

    let trip_pending = state.shop_is_lose && state.trip_death_pending;
    let p_td = if trip_pending {
        ctx.trip_death_chance
    } else {
        0.0
    };
    let mut leaf_states = Vec::with_capacity(32);
    let mut subset_nodes: Vec<(usize, SearchNode)> = Vec::with_capacity(valid_subsets.len());
    for &sub_mask in &valid_subsets {
        let mut next_st = state.clone();
        next_st.trip_death_pending = false;
        next_st.rng = Rng::new(ctx.crn);
        for slot in 0..3 {
            if (sub_mask & (1 << slot)) != 0 {
                next_st.step(data, Action::BuySoulOffer(slot).to_index());
            }
        }
        if next_st.phase == Phase::SoulShop {
            next_st.step(data, leave_act);
        }
        let r1 = state.transition_round_reward(&next_st);
        let inner = if let Some(term) = terminal_or_outcome_node(ctx, &next_st, &mut leaf_states) {
            term
        } else if next_st.phase == Phase::BoardReroll {
            let boards = next_st.deal_stratified_next_boards(data, ctx.crn, 0x5555);
            let mut ch = Vec::with_capacity(boards.len());
            for (p2, b_st) in boards {
                ch.push((p2, 0.0, push_leaf(ctx, &mut leaf_states, b_st)));
            }
            SearchNode::Chance(ch)
        } else {
            push_leaf(ctx, &mut leaf_states, next_st)
        };
        let death_eval = TreeEval {
            p_end05: 1.0,
            bust: 0.0,
            v_round: 0.0,
            v_rounds: 0.0,
            p_clear: 0.0,
            p_nd: 0.0,
        };
        let node = if p_td >= 1.0 {
            SearchNode::Terminal(death_eval)
        } else if p_td > 0.0 {
            SearchNode::Chance(vec![
                (p_td, 0.0, SearchNode::Terminal(death_eval)),
                (1.0 - p_td, r1, inner),
            ])
        } else {
            SearchNode::Chance(vec![(1.0, r1, inner)])
        };
        subset_nodes.push((sub_mask, node));
    }
    // V4.5-U3: Full K-Critic conservative pairwise-difference LCB scoring in SoulShop.
    // Evaluates all valid 0..8 subsets across all K critics, locks each action [Buy0, Buy1, Buy2, Leave]
    // to its mean-optimal undominated subset so every critic compares the exact same purchase plan.
    if v45_active() && trace.is_none() && backend.ensemble_k() > 1 {
        let opt = v43_opt().unwrap();
        let k = backend.ensemble_k();
        let model_leaves = eval_leaves_batch_ensemble(
            data,
            backend,
            &leaf_states,
            k,
            cache,
            opt.ensemble_leaf_cache,
        );
        let mut subset_mean: Vec<(usize, TreeEval)> = Vec::with_capacity(subset_nodes.len());
        let mut subset_per_u: [Option<Vec<f32>>; 8] = std::array::from_fn(|_| None);
        for (sub_mask, node) in &subset_nodes {
            let sub_mask = *sub_mask;
            let (mean_ev, per_evs) =
                eval_tree_locked_ensemble(node, &model_leaves, &[], ctx.w_bust);
            subset_mean.push((sub_mask, mean_ev));
            subset_per_u[sub_mask] = Some(per_evs.iter().map(|e| e.utility(ctx.w_bust)).collect());
        }
        let best_sub = assign_undominated_shop_credits_with_mask(&subset_mean, ctx.w_bust);
        let mut dedup: Vec<(usize, TreeEval, Vec<f32>)> = Vec::with_capacity(4);
        for (slot, entry) in best_sub.iter().enumerate() {
            let act = 44 + slot;
            if root_mask[act]
                && let Some((sub_mask, ev)) = *entry
                && let Some(ref pu) = subset_per_u[sub_mask]
            {
                dedup.push((act, ev, pu.clone()));
            }
        }
        if !dedup.is_empty() {
            return select_ensemble_from_dedup(state, ctx, root_mask, lp, dedup, k, opt);
        }
    }
    let leaves = eval_leaves_batch(data, backend, &leaf_states, cache);
    let subset_evals: Vec<(usize, TreeEval)> = subset_nodes
        .into_iter()
        .map(|(sub_mask, node)| (sub_mask, eval_tree(&node, &leaves, &[], ctx.w_bust)))
        .collect();

    let best_for_action = assign_undominated_shop_credits(&subset_evals, ctx.w_bust);

    let mut scored = Vec::with_capacity(4);
    for (k, ev_opt) in best_for_action.iter().enumerate() {
        let act = 44 + k;
        if root_mask[act]
            && let Some(ev) = *ev_opt
        {
            scored.push((act, ev));
        }
    }
    if scored.is_empty() {
        let act = select_greedy_action(lp, root_mask);
        return (act, one_hot_action(act));
    }
    if let Some(tr) = trace {
        tr.shop_subsets = subset_evals.iter().map(|&(m, ev)| (m as u8, ev)).collect();
        return build_search_policy_traced(state, root_mask, lp, &scored, ctx.w_bust, Some(tr));
    }
    build_search_policy_traced(state, root_mask, lp, &scored, ctx.w_bust, None)
}

/// Assigns per-action SoulShop credit (`[Buy0, Buy1, Buy2, Leave]`) from all valid evaluated
/// purchase subsets without parasitic credit-stealing:
/// - `Leave` (`0`) and singletons (`|S| == 1`) always score on their exact standalone utility.
/// - Multi-buy subsets (`|S| >= 2`) only credit member slots when `S` strictly beats EVERY proper
///   subset `T ⊂ S`, preventing negative-marginal trash offers from piggybacking on a strong
///   Unique offer in the same shop and poisoning soft KL distillation targets.
pub(crate) fn assign_undominated_shop_credits(
    subset_evals: &[(usize, TreeEval)],
    w_bust: f32,
) -> [Option<TreeEval>; 4] {
    let with_mask = assign_undominated_shop_credits_with_mask(subset_evals, w_bust);
    [
        with_mask[0].map(|(_, e)| e),
        with_mask[1].map(|(_, e)| e),
        with_mask[2].map(|(_, e)| e),
        with_mask[3].map(|(_, e)| e),
    ]
}

fn assign_undominated_shop_credits_with_mask(
    subset_evals: &[(usize, TreeEval)],
    w_bust: f32,
) -> [Option<(usize, TreeEval)>; 4] {
    let mut best_for_action: [Option<(usize, TreeEval)>; 4] = [None; 4];
    let mut mask_u = [f32::NEG_INFINITY; 8];
    for &(sub_mask, ev) in subset_evals {
        mask_u[sub_mask] = ev.utility(w_bust);
    }
    let upd = |dst: &mut Option<(usize, TreeEval)>, sm: usize, ev: TreeEval| {
        match *dst {
            Some((_, cur)) if cur.utility(w_bust) >= ev.utility(w_bust) => {}
            _ => *dst = Some((sm, ev)),
        }
    };
    for &(sub_mask, ev) in subset_evals {
        if sub_mask == 0 {
            upd(&mut best_for_action[3], sub_mask, ev);
        } else if sub_mask.count_ones() == 1 {
            let slot = sub_mask.trailing_zeros() as usize;
            upd(&mut best_for_action[slot], sub_mask, ev);
        } else {
            let u_s = ev.utility(w_bust);
            let dominated = mask_u
                .iter()
                .enumerate()
                .take(sub_mask)
                .any(|(t, &ut)| (t & sub_mask) == t && ut >= u_s);
            if !dominated {
                for (slot, dst) in best_for_action.iter_mut().take(3).enumerate() {
                    if (sub_mask & (1 << slot)) != 0 {
                        upd(dst, sub_mask, ev);
                    }
                }
            }
        }
    }
    best_for_action
}

fn pick_best_eval(evals: &[TreeEval], w_bust: f32) -> TreeEval {
    let mut best = evals[0];
    let mut best_u = best.utility(w_bust);
    for &ev in &evals[1..] {
        let u = ev.utility(w_bust);
        if u > best_u {
            best_u = u;
            best = ev;
        }
    }
    best
}

fn logsumexp_slice(vals: &[f32]) -> f32 {
    let mut max_v = f32::NEG_INFINITY;
    for &v in vals {
        if v > max_v {
            max_v = v;
        }
    }
    if !max_v.is_finite() {
        return -1.0e9;
    }
    let sum: f32 = vals.iter().map(|&v| (v - max_v).exp()).sum();
    max_v + sum.ln()
}

/// True KL policy improvement: `pi*(a) prop_to pi_0(a) * exp(U(a) / KL_TAU)`,
/// using `logsumexp` class priors across symmetry equivalence classes and equal within-class splits.
#[cfg(test)]
pub(crate) fn build_search_policy(
    state: &ChallengeState,
    mask: &[bool],
    root_lp: &[f32],
    scored: &[(usize, TreeEval)],
    w_bust: f32,
) -> (usize, [f32; NUM_ACTIONS]) {
    build_search_policy_traced(state, mask, root_lp, scored, w_bust, None)
}

fn build_search_policy_traced(
    state: &ChallengeState,
    mask: &[bool],
    root_lp: &[f32],
    scored: &[(usize, TreeEval)],
    w_bust: f32,
    trace: Option<&mut SearchTrace>,
) -> (usize, [f32; NUM_ACTIONS]) {
    debug_assert!(
        !scored.is_empty(),
        "build_search_policy called with empty scored actions"
    );
    let mut dedup: Vec<(usize, TreeEval)> = Vec::with_capacity(scored.len());
    for &(act, ev) in scored {
        if let Some(pos) = dedup.iter().position(|(a, _)| *a == act) {
            if ev.utility(w_bust) > dedup[pos].1.utility(w_bust) {
                dedup[pos].1 = ev;
            }
        } else {
            dedup.push((act, ev));
        }
    }

    let mctx = current_math_ctx();
    if v4_ctx().is_some() {
        let mut seen=[false;NUM_ACTIONS];
        dedup.retain(|(a,_)|{
            let k=crate::canonical_member(state,*a,mask);
            !std::mem::replace(&mut seen[k],true)
        });
    }
    let tau = if let Some(mut ctx) = v4_ctx() {
        let pol = crate::select_greedy_action_canonical(state, root_lp, mask);
        let eq = symmetric_equiv_actions(state, mask, pol);
        let best = dedup
            .iter()
            .map(|(_, v)| v.utility(w_bust))
            .fold(f32::NEG_INFINITY, f32::max);
        let base = dedup
            .iter()
            .filter(|(a, _)| eq.contains(a))
            .map(|(_, v)| v.utility(w_bust))
            .fold(f32::NEG_INFINITY, f32::max);
        ctx.gap = if base.is_finite() {
            (best - base).max(0.)
        } else {
            0.
        };
        V4.with(|c| c.set(Some(ctx)));
        let w = if matches!(state.phase, Phase::TrickPhase | Phase::SelectGlass) {
            1.5
        } else {
            2.
        };
        if let Some(t) = v4_tau(ctx.gap, ctx.radius, w) {
            t
        } else {
            // THEORY17-T2 exact hard prior copy in noise zone (`d_gap <= r_hat`):
            // KL(pi || pi_0) == 0, canonical greedy action preserved, zero Critic noise leak.
            let mut max_lp = f32::NEG_INFINITY;
            for (i, &ok) in mask.iter().enumerate() {
                if ok && root_lp[i] > max_lp {
                    max_lp = root_lp[i];
                }
            }
            let mut pi = [0.0f32; NUM_ACTIONS];
            let mut p_sum = 0.0f32;
            if max_lp.is_finite() {
                for (i, &ok) in mask.iter().enumerate() {
                    if ok {
                        let w_i = (root_lp[i] - max_lp).exp();
                        pi[i] = w_i;
                        p_sum += w_i;
                    }
                }
            }
            if p_sum > 0.0 && p_sum.is_finite() {
                for p in &mut pi {
                    *p /= p_sum;
                }
            } else {
                pi = one_hot_action(pol);
            }
            if let Some(tr) = trace {
                for (act, ev) in dedup {
                    let equiv = symmetric_equiv_actions(state, mask, act);
                    let prob: f32 = equiv.iter().map(|&a| pi[a]).sum();
                    tr.candidates.push(ActionScore {
                        action: act,
                        utility: ev.utility(w_bust),
                        prob,
                        bust: ev.bust,
                        v_round: ev.v_round,
                        v_rounds: ev.v_rounds,
                        p_clear: ev.p_clear,
                        p_nd: ev.p_nd,
                    });
                }
            }
            return (pol, pi);
        }
    } else if mctx.active {
        // THEORY16-T1: conservative optimal KL temperature tau* = 2W / ln(d / r_err)
        // with automatic safe fallback when search signal d_gap <= Critic noise r_err.
        let pol_act = select_greedy_action(root_lp, mask);
        let pol_equiv = symmetric_equiv_actions(state, mask, pol_act);
        let u_best = dedup
            .iter()
            .map(|(_, ev)| ev.utility(w_bust))
            .fold(f32::NEG_INFINITY, f32::max);
        let u_pol = dedup
            .iter()
            .filter(|(a, _)| pol_equiv.contains(a))
            .map(|(_, ev)| ev.utility(w_bust))
            .fold(f32::NEG_INFINITY, f32::max);
        let d_gap = if u_pol.is_finite() {
            (u_best - u_pol).max(0.0)
        } else {
            0.0
        };
        let r_err = if mctx.round <= 18 || mctx.lp <= 0 {
            0.35
        } else {
            0.50
        };
        if d_gap <= r_err {
            10.0
        } else {
            let w_scale = if matches!(state.phase, Phase::TrickPhase | Phase::SelectGlass) {
                2.0
            } else {
                2.5
            };
            ((2.0 * w_scale) / (d_gap / r_err).ln()).clamp(0.8, 4.0)
        }
    } else {
        phase_kl_tau(state.phase)
    };
    let mut classes: Vec<(usize, TreeEval, Vec<usize>, f32)> = Vec::with_capacity(dedup.len());
    let mut best_act = dedup[0].0;
    let mut best_logit = f32::NEG_INFINITY;
    let mut best_u = f32::NEG_INFINITY;

    for (act, ev) in dedup {
        let equiv = symmetric_equiv_actions(state, mask, act);
        let lps: Vec<f32> = equiv.iter().map(|&a| root_lp[a]).collect();
        let class_lp = logsumexp_slice(&lps);
        let u = ev.utility(w_bust);
        let logit = u / tau + class_lp;
        if logit > best_logit + 1e-6 || ((logit - best_logit).abs() <= 1e-6 && u > best_u) {
            best_logit = logit;
            best_u = u;
            best_act = act;
        }
        classes.push((act, ev, equiv, logit));
    }

    let max_logit = best_logit;

    let mut weights = Vec::with_capacity(classes.len());
    let mut weight_sum = 0.0f32;
    for &(_, _, _, logit) in &classes {
        let w = (logit - max_logit).exp();
        weights.push(w);
        weight_sum += w;
    }
    if weight_sum <= 0.0 || !weight_sum.is_finite() {
        return (best_act, one_hot_action(best_act));
    }

    let mut pi = [0.0f32; NUM_ACTIONS];
    let mut trace = trace;
    for ((act, ev, equiv, _), w) in classes.into_iter().zip(weights) {
        let prob = w / weight_sum;
        let share = prob / (equiv.len().max(1) as f32);
        for a2 in equiv {
            pi[a2] += share;
        }
        if let Some(ref mut tr) = trace {
            tr.candidates.push(ActionScore {
                action: act,
                utility: ev.utility(w_bust),
                prob,
                bust: ev.bust,
                v_round: ev.v_round,
                v_rounds: ev.v_rounds,
                p_clear: ev.p_clear,
                p_nd: ev.p_nd,
            });
        }
    }
    (best_act, pi)
}

fn eval_tree(
    node: &SearchNode,
    leaves: &LeafEvals,
    frontiers: &[SearchNode],
    w_bust: f32,
) -> TreeEval {
    match node {
        SearchNode::Placeholder => unreachable!("unexpanded frontier placeholder in eval_tree"),
        SearchNode::Terminal(ev) => *ev,
        SearchNode::BustLeaf(idx, bust_flag) => TreeEval {
            p_end05: leaves.p_end05[*idx],
            bust: *bust_flag,
            v_round: 0.0,
            v_rounds: leaves.v_rounds[*idx],
            p_clear: leaves.p_clear[*idx],
            p_nd: 0.0,
        },
        SearchNode::RoundWinLeaf(idx, turn_disc) => TreeEval {
            p_end05: leaves.p_end05[*idx],
            bust: 0.0,
            v_round: *turn_disc,
            v_rounds: leaves.v_rounds[*idx],
            p_clear: leaves.p_clear[*idx],
            p_nd: leaves.p_nd[*idx],
        },
        SearchNode::Leaf(idx, turn_disc) => TreeEval {
            p_end05: leaves.p_end05[*idx],
            bust: 0.0,
            v_round: *turn_disc * leaves.v_round[*idx],
            v_rounds: leaves.v_rounds[*idx],
            p_clear: leaves.p_clear[*idx],
            p_nd: leaves.p_nd[*idx],
        },
        SearchNode::Frontier(idx) => eval_tree(&frontiers[*idx], leaves, frontiers, w_bust),
        SearchNode::Chance(children) => {
            let mut sum_bust = 0.0f32;
            let mut sum_vrnd = 0.0f32;
            let mut sum_vrds = 0.0f32;
            let mut sum_pc = 0.0f32;
            let mut sum_end = 0.0f32;
            let mut sum_pnd = 0.0f32;
            for (w, edge_r, child) in children {
                let cev = eval_tree(child, leaves, frontiers, w_bust);
                sum_bust += w * cev.bust;
                sum_vrnd += w * cev.v_round;
                sum_vrds += w * (edge_r + cev.v_rounds);
                sum_pc += w * cev.p_clear;
                sum_pnd += w * cev.p_nd;
                sum_end += w * cev.p_end05;
            }
            TreeEval {
            p_end05: sum_end,
                bust: sum_bust,
                v_round: sum_vrnd,
                v_rounds: sum_vrds,
                p_clear: sum_pc,
                p_nd: sum_pnd,
            }
        }
        SearchNode::Max(children) => {
            if children.is_empty() {
                return TreeEval::default();
            }
            let mut best = eval_tree(&children[0], leaves, frontiers, w_bust);
            let mut best_u = best.utility(w_bust);
            for c in &children[1..] {
                let ev = eval_tree(c, leaves, frontiers, w_bust);
                let u = ev.utility(w_bust);
                if u > best_u {
                    best_u = u;
                    best = ev;
                }
            }
            best
        }
    }
}

/// THEORY19-T2: evaluates one shared executable continuation plan across all `K` Critics simultaneously.
/// Inner `Max` nodes lock the single action maximizing ensemble-mean utility, returning exact
/// per-model `TreeEval` vectors along that shared continuation (zero independent-max distortion).
fn eval_tree_locked_ensemble(
    node: &SearchNode,
    model_leaves: &[LeafEvals],
    frontiers: &[SearchNode],
    w_bust: f32,
) -> (TreeEval, Vec<TreeEval>) {
    let k = model_leaves.len();
    let avg_evs = |evs: &[TreeEval]| -> TreeEval {
        let inv = 1.0 / (evs.len().max(1) as f32);
        let mut out = TreeEval::default();
        for e in evs {
            out.bust += e.bust * inv;
            out.v_round += e.v_round * inv;
            out.v_rounds += e.v_rounds * inv;
            out.p_clear += e.p_clear * inv;
            out.p_nd += e.p_nd * inv;
            out.p_end05 += e.p_end05 * inv;
        }
        out
    };
    match node {
        SearchNode::Placeholder => unreachable!("unexpanded frontier placeholder in eval_tree_locked_ensemble"),
        SearchNode::Terminal(ev) => (*ev, vec![*ev; k]),
        SearchNode::BustLeaf(idx, bust_flag) => {
            let evs: Vec<TreeEval> = model_leaves
                .iter()
                .map(|l| TreeEval {
                    p_end05: l.p_end05[*idx],
                    bust: *bust_flag,
                    v_round: 0.0,
                    v_rounds: l.v_rounds[*idx],
                    p_clear: l.p_clear[*idx],
                    p_nd: 0.0,
                })
                .collect();
            (avg_evs(&evs), evs)
        }
        SearchNode::RoundWinLeaf(idx, turn_disc) => {
            let evs: Vec<TreeEval> = model_leaves
                .iter()
                .map(|l| TreeEval {
                    p_end05: l.p_end05[*idx],
                    bust: 0.0,
                    v_round: *turn_disc,
                    v_rounds: l.v_rounds[*idx],
                    p_clear: l.p_clear[*idx],
                    p_nd: l.p_nd[*idx],
                })
                .collect();
            (avg_evs(&evs), evs)
        }
        SearchNode::Leaf(idx, turn_disc) => {
            let evs: Vec<TreeEval> = model_leaves
                .iter()
                .map(|l| TreeEval {
                    p_end05: l.p_end05[*idx],
                    bust: 0.0,
                    v_round: *turn_disc * l.v_round[*idx],
                    v_rounds: l.v_rounds[*idx],
                    p_clear: l.p_clear[*idx],
                    p_nd: l.p_nd[*idx],
                })
                .collect();
            (avg_evs(&evs), evs)
        }
        SearchNode::Frontier(idx) => eval_tree_locked_ensemble(&frontiers[*idx], model_leaves, frontiers, w_bust),
        SearchNode::Chance(children) => {
            let mut sum_evs = vec![TreeEval::default(); k];
            for (w, edge_r, child) in children {
                let (_, cevs) = eval_tree_locked_ensemble(child, model_leaves, frontiers, w_bust);
                for m in 0..k {
                    sum_evs[m].bust += w * cevs[m].bust;
                    sum_evs[m].v_round += w * cevs[m].v_round;
                    sum_evs[m].v_rounds += w * (edge_r + cevs[m].v_rounds);
                    sum_evs[m].p_clear += w * cevs[m].p_clear;
                    sum_evs[m].p_nd += w * cevs[m].p_nd;
                    sum_evs[m].p_end05 += w * cevs[m].p_end05;
                }
            }
            (avg_evs(&sum_evs), sum_evs)
        }
        SearchNode::Max(children) => {
            if children.is_empty() {
                return (TreeEval::default(), vec![TreeEval::default(); k]);
            }
            let (mut best_mean, mut best_evs) =
                eval_tree_locked_ensemble(&children[0], model_leaves, frontiers, w_bust);
            let mut best_u = best_mean.utility(w_bust);
            for c in &children[1..] {
                let (m_ev, evs) = eval_tree_locked_ensemble(c, model_leaves, frontiers, w_bust);
                let u = m_ev.utility(w_bust);
                if u > best_u {
                    best_u = u;
                    best_mean = m_ev;
                    best_evs = evs;
                }
            }
            (best_mean, best_evs)
        }
    }
}

fn eval_leaves_batch_ensemble<B: SearchBackend>(
    data: &GameData,
    backend: B,
    leaves: &[ChallengeState],
    k: usize,
    cache: &mut LeafCache,
    use_cache: bool,
) -> Vec<LeafEvals> {
    let n = leaves.len();
    let make_empty = || LeafEvals {
        v_rounds: vec![0.0f32; n],
        v_round: vec![0.0f32; n],
        p_clear: vec![0.0f32; n],
        p_nd: vec![0.0f32; n],
        p_end05: vec![0.0f32; n],
    };
    let mut out: Vec<LeafEvals> = (0..k).map(|_| make_empty()).collect();
    if n == 0 {
        return out;
    }
    cache.ens_total += n;
    if use_cache && (cache.ens_k != k || cache.ens_map.len() >= LEAF_CACHE_CAP) {
        cache.ens_map.clear();
        cache.ens_slab.clear();
        cache.ens_k = k;
    }
    // Deduplicate identical observations against persistent cross-step ensemble cache (V4.4-U2,
    // Manuscripts 12 & 13) AND within this root tree before GPU ensemble batching.
    let mut obs_one = [0.0f32; OBS_DIM];
    let mut uniq_obs: Vec<f32> = Vec::with_capacity(n * OBS_DIM);
    let mut uniq_keys: Vec<u128> = Vec::with_capacity(n);
    let mut uniq_map: FastHashMap<u128, usize> =
        FastHashMap::with_capacity_and_hasher(n, BuildHasherDefault::default());
    // usize::MAX marks a persistent cache hit already written directly to `out`.
    let mut slot_of: Vec<usize> = vec![usize::MAX; n];
    for (i, st) in leaves.iter().enumerate() {
        st.write_obs(data, &mut obs_one);
        let key = obs_hash128(&obs_one);
        if use_cache && let Some(&base) = cache.ens_map.get(&key) {
            cache.ens_hits += 1;
            for m in 0..k {
                let [v, r, c, d, e05, _] = cache.ens_slab[base + m];
                out[m].v_rounds[i] = v;
                out[m].v_round[i] = r;
                out[m].p_clear[i] = c;
                out[m].p_nd[i] = d;
                out[m].p_end05[i] = e05;
            }
            continue;
        }
        if let Some(&slot) = uniq_map.get(&key) {
            slot_of[i] = slot;
        } else {
            let slot = uniq_map.len();
            uniq_map.insert(key, slot);
            uniq_keys.push(key);
            uniq_obs.extend_from_slice(&obs_one);
            slot_of[i] = slot;
        }
    }
    let n_u = uniq_keys.len();
    if n_u == 0 {
        return out;
    }
    let mut rows = vec![[0.0f32; 6]; n_u * k];
    backend.eval_ensemble_rows(&uniq_obs, n_u, k, &mut rows);
    if use_cache {
        for (slot, &key) in uniq_keys.iter().enumerate() {
            let base = cache.ens_slab.len();
            let src = slot * k;
            cache.ens_slab.extend_from_slice(&rows[src..src + k]);
            cache.ens_map.insert(key, base);
        }
    }
    for (i, &slot) in slot_of.iter().enumerate() {
        if slot == usize::MAX {
            continue;
        }
        let base = slot * k;
        for m in 0..k {
            let [v, r, c, d, e05, _] = rows[base + m];
            out[m].v_rounds[i] = v;
            out[m].v_round[i] = r;
            out[m].p_clear[i] = c;
            out[m].p_nd[i] = d;
            out[m].p_end05[i] = e05;
        }
    }
    out
}

#[allow(clippy::too_many_arguments)]
fn select_ensemble_from_dedup(
    state: &ChallengeState,
    ctx: RootCtx,
    mask: &[bool],
    root_lp: &[f32],
    dedup: Vec<(usize, TreeEval, Vec<f32>)>,
    k: usize,
    opt: V43Opt,
) -> (usize, [f32; NUM_ACTIONS]) {
    if dedup.is_empty() {
        let pol = crate::select_greedy_action_canonical(state, root_lp, mask);
        return (pol, one_hot_action(pol));
    }
    // THEORY19-T2: freeze canonical policy reference action `o`, rank alternatives by
    // pairwise-difference LCB: rank(a) = mean_k(U_k(a) - U_k(o)) - lam(LP) * std_k(U_k(a) - U_k(o)).
    let pol = crate::select_greedy_action_canonical(state, root_lp, mask);
    let ref_pos = dedup
        .iter()
        .position(|(a, _, _)| *a == pol)
        .unwrap_or_else(|| {
            dedup
                .iter()
                .enumerate()
                .max_by(|(_, x), (_, y)| {
                    x.1.utility(ctx.w_bust)
                        .partial_cmp(&y.1.utility(ctx.w_bust))
                        .unwrap_or(std::cmp::Ordering::Equal)
                })
                .map(|(i, _)| i)
                .unwrap_or(0)
        });
    let ref_u = dedup[ref_pos].2.clone();
    let lam = match state.lp {
        lp if lp <= 0 => opt.lam_lp0,
        1 => opt.lam_lp1,
        _ => opt.lam_lp2,
    };
    let inv_k = 1.0 / (k.max(1) as f32);
    let pairwise_lcb = |ua: &[f32], ub: &[f32]| -> f32 {
        let mut mu = 0.0f32;
        for m in 0..k {
            mu += (ua[m] - ub[m]) * inv_k;
        }
        let mut var = 0.0f32;
        for m in 0..k {
            let diff = (ua[m] - ub[m]) - mu;
            var += diff * diff * inv_k;
        }
        mu - lam * var.max(0.0).sqrt()
    };
    let mut best_act = dedup[ref_pos].0;
    let mut best_rank = 0.0f32;
    let mut best_mean_u = dedup[ref_pos].1.utility(ctx.w_bust);
    let mut ranks = Vec::with_capacity(dedup.len());
    let mut certified_challengers: Vec<usize> = Vec::new();
    for (idx, (act, mean_ev, per_u)) in dedup.iter().enumerate() {
        let rank = if idx == ref_pos {
            0.0
        } else {
            pairwise_lcb(per_u, &ref_u)
        };
        ranks.push(rank);
        if idx != ref_pos && rank > 1e-6 {
            certified_challengers.push(idx);
        }
        let mu_abs = mean_ev.utility(ctx.w_bust);
        if rank > best_rank + 1e-6 || ((rank - best_rank).abs() <= 1e-6 && mu_abs > best_mean_u + 1e-6) {
            best_rank = rank;
            best_mean_u = mu_abs;
            best_act = *act;
        }
    }
    if opt.all_pairs_lcb && certified_challengers.len() >= 2 {
        let mut tourney_best_idx = certified_challengers[0];
        let mut tourney_best_min = f32::NEG_INFINITY;
        let mut tourney_best_mu = f32::NEG_INFINITY;
        for &ia in &certified_challengers {
            let mut min_margin = f32::INFINITY;
            for &ib in &certified_challengers {
                if ia == ib {
                    continue;
                }
                let margin = pairwise_lcb(&dedup[ia].2, &dedup[ib].2);
                if margin < min_margin {
                    min_margin = margin;
                }
            }
            let mu_a = dedup[ia].1.utility(ctx.w_bust);
            if min_margin > tourney_best_min + 1e-6
                || ((min_margin - tourney_best_min).abs() <= 1e-6 && mu_a > tourney_best_mu + 1e-6)
            {
                tourney_best_min = min_margin;
                tourney_best_mu = mu_a;
                tourney_best_idx = ia;
            }
        }
        best_act = dedup[tourney_best_idx].0;
        best_rank = ranks[tourney_best_idx];
    }
    if let Some(mut v4c) = v4_ctx() {
        v4c.gap = best_rank.max(0.0);
        V4.with(|c| c.set(Some(v4c)));
        let w = if matches!(state.phase, Phase::TrickPhase | Phase::SelectGlass) {
            1.5
        } else {
            2.0
        };
        if let Some(tau) = v4_tau(v4c.gap, v4c.radius, w) {
            let mut classes: Vec<(Vec<usize>, f32)> = Vec::with_capacity(dedup.len());
            let mut max_logit = f32::NEG_INFINITY;
            for ((act, _, _), &rank) in dedup.iter().zip(&ranks) {
                let equiv = symmetric_equiv_actions(state, mask, *act);
                let lps: Vec<f32> = equiv.iter().map(|&a| root_lp[a]).collect();
                let class_lp = logsumexp_slice(&lps);
                let logit = rank / tau + class_lp;
                if logit > max_logit {
                    max_logit = logit;
                }
                classes.push((equiv, logit));
            }
            let mut weights = Vec::with_capacity(classes.len());
            let mut w_sum = 0.0f32;
            for &(_, logit) in &classes {
                let wi = (logit - max_logit).exp();
                weights.push(wi);
                w_sum += wi;
            }
            if w_sum > 0.0 && w_sum.is_finite() {
                let mut pi = [0.0f32; NUM_ACTIONS];
                for ((equiv, _), wi) in classes.into_iter().zip(weights) {
                    let share = (wi / w_sum) / (equiv.len().max(1) as f32);
                    for a2 in equiv {
                        pi[a2] += share;
                    }
                }
                return (best_act, pi);
            }
        } else {
            let mut max_lp = f32::NEG_INFINITY;
            for (i, &ok) in mask.iter().enumerate() {
                if ok && root_lp[i] > max_lp {
                    max_lp = root_lp[i];
                }
            }
            let mut pi = [0.0f32; NUM_ACTIONS];
            let mut p_sum = 0.0f32;
            if max_lp.is_finite() {
                for (i, &ok) in mask.iter().enumerate() {
                    if ok {
                        let wi = (root_lp[i] - max_lp).exp();
                        pi[i] = wi;
                        p_sum += wi;
                    }
                }
            }
            if p_sum > 0.0 && p_sum.is_finite() {
                for p in &mut pi {
                    *p /= p_sum;
                }
                return (best_act, pi);
            }
        }
    }
    (best_act, one_hot_action(best_act))
}

#[allow(clippy::too_many_arguments)]
fn pick_best_from_nodes_ensemble<B: SearchBackend>(
    data: &GameData,
    backend: B,
    state: &ChallengeState,
    ctx: RootCtx,
    mask: &[bool],
    root_lp: &[f32],
    branches: Vec<(usize, SearchNode)>,
    leaf_states: Vec<ChallengeState>,
    frontiers: &[SearchNode],
    cache: &mut LeafCache,
    opt: V43Opt,
) -> (usize, [f32; NUM_ACTIONS]) {
    let k = backend.ensemble_k();
    let model_leaves =
        eval_leaves_batch_ensemble(data, backend, &leaf_states, k, cache, opt.ensemble_leaf_cache);
    let mut dedup: Vec<(usize, TreeEval, Vec<f32>)> = Vec::with_capacity(branches.len());
    for (act, node) in branches {
        let canon = crate::canonical_member(state, act, mask);
        let (mean_ev, per_evs) = eval_tree_locked_ensemble(&node, &model_leaves, frontiers, ctx.w_bust);
        let per_u: Vec<f32> = per_evs.iter().map(|e| e.utility(ctx.w_bust)).collect();
        let mean_u = mean_ev.utility(ctx.w_bust);
        if let Some(pos) = dedup.iter().position(|(a, _, _)| *a == canon) {
            if mean_u > dedup[pos].1.utility(ctx.w_bust) {
                dedup[pos] = (canon, mean_ev, per_u);
            }
        } else {
            dedup.push((canon, mean_ev, per_u));
        }
    }
    select_ensemble_from_dedup(state, ctx, mask, root_lp, dedup, k, opt)
}

#[allow(clippy::too_many_arguments)]
fn pick_best_from_nodes<B: SearchBackend>(
    data: &GameData,
    backend: B,
    state: &ChallengeState,
    ctx: RootCtx,
    mask: &[bool],
    root_lp: &[f32],
    branches: Vec<(usize, SearchNode)>,
    leaf_states: Vec<ChallengeState>,
    frontiers: &[SearchNode],
    cache: &mut LeafCache,
    trace: Option<&mut SearchTrace>,
) -> (usize, [f32; NUM_ACTIONS]) {
    if backend.ensemble_k() > 1
        && (state.round <= 14 || state.lp <= 0 || state.round >= 98)
        && let Some(opt) = v43_opt()
    {
        return pick_best_from_nodes_ensemble(
            data, backend, state, ctx, mask, root_lp, branches, leaf_states, frontiers, cache, opt,
        );
    }
    let leaves = eval_leaves_batch(data, backend, &leaf_states, cache);
    let scored: Vec<(usize, TreeEval)> = branches
        .into_iter()
        .map(|(act, node)| (act, eval_tree(&node, &leaves, frontiers, ctx.w_bust)))
        .collect();
    build_search_policy_traced(state, mask, root_lp, &scored, ctx.w_bust, trace)
}

fn eval_leaves_batch<B: SearchBackend>(
    data: &GameData,
    backend: B,
    leaves: &[ChallengeState],
    cache: &mut LeafCache,
) -> LeafEvals {
    if leaves.is_empty() {
        return LeafEvals {
            v_rounds: Vec::new(),
            v_round: Vec::new(),
            p_clear: Vec::new(),
            p_nd: Vec::new(), p_end05: Vec::new(),
        };
    }
    let n = leaves.len();
    cache.total += n;
    let mut v_rounds = vec![0.0f32; n];
    let mut v_round = vec![0.0f32; n];
    let mut p_clear = vec![0.0f32; n];
    let mut p_nd = vec![0.0f32; n];
    let mut p_end05 = vec![0.; n];

    let mut obs_one = [0.0f32; OBS_DIM];
    cache.miss_obs.clear();
    cache.miss_keys.clear();
    cache.miss_map.clear();
    cache.leaf_miss_slot.clear();
    cache.leaf_miss_slot.resize(n, usize::MAX);

    for (i, st) in leaves.iter().enumerate() {
        st.write_obs(data, &mut obs_one);
        let key = obs_hash128(&obs_one) ^ if v4_ctx().is_some() { u128::MAX } else { 0 };
        if let Some(&cached) = cache.map.get(&key) {
            v_rounds[i] = cached[0];
            v_round[i] = cached[1];
            p_clear[i] = cached[2];
            p_nd[i] = cached[3];
            p_end05[i] = cached[4];
            cache.hits += 1;
        } else if let Some(&slot) = cache.miss_map.get(&key) {
            cache.leaf_miss_slot[i] = slot;
            cache.hits += 1;
        } else {
            let slot = cache.miss_keys.len();
            cache.miss_map.insert(key, slot);
            cache.miss_keys.push(key);
            cache.miss_obs.extend_from_slice(&obs_one);
            cache.leaf_miss_slot[i] = slot;
        }
    }

    let n_miss = cache.miss_keys.len();
    if n_miss > 0 {
        cache.mv.resize(n_miss, 0.0);
        cache.mr.resize(n_miss, 0.0);
        cache.mc.resize(n_miss, 0.0);
        cache.mnd.resize(n_miss, 0.0);
        let mut rows = Vec::new();
        if v4_ctx().is_some() && backend.has_twin() {
            rows.resize(n_miss,[0.;6]);
            backend.v4_rows(&cache.miss_obs,&mut rows);
            for (i,&[v,r,c,d,_,_]) in rows.iter().enumerate() {
                (cache.mv[i],cache.mr[i],cache.mc[i],cache.mnd[i])=(v,r,c,d);
            }
        } else {
            backend.infer_batch_critic_seq(
                &cache.miss_obs,
                n_miss,
                &mut cache.mv,
                &mut cache.mr,
                &mut cache.mc,
                &mut cache.mnd,
            );
        }
        for (i, &slot) in cache.leaf_miss_slot.iter().enumerate() {
            if slot != usize::MAX {
                v_rounds[i] = cache.mv[slot];
                v_round[i] = cache.mr[slot];
                p_clear[i] = cache.mc[slot];
                p_nd[i] = cache.mnd[slot];
                if !rows.is_empty() { p_end05[i]=rows[slot][4]; }
            }
        }
        if cache.map.len() + n_miss > LEAF_CACHE_CAP {
            cache.map.clear();
        }
        for (slot, &key) in cache.miss_keys.iter().enumerate() {
            cache.map.insert(
                key,
                [
                    cache.mv[slot],
                    cache.mr[slot],
                    cache.mc[slot],
                    cache.mnd[slot],
                    rows.get(slot).map_or(0.,|r|r[4]),
                ],
            );
        }
    }

    if current_math_ctx().active {
        // THEORY15-T1: project every Critic leaf onto exact 4-head mathematical feasible region:
        //   0 <= p_nd <= p_clear <= 1,  n * p_clear <= v_rounds <= (n - 1) + p_clear
        for i in 0..n {
            let rem = 99usize.saturating_sub(leaves[i].rounds_cleared()) as f32;
            let pc = p_clear[i].clamp(0.0, 1.0);
            p_clear[i] = pc;
            p_nd[i] = p_nd[i].clamp(0.0, pc);
            v_round[i] = v_round[i].clamp(0.0, 1.0);
            v_rounds[i] = if rem <= 0.0 {
                0.0
            } else {
                v_rounds[i].clamp(rem * pc, (rem - 1.0) + pc)
            };
        }
    }

    LeafEvals {
        v_rounds,
        v_round,
        p_clear,
        p_nd,
        p_end05,
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use pukey_sim::belief::BoardBelief;

    #[test]
    fn kl_policy_improvement_preserves_prior_on_uniform_utility() {
        let data = GameData::load_default().unwrap();
        let mut st = ChallengeState::new(&data, 1);
        st.phase = Phase::TrickPhase;
        st.glass_intact = [true, true, true];
        st.glass_opened = [false, false, false];
        st.belief = BoardBelief::from_dealt([0, 1, 1]);

        let mut mask = [false; NUM_ACTIONS];
        mask[2] = true; // EndTrickPhase (singleton)
        mask[9] = true; // UseCheck(0)
        mask[10] = true; // UseCheck(1)  (slots 0,1,2 symmetric)
        mask[11] = true; // UseCheck(2)
        mask[6] = true; // UseDoping (singleton)

        // Arbitrary non-uniform prior (symmetric across equivalent Check slots 9,10,11).
        let p_end = 0.25f32;
        let p_doping = 0.15f32;
        let p_check_slot = 0.20f32; // sum = 0.60
        let mut root_lp = [-1.0e9f32; NUM_ACTIONS];
        root_lp[2] = p_end.ln();
        root_lp[6] = p_doping.ln();
        root_lp[9] = p_check_slot.ln();
        root_lp[10] = p_check_slot.ln();
        root_lp[11] = p_check_slot.ln();

        let same_eval = TreeEval {
            p_end05: 0.0,
            bust: 0.0,
            v_round: 0.90,
            v_rounds: 60.0,
            p_clear: 0.85,
            p_nd: 0.50,
        };
        let scored = [(2, same_eval), (6, same_eval), (9, same_eval)];
        let (act, pi) = build_search_policy(&st, &mask, &root_lp, &scored, W_BUST_NONFATAL);
        assert_eq!(act, 9); // Check family has total prior 0.60 > 0.25 > 0.15
        assert!((pi[2] - p_end).abs() < 1e-5);
        assert!((pi[6] - p_doping).abs() < 1e-5);
        assert!((pi[9] - p_check_slot).abs() < 1e-5);
        assert!((pi[10] - p_check_slot).abs() < 1e-5);
        assert!((pi[11] - p_check_slot).abs() < 1e-5);
    }

    #[test]
    fn non_fatal_bust_uses_bust_leaf_value_and_kl_policy_improvement() {
        use pukey_sim::state::{FAM_DOUBLE, HandBuf, HandCard, TRICK_BELL_OF_CONFUSION};

        let data = GameData::load_default().unwrap();
        let mut st = ChallengeState::new(&data, 200);
        st.lp = 1;
        st.max_lp = 1;
        st.round = 10;
        st.player_alcohol = 14;
        st.player_alcohol_max = 15;
        st.fam_alcohol = 0;
        st.fam_alcohol_max = 50;
        st.phase = Phase::SelectGlass;
        let hell = data.hellspirytus_idx as u8;
        st.glass_drinks = [hell, hell, hell];
        st.glass_opened = [true, true, true];
        st.glass_intact = [true, true, true];

        let mut retry_st = st.clone();
        retry_st.step(&data, Action::SelectGlass(0).to_index());
        assert_eq!(retry_st.total_busts, 1);
        assert!(!retry_st.is_terminal());

        let r = st.transition_round_reward(&retry_st);
        assert!(r.abs() < 1e-6);

        let ctx = RootCtx::from_state(&data, &st);
        let mut leaf_states = Vec::new();
        let node = terminal_or_outcome_node(ctx, &retry_st, &mut leaf_states)
            .expect("expected BustLeaf on continuing retry");
        assert_eq!(leaf_states.len(), 1);
        let chance = SearchNode::Chance(vec![(1.0, r, node)]);
        let leaves = LeafEvals {
            v_rounds: vec![52.0],
            v_round: vec![0.75],
            p_clear: vec![0.65],
            p_end05: vec![0.0], p_nd: vec![0.40],
        };
        let ev = eval_tree(&chance, &leaves, &[], ctx.w_bust);
        assert!((ev.bust - 1.0).abs() < 1e-6);
        assert_eq!(ev.v_round, 0.0);
        assert_eq!(ev.p_nd, 0.0);
        assert!((ev.p_clear - 0.65).abs() < 1e-6);
        assert!((ev.v_rounds - 52.0).abs() < 1e-4);

        // build_search_policy overrides a 99.99% wrong prior on fatal bust avoidance (`lp == 0`),
        // while resisting small critic noise that falls within KL regularization.
        let mut st_tr = ChallengeState::new(&data, 201);
        st_tr.lp = 0;
        st_tr.phase = Phase::TrickPhase;
        st_tr.hand = HandBuf::from_slice(&[HandCard {
            kind: CardKind::Active(TRICK_BELL_OF_CONFUSION as u8),
            remain_turns: -1,
            sealed: false,
        }]);
        st_tr.add_active_fam_rule(FAM_DOUBLE);
        let mut mask = [false; NUM_ACTIONS];
        mask[2] = true; // EndTrickPhase
        mask[5] = true; // UseBellOfConfusion
        let mut root_lp = [-1.0e9f32; NUM_ACTIONS];
        root_lp[2] = 0.9999f32.ln();
        root_lp[5] = 0.0001f32.ln();
        let ev_noisy_end = TreeEval {
            p_end05: 0.0,
            bust: 0.0,
            v_round: 0.80,
            v_rounds: 50.0,
            p_clear: 0.80,
            p_nd: 0.45,
        };
        let ev_noisy_bell = TreeEval {
            p_end05: 0.0,
            bust: 0.0,
            v_round: 0.82,
            v_rounds: 50.0,
            p_clear: 0.82,
            p_nd: 0.46,
        };
        let (act_noise, _) = build_search_policy(
            &st_tr,
            &mask,
            &root_lp,
            &[(2, ev_noisy_end), (5, ev_noisy_bell)],
            W_BUST_FATAL,
        );
        assert_eq!(
            act_noise, 2,
            "tiny critic noise must not override 99.99% prior"
        );

        let ev_risky_end = TreeEval {
            p_end05: 0.0,
            bust: 0.25,
            v_round: 0.60,
            v_rounds: 35.0,
            p_clear: 0.60,
            p_nd: 0.25,
        };
        let ev_safe_bell = TreeEval {
            p_end05: 0.0,
            bust: 0.0,
            v_round: 0.85,
            v_rounds: 55.0,
            p_clear: 0.85,
            p_nd: 0.50,
        };
        let (act_safe, _) = build_search_policy(
            &st_tr,
            &mask,
            &root_lp,
            &[(2, ev_risky_end), (5, ev_safe_bell)],
            W_BUST_FATAL,
        );
        assert_eq!(
            act_safe, 5,
            "fatal bust avoidance must override 99.99% prior"
        );
    }

    #[test]
    fn enumerate_kept_multisets_accepts_exact_cap() {
        let exact = enumerate_kept_multisets(&[1, 1, 1], 2, 3);
        assert_eq!(exact.as_ref().map(|v| v.len()), Some(3));
        let over = enumerate_kept_multisets(&[1, 1, 1], 2, 2);
        assert!(over.is_none());
    }

    #[test]
    fn trick_candidates_include_offensive_combo_tricks() {
        use pukey_sim::belief::BoardBelief;
        use pukey_sim::state::{
            HandBuf, HandCard, TRICK_BELL_OF_CONFUSION, TRICK_DEMONS_BLESSING, TRICK_DOUBLE_FIST,
            TRICK_HEAVEN_OR_HELL,
        };

        let data = GameData::load_default().unwrap();
        let mut st = ChallengeState::new(&data, 202);
        st.phase = Phase::TrickPhase;
        st.player_alcohol = 40;
        st.player_alcohol_max = 80;
        st.fam_alcohol = 10;
        st.fam_alcohol_max = 100;
        st.skill_ranks = [2; pukey_sim::data::NUM_ACTIVE_TRICKS];
        let mouth = 0u8; // +1 (0% bust risk on safe pl=40/80)
        st.glass_drinks = [mouth, mouth, mouth];
        st.glass_intact = [true; 3];
        st.glass_opened = [true, false, false];
        st.belief = BoardBelief::from_dealt([mouth, mouth, mouth]);
        st.belief.observe_original_slot(0, mouth);
        st.hand = HandBuf::from_slice(&[
            HandCard {
                kind: CardKind::Active(TRICK_DOUBLE_FIST as u8),
                remain_turns: -1,
                sealed: false,
            },
            HandCard {
                kind: CardKind::Active(TRICK_BELL_OF_CONFUSION as u8),
                remain_turns: -1,
                sealed: false,
            },
            HandCard {
                kind: CardKind::Active(TRICK_DEMONS_BLESSING as u8),
                remain_turns: -1,
                sealed: false,
            },
            HandCard {
                kind: CardKind::Active(TRICK_HEAVEN_OR_HELL as u8),
                remain_turns: -1,
                sealed: false,
            },
        ]);

        let mut mask = [false; NUM_ACTIONS];
        st.legal_action_mask(&data, &mut mask);
        let mut obs = [0.0f32; OBS_DIM];
        st.write_obs(&data, &mut obs);
        let mut lp = [-1.0e9f32; NUM_ACTIONS];
        for (i, &ok) in mask.iter().enumerate() {
            if ok {
                lp[i] = -5.0;
            }
        }
        lp[Action::EndTrickPhase.to_index()] = -0.1;

        let cands = trick_root_candidates(&data, &st, &obs, &lp, &mask);
        assert!(cands.contains(&Action::UseDoubleFist.to_index()));
        assert!(cands.contains(&Action::UseBellOfConfusion.to_index()));
        assert!(cands.iter().any(|&a| (12..15).contains(&a))); // UseDemonsBlessing
        assert!(cands.iter().any(|&a| (21..24).contains(&a))); // UseHeavenOrHell(want_hell=true)
    }

    #[test]
    fn round99_after_prior_bust_terminal_clear_scores_ones() {
        let data = GameData::load_default().unwrap();
        let mut st_win = ChallengeState::new(&data, 203);
        st_win.round = 99;
        st_win.total_busts = 1;
        st_win.phase = Phase::Terminal { cleared: true };
        let ctx = RootCtx {
            round: 99,
            root_turn: 1,
            turns_elapsed: 0,
            busts: 1,
            is_win_shop: false,
            w_bust: W_BUST_NONFATAL,
            charge_bust: true,
            trip_death_chance: data.trip_death_chance,
            crn: 1,
            root_crisis: false,
        };
        let mut leaf_states = Vec::new();
        let node = terminal_or_outcome_node(ctx, &st_win, &mut leaf_states).expect("terminal node");
        let empty = LeafEvals {
            v_rounds: Vec::new(),
            v_round: Vec::new(),
            p_clear: Vec::new(),
            p_nd: Vec::new(), p_end05: Vec::new(),
        };
        let ev = eval_tree(&node, &empty, &[], ctx.w_bust);
        assert_eq!(ev.bust, 0.0);
        assert_eq!(ev.v_round, 1.0);
        assert_eq!(ev.p_clear, 1.0);
        assert_eq!(ev.p_nd, 1.0);
    }

    #[test]
    fn two_turn_lookahead_expands_doping_demons_liver_next_turn() {
        use pukey_sim::state::{HandBuf, HandCard};

        let data = GameData::load_default().unwrap();
        let mouth = 0u8;
        let mut st = ChallengeState::new(&data, 205);
        st.round = 30;
        st.phase = Phase::TrickPhase;
        st.player_alcohol = 18;
        st.player_alcohol_max = 30;
        st.fam_alcohol = 10;
        st.fam_alcohol_max = 100;
        st.hand_limit = 5;
        st.glass_drinks = [mouth, mouth, mouth];
        st.glass_opened = [true; 3];
        st.glass_intact = [true; 3];
        st.belief = BoardBelief::from_dealt([mouth, mouth, mouth]);
        st.hand = HandBuf::from_slice(&[HandCard {
            kind: CardKind::Active(TRICK_DOPING as u8),
            remain_turns: -1,
            sealed: false,
        }]);
        assert!(should_expand_second_turn(&st));

        // Expanding UseDoping -> EndTrickPhase -> SelectGlass queues Turn t+1 boards with one Demon's Liver.
        let ctx = RootCtx::from_state(&data, &st);
        let mut bufs = SearchTreeBufs::default();
        let (_, mut doping_st) = st
            .belief_trick_branches(&data, Action::UseDoping.to_index(), ctx.crn, 1)
            .into_iter()
            .next()
            .unwrap();
        doping_st.step(&data, Action::EndTrickPhase.to_index());
        let _ = expand_glass_decision(&data, &doping_st, 1, ctx, 0, true, &mut bufs);
        assert!(
            !bufs.turn2_queue.is_empty(),
            "Turn t+1 frontier must be queued after Turn t Cheer"
        );
        assert!(
            bufs.turn2_queue.iter().all(|it| it
                .state
                .hand
                .iter()
                .filter(|c| matches!(c.kind, CardKind::DemonsLiver(_)))
                .count()
                == 1),
            "Doping grants one Demon's Liver for one drink"
        );
    }

    #[test]
    fn symmetric_slots_do_not_trigger_spurious_disagreement() {
        use crate::cpu_infer::CpuNet;

        let data = GameData::load_default().unwrap();
        let cpu_net = CpuNet::new_deterministic_for_test();
        let mut st = ChallengeState::new(&data, 204);
        st.phase = Phase::SelectGlass;
        st.player_alcohol = 0;
        st.player_alcohol_max = 20;
        st.fam_alcohol = 0;
        st.fam_alcohol_max = 20;
        let water = data.water_idx as u8;
        st.glass_drinks = [water, water, water];
        st.glass_intact = [true; 3];
        st.glass_opened = [false; 3];
        st.belief = BoardBelief::from_dealt([water, water, water]);

        let dec = select_action_for_distill(&data, &cpu_net, &st);
        assert!(!dec.disagreed, "symmetric slot choice must not disagree");
        assert!(
            !dec.low_conf,
            "full symmetry class probability == 1.0 must not be marked low_conf"
        );
    }

    #[test]
    fn turn1_frontier_overflow_pays_bust_penalty_consistently() {
        use crate::cpu_infer::CpuNet;

        let data = GameData::load_default().unwrap();
        let cpu_net = CpuNet::new_deterministic_for_test();
        let strong = data
            .drinks
            .iter()
            .position(|d| d.alcohol >= 4)
            .expect("high-ABV drink") as u8;

        let mut base = ChallengeState::new(&data, 303);
        base.round = 15;
        base.lp = 0;
        base.phase = Phase::TrickPhase;
        base.player_alcohol = 14;
        base.player_alcohol_max = 15;
        base.fam_alcohol = 0;
        base.fam_alcohol_max = 80;
        base.glass_drinks = [strong, strong, strong];
        base.glass_opened = [true; 3];
        base.glass_intact = [true; 3];
        base.belief = BoardBelief::from_dealt([strong, strong, strong]);
        base.hand.clear();

        // Turn 1 (`charge_bust = true`): all 60 frontiers (including 12 overflowing frontier_cap=48)
        // must resolve SelectGlass -> Cheer and pay `bust == 1.0` with no fake `bust == 0.0` escape.
        let ctx_t1 = RootCtx::from_state(&data, &base);
        assert!(ctx_t1.charge_bust);
        let mut bufs_t1 = SearchTreeBufs::default();
        let mut slots_t1 = Vec::new();
        for root_idx in 0..60 {
            let slot = reserve_frontier(
                &mut bufs_t1.frontier_queue,
                &mut bufs_t1.frontier_nodes,
                root_idx,
                base.clone(),
            );
            slots_t1.push(slot);
        }
        let mut cache = LeafCache::new();
        resolve_trick_frontiers(
            &data,
            &cpu_net,
            ctx_t1,
            MAX_LOOKAHEAD_TRICK_PLIES,
            MAX_TRICK_FRONTIER_PER_PLY,
            false,
            &mut bufs_t1,
            &mut cache,
        );
        let leaves_t1 = eval_leaves_batch(&data, &cpu_net, &bufs_t1.leaf_states, &mut cache);
        for (idx, node) in slots_t1.iter().enumerate() {
            let ev = eval_tree(node, &leaves_t1, &bufs_t1.frontier_nodes, ctx_t1.w_bust);
            assert!(
                (ev.bust - 1.0).abs() < 1e-6,
                "Turn-1 frontier slot {idx} escaped bust penalty: bust={}",
                ev.bust
            );
        }

        // Turn 2 (`charge_bust = false`): overflowing slots keep martingale-consistent `Leaf(bust=0)`.
        let ctx_t2 = RootCtx {
            charge_bust: false,
            ..ctx_t1
        };
        let mut bufs_t2 = SearchTreeBufs::default();
        let mut slots_t2 = Vec::new();
        for root_idx in 0..60 {
            let slot = reserve_frontier(
                &mut bufs_t2.frontier_queue,
                &mut bufs_t2.frontier_nodes,
                root_idx,
                base.clone(),
            );
            slots_t2.push(slot);
        }
        resolve_trick_frontiers(
            &data,
            &cpu_net,
            ctx_t2,
            MAX_TURN2_TRICK_PLIES,
            MAX_TURN2_FRONTIER,
            false,
            &mut bufs_t2,
            &mut cache,
        );
        let leaves_t2 = eval_leaves_batch(&data, &cpu_net, &bufs_t2.leaf_states, &mut cache);
        for (idx, node) in slots_t2.iter().enumerate().skip(MAX_TURN2_FRONTIER) {
            let SearchNode::Frontier(slot_id) = *node else {
                panic!("expected Frontier node");
            };
            assert!(
                matches!(bufs_t2.frontier_nodes[slot_id], SearchNode::Leaf(_, _)),
                "Turn-2 overflow slot {idx} must become SearchNode::Leaf, not close_trick_by_end"
            );
            let ev = eval_tree(node, &leaves_t2, &bufs_t2.frontier_nodes, ctx_t2.w_bust);
            assert_eq!(
                ev.bust, 0.0,
                "Turn-2 overflow slot {idx} should stay Leaf(bust=0.0)"
            );
        }
    }

    #[test]
    fn undominated_shop_credits_block_parasitic_piggybacking_and_preserve_synergy() {
        let mk = |vr: f32| TreeEval {
            p_end05: 0.0,
            bust: 0.0,
            v_round: 0.0,
            v_rounds: vr,
            p_clear: 0.0,
            p_nd: 0.0,
        };
        let wb = W_BUST_NONFATAL;

        // Case 1: Strong slot 0 (+3.0) + two negative-marginal trash commons (-0.2 each).
        // Dominated supersets {0,1} (+2.8), {0,2} (+2.8), {0,1,2} (+2.6) must NOT leak credit to 1 or 2.
        let c1 = assign_undominated_shop_credits(
            &[
                (0b000, mk(0.0)),
                (0b001, mk(3.0)),
                (0b010, mk(-0.2)),
                (0b100, mk(-0.2)),
                (0b011, mk(2.8)),
                (0b101, mk(2.8)),
                (0b110, mk(-0.4)),
                (0b111, mk(2.6)),
            ],
            wb,
        );
        assert!((c1[0].unwrap().v_rounds - 3.0).abs() < 1e-6);
        assert!((c1[1].unwrap().v_rounds - (-0.2)).abs() < 1e-6);
        assert!((c1[2].unwrap().v_rounds - (-0.2)).abs() < 1e-6);
        assert!((c1[3].unwrap().v_rounds - 0.0).abs() < 1e-6);

        // Case 2: Both slots 0 and 1 are genuinely good ({0,1} = +5.0), slot 2 is trash (-0.2).
        let c2 = assign_undominated_shop_credits(
            &[
                (0b000, mk(0.0)),
                (0b001, mk(3.0)),
                (0b010, mk(2.0)),
                (0b100, mk(-0.2)),
                (0b011, mk(5.0)),
                (0b101, mk(2.8)),
                (0b110, mk(1.8)),
                (0b111, mk(4.8)),
            ],
            wb,
        );
        assert!((c2[0].unwrap().v_rounds - 5.0).abs() < 1e-6);
        assert!((c2[1].unwrap().v_rounds - 5.0).abs() < 1e-6);
        assert!((c2[2].unwrap().v_rounds - (-0.2)).abs() < 1e-6);

        // Case 3: Pure synergy ({0}=-0.1, {1}=-0.1, {0,1}=+4.0 > all proper subsets).
        let c3 = assign_undominated_shop_credits(
            &[
                (0b000, mk(0.0)),
                (0b001, mk(-0.1)),
                (0b010, mk(-0.1)),
                (0b011, mk(4.0)),
            ],
            wb,
        );
        assert!((c3[0].unwrap().v_rounds - 4.0).abs() < 1e-6);
        assert!((c3[1].unwrap().v_rounds - 4.0).abs() < 1e-6);
    }

    #[derive(Clone, Copy)]
    struct UnitRoundBackend;

    impl SearchBackend for UnitRoundBackend {
        fn infer_actor_one_tls(self, _obs: &[f32], mask: &[bool], out_lp: &mut [f32]) {
            let n = mask.iter().filter(|&&b| b).count().max(1) as f32;
            let lp = -(n.ln());
            for (&ok, dst) in mask.iter().zip(out_lp.iter_mut()) {
                *dst = if ok { lp } else { -1.0e9 };
            }
        }

        fn infer_batch_actor_seq(
            self,
            _obs_flat: &[f32],
            mask_flat: &[bool],
            batch: usize,
            out_lp: &mut [f32],
        ) {
            for i in 0..batch {
                self.infer_actor_one_tls(
                    &[],
                    &mask_flat[i * NUM_ACTIONS..(i + 1) * NUM_ACTIONS],
                    &mut out_lp[i * NUM_ACTIONS..(i + 1) * NUM_ACTIONS],
                );
            }
        }

        fn infer_batch_critic_seq(
            self,
            _obs_flat: &[f32],
            batch: usize,
            out_v: &mut [f32],
            out_pr: &mut [f32],
            out_pc: &mut [f32],
            out_pnd: &mut [f32],
        ) {
            out_v[..batch].fill(10.0);
            out_pr[..batch].fill(1.0);
            out_pc[..batch].fill(0.5);
            out_pnd[..batch].fill(0.5);
        }
    }

    #[test]
    fn win_shop_lose_shop_and_same_turn_combat_win_match_gamma_exponents() {
        let data = GameData::load_default().unwrap();
        let offer_idx = data
            .souls
            .iter()
            .position(|s| s.is_enabled && !s.has_grant_key_items && s.required_souls.is_empty())
            .expect("enabled soul offer");
        let leave_act = Action::LeaveSoulShop.to_index();

        // 1. Win-shop (effective turn 0) -> LeaveSoulShop -> Round r+1 Turn 1 applies ROUND_TURN_GAMMA^1.
        let mut win_shop = ChallengeState::new(&data, 404);
        win_shop.round = 3;
        win_shop.turn_in_round = 0;
        win_shop.phase = Phase::SoulShop;
        win_shop.shop_is_lose = false;
        win_shop.shop_searches_left = 1;
        win_shop.coins = data.souls[offer_idx].required_coin + 100;
        win_shop.shop_offers = [Some(offer_idx), None, None];

        let mut win_next = win_shop.clone();
        win_next.step(&data, leave_act);
        assert_eq!(win_next.round, 4);
        assert_eq!(win_next.turn_in_round, 1);
        let win_ctx = RootCtx::from_state(&data, &win_shop);
        assert!((win_ctx.leaf_turn_disc(&win_next) - ROUND_TURN_GAMMA.powi(1)).abs() < 1e-6);

        let mut cache = LeafCache::new();
        let win_adv = advise_cached(&data, UnitRoundBackend, &win_shop, &mut cache);
        let win_leave = win_adv
            .candidates
            .iter()
            .find(|c| c.action == leave_act)
            .expect("LeaveSoulShop candidate in win-shop");
        assert!(
            (win_leave.v_round - ROUND_TURN_GAMMA.powi(1)).abs() < 1e-6,
            "win-shop Leave v_round={} expected {}",
            win_leave.v_round,
            ROUND_TURN_GAMMA.powi(1)
        );

        // 2. Lose-shop (turn 0 after StartFromLose reset) -> LeaveSoulShop -> Round r Turn 1 applies ROUND_TURN_GAMMA^1.
        let mut lose_shop = ChallengeState::new(&data, 405);
        lose_shop.round = 3;
        lose_shop.turn_in_round = 0;
        lose_shop.lp = 1;
        lose_shop.max_lp = 1;
        lose_shop.phase = Phase::SoulShop;
        lose_shop.shop_is_lose = true;
        lose_shop.shop_searches_left = 1;
        lose_shop.coins = data.souls[offer_idx].required_coin + 100;
        lose_shop.shop_offers = [Some(offer_idx), None, None];

        let mut lose_next = lose_shop.clone();
        lose_next.step(&data, leave_act);
        assert_eq!(lose_next.round, 3);
        assert_eq!(lose_next.turn_in_round, 1);
        let lose_ctx = RootCtx::from_state(&data, &lose_shop);
        assert!((lose_ctx.leaf_turn_disc(&lose_next) - ROUND_TURN_GAMMA.powi(1)).abs() < 1e-6);

        let lose_adv = advise_cached(&data, UnitRoundBackend, &lose_shop, &mut cache);
        let lose_leave = lose_adv
            .candidates
            .iter()
            .find(|c| c.action == leave_act)
            .expect("LeaveSoulShop candidate in lose-shop");
        assert!(
            (lose_leave.v_round - ROUND_TURN_GAMMA.powi(1)).abs() < 1e-6,
            "lose-shop Leave v_round={} expected {}",
            lose_leave.v_round,
            ROUND_TURN_GAMMA.powi(1)
        );

        // 3. Same-turn combat win (SelectGlass at Turn 2) applies ROUND_TURN_GAMMA^0 = 1.0.
        let drink_idx = data
            .drinks
            .iter()
            .position(|d| d.alcohol >= 1 && d.alcohol < 50)
            .expect("moderate drink") as u8;
        let mut combat = ChallengeState::new(&data, 406);
        combat.round = 3;
        combat.turn_in_round = 2;
        combat.phase = Phase::SelectGlass;
        combat.player_alcohol = 0;
        combat.player_alcohol_max = 100;
        combat.fam_alcohol = combat.fam_alcohol_max - 1;
        combat.glass_drinks = [drink_idx, drink_idx, drink_idx];
        combat.glass_opened = [true; 3];
        combat.glass_intact = [true; 3];
        combat.belief = BoardBelief::from_dealt([drink_idx, drink_idx, drink_idx]);

        let mut combat_next = combat.clone();
        combat_next.step(&data, Action::SelectGlass(0).to_index());
        let combat_ctx = RootCtx::from_state(&data, &combat);
        assert!(is_round_won(
            combat_ctx.round,
            combat_ctx.is_win_shop,
            &combat_next
        ));
        assert!((combat_ctx.win_turn_disc(&combat_next) - ROUND_TURN_GAMMA.powi(0)).abs() < 1e-6);

        let combat_adv = advise_cached(&data, UnitRoundBackend, &combat, &mut cache);
        let glass0 = combat_adv
            .candidates
            .iter()
            .find(|c| c.action == Action::SelectGlass(0).to_index())
            .expect("SelectGlass(0) candidate");
        assert!(
            (glass0.v_round - ROUND_TURN_GAMMA.powi(0)).abs() < 1e-6,
            "same-turn win v_round={} expected 1.0",
            glass0.v_round
        );
    }

    #[test]
    fn search_prices_trip_death_and_cool_off_zero_max_filter() {
        use pukey_sim::data::SoulAppearOn;
        use pukey_sim::state::{
            HandBuf, HandCard, TRICK_BELL_OF_CONFUSION, TRICK_COOL_OFF, TRICK_DOUBLE_FIST,
            TRICK_PUKEY_KISS,
        };

        let data = GameData::load_default().unwrap();
        let hell = data.hellspirytus_idx as u8;
        let mouth = 0u8;

        // 1. terminal_or_outcome_node splits overkill bust 50/50 into Terminal death vs BustLeaf.
        let mut st = ChallengeState::new(&data, 501);
        st.round = 5;
        st.lp = 2;
        st.max_lp = 2;
        st.fam_alcohol = 0;
        st.fam_alcohol_max = 100;
        st.player_alcohol = st.player_alcohol_max + data.overkill_alcohol_margin - 9; // +9 -> overkill
        st.phase = Phase::SelectGlass;
        st.glass_drinks = [hell, mouth, mouth];
        st.glass_opened = [true; 3];
        st.glass_intact = [true; 3];
        let mut overkill_st = st.clone();
        overkill_st.step(&data, Action::SelectGlass(0).to_index());
        assert!(overkill_st.trip_death_pending);
        let ctx = RootCtx::from_state(&data, &st);
        let mut leaf_states = Vec::new();
        let node = terminal_or_outcome_node(ctx, &overkill_st, &mut leaf_states)
            .expect("TripDeath Chance node");
        assert_eq!(leaf_states.len(), 1);
        assert!(!leaf_states[0].trip_death_pending);
        let leaves = LeafEvals {
            v_rounds: vec![40.0],
            v_round: vec![0.8],
            p_clear: vec![0.6],
            p_end05: vec![0.0], p_nd: vec![0.0],
        };
        let ev = eval_tree(&node, &leaves, &[], ctx.w_bust);
        assert!((ev.v_rounds - 20.0).abs() < 1e-5);
        assert!((ev.p_clear - 0.3).abs() < 1e-5);
        assert!((ev.bust - 1.0).abs() < 1e-5);

        // 2. search_soul_shop discounts Lose-shop utility by (1 - trip_death_chance).
        let offer_idx = data
            .souls
            .iter()
            .position(|s| s.is_enabled && s.appear_on == SoulAppearOn::Lose)
            .expect("lose soul");
        let leave_act = Action::LeaveSoulShop.to_index();
        let mut lose_shop = ChallengeState::new(&data, 502);
        lose_shop.round = 3;
        lose_shop.turn_in_round = 0;
        lose_shop.lp = 1;
        lose_shop.max_lp = 1;
        lose_shop.phase = Phase::SoulShop;
        lose_shop.shop_is_lose = true;
        lose_shop.trip_death_pending = true;
        lose_shop.shop_searches_left = 1;
        lose_shop.coins = 100;
        lose_shop.shop_offers = [Some(offer_idx), None, None];
        let mut cache = LeafCache::new();
        let td_adv = advise_cached(&data, UnitRoundBackend, &lose_shop, &mut cache);
        let td_leave = td_adv
            .candidates
            .iter()
            .find(|c| c.action == leave_act)
            .expect("leave candidate");
        assert!((td_leave.p_clear - 0.25).abs() < 1e-5);

        // 3. trick_root_candidates skips force-adding UseCoolOff only when it drives alcohol_max <= 0.
        let mut cool_st = ChallengeState::new(&data, 503);
        cool_st.phase = Phase::TrickPhase;
        cool_st.player_alcohol = 12;
        cool_st.fam_alcohol_max = 100;
        cool_st.hand = HandBuf::from_slice(&[
            HandCard {
                kind: CardKind::Active(TRICK_COOL_OFF as u8),
                remain_turns: -1,
                sealed: false,
            },
            HandCard {
                kind: CardKind::Active(TRICK_DOUBLE_FIST as u8),
                remain_turns: -1,
                sealed: false,
            },
            HandCard {
                kind: CardKind::Active(TRICK_BELL_OF_CONFUSION as u8),
                remain_turns: -1,
                sealed: false,
            },
            HandCard {
                kind: CardKind::Active(TRICK_DOPING as u8),
                remain_turns: -1,
                sealed: false,
            },
            HandCard {
                kind: CardKind::Active(TRICK_PUKEY_KISS as u8),
                remain_turns: -1,
                sealed: false,
            },
        ]);
        cool_st.glass_drinks = [hell, hell, hell];
        cool_st.belief = BoardBelief::from_dealt([hell, hell, hell]);
        let mut obs = [0.0f32; OBS_DIM];
        let mut mask = [false; NUM_ACTIONS];
        let mut lp = [0.0f32; NUM_ACTIONS];
        // Push UseCoolOff below the top-4 prior slice so inclusion tests the defensive branch.
        lp[Action::UseCoolOff.to_index()] = -10.0;
        cool_st.write_obs(&data, &mut obs);
        cool_st.legal_action_mask(&data, &mut mask);
        assert!(mask[Action::UseCoolOff.to_index()]);
        assert!(board_bust_risk(&obs).1 > 0.0);
        let cands_safe = trick_root_candidates(&data, &cool_st, &obs, &lp, &mask);
        assert!(cands_safe.contains(&Action::UseCoolOff.to_index()));

        cool_st.persistent_alcohol_max_bonus = -12; // 15 - 12 = 3 -> Cool Off drives to 0
        cool_st.recompute_player_alcohol_max(&data);
        cool_st.write_obs(&data, &mut obs);
        cool_st.legal_action_mask(&data, &mut mask);
        assert!(mask[Action::UseCoolOff.to_index()]);
        assert!(board_bust_risk(&obs).1 > 0.0);
        let cands_fatal = trick_root_candidates(&data, &cool_st, &obs, &lp, &mask);
        assert!(!cands_fatal.contains(&Action::UseCoolOff.to_index()));
    }
}

#[test]
fn test_v4_radius_bounds() {
    let cfg = V4Config { c_cal: 2.0, b0_cal: 0.0, r_min: 0.05, lp_gamma: true, force_l2: false };
    assert_eq!(cfg.radius(0.0), 0.05);
    assert_eq!(cfg.radius(0.5), 1.0);
    assert_eq!(cfg.radius(1.25), 2.5);
    assert_eq!(cfg.radius(1000.0), 2.5);
    // THEORY17-T2 + R1 hybrid additive-multiplicative radius preserves floor at r_raw == 0.
    let hyb = V4Config { c_cal: 1.0, b0_cal: 0.36, r_min: 0.05, lp_gamma: true, force_l2: false };
    assert!((hyb.radius(0.0) - 0.6).abs() < 1e-6);
    assert!((hyb.radius(0.8) - 1.0).abs() < 1e-6);
    assert_eq!(hyb.radius(10.0), 2.5);
}

#[test]
fn test_v4_search_l0_l1_l2_gating_and_snr(){
    let data=GameData::load_embedded().unwrap();
    let mut st=ChallengeState::new(&data,1);
    let mut x=[0.;OBS_DIM];
    st.lp=2;
    st.round=19;
    assert_eq!(budget(&st,&x,0.8,0.1),0);
    st.round=15;
    assert_eq!(budget(&st,&x,0.8,0.1),1);
    st.round=36;
    assert_eq!(budget(&st,&x,0.7,0.1),1);
    assert_eq!(budget(&st,&x,0.8,1.21),2);
    x[185]=0.01;
    assert_eq!(budget(&st,&x,0.8,0.1),2);
    // THEORY17-T2: noise zone returns None (exact hard prior copy), outside returns finite tau.
    assert_eq!(v4_tau(0.1,0.1,1.5), None);
    assert!(v4_tau(0.5,0.1,1.5).unwrap() > 0.5);
    assert_eq!(snr_weight(0.,0.1),0.1);
    assert_eq!(snr_weight(0.4,0.1),3.);
    assert_eq!(pukey_sim::round_start_gamma(18,2,true),0.997);
    assert_eq!(pukey_sim::round_start_gamma(19,2,true),0.990);
    assert_eq!(pukey_sim::round_start_gamma(19,1,true),0.997);
}

#[test]
fn test_t17_bellman_reroll_and_t18_trick_no_prune_mask() {
    use pukey_sim::state::{
        FAM_LIMIT, FAM_TRICK_TAX, HandBuf, HandCard, TRICK_COOL_OFF, TRICK_DEMONS_BLESSING,
        TRICK_DOPING,
    };
    // 1. THEORY17-T1 exact multi-free-reroll Bellman DP: 2 outcomes u=(0, 10), p=(0.5, 0.5).
    // V_1 = 5.0; V_2 = 0.5*10 + 0.5*5 = 7.5; V_3 = 0.5*10 + 0.5*7.5 = 8.75.
    assert!((exact_free_reroll_bellman(&[0.5, 0.5], &[0.0, 10.0], 1) - 5.0).abs() < 1e-6);
    assert!((exact_free_reroll_bellman(&[0.5, 0.5], &[0.0, 10.0], 2) - 7.5).abs() < 1e-6);
    assert!((exact_free_reroll_bellman(&[0.5, 0.5], &[0.0, 10.0], 3) - 8.75).abs() < 1e-6);

    // 2. THEORY18-T2 (T18-2B) 12-bit safety mask checks on real ChallengeState.
    let data = GameData::load_embedded().unwrap();
    let mut st = ChallengeState::new(&data, 77);
    st.phase = Phase::TrickPhase;
    st.player_alcohol = 10;
    st.player_alcohol_max = 30;
    st.skill_ranks = [0; pukey_sim::data::NUM_ACTIVE_TRICKS];
    st.glass_intact = [true, true, true];
    st.glass_opened = [true, true, false];
    st.trick_coin_cost = 0;
    st.active_fam_rules = 0;
    st.hand = HandBuf::from_slice(&[
        HandCard { kind: CardKind::Active(TRICK_DEMONS_BLESSING as u8), remain_turns: -1, sealed: false },
        HandCard { kind: CardKind::Active(TRICK_DEMONS_BLESSING as u8), remain_turns: -1, sealed: false },
        HandCard { kind: CardKind::Active(TRICK_DOPING as u8), remain_turns: -1, sealed: false },
        HandCard { kind: CardKind::Active(TRICK_COOL_OFF as u8), remain_turns: -1, sealed: false },
    ]);
    // Dual DemonsBlessing on distinct opened slots 0 & 1 commutes cleanly (mask == 0).
    assert_eq!(trick_pair_no_prune_mask(&data, &st, 12, 13), 0);
    // Same slot -> Bit 2 conflict.
    assert_ne!(trick_pair_no_prune_mask(&data, &st, 12, 12) & T18_BIT_SLOT_CONFLICT, 0);
    // Hidden slot 2 -> Bit 7 info reveal blocks commute.
    assert_ne!(trick_pair_no_prune_mask(&data, &st, 12, 14) & T18_BIT_INFO_OR_RNG, 0);
    // Doping + DemonsBlessing(opened 0) commutes when Limit/Tax inactive.
    assert_eq!(trick_pair_no_prune_mask(&data, &st, 6, 12), 0);
    // ResettingShot (8) sets Bit 5 + Bit 7; Check (9) sets Bit 7 + Bit 9; Bell (5) sets Bit 8.
    assert_ne!(trick_pair_no_prune_mask(&data, &st, 8, 12) & T18_BIT_RESET_HAND, 0);
    assert_ne!(trick_pair_no_prune_mask(&data, &st, 9, 12) & T18_BIT_CHECK_COST, 0);
    assert_ne!(trick_pair_no_prune_mask(&data, &st, 5, 12) & T18_BIT_TERMINAL_PHASE, 0);
    // FAM_LIMIT blocks commuting two distinct trick types (Doping + Blessing), allows same type.
    let mut st_lim = st.clone();
    st_lim.add_active_fam_rule(FAM_LIMIT);
    assert_ne!(trick_pair_no_prune_mask(&data, &st_lim, 6, 12) & T18_BIT_LIMIT_LOCK, 0);
    assert_eq!(trick_pair_no_prune_mask(&data, &st_lim, 12, 13), 0);
    // FAM_TRICK_TAX sets Bit 6.
    let mut st_tax = st.clone();
    st_tax.add_active_fam_rule(FAM_TRICK_TAX);
    assert_ne!(trick_pair_no_prune_mask(&data, &st_tax, 12, 13) & T18_BIT_TRICK_TAX, 0);

    // 3. THEORY17-T2 hard prior copy test: when d_gap <= r_hat, build_search_policy_traced
    // returns EXACT actor prior pi_0 (KL == 0) instead of re-weighting with tau=10.
    let mut mask = [false; NUM_ACTIONS];
    mask[2] = true;
    mask[6] = true;
    let mut root_lp = [-1.0e9f32; NUM_ACTIONS];
    root_lp[2] = 0.5f32.ln();
    root_lp[6] = 0.5f32.ln();
    let ev_a = TreeEval { p_end05: 0.0, bust: 0.0, v_round: 0.5, v_rounds: 50.0, p_clear: 0.50, p_nd: 0.2 };
    let ev_b = TreeEval { p_end05: 0.0, bust: 0.0, v_round: 0.5, v_rounds: 50.0, p_clear: 0.51, p_nd: 0.2 };
    // Utility gap = 40 * 0.01 = 0.40 < radius 1.0 -> exact hard prior copy!
    let _guard = RestoreV4(V4.with(|c| c.replace(Some(V4Root { lp: 2, level: 1, gamma: 0.997, gap: 0.0, radius: 1.0, force_l2: false }))));
    let (act, pi) = build_search_policy_traced(&st, &mask, &root_lp, &[(2, ev_a), (6, ev_b)], W_BUST_NONFATAL, None);
    assert_eq!(act, 2);
    assert!((pi[2] - 0.5).abs() < 1e-6 && (pi[6] - 0.5).abs() < 1e-6);
}

#[test]
fn test_v44_complementary_coverage_zero_root_omission() {
    use pukey_sim::state::{HandBuf, HandCard, TRICK_DEMONS_BLESSING, TRICK_RESETTING_SHOT};
    let data = GameData::load_embedded().unwrap();
    let mut st = ChallengeState::new(&data, 123);
    st.round = 3;
    st.phase = Phase::TrickPhase;
    st.player_alcohol = 10;
    st.player_alcohol_max = 80;
    st.skill_ranks = [0; pukey_sim::data::NUM_ACTIVE_TRICKS];
    st.active_fam_rules = 0;
    st.glass_intact = [true, true, true];
    st.glass_opened = [true, true, false];
    // Distinct opened drinks on slots 0 & 1 plus unopened slot 2 => all 3 slots are strictly asymmetric!
    st.glass_drinks = [0, 1, 2];
    st.belief = pukey_sim::belief::BoardBelief::from_dealt([0, 1, 2]);
    st.trick_coin_cost = 0;
    st.hand = HandBuf::from_slice(&[
        HandCard { kind: CardKind::Active(TRICK_DEMONS_BLESSING as u8), remain_turns: -1, sealed: false },
        HandCard { kind: CardKind::Active(TRICK_RESETTING_SHOT as u8), remain_turns: -1, sealed: false },
    ]);
    let mut obs = [0.0f32; OBS_DIM];
    let mut mask = [false; NUM_ACTIONS];
    let mut lp = [-5.0f32; NUM_ACTIONS];
    // Give slot 0 high prior, push slot 1, slot 2, and ResettingShot to very low prior.
    lp[Action::EndTrickPhase.to_index()] = 0.0;
    lp[12] = -0.1; // DemonsBlessing slot 0
    lp[13] = -9.0; // DemonsBlessing slot 1 (asymmetric mult=2!)
    lp[14] = -9.5; // DemonsBlessing slot 2 (asymmetric closed!)
    lp[Action::UseResettingShot.to_index()] = -9.8;
    st.write_obs(&data, &mut obs);
    st.legal_action_mask(&data, &mut mask);
    assert!(mask[12] && mask[13] && mask[14] && mask[Action::UseResettingShot.to_index()]);

    // Under V4.3 (complementary_coverage=false): low-prior asymmetric slots or ResettingShot get omitted.
    let _g43 = RestoreV43(V43.with(|c| c.replace(Some(V43Opt { deep_early: true, ..V43Opt::default() }))));
    let c43 = trick_root_candidates(&data, &st, &obs, &lp, &mask);
    assert!(!c43.contains(&Action::UseResettingShot.to_index()) || !c43.contains(&14));

    // Under V4.4-U1 (complementary_coverage=true): EVERY symmetry-distinct legal root action is preserved.
    let _g44 = RestoreV43(V43.with(|c| c.replace(Some(V43Opt::v44_full()))));
    let c44 = trick_root_candidates(&data, &st, &obs, &lp, &mask);
    assert!(c44.contains(&12) && c44.contains(&13) && c44.contains(&14));
    assert!(c44.contains(&Action::UseResettingShot.to_index()));
}

#[test]
fn test_v44_ensemble_leaf_cache_bit_identical_and_all_pairs_lcb() {
    use std::cell::Cell;
    #[derive(Copy, Clone)]
    struct MockEnsBackend<'a> {
        calls: &'a Cell<usize>,
        leaves_evaled: &'a Cell<usize>,
    }
    impl SearchBackend for MockEnsBackend<'_> {
        fn ensemble_k(self) -> usize { 3 }
        fn eval_ensemble_rows(self, obs: &[f32], n: usize, k: usize, out_rows: &mut [[f32; 6]]) {
            self.calls.set(self.calls.get() + 1);
            self.leaves_evaled.set(self.leaves_evaled.get() + n);
            for i in 0..n {
                let tag = obs[i * OBS_DIM];
                for m in 0..k {
                    out_rows[i * k + m] = [10.0 + tag, 0.5, 0.7 + 0.01 * (m as f32), 0.3, 0.0, 0.0];
                }
            }
        }
        fn infer_actor_one_tls(self, _obs: &[f32], _mask: &[bool], _out_lp: &mut [f32]) {}
        fn infer_batch_actor_seq(self, _o: &[f32], _m: &[bool], _b: usize, _lp: &mut [f32]) {}
        fn infer_batch_critic_seq(self, _o: &[f32], _b: usize, _v: &mut [f32], _r: &mut [f32], _c: &mut [f32], _d: &mut [f32]) {}
    }

    // 1. V4.4-U2 persistent ensemble leaf cache: second pass hits 100% with bit-identical outputs.
    let data = GameData::load_embedded().unwrap();
    let mut st2 = ChallengeState::new(&data, 22);
    st2.round = 2;
    let leaves = vec![ChallengeState::new(&data, 11), st2];
    let calls = Cell::new(0usize);
    let evaled = Cell::new(0usize);
    let be = MockEnsBackend { calls: &calls, leaves_evaled: &evaled };
    let mut cache = LeafCache::new();
    let r1 = eval_leaves_batch_ensemble(&data, be, &leaves, 3, &mut cache, true);
    assert_eq!(calls.get(), 1);
    assert_eq!(evaled.get(), 2);
    assert_eq!(cache.ens_hits, 0);
    let r2 = eval_leaves_batch_ensemble(&data, be, &leaves, 3, &mut cache, true);
    assert_eq!(calls.get(), 1);
    assert_eq!(cache.ens_hits, 2);
    for m in 0..3 {
        assert_eq!(r1[m].p_clear, r2[m].p_clear);
        assert_eq!(r1[m].v_rounds, r2[m].v_rounds);
    }

    // 2. V4.4-U3 Manuscript-4 counterexample: noisy `pol` distorts V4.3 rank-vs-pol,
    // while V4.4 all-pairs direct cancellation picks strictly dominant challenger `a1`.
    // Construct 3 actions via Terminal nodes (pol=2, a1=5, a2=6) with K=3 critics:
    //   U_k(pol) = [20.0,  0.0, 10.0]  (mean=10.0, noisy!)
    //   U_k(a1)  = [22.0, 22.0, 22.0]  (mean=22.0, rock-solid! beats a2 on ALL 3 critics!)
    //   U_k(a2)  = [21.5, 19.5, 20.5]  (mean=20.5, correlated with pol so std(a2-pol) < std(a1-pol)!)
    // Let's verify exact pairwise-diff LCB at lam=0.8:
    //   V4.3 vs pol:
    //     a1 - pol = [2, 22, 12] -> mu=12.0, std=8.165 -> rank = 12.0 - 0.8*8.165 = 5.468
    //     a2 - pol = [1.5, 19.5, 10.5] -> mu=10.5, std=7.348 -> rank = 10.5 - 0.8*7.348 = 4.621
    //   Use stronger pol-correlation on a2:
    //     U_k(pol) = [24, 0, 12]; U_k(a1) = [26, 26, 26]; U_k(a2) = [25, 21, 23]:
    //     a1 - pol = [2, 26, 14] -> mu=14, std=9.798 -> rank=6.162
    //     a2 - pol = [1, 21, 11] -> mu=11, std=8.165 -> rank=4.468
    //   Even sharper: U_k(pol) = [30, 0, 15], U_k(a1) = [32, 32, 32], U_k(a2) = [31, 13, 22]:
    //     a1 - pol = [2, 32, 17] -> mu=17, std=12.247 -> rank = 17 - 0.8*12.247 = 7.202
    //     a2 - pol = [1, 13, 7]  -> mu=7,  std=4.899  -> rank = 7  - 0.8*4.899  = 3.081
    //   Flip correlation (a2 moves WITH pol, higher noise cancellation with pol despite being strictly WORSE than a1):
    //     U_k(pol) = [30, 0, 15], U_k(a1) = [32, 32, 32], U_k(a2) = [31.5, 10.5, 21.0] -> still 32>31.5.
    //   With lam=1.0:
    //     U_k(pol) = [30, 0, 15]
    //     U_k(a1)  = [27, 27, 27] -> a1 - pol = [-3, 27, 12] -> mu=12.0, std=12.247 -> rank = -0.247 (blocked)
    //     U_k(a1)  = [32, 32, 32] -> a1 - pol = [2, 32, 17]  -> mu=17.0, std=12.247 -> rank(lam=1.2) = 2.30
    //     U_k(a2)  = [31.5, 1.5, 16.5]? No, make a2 strictly dominated by a1 on EVERY critic:
    //     U_k(a1) = [31.0, 31.0, 31.0] (mean=31.0), U_k(a2) = [30.5, 15.5, 23.0] (mean=23.0, strictly < a1 on ALL 3 critics!)
    //     a1 - pol = [1, 31, 16] -> mu=16.0, std=12.247 -> at lam=1.0: rank=3.753
    //     a2 - pol = [0.5, 15.5, 8.0] -> mu=8.0, std=6.124 -> at lam=1.0: rank=1.876
    //     Make a2 move EVEN MORE tightly with pol: U_k(a2) = [39, 9, 24] vs U_k(a1) = [31, 31, 31]? Then a2>a1 on k=0.
    //     With U_k(pol)=[36, 0, 18], U_k(a1)=[31, 31, 31], U_k(a2)=[30.5, 12.5, 21.5]?
    //     Exact strictly-dominated example where V4.3 picks a2 over a1:
    //       U_k(pol) = [24, 0, 12]
    //       U_k(a1)  = [23, 29, 26] (mean=26.0, strictly > a2 on k=1,2 and > a2 on mean by +4.0!)
    //       U_k(a2)  = [22.9, 20.9, 21.9]? No: a2 - pol = [10, 10, 10] => U_k(a2) = [34, 10, 22]!
    //       Then U_k(a1) = [35, 35, 35] vs U_k(a2) = [34, 10, 22]:
    //         a1 > a2 on ALL 3 critics ([+1, +25, +13])!
    //         a1 - pol = [11, 35, 23] -> mu=23.0, std=9.798 -> at lam=1.4: rank = 23 - 13.717 = 9.283
    //         a2 - pol = [10, 10, 10] -> mu=10.0, std=0.000 -> at lam=1.4: rank = 10.000 > 9.283!!
    //       V4.3 picks STRICTLY DOMINATED a2 (`rank=10.0 > 9.283`), while V4.4-U3 computes
    //       a1 - a2 = [1, 25, 13] -> mu=13.0, std=9.798 -> a1 beats a2 directly AND a2 - a1 = [-1,-25,-13] -> -26.7!
    let mut s_pol = ChallengeState::new(&data, 1); s_pol.round = 1;
    let mut s_a1 = ChallengeState::new(&data, 1);  s_a1.round = 99;
    let mut s_a2 = ChallengeState::new(&data, 1);  s_a2.round = 50;
    let mut ob = [0.0f32; OBS_DIM];
    s_pol.write_obs(&data, &mut ob); let h_pol = obs_hash128(&ob);
    s_a1.write_obs(&data, &mut ob);  let h_a1 = obs_hash128(&ob);
    s_a2.write_obs(&data, &mut ob);  let h_a2 = obs_hash128(&ob);
    assert!(h_pol != h_a1 && h_a1 != h_a2 && h_pol != h_a2);

    #[derive(Copy, Clone)]
    struct HashTagBackend { h_pol: u128, h_a1: u128, h_a2: u128 }
    impl SearchBackend for HashTagBackend {
        fn ensemble_k(self) -> usize { 3 }
        fn eval_ensemble_rows(self, obs: &[f32], n: usize, k: usize, out_rows: &mut [[f32; 6]]) {
            for i in 0..n {
                let h = obs_hash128(&obs[i * OBS_DIM..(i + 1) * OBS_DIM]);
                let pc = if h == self.h_pol {
                    [0.96, 0.00, 0.48] // pol: U=[24, 0, 12]
                } else if h == self.h_a1 {
                    [1.40, 1.40, 1.40] // a1:  U=[35, 35, 35] (strictly dominates a2 on ALL 3 critics!)
                } else if h == self.h_a2 {
                    [1.36, 0.40, 0.88] // a2:  U=[34, 10, 22] (correlated with noisy pol!)
                } else {
                    panic!("unexpected leaf hash")
                };
                for m in 0..k {
                    out_rows[i * k + m] = [0.0, 0.0, pc[m], 0.0, 0.0, 0.0];
                }
            }
        }
        fn infer_actor_one_tls(self, _o: &[f32], _m: &[bool], _lp: &mut [f32]) {}
        fn infer_batch_actor_seq(self, _o: &[f32], _m: &[bool], _b: usize, _lp: &mut [f32]) {}
        fn infer_batch_critic_seq(self, _o: &[f32], _b: usize, _v: &mut [f32], _r: &mut [f32], _c: &mut [f32], _d: &mut [f32]) {}
    }
    let hbe = HashTagBackend { h_pol, h_a1, h_a2 };

    let mut root_st = ChallengeState::new(&data, 1);
    root_st.lp = 0;
    root_st.round = 1;
    let mut mask = [false; NUM_ACTIONS];
    mask[2] = true; mask[5] = true; mask[6] = true;
    let mut root_lp = [-10.0f32; NUM_ACTIONS];
    root_lp[2] = 0.0; // pol = 2
    root_lp[5] = -2.0; // a1 = 5
    root_lp[6] = -1.0; // a2 = 6
    let ctx = RootCtx::from_state(&data, &root_st);
    let make_branches = || vec![
        (2, SearchNode::Leaf(0, 1.0)),
        (5, SearchNode::Leaf(1, 1.0)),
        (6, SearchNode::Leaf(2, 1.0)),
    ];
    let leaf_vec = vec![s_pol, s_a1, s_a2];
    let mut c1 = LeafCache::new();
    let opt_v43 = V43Opt { deep_early: true, lam_lp0: 1.4, all_pairs_lcb: false, ..V43Opt::default() };
    let (act43, _) = pick_best_from_nodes_ensemble(
        &data, hbe, &root_st, ctx, &mask, &root_lp,
        make_branches(), leaf_vec.clone(), &[], &mut c1, opt_v43,
    );
    // V4.3 falls for the noisy-pol trap and picks strictly dominated a2 (6)!
    assert_eq!(act43, 6);

    let mut c2 = LeafCache::new();
    let opt_v44 = V43Opt { deep_early: true, lam_lp0: 1.4, all_pairs_lcb: true, ..V43Opt::default() };
    let (act44, _) = pick_best_from_nodes_ensemble(
        &data, hbe, &root_st, ctx, &mask, &root_lp,
        make_branches(), leaf_vec, &[], &mut c2, opt_v44,
    );
    // V4.4-U3 all-pairs direct cancellation rejects the noisy-pol distortion and picks dominant a1 (5)!
    assert_eq!(act44, 5);
}

#[test]
fn test_v45_fam_reroll_bellman_and_shop_ensemble_lcb() {
    // 1. V4.5-U1: Exact finite-gold multi-reroll Bellman DP strictly beats 1-step expectation
    //    when extra rerolls are affordable, and monotonically decreases as coin_slope grows.
    let probs = [0.5f32, 0.5];
    let utils = [0.2f32, 0.9]; // 1-step mean = 0.55
    let costs = [100i32, 100];
    let v_0 = exact_fam_reroll_bellman(&probs, &utils, &costs, 300, 0.0, 0);
    let v_free = exact_fam_reroll_bellman(&probs, &utils, &costs, 300, 0.0, 3);
    let v_costly = exact_fam_reroll_bellman(&probs, &utils, &costs, 300, 0.002, 3);
    let v_prohibitive = exact_fam_reroll_bellman(&probs, &utils, &costs, 300, 0.01, 3);
    let v_broke = exact_fam_reroll_bellman(&probs, &utils, &costs, 50, 0.0, 3);
    assert!((v_0 - 0.55).abs() < 1e-6);
    assert!(v_free > 0.80, "3 free extra rerolls must lift expectation > 0.80, got {v_free}");
    assert!(v_free > v_costly && v_costly > v_0, "moderate coin shadow price keeps positive option value");
    assert!((v_prohibitive - v_0).abs() < 1e-6, "prohibitive coin shadow price collapses to 1-step");
    assert!((v_broke - v_0).abs() < 1e-6, "insufficient coins for next reroll collapses to 1-step");

    // 2. V4.5-U3: SoulShop K-Critic ensemble conservative LCB safely preserves incumbent
    //    when critics tie, and routes through full K-Critic ensemble evaluation cleanly.
    let data = GameData::load_embedded().expect("embedded GameData");
    let mut shop = ChallengeState::new(&data, 7);
    shop.phase = Phase::SoulShop;
    shop.round = 3;
    shop.lp = 0;
    shop.coins = 500;
    shop.shop_is_lose = false;
    shop.shop_offers = [Some(0), Some(1), None];
    let mut mask = [false; NUM_ACTIONS];
    shop.legal_action_mask(&data, &mut mask);
    let mut lp = [-5.0f32; NUM_ACTIONS];
    lp[Action::LeaveSoulShop.to_index()] = 0.0;

    #[derive(Clone, Copy)]
    struct ShopEnsBackend;
    impl SearchBackend for ShopEnsBackend {
        fn ensemble_k(self) -> usize { 3 }
        fn eval_ensemble_rows(self, _obs: &[f32], n: usize, k: usize, out_rows: &mut [[f32; 6]]) {
            for i in 0..n {
                for m in 0..k {
                    out_rows[i * k + m] = [0.0, 0.0, 0.50, 0.0, 0.0, 0.0];
                }
            }
        }
        fn infer_actor_one_tls(self, _o: &[f32], _m: &[bool], _lp: &mut [f32]) {}
        fn infer_batch_actor_seq(self, _o: &[f32], _m: &[bool], _b: usize, _lp: &mut [f32]) {}
        fn infer_batch_critic_seq(self, _o: &[f32], _b: usize, _v: &mut [f32], _r: &mut [f32], _c: &mut [f32], _d: &mut [f32]) {}
    }
    let opt45 = V43Opt::v45_full();
    assert!(opt45.v45_upgrades && opt45.complementary_coverage && opt45.all_pairs_lcb);
    let _g = RestoreV43(V43.with(|c| c.replace(Some(opt45))));
    let mut cache = LeafCache::new();
    let (act, _) = search_soul_shop(&data, ShopEnsBackend, &shop, &mask, &lp, &mut cache, None);
    assert_eq!(act, Action::LeaveSoulShop.to_index());
}
