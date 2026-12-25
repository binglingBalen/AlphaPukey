pub mod advisor;
pub mod cpu_infer;
pub mod search;

use anyhow::{Result, bail};
use pukey_sim::{GLOBAL_DIM, OFFER_DIM, SLOT_DIM};

pub const MAX_PUKEY_BYTES: u64 = 512 * 1024 * 1024;

#[derive(Debug, Clone, Copy, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
pub struct ModelArch {
    pub hidden_dim: i64,
    pub entity_dim: i64,
    pub attn_heads: i64,
    pub token_ffn_dim: i64,
    pub entity_head_hidden: i64,
    pub critic_head_hidden: i64,
    pub moe_experts: i64,
    pub moe_expert_dim: i64,
}

impl ModelArch {
    pub const STUDENT_256: Self = Self {
        hidden_dim: 256,
        entity_dim: 64,
        attn_heads: 4,
        token_ffn_dim: 128,
        entity_head_hidden: 64,
        critic_head_hidden: 128,
        moe_experts: 4,
        moe_expert_dim: 64,
    };

    pub const TEACHER_512: Self = Self {
        hidden_dim: 512,
        entity_dim: 128,
        attn_heads: 8,
        token_ffn_dim: 256,
        entity_head_hidden: 128,
        critic_head_hidden: 256,
        moe_experts: 4,
        moe_expert_dim: 128,
    };

    #[inline]
    pub const fn head_dim(self) -> i64 {
        self.entity_dim / self.attn_heads
    }

    #[inline]
    pub const fn moe_spec_dim(self) -> i64 {
        self.moe_experts * self.moe_expert_dim
    }

    #[inline]
    pub const fn moe_total_dim(self) -> i64 {
        self.hidden_dim + self.moe_spec_dim()
    }

    #[inline]
    pub const fn trunk_in_dim(self) -> i64 {
        GLOBAL_DIM as i64 + 5 * self.entity_dim
    }

    pub fn validate(self) -> Result<()> {
        if self.hidden_dim <= 0
            || self.entity_dim <= 0
            || self.attn_heads <= 0
            || self.token_ffn_dim <= 0
            || self.entity_head_hidden <= 0
            || self.critic_head_hidden <= 0
            || self.moe_experts <= 0
            || self.moe_expert_dim <= 0
        {
            bail!("all ModelArch dimensions must be > 0, got {self:?}");
        }
        if self.entity_dim > 512 {
            bail!("entity_dim {} exceeds max 512", self.entity_dim);
        }
        if self.hidden_dim > 2048 {
            bail!("hidden_dim {} exceeds max 2048", self.hidden_dim);
        }
        if self.attn_heads > 16 {
            bail!("attn_heads {} exceeds max 16", self.attn_heads);
        }
        if self.entity_dim % self.attn_heads != 0 {
            bail!(
                "entity_dim {} must be divisible by attn_heads {}",
                self.entity_dim,
                self.attn_heads
            );
        }
        if self.head_dim() > 64 {
            bail!("head_dim {} exceeds max 64", self.head_dim());
        }
        if self.token_ffn_dim > 4096 {
            bail!("token_ffn_dim {} exceeds max 4096", self.token_ffn_dim);
        }
        if self.entity_head_hidden > 1024 {
            bail!(
                "entity_head_hidden {} exceeds max 1024",
                self.entity_head_hidden
            );
        }
        if self.critic_head_hidden > 2048 {
            bail!(
                "critic_head_hidden {} exceeds max 2048",
                self.critic_head_hidden
            );
        }
        if self.moe_experts > 16 {
            bail!("moe_experts {} exceeds max 16", self.moe_experts);
        }
        if self.hidden_dim % self.moe_expert_dim != 0 {
            bail!(
                "hidden_dim {} must be divisible by moe_expert_dim {}",
                self.hidden_dim,
                self.moe_expert_dim
            );
        }
        Ok(())
    }

    pub fn expected_pukey_bytes(self) -> Result<usize> {
        self.validate()?;
        let total = self
            .expected_pukey_bytes_u64()
            .ok_or_else(|| anyhow::anyhow!("expected .pukey size overflow for {self:?}"))?;
        if total > MAX_PUKEY_BYTES {
            bail!(
                "expected .pukey size {total} bytes exceeds max {MAX_PUKEY_BYTES} bytes for {self:?}"
            );
        }
        Ok(usize::try_from(total)?)
    }

    fn expected_pukey_bytes_u64(self) -> Option<u64> {
        let hd = u64::try_from(self.hidden_dim).ok()?;
        let ed = u64::try_from(self.entity_dim).ok()?;
        let ffn_d = u64::try_from(self.token_ffn_dim).ok()?;
        let eh = u64::try_from(self.entity_head_hidden).ok()?;
        let ch = u64::try_from(self.critic_head_hidden).ok()?;
        let n_exp = u64::try_from(self.moe_experts).ok()?;
        let exp_d = u64::try_from(self.moe_expert_dim).ok()?;
        let moe_d = n_exp.checked_mul(exp_d).and_then(|s| hd.checked_add(s))?;
        let cat_d = (GLOBAL_DIM as u64).checked_add(ed.checked_mul(5)?)?;
        let nb = u64::try_from(NUM_VALUE_BINS).ok()?;

        let linear = |in_d: u64, out_d: u64| -> Option<u64> {
            let weights = in_d.checked_mul(out_d)?;
            let elems = weights.checked_add(out_d)?;
            8u64.checked_add(elems.checked_mul(4)?)
        };
        let ln = |d: u64| -> Option<u64> { 4u64.checked_add(d.checked_mul(8)?) };

        let moe_bytes = ln(hd)?
            .checked_add(linear(hd, n_exp)?)?
            .checked_add(linear(hd, moe_d)?)?
            .checked_add(linear(moe_d, hd)?)?;

        let trunk_bytes = linear(GLOBAL_DIM as u64, ed)?
            .checked_add(linear(SLOT_DIM as u64, ed)?)?
            .checked_add(linear(OFFER_DIM as u64, ed)?)?
            .checked_add(ln(ed)?)?
            .checked_add(linear(ed, ed.checked_mul(3)?)?)?
            .checked_add(linear(ed, ed)?)?
            .checked_add(ln(ed)?)?
            .checked_add(linear(ed, ffn_d)?)?
            .checked_add(linear(ffn_d, ed)?)?
            .checked_add(linear(cat_d, hd)?)?
            .checked_add(moe_bytes.checked_mul(2)?)?
            .checked_add(ln(hd)?)?;

        let ent_in = hd.checked_add(ed)?;
        let actor_heads = linear(hd, 2)?
            .checked_add(linear(hd, 12)?)?
            .checked_add(linear(ent_in, eh)?)?
            .checked_add(linear(eh, 6)?)?
            .checked_add(linear(hd, 15)?)?
            .checked_add(linear(hd, 2)?)?
            .checked_add(linear(hd, 2)?)?
            .checked_add(linear(ent_in, eh)?)?
            .checked_add(linear(eh, 1)?)?;

        let critic_heads = linear(hd, ch)?
            .checked_add(linear(ch, nb)?)?
            .checked_add(linear(hd, ch)?)?
            .checked_add(linear(ch, 3)?)?;

        let header_bytes = 8u64 + 4 + 14 * 4;
        let bin_center_bytes = nb.checked_mul(4)?;
        let csum_bytes = 8u64;

        header_bytes
            .checked_add(trunk_bytes.checked_mul(2)?)?
            .checked_add(actor_heads)?
            .checked_add(critic_heads)?
            .checked_add(bin_center_bytes)?
            .checked_add(csum_bytes)
    }
}

pub const NUM_VALUE_BINS: i64 = 65;
pub const VALUE_MIN: f32 = 0.0;
pub const VALUE_MAX: f32 = 99.0;
pub const BIN_WIDTH: f32 = (VALUE_MAX - VALUE_MIN) / ((NUM_VALUE_BINS - 1) as f32);
pub const HL_GAUSS_SIGMA: f32 = 0.75 * BIN_WIDTH;

/// Hierarchical 2-stage greedy selection on factorized log-probabilities:
/// picks the highest-probability action family across all active phases (e.g. each
/// `TrickPhase` family or `SoulShop` Buy vs Leave), then picks the best slot/offer within it.
pub fn select_greedy_action(log_probs: &[f32], mask: &[bool]) -> usize {
    let mut best_prob = -1.0f32;
    let mut best_act = 0usize;

    let mut check_group = |start: usize, len: usize| {
        let mut group_prob = 0.0f32;
        let mut group_best = usize::MAX;
        let mut group_best_lp = f32::NEG_INFINITY;
        for offset in 0..len {
            let idx = start + offset;
            if mask[idx] {
                let lp = log_probs[idx];
                group_prob += lp.exp();
                if lp > group_best_lp {
                    group_best_lp = lp;
                    group_best = idx;
                }
            }
        }
        if group_best != usize::MAX && group_prob > best_prob {
            best_prob = group_prob;
            best_act = group_best;
        }
    };

    for idx in 0..9 {
        check_group(idx, 1);
    }
    for fam in 0..5 {
        check_group(9 + fam * 3, 3);
    }
    for idx in 24..44 {
        check_group(idx, 1);
    }
    check_group(44, 3);
    check_group(47, 1);

    best_act
}

/// Canonicalize only genuine exact S_3 joint public symmetries (THEORY18-T2),
/// never near-tied distinct drinks or same-marginal non-symmetric joint beliefs.
pub fn canonical_member(state: &pukey_sim::ChallengeState, action: usize, mask: &[bool]) -> usize {
    if !(9..=26).contains(&action) {
        return action;
    }
    let base = action - action % 3;
    let slot = action - base;
    (base..action)
        .find(|&a| mask[a] && search::slots_are_equivalent(state, a - base, slot))
        .unwrap_or(action)
}

pub fn select_greedy_action_canonical(state: &pukey_sim::ChallengeState, lp: &[f32], mask: &[bool]) -> usize {
    canonical_member(state, select_greedy_action(lp,mask), mask)
}

/// Engineering selection rules, not a claim of family-wise significance.
pub fn promotion_status(plus:f64,minus:f64,nd_plus:f64,cliff_delta:Option<f64>)->i32 {
    if minus>=10. {-1}
    else if plus>=10. || (minus<2. && nd_plus>=10. && cliff_delta.is_some_and(|d|d>= -0.015)) {1}
    else {0}
}

pub fn hazard_weights(died:[usize;6],entered:[usize;6],alpha:f32,eps:f32)->[f32;6] {
    let h:[f32;6]=std::array::from_fn(|i| died[i] as f32 / entered[i].max(1) as f32 + eps);
    let sum=h.iter().sum::<f32>();
    h.map(|v|(1.-alpha)/6.+alpha*v/sum)
}

/// THEORY18-T3 + R1 damped anti-forgetting hazard weights:
/// Enforces minimum late-band floor (`late_floor` on bands 2..6) and EMA damping against
/// 2-cycle oscillation proven in THEORY18-T3 L2354.
pub fn hazard_weights_safe(
    died: [usize; 6],
    entered: [usize; 6],
    prev: Option<[f32; 6]>,
    late_floor: f32,
    damping: f32,
    alpha: f32,
    eps: f32,
) -> [f32; 6] {
    let raw = hazard_weights(died, entered, alpha, eps);
    let lf = late_floor.clamp(0.0, 0.24);
    let mut floored = raw;
    let mut extra_needed = 0.0f32;
    let mut surplus = 0.0f32;
    for i in 0..6 {
        let min_i = if i >= 2 { lf } else { 0.0 };
        if floored[i] < min_i {
            extra_needed += min_i - floored[i];
            floored[i] = min_i;
        } else {
            surplus += floored[i] - min_i;
        }
    }
    if extra_needed > 0.0 && surplus > 1e-12 {
        let scale = ((surplus - extra_needed).max(0.0)) / surplus;
        for i in 0..6 {
            let min_i = if i >= 2 { lf } else { 0.0 };
            if floored[i] > min_i {
                floored[i] = min_i + (floored[i] - min_i) * scale;
            }
        }
    }
    let mut out = if let Some(p) = prev {
        let d = damping.clamp(0.0, 1.0);
        std::array::from_fn(|i| d * p[i] + (1.0 - d) * floored[i])
    } else {
        floored
    };
    let s: f32 = out.iter().sum();
    if s > 0.0 {
        for v in &mut out {
            *v /= s;
        }
    }
    out
}

/// THEORY18-R1 L2414-2423 exact per-factor non-negative truncated relative retention lower bound.
/// Returns `None` on invalid inputs or zero reference survival (`H_i >= 1`, including `0/0`).
pub fn anti_forgetting_rel_lower_bound(h_ref: &[f64], deltas: &[f64]) -> Option<f64> {
    if h_ref.is_empty() || h_ref.len() != deltas.len() {
        return None;
    }
    let mut prod = 1.0f64;
    for (&h, &d) in h_ref.iter().zip(deltas.iter()) {
        if !h.is_finite() || !d.is_finite() || !(0.0..1.0).contains(&h) || d < 0.0 {
            return None;
        }
        let factor = (1.0 - d / (1.0 - h)).max(0.0);
        prod *= factor;
    }
    Some(prod)
}

#[test]
fn test_v4_hazard_curriculum_and_promotion_fsm(){
    let q=hazard_weights([240,23,3,0,1,2],[2000,1760,1737,1734,1734,1733],0.65,0.005);
    assert!((q.iter().sum::<f32>()-1.).abs()<1e-6 && (q[0]-0.546245).abs()<1e-6 && q[3]>0.);
    let qs = hazard_weights_safe([240,23,3,0,1,2],[2000,1760,1737,1734,1734,1733], Some([1.0/6.0;6]), 0.08, 0.5, 0.65, 0.005);
    assert!((qs.iter().sum::<f32>() - 1.0).abs() < 1e-6 && qs[2..6].iter().all(|&v| v >= 0.08 - 1e-6));
    // THEORY18-R1 counterexample: two bands with H=0.995, d=0.012 must yield 0.0 (never 1.91+).
    assert_eq!(anti_forgetting_rel_lower_bound(&[0.995, 0.995, 0.010, 0.0077], &[0.012; 4]), Some(0.0));
    assert_eq!(anti_forgetting_rel_lower_bound(&[1.0], &[0.0]), None);
    let norm = anti_forgetting_rel_lower_bound(&[0.1, 0.2], &[0.05, 0.04]).unwrap();
    assert!((norm - 323.0 / 360.0).abs() < 1e-12);
    assert_eq!(promotion_status(10.,1.,1.,None),1);
    assert_eq!(promotion_status(1.,10.,1.,None),-1);
    assert_eq!(promotion_status(1.,1.,1.,None),0);
    assert_eq!(promotion_status(1.,1.,10.,Some(-0.015)),1);
    assert_eq!(promotion_status(1.,2.,10.,Some(0.)),0);
    assert_eq!(promotion_status(1.,1.,10.,Some(-0.016)),0);
}
