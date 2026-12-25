//! Multi-threaded batched MKL policy rollout collector, MC Critic target builder,
//! Uniform Exploring Starts, bust-tail state harvester, and Track-B Cliff benchmark helpers.
//! Mirrors upstream `pukey-ai` (`3c5293d`, MIT OR Apache-2.0).

use std::collections::VecDeque;

use std::sync::atomic::{AtomicUsize, Ordering};

use pukey_engine::cpu_infer::CpuNet;
use pukey_engine::select_greedy_action_canonical;
use pukey_sim::{Action, ChallengeState, GameData, NUM_ACTIONS, OBS_DIM, Phase, ROUND_TURN_GAMMA, Rng};
use rayon::prelude::*;

use crate::gpu_batcher::{ActorBackend, ActorGpuBatcher, ActorWorkerExitGuard};
use crate::snapshot_bank::MIN_MILESTONE_REWIND_ROUND;

pub const ROUND_HEAD_STRIDE1_STEPS: usize = 16;
pub const ROUND_CRISIS_TAIL: usize = 128;
pub const MAX_ROUND_REPEAT: usize = 12;

#[derive(Clone, Copy)]
struct ExplorePlan {
    target_round: usize,
    shop_only: bool,
    skip_choices: usize,
    perturbed: bool,
    post_steps: usize,
    rng_seed: u64,
}

struct McTraceStep {
    gamma: f32,
    obs_slot: Option<usize>,
    round: u8,
    eff_turn: u16,
    win_turn: u16,
    rounds_cleared: u8,
    busts_so_far: u16,
    round_cleared: bool,
    player_busted: bool,
    done: bool,
    cleared: bool,
}

struct PolEpState {
    st: ChallengeState,
    round_start_snap: ChallengeState,
    round_history: VecDeque<ChallengeState>,
    round_actions: Vec<usize>,
    prev_win_shops: Vec<ChallengeState>,
    cur_win_shops: Vec<ChallengeState>,
    bust_rounds: Vec<usize>,
    harvested: Vec<ChallengeState>,
    hindsight: Vec<ChallengeState>,
    bank_crisis: Vec<ChallengeState>,
    bank_rewinds: Vec<ChallengeState>,
    bank_survivals: Vec<ChallengeState>,
    mc_obs: Vec<f32>,
    mc_trace: Vec<McTraceStep>,
    explore: Option<ExplorePlan>,
    is_bank: bool,
    step_count: usize,
    round_step_count: usize,
    cleared: bool,
    step_obs: [f32; OBS_DIM],
    step_mask: [bool; NUM_ACTIONS],
    legal_count: usize,
}

impl PolEpState {
    fn new_fresh(data: &GameData, seed: u64, explore: Option<ExplorePlan>) -> Self {
        let st = ChallengeState::new(data, seed);
        Self {
            round_start_snap: st.clone(),
            st,
            round_history: VecDeque::with_capacity(16),
            round_actions: Vec::with_capacity(64),
            prev_win_shops: Vec::new(),
            cur_win_shops: Vec::new(),
            bust_rounds: Vec::with_capacity(4),
            harvested: Vec::new(),
            hindsight: Vec::new(),
            bank_crisis: Vec::new(),
            bank_rewinds: Vec::new(),
            bank_survivals: Vec::new(),
            mc_obs: Vec::new(),
            mc_trace: Vec::with_capacity(256),
            explore,
            is_bank: false,
            step_count: 0,
            round_step_count: 0,
            cleared: false,
            step_obs: [0.0; OBS_DIM],
            step_mask: [false; NUM_ACTIONS],
            legal_count: 0,
        }
    }

    fn new_bank(st: ChallengeState) -> Self {
        Self {
            round_start_snap: st.clone(),
            st,
            round_history: VecDeque::new(),
            round_actions: Vec::with_capacity(64),
            prev_win_shops: Vec::new(),
            cur_win_shops: Vec::new(),
            bust_rounds: Vec::with_capacity(4),
            harvested: Vec::new(),
            hindsight: Vec::new(),
            bank_crisis: Vec::new(),
            bank_rewinds: Vec::new(),
            bank_survivals: Vec::new(),
            mc_obs: Vec::new(),
            mc_trace: Vec::with_capacity(256),
            explore: None,
            is_bank: true,
            step_count: 0,
            round_step_count: 0,
            cleared: false,
            step_obs: [0.0; OBS_DIM],
            step_mask: [false; NUM_ACTIONS],
            legal_count: 0,
        }
    }
}

fn make_explore_plan(hazard: Option<[f32;6]>, idx: usize, n_clean: usize, base_seed: u64) -> Option<ExplorePlan> {
    if idx < n_clean {
        return None;
    }
    let e_idx = idx - n_clean;
    let mut r = Rng::new(base_seed ^ ((idx as u64).wrapping_add(1).wrapping_mul(0xd6e8_feb8_6659_fd93)));
    let shop_only = e_idx.is_multiple_of(2);
    let max_r=if shop_only {98} else {99};
    let target_round=if let Some(q)=hazard {
        let (lo,hi)=pukey_sim::BANDS[r.weighted_index(6,|i|q[i])];
        lo+r.gen_range(hi.min(max_r)-lo+1)
    } else {1+r.gen_range(max_r)};
    let skip_choices = if shop_only { 0 } else { r.gen_range(12) };
    Some(ExplorePlan {
        target_round,
        shop_only,
        skip_choices,
        perturbed: false,
        post_steps: 0,
        rng_seed: r.next_u64(),
    })
}

#[inline]
fn choose_pol_action(ep: &mut PolEpState, lp: &[f32]) -> (usize, bool) {
    let greedy = select_greedy_action_canonical(&ep.st, lp, &ep.step_mask);
    if let Some(plan) = ep.explore.as_mut()
        && !plan.perturbed
        && ep.legal_count > 1
        && ep.st.round >= plan.target_round
        && (!plan.shop_only || ep.st.phase == Phase::SoulShop)
    {
        if plan.skip_choices > 0 {
            plan.skip_choices -= 1;
            return (greedy, false);
        }
        let mut alt = [0usize; NUM_ACTIONS];
        let mut n_alt = 0usize;
        for (a, &ok) in ep.step_mask.iter().enumerate() {
            if ok && a != greedy {
                alt[n_alt] = a;
                n_alt += 1;
            }
        }
        if n_alt > 0 {
            let mut r = Rng::new(plan.rng_seed);
            let chosen = alt[r.gen_range(n_alt)];
            plan.perturbed = true;
            plan.post_steps = 0;
            return (chosen, true);
        }
    }
    (greedy, false)
}

fn replay_round_tail_on_bust(
    data: &GameData,
    round_start: &ChallengeState,
    round_actions: &[usize],
    cool_act: usize,
    out_harvested: &mut Vec<ChallengeState>,
) {
    let mut rep = round_start.clone();
    let mut mask = [false; NUM_ACTIONS];
    let mut cands = Vec::with_capacity(round_actions.len());
    for &act in round_actions {
        rep.legal_action_mask(data, &mut mask);
        let cnt = mask.iter().filter(|x| **x).count();
        if cnt > 1 {
            let fatal_cool = rep.phase == Phase::TrickPhase
                && rep.cool_off_would_self_destruct(data)
                && mask[cool_act];
            if !fatal_cool {
                cands.push(rep.clone());
            }
        }
        rep.step(data, act);
    }
    let start = cands.len().saturating_sub(ROUND_CRISIS_TAIL);
    out_harvested.extend(cands.drain(start..));
}

fn collect_rewind_snapshots(
    history: &VecDeque<ChallengeState>,
    cur_round: usize,
    out: &mut Vec<ChallengeState>,
) {
    let (mut near, mut far): (Option<&ChallengeState>, Option<&ChallengeState>) = (None, None);
    for snap in history {
        let delta = cur_round.saturating_sub(snap.round);
        if !snap.is_terminal() && snap.round >= MIN_MILESTONE_REWIND_ROUND && (3..=15).contains(&delta) {
            if far.is_none() {
                far = Some(snap);
            }
            near = Some(snap);
        }
    }
    if let Some(s) = near {
        out.push(s.clone());
    }
    if let Some(s) = far && near.is_none_or(|n| n.round != s.round) {
        out.push(s.clone());
    }
}

#[inline]
fn should_capture_mc(ep: &PolEpState, mc_stride: usize, is_perturb: bool) -> bool {
    if is_perturb {
        return false;
    }
    match ep.explore {
        None => {
            ep.round_step_count < ROUND_HEAD_STRIDE1_STEPS
                || ep.st.lp == 0
                || ep.st.phase == Phase::SoulShop
                || ep.step_count.is_multiple_of(mc_stride)
        }
        Some(plan) => {
            plan.perturbed
                && (plan.post_steps < ROUND_HEAD_STRIDE1_STEPS
                    || ep.round_step_count < ROUND_HEAD_STRIDE1_STEPS
                    || ep.st.lp == 0
                    || ep.st.phase == Phase::SoulShop
                    || ep.step_count.is_multiple_of(mc_stride))
        }
    }
}

fn step_pol_ep(
    data: &GameData,
    ep: &mut PolEpState,
    act: usize,
    is_perturb: bool,
    cool_act: usize,
    mc_stride: usize,
) {
    let gamma=ep.st.gamma_at_entry(true);
    let cur_round = ep.st.round;
    let eff_turn = ep.st.effective_turn_in_round();
    let win_turn = ep.st.turn_in_round;
    let rounds_cleared = ep.st.rounds_cleared() as u8;
    let busts_so_far = ep.st.total_busts;
    let is_unperturbed = ep.explore.is_none();
    let is_clean_fresh = !ep.is_bank && ep.explore.is_none();

    let obs_slot = if should_capture_mc(ep, mc_stride, is_perturb) {
        let s = ep.mc_obs.len() / OBS_DIM;
        ep.mc_obs.extend_from_slice(&ep.step_obs);
        Some(s)
    } else {
        None
    };

    if is_unperturbed {
        if ep.legal_count > 1
            && ep.st.phase == Phase::TrickPhase
            && ep.st.cool_off_would_self_destruct(data)
            && ep.step_mask[cool_act]
        {
            ep.harvested.push(ep.st.clone());
        }
        if ep.legal_count > 1 && ep.st.phase == Phase::SoulShop && !ep.st.shop_is_lose {
            ep.cur_win_shops.push(ep.st.clone());
        }
        ep.round_actions.push(act);
    }

    let res = ep.st.step(data, act);
    ep.cleared = res.cleared;
    ep.step_count += 1;
    ep.round_step_count += 1;
    if let Some(plan) = ep.explore.as_mut()
        && plan.perturbed
        && !is_perturb
    {
        plan.post_steps += 1;
    }

    if is_unperturbed || ep.explore.is_some_and(|p| p.perturbed && !is_perturb) {
        ep.mc_trace.push(McTraceStep {
            gamma,
            obs_slot,
            round: cur_round.min(99) as u8,
            eff_turn,
            win_turn,
            rounds_cleared,
            busts_so_far,
            round_cleared: res.round_cleared,
            player_busted: res.player_busted,
            done: res.done,
            cleared: res.cleared,
        });
    }

    if res.player_busted {
        if is_unperturbed {
            ep.bust_rounds.push(cur_round.min(99));
            if is_clean_fresh {
                if !ep.round_start_snap.is_terminal() {
                    ep.bank_crisis.push(ep.round_start_snap.clone());
                }
                if let Some(shop_st) = ep.prev_win_shops.last()
                    && !shop_st.is_terminal()
                {
                    ep.bank_crisis.push(shop_st.clone());
                }
                collect_rewind_snapshots(&ep.round_history, cur_round, &mut ep.bank_rewinds);
            }
            ep.harvested.append(&mut ep.prev_win_shops);
            if is_clean_fresh && res.done && !res.cleared && cur_round <= 14 {
                // V4.2 Hindsight Search Replay: capture the last 6 multi-choice decisions right
                // before a fatal R1-R14 death for forced-L2 99-round global rescue verification.
                let mut hs_buf = Vec::new();
                replay_round_tail_on_bust(data, &ep.round_start_snap, &ep.round_actions, cool_act, &mut hs_buf);
                let tail_start = hs_buf.len().saturating_sub(6);
                ep.hindsight.extend(hs_buf.iter().skip(tail_start).cloned());
                ep.harvested.extend(hs_buf);
            } else {
                replay_round_tail_on_bust(data, &ep.round_start_snap, &ep.round_actions, cool_act, &mut ep.harvested);
            }
            ep.round_start_snap = ep.st.clone();
            ep.round_actions.clear();
        }
        ep.round_step_count = 0;
    } else if res.round_advanced {
        if is_unperturbed {
            std::mem::swap(&mut ep.prev_win_shops, &mut ep.cur_win_shops);
            ep.cur_win_shops.clear();
            ep.round_start_snap = ep.st.clone();
            ep.round_actions.clear();
            if is_clean_fresh && !ep.st.is_terminal() {
                if ep.round_history.len() >= 16 {
                    ep.round_history.pop_front();
                }
                ep.round_history.push_back(ep.st.clone());
                if ep.st.round >= 5 && (ep.st.round.is_multiple_of(10) || ep.st.lp == 0) {
                    ep.bank_survivals.push(ep.st.clone());
                }
            }
        }
        ep.round_step_count = 0;
    }
}

fn fast_forward_pol_ep(data: &GameData, ep: &mut PolEpState, cool_act: usize, mc_stride: usize) {
    while !ep.st.is_terminal() {
        ep.st.legal_action_mask(data, &mut ep.step_mask);
        let (mut cnt, mut first) = (0usize, 0usize);
        for (i, &ok) in ep.step_mask.iter().enumerate() {
            if ok {
                if cnt == 0 {
                    first = i;
                }
                cnt += 1;
                if cnt > 1 {
                    break;
                }
            }
        }
        ep.legal_count = cnt;
        if cnt > 1 {
            ep.st.write_obs(data, &mut ep.step_obs);
            return;
        }
        if should_capture_mc(ep, mc_stride, false) {
            ep.st.write_obs(data, &mut ep.step_obs);
        }
        step_pol_ep(data, ep, first, false, cool_act, mc_stride);
    }
}

pub struct McDataset {
    pub obs_chunks: Vec<Vec<f32>>,
    pub obs_loc: Vec<(u32, u32)>,
    pub ret: Vec<f32>,
    pub round_win: Vec<f32>,
    pub run_clear: Vec<f32>,
    pub end05: Vec<f32>,
    pub run_nd: Vec<f32>,
    pub round: Vec<u8>,
    pub bust_round_counts: [usize; 100],
    pub fail_rounds: Vec<usize>,
}

impl Default for McDataset {
    fn default() -> Self {
        Self {
            obs_chunks: Vec::new(),
            obs_loc: Vec::new(),
            ret: Vec::new(),
            round_win: Vec::new(),
            run_clear: Vec::new(),
            end05: Vec::new(),
            run_nd: Vec::new(),
            round: Vec::new(),
            bust_round_counts: [0; 100],
            fail_rounds: Vec::new(),
        }
    }
}

impl McDataset {
    pub fn len(&self) -> usize {
        self.ret.len()
    }

    pub fn extend(&mut self, other: McDataset) {
        let off = self.obs_chunks.len() as u32;
        self.obs_chunks.extend(other.obs_chunks);
        self.obs_loc.extend(other.obs_loc.into_iter().map(|(c, s)| (c + off, s)));
        self.ret.extend_from_slice(&other.ret);
        self.round_win.extend_from_slice(&other.round_win);
        self.run_clear.extend_from_slice(&other.run_clear);
        self.end05.extend_from_slice(&other.end05);
        self.run_nd.extend_from_slice(&other.run_nd);
        self.round.extend_from_slice(&other.round);
        for (d, s) in self.bust_round_counts.iter_mut().zip(other.bust_round_counts) {
            *d += s;
        }
        self.fail_rounds.extend(other.fail_rounds);
    }

    pub fn p75_fail_round(&self) -> Option<usize> {
        if self.fail_rounds.is_empty() {
            return None;
        }
        let mut s = self.fail_rounds.clone();
        s.sort_unstable();
        Some(s[((s.len() * 3) / 4).min(s.len() - 1)])
    }
}

pub struct CollectedPolData {
    pub clean_count: usize,
    pub harvested: Vec<ChallengeState>,
    pub hindsight: Vec<ChallengeState>,
    pub mc: McDataset,
    pub pol_col_clr: f64,
    pub pol_col_nd: f64,
    pub explore_eps: usize,
    pub bank_crisis: Vec<ChallengeState>,
    pub bank_rewinds: Vec<ChallengeState>,
    pub bank_survivals: Vec<ChallengeState>,
}

pub enum RolloutBatchSpec<'a> {
    Fresh { episodes: usize, base_seed: u64 },
    Bank(&'a [(ChallengeState, u64)]),
}

pub fn collect_policy_episodes_batched(
    data: &GameData,
    net: &CpuNet,
    spec: RolloutBatchSpec<'_>,
    lp_gamma: bool, hazard: Option<[f32;6]>,
) -> CollectedPolData {
    collect_policy_episodes_with_backend(data, net, spec, lp_gamma, hazard, 0, None)
}

pub fn collect_policy_episodes_with_backend<B: ActorBackend>(
    data: &GameData,
    backend: B,
    spec: RolloutBatchSpec<'_>,
    lp_gamma: bool,
    hazard: Option<[f32; 6]>,
    n_workers: usize,
    batcher: Option<&ActorGpuBatcher>,
) -> CollectedPolData {
    let total_eps = match spec {
        RolloutBatchSpec::Fresh { episodes, .. } => episodes,
        RolloutBatchSpec::Bank(st) => st.len(),
    };
    if total_eps == 0 {
        return CollectedPolData {
            clean_count: 0,
            harvested: Vec::new(),
            hindsight: Vec::new(),
            mc: McDataset::default(),
            pol_col_clr: 0.0,
            pol_col_nd: 0.0,
            explore_eps: 0,
            bank_crisis: Vec::new(),
            bank_rewinds: Vec::new(),
            bank_survivals: Vec::new(),
        };
    }
    let cool_act = Action::UseCoolOff.to_index();
    let mc_stride: usize = if total_eps >= 1000 { 8 } else { 4 };
    let run_chunk = |start: usize, count: usize| -> Vec<(usize, PolEpState)> {
        let mut eps: Vec<PolEpState> = (0..count)
            .map(|j| {
                let idx = start + j;
                match spec {
                    RolloutBatchSpec::Fresh { episodes, base_seed } => {
                        let n_ex = if episodes >= 10 { episodes / 5 } else { 0 };
                        let n_cln = episodes - n_ex;
                        PolEpState::new_fresh(
                            data,
                            base_seed + idx as u64,
                            make_explore_plan(hazard, idx, n_cln, base_seed),
                        )
                    }
                    RolloutBatchSpec::Bank(states) => PolEpState::new_bank(states[idx].0.clone()),
                }
            })
            .collect();
        let mut active = Vec::with_capacity(count);
        let mut obs_buf = vec![0.0f32; count * OBS_DIM];
        let mut mask_buf = vec![false; count * NUM_ACTIONS];
        let mut lp_buf = vec![0.0f32; count * NUM_ACTIONS];

        for ep in &mut eps {
            fast_forward_pol_ep(data, ep, cool_act, mc_stride);
        }
        loop {
            active.clear();
            for (i, ep) in eps.iter().enumerate() {
                if !ep.st.is_terminal() {
                    let slot = active.len();
                    active.push(i);
                    obs_buf[slot * OBS_DIM..(slot + 1) * OBS_DIM].copy_from_slice(&ep.step_obs);
                    mask_buf[slot * NUM_ACTIONS..(slot + 1) * NUM_ACTIONS]
                        .copy_from_slice(&ep.step_mask);
                }
            }
            let k = active.len();
            if k == 0 {
                break;
            }
            backend.infer_batch_actor(
                &obs_buf[..k * OBS_DIM],
                &mask_buf[..k * NUM_ACTIONS],
                k,
                &mut lp_buf[..k * NUM_ACTIONS],
            );
            for slot in 0..k {
                let i = active[slot];
                let (act, is_p) = choose_pol_action(
                    &mut eps[i],
                    &lp_buf[slot * NUM_ACTIONS..(slot + 1) * NUM_ACTIONS],
                );
                step_pol_ep(data, &mut eps[i], act, is_p, cool_act, mc_stride);
                fast_forward_pol_ep(data, &mut eps[i], cool_act, mc_stride);
            }
        }
        eps.into_iter().enumerate().map(move |(j, ep)| (start + j, ep)).collect()
    };

    let mut indexed_eps: Vec<(usize, PolEpState)> = if let Some(b) = batcher {
        let nw_req = n_workers.max(1);
        let chunk_sz = ((total_eps + nw_req - 1) / nw_req).clamp(1, 32);
        let n_chunks = (total_eps + chunk_sz - 1) / chunk_sz;
        let nw = nw_req.min(n_chunks).max(1);
        b.begin_phase(nw);
        let next_chunk = AtomicUsize::new(0);
        (0..nw)
            .into_par_iter()
            .flat_map(|_| {
                let _guard = ActorWorkerExitGuard::new(b);
                let mut local = Vec::new();
                loop {
                    let c = next_chunk.fetch_add(1, Ordering::Relaxed);
                    if c >= n_chunks {
                        break;
                    }
                    let start = c * chunk_sz;
                    let count = (total_eps - start).min(chunk_sz);
                    local.extend(run_chunk(start, count));
                }
                local
            })
            .collect()
    } else {
        let n_threads = rayon::current_num_threads().max(1);
        let chunk_sz = ((total_eps + n_threads - 1) / n_threads).clamp(1, 32);
        let n_chunks = (total_eps + chunk_sz - 1) / chunk_sz;
        (0..n_chunks)
            .into_par_iter()
            .flat_map(|c| {
                let start = c * chunk_sz;
                let count = (total_eps - start).min(chunk_sz);
                run_chunk(start, count)
            })
            .collect()
    };

    indexed_eps.sort_unstable_by_key(|(idx, _)| *idx);
    let eps: Vec<PolEpState> = indexed_eps.into_iter().map(|(_, ep)| ep).collect();
    let clean_cnt = eps.iter().filter(|e| !e.is_bank && e.explore.is_none()).count();
    let explore_eps = eps.iter().filter(|e| !e.is_bank && e.explore.is_some_and(|p| p.perturbed)).count();
    let clr_cnt = eps.iter().filter(|e| !e.is_bank && e.explore.is_none() && e.cleared).count();
    let zd_cnt = eps.iter().filter(|e| !e.is_bank && e.explore.is_none() && e.cleared && e.st.total_busts == 0).count();

    struct Part {
        end05: f32,
        obs: Vec<f32>,
        slots: Vec<u32>,
        ret: Vec<f32>,
        yr: Vec<f32>,
        yc: Vec<f32>,
        ynd: Vec<f32>,
        round: Vec<u8>,
        harv: Vec<ChallengeState>,
        hindsight: Vec<ChallengeState>,
        crisis: Vec<ChallengeState>,
        rewinds: Vec<ChallengeState>,
        survs: Vec<ChallengeState>,
        busts: Vec<usize>,
        fail_r: Option<usize>,
    }
    let parts: Vec<Part> = eps
        .into_par_iter()
        .map(|ep| {
            let is_clean = !ep.is_bank && ep.explore.is_none();
            let n = ep.mc_obs.len() / OBS_DIM;
            let (mut slots, mut ret, mut yr, mut yc, mut ynd, mut round) = (
                Vec::with_capacity(n), Vec::with_capacity(n), Vec::with_capacity(n),
                Vec::with_capacity(n), Vec::with_capacity(n), Vec::with_capacity(n),
            );
            let final_rc = ep.st.rounds_cleared();
            let final_busts = ep.st.total_busts;
            let clr_y = if ep.cleared { 1.0f32 } else { 0.0f32 };
            let mut win_turn: Option<u16> = None;
            for step in ep.mc_trace.iter().rev() {
                if step.cleared || step.round_cleared {
                    win_turn = Some(step.win_turn);
                } else if step.player_busted || step.done {
                    win_turn = None;
                }
                if let Some(sl) = step.obs_slot {
                    let r_y = match win_turn {
                        Some(wt) => (if lp_gamma {step.gamma} else {ROUND_TURN_GAMMA}).powi(wt.saturating_sub(step.eff_turn) as i32),
                        None => 0.0,
                    };
                    let nd_y = if ep.cleared && final_busts == step.busts_so_far { 1.0 } else { 0.0 };
                    slots.push(sl as u32);
                    ret.push(final_rc.saturating_sub(step.rounds_cleared as usize) as f32);
                    yr.push(r_y);
                    yc.push(clr_y);
                    ynd.push(nd_y);
                    round.push(step.round);
                }
            }
            Part {
                end05: ep.st.ended_by_trip as u8 as f32,
                obs: ep.mc_obs,
                slots,
                ret,
                yr,
                yc,
                ynd,
                round,
                harv: ep.harvested,
                hindsight: ep.hindsight,
                crisis: ep.bank_crisis,
                rewinds: ep.bank_rewinds,
                survs: ep.bank_survivals,
                busts: ep.bust_rounds,
                fail_r: (is_clean && !ep.cleared).then(|| ep.st.round.min(99)),
            }
        })
        .collect();

    let mut mc = McDataset::default();
    let (mut harvested, mut hindsight, mut bank_crisis, mut bank_rewinds, mut bank_survivals) =
        (Vec::new(), Vec::new(), Vec::new(), Vec::new(), Vec::new());
    for p in parts {
        if !p.slots.is_empty() {
            let ci = mc.obs_chunks.len() as u32;
            mc.obs_chunks.push(p.obs);
            for sl in p.slots {
                mc.obs_loc.push((ci, sl));
            }
            mc.ret.extend_from_slice(&p.ret);
            mc.round_win.extend_from_slice(&p.yr);
            mc.run_clear.extend_from_slice(&p.yc);
            mc.end05.extend(std::iter::repeat_n(p.end05,p.ynd.len()));
            mc.run_nd.extend_from_slice(&p.ynd);
            mc.round.extend_from_slice(&p.round);
        }
        harvested.extend(p.harv);
        hindsight.extend(p.hindsight);
        bank_crisis.extend(p.crisis);
        bank_rewinds.extend(p.rewinds);
        bank_survivals.extend(p.survs);
        for br in p.busts {
            if br < mc.bust_round_counts.len() {
                mc.bust_round_counts[br] += 1;
            }
        }
        if let Some(fr) = p.fail_r {
            mc.fail_rounds.push(fr);
        }
    }
    CollectedPolData {
        clean_count: clean_cnt,
        harvested,
        hindsight,
        mc,
        pol_col_clr: (clr_cnt as f64) * 100.0 / (clean_cnt.max(1) as f64),
        pol_col_nd: (zd_cnt as f64) * 100.0 / (clean_cnt.max(1) as f64),
        explore_eps,
        bank_crisis,
        bank_rewinds,
        bank_survivals,
    }
}
