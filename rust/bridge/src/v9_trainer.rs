//! Exact upstream V9 (`3c5293d`) multi-threaded PPO rollout, SnapshotBank, 4-head GAE,
//! per-phase advantage normalization, and round-stratified MC replay ring engine.

use std::collections::VecDeque;
use std::ffi::{CStr, c_char};
use std::path::Path;
use std::slice;

use pukey_sim::{ChallengeState, GameData, NUM_ACTIONS, OBS_DIM, Phase, ROUND_TURN_GAMMA, Rng};
use rayon::prelude::*;

use crate::snapshot_bank::{
    MIN_MILESTONE_REWIND_ROUND, RECENT_CRISIS_TTL, ResetPlan, SnapshotBank, SnapshotMode,
    SnapshotSource, generate_explore_random,
};

const ROUND_HISTORY_CAP: usize = 16;
const EXPLORE_SEED_COUNT: usize = 256;
const BUST_WINDOW_CAP: usize = 256;
const MIN_BUSTS_FOR_CLIFF: usize = 16;
const MAX_PREFIX_TARGET_ROUND: usize = 85;
const MIN_PHASE_NORM_SAMPLES: usize = 32;
const MC_SAMPLE_STRIDE: usize = 16;
const ROUND_HEAD_STRIDE1_STEPS: usize = 16;
const ROUND_TAIL_STRIDE: usize = 4;
const INNER_ADV_COEF: f32 = 0.35;
const CLEAR_ADV_COEF: f32 = 0.50;
const ND_ADV_COEF: f32 = 0.25;
const SURV_ADV_STD_FLOOR: f64 = 0.01;

#[inline]
fn phase_id(phase: Phase) -> u8 {
    match phase {
        Phase::BoardReroll => 0,
        Phase::TrickPhase => 1,
        Phase::SelectGlass => 2,
        Phase::DiscardExcess => 3,
        Phase::FamRuleSuggest => 4,
        Phase::SoulShop => 5,
        Phase::Terminal { .. } => 0,
    }
}

#[inline]
fn mean_std(sum: f64, sum2: f64, n: usize) -> (f64, f64) {
    if n <= 1 {
        return (0.0, 1.0);
    }
    let m = sum / (n as f64);
    let var = (sum2 / (n as f64) - m * m).max(0.0);
    (m, var.sqrt().max(1e-8))
}

struct RolloutEnv {
    st: ChallengeState,
    crisis_entry_snap: ChallengeState,
    round_history: VecDeque<ChallengeState>,
    round_history_last_round: usize,
    in_win_shop: bool,
    snap_pushed: bool,
    is_fresh_ep: bool,
    prefix_target_round: Option<usize>,
    ep_mc_obs: Vec<f32>,
    ep_mc_rc: Vec<u8>,
    ep_mc_busts: Vec<u16>,
    ep_mc_round: Vec<u8>,
    ep_mc_step: usize,
    ep_rnd_obs: Vec<f32>,
    ep_rnd_turns: Vec<u16>,
    ep_rnd_step: usize,
    rng: Rng,
    next_seed: u64,
    pending_twin: Option<(ChallengeState, u64)>,
}

impl RolloutEnv {
    fn new(data: &GameData, env_idx: usize, base_seed: u64, num_envs: usize) -> Self {
        let st = ChallengeState::new(data, base_seed.wrapping_add(env_idx as u64 + 1));
        let mix = (env_idx as u64 + 1).wrapping_mul(0x9e37_79b9_7f4a_7c15);
        Self {
            crisis_entry_snap: st.clone(),
            st,
            round_history: VecDeque::with_capacity(ROUND_HISTORY_CAP),
            round_history_last_round: 0,
            in_win_shop: false,
            snap_pushed: false,
            is_fresh_ep: true,
            prefix_target_round: None,
            ep_mc_obs: Vec::new(),
            ep_mc_rc: Vec::new(),
            ep_mc_busts: Vec::new(),
            ep_mc_round: Vec::new(),
            ep_mc_step: 0,
            ep_rnd_obs: Vec::new(),
            ep_rnd_turns: Vec::new(),
            ep_rnd_step: 0,
            rng: Rng::new(base_seed ^ 0x55aa_1234_9876_cafe ^ mix),
            next_seed: base_seed
                .wrapping_add(num_envs as u64 + 1000)
                .wrapping_add((env_idx as u64).wrapping_mul(1_000_000)),
            pending_twin: None,
        }
    }

    fn reset(&mut self, data: &GameData, bank: &SnapshotBank, cliff: Option<usize>) {
        self.ep_mc_obs.clear();
        self.ep_mc_rc.clear();
        self.ep_mc_busts.clear();
        self.ep_mc_round.clear();
        self.ep_mc_step = 0;
        self.ep_rnd_obs.clear();
        self.ep_rnd_turns.clear();
        self.ep_rnd_step = 0;
        self.round_history.clear();
        self.round_history_last_round = 0;

        if let Some((twin, _)) = self.pending_twin.take() {
            self.st = twin;
            self.is_fresh_ep = false;
            self.prefix_target_round = None;
        } else {
            self.next_seed = self.next_seed.wrapping_add(1);
            let s = self.next_seed;
            match bank.sample_reset(data, SnapshotMode::V9, &mut self.rng, s, cliff) {
                ResetPlan::Fresh => {
                    self.st = ChallengeState::new(data, s);
                    self.is_fresh_ep = true;
                    self.prefix_target_round = None;
                }
                ResetPlan::Prefix(target) => {
                    self.st = ChallengeState::new(data, s);
                    self.is_fresh_ep = false;
                    self.prefix_target_round = Some(target);
                }
                ResetPlan::Snapshot(snap) => {
                    self.st = snap;
                    self.is_fresh_ep = false;
                    self.prefix_target_round = None;
                }
                ResetPlan::TwinPair { base, twin, shared_seed } => {
                    self.st = base;
                    self.is_fresh_ep = false;
                    self.prefix_target_round = None;
                    self.pending_twin = Some((twin, shared_seed));
                }
            }
        }
        self.crisis_entry_snap = self.st.clone();
        self.in_win_shop = false;
        self.snap_pushed = false;
    }
}

struct EpMcSeg {
    obs: Vec<f32>,
    vr: Vec<f32>,
    clr: f32,
    end05: f32,
    nd: Vec<f32>,
    round: Vec<u8>,
}

#[derive(Default)]
struct EnvEvents {
    rnd_segs: Vec<(Vec<f32>, Vec<f32>)>,
    ep_segs: Vec<EpMcSeg>,
    new_crisis: Vec<ChallengeState>,
    new_milestones: Vec<(ChallengeState, SnapshotSource)>,
    bust_rounds: Vec<usize>,
    recent_rounds: Vec<f64>,
    recent_clears: usize,
    recent_eps: usize,
    completed_mc_eps: usize,
}

pub struct V9Trainer {
    data: GameData,
    num_envs: usize,
    rollout_steps: usize,
    gae_lambda: f32,
    envs: Vec<RolloutEnv>,
    events: Vec<EnvEvents>,
    bank: SnapshotBank,
    recent_bust_rounds: VecDeque<usize>,
    cliff_target: Option<usize>,
    sample_rng: Rng,

    // Per-update rollout buffers indexed [t * num_envs + e]
    rew: Vec<f32>,
    val: Vec<f32>,
    pr: Vec<f32>,
    pc: Vec<f32>,
    pnd: Vec<f32>,
    phase: Vec<u8>,
    choice: Vec<bool>,
    done: Vec<bool>,
    cleared: Vec<bool>,
    busted: Vec<bool>,
    lp_gamma: bool,
    gamma: Vec<f32>,
    hazard: Option<[f32;6]>,
    deaths: [usize;6],
    fresh: usize,
    turn_adv: Vec<bool>,
    round_cleared: Vec<bool>,
    trunc: Vec<bool>,
    trunc_next_val: Vec<f32>,
    trunc_next_pr: Vec<f32>,
    trunc_next_pc: Vec<f32>,
    trunc_next_pnd: Vec<f32>,
    pending_trunc_envs: Vec<usize>,

    // MC replay rings (exact upstream caps = 2 * batch_n)
    mc_rnd_cap: usize,
    mc_rnd_obs: Vec<f32>,
    mc_rnd_y: Vec<f32>,
    mc_rnd_cur: usize,
    mc_ep_cap: usize,
    mc_ep_obs: Vec<f32>,
    mc_ep_vr: Vec<f32>,
    mc_ep_clr: Vec<f32>,
    mc_ep_y05: Vec<f32>,
    mc_ep_nd: Vec<f32>,
    mc_ep_round: Vec<u8>,
    mc_ep_cur: usize,
    completed_mc_eps: usize,
}

#[inline]
fn write_state_obs(
    data: &GameData,
    st: &ChallengeState,
    obs_row: &mut [f32],
    mask_row: &mut [u8],
) -> (u8, bool) {
    let mut m = [false; NUM_ACTIONS];
    st.legal_action_mask(data, &mut m);
    let mut cnt = 0usize;
    for k in 0..NUM_ACTIONS {
        let ok = m[k];
        mask_row[k] = u8::from(ok);
        cnt += usize::from(ok);
    }
    st.write_obs(data, obs_row);
    (phase_id(st.phase), cnt > 1)
}

#[unsafe(no_mangle)]
pub extern "C" fn v4_v9_new(
    num_envs: usize,
    rollout_steps: usize,
    gae_lambda: f32,
    seed: u64, smoke:u8,
) -> *mut V9Trainer {
    let data = GameData::load_embedded().expect("embedded GameData");
    let mut bank = SnapshotBank::new();
    for st in generate_explore_random(&data, if smoke!=0 {0} else {EXPLORE_SEED_COUNT}, seed ^ 0x51a9_7700) {
        bank.push_explore(st);
    }
    let envs = (0..num_envs)
        .map(|i| RolloutEnv::new(&data, i, seed, num_envs))
        .collect();
    let events = (0..num_envs).map(|_| EnvEvents::default()).collect();
    let batch_n = num_envs * rollout_steps;
    let mc_rnd_cap = 2 * batch_n;
    let mc_ep_cap = (2 * batch_n).max(8192);
    Box::into_raw(Box::new(V9Trainer {
        data,
        num_envs,
        rollout_steps,
        gae_lambda,
        envs,
        events,
        bank,
        recent_bust_rounds: VecDeque::with_capacity(BUST_WINDOW_CAP + 1),
        cliff_target: None,
        sample_rng: Rng::new(seed ^ 0x1357_9bdf_2468_ace0),
        rew: vec![0.0; batch_n],
        val: vec![0.0; batch_n],
        pr: vec![0.0; batch_n],
        pc: vec![0.0; batch_n],
        pnd: vec![0.0; batch_n],
        phase: vec![0; batch_n],
        choice: vec![false; batch_n],
        done: vec![false; batch_n],
        cleared: vec![false; batch_n],
        busted: vec![false; batch_n],
        lp_gamma: false, gamma: vec![ROUND_TURN_GAMMA;batch_n],
        hazard: None, deaths: [0;6], fresh: 0,
        turn_adv: vec![false; batch_n],
        round_cleared: vec![false; batch_n],
        trunc: vec![false; batch_n],
        trunc_next_val: vec![0.0; batch_n],
        trunc_next_pr: vec![0.0; batch_n],
        trunc_next_pc: vec![0.0; batch_n],
        trunc_next_pnd: vec![0.0; batch_n],
        pending_trunc_envs: Vec::with_capacity(num_envs),
        mc_rnd_cap,
        mc_rnd_obs: Vec::new(),
        mc_rnd_y: Vec::new(),
        mc_rnd_cur: 0,
        mc_ep_cap,
        mc_ep_obs: Vec::new(),
        mc_ep_vr: Vec::new(),
        mc_ep_clr: Vec::new(),
        mc_ep_y05: Vec::new(),
        mc_ep_nd: Vec::new(),
        mc_ep_round: Vec::new(),
        mc_ep_cur: 0,
        completed_mc_eps: 0,
    }))
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn v4_v9_free(tr: *mut V9Trainer) {
    if !tr.is_null() {
        drop(unsafe { Box::from_raw(tr) });
    }
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn v4_v9_begin_update(
    tr: *mut V9Trainer,
    obs_out: *mut f32,
    mask_out: *mut u8,
    choice_out: *mut f32,
) {
    let tr = unsafe { &mut *tr };
    tr.bank.advance_clock_and_expire(RECENT_CRISIS_TTL);
    tr.cliff_target = if tr.recent_bust_rounds.len() >= MIN_BUSTS_FOR_CLIFF {
        let mut s: Vec<usize> = tr.recent_bust_rounds.iter().copied().collect();
        s.sort_unstable();
        let p75 = s[((s.len() * 3) / 4).min(s.len() - 1)];
        let target = (p75 + 2).min(MAX_PREFIX_TARGET_ROUND);
        (p75 < MAX_PREFIX_TARGET_ROUND).then_some(target)
    } else {
        None
    };
    let n = tr.num_envs;
    let obs = unsafe { slice::from_raw_parts_mut(obs_out, n * OBS_DIM) };
    let mask = unsafe { slice::from_raw_parts_mut(mask_out, n * NUM_ACTIONS) };
    let ch = unsafe { slice::from_raw_parts_mut(choice_out, n) };
    let data = &tr.data;
    let ph_row = &mut tr.phase[0..n];
    let ch_row = &mut tr.choice[0..n];

    tr.envs
        .par_iter()
        .zip(obs.par_chunks_exact_mut(OBS_DIM))
        .zip(mask.par_chunks_exact_mut(NUM_ACTIONS))
        .zip(ph_row.par_iter_mut())
        .zip(ch_row.par_iter_mut())
        .zip(ch.par_iter_mut())
        .with_min_len(16)
        .for_each(|(((((env, o), m), p), c_b), c_f)| {
            let (pid, is_ch) = write_state_obs(data, &env.st, o, m);
            *p = pid;
            *c_b = is_ch;
            *c_f = if is_ch { 1.0 } else { 0.0 };
        });
}

#[derive(Default, Clone, Copy)]
struct StepTrans {
    rew: f32,
    done: bool,
    cleared: bool,
    busted: bool,
    gamma: f32,
    turn_adv: bool,
    round_cleared: bool,
    trunc: bool,
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn v4_v9_step(
    tr: *mut V9Trainer,
    t: usize,
    obs_in: *const f32,
    actions: *const i64,
    val_in: *const f32,
    pr_in: *const f32,
    pc_in: *const f32,
    pnd_in: *const f32,
    next_obs_out: *mut f32,
    next_mask_out: *mut u8,
    next_choice_out: *mut f32,
    trunc_obs_out: *mut f32,
) -> usize {
    let tr = unsafe { &mut *tr };
    let n = tr.num_envs;
    let base = t * n;
    let obs_prev = unsafe { slice::from_raw_parts(obs_in, n * OBS_DIM) };
    let acts = unsafe { slice::from_raw_parts(actions, n) };
    tr.val[base..base + n].copy_from_slice(unsafe { slice::from_raw_parts(val_in, n) });
    tr.pr[base..base + n].copy_from_slice(unsafe { slice::from_raw_parts(pr_in, n) });
    tr.pc[base..base + n].copy_from_slice(unsafe { slice::from_raw_parts(pc_in, n) });
    tr.pnd[base..base + n].copy_from_slice(unsafe { slice::from_raw_parts(pnd_in, n) });

    let next_obs = unsafe { slice::from_raw_parts_mut(next_obs_out, n * OBS_DIM) };
    let next_mask = unsafe { slice::from_raw_parts_mut(next_mask_out, n * NUM_ACTIONS) };
    let next_ch_f = unsafe { slice::from_raw_parts_mut(next_choice_out, n) };

    let data = &tr.data;
    let bank = &tr.bank;
    let cliff = tr.cliff_target;
    let mut trans = vec![StepTrans::default(); n];
    let mut next_ph_tmp = vec![0u8; n];
    let mut next_ch_tmp = vec![false; n];

    tr.envs
        .par_iter_mut()
        .zip(tr.events.par_iter_mut())
        .zip(obs_prev.par_chunks_exact(OBS_DIM))
        .zip(next_obs.par_chunks_exact_mut(OBS_DIM))
        .zip(next_mask.par_chunks_exact_mut(NUM_ACTIONS))
        .zip(next_ch_f.par_iter_mut())
        .zip(next_ph_tmp.par_iter_mut())
        .zip(next_ch_tmp.par_iter_mut())
        .zip(trans.par_iter_mut())
        .enumerate()
        .with_min_len(16)
        .for_each(|(e, ((((((((env, ev), ob_in), ob_out), mk_out), ch_f), ph_o), ch_b), tr_o))| {
            let pre_round = env.st.round;
            let gamma = env.st.gamma_at_entry(tr.lp_gamma);
            let prev_turn = env.st.turn_in_round;
            let eff_turn = env.st.effective_turn_in_round();
            if env.ep_rnd_step < ROUND_HEAD_STRIDE1_STEPS
                || env.ep_rnd_step.is_multiple_of(ROUND_TAIL_STRIDE)
            {
                env.ep_rnd_obs.extend_from_slice(ob_in);
                env.ep_rnd_turns.push(eff_turn);
            }
            env.ep_rnd_step += 1;

            if env.prefix_target_round.is_none() {
                if env.ep_rnd_step == 1
                    || env.st.phase == Phase::SoulShop
                    || env.ep_mc_step.is_multiple_of(MC_SAMPLE_STRIDE)
                {
                    env.ep_mc_obs.extend_from_slice(ob_in);
                    env.ep_mc_rc.push(env.st.rounds_cleared() as u8);
                    env.ep_mc_busts.push(env.st.total_busts);
                    env.ep_mc_round.push(env.st.round.min(99) as u8);
                }
                env.ep_mc_step += 1;
            }

            let res = env.st.step(data, acts[e] as usize);
            let turn_adv = !res.done
                && !res.round_cleared
                && !res.player_busted
                && env.st.turn_in_round > prev_turn;

            if res.cleared || res.round_cleared {
                if !env.ep_rnd_obs.is_empty() {
                    let obs_v = std::mem::take(&mut env.ep_rnd_obs);
                    let turns = std::mem::take(&mut env.ep_rnd_turns);
                    let ys: Vec<f32> = turns
                        .into_iter()
                        .map(|ti| gamma.powi(prev_turn.saturating_sub(ti) as i32))
                        .collect();
                    ev.rnd_segs.push((obs_v, ys));
                }
                env.ep_rnd_step = 0;
            } else if res.player_busted || res.done {
                if !env.ep_rnd_obs.is_empty() {
                    let obs_v = std::mem::take(&mut env.ep_rnd_obs);
                    let cnt = env.ep_rnd_turns.len();
                    env.ep_rnd_turns.clear();
                    ev.rnd_segs.push((obs_v, vec![0.0; cnt]));
                }
                env.ep_rnd_step = 0;
            }

            if env.prefix_target_round.is_none() && res.done {
                if !env.ep_mc_obs.is_empty() {
                    let final_rc = env.st.rounds_cleared();
                    let final_busts = env.st.total_busts;
                    let obs_v = std::mem::take(&mut env.ep_mc_obs);
                    let rcs = std::mem::take(&mut env.ep_mc_rc);
                    let busts = std::mem::take(&mut env.ep_mc_busts);
                    let round = std::mem::take(&mut env.ep_mc_round);
                    let vr = rcs
                        .into_iter()
                        .map(|rc| final_rc.saturating_sub(rc as usize) as f32)
                        .collect();
                    let clr = if res.cleared { 1.0 } else { 0.0 };
                    let nd = busts
                        .into_iter()
                        .map(|b| if res.cleared && final_busts == b { 1.0 } else { 0.0 })
                        .collect();
                    ev.ep_segs.push(EpMcSeg { end05: env.st.ended_by_trip as u8 as f32, obs: obs_v, vr, clr, nd, round });
                }
                env.ep_mc_step = 0;
                ev.completed_mc_eps += 1;
            }

            if res.done && !res.cleared && env.is_fresh_ep {
                ev.bust_rounds.push(env.st.round);
                let mut cands: Vec<&ChallengeState> = Vec::with_capacity(env.round_history.len());
                for snap in &env.round_history {
                    let delta = pre_round.saturating_sub(snap.round);
                    if !snap.is_terminal()
                        && snap.round >= MIN_MILESTONE_REWIND_ROUND
                        && (3..=15).contains(&delta)
                    {
                        cands.push(snap);
                    }
                }
                if !cands.is_empty() {
                    let pick = cands[env.rng.gen_range(cands.len())];
                    ev.new_milestones
                        .push((pick.clone(), SnapshotSource::MilestoneRewind));
                }
            }
            if res.player_busted && env.is_fresh_ep && !env.snap_pushed {
                ev.new_crisis.push(env.crisis_entry_snap.clone());
                env.snap_pushed = true;
            }

            let prefix_trunc = !res.done
                && env
                    .prefix_target_round
                    .is_some_and(|target| env.st.round > target);

            *tr_o = StepTrans {
                rew: res.reward,
                done: res.done,
                cleared: res.cleared,
                busted: res.player_busted,
                gamma, turn_adv,
                round_cleared: res.round_cleared,
                trunc: prefix_trunc,
            };

            if !prefix_trunc {
                if res.done {
                    if env.is_fresh_ep {
                        ev.recent_rounds.push(res.round_reached as f64);
                        if res.cleared {
                            ev.recent_clears += 1;
                        }
                        ev.recent_eps += 1;
                    }
                    env.reset(data, bank, cliff);
                } else {
                    if env.is_fresh_ep
                        && ((env.st.phase == Phase::SoulShop && !env.st.shop_is_lose)
                            || res.round_advanced)
                        && env.round_history_last_round != env.st.round
                    {
                        if env.round_history.len() == ROUND_HISTORY_CAP {
                            env.round_history.pop_front();
                        }
                        env.round_history.push_back(env.st.clone());
                        env.round_history_last_round = env.st.round;
                    }
                    if res.round_advanced
                        && env.is_fresh_ep
                        && env.st.round >= 10
                        && env.rng.next_f32() < 0.15
                    {
                        ev.new_milestones
                            .push((env.st.clone(), SnapshotSource::MilestoneSurvival));
                    }
                    if env.st.phase == Phase::SoulShop && !env.st.shop_is_lose {
                        if !env.in_win_shop {
                            env.crisis_entry_snap = env.st.clone();
                            env.in_win_shop = true;
                            env.snap_pushed = false;
                        }
                    } else if res.round_advanced {
                        if !env.in_win_shop {
                            env.crisis_entry_snap = env.st.clone();
                            env.snap_pushed = false;
                        }
                        env.in_win_shop = false;
                    } else {
                        env.in_win_shop = false;
                    }
                }
                let (pid, is_ch) = write_state_obs(data, &env.st, ob_out, mk_out);
                *ph_o = pid;
                *ch_b = is_ch;
                *ch_f = if is_ch { 1.0 } else { 0.0 };
            }
        });

    tr.pending_trunc_envs.clear();
    let trunc_obs = unsafe { slice::from_raw_parts_mut(trunc_obs_out, n * OBS_DIM) };
    let mut n_trunc = 0usize;
    for e in 0..n {
        let idx = base + e;
        let st_t = trans[e];
        tr.rew[idx] = st_t.rew;
        tr.done[idx] = st_t.done;
        tr.cleared[idx] = st_t.cleared;
        tr.busted[idx] = st_t.busted;
        tr.gamma[idx] = st_t.gamma;
        tr.turn_adv[idx] = st_t.turn_adv;
        tr.round_cleared[idx] = st_t.round_cleared;
        tr.trunc[idx] = st_t.trunc;
        if st_t.trunc {
            // Write truncated state's obs for critic bootstrap, then reset env immediately.
            tr.envs[e]
                .st
                .write_obs(&tr.data, &mut trunc_obs[n_trunc * OBS_DIM..(n_trunc + 1) * OBS_DIM]);
            tr.pending_trunc_envs.push(e);
            n_trunc += 1;
            tr.envs[e].reset(&tr.data, &tr.bank, tr.cliff_target);
            let (pid, is_ch) = write_state_obs(
                &tr.data,
                &tr.envs[e].st,
                &mut next_obs[e * OBS_DIM..(e + 1) * OBS_DIM],
                &mut next_mask[e * NUM_ACTIONS..(e + 1) * NUM_ACTIONS],
            );
            next_ph_tmp[e] = pid;
            next_ch_tmp[e] = is_ch;
            next_ch_f[e] = if is_ch { 1.0 } else { 0.0 };
        }
    }
    if t + 1 < tr.rollout_steps {
        let nb = (t + 1) * n;
        tr.phase[nb..nb + n].copy_from_slice(&next_ph_tmp);
        tr.choice[nb..nb + n].copy_from_slice(&next_ch_tmp);
    }
    n_trunc
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn v4_v9_set_trunc_bootstrap(
    tr: *mut V9Trainer,
    t: usize,
    v_in: *const f32,
    pr_in: *const f32,
    pc_in: *const f32,
    pnd_in: *const f32,
) {
    let tr = unsafe { &mut *tr };
    let k = tr.pending_trunc_envs.len();
    if k == 0 {
        return;
    }
    let vs = unsafe { slice::from_raw_parts(v_in, k) };
    let prs = unsafe { slice::from_raw_parts(pr_in, k) };
    let pcs = unsafe { slice::from_raw_parts(pc_in, k) };
    let pnds = unsafe { slice::from_raw_parts(pnd_in, k) };
    let base = t * tr.num_envs;
    for (i, &e) in tr.pending_trunc_envs.iter().enumerate() {
        let idx = base + e;
        tr.trunc_next_val[idx] = vs[i];
        tr.trunc_next_pr[idx] = prs[i];
        tr.trunc_next_pc[idx] = pcs[i];
        tr.trunc_next_pnd[idx] = pnds[i];
    }
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn v4_v9_finish_rollout(
    tr: *mut V9Trainer,
    last_val_in: *const f32,
    last_pr_in: *const f32,
    last_pc_in: *const f32,
    last_pnd_in: *const f32,
    adv_out: *mut f32,
    ret_out: *mut f32,
    stats_out: *mut f64, // 12 floats
) {
    let tr = unsafe { &mut *tr };
    let n = tr.num_envs;
    let steps = tr.rollout_steps;
    let batch_n = n * steps;
    let lv = unsafe { slice::from_raw_parts(last_val_in, n) };
    let lpr = unsafe { slice::from_raw_parts(last_pr_in, n) };
    let lpc = unsafe { slice::from_raw_parts(last_pc_in, n) };
    let lpnd = unsafe { slice::from_raw_parts(last_pnd_in, n) };
    let adv_s = unsafe { slice::from_raw_parts_mut(adv_out, batch_n) };
    let ret_s = unsafe { slice::from_raw_parts_mut(ret_out, batch_n) };

    // 1. Flush worker events into bank, recent_bust_rounds, and MC rings.
    let mut rec_rounds_sum = 0.0f64;
    let mut rec_rounds_cnt = 0usize;
    let mut rec_clears = 0usize;
    let mut rec_eps = 0usize;
    for ev in &mut tr.events {
        for r in ev.bust_rounds.drain(..) {
            if tr.recent_bust_rounds.len() >= BUST_WINDOW_CAP {
                tr.recent_bust_rounds.pop_front();
            }
            tr.deaths[pukey_sim::band(r)] += 1;
            tr.recent_bust_rounds.push_back(r);
        }
        for st in ev.new_crisis.drain(..) {
            tr.bank.push_crisis(st);
        }
        for (st, src) in ev.new_milestones.drain(..) {
            tr.bank.push_milestone(st, src);
        }
        for r in ev.recent_rounds.drain(..) {
            rec_rounds_sum += r;
            rec_rounds_cnt += 1;
        }
        rec_clears += ev.recent_clears;
        tr.fresh += ev.recent_eps;
        rec_eps += ev.recent_eps;
        ev.recent_clears = 0;
        ev.recent_eps = 0;
        tr.completed_mc_eps += ev.completed_mc_eps;
        ev.completed_mc_eps = 0;

        for (obs_v, ys) in ev.rnd_segs.drain(..) {
            for (k, &y) in ys.iter().enumerate() {
                let row = &obs_v[k * OBS_DIM..(k + 1) * OBS_DIM];
                if tr.mc_rnd_y.len() < tr.mc_rnd_cap {
                    tr.mc_rnd_obs.extend_from_slice(row);
                    tr.mc_rnd_y.push(y);
                } else {
                    let pos = tr.mc_rnd_cur;
                    tr.mc_rnd_obs[pos * OBS_DIM..(pos + 1) * OBS_DIM].copy_from_slice(row);
                    tr.mc_rnd_y[pos] = y;
                    tr.mc_rnd_cur = (pos + 1) % tr.mc_rnd_cap;
                }
            }
        }
        for seg in ev.ep_segs.drain(..) {
            for k in 0..seg.vr.len() {
                let row = &seg.obs[k * OBS_DIM..(k + 1) * OBS_DIM];
                if tr.mc_ep_clr.len() < tr.mc_ep_cap {
                    tr.mc_ep_obs.extend_from_slice(row);
                    tr.mc_ep_vr.push(seg.vr[k]);
                    tr.mc_ep_clr.push(seg.clr);
                    tr.mc_ep_y05.push(seg.end05);
                    tr.mc_ep_nd.push(seg.nd[k]);
                    tr.mc_ep_round.push(seg.round[k]);
                } else {
                    let pos = tr.mc_ep_cur;
                    tr.mc_ep_obs[pos * OBS_DIM..(pos + 1) * OBS_DIM].copy_from_slice(row);
                    tr.mc_ep_vr[pos] = seg.vr[k];
                    tr.mc_ep_clr[pos] = seg.clr;
                    tr.mc_ep_y05[pos] = seg.end05;
                    tr.mc_ep_nd[pos] = seg.nd[k];
                    tr.mc_ep_round[pos] = seg.round[k];
                    tr.mc_ep_cur = (pos + 1) % tr.mc_ep_cap;
                }
            }
        }
    }

    // 2. Exact 4-head GAE across [t * n + e]
    let mut adv_r = vec![0.0f32; batch_n];
    let mut adv_c = vec![0.0f32; batch_n];
    let mut adv_nd = vec![0.0f32; batch_n];
    let gae_lambda = tr.gae_lambda;
    for e in 0..n {
        let (mut g_vr, mut g_r, mut g_c, mut g_nd) = (0.0f32, 0.0f32, 0.0f32, 0.0f32);
        for t in (0..steps).rev() {
            let idx = t * n + e;
            let step_lam = if tr.round_cleared[idx] { gae_lambda } else { 0.98 };
            let (n_vr, n_pr, n_pc, n_pnd, n_mult) = if tr.done[idx] {
                (0.0, 0.0, 0.0, 0.0, 0.0)
            } else if tr.trunc[idx] {
                (
                    tr.trunc_next_val[idx],
                    tr.trunc_next_pr[idx],
                    tr.trunc_next_pc[idx],
                    tr.trunc_next_pnd[idx],
                    0.0,
                )
            } else if t + 1 < steps {
                let ni = (t + 1) * n + e;
                (tr.val[ni], tr.pr[ni], tr.pc[ni], tr.pnd[ni], 1.0)
            } else {
                (lv[e], lpr[e], lpc[e], lpnd[e], 1.0)
            };

            let d_vr = tr.rew[idx] + n_vr - tr.val[idx];
            g_vr = d_vr + step_lam * n_mult * g_vr;
            adv_s[idx] = g_vr;
            ret_s[idx] = (g_vr + tr.val[idx]).clamp(0.0, 99.0);

            let r_rnd = if tr.round_cleared[idx] { 1.0 } else { 0.0 };
            let ended_r = tr.done[idx] || tr.round_cleared[idx] || tr.busted[idx];
            let tg = if !ended_r && tr.turn_adv[idx] { tr.gamma[idx] } else { 1.0 };
            let next_r = if ended_r { 0.0 } else { n_pr };
            let cont_r = if ended_r || tr.trunc[idx] { 0.0 } else { 1.0 };
            g_r = (r_rnd + tg * next_r - tr.pr[idx]) + tg * 0.97 * cont_r * g_r;
            adv_r[idx] = g_r;

            let r_clr = if tr.cleared[idx] { 1.0 } else { 0.0 };
            g_c = (r_clr + n_pc - tr.pc[idx]) + step_lam * n_mult * g_c;
            adv_c[idx] = g_c;

            let r_nd = if tr.cleared[idx] && !tr.busted[idx] { 1.0 } else { 0.0 };
            let next_nd = if tr.done[idx] || tr.busted[idx] { 0.0 } else { n_pnd };
            let cont_nd = if tr.done[idx] || tr.busted[idx] || tr.trunc[idx] { 0.0 } else { 1.0 };
            g_nd = (r_nd + next_nd - tr.pnd[idx]) + step_lam * cont_nd * g_nd;
            adv_nd[idx] = g_nd;
        }
    }

    // 3. Signal gates + exact per-phase advantage standardization strictly over choice steps.
    let min_mc_eps = (n / 2).max(1);
    let clr_pos = tr.mc_ep_clr.iter().filter(|&&y| y > 0.5).count();
    let nd_pos = tr.mc_ep_nd.iter().filter(|&&y| y > 0.5).count();
    let has_clr = tr.completed_mc_eps >= min_mc_eps
        && !tr.mc_ep_clr.is_empty()
        && clr_pos * 100 >= tr.mc_ep_clr.len()
        && clr_pos < tr.mc_ep_clr.len();
    let has_nd = tr.completed_mc_eps >= min_mc_eps
        && !tr.mc_ep_nd.is_empty()
        && nd_pos * 100 >= tr.mc_ep_nd.len()
        && nd_pos < tr.mc_ep_nd.len();

    let mut g_cnt = 0usize;
    let mut p_cnt = [0usize; 6];
    let mut g_sum = [0.0f64; 4];
    let mut g_sum2 = [0.0f64; 4];
    let mut p_sum = [[0.0f64; 4]; 6];
    let mut p_sum2 = [[0.0f64; 4]; 6];
    // THEORY18-T3: Decouple adv_r standardization across the two entry-discount regimes
    // (gamma=0.997 vs 0.990) when `lp_gamma` is enabled, preventing cross-boundary scale flip.
    let mut rg_cnt = [0usize; 2];
    let mut rg_sum = [0.0f64; 2];
    let mut rg_sum2 = [0.0f64; 2];
    let mut prg_cnt = [[0usize; 2]; 6];
    let mut prg_sum = [[0.0f64; 2]; 6];
    let mut prg_sum2 = [[0.0f64; 2]; 6];
    for i in 0..batch_n {
        if tr.choice[i] {
            let vals = [adv_s[i] as f64, adv_r[i] as f64, adv_c[i] as f64, adv_nd[i] as f64];
            let p = (tr.phase[i] as usize).min(5);
            g_cnt += 1;
            p_cnt[p] += 1;
            for k in 0..4 {
                g_sum[k] += vals[k];
                g_sum2[k] += vals[k] * vals[k];
                p_sum[p][k] += vals[k];
                p_sum2[p][k] += vals[k] * vals[k];
            }
            if tr.lp_gamma {
                let reg = usize::from(tr.gamma[i] > 0.9935);
                rg_cnt[reg] += 1;
                rg_sum[reg] += vals[1];
                rg_sum2[reg] += vals[1] * vals[1];
                prg_cnt[p][reg] += 1;
                prg_sum[p][reg] += vals[1];
                prg_sum2[p][reg] += vals[1] * vals[1];
            }
        }
    }
    let g_st: [(f64, f64); 4] = std::array::from_fn(|k| mean_std(g_sum[k], g_sum2[k], g_cnt));
    let mut p_st = [g_st; 6];
    for p in 0..6 {
        if p_cnt[p] >= MIN_PHASE_NORM_SAMPLES {
            for k in 0..4 {
                p_st[p][k] = mean_std(p_sum[p][k], p_sum2[p][k], p_cnt[p]);
            }
        }
    }
    let rg_st: [(f64, f64); 2] = std::array::from_fn(|reg| {
        if rg_cnt[reg] >= MIN_PHASE_NORM_SAMPLES {
            mean_std(rg_sum[reg], rg_sum2[reg], rg_cnt[reg])
        } else {
            g_st[1]
        }
    });
    let mut prg_st = [rg_st; 6];
    for p in 0..6 {
        for reg in 0..2 {
            if prg_cnt[p][reg] >= MIN_PHASE_NORM_SAMPLES {
                prg_st[p][reg] = mean_std(prg_sum[p][reg], prg_sum2[p][reg], prg_cnt[p][reg]);
            }
        }
    }
    for i in 0..batch_n {
        if tr.choice[i] {
            let p = (tr.phase[i] as usize).min(5);
            let st = &p_st[p];
            let r_st = if tr.lp_gamma {
                prg_st[p][usize::from(tr.gamma[i] > 0.9935)]
            } else {
                st[1]
            };
            let mut a = ((adv_s[i] as f64 - st[0].0) / st[0].1) as f32;
            a += INNER_ADV_COEF * ((adv_r[i] as f64 - r_st.0) / r_st.1.max(SURV_ADV_STD_FLOOR)) as f32;
            if has_clr {
                a += CLEAR_ADV_COEF * ((adv_c[i] as f64 - st[2].0) / st[2].1.max(SURV_ADV_STD_FLOOR)) as f32;
            }
            if has_nd {
                a += ND_ADV_COEF * ((adv_nd[i] as f64 - st[3].0) / st[3].1.max(SURV_ADV_STD_FLOOR)) as f32;
            }
            adv_s[i] = a;
        } else {
            adv_s[i] = 0.0;
        }
    }

    let out = unsafe { slice::from_raw_parts_mut(stats_out, 12) };
    out[0] = tr.completed_mc_eps as f64;
    out[1] = if has_clr { 1.0 } else { 0.0 };
    out[2] = if has_nd { 1.0 } else { 0.0 };
    out[3] = tr.bank.recent_crisis_len() as f64;
    out[4] = tr.bank.milestone_len() as f64;
    out[5] = tr.bank.explore_random_len() as f64;
    out[6] = tr.cliff_target.unwrap_or(0) as f64;
    out[7] = tr.mc_rnd_y.len() as f64;
    out[8] = tr.mc_ep_clr.len() as f64;
    out[9] = rec_eps as f64;
    out[10] = if rec_rounds_cnt > 0 { rec_rounds_sum / (rec_rounds_cnt as f64) } else { 0.0 };
    out[11] = if rec_eps > 0 { (rec_clears as f64) / (rec_eps as f64) } else { 0.0 };
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn v4_v9_sample_mc(
    tr: *mut V9Trainer,
    max_n: usize,
    rnd_obs_out: *mut f32,
    rnd_y_out: *mut f32,
    ep_obs_out: *mut f32,
    ep_vr_out: *mut f32,
    ep_clr_out: *mut f32,
    ep_nd_out: *mut f32,
    ep_y05_out: *mut f32,
    counts_out: *mut usize, // [n_rnd, n_ep]
) {
    let tr = unsafe { &mut *tr };
    let counts = unsafe { slice::from_raw_parts_mut(counts_out, 2) };
    let n_rnd_ring = tr.mc_rnd_y.len();
    let take_rnd = n_rnd_ring.min(max_n);
    counts[0] = take_rnd;
    if take_rnd > 0 {
        let dst_o = unsafe { slice::from_raw_parts_mut(rnd_obs_out, take_rnd * OBS_DIM) };
        let dst_y = unsafe { slice::from_raw_parts_mut(rnd_y_out, take_rnd) };
        for i in 0..take_rnd {
            let idx = tr.sample_rng.gen_range(n_rnd_ring);
            dst_o[i * OBS_DIM..(i + 1) * OBS_DIM]
                .copy_from_slice(&tr.mc_rnd_obs[idx * OBS_DIM..(idx + 1) * OBS_DIM]);
            dst_y[i] = tr.mc_rnd_y[idx];
        }
    }

    let min_mc_eps = (tr.num_envs / 2).max(1);
    let n_ep_ring = tr.mc_ep_clr.len();
    let take_ep = if tr.completed_mc_eps >= min_mc_eps && n_ep_ring > 0 {
        n_ep_ring.min(max_n)
    } else {
        0
    };
    counts[1] = take_ep;
    if take_ep > 0 {
        let mut buckets: [Vec<usize>; 100] = std::array::from_fn(|_| Vec::new());
        for (i, &r) in tr.mc_ep_round.iter().enumerate() {
            buckets[(r as usize).min(99)].push(i);
        }
        let active: Vec<&Vec<usize>> = buckets.iter().filter(|b| !b.is_empty()).collect();
        let mut groups:[Vec<usize>;6]=Default::default();
        for (i,b) in active.iter().enumerate() {groups[pukey_sim::band(tr.mc_ep_round[b[0]] as usize)].push(i);}
        let n_act = active.len();
        let dst_o = unsafe { slice::from_raw_parts_mut(ep_obs_out, take_ep * OBS_DIM) };
        let dst_vr = unsafe { slice::from_raw_parts_mut(ep_vr_out, take_ep) };
        let dst_clr = unsafe { slice::from_raw_parts_mut(ep_clr_out, take_ep) };
        let dst_05 = unsafe { slice::from_raw_parts_mut(ep_y05_out,take_ep) };
        let dst_nd = unsafe { slice::from_raw_parts_mut(ep_nd_out, take_ep) };
        for i in 0..take_ep {
            let b = if let Some(q)=tr.hazard {
                let j=tr.sample_rng.weighted_index(6,|k| if groups[k].is_empty(){0.}else{q[k]});
                active[groups[j][tr.sample_rng.gen_range(groups[j].len())]]
            } else { active[tr.sample_rng.gen_range(n_act)] };
            let idx = b[tr.sample_rng.gen_range(b.len())];
            dst_o[i * OBS_DIM..(i + 1) * OBS_DIM]
                .copy_from_slice(&tr.mc_ep_obs[idx * OBS_DIM..(idx + 1) * OBS_DIM]);
            dst_vr[i] = tr.mc_ep_vr[idx];
            dst_clr[i] = tr.mc_ep_clr[idx];
            dst_05[i] = tr.mc_ep_y05[idx];
            dst_nd[i] = tr.mc_ep_nd[idx];
        }
    }
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn v4_v9_save_bank(tr: *mut V9Trainer, path: *const c_char) -> i32 {
    let tr = unsafe { &*tr };
    let Ok(p) = unsafe { CStr::from_ptr(path) }.to_str() else {
        return -1;
    };
    match tr.bank.save_jsonl(Path::new(p)) {
        Ok(()) => 0,
        Err(_) => -2,
    }
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn v4_ppo_config(tr:*mut V9Trainer,gamma:u8,q:*const f32,counts:*mut u64){
    let tr=unsafe{&mut *tr};
    tr.lp_gamma=gamma!=0;
    if !q.is_null(){
        tr.hazard=Some(unsafe{*(q as *const [f32;6])});
        tr.bank.hazard=tr.hazard;
    }
    if !counts.is_null(){
        let out=unsafe{slice::from_raw_parts_mut(counts,7)};
        out[0]=tr.fresh as u64;
        for i in 0..6 {out[i+1]=tr.deaths[i] as u64;}
        tr.fresh=0;
        tr.deaths=[0;6];
    }
}
