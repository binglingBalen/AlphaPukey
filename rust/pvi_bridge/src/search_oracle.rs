//! Parallel MKL Belief Expectimax Search oracle for Stage-2 AlphaZero PVI.
//! Implements exact upstream `ANCHOR_CONF_GATE = 0.99`, `DAGGER_POOL_DECAY = 0.70`,
//! dynamic work-stealing across Anchor + Cliff + Harvested DAgger tasks.

use std::sync::atomic::{AtomicUsize, Ordering};

use pukey_engine::cpu_infer::CpuNet;
use pukey_engine::search::{
    LeafCache, SearchBackend, board_bust_risk, select_action_for_distill_cached,
    select_action_for_distill_precomputed, symmetric_class_prob,
};
use pukey_engine::select_greedy_action_canonical;
use pukey_engine::search::{
    V4Config, V43Opt, select_best_action_v4_cached, select_best_action_v43_cached,
    v4_precomputed, v43_precomputed, snr_weight,
};
use pukey_sim::{ChallengeState, GameData, NUM_ACTIONS, OBS_DIM, Phase, Rng};
use rayon::prelude::*;

use crate::gpu_batcher::{
    EnsembleGpuBatcher, EnsembleWorkerExitGuard, GpuBatcher, WorkerExitGuard,
};

#[derive(Copy, Clone)]
pub enum OracleBatcher<'a> {
    Single(&'a GpuBatcher),
    Ensemble(&'a EnsembleGpuBatcher),
}

impl<'a> OracleBatcher<'a> {
    fn worker_done(self) {
        match self {
            OracleBatcher::Single(b) => b.worker_done(),
            OracleBatcher::Ensemble(b) => b.worker_done(),
        }
    }
}

enum OracleWorkerGuard<'a> {
    Single(WorkerExitGuard<'a>),
    Ensemble(EnsembleWorkerExitGuard<'a>),
}

impl<'a> OracleWorkerGuard<'a> {
    fn new(b: OracleBatcher<'a>) -> Self {
        match b {
            OracleBatcher::Single(g) => OracleWorkerGuard::Single(WorkerExitGuard::new(g)),
            OracleBatcher::Ensemble(g) => OracleWorkerGuard::Ensemble(EnsembleWorkerExitGuard::new(g)),
        }
    }
}

pub const MAX_DAGGER_POOL: usize = 120_000;
pub const DAGGER_POOL_DECAY: f32 = 0.70;
pub const DAGGER_TASK_CHUNK: usize = 64;
pub const ANCHOR_CONF_GATE: f32 = 0.99;
pub const CLIFF_ROUND_BUDGET: usize = 320;
pub const MAX_CLIFF_ANCHOR_EPISODES: usize = 32;

#[derive(Default)]
pub struct SampleBatch {
    pub obs: Vec<f32>,
    pub mask: Vec<u8>,
    pub pi: Vec<f32>,
    pub snr: Vec<f32>,
    pub pw: Vec<f32>,
    pub round: Vec<u8>,
    pub is_shop: Vec<u8>,
}

impl SampleBatch {
    pub fn len(&self) -> usize {
        self.pw.len()
    }

    pub fn push(
        &mut self,
        obs: &[f32; OBS_DIM],
        mask: &[bool; NUM_ACTIONS],
        pi: &[f32; NUM_ACTIONS],
        pw: f32, snr:f32,
        round: u8,
        is_shop: bool,
    ) {
        self.obs.extend_from_slice(obs);
        for &m in mask {
            self.mask.push(u8::from(m));
        }
        self.pi.extend_from_slice(pi);
        self.snr.push(snr);
        self.pw.push(pw);
        self.round.push(round);
        self.is_shop.push(u8::from(is_shop));
    }

    pub fn extend(&mut self, other: &SampleBatch) {
        self.obs.extend_from_slice(&other.obs);
        self.mask.extend_from_slice(&other.mask);
        self.pi.extend_from_slice(&other.pi);
        self.snr.extend_from_slice(&other.snr);
        self.pw.extend_from_slice(&other.pw);
        self.round.extend_from_slice(&other.round);
        self.is_shop.extend_from_slice(&other.is_shop);
    }

    pub fn trim_oldest_to(&mut self, cap: usize) {
        let n = self.len();
        if n <= cap {
            return;
        }
        let drop_n = n - cap;
        self.obs.drain(0..drop_n * OBS_DIM);
        self.mask.drain(0..drop_n * NUM_ACTIONS);
        self.pi.drain(0..drop_n * NUM_ACTIONS);
        self.snr.drain(0..drop_n);
        self.pw.drain(0..drop_n);
        self.round.drain(0..drop_n);
        self.is_shop.drain(0..drop_n);
    }
}

struct AnchorOut {
    survived_clear: bool,
    survived_zd: bool,
    batch: SampleBatch,
    cache_hits: usize,
    cache_total: usize,
    skipped: usize,
}

fn collect_anchor_episode<B: SearchBackend>(
    data: &GameData,
    backend: B,
    ep_seed: u64,
    max_round: Option<usize>,
    cliff_round: Option<usize>,
    cache: &mut LeafCache, cfg: Option<V4Config>, v43_opt: Option<V43Opt>,
) -> AnchorOut {
    let mut st = ChallengeState::new(data, ep_seed);
    let mut obs = [0.0f32; OBS_DIM];
    let mut mask = [false; NUM_ACTIONS];
    let mut lp = [0.0f32; NUM_ACTIONS];
    let hits0 = cache.hits;
    let tot0 = cache.total;
    let mut keep_rng = Rng::new(ep_seed ^ 0x517c_c1b7_2722_0a95);
    let mut batch = SampleBatch::default();
    let mut cleared = false;
    let mut skipped = 0usize;

    while !st.is_terminal() && max_round.is_none_or(|mr| st.round <= mr) {
        st.legal_action_mask(data, &mut mask);
        let cnt = mask.iter().filter(|x| **x).count();
        if cnt <= 1 {
            let act = mask.iter().position(|x| *x).unwrap_or(0);
            cleared = st.step(data, act).cleared;
            continue;
        }
        let is_strategic = matches!(st.phase, Phase::FamRuleSuggest | Phase::SoulShop);
        let is_cliff = st.lp == 0 || cliff_round.is_some_and(|cr| st.round + 3 >= cr && st.round <= cr);
        let rand_keep = keep_rng.chance_f32(0.20);

        let mut precomputed = false;
        let mut obs_ready = false;
        if cfg.is_none() && !is_strategic && !is_cliff && !rand_keep {
            st.write_obs(data, &mut obs);
            obs_ready = true;
            let has_bust = st.is_board_phase() && board_bust_risk(&obs).1 > 0.0;
            if !has_bust {
                backend.infer_actor_one_tls(&obs, &mask, &mut lp);
                let pol_act = select_greedy_action_canonical(&st,&lp, &mask);
                if symmetric_class_prob(&st, &mask, &lp, pol_act) >= ANCHOR_CONF_GATE {
                    skipped += 1;
                    cleared = st.step(data, pol_act).cleared;
                    continue;
                }
                precomputed = true;
            }
        }
        let dec = if let Some(config) = cfg {
            if let Some(opt) = v43_opt {
                select_best_action_v43_cached(data, backend, &st, cache, config, opt)
            } else {
                select_best_action_v4_cached(data, backend, &st, cache, config)
            }
        } else if precomputed {
            select_action_for_distill_precomputed(data, backend, &st, &obs, &mask, &lp, cache)
        } else {
            select_action_for_distill_cached(data, backend, &st, cache)
        };
        if cfg.is_some() && dec.level==0 {
            skipped+=1;
            // Retain confident prior-policy anchors on the same rand_keep / strategic / cliff
            // schedule as stock PVI (zero extra search cost: dec.pi is already softmax(lp)).
            if rand_keep || is_strategic || is_cliff {
                if !obs_ready {
                    st.write_obs(data, &mut obs);
                }
                batch.push(&obs, &mask, &dec.pi, 1.0, 1.0, st.round.min(99) as u8, st.phase == Phase::SoulShop);
            }
            cleared=st.step(data,dec.action).cleared;
            continue;
        }
        let is_crit = dec.disagreed || dec.low_conf || dec.has_bust_risk || is_strategic || is_cliff;
        let pw = if is_crit {
            Some(if dec.disagreed && is_cliff {
                4.0
            } else if dec.disagreed {
                3.0
            } else if is_cliff {
                2.5
            } else if dec.has_bust_risk {
                2.0
            } else {
                1.5
            })
        } else if rand_keep {
            Some(1.0)
        } else {
            None
        };
        if let Some(w) = pw {
            if !obs_ready {
                st.write_obs(data, &mut obs);
            }
            let snr=if cfg.is_some() && dec.disagreed {snr_weight(dec.d_gap,dec.r_hat)} else {1.};
            batch.push(&obs, &mask, &dec.pi, w, snr, st.round.min(99) as u8, st.phase == Phase::SoulShop);
        }
        cleared = st.step(data, dec.action).cleared;
    }
    let surv_clr = match max_round {
        Some(mr) => cleared || st.round > mr,
        None => cleared,
    };
    AnchorOut {
        survived_clear: surv_clr,
        survived_zd: surv_clr && st.total_busts == 0,
        batch,
        cache_hits: cache.hits - hits0,
        cache_total: cache.total - tot0,
        skipped,
    }
}

pub struct SearchPhaseOut {
    pub anchor_batch: SampleBatch,
    pub dagger_new: SampleBatch,
    pub srch_clr: f64,
    pub srch_nd: f64,
    pub cliff_clr: f64,
    pub dag_dis_pct: f64,
    pub cache_hit_pct: f64,
    pub gate_skips: usize,
}

pub fn run_search_oracle(
    data: &GameData,
    net: &CpuNet,
    anchor_eps: usize,
    cliff_round: Option<usize>,
    harvested: &[ChallengeState],
    hindsight: &[ChallengeState],
    seed: u64, cfg:Option<V4Config>, v43_opt: Option<V43Opt>,
) -> SearchPhaseOut {
    run_search_oracle_with_backend(
        data, net, anchor_eps, cliff_round, harvested, hindsight, seed, cfg, v43_opt,
        rayon::current_num_threads().max(1), None,
    )
}

#[allow(clippy::too_many_arguments)]
pub fn run_search_oracle_with_backend<B: SearchBackend + Sync>(
    data: &GameData,
    backend: B,
    anchor_eps: usize,
    cliff_round: Option<usize>,
    harvested: &[ChallengeState],
    hindsight: &[ChallengeState],
    seed: u64, cfg:Option<V4Config>, v43_opt: Option<V43Opt>,
    max_workers: usize,
    batcher_opt: Option<OracleBatcher<'_>>,
) -> SearchPhaseOut {
    let cliff_eps = match cliff_round {
        Some(cr) if cr < 99 && anchor_eps > 0 => (CLIFF_ROUND_BUDGET / cr.max(1)).min(MAX_CLIFF_ANCHOR_EPISODES),
        _ => 0,
    };
    enum Task<'a> {
        Anchor(u64),
        Cliff(u64),
        Dagger(&'a [ChallengeState]),
        Hindsight(&'a [ChallengeState]),
    }
    enum Out {
        Anchor(AnchorOut),
        Cliff(AnchorOut),
        Dagger(SampleBatch, usize, usize, usize),
    }

    let mut tasks = Vec::with_capacity(
        anchor_eps
            + cliff_eps
            + harvested.len().div_ceil(DAGGER_TASK_CHUNK)
            + hindsight.len().div_ceil(DAGGER_TASK_CHUNK),
    );
    for ep in 0..anchor_eps {
        tasks.push(Task::Anchor(seed + 50_000 + ep as u64));
    }
    for ep in 0..cliff_eps {
        tasks.push(Task::Cliff(seed + 75_000 + ep as u64));
    }
    for chunk in harvested.chunks(DAGGER_TASK_CHUNK) {
        tasks.push(Task::Dagger(chunk));
    }
    if cfg.is_some() {
        for chunk in hindsight.chunks(DAGGER_TASK_CHUNK) {
            tasks.push(Task::Hindsight(chunk));
        }
    }
    if tasks.is_empty() {
        return SearchPhaseOut {
            anchor_batch: SampleBatch::default(),
            dagger_new: SampleBatch::default(),
            srch_clr: 0.0,
            srch_nd: 0.0,
            cliff_clr: 0.0,
            dag_dis_pct: 0.0,
            cache_hit_pct: 0.0,
            gate_skips: 0,
        };
    }

    let next_task = AtomicUsize::new(0);
    let n_workers = max_workers.max(1).min(tasks.len());
    // If fewer tasks than max_workers, release unused worker slots immediately so GPU batcher never waits.
    if let Some(b) = batcher_opt {
        for _ in n_workers..max_workers {
            b.worker_done();
        }
    }
    let mut indexed: Vec<(usize, Out)> = (0..n_workers)
        .into_par_iter()
        .flat_map(|_| {
            let _guard = batcher_opt.map(OracleWorkerGuard::new);
            let mut local = Vec::new();
            let mut cache = LeafCache::new();
            loop {
                let idx = next_task.fetch_add(1, Ordering::Relaxed);
                if idx >= tasks.len() {
                    break;
                }
                let out = match tasks[idx] {
                    Task::Anchor(s) => Out::Anchor(collect_anchor_episode(data, backend, s, None, cliff_round, &mut cache, cfg, v43_opt)),
                    Task::Cliff(s) => Out::Cliff(collect_anchor_episode(data, backend, s, cliff_round, cliff_round, &mut cache, cfg, v43_opt)),
                    Task::Dagger(chunk) => {
                        let (h0, t0) = (cache.hits, cache.total);
                        let cn = chunk.len();
                        let mut c_obs = vec![0.0f32; cn * OBS_DIM];
                        let mut c_mask = vec![false; cn * NUM_ACTIONS];
                        let mut c_lp = vec![0.0f32; cn * NUM_ACTIONS];
                        for (i, hst) in chunk.iter().enumerate() {
                            hst.write_obs(data, &mut c_obs[i * OBS_DIM..(i + 1) * OBS_DIM]);
                            hst.legal_action_mask(data, &mut c_mask[i * NUM_ACTIONS..(i + 1) * NUM_ACTIONS]);
                        }
                        backend.infer_batch_actor_seq(&c_obs, &c_mask, cn, &mut c_lp);
                        let mut sb = SampleBatch::default();
                        let mut dis = 0usize;
                        for (i, hst) in chunk.iter().enumerate() {
                            let mut o = [0.0f32; OBS_DIM];
                            let mut m = [false; NUM_ACTIONS];
                            let mut lp = [0.0f32; NUM_ACTIONS];
                            o.copy_from_slice(&c_obs[i * OBS_DIM..(i + 1) * OBS_DIM]);
                            m.copy_from_slice(&c_mask[i * NUM_ACTIONS..(i + 1) * NUM_ACTIONS]);
                            lp.copy_from_slice(&c_lp[i * NUM_ACTIONS..(i + 1) * NUM_ACTIONS]);
                            let dec = if let Some(config) = cfg {
                                if let Some(opt) = v43_opt {
                                    v43_precomputed(data, backend, hst, &mut cache, config, opt, &o, &m, &lp)
                                } else {
                                    v4_precomputed(data, backend, hst, &mut cache, config, &o, &m, &lp)
                                }
                            } else { select_action_for_distill_precomputed(data, backend, hst, &o, &m, &lp, &mut cache) };
                            if cfg.is_some() && dec.level==0 {
                                // Keep confident harvested states as 1.0-weight sharp anchors instead of dropping
                                // them, preventing dagger_pool from becoming 100% high-entropy uncertain states.
                                sb.push(&o, &m, &dec.pi, 1.0, 1.0, hst.round.min(99) as u8, hst.phase == Phase::SoulShop);
                                continue;
                            }
                            if dec.disagreed {
                                dis += 1;
                            }
                            let pw = if dec.disagreed { 6.0 } else { 1.5 };
                            let snr=if cfg.is_some() && dec.disagreed {snr_weight(dec.d_gap,dec.r_hat)} else {1.};
                            sb.push(&o, &m, &dec.pi, pw, snr, hst.round.min(99) as u8, hst.phase == Phase::SoulShop);
                        }
                        Out::Dagger(sb, dis, cache.hits - h0, cache.total - t0)
                    }
                    Task::Hindsight(chunk) => {
                        // V4.2 Pre-Death Hindsight Search Replay (Guardrails #2 & #3):
                        // Forced L2 H=2 full 99-round global utility search; strictly keep ONLY
                        // genuine high-SNR rescues (`disagreed && d_gap > r_hat`), dropping
                        // unsolvable bad-RNG dead states so they never pollute Actor gradients.
                        let (h0, t0) = (cache.hits, cache.total);
                        let cn = chunk.len();
                        let mut c_obs = vec![0.0f32; cn * OBS_DIM];
                        let mut c_mask = vec![false; cn * NUM_ACTIONS];
                        let mut c_lp = vec![0.0f32; cn * NUM_ACTIONS];
                        for (i, hst) in chunk.iter().enumerate() {
                            hst.write_obs(data, &mut c_obs[i * OBS_DIM..(i + 1) * OBS_DIM]);
                            hst.legal_action_mask(data, &mut c_mask[i * NUM_ACTIONS..(i + 1) * NUM_ACTIONS]);
                        }
                        backend.infer_batch_actor_seq(&c_obs, &c_mask, cn, &mut c_lp);
                        let mut sb = SampleBatch::default();
                        let mut dis = 0usize;
                        let mut hs_cfg = cfg.unwrap();
                        hs_cfg.force_l2 = true;
                        for (i, hst) in chunk.iter().enumerate() {
                            let mut o = [0.0f32; OBS_DIM];
                            let mut m = [false; NUM_ACTIONS];
                            let mut lp = [0.0f32; NUM_ACTIONS];
                            o.copy_from_slice(&c_obs[i * OBS_DIM..(i + 1) * OBS_DIM]);
                            m.copy_from_slice(&c_mask[i * NUM_ACTIONS..(i + 1) * NUM_ACTIONS]);
                            lp.copy_from_slice(&c_lp[i * NUM_ACTIONS..(i + 1) * NUM_ACTIONS]);
                            let dec = if let Some(opt) = v43_opt {
                                v43_precomputed(data, backend, hst, &mut cache, hs_cfg, opt, &o, &m, &lp)
                            } else {
                                v4_precomputed(data, backend, hst, &mut cache, hs_cfg, &o, &m, &lp)
                            };
                            if dec.disagreed && dec.d_gap > dec.r_hat {
                                dis += 1;
                                let snr = snr_weight(dec.d_gap, dec.r_hat);
                                sb.push(&o, &m, &dec.pi, 5.0, snr, hst.round.min(99) as u8, hst.phase == Phase::SoulShop);
                            }
                        }
                        Out::Dagger(sb, dis, cache.hits - h0, cache.total - t0)
                    }
                };
                local.push((idx, out));
            }
            local
        })
        .collect();
    indexed.sort_unstable_by_key(|(i, _)| *i);

    let mut anchor_batch = SampleBatch::default();
    let mut dagger_new = SampleBatch::default();
    let (mut a_clr, mut a_zd, mut a_tot) = (0usize, 0usize, 0usize);
    let (mut c_clr, mut c_tot) = (0usize, 0usize);
    let (mut dag_dis, mut hits, mut tot, mut skips) = (0usize, 0usize, 0usize, 0usize);

    for (_, o) in indexed {
        match o {
            Out::Anchor(a) => {
                a_tot += 1;
                if a.survived_clear { a_clr += 1; }
                if a.survived_zd { a_zd += 1; }
                hits += a.cache_hits;
                tot += a.cache_total;
                skips += a.skipped;
                anchor_batch.extend(&a.batch);
            }
            Out::Cliff(c) => {
                c_tot += 1;
                if c.survived_clear { c_clr += 1; }
                hits += c.cache_hits;
                tot += c.cache_total;
                skips += c.skipped;
                anchor_batch.extend(&c.batch);
            }
            Out::Dagger(sb, dis, h, t) => {
                dag_dis += dis;
                hits += h;
                tot += t;
                dagger_new.extend(&sb);
            }
        }
    }
    let dn_len = dagger_new.len().max(1) as f64;
    SearchPhaseOut {
        anchor_batch,
        dagger_new,
        srch_clr: (a_clr as f64) * 100.0 / (a_tot.max(1) as f64),
        srch_nd: (a_zd as f64) * 100.0 / (a_tot.max(1) as f64),
        cliff_clr: if c_tot > 0 { (c_clr as f64) * 100.0 / (c_tot as f64) } else { 0.0 },
        dag_dis_pct: (dag_dis as f64) * 100.0 / dn_len,
        cache_hit_pct: (hits as f64) * 100.0 / (tot.max(1) as f64),
        gate_skips: skips,
    }
}
