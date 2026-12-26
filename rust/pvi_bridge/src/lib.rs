//! Isolated Stage-2 AlphaZero PVI & Stage-3 Student Distillation Rust FFI Bridge.
//! Completely separate from Stage-1 PPO (`v3_bridge.dll`) so it compiles & runs cleanly
//! without locking or interfering with an active PPO training run.
//! Mirrors upstream `pukey-ai` (`3c5293d`, MIT OR Apache-2.0).

mod gpu_batcher;
mod pol_collect;
mod search_oracle;
mod snapshot_bank;

use std::ffi::{CStr, c_char};
use std::path::Path;
use std::slice;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::Arc;
use std::thread::JoinHandle;
use std::time::Instant;

use pukey_engine::cpu_infer::CpuNet;
use pukey_engine::search::{LeafCache, select_best_action_cached, select_best_action_math_cached};
use pukey_engine::select_greedy_action_canonical;
use pukey_engine::search::{V4Config, V43Opt, select_best_action_v4_cached, select_best_action_v43_cached};
use pukey_sim::{Action, ChallengeState, GameData, NUM_ACTIONS, OBS_DIM, Phase, Rng};
use rayon::prelude::*;

use crate::gpu_batcher::{
    ActorBackend, ActorGpuBatcher, ActorWorkerExitGuard, EnsembleGpuBatcher,
    EnsembleGpuSearchBackend, EnsembleWorkerExitGuard, GpuActorBackend, GpuBatcher,
    GpuSearchBackend, WorkerExitGuard,
};
use crate::pol_collect::{
    MAX_ROUND_REPEAT, RolloutBatchSpec, collect_policy_episodes_batched,
    collect_policy_episodes_with_backend,
};
use crate::search_oracle::{
    DAGGER_POOL_DECAY, MAX_DAGGER_POOL, OracleBatcher, SampleBatch, SearchPhaseOut,
    run_search_oracle, run_search_oracle_with_backend,
};
use crate::snapshot_bank::{
    RECENT_CRISIS_TTL, SnapshotBank, SnapshotSource, generate_explore_random,
    load_cliff_bench_jsonl, save_cliff_bench_jsonl,
};

const MAX_HARVESTED_PER_ITER: usize = 12_000;
const MAX_HINDSIGHT_PER_ITER: usize = 2_000;
const CRITIC_REFIT_EPOCHS: usize = 2;

fn sample_ordered_cap(items: Vec<ChallengeState>, cap: usize, rng: &mut Rng) -> Vec<ChallengeState> {
    if items.len() <= cap {
        return items;
    }
    let mut keep: Vec<usize> = (0..items.len()).collect();
    for i in 0..cap {
        let j = i + rng.gen_range(items.len() - i);
        keep.swap(i, j);
    }
    keep.truncate(cap);
    keep.sort_unstable();
    let mut out = Vec::with_capacity(cap);
    let mut it = items.into_iter().enumerate();
    for target in keep {
        for (idx, st) in it.by_ref() {
            if idx == target {
                out.push(st);
                break;
            }
        }
    }
    out
}

pub struct PviEngine {
    cfg:Option<V4Config>,
    v43_deep:bool,
    lp_gamma:bool,
    hindsight_enabled:bool,
    smoke:bool,
    mc_y05:Vec<f32>,
    data: GameData,
    bank: SnapshotBank,
    rng: Rng,
    dagger_pool: SampleBatch,
    // Staged per-iteration buffers read by Python after collect/search
    harvested: Vec<ChallengeState>,
    hindsight: Vec<ChallengeState>,
    cliff_round: Option<usize>,
    mc_obs: Vec<f32>,
    mc_ret: Vec<f32>,
    mc_yr: Vec<f32>,
    mc_yc: Vec<f32>,
    mc_ynd: Vec<f32>,
    mc_sched: Vec<i64>,
    mc_sched_lens: [usize; CRITIC_REFIT_EPOCHS],
    last_anchor: SampleBatch,
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn pvi_engine_new(bank_path: *const c_char, seed: u64, smoke:u8) -> *mut PviEngine {
    let data = GameData::load_embedded().expect("embedded GameData");
    let mut bank = if !bank_path.is_null() {
        let p = unsafe { CStr::from_ptr(bank_path) }.to_str().unwrap_or("");
        if !p.is_empty() && Path::new(p).exists() {
            SnapshotBank::load_jsonl(Path::new(p), &data).unwrap_or_else(|_| SnapshotBank::new())
        } else {
            SnapshotBank::new()
        }
    } else {
        SnapshotBank::new()
    };
    if smoke==0 && bank.explore_random_len() < 128 {
        for st in generate_explore_random(&data, 128 - bank.explore_random_len(), seed ^ 0x61a9_7700) {
            bank.push_explore(st);
        }
    }
    Box::into_raw(Box::new(PviEngine {
        cfg:None, v43_deep:false, lp_gamma:false, hindsight_enabled:false, smoke:smoke!=0, mc_y05:Vec::new(),
        data,
        bank,
        rng: Rng::new(seed ^ 0x9e37_79b9_7f4a_7c15),
        dagger_pool: SampleBatch::default(),
        harvested: Vec::new(),
        hindsight: Vec::new(),
        cliff_round: None,
        mc_obs: Vec::new(),
        mc_ret: Vec::new(),
        mc_yr: Vec::new(),
        mc_yc: Vec::new(),
        mc_ynd: Vec::new(),
        mc_sched: Vec::new(),
        mc_sched_lens: [0; CRITIC_REFIT_EPOCHS],
        last_anchor: SampleBatch::default(),
    }))
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn pvi_engine_free(eng: *mut PviEngine) {
    if !eng.is_null() {
        drop(unsafe { Box::from_raw(eng) });
    }
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn pvi_engine_save_bank(eng: *mut PviEngine, path: *const c_char) -> i32 {
    let eng = unsafe { &*eng };
    let Ok(p) = unsafe { CStr::from_ptr(path) }.to_str() else {
        return -1;
    };
    match eng.bank.save_jsonl(Path::new(p)) {
        Ok(()) => 0,
        Err(_) => -2,
    }
}

/// Step 1 of a PVI iteration: collect Fresh + Bank policy rollouts using 20-thread batched MKL,
/// update SnapshotBank, harvest combat/Win-Shop states, and assemble the round-balanced +
/// bust-boosted unique MC dataset for 2-epoch BF16 Critic refit.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn pvi_collect_and_build_mc(
    eng: *mut PviEngine,
    pukey_path: *const c_char,
    pol_eps: usize,
    pol_seed: u64,
    out_stats: *mut f64, // 25 floats, including clean counts and next-cycle weights
) -> i32 {
    let eng = unsafe { &mut *eng };
    let Ok(ps) = unsafe { CStr::from_ptr(pukey_path) }.to_str() else { return -1; };
    let Ok(net) = CpuNet::load_pukey(Path::new(ps)) else { return -2; };
    let stats = collect_and_build_mc_inner(eng, &net, pol_eps, pol_seed, 0, None, None);
    let out = unsafe { slice::from_raw_parts_mut(out_stats, 25) };
    out.copy_from_slice(&stats);
    0
}

struct SendPviEng(*mut PviEngine);
unsafe impl Send for SendPviEng {}

pub struct GpuCollectJob {
    batcher: Arc<ActorGpuBatcher>,
    handle: Option<JoinHandle<[f64; 25]>>,
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn pvi_collect_gpu_start(
    eng: *mut PviEngine,
    pukey_path: *const c_char,
    pol_eps: usize,
    pol_seed: u64,
    target_batch: usize,
    max_batch: usize,
    min_gpu_batch: usize,
    n_workers: usize,
) -> *mut GpuCollectJob {
    let Ok(ps) = unsafe { CStr::from_ptr(pukey_path) }.to_str() else { return std::ptr::null_mut(); };
    let Ok(net) = CpuNet::load_pukey(Path::new(ps)) else { return std::ptr::null_mut(); };
    let nw = n_workers.max(1);
    let batcher = ActorGpuBatcher::new(nw, target_batch, max_batch, min_gpu_batch);
    let b_thread = Arc::clone(&batcher);
    let send_eng = SendPviEng(eng);

    let handle = std::thread::spawn(move || {
        let eng_ptr = send_eng;
        let eng_ref = unsafe { &mut *eng_ptr.0 };
        let pool = rayon::ThreadPoolBuilder::new()
            .num_threads(nw)
            .build()
            .expect("gpu collect rayon pool");
        let backend = GpuActorBackend { cpu: &net, batcher: &b_thread };
        let res = collect_and_build_mc_inner(
            eng_ref, backend, pol_eps, pol_seed, nw, Some(&b_thread), Some(&pool),
        );
        b_thread.mark_finished();
        res
    });

    Box::into_raw(Box::new(GpuCollectJob {
        batcher,
        handle: Some(handle),
    }))
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn pvi_collect_gpu_poll(
    job: *mut GpuCollectJob,
    obs_out: *mut f32,
    mask_out: *mut u8,
    max_batch: usize,
    timeout_us: u64,
) -> usize {
    let job = unsafe { &*job };
    let obs = unsafe { slice::from_raw_parts_mut(obs_out, max_batch * OBS_DIM) };
    let mask = unsafe { slice::from_raw_parts_mut(mask_out, max_batch * NUM_ACTIONS) };
    job.batcher.poll_batch(obs, mask, timeout_us)
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn pvi_collect_gpu_complete(
    job: *mut GpuCollectJob,
    lp_in: *const f32,
    n: usize,
) {
    let job = unsafe { &*job };
    let lp = unsafe { slice::from_raw_parts(lp_in, n * NUM_ACTIONS) };
    job.batcher.complete_batch(lp);
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn pvi_collect_gpu_finish(
    job: *mut GpuCollectJob,
    out_stats: *mut f64, // 25 standard floats
) -> i32 {
    if job.is_null() { return -1; }
    let mut job = unsafe { Box::from_raw(job) };
    job.batcher.abort();
    let Some(h) = job.handle.take() else { return -2; };
    let Ok(stats) = h.join() else { return -3; };
    let out = unsafe { slice::from_raw_parts_mut(out_stats, 25) };
    out.copy_from_slice(&stats);
    0
}

fn collect_and_build_mc_inner<B: ActorBackend>(
    eng: &mut PviEngine,
    backend: B,
    pol_eps: usize,
    pol_seed: u64,
    n_workers: usize,
    batcher: Option<&ActorGpuBatcher>,
    pool: Option<&rayon::ThreadPool>,
) -> [f64; 25] {
    let t0 = Instant::now();
    eng.bank.advance_clock_and_expire(RECENT_CRISIS_TTL);
    let col = if let Some(p) = pool {
        p.install(|| {
            collect_policy_episodes_with_backend(
                &eng.data,
                backend,
                RolloutBatchSpec::Fresh { episodes: pol_eps, base_seed: pol_seed },
                eng.lp_gamma,
                eng.bank.hazard,
                n_workers,
                batcher,
            )
        })
    } else {
        collect_policy_episodes_with_backend(
            &eng.data,
            backend,
            RolloutBatchSpec::Fresh { episodes: pol_eps, base_seed: pol_seed },
            eng.lp_gamma,
            eng.bank.hazard,
            n_workers,
            batcher,
        )
    };
    let mut mc = col.mc;
    // Compute the curriculum exclusively from completed fresh, unperturbed
    // training games before mixing in bank trajectories or validating candidates.
    let mut deaths = [0usize;6];
    for &r in &mc.fail_rounds { deaths[pukey_sim::band(r)] += 1; }
    let mut alive = col.clean_count;
    let entered = std::array::from_fn(|i| {
        let n = alive;
        alive -= deaths[i];
        n
    });
    let q = pukey_engine::hazard_weights(deaths,entered,0.65,0.005);
    let (mut shop_h, mut comb_h) = (Vec::new(), Vec::new());
    for st in col.harvested {
        if st.phase == Phase::SoulShop { shop_h.push(st); } else { comb_h.push(st); }
    }
    let shop_h = sample_ordered_cap(shop_h, MAX_HARVESTED_PER_ITER, &mut eng.rng);
    let comb_cap = MAX_HARVESTED_PER_ITER.saturating_sub(shop_h.len());
    let mut harvested = sample_ordered_cap(comb_h, comb_cap, &mut eng.rng);
    harvested.extend(shop_h);

    for st in col.bank_crisis { eng.bank.push_crisis(st); }
    for st in col.bank_rewinds { eng.bank.push_milestone(st, SnapshotSource::MilestoneRewind); }
    for st in col.bank_survivals { eng.bank.push_milestone(st, SnapshotSource::MilestoneSurvival); }
    if !eng.smoke && !eng.bank.is_empty() {
        let bank_eps = (pol_eps / 4).max(16);
        let b_states = eng.bank.sample_bank_states(
            &eng.data, bank_eps, 0.35, &mut eng.rng, pol_seed ^ 0x4444_8888,
        );
        let b_col = if let Some(p) = pool {
            p.install(|| {
                collect_policy_episodes_with_backend(
                    &eng.data, backend, RolloutBatchSpec::Bank(&b_states),
                    eng.lp_gamma, eng.bank.hazard, n_workers, batcher,
                )
            })
        } else {
            collect_policy_episodes_with_backend(
                &eng.data, backend, RolloutBatchSpec::Bank(&b_states),
                eng.lp_gamma, eng.bank.hazard, n_workers, batcher,
            )
        };
        mc.extend(b_col.mc);
        let b_h = sample_ordered_cap(b_col.harvested, MAX_HARVESTED_PER_ITER / 2, &mut eng.rng);
        harvested.extend(b_h);
    }
    if let Some(b) = batcher {
        b.mark_finished();
    }

    eng.cliff_round = mc.p75_fail_round();
    if eng.smoke {
        // A tiny real SelectGlass root bounds smoke search even with random weights.
        let mut st=ChallengeState::new(&eng.data,pol_seed);
        st.step(&eng.data,Action::AcceptBoard.to_index());
        st.step(&eng.data,Action::EndTrickPhase.to_index());
        harvested.retain(|x|matches!(x.phase,Phase::SelectGlass|Phase::BoardReroll));
        harvested.truncate(4);
        harvested.push(st);
    } else if let Some(q)=eng.bank.hazard {
        // Strictly lossless without-replacement weighted quota sampling across the 6 round bands
        // (eliminates duplicate states being re-searched redundantly across threads).
        let count = harvested.len();
        let mut buckets: [Vec<ChallengeState>; 6] = Default::default();
        for st in harvested {
            buckets[pukey_sim::band(st.round)].push(st);
        }
        for b in &mut buckets {
            eng.rng.shuffle(b);
        }
        let mut taken = [0usize; 6];
        let mut out = Vec::with_capacity(count);
        while out.len() < count {
            let mut active_mass = 0.0f32;
            let mut any_left = false;
            for i in 0..6 {
                if taken[i] < buckets[i].len() {
                    active_mass += q[i].max(1e-6);
                    any_left = true;
                }
            }
            if !any_left {
                break;
            }
            let rem = count - out.len();
            let mut added = 0usize;
            for i in 0..6 {
                let avail = buckets[i].len() - taken[i];
                if avail == 0 { continue; }
                let quota = ((rem as f32) * (q[i].max(1e-6) / active_mass)).floor() as usize;
                let k = quota.min(avail).min(count - out.len());
                if k > 0 {
                    out.extend(buckets[i][taken[i]..taken[i] + k].iter().cloned());
                    taken[i] += k;
                    added += k;
                }
            }
            if added == 0 {
                let j = eng.rng.weighted_index(6, |i| if taken[i] < buckets[i].len() { q[i].max(1e-6) } else { 0.0 });
                out.push(buckets[j][taken[j]].clone());
                taken[j] += 1;
            }
        }
        harvested = out;
    }
    eng.harvested = harvested;
    eng.hindsight = if eng.hindsight_enabled && !eng.smoke {
        sample_ordered_cap(col.hindsight, MAX_HINDSIGHT_PER_ITER, &mut eng.rng)
    } else {
        Vec::new()
    };

    // Build exact upstream round-balanced + bust-boosted 2-epoch unique MC schedule
    let n_mc = mc.len();
    eng.mc_obs.clear();
    eng.mc_ret.clear();
    eng.mc_yr.clear();
    eng.mc_yc.clear();
    eng.mc_ynd.clear();
    eng.mc_y05.clear();
    eng.mc_sched.clear();
    eng.mc_sched_lens = [0; CRITIC_REFIT_EPOCHS];

    if n_mc > 0 {
        let mut slots: Vec<Vec<usize>> = vec![Vec::new(); 100];
        for (i, &r) in mc.round.iter().enumerate() {
            slots[(r as usize).min(99)].push(i);
        }
        let mut active: Vec<(usize, Vec<usize>)> =
            slots.into_iter().enumerate().filter(|(_, v)| !v.is_empty()).collect();
        let n_act = active.len();
        let mut counts=[0usize;6];
        for (r,_) in &active { counts[pukey_sim::band(*r)]+=1; }
        let mut sz: Vec<usize> = active.iter().map(|(_, v)| v.len()).collect();
        sz.sort_unstable();
        let base_cap = sz[sz.len() / 4].clamp(1, 2_000);
        let tot_busts: usize = active.iter().map(|&(r, _)| mc.bust_round_counts[r]).sum();

        let mut remap = vec![u32::MAX; n_mc];
        let mut unique: Vec<usize> = Vec::new();
        for ep in 0..CRITIC_REFIT_EPOCHS {
            let mut ep_idx = Vec::new();
            for (r, bucket) in &mut active {
                eng.rng.shuffle(bucket);
                let boost = if tot_busts > 0 {
                    let frac = (mc.bust_round_counts[*r] as f64) / (tot_busts as f64);
                    ((base_cap as f64) * frac * (n_act as f64) * 0.25).round() as usize
                } else {
                    0
                };
                let quota=if let Some(q)=eng.bank.hazard {
                    let b=pukey_sim::band(*r);
                    let mass:f32=(0..6).filter(|&i|counts[i]>0).map(|i|q[i]).sum();
                    ((base_cap*n_act) as f32*q[b]/(mass*counts[b] as f32)).round().max(1.) as usize
                } else {base_cap+boost};
                let target = quota.min(bucket.len() * MAX_ROUND_REPEAT);
                for _ in 0..(target / bucket.len()) {
                    ep_idx.extend_from_slice(bucket);
                }
                ep_idx.extend_from_slice(&bucket[..(target % bucket.len())]);
            }
            eng.rng.shuffle(&mut ep_idx);
            eng.mc_sched_lens[ep] = ep_idx.len();
            for orig in ep_idx {
                let id = if remap[orig] == u32::MAX {
                    let nid = unique.len() as u32;
                    remap[orig] = nid;
                    unique.push(orig);
                    nid
                } else {
                    remap[orig]
                };
                eng.mc_sched.push(id as i64);
            }
        }
        let n_u = unique.len();
        eng.mc_obs.resize(n_u * OBS_DIM, 0.0);
        let chunks = &mc.obs_chunks;
        let locs = &mc.obs_loc;
        eng.mc_obs
            .par_chunks_exact_mut(OBS_DIM)
            .zip(unique.par_iter())
            .for_each(|(dst, &orig)| {
                let (ci, si) = locs[orig];
                let s = si as usize;
                dst.copy_from_slice(&chunks[ci as usize][s * OBS_DIM..(s + 1) * OBS_DIM]);
            });
        eng.mc_ret = unique.iter().map(|&o| mc.ret[o]).collect();
        eng.mc_yr = unique.iter().map(|&o| mc.round_win[o]).collect();
        eng.mc_yc = unique.iter().map(|&o| mc.run_clear[o]).collect();
        eng.mc_y05 = unique.iter().map(|&o|mc.end05[o]).collect();
        eng.mc_ynd = unique.iter().map(|&o| mc.run_nd[o]).collect();
    }

    let mut out = [0.0f64; 25];
    out[12] = col.clean_count as f64;
    for i in 0..6 {
        out[13+i] = deaths[i] as f64;
        out[19+i] = q[i] as f64;
    }
    out[0] = eng.mc_ret.len() as f64;
    out[1] = eng.mc_sched_lens[0] as f64;
    out[2] = eng.mc_sched_lens[1] as f64;
    out[3] = eng.cliff_round.unwrap_or(0) as f64;
    out[4] = col.pol_col_clr;
    out[5] = col.pol_col_nd;
    out[6] = col.explore_eps as f64;
    out[7] = eng.harvested.len() as f64;
    out[8] = n_mc as f64;
    out[9] = eng.bank.recent_crisis_len() as f64;
    out[10] = eng.bank.milestone_len() as f64;
    out[11] = t0.elapsed().as_secs_f64();
    out
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn pvi_copy_mc(
    eng: *mut PviEngine,
    obs_out: *mut f32,
    ret_out: *mut f32,
    yr_out: *mut f32,
    yc_out: *mut f32,
    ynd_out: *mut f32, y05_out:*mut f32,
    sched_out: *mut i64,
) {
    let eng = unsafe { &mut *eng };
    let n = eng.mc_ret.len();
    if n > 0 {
        unsafe {
            slice::from_raw_parts_mut(obs_out, n * OBS_DIM).copy_from_slice(&eng.mc_obs);
            slice::from_raw_parts_mut(ret_out, n).copy_from_slice(&eng.mc_ret);
            slice::from_raw_parts_mut(yr_out, n).copy_from_slice(&eng.mc_yr);
            slice::from_raw_parts_mut(yc_out, n).copy_from_slice(&eng.mc_yc);
            slice::from_raw_parts_mut(y05_out,n).copy_from_slice(&eng.mc_y05);
            slice::from_raw_parts_mut(ynd_out, n).copy_from_slice(&eng.mc_ynd);
        }
    }
    if !eng.mc_sched.is_empty() {
        unsafe {
            slice::from_raw_parts_mut(sched_out, eng.mc_sched.len()).copy_from_slice(&eng.mc_sched);
        }
    }
    // Free temporary MC staging memory immediately after handoff
    eng.mc_obs = Vec::new();
    eng.mc_ret = Vec::new();
    eng.mc_yr = Vec::new();
    eng.mc_yc = Vec::new();
    eng.mc_ynd = Vec::new();
    eng.mc_y05 = Vec::new();
    eng.mc_sched = Vec::new();
}

/// Step 2 of a PVI iteration: load updated Critic `.pukey`, run parallel MKL Expectimax search
/// over Anchor + Cliff + Harvested DAgger tasks, decay & merge `dagger_pool`, and stage data.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn pvi_run_search(
    eng: *mut PviEngine,
    pukey_path: *const c_char,
    anchor_eps: usize,
    iter_seed: u64,
    out_stats: *mut f64, // 10 floats
) -> i32 {
    let eng = unsafe { &mut *eng };
    let Ok(ps) = unsafe { CStr::from_ptr(pukey_path) }.to_str() else { return -1; };
    let Ok(net) = CpuNet::load_pukey(Path::new(ps)) else { return -2; };

    let t0 = Instant::now();
    // THEORY17-T2: V4 search natively supports both twin (`raw_sigma > 0`) and clean Stock (`raw_sigma = 0` via `b0_cal`) critics.
    let v43_opt = eng.v43_deep.then_some(V43Opt { deep_early: true, ..V43Opt::default() });
    let res = run_search_oracle(
        &eng.data,
        &net,
        anchor_eps,
        eng.cliff_round,
        &eng.harvested,
        &eng.hindsight,
        iter_seed, eng.cfg, v43_opt,
    );
    eng.harvested.clear();
    eng.hindsight.clear();

    for w in &mut eng.dagger_pool.pw {
        *w *= DAGGER_POOL_DECAY;
    }
    let dag_new = res.dagger_new.len();
    eng.dagger_pool.extend(&res.dagger_new);
    eng.dagger_pool.trim_oldest_to(MAX_DAGGER_POOL);
    eng.last_anchor = res.anchor_batch;

    let out = unsafe { slice::from_raw_parts_mut(out_stats, 10) };
    out[0] = eng.dagger_pool.len() as f64;
    out[1] = eng.last_anchor.len() as f64;
    out[2] = dag_new as f64;
    out[3] = res.srch_clr;
    out[4] = res.srch_nd;
    out[5] = res.cliff_clr;
    out[6] = res.dag_dis_pct;
    out[7] = res.cache_hit_pct;
    out[8] = res.gate_skips as f64;
    out[9] = t0.elapsed().as_secs_f64();
    0
}

pub struct GpuSearchJob {
    eng: *mut PviEngine,
    batcher: Arc<GpuBatcher>,
    handle: Option<JoinHandle<SearchPhaseOut>>,
    t0: Instant,
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn pvi_search_gpu_start(
    eng: *mut PviEngine,
    pukey_path: *const c_char,
    anchor_eps: usize,
    iter_seed: u64,
    target_batch: usize,
    max_batch: usize,
    min_gpu_batch: usize,
    n_workers: usize,
) -> *mut GpuSearchJob {
    let eng_ref = unsafe { &mut *eng };
    let Ok(ps) = unsafe { CStr::from_ptr(pukey_path) }.to_str() else { return std::ptr::null_mut(); };
    let Ok(net) = CpuNet::load_pukey(Path::new(ps)) else { return std::ptr::null_mut(); };
    let Ok(data) = GameData::load_embedded() else { return std::ptr::null_mut(); };

    let harvested = std::mem::take(&mut eng_ref.harvested);
    let hindsight = std::mem::take(&mut eng_ref.hindsight);
    let cliff_round = eng_ref.cliff_round;
    let cfg = eng_ref.cfg;
    let v43_opt = eng_ref.v43_deep.then_some(V43Opt { deep_early: true, ..V43Opt::default() });
    let nw = n_workers.max(1);
    let batcher = GpuBatcher::new(nw, target_batch, max_batch, min_gpu_batch);
    let b_thread = Arc::clone(&batcher);
    let t0 = Instant::now();

    let handle = std::thread::spawn(move || {
        let pool = rayon::ThreadPoolBuilder::new()
            .num_threads(nw)
            .build()
            .expect("gpu search rayon pool");
        let res = pool.install(|| {
            let backend = GpuSearchBackend { cpu: &net, batcher: &b_thread };
            run_search_oracle_with_backend(
                &data, backend, anchor_eps, cliff_round, &harvested, &hindsight,
                iter_seed, cfg, v43_opt, nw, Some(OracleBatcher::Single(&b_thread)),
            )
        });
        b_thread.mark_finished();
        res
    });

    Box::into_raw(Box::new(GpuSearchJob {
        eng,
        batcher,
        handle: Some(handle),
        t0,
    }))
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn pvi_search_gpu_poll(
    job: *mut GpuSearchJob,
    obs_out: *mut f32,
    max_batch: usize,
    timeout_us: u64,
) -> usize {
    let job = unsafe { &*job };
    let obs = unsafe { slice::from_raw_parts_mut(obs_out, max_batch * OBS_DIM) };
    job.batcher.poll_batch(obs, timeout_us)
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn pvi_search_gpu_complete(
    job: *mut GpuSearchJob,
    rows_in: *const f32,
    n: usize,
) {
    let job = unsafe { &*job };
    let rows = unsafe { slice::from_raw_parts(rows_in as *const [f32; 6], n) };
    job.batcher.complete_batch(rows);
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn pvi_search_gpu_finish(
    job: *mut GpuSearchJob,
    out_stats: *mut f64, // 12 floats: 10 standard + [gpu_batches, gpu_leaves]
) -> i32 {
    if job.is_null() {
        return -1;
    }
    let mut job = unsafe { Box::from_raw(job) };
    job.batcher.abort();
    let Some(h) = job.handle.take() else { return -2; };
    let Ok(res) = h.join() else { return -3; };
    let eng = unsafe { &mut *job.eng };

    for w in &mut eng.dagger_pool.pw {
        *w *= DAGGER_POOL_DECAY;
    }
    let dag_new = res.dagger_new.len();
    eng.dagger_pool.extend(&res.dagger_new);
    eng.dagger_pool.trim_oldest_to(MAX_DAGGER_POOL);
    eng.last_anchor = res.anchor_batch;

    let (gb, gl) = job.batcher.stats();
    let out = unsafe { slice::from_raw_parts_mut(out_stats, 12) };
    out[0] = eng.dagger_pool.len() as f64;
    out[1] = eng.last_anchor.len() as f64;
    out[2] = dag_new as f64;
    out[3] = res.srch_clr;
    out[4] = res.srch_nd;
    out[5] = res.cliff_clr;
    out[6] = res.dag_dis_pct;
    out[7] = res.cache_hit_pct;
    out[8] = res.gate_skips as f64;
    out[9] = job.t0.elapsed().as_secs_f64();
    out[10] = gb as f64;
    out[11] = gl as f64;
    0
}

pub struct GpuEnsembleSearchJob {
    eng: *mut PviEngine,
    batcher: Arc<EnsembleGpuBatcher>,
    handle: Option<JoinHandle<SearchPhaseOut>>,
    t0: Instant,
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn pvi_search_ensemble_gpu_start(
    eng: *mut PviEngine,
    pukey_path: *const c_char,
    anchor_eps: usize,
    iter_seed: u64,
    deep_early: u8,
    k_models: usize,
    lam_lp0: f32,
    lam_lp1: f32,
    lam_lp2: f32,
    target_batch: usize,
    max_batch: usize,
    n_workers: usize,
) -> *mut GpuEnsembleSearchJob {
    let eng_ref = unsafe { &mut *eng };
    let Ok(ps) = unsafe { CStr::from_ptr(pukey_path) }.to_str() else { return std::ptr::null_mut(); };
    let Ok(net) = CpuNet::load_pukey(Path::new(ps)) else { return std::ptr::null_mut(); };
    let Ok(data) = GameData::load_embedded() else { return std::ptr::null_mut(); };

    let harvested = std::mem::take(&mut eng_ref.harvested);
    let hindsight = std::mem::take(&mut eng_ref.hindsight);
    let cliff_round = eng_ref.cliff_round;
    let cfg = eng_ref.cfg;
    let deep_r14 = (deep_early & 32) != 0;
    let v43_opt = Some(V43Opt {
        deep_early: (deep_early & 1) != 0,
        lam_lp0,
        lam_lp1,
        lam_lp2,
        complementary_coverage: (deep_early & 4) != 0,
        ensemble_leaf_cache: (deep_early & 8) != 0,
        all_pairs_lcb: (deep_early & 16) != 0,
        deep_early_max_round: if deep_r14 { 14 } else { 11 },
        turn2_frontier_cap: if deep_r14 { 48 } else { 32 },
        turn3_frontier_cap: if deep_r14 { 28 } else { 20 },
        v45_upgrades: (deep_early & 64) != 0,
    });
    let nw = n_workers.max(1);
    let k = k_models.max(2);
    let batcher = EnsembleGpuBatcher::new(nw, target_batch, max_batch, k);
    let b_thread = Arc::clone(&batcher);
    let t0 = Instant::now();

    let handle = std::thread::spawn(move || {
        let pool = rayon::ThreadPoolBuilder::new()
            .num_threads(nw)
            .build()
            .expect("gpu ensemble search rayon pool");
        let res = pool.install(|| {
            let backend = EnsembleGpuSearchBackend { cpu: &net, batcher: &b_thread, gpu_single_slot0: true };
            run_search_oracle_with_backend(
                &data, backend, anchor_eps, cliff_round, &harvested, &hindsight,
                iter_seed, cfg, v43_opt, nw, Some(OracleBatcher::Ensemble(&b_thread)),
            )
        });
        b_thread.mark_finished();
        res
    });

    Box::into_raw(Box::new(GpuEnsembleSearchJob {
        eng,
        batcher,
        handle: Some(handle),
        t0,
    }))
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn pvi_search_ensemble_gpu_poll(
    job: *mut GpuEnsembleSearchJob,
    obs_out: *mut f32,
    max_batch: usize,
    timeout_us: u64,
) -> usize {
    let job = unsafe { &*job };
    let obs = unsafe { slice::from_raw_parts_mut(obs_out, max_batch * OBS_DIM) };
    job.batcher.poll_batch(obs, timeout_us)
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn pvi_search_ensemble_gpu_complete(
    job: *mut GpuEnsembleSearchJob,
    rows_in: *const f32,
    n: usize,
) {
    let job = unsafe { &*job };
    let k = job.batcher.k_models();
    let rows = unsafe { slice::from_raw_parts(rows_in as *const [f32; 6], n * k) };
    job.batcher.complete_batch(rows);
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn pvi_search_ensemble_gpu_finish(
    job: *mut GpuEnsembleSearchJob,
    out_stats: *mut f64,
) -> i32 {
    if job.is_null() {
        return -1;
    }
    let mut job = unsafe { Box::from_raw(job) };
    job.batcher.abort();
    let Some(h) = job.handle.take() else { return -2; };
    let Ok(res) = h.join() else { return -3; };
    let eng = unsafe { &mut *job.eng };

    for w in &mut eng.dagger_pool.pw {
        *w *= DAGGER_POOL_DECAY;
    }
    let dag_new = res.dagger_new.len();
    eng.dagger_pool.extend(&res.dagger_new);
    eng.dagger_pool.trim_oldest_to(MAX_DAGGER_POOL);
    eng.last_anchor = res.anchor_batch;

    let (gb, gl) = job.batcher.stats();
    let out = unsafe { slice::from_raw_parts_mut(out_stats, 12) };
    out[0] = eng.dagger_pool.len() as f64;
    out[1] = eng.last_anchor.len() as f64;
    out[2] = dag_new as f64;
    out[3] = res.srch_clr;
    out[4] = res.srch_nd;
    out[5] = res.cliff_clr;
    out[6] = res.dag_dis_pct;
    out[7] = res.cache_hit_pct;
    out[8] = res.gate_skips as f64;
    out[9] = job.t0.elapsed().as_secs_f64();
    out[10] = gb as f64;
    out[11] = gl as f64;
    0
}

pub struct GpuAutopsyJob {
    batcher: Arc<GpuBatcher>,
    handle: Option<JoinHandle<Vec<[i32; 8]>>>,
    episodes: usize,
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn pvi_autopsy_gpu_start(
    pukey_path: *const c_char,
    seed_start: u64,
    episodes: usize,
    use_search: u8,
    c_cal: f32,
    b0_cal: f32,
    r_min: f32,
    lp_gamma: u8,
    target_batch: usize,
    max_batch: usize,
    min_gpu_batch: usize,
    n_workers: usize,
) -> *mut GpuAutopsyJob {
    let Ok(ps) = unsafe { CStr::from_ptr(pukey_path) }.to_str() else { return std::ptr::null_mut(); };
    let Ok(net) = CpuNet::load_pukey(Path::new(ps)) else { return std::ptr::null_mut(); };
    let Ok(data) = GameData::load_embedded() else { return std::ptr::null_mut(); };
    let nw = n_workers.max(1).min(episodes.max(1));
    let batcher = GpuBatcher::new(nw, target_batch, max_batch, min_gpu_batch);
    let b_thread = Arc::clone(&batcher);

    let handle = std::thread::spawn(move || {
        let cool_act = pukey_sim::Action::UseCoolOff.to_index();
        let pool = rayon::ThreadPoolBuilder::new()
            .num_threads(nw)
            .build()
            .expect("gpu autopsy rayon pool");
        let rows = pool.install(|| {
            use std::sync::atomic::{AtomicUsize, Ordering};
            let next_ep = AtomicUsize::new(0);
            let mut indexed: Vec<(usize, [i32; 8])> = (0..nw)
                .into_par_iter()
                .flat_map(|_| {
                    let _guard = WorkerExitGuard::new(&b_thread);
                    let backend = GpuSearchBackend { cpu: &net, batcher: &b_thread };
                    let mut cache = LeafCache::new();
                    let mut local = Vec::new();
                    loop {
                        let i = next_ep.fetch_add(1, Ordering::Relaxed);
                        if i >= episodes { break; }
                        let mut st = ChallengeState::new(&data, seed_start.wrapping_add(i as u64));
                        let mut mask = [false; NUM_ACTIONS];
                        let mut obs = [0.0f32; OBS_DIM];
                        let mut lp = [0.0f32; NUM_ACTIONS];
                        let mut fr = 1i32;
                        let mut cl = false;
                        let mut rsn = 1i32;
                        let mut decs = 0i32;
                        let mut turns = 0i32;
                        loop {
                            if st.is_terminal() {
                                cl = st.rounds_cleared() >= 99;
                                fr = st.round as i32;
                                if cl { rsn = 0; }
                                break;
                            }
                            st.legal_action_mask(&data, &mut mask);
                            let (lc, only) = first_or_only(&mask);
                            let act = if lc == 1 {
                                only
                            } else {
                                decs += 1;
                                if use_search == 5 {
                                    let cfg = V4Config { lp_gamma: lp_gamma != 0, c_cal, b0_cal, r_min, force_l2: false };
                                    let opt = V43Opt::v45_full();
                                    select_best_action_v43_cached(&data, backend, &st, &mut cache, cfg, opt).action
                                } else if use_search == 4 {
                                    let cfg = V4Config { lp_gamma: lp_gamma != 0, c_cal, b0_cal, r_min, force_l2: false };
                                    let opt = V43Opt { deep_early: true, ..V43Opt::default() };
                                    select_best_action_v43_cached(&data, backend, &st, &mut cache, cfg, opt).action
                                } else if use_search == 3 {
                                    let cfg = V4Config { lp_gamma: lp_gamma != 0, c_cal, b0_cal, r_min, force_l2: false };
                                    select_best_action_v4_cached(&data, backend, &st, &mut cache, cfg).action
                                } else if use_search == 2 {
                                    select_best_action_math_cached(&data, backend, &st, &mut cache)
                                } else if use_search == 1 {
                                    select_best_action_cached(&data, backend, &st, &mut cache)
                                } else {
                                    st.write_obs(&data, &mut obs);
                                    net.infer_actor_one_tls(&obs, &mask, &mut lp);
                                    select_greedy_action_canonical(&st, &lp, &mask)
                                }
                            };
                            let wt = st.turn_in_round as i32;
                            let was_cool = act == cool_act && st.cool_off_would_self_destruct(&data);
                            let sr = st.step(&data, act);
                            fr = sr.round_reached as i32;
                            if sr.round_cleared { turns += wt; }
                            if sr.done {
                                cl = sr.cleared;
                                rsn = if sr.cleared { 0 } else if was_cool { 3 } else if st.ended_by_trip { 2 } else { 1 };
                                break;
                            }
                        }
                        local.push((i, [i32::from(cl), i32::from(cl && st.total_busts == 0), fr, st.lp, st.total_busts as i32, rsn, decs, turns]));
                    }
                    local
                })
                .collect();
            indexed.sort_unstable_by_key(|(i, _)| *i);
            indexed.into_iter().map(|(_, r)| r).collect()
        });
        b_thread.mark_finished();
        rows
    });

    Box::into_raw(Box::new(GpuAutopsyJob {
        batcher,
        handle: Some(handle),
        episodes,
    }))
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn pvi_autopsy_gpu_poll(
    job: *mut GpuAutopsyJob,
    obs_out: *mut f32,
    max_batch: usize,
    timeout_us: u64,
) -> usize {
    let job = unsafe { &*job };
    let obs = unsafe { slice::from_raw_parts_mut(obs_out, max_batch * OBS_DIM) };
    job.batcher.poll_batch(obs, timeout_us)
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn pvi_autopsy_gpu_complete(
    job: *mut GpuAutopsyJob,
    rows_in: *const f32,
    n: usize,
) {
    let job = unsafe { &*job };
    let rows = unsafe { slice::from_raw_parts(rows_in as *const [f32; 6], n) };
    job.batcher.complete_batch(rows);
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn pvi_autopsy_gpu_finish(
    job: *mut GpuAutopsyJob,
    out_rows: *mut i32,
) -> i32 {
    if job.is_null() { return -1; }
    let mut job = unsafe { Box::from_raw(job) };
    job.batcher.abort();
    let Some(h) = job.handle.take() else { return -2; };
    let Ok(rows) = h.join() else { return -3; };
    let out = unsafe { slice::from_raw_parts_mut(out_rows, job.episodes * 8) };
    for (i, r) in rows.iter().enumerate() {
        out[i * 8..(i + 1) * 8].copy_from_slice(r);
    }
    0
}

/// THEORY19-T1 & T2: Async GPU Heterogeneous K-Critic Pairwise-Difference LCB Ensemble Autopsy.
pub struct GpuEnsembleAutopsyJob {
    batcher: Arc<EnsembleGpuBatcher>,
    handle: Option<JoinHandle<Vec<[i32; 8]>>>,
    episodes: usize,
    k_models: usize,
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn pvi_autopsy_ensemble_gpu_start(
    pukey_path: *const c_char,
    seed_start: u64,
    episodes: usize,
    deep_early: u8,
    c_cal: f32,
    b0_cal: f32,
    r_min: f32,
    lp_gamma: u8,
    k_models: usize,
    lam_lp0: f32,
    lam_lp1: f32,
    lam_lp2: f32,
    target_batch: usize,
    max_batch: usize,
    n_workers: usize,
) -> *mut GpuEnsembleAutopsyJob {
    let Ok(ps) = unsafe { CStr::from_ptr(pukey_path) }.to_str() else { return std::ptr::null_mut(); };
    let Ok(net) = CpuNet::load_pukey(Path::new(ps)) else { return std::ptr::null_mut(); };
    let Ok(data) = GameData::load_embedded() else { return std::ptr::null_mut(); };
    let k = k_models.max(2);
    let nw = n_workers.max(1).min(episodes.max(1));
    let batcher = EnsembleGpuBatcher::new(nw, target_batch, max_batch, k);
    let b_thread = Arc::clone(&batcher);
    let gpu_single_slot0 = (deep_early & 2) != 0;
    let deep_r14 = (deep_early & 32) != 0;
    let opt = V43Opt {
        deep_early: (deep_early & 1) != 0,
        lam_lp0,
        lam_lp1,
        lam_lp2,
        complementary_coverage: (deep_early & 4) != 0,
        ensemble_leaf_cache: (deep_early & 8) != 0,
        all_pairs_lcb: (deep_early & 16) != 0,
        deep_early_max_round: if deep_r14 { 14 } else { 11 },
        turn2_frontier_cap: if deep_r14 { 48 } else { 32 },
        turn3_frontier_cap: if deep_r14 { 28 } else { 20 },
        v45_upgrades: (deep_early & 64) != 0,
    };

    let handle = std::thread::spawn(move || {
        let cool_act = pukey_sim::Action::UseCoolOff.to_index();
        let pool = rayon::ThreadPoolBuilder::new()
            .num_threads(nw)
            .build()
            .expect("gpu ensemble autopsy rayon pool");
        let rows = pool.install(|| {
            let next_ep = AtomicUsize::new(0);
            let mut indexed: Vec<(usize, [i32; 8])> = (0..nw)
                .into_par_iter()
                .flat_map(|_| {
                    let _guard = EnsembleWorkerExitGuard::new(&b_thread);
                    let backend = EnsembleGpuSearchBackend { cpu: &net, batcher: &b_thread, gpu_single_slot0 };
                    let mut cache = LeafCache::new();
                    let mut local = Vec::new();
                    let cfg = V4Config { lp_gamma: lp_gamma != 0, c_cal, b0_cal, r_min, force_l2: false };
                    loop {
                        let i = next_ep.fetch_add(1, Ordering::Relaxed);
                        if i >= episodes { break; }
                        let mut st = ChallengeState::new(&data, seed_start.wrapping_add(i as u64));
                        let mut mask = [false; NUM_ACTIONS];
                        let mut fr = 1i32;
                        let mut cl = false;
                        let mut rsn = 1i32;
                        let mut decs = 0i32;
                        let mut turns = 0i32;
                        loop {
                            if st.is_terminal() {
                                cl = st.rounds_cleared() >= 99;
                                fr = st.round as i32;
                                if cl { rsn = 0; }
                                break;
                            }
                            st.legal_action_mask(&data, &mut mask);
                            let (lc, only) = first_or_only(&mask);
                            let act = if lc == 1 {
                                only
                            } else {
                                decs += 1;
                                select_best_action_v43_cached(&data, backend, &st, &mut cache, cfg, opt).action
                            };
                            let wt = st.turn_in_round as i32;
                            let was_cool = act == cool_act && st.cool_off_would_self_destruct(&data);
                            let sr = st.step(&data, act);
                            fr = sr.round_reached as i32;
                            if sr.round_cleared { turns += wt; }
                            if sr.done {
                                cl = sr.cleared;
                                rsn = if sr.cleared { 0 } else if was_cool { 3 } else if st.ended_by_trip { 2 } else { 1 };
                                break;
                            }
                        }
                        local.push((i, [i32::from(cl), i32::from(cl && st.total_busts == 0), fr, st.lp, st.total_busts as i32, rsn, decs, turns]));
                    }
                    local
                })
                .collect();
            indexed.sort_unstable_by_key(|(i, _)| *i);
            indexed.into_iter().map(|(_, r)| r).collect()
        });
        b_thread.mark_finished();
        rows
    });

    Box::into_raw(Box::new(GpuEnsembleAutopsyJob {
        batcher,
        handle: Some(handle),
        episodes,
        k_models: k,
    }))
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn pvi_autopsy_ensemble_gpu_poll(
    job: *mut GpuEnsembleAutopsyJob,
    obs_out: *mut f32,
    max_batch: usize,
    timeout_us: u64,
) -> usize {
    let job = unsafe { &*job };
    let obs = unsafe { slice::from_raw_parts_mut(obs_out, max_batch * OBS_DIM) };
    job.batcher.poll_batch(obs, timeout_us)
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn pvi_autopsy_ensemble_gpu_complete(
    job: *mut GpuEnsembleAutopsyJob,
    rows_in: *const f32,
    n_leaves: usize,
) {
    let job = unsafe { &*job };
    let rows = unsafe { slice::from_raw_parts(rows_in as *const [f32; 6], n_leaves * job.k_models) };
    job.batcher.complete_batch(rows);
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn pvi_autopsy_ensemble_gpu_finish(
    job: *mut GpuEnsembleAutopsyJob,
    out_rows: *mut i32,
) -> i32 {
    if job.is_null() { return -1; }
    let mut job = unsafe { Box::from_raw(job) };
    job.batcher.abort();
    let Some(h) = job.handle.take() else { return -2; };
    let Ok(rows) = h.join() else { return -3; };
    let out = unsafe { slice::from_raw_parts_mut(out_rows, job.episodes * 8) };
    for (i, r) in rows.iter().enumerate() {
        out[i * 8..(i + 1) * 8].copy_from_slice(r);
    }
    0
}

pub struct GpuPolicyAutopsyJob {
    batcher: Arc<ActorGpuBatcher>,
    handle: Option<JoinHandle<Vec<[i32; 8]>>>,
    episodes: usize,
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn pvi_autopsy_policy_gpu_start(
    pukey_path: *const c_char,
    seed_start: u64,
    episodes: usize,
    target_batch: usize,
    max_batch: usize,
    min_gpu_batch: usize,
    n_workers: usize,
) -> *mut GpuPolicyAutopsyJob {
    let Ok(ps) = unsafe { CStr::from_ptr(pukey_path) }.to_str() else { return std::ptr::null_mut(); };
    let Ok(net) = CpuNet::load_pukey(Path::new(ps)) else { return std::ptr::null_mut(); };
    let Ok(data) = GameData::load_embedded() else { return std::ptr::null_mut(); };
    let nw_req = n_workers.max(1);
    let chunk_sz = ((episodes + nw_req - 1) / nw_req).clamp(1, 32);
    let n_chunks = (episodes + chunk_sz - 1) / chunk_sz;
    let nw = nw_req.min(n_chunks).max(1);
    let batcher = ActorGpuBatcher::new(nw, target_batch, max_batch, min_gpu_batch);
    let b_thread = Arc::clone(&batcher);

    let handle = std::thread::spawn(move || {
        let cool_act = pukey_sim::Action::UseCoolOff.to_index();
        let pool = rayon::ThreadPoolBuilder::new()
            .num_threads(nw)
            .build()
            .expect("gpu policy autopsy rayon pool");
        let rows = pool.install(|| {
            let next_chunk = AtomicUsize::new(0);
            let mut flat: Vec<(usize, [i32; 8])> = (0..nw)
                .into_par_iter()
                .flat_map(|_| {
                    let _guard = ActorWorkerExitGuard::new(&b_thread);
                    let backend = GpuActorBackend { cpu: &net, batcher: &b_thread };
                    let mut local = Vec::new();
                    loop {
                        let c = next_chunk.fetch_add(1, Ordering::Relaxed);
                        if c >= n_chunks { break; }
                        let st0 = c * chunk_sz;
                        let cnt = (episodes - st0).min(chunk_sz);
                        let mut envs: Vec<ChallengeState> = (0..cnt)
                            .map(|j| ChallengeState::new(&data, seed_start.wrapping_add((st0 + j) as u64)))
                            .collect();
                        let mut done = vec![false; cnt];
                        let mut cleared = vec![false; cnt];
                        let mut fr = vec![1i32; cnt];
                        let mut reason = vec![1i32; cnt];
                        let mut decs = vec![0i32; cnt];
                        let mut turns = vec![0i32; cnt];
                        let mut act_ids = Vec::with_capacity(cnt);
                        let mut obs_b = vec![0.0f32; cnt * OBS_DIM];
                        let mut mask_b = vec![false; cnt * NUM_ACTIONS];
                        let mut lp_b = vec![0.0f32; cnt * NUM_ACTIONS];
                        let mut m = [false; NUM_ACTIONS];

                        loop {
                            act_ids.clear();
                            for i in 0..cnt {
                                if done[i] { continue; }
                                let st = &mut envs[i];
                                loop {
                                    if st.is_terminal() {
                                        done[i] = true;
                                        cleared[i] = st.rounds_cleared() >= 99;
                                        fr[i] = st.round as i32;
                                        if cleared[i] { reason[i] = 0; }
                                        break;
                                    }
                                    st.legal_action_mask(&data, &mut m);
                                    let (lc, only) = first_or_only(&m);
                                    if lc == 1 {
                                        let wt = st.turn_in_round as i32;
                                        let was_cool = only == cool_act && st.cool_off_would_self_destruct(&data);
                                        let sr = st.step(&data, only);
                                        fr[i] = sr.round_reached as i32;
                                        if sr.round_cleared { turns[i] += wt; }
                                        if sr.done {
                                            done[i] = true;
                                            cleared[i] = sr.cleared;
                                            reason[i] = if sr.cleared { 0 } else if was_cool { 3 } else if st.ended_by_trip { 2 } else { 1 };
                                            break;
                                        }
                                    } else {
                                        let sl = act_ids.len();
                                        act_ids.push(i);
                                        st.write_obs(&data, &mut obs_b[sl * OBS_DIM..(sl + 1) * OBS_DIM]);
                                        mask_b[sl * NUM_ACTIONS..(sl + 1) * NUM_ACTIONS].copy_from_slice(&m);
                                        break;
                                    }
                                }
                            }
                            let k = act_ids.len();
                            if k == 0 { break; }
                            backend.infer_batch_actor(&obs_b[..k * OBS_DIM], &mask_b[..k * NUM_ACTIONS], k, &mut lp_b[..k * NUM_ACTIONS]);
                            for sl in 0..k {
                                let i = act_ids[sl];
                                let act = select_greedy_action_canonical(
                                    &envs[i],
                                    &lp_b[sl * NUM_ACTIONS..(sl + 1) * NUM_ACTIONS],
                                    &mask_b[sl * NUM_ACTIONS..(sl + 1) * NUM_ACTIONS],
                                );
                                decs[i] += 1;
                                let wt = envs[i].turn_in_round as i32;
                                let was_cool = act == cool_act && envs[i].cool_off_would_self_destruct(&data);
                                let sr = envs[i].step(&data, act);
                                fr[i] = sr.round_reached as i32;
                                if sr.round_cleared { turns[i] += wt; }
                                if sr.done {
                                    done[i] = true;
                                    cleared[i] = sr.cleared;
                                    reason[i] = if sr.cleared { 0 } else if was_cool { 3 } else if envs[i].ended_by_trip { 2 } else { 1 };
                                }
                            }
                        }
                        for i in 0..cnt {
                            let zd = i32::from(cleared[i] && envs[i].total_busts == 0);
                            local.push((st0 + i, [i32::from(cleared[i]), zd, fr[i], envs[i].lp, envs[i].total_busts as i32, reason[i], decs[i], turns[i]]));
                        }
                    }
                    local
                })
                .collect();
            flat.sort_unstable_by_key(|(idx, _)| *idx);
            flat.into_iter().map(|(_, r)| r).collect()
        });
        b_thread.mark_finished();
        rows
    });

    Box::into_raw(Box::new(GpuPolicyAutopsyJob {
        batcher,
        handle: Some(handle),
        episodes,
    }))
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn pvi_autopsy_policy_gpu_poll(
    job: *mut GpuPolicyAutopsyJob,
    obs_out: *mut f32,
    mask_out: *mut u8,
    max_batch: usize,
    timeout_us: u64,
) -> usize {
    let job = unsafe { &*job };
    let obs = unsafe { slice::from_raw_parts_mut(obs_out, max_batch * OBS_DIM) };
    let mask = unsafe { slice::from_raw_parts_mut(mask_out, max_batch * NUM_ACTIONS) };
    job.batcher.poll_batch(obs, mask, timeout_us)
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn pvi_autopsy_policy_gpu_complete(
    job: *mut GpuPolicyAutopsyJob,
    lp_in: *const f32,
    n: usize,
) {
    let job = unsafe { &*job };
    let lp = unsafe { slice::from_raw_parts(lp_in, n * NUM_ACTIONS) };
    job.batcher.complete_batch(lp);
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn pvi_autopsy_policy_gpu_finish(
    job: *mut GpuPolicyAutopsyJob,
    out_rows: *mut i32,
) -> i32 {
    if job.is_null() { return -1; }
    let mut job = unsafe { Box::from_raw(job) };
    job.batcher.abort();
    let Some(h) = job.handle.take() else { return -2; };
    let Ok(rows) = h.join() else { return -3; };
    let out = unsafe { slice::from_raw_parts_mut(out_rows, job.episodes * 8) };
    for (i, r) in rows.iter().enumerate() {
        out[i * 8..(i + 1) * 8].copy_from_slice(r);
    }
    0
}


pub struct GpuCliffJob {
    batcher: Arc<ActorGpuBatcher>,
    handle: Option<JoinHandle<[f64; 4]>>,
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn pvi_eval_cliff_gpu_start(
    pukey_path: *const c_char,
    cliff_path: *const c_char,
    target_batch: usize,
    max_batch: usize,
    min_gpu_batch: usize,
    n_workers: usize,
) -> *mut GpuCliffJob {
    let Ok(ps) = unsafe { CStr::from_ptr(pukey_path) }.to_str() else { return std::ptr::null_mut(); };
    let Ok(cp) = unsafe { CStr::from_ptr(cliff_path) }.to_str() else { return std::ptr::null_mut(); };
    let Ok(net) = CpuNet::load_pukey(Path::new(ps)) else { return std::ptr::null_mut(); };
    let Ok(data) = GameData::load_embedded() else { return std::ptr::null_mut(); };
    let Ok(states) = load_cliff_bench_jsonl(Path::new(cp), &data) else { return std::ptr::null_mut(); };
    if states.is_empty() { return std::ptr::null_mut(); }

    let n = states.len();
    let nw_req = n_workers.max(1);
    let chunk_sz = ((n + nw_req - 1) / nw_req).clamp(1, 32);
    let n_chunks = (n + chunk_sz - 1) / chunk_sz;
    let nw = nw_req.min(n_chunks).max(1);
    let batcher = ActorGpuBatcher::new(nw, target_batch, max_batch, min_gpu_batch);
    let b_thread = Arc::clone(&batcher);
    let t0 = Instant::now();

    let handle = std::thread::spawn(move || {
        let pool = rayon::ThreadPoolBuilder::new()
            .num_threads(nw)
            .build()
            .expect("gpu cliff rayon pool");
        let res: Vec<(u64, u64)> = pool.install(|| {
            let next_chunk = AtomicUsize::new(0);
            (0..nw)
                .into_par_iter()
                .map(|_| {
                    let _guard = ActorWorkerExitGuard::new(&b_thread);
                    let backend = GpuActorBackend { cpu: &net, batcher: &b_thread };
                    let (mut l_clr, mut l_cln) = (0u64, 0u64);
                    loop {
                        let c = next_chunk.fetch_add(1, Ordering::Relaxed);
                        if c >= n_chunks { break; }
                        let st0 = c * chunk_sz;
                        let cnt = (n - st0).min(chunk_sz);
                        let mut envs: Vec<ChallengeState> = states[st0..st0 + cnt].to_vec();
                        let init_busts: Vec<u16> = envs.iter().map(|e| e.total_busts).collect();
                        let mut done = vec![false; cnt];
                        let mut cleared = vec![false; cnt];
                        let mut act_ids = Vec::with_capacity(cnt);
                        let mut obs_b = vec![0.0f32; cnt * OBS_DIM];
                        let mut mask_b = vec![false; cnt * NUM_ACTIONS];
                        let mut lp_b = vec![0.0f32; cnt * NUM_ACTIONS];
                        let mut m = [false; NUM_ACTIONS];
                        loop {
                            act_ids.clear();
                            for i in 0..cnt {
                                if done[i] { continue; }
                                let st = &mut envs[i];
                                loop {
                                    if st.is_terminal() {
                                        done[i] = true;
                                        cleared[i] = st.rounds_cleared() >= 99;
                                        break;
                                    }
                                    st.legal_action_mask(&data, &mut m);
                                    let (lc, only) = first_or_only(&m);
                                    if lc == 1 {
                                        let sr = st.step(&data, only);
                                        if sr.done { done[i] = true; cleared[i] = sr.cleared; break; }
                                    } else {
                                        let sl = act_ids.len();
                                        act_ids.push(i);
                                        st.write_obs(&data, &mut obs_b[sl * OBS_DIM..(sl + 1) * OBS_DIM]);
                                        mask_b[sl * NUM_ACTIONS..(sl + 1) * NUM_ACTIONS].copy_from_slice(&m);
                                        break;
                                    }
                                }
                            }
                            let k = act_ids.len();
                            if k == 0 { break; }
                            backend.infer_batch_actor(&obs_b[..k * OBS_DIM], &mask_b[..k * NUM_ACTIONS], k, &mut lp_b[..k * NUM_ACTIONS]);
                            for sl in 0..k {
                                let i = act_ids[sl];
                                let act = select_greedy_action_canonical(
                                    &envs[i],
                                    &lp_b[sl * NUM_ACTIONS..(sl + 1) * NUM_ACTIONS],
                                    &mask_b[sl * NUM_ACTIONS..(sl + 1) * NUM_ACTIONS],
                                );
                                let sr = envs[i].step(&data, act);
                                if sr.done { done[i] = true; cleared[i] = sr.cleared; }
                            }
                        }
                        l_clr += cleared.iter().filter(|x| **x).count() as u64;
                        l_cln += cleared.iter().enumerate().filter(|(i, x)| **x && envs[*i].total_busts == init_busts[*i]).count() as u64;
                    }
                    (l_clr, l_cln)
                })
                .collect()
        });
        b_thread.mark_finished();
        let tot_clr: f64 = res.iter().map(|r| r.0 as f64).sum();
        let tot_cln: f64 = res.iter().map(|r| r.1 as f64).sum();
        [tot_clr / (n as f64), tot_cln / (n as f64), n as f64, t0.elapsed().as_secs_f64()]
    });

    Box::into_raw(Box::new(GpuCliffJob {
        batcher,
        handle: Some(handle),
    }))
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn pvi_eval_cliff_gpu_poll(
    job: *mut GpuCliffJob,
    obs_out: *mut f32,
    mask_out: *mut u8,
    max_batch: usize,
    timeout_us: u64,
) -> usize {
    let job = unsafe { &*job };
    let obs = unsafe { slice::from_raw_parts_mut(obs_out, max_batch * OBS_DIM) };
    let mask = unsafe { slice::from_raw_parts_mut(mask_out, max_batch * NUM_ACTIONS) };
    job.batcher.poll_batch(obs, mask, timeout_us)
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn pvi_eval_cliff_gpu_complete(
    job: *mut GpuCliffJob,
    lp_in: *const f32,
    n: usize,
) {
    let job = unsafe { &*job };
    let lp = unsafe { slice::from_raw_parts(lp_in, n * NUM_ACTIONS) };
    job.batcher.complete_batch(lp);
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn pvi_eval_cliff_gpu_finish(
    job: *mut GpuCliffJob,
    out_stats: *mut f64,
) -> i32 {
    if job.is_null() { return -1; }
    let mut job = unsafe { Box::from_raw(job) };
    job.batcher.abort();
    let Some(h) = job.handle.take() else { return -2; };
    let Ok(stats) = h.join() else { return -3; };
    let out = unsafe { slice::from_raw_parts_mut(out_stats, 4) };
    out.copy_from_slice(&stats);
    0
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn pvi_copy_actor_data(
    eng: *mut PviEngine,
    obs_out: *mut f32,
    mask_out: *mut u8,
    pi_out: *mut f32,
    pw_out: *mut f32,
    snr_out: *mut f32, round_out: *mut u8,
    is_shop_out: *mut u8,
) {
    let eng = unsafe { &mut *eng };
    let nd = eng.dagger_pool.len();
    let na = eng.last_anchor.len();
    let tot = nd + na;
    if tot == 0 {
        return;
    }
    let o = unsafe { slice::from_raw_parts_mut(obs_out, tot * OBS_DIM) };
    let m = unsafe { slice::from_raw_parts_mut(mask_out, tot * NUM_ACTIONS) };
    let p = unsafe { slice::from_raw_parts_mut(pi_out, tot * NUM_ACTIONS) };
    let w = unsafe { slice::from_raw_parts_mut(pw_out, tot) };
    let snr=unsafe {slice::from_raw_parts_mut(snr_out,tot)};
    snr[..nd].copy_from_slice(&eng.dagger_pool.snr);
    snr[nd..].copy_from_slice(&eng.last_anchor.snr);
    let r = unsafe { slice::from_raw_parts_mut(round_out, tot) };
    let s = unsafe { slice::from_raw_parts_mut(is_shop_out, tot) };
    if nd > 0 {
        o[..nd * OBS_DIM].copy_from_slice(&eng.dagger_pool.obs);
        m[..nd * NUM_ACTIONS].copy_from_slice(&eng.dagger_pool.mask);
        p[..nd * NUM_ACTIONS].copy_from_slice(&eng.dagger_pool.pi);
        w[..nd].copy_from_slice(&eng.dagger_pool.pw);
        r[..nd].copy_from_slice(&eng.dagger_pool.round);
        s[..nd].copy_from_slice(&eng.dagger_pool.is_shop);
    }
    if na > 0 {
        o[nd * OBS_DIM..].copy_from_slice(&eng.last_anchor.obs);
        m[nd * NUM_ACTIONS..].copy_from_slice(&eng.last_anchor.mask);
        p[nd * NUM_ACTIONS..].copy_from_slice(&eng.last_anchor.pi);
        w[nd..].copy_from_slice(&eng.last_anchor.pw);
        r[nd..].copy_from_slice(&eng.last_anchor.round);
        s[nd..].copy_from_slice(&eng.last_anchor.is_shop);
    }
    eng.last_anchor = SampleBatch::default();
}

#[inline]
fn first_or_only(mask: &[bool; NUM_ACTIONS]) -> (usize, usize) {
    let (mut cnt, mut first) = (0usize, 0usize);
    for (i, &ok) in mask.iter().enumerate() {
        if ok {
            if cnt == 0 { first = i; }
            cnt += 1;
            if cnt > 1 { break; }
        }
    }
    (cnt, first)
}

/// 20-thread batched MKL policy eval or MKL Expectimax search eval.
/// out_stats (8 floats): [clr, mean_R, zd, mean_lp, turns_per_round, decisions, native_steps, elapsed_s]
#[unsafe(no_mangle)]
pub unsafe extern "C" fn pvi_eval_cpu(
    pukey_path: *const c_char,
    seed_start: u64,
    episodes: usize,
    use_search: u8,
    out_stats: *mut f64,
) -> i32 {
    let Ok(ps) = unsafe { CStr::from_ptr(pukey_path) }.to_str() else { return -1; };
    let Ok(net) = CpuNet::load_pukey(Path::new(ps)) else { return -2; };
    let Ok(data) = GameData::load_embedded() else { return -3; };
    let t0 = Instant::now();

    let (clr, zd, rnds, lps, turns, clrd_rnds, decs, nats) = if use_search == 0 {
        let nt = rayon::current_num_threads().max(1);
        let chunk_sz = ((episodes + nt - 1) / nt).clamp(1, 32);
        let n_chunks = (episodes + chunk_sz - 1) / chunk_sz;
        let parts: Vec<(u64, u64, u64, i64, u64, u64, u64, u64)> = (0..n_chunks)
            .into_par_iter()
            .map(|c| {
                let st0 = c * chunk_sz;
                let cnt = (episodes - st0).min(chunk_sz);
                let mut envs: Vec<ChallengeState> = (0..cnt)
                    .map(|j| ChallengeState::new(&data, seed_start.wrapping_add((st0 + j) as u64)))
                    .collect();
                let mut done = vec![false; cnt];
                let mut cleared = vec![false; cnt];
                let mut fr = vec![1usize; cnt];
                let mut act_ids = Vec::with_capacity(cnt);
                let mut obs_b = vec![0.0f32; cnt * OBS_DIM];
                let mut mask_b = vec![false; cnt * NUM_ACTIONS];
                let mut lp_b = vec![0.0f32; cnt * NUM_ACTIONS];
                let mut m = [false; NUM_ACTIONS];
                let (mut tot_d, mut tot_n, mut tot_t, mut tot_cr) = (0u64, 0u64, 0u64, 0u64);

                loop {
                    act_ids.clear();
                    for i in 0..cnt {
                        if done[i] { continue; }
                        let st = &mut envs[i];
                        loop {
                            if st.is_terminal() {
                                done[i] = true;
                                cleared[i] = st.rounds_cleared() >= 99;
                                fr[i] = st.round;
                                break;
                            }
                            st.legal_action_mask(&data, &mut m);
                            let (lc, only) = first_or_only(&m);
                            if lc == 1 {
                                let wt = st.turn_in_round;
                                let res = st.step(&data, only);
                                tot_n += 1;
                                fr[i] = res.round_reached;
                                if res.round_cleared { tot_t += wt as u64; tot_cr += 1; }
                                if res.done { done[i] = true; cleared[i] = res.cleared; break; }
                            } else {
                                let sl = act_ids.len();
                                act_ids.push(i);
                                st.write_obs(&data, &mut obs_b[sl * OBS_DIM..(sl + 1) * OBS_DIM]);
                                mask_b[sl * NUM_ACTIONS..(sl + 1) * NUM_ACTIONS].copy_from_slice(&m);
                                break;
                            }
                        }
                    }
                    let k = act_ids.len();
                    if k == 0 { break; }
                    net.infer_batch_actor_seq(&obs_b[..k * OBS_DIM], &mask_b[..k * NUM_ACTIONS], k, &mut lp_b[..k * NUM_ACTIONS]);
                    tot_d += k as u64;
                    for sl in 0..k {
                        let i = act_ids[sl];
                        let act = select_greedy_action_canonical(&envs[i],
                            &lp_b[sl * NUM_ACTIONS..(sl + 1) * NUM_ACTIONS],
                            &mask_b[sl * NUM_ACTIONS..(sl + 1) * NUM_ACTIONS],
                        );
                        let wt = envs[i].turn_in_round;
                        let res = envs[i].step(&data, act);
                        tot_n += 1;
                        fr[i] = res.round_reached;
                        if res.round_cleared { tot_t += wt as u64; tot_cr += 1; }
                        if res.done { done[i] = true; cleared[i] = res.cleared; }
                    }
                }
                let c_clr = cleared.iter().filter(|x| **x).count() as u64;
                let c_zd = cleared.iter().zip(envs.iter()).filter(|(x, e)| **x && e.total_busts == 0).count() as u64;
                let c_r: u64 = fr.iter().map(|r| *r as u64).sum();
                let c_lp: i64 = envs.iter().map(|e| e.lp as i64).sum();
                (c_clr, c_zd, c_r, c_lp, tot_t, tot_cr, tot_d, tot_n)
            })
            .collect();
        (
            parts.iter().map(|p| p.0 as f64).sum::<f64>(),
            parts.iter().map(|p| p.1 as f64).sum::<f64>(),
            parts.iter().map(|p| p.2 as f64).sum::<f64>(),
            parts.iter().map(|p| p.3 as f64).sum::<f64>(),
            parts.iter().map(|p| p.4 as f64).sum::<f64>(),
            parts.iter().map(|p| p.5 as f64).sum::<f64>(),
            parts.iter().map(|p| p.6 as f64).sum::<f64>(),
            parts.iter().map(|p| p.7 as f64).sum::<f64>(),
        )
    } else {
        let res: Vec<(bool, bool, usize, i32, u64, u64, u64, u64)> = (0..episodes)
            .into_par_iter()
            .map(|i| {
                let mut st = ChallengeState::new(&data, seed_start.wrapping_add(i as u64));
                let mut mask = [false; NUM_ACTIONS];
                let mut cache = LeafCache::new();
                let (mut d, mut n, mut tt, mut cr, mut fr, mut cl) = (0u64, 0u64, 0u64, 0u64, 1usize, false);
                while !st.is_terminal() {
                    st.legal_action_mask(&data, &mut mask);
                    let (lc, only) = first_or_only(&mask);
                    let act = if lc == 1 {
                        only
                    } else {
                        d += 1;
                        select_best_action_cached(&data, &net, &st, &mut cache)
                    };
                    let wt = st.turn_in_round;
                    let sr = st.step(&data, act);
                    n += 1;
                    fr = sr.round_reached;
                    if sr.round_cleared { tt += wt as u64; cr += 1; }
                    if sr.done { cl = sr.cleared; break; }
                }
                (cl, cl && st.total_busts == 0, fr, st.lp, tt, cr, d, n)
            })
            .collect();
        (
            res.iter().filter(|r| r.0).count() as f64,
            res.iter().filter(|r| r.1).count() as f64,
            res.iter().map(|r| r.2 as f64).sum::<f64>(),
            res.iter().map(|r| r.3 as f64).sum::<f64>(),
            res.iter().map(|r| r.4 as f64).sum::<f64>(),
            res.iter().map(|r| r.5 as f64).sum::<f64>(),
            res.iter().map(|r| r.6 as f64).sum::<f64>(),
            res.iter().map(|r| r.7 as f64).sum::<f64>(),
        )
    };
    let denom = episodes.max(1) as f64;
    let out = unsafe { slice::from_raw_parts_mut(out_stats, 8) };
    out[0] = clr / denom;
    out[1] = rnds / denom;
    out[2] = zd / denom;
    out[3] = lps / denom;
    out[4] = if clrd_rnds > 0.0 { turns / clrd_rnds } else { 0.0 };
    out[5] = decs;
    out[6] = nats;
    out[7] = t0.elapsed().as_secs_f64();
    0
}

/// Build fixed Track-B non-terminal cliff rescue suite (e.g. 512 snapshots) from a `.pukey` model.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn pvi_build_cliff_bench(
    pukey_path: *const c_char,
    count: usize,
    seed: u64,
    out_path: *const c_char,
) -> i32 {
    let Ok(ps) = unsafe { CStr::from_ptr(pukey_path) }.to_str() else { return -1; };
    let Ok(op) = unsafe { CStr::from_ptr(out_path) }.to_str() else { return -1; };
    let Ok(net) = CpuNet::load_pukey(Path::new(ps)) else { return -2; };
    let Ok(data) = GameData::load_embedded() else { return -3; };

    let mut bank_snaps: Vec<ChallengeState> = Vec::new();
    let mut s = seed;
    let mut rng = Rng::new(seed ^ 0xbeef_cafe_1234_5678);
    let max_rounds = 12;
    for _ in 0..max_rounds {
        if bank_snaps.len() >= count { break; }
        let col = collect_policy_episodes_batched(
            &data,
            &net,
            RolloutBatchSpec::Fresh { episodes: 256, base_seed: s },false,None,
        );
        s = s.wrapping_add(10_000);
        for st in col.bank_crisis.into_iter().chain(col.bank_rewinds) {
            if !st.is_terminal() && st.round < 99 {
                bank_snaps.push(st);
            }
        }
    }
    let selected = sample_ordered_cap(bank_snaps, count, &mut rng);
    match save_cliff_bench_jsonl(&selected, Path::new(op)) {
        Ok(()) => selected.len() as i32,
        Err(_) => -4,
    }
}

/// Evaluate `.pukey` model on fixed Track-B Cliff Rescue suite.
/// out_stats (4 floats): [rescue_clear_rate, clean_rescue_rate, n_states, elapsed_s]
#[unsafe(no_mangle)]
pub unsafe extern "C" fn pvi_eval_cliff(
    pukey_path: *const c_char,
    cliff_path: *const c_char,
    out_stats: *mut f64,
) -> i32 {
    let Ok(ps) = unsafe { CStr::from_ptr(pukey_path) }.to_str() else { return -1; };
    let Ok(cp) = unsafe { CStr::from_ptr(cliff_path) }.to_str() else { return -1; };
    let Ok(net) = CpuNet::load_pukey(Path::new(ps)) else { return -2; };
    let Ok(data) = GameData::load_embedded() else { return -3; };
    let Ok(states) = load_cliff_bench_jsonl(Path::new(cp), &data) else { return -4; };
    if states.is_empty() { return -5; }
    let t0 = Instant::now();
    let n = states.len();
    let nt = rayon::current_num_threads().max(1);
    let chunk_sz = ((n + nt - 1) / nt).clamp(1, 32);
    let n_chunks = (n + chunk_sz - 1) / chunk_sz;

    let res: Vec<(u64, u64)> = (0..n_chunks)
        .into_par_iter()
        .map(|c| {
            let st0 = c * chunk_sz;
            let cnt = (n - st0).min(chunk_sz);
            let mut envs: Vec<ChallengeState> = states[st0..st0 + cnt].to_vec();
            let init_busts: Vec<u16> = envs.iter().map(|e| e.total_busts).collect();
            let mut done = vec![false; cnt];
            let mut cleared = vec![false; cnt];
            let mut act_ids = Vec::with_capacity(cnt);
            let mut obs_b = vec![0.0f32; cnt * OBS_DIM];
            let mut mask_b = vec![false; cnt * NUM_ACTIONS];
            let mut lp_b = vec![0.0f32; cnt * NUM_ACTIONS];
            let mut m = [false; NUM_ACTIONS];
            loop {
                act_ids.clear();
                for i in 0..cnt {
                    if done[i] { continue; }
                    let st = &mut envs[i];
                    loop {
                        if st.is_terminal() {
                            done[i] = true;
                            cleared[i] = st.rounds_cleared() >= 99;
                            break;
                        }
                        st.legal_action_mask(&data, &mut m);
                        let (lc, only) = first_or_only(&m);
                        if lc == 1 {
                            let sr = st.step(&data, only);
                            if sr.done { done[i] = true; cleared[i] = sr.cleared; break; }
                        } else {
                            let sl = act_ids.len();
                            act_ids.push(i);
                            st.write_obs(&data, &mut obs_b[sl * OBS_DIM..(sl + 1) * OBS_DIM]);
                            mask_b[sl * NUM_ACTIONS..(sl + 1) * NUM_ACTIONS].copy_from_slice(&m);
                            break;
                        }
                    }
                }
                let k = act_ids.len();
                if k == 0 { break; }
                net.infer_batch_actor_seq(&obs_b[..k * OBS_DIM], &mask_b[..k * NUM_ACTIONS], k, &mut lp_b[..k * NUM_ACTIONS]);
                for sl in 0..k {
                    let i = act_ids[sl];
                    let act = select_greedy_action_canonical(&envs[i],
                        &lp_b[sl * NUM_ACTIONS..(sl + 1) * NUM_ACTIONS],
                        &mask_b[sl * NUM_ACTIONS..(sl + 1) * NUM_ACTIONS],
                    );
                    let sr = envs[i].step(&data, act);
                    if sr.done { done[i] = true; cleared[i] = sr.cleared; }
                }
            }
            let c_clr = cleared.iter().filter(|x| **x).count() as u64;
            let c_cln = cleared.iter().enumerate().filter(|(i, x)| **x && envs[*i].total_busts == init_busts[*i]).count() as u64;
            (c_clr, c_cln)
        })
        .collect();
    let tot_clr: f64 = res.iter().map(|r| r.0 as f64).sum();
    let tot_cln: f64 = res.iter().map(|r| r.1 as f64).sum();
    let out = unsafe { slice::from_raw_parts_mut(out_stats, 4) };
    out[0] = tot_clr / (n as f64);
    out[1] = tot_cln / (n as f64);
    out[2] = n as f64;
    out[3] = t0.elapsed().as_secs_f64();
    0
}

/// Stage-3 Student Distillation state collector: collects states along rollouts of `rollout_pukey`
/// (fresh episodes + SnapshotBank states) up to `max_states` rows.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn pvi_collect_student_states(
    rollout_pukey: *const c_char,
    bank_path: *const c_char,
    episodes: usize,
    seed: u64,
    max_states: usize,
    obs_out: *mut f32,
    mask_out: *mut u8,
    is_dec_out: *mut u8,
    round_out: *mut u8,
    is_shop_out: *mut u8,
) -> isize {
    let Ok(ps) = unsafe { CStr::from_ptr(rollout_pukey) }.to_str() else { return -1; };
    let Ok(net) = CpuNet::load_pukey(Path::new(ps)) else { return -2; };
    let Ok(data) = GameData::load_embedded() else { return -3; };

    let mut init_states: Vec<ChallengeState> = (0..episodes)
        .map(|i| ChallengeState::new(&data, seed.wrapping_add(i as u64)))
        .collect();
    if !bank_path.is_null() {
        let bp = unsafe { CStr::from_ptr(bank_path) }.to_str().unwrap_or("");
        if !bp.is_empty() && Path::new(bp).exists() {
            if let Ok(bank) = SnapshotBank::load_jsonl(Path::new(bp), &data) {
                let mut rng = Rng::new(seed ^ 0x7777_3333);
                let extra = bank.sample_bank_states(&data, (episodes / 2).max(32), 0.35, &mut rng, seed ^ 0x1234);
                init_states.extend(extra.into_iter().map(|(s, _)| s));
            }
        }
    }
    let total_eps = init_states.len();
    let nt = rayon::current_num_threads().max(1);
    let chunk_sz = ((total_eps + nt - 1) / nt).clamp(1, 32);
    let n_chunks = (total_eps + chunk_sz - 1) / chunk_sz;

    struct Row {
        obs: [f32; OBS_DIM],
        mask: [u8; NUM_ACTIONS],
        is_dec: u8,
        round: u8,
        is_shop: u8,
    }
    let rows: Vec<Row> = (0..n_chunks)
        .into_par_iter()
        .flat_map(|c| {
            let st0 = c * chunk_sz;
            let cnt = (total_eps - st0).min(chunk_sz);
            let mut envs = init_states[st0..st0 + cnt].to_vec();
            let mut done = vec![false; cnt];
            let mut steps = vec![0usize; cnt];
            let mut act_ids = Vec::with_capacity(cnt);
            let mut obs_b = vec![0.0f32; cnt * OBS_DIM];
            let mut mask_b = vec![false; cnt * NUM_ACTIONS];
            let mut lp_b = vec![0.0f32; cnt * NUM_ACTIONS];
            let mut m = [false; NUM_ACTIONS];
            let mut out = Vec::new();
            let stride = 8usize;

            loop {
                act_ids.clear();
                for i in 0..cnt {
                    if done[i] { continue; }
                    let st = &mut envs[i];
                    loop {
                        if st.is_terminal() { done[i] = true; break; }
                        st.legal_action_mask(&data, &mut m);
                        let (lc, only) = first_or_only(&m);
                        if lc == 1 {
                            if st.step(&data, only).done { done[i] = true; break; }
                        } else {
                            let sl = act_ids.len();
                            act_ids.push(i);
                            st.write_obs(&data, &mut obs_b[sl * OBS_DIM..(sl + 1) * OBS_DIM]);
                            mask_b[sl * NUM_ACTIONS..(sl + 1) * NUM_ACTIONS].copy_from_slice(&m);
                            break;
                        }
                    }
                }
                let k = act_ids.len();
                if k == 0 { break; }
                net.infer_batch_actor_seq(&obs_b[..k * OBS_DIM], &mask_b[..k * NUM_ACTIONS], k, &mut lp_b[..k * NUM_ACTIONS]);
                for sl in 0..k {
                    let i = act_ids[sl];
                    let is_shop = envs[i].phase == Phase::SoulShop;
                    let keep = is_shop || envs[i].lp == 0 || steps[i].is_multiple_of(stride);
                    if keep {
                        let mut ro = [0.0f32; OBS_DIM];
                        ro.copy_from_slice(&obs_b[sl * OBS_DIM..(sl + 1) * OBS_DIM]);
                        let mut rm = [0u8; NUM_ACTIONS];
                        for a in 0..NUM_ACTIONS { rm[a] = u8::from(mask_b[sl * NUM_ACTIONS + a]); }
                        out.push(Row {
                            obs: ro,
                            mask: rm,
                            is_dec: 1,
                            round: envs[i].round.min(99) as u8,
                            is_shop: u8::from(is_shop),
                        });
                    }
                    steps[i] += 1;
                    let act = select_greedy_action_canonical(&envs[i],
                        &lp_b[sl * NUM_ACTIONS..(sl + 1) * NUM_ACTIONS],
                        &mask_b[sl * NUM_ACTIONS..(sl + 1) * NUM_ACTIONS],
                    );
                    if envs[i].step(&data, act).done { done[i] = true; }
                }
            }
            out
        })
        .collect();

    // Round-uniform subsample down to max_states if larger
    let mut rng = Rng::new(seed ^ 0xabcd_ef01);
    let mut keep_idx: Vec<usize> = (0..rows.len()).collect();
    if keep_idx.len() > max_states {
        for i in 0..max_states {
            let j = i + rng.gen_range(keep_idx.len() - i);
            keep_idx.swap(i, j);
        }
        keep_idx.truncate(max_states);
    }
    let n = keep_idx.len();
    let oo = unsafe { slice::from_raw_parts_mut(obs_out, n * OBS_DIM) };
    let mo = unsafe { slice::from_raw_parts_mut(mask_out, n * NUM_ACTIONS) };
    let do_ = unsafe { slice::from_raw_parts_mut(is_dec_out, n) };
    let ro = unsafe { slice::from_raw_parts_mut(round_out, n) };
    let so = unsafe { slice::from_raw_parts_mut(is_shop_out, n) };
    for (dst_i, &src_i) in keep_idx.iter().enumerate() {
        oo[dst_i * OBS_DIM..(dst_i + 1) * OBS_DIM].copy_from_slice(&rows[src_i].obs);
        mo[dst_i * NUM_ACTIONS..(dst_i + 1) * NUM_ACTIONS].copy_from_slice(&rows[src_i].mask);
        do_[dst_i] = rows[src_i].is_dec;
        ro[dst_i] = rows[src_i].round;
        so[dst_i] = rows[src_i].is_shop;
    }
    n as isize
}

/// Per-episode exact autopsy with end-reason classification (0=Clear, 1=NormalLoss, 2=END05, 3=END06).
/// Writes 8 i32s per episode in exact seed order `seed_start + i`:
///   [cleared, zd, final_round, final_lp, total_busts, end_reason, decisions, cleared_turns]
#[unsafe(no_mangle)]
pub unsafe extern "C" fn pvi_autopsy_cpu(
    pukey_path: *const c_char,
    seed_start: u64,
    episodes: usize,
    use_search: u8,
    out_rows: *mut i32, c_cal:f32, b0_cal:f32, r_min:f32, lp_gamma:u8,
) -> i32 {
    let Ok(ps) = unsafe { CStr::from_ptr(pukey_path) }.to_str() else { return -1; };
    let Ok(net) = CpuNet::load_pukey(Path::new(ps)) else { return -2; };
    let Ok(data) = GameData::load_embedded() else { return -3; };
    let cool_act = pukey_sim::Action::UseCoolOff.to_index();

    // THEORY17-T2: `use_search == 3` (V4 search) supports both twin and Stock critics via hybrid `(c_cal, b0_cal)` radius.
    let rows: Vec<[i32; 8]> = if use_search == 0 && episodes > 256 {
        let nt = rayon::current_num_threads().max(1);
        let chunk_sz = ((episodes + nt - 1) / nt).clamp(1, 32);
        let n_chunks = (episodes + chunk_sz - 1) / chunk_sz;
        let mut flat: Vec<(usize, [i32; 8])> = (0..n_chunks)
            .into_par_iter()
            .flat_map(|c| {
                let st0 = c * chunk_sz;
                let cnt = (episodes - st0).min(chunk_sz);
                let mut envs: Vec<ChallengeState> = (0..cnt)
                    .map(|j| ChallengeState::new(&data, seed_start.wrapping_add((st0 + j) as u64)))
                    .collect();
                let mut done = vec![false; cnt];
                let mut cleared = vec![false; cnt];
                let mut fr = vec![1i32; cnt];
                let mut reason = vec![1i32; cnt];
                let mut decs = vec![0i32; cnt];
                let mut turns = vec![0i32; cnt];
                let mut act_ids = Vec::with_capacity(cnt);
                let mut obs_b = vec![0.0f32; cnt * OBS_DIM];
                let mut mask_b = vec![false; cnt * NUM_ACTIONS];
                let mut lp_b = vec![0.0f32; cnt * NUM_ACTIONS];
                let mut m = [false; NUM_ACTIONS];

                loop {
                    act_ids.clear();
                    for i in 0..cnt {
                        if done[i] { continue; }
                        let st = &mut envs[i];
                        loop {
                            if st.is_terminal() {
                                done[i] = true;
                                cleared[i] = st.rounds_cleared() >= 99;
                                fr[i] = st.round as i32;
                                if cleared[i] { reason[i] = 0; }
                                break;
                            }
                            st.legal_action_mask(&data, &mut m);
                            let (lc, only) = first_or_only(&m);
                            if lc == 1 {
                                let wt = st.turn_in_round as i32;
                                let was_cool = only == cool_act && st.cool_off_would_self_destruct(&data);
                                let sr = st.step(&data, only);
                                fr[i] = sr.round_reached as i32;
                                if sr.round_cleared { turns[i] += wt; }
                                if sr.done {
                                    done[i] = true;
                                    cleared[i] = sr.cleared;
                                    reason[i] = if sr.cleared { 0 } else if was_cool { 3 } else if st.ended_by_trip { 2 } else { 1 };
                                    break;
                                }
                            } else {
                                let sl = act_ids.len();
                                act_ids.push(i);
                                st.write_obs(&data, &mut obs_b[sl * OBS_DIM..(sl + 1) * OBS_DIM]);
                                mask_b[sl * NUM_ACTIONS..(sl + 1) * NUM_ACTIONS].copy_from_slice(&m);
                                break;
                            }
                        }
                    }
                    let k = act_ids.len();
                    if k == 0 { break; }
                    net.infer_batch_actor_seq(&obs_b[..k * OBS_DIM], &mask_b[..k * NUM_ACTIONS], k, &mut lp_b[..k * NUM_ACTIONS]);
                    for sl in 0..k {
                        let i = act_ids[sl];
                        let act = select_greedy_action_canonical(&envs[i],
                            &lp_b[sl * NUM_ACTIONS..(sl + 1) * NUM_ACTIONS],
                            &mask_b[sl * NUM_ACTIONS..(sl + 1) * NUM_ACTIONS],
                        );
                        decs[i] += 1;
                        let wt = envs[i].turn_in_round as i32;
                        let was_cool = act == cool_act && envs[i].cool_off_would_self_destruct(&data);
                        let sr = envs[i].step(&data, act);
                        fr[i] = sr.round_reached as i32;
                        if sr.round_cleared { turns[i] += wt; }
                        if sr.done {
                            done[i] = true;
                            cleared[i] = sr.cleared;
                            reason[i] = if sr.cleared { 0 } else if was_cool { 3 } else if envs[i].ended_by_trip { 2 } else { 1 };
                        }
                    }
                }
                (0..cnt)
                    .map(|i| {
                        let zd = i32::from(cleared[i] && envs[i].total_busts == 0);
                        (st0 + i, [i32::from(cleared[i]), zd, fr[i], envs[i].lp, envs[i].total_busts as i32, reason[i], decs[i], turns[i]])
                    })
                    .collect::<Vec<_>>()
            })
            .collect();
        flat.sort_unstable_by_key(|(idx, _)| *idx);
        flat.into_iter().map(|(_, r)| r).collect()
    } else {
        (0..episodes)
            .into_par_iter()
            .map(|i| {
                let mut st = ChallengeState::new(&data, seed_start.wrapping_add(i as u64));
                let mut mask = [false; NUM_ACTIONS];
                let mut obs_buf = [0.0f32; OBS_DIM];
                let mut lp_buf = [0.0f32; NUM_ACTIONS];
                let mut cache = LeafCache::new();
                let (mut decs, mut turns, mut fr, mut cl, mut rsn) = (0i32, 0i32, 1i32, false, 1i32);
                while !st.is_terminal() {
                    st.legal_action_mask(&data, &mut mask);
                    let (lc, only) = first_or_only(&mask);
                    let act = if lc == 1 {
                        only
                    } else {
                        decs += 1;
                        if use_search == 0 {
                            st.write_obs(&data, &mut obs_buf);
                            net.infer_actor_one_tls(&obs_buf, &mask, &mut lp_buf);
                            select_greedy_action_canonical(&st,&lp_buf, &mask)
                        } else if use_search == 5 {
                            select_best_action_v43_cached(&data, &net, &st, &mut cache, V4Config{c_cal,b0_cal,r_min,lp_gamma:lp_gamma!=0,force_l2:false}, V43Opt::v45_full()).action
                        } else if use_search == 4 {
                            select_best_action_v43_cached(&data, &net, &st, &mut cache, V4Config{c_cal,b0_cal,r_min,lp_gamma:lp_gamma!=0,force_l2:false}, V43Opt{deep_early:true, ..V43Opt::default()}).action
                        } else if use_search == 3 {
                            select_best_action_v4_cached(&data,&net,&st,&mut cache,V4Config{c_cal,b0_cal,r_min,lp_gamma:lp_gamma!=0,force_l2:false}).action
                        } else if use_search == 2 {
                            select_best_action_math_cached(&data, &net, &st, &mut cache)
                        } else {
                            select_best_action_cached(&data, &net, &st, &mut cache)
                        }
                    };
                    let wt = st.turn_in_round as i32;
                    let was_cool = act == cool_act && st.cool_off_would_self_destruct(&data);
                    let sr = st.step(&data, act);
                    fr = sr.round_reached as i32;
                    if sr.round_cleared { turns += wt; }
                    if sr.done {
                        cl = sr.cleared;
                        rsn = if sr.cleared { 0 } else if was_cool { 3 } else if st.ended_by_trip { 2 } else { 1 };
                        break;
                    }
                }
                [i32::from(cl), i32::from(cl && st.total_busts == 0), fr, st.lp, st.total_busts as i32, rsn, decs, turns]
            })
            .collect()
    };

    let out = unsafe { slice::from_raw_parts_mut(out_rows, episodes * 8) };
    for (i, r) in rows.iter().enumerate() {
        out[i * 8..(i + 1) * 8].copy_from_slice(r);
    }
    0
}


#[unsafe(no_mangle)]
pub unsafe extern "C" fn v4_pvi_config(eng:*mut PviEngine,gamma:u8,q:*const f32,search:u8,c_cal:f32,b0_cal:f32,r_min:f32,hindsight:u8) {
    let eng=unsafe{&mut *eng};
    eng.lp_gamma=gamma!=0;
    eng.hindsight_enabled=hindsight!=0;
    eng.v43_deep=search>=2;
    eng.bank.hazard=if q.is_null(){None}else{Some(unsafe{*(q as *const [f32;6])})};
    eng.cfg=(search!=0).then_some(V4Config{lp_gamma:eng.lp_gamma,c_cal,b0_cal,r_min,force_l2:false});
}

/// Batched exact policy rollout to terminal state across a chunk of environments (10x+ faster than 1-row TLS).
fn run_batched_policy_chunk(
    data: &GameData,
    net: &CpuNet,
    envs: &mut [ChallengeState],
    stop_at_tight: bool,
    lp_gamma: bool,
    entry_round_turns: Option<&[(usize, u16, f32)]>,
) -> Vec<f32> {
    let cnt = envs.len();
    let mut done = vec![false; cnt];
    let mut round_disc = vec![None::<f32>; cnt];
    let mut act_ids = Vec::with_capacity(cnt);
    let mut obs_b = vec![0.0f32; cnt * OBS_DIM];
    let mut mask_b = vec![false; cnt * NUM_ACTIONS];
    let mut lp_b = vec![0.0f32; cnt * NUM_ACTIONS];
    let mut m = [false; NUM_ACTIONS];
    loop {
        act_ids.clear();
        for i in 0..cnt {
            if done[i] { continue; }
            let st = &mut envs[i];
            loop {
                if st.is_terminal()
                    || (stop_at_tight
                        && st.phase == Phase::BoardReroll
                        && (st.player_alcohol_max - st.player_alcohol <= 8 || st.round >= 98))
                {
                    done[i] = true;
                    break;
                }
                st.legal_action_mask(data, &mut m);
                let (lc, only) = first_or_only(&m);
                if lc == 1 {
                    let turn = st.turn_in_round;
                    let res = st.step(data, only);
                    if let Some(meta) = entry_round_turns {
                        if round_disc[i].is_none() && (res.round_cleared || res.cleared || res.player_busted || res.done) {
                            let (_, entry_t, g) = meta[i];
                            round_disc[i] = Some(if res.round_cleared || res.cleared {
                                g.powi(turn.saturating_sub(entry_t) as i32)
                            } else { 0.0 });
                        }
                    }
                    if res.done {
                        done[i] = true;
                        break;
                    }
                } else {
                    let sl = act_ids.len();
                    act_ids.push(i);
                    st.write_obs(data, &mut obs_b[sl * OBS_DIM..(sl + 1) * OBS_DIM]);
                    mask_b[sl * NUM_ACTIONS..(sl + 1) * NUM_ACTIONS].copy_from_slice(&m);
                    break;
                }
            }
        }
        let k = act_ids.len();
        if k == 0 { break; }
        net.infer_batch_actor_seq(&obs_b[..k * OBS_DIM], &mask_b[..k * NUM_ACTIONS], k, &mut lp_b[..k * NUM_ACTIONS]);
        for sl in 0..k {
            let i = act_ids[sl];
            let st = &mut envs[i];
            let act = select_greedy_action_canonical(
                st,
                &lp_b[sl * NUM_ACTIONS..(sl + 1) * NUM_ACTIONS],
                &mask_b[sl * NUM_ACTIONS..(sl + 1) * NUM_ACTIONS],
            );
            let turn = st.turn_in_round;
            let res = st.step(data, act);
            if let Some(meta) = entry_round_turns {
                if round_disc[i].is_none() && (res.round_cleared || res.cleared || res.player_busted || res.done) {
                    let (_, entry_t, g) = meta[i];
                    round_disc[i] = Some(if res.round_cleared || res.cleared {
                        g.powi(turn.saturating_sub(entry_t) as i32)
                    } else { 0.0 });
                }
            }
            if res.done {
                done[i] = true;
            }
        }
    }
    let _ = lp_gamma;
    round_disc.into_iter().map(|x| x.unwrap_or(0.0)).collect()
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn v4_pairs(path:*const c_char,n:usize,seed:u64,gamma:u8,out:*mut [f32;4])->i32 {
    let Ok(name)=unsafe{CStr::from_ptr(path)}.to_str() else{return -1};
    let Ok(net)=CpuNet::load_pukey(Path::new(name)) else{return -2};
    let data=GameData::load_embedded().unwrap();
    let rows=unsafe{slice::from_raw_parts_mut(out,n)};
    let nt = rayon::current_num_threads().max(1);
    let chunk_sz = ((n + nt - 1) / nt).clamp(4, 16);
    rows.par_chunks_mut(chunk_sz).enumerate().for_each(|(ci, out_chunk)| {
        let base = ci * chunk_sz;
        let cnt = out_chunk.len();
        let mut rngs: Vec<Rng> = (0..cnt).map(|j| Rng::new(seed.wrapping_add((base + j) as u64))).collect();
        let mut roots: Vec<ChallengeState> = rngs.iter_mut().map(|r| ChallengeState::new(&data, r.next_u64())).collect();
        run_batched_policy_chunk(&data, &net, &mut roots, true, gamma != 0, None);

        let mut valid_idx = Vec::with_capacity(cnt);
        let mut twin_envs = Vec::with_capacity(cnt * 2);
        let mut twin_meta = Vec::with_capacity(cnt * 2);
        let mut pred_obs = Vec::with_capacity(cnt * OBS_DIM);
        for j in 0..cnt {
            if roots[j].is_terminal() {
                out_chunk[j] = [f32::NAN; 4];
                continue;
            }
            valid_idx.push(j);
            let mut obs = [0.0f32; OBS_DIM];
            roots[j].write_obs(&data, &mut obs);
            pred_obs.extend_from_slice(&obs);
            let g = roots[j].gamma_at_entry(gamma != 0);
            let entry_t = roots[j].effective_turn_in_round();
            for _ in 0..2 {
                let mut x = roots[j].clone();
                x.rng = Rng::new(rngs[j].next_u64());
                let belief = x.belief.consistent_worlds();
                let worlds = belief.as_slice();
                x.glass_drinks = worlds[x.rng.weighted_index(worlds.len(), |k| worlds[k].1)].0;
                twin_envs.push(x);
                twin_meta.push((j, entry_t, g));
            }
        }
        if valid_idx.is_empty() { return; }
        let mut preds = vec![[0.0f32; 6]; valid_idx.len()];
        net.critic_rows(&pred_obs, &mut preds);
        let r_discs = run_batched_policy_chunk(&data, &net, &mut twin_envs, false, gamma != 0, Some(&twin_meta));
        for (vi, &j) in valid_idx.iter().enumerate() {
            let st = &roots[j];
            let [v, r, c, d, e, sig] = preds[vi];
            let utility = |v, r, c, d, e| pukey_engine::cpu_infer::utility_v4(st.lp, v, r, c, d, e);
            let eval_twin = |ti: usize| {
                let x = &twin_envs[ti];
                let clear = (x.rounds_cleared() == 99) as u8 as f32;
                utility(
                    (x.rounds_cleared() - st.rounds_cleared()) as f32,
                    r_discs[ti],
                    clear,
                    clear * ((x.total_busts == st.total_busts) as u8 as f32),
                    x.ended_by_trip as u8 as f32,
                )
            };
            out_chunk[j] = [utility(v, r, c, d, e), eval_twin(vi * 2), eval_twin(vi * 2 + 1), sig];
        }
    });
    0
}

#[unsafe(no_mangle)]
pub extern "C" fn v4_promotion(plus:f64,minus:f64,nd_plus:f64,cliff:f64)->i32 {
    pukey_engine::promotion_status(plus,minus,nd_plus,cliff.is_finite().then_some(cliff))
}
