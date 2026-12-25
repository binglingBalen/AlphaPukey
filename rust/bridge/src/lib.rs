//! High-throughput zero-copy Rust FFI bridge for V3 B580 training & CPU MKL Expectimax search.
//! Wraps upstream `pukey-sim` and `pukey-engine` (`3c5293d`, MIT OR Apache-2.0).

mod snapshot_bank;
mod v9_trainer;

use std::ffi::{CStr, c_char};
use std::path::Path;
use std::slice;
use std::sync::atomic::{AtomicU64, Ordering};
use std::time::Instant;

use pukey_engine::cpu_infer::CpuNet;
use pukey_engine::search::{LeafCache, select_best_action_cached};
use pukey_engine::select_greedy_action_canonical;
use pukey_sim::{ChallengeState, GameData, NUM_ACTIONS, OBS_DIM};
use rayon::prelude::*;

pub struct EnvPool {
    data: GameData,
    envs: Vec<ChallengeState>,
    next_seed: AtomicU64,
    fast_forward: bool,
}

#[inline]
fn first_or_only_legal(mask: &[bool; NUM_ACTIONS]) -> (usize, usize) {
    let mut count = 0usize;
    let mut first = 0usize;
    for (i, &ok) in mask.iter().enumerate() {
        if ok {
            if count == 0 {
                first = i;
            }
            count += 1;
        }
    }
    (count, first)
}

#[inline]
fn fast_forward_to_decision(
    data: &GameData,
    st: &mut ChallengeState,
    fast_forward: bool,
    mask_out: &mut [bool; NUM_ACTIONS],
    reward_acc: &mut f32,
    busted_acc: &mut bool,
    round_adv_acc: &mut bool,
    round_clr_acc: &mut bool,
    native_acc: &mut u32,
) -> Option<(bool, usize)> {
    loop {
        if st.is_terminal() {
            return Some((st.rounds_cleared() >= 99, st.round));
        }
        st.legal_action_mask(data, mask_out);
        if !fast_forward {
            return None;
        }
        let (cnt, only_act) = first_or_only_legal(mask_out);
        if cnt != 1 {
            return None;
        }
        let res = st.step(data, only_act);
        *reward_acc += res.reward;
        *busted_acc |= res.player_busted;
        *round_adv_acc |= res.round_advanced;
        *round_clr_acc |= res.round_cleared;
        *native_acc += 1;
        if res.done {
            return Some((res.cleared, res.round_reached));
        }
    }
}

#[unsafe(no_mangle)]
pub extern "C" fn v4_obs_dim() -> usize {
    OBS_DIM
}

#[unsafe(no_mangle)]
pub extern "C" fn v4_num_actions() -> usize {
    NUM_ACTIONS
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn v4_blas_backend(out_buf: *mut u8, cap: usize) -> usize {
    let name = pukey_blas::backend_name().as_bytes();
    let n = name.len().min(cap);
    if !out_buf.is_null() && n > 0 {
        unsafe { std::ptr::copy_nonoverlapping(name.as_ptr(), out_buf, n) };
    }
    n
}

#[unsafe(no_mangle)]
pub extern "C" fn v4_pool_new(
    num_envs: usize,
    seed_start: u64,
    fast_forward: u8,
) -> *mut EnvPool {
    let data = GameData::load_embedded().expect("embedded GameData");
    let envs: Vec<ChallengeState> = (0..num_envs)
        .into_par_iter()
        .map(|i| ChallengeState::new(&data, seed_start.wrapping_add(i as u64)))
        .collect();
    Box::into_raw(Box::new(EnvPool {
        data,
        envs,
        next_seed: AtomicU64::new(seed_start.wrapping_add(num_envs as u64)),
        fast_forward: fast_forward != 0,
    }))
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn v4_pool_free(pool: *mut EnvPool) {
    if !pool.is_null() {
        drop(unsafe { Box::from_raw(pool) });
    }
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn v4_pool_reset(
    pool: *mut EnvPool,
    seed_start: u64,
    obs_out: *mut f32,
    mask_out: *mut u8,
) {
    let pool = unsafe { &mut *pool };
    let n = pool.envs.len();
    let obs_slice = unsafe { slice::from_raw_parts_mut(obs_out, n * OBS_DIM) };
    let mask_slice = unsafe { slice::from_raw_parts_mut(mask_out, n * NUM_ACTIONS) };
    let data = &pool.data;
    let ff = pool.fast_forward;
    pool.next_seed
        .store(seed_start.wrapping_add(n as u64), Ordering::Relaxed);

    pool.envs
        .par_iter_mut()
        .zip(obs_slice.par_chunks_exact_mut(OBS_DIM))
        .zip(mask_slice.par_chunks_exact_mut(NUM_ACTIONS))
        .enumerate()
        .with_min_len(16)
        .for_each(|(i, ((st, obs_row), mask_row))| {
            *st = ChallengeState::new(data, seed_start.wrapping_add(i as u64));
            let mut m = [false; NUM_ACTIONS];
            let (mut r, mut b, mut ra, mut rc, mut ns) = (0.0f32, false, false, false, 0u32);
            let _ = fast_forward_to_decision(
                data, st, ff, &mut m, &mut r, &mut b, &mut ra, &mut rc, &mut ns,
            );
            st.write_obs(data, obs_row);
            for k in 0..NUM_ACTIONS {
                mask_row[k] = u8::from(m[k]);
            }
        });
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn v4_pool_step(
    pool: *mut EnvPool,
    actions: *const i64,
    obs_out: *mut f32,
    mask_out: *mut u8,
    reward_out: *mut f32,
    flags_out: *mut u8, // bit0=done, bit1=cleared, bit2=busted, bit3=round_adv, bit4=round_clr
    round_out: *mut i32,
    native_steps_out: *mut u32,
) {
    let pool = unsafe { &mut *pool };
    let n = pool.envs.len();
    let acts = unsafe { slice::from_raw_parts(actions, n) };
    let obs_slice = unsafe { slice::from_raw_parts_mut(obs_out, n * OBS_DIM) };
    let mask_slice = unsafe { slice::from_raw_parts_mut(mask_out, n * NUM_ACTIONS) };
    let rew_slice = unsafe { slice::from_raw_parts_mut(reward_out, n) };
    let flg_slice = unsafe { slice::from_raw_parts_mut(flags_out, n) };
    let rnd_slice = unsafe { slice::from_raw_parts_mut(round_out, n) };
    let nat_slice = unsafe { slice::from_raw_parts_mut(native_steps_out, n) };

    let data = &pool.data;
    let next_seed = &pool.next_seed;
    let ff = pool.fast_forward;

    pool.envs
        .par_iter_mut()
        .zip(obs_slice.par_chunks_exact_mut(OBS_DIM))
        .zip(mask_slice.par_chunks_exact_mut(NUM_ACTIONS))
        .zip(rew_slice.par_iter_mut())
        .zip(flg_slice.par_iter_mut())
        .zip(rnd_slice.par_iter_mut())
        .zip(nat_slice.par_iter_mut())
        .enumerate()
        .with_min_len(16)
        .for_each(|(i, ((((((st, obs_row), mask_row), rew_o), flg_o), rnd_o), nat_o))| {
            let act = acts[i] as usize;
            let res = st.step(data, act);
            let mut reward = res.reward;
            let mut busted = res.player_busted;
            let mut round_adv = res.round_advanced;
            let mut round_clr = res.round_cleared;
            let mut native = 1u32;
            let mut m = [false; NUM_ACTIONS];

            let term = if res.done {
                Some((res.cleared, res.round_reached))
            } else {
                fast_forward_to_decision(
                    data,
                    st,
                    ff,
                    &mut m,
                    &mut reward,
                    &mut busted,
                    &mut round_adv,
                    &mut round_clr,
                    &mut native,
                )
            };

            let mut flags = 0u8;
            if busted {
                flags |= 1 << 2;
            }
            if round_adv {
                flags |= 1 << 3;
            }
            if round_clr {
                flags |= 1 << 4;
            }

            if let Some((cleared, final_round)) = term {
                flags |= 1 << 0;
                if cleared {
                    flags |= 1 << 1;
                }
                *rnd_o = final_round as i32;
                // Auto-reset immediately for zero-stall vectorized rollout.
                let s = next_seed.fetch_add(1, Ordering::Relaxed);
                *st = ChallengeState::new(data, s);
                let (mut r0, mut b0, mut ra0, mut rc0, mut ns0) = (0.0f32, false, false, false, 0u32);
                let _ = fast_forward_to_decision(
                    data, st, ff, &mut m, &mut r0, &mut b0, &mut ra0, &mut rc0, &mut ns0,
                );
            } else {
                *rnd_o = st.round as i32;
            }

            *rew_o = reward;
            *flg_o = flags;
            *nat_o = native;
            st.write_obs(data, obs_row);
            for k in 0..NUM_ACTIONS {
                mask_row[k] = u8::from(m[k]);
            }
        });
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn v4_infer_cpu_verify(
    pukey_path: *const c_char,
    obs_in: *const f32,
    mask_in: *const u8,
    batch: usize,
    lp_out: *mut f32,
    v_out: *mut f32,
    pr_out: *mut f32,
    pc_out: *mut f32,
    pnd_out: *mut f32,
) -> i32 {
    let Ok(path_str) = unsafe { CStr::from_ptr(pukey_path) }.to_str() else {
        return -1;
    };
    let Ok(net) = CpuNet::load_pukey(Path::new(path_str)) else {
        return -2;
    };
    let obs = unsafe { slice::from_raw_parts(obs_in, batch * OBS_DIM) };
    let mask_u8 = unsafe { slice::from_raw_parts(mask_in, batch * NUM_ACTIONS) };
    let mask_bool: Vec<bool> = mask_u8.iter().map(|&x| x != 0).collect();

    let lp = unsafe { slice::from_raw_parts_mut(lp_out, batch * NUM_ACTIONS) };
    let v = unsafe { slice::from_raw_parts_mut(v_out, batch) };
    let pr = unsafe { slice::from_raw_parts_mut(pr_out, batch) };
    let pc = unsafe { slice::from_raw_parts_mut(pc_out, batch) };
    let pnd = unsafe { slice::from_raw_parts_mut(pnd_out, batch) };

    net.infer_batch_actor_seq(obs, &mask_bool, batch, lp);
    net.infer_batch_critic_seq(obs, batch, v, pr, pc, pnd);
    0
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn v4_eval_cpu(
    pukey_path: *const c_char,
    seed_start: u64,
    episodes: usize,
    use_search: u8,
    max_decisions: u32,
    out_stats: *mut f64, // [clear_rate, mean_round, zero_death_rate, decisions, native_steps, elapsed_s]
) -> i32 {
    let Ok(path_str) = unsafe { CStr::from_ptr(pukey_path) }.to_str() else {
        return -1;
    };
    let Ok(net) = CpuNet::load_pukey(Path::new(path_str)) else {
        return -2;
    };
    let Ok(data) = GameData::load_embedded() else {
        return -3;
    };
    let search = use_search != 0;
    let t0 = Instant::now();

    let (clears, zds, rounds, decs, nats) = if !search {
        let n_threads = rayon::current_num_threads().max(1);
        let chunk_sz = ((episodes + n_threads - 1) / n_threads).clamp(1, 32);
        let n_chunks = (episodes + chunk_sz - 1) / chunk_sz;

        let chunk_res: Vec<(u64, u64, u64, u64, u64)> = (0..n_chunks)
            .into_par_iter()
            .map(|c| {
                let start_ep = c * chunk_sz;
                let count = (episodes - start_ep).min(chunk_sz);
                let mut envs: Vec<ChallengeState> = (0..count)
                    .map(|j| ChallengeState::new(&data, seed_start.wrapping_add((start_ep + j) as u64)))
                    .collect();
                let mut done = vec![false; count];
                let mut cleared = vec![false; count];
                let mut final_round = vec![1usize; count];
                let mut ep_decs = vec![0u64; count];
                let mut active = Vec::with_capacity(count);
                let mut obs_buf = vec![0.0f32; count * OBS_DIM];
                let mut mask_buf = vec![false; count * NUM_ACTIONS];
                let mut lp_buf = vec![0.0f32; count * NUM_ACTIONS];
                let mut m = [false; NUM_ACTIONS];
                let mut total_decs = 0u64;
                let mut total_nat = 0u64;

                loop {
                    active.clear();
                    for i in 0..count {
                        if done[i] {
                            continue;
                        }
                        let st = &mut envs[i];
                        loop {
                            if st.is_terminal() {
                                done[i] = true;
                                cleared[i] = st.rounds_cleared() >= 99;
                                final_round[i] = st.round;
                                break;
                            }
                            st.legal_action_mask(&data, &mut m);
                            let (cnt, only_act) = first_or_only_legal(&m);
                            if cnt == 1 {
                                let res = st.step(&data, only_act);
                                total_nat += 1;
                                final_round[i] = res.round_reached;
                                if res.done {
                                    done[i] = true;
                                    cleared[i] = res.cleared;
                                    break;
                                }
                            } else {
                                if max_decisions > 0 && ep_decs[i] >= max_decisions as u64 {
                                    done[i] = true;
                                    break;
                                }
                                let slot = active.len();
                                active.push(i);
                                st.write_obs(&data, &mut obs_buf[slot * OBS_DIM..(slot + 1) * OBS_DIM]);
                                mask_buf[slot * NUM_ACTIONS..(slot + 1) * NUM_ACTIONS]
                                    .copy_from_slice(&m);
                                break;
                            }
                        }
                    }
                    let k = active.len();
                    if k == 0 {
                        break;
                    }
                    net.infer_batch_actor_seq(
                        &obs_buf[..k * OBS_DIM],
                        &mask_buf[..k * NUM_ACTIONS],
                        k,
                        &mut lp_buf[..k * NUM_ACTIONS],
                    );
                    total_decs += k as u64;
                    for slot in 0..k {
                        let i = active[slot];
                        ep_decs[i] += 1;
                        let act = select_greedy_action_canonical(&envs[i],
                            &lp_buf[slot * NUM_ACTIONS..(slot + 1) * NUM_ACTIONS],
                            &mask_buf[slot * NUM_ACTIONS..(slot + 1) * NUM_ACTIONS],
                        );
                        let res = envs[i].step(&data, act);
                        total_nat += 1;
                        final_round[i] = res.round_reached;
                        if res.done {
                            done[i] = true;
                            cleared[i] = res.cleared;
                        }
                    }
                }
                let c_clr = cleared.iter().filter(|x| **x).count() as u64;
                let c_zd = cleared
                    .iter()
                    .zip(envs.iter())
                    .filter(|(x, e)| **x && e.total_busts == 0)
                    .count() as u64;
                let c_rnd: u64 = final_round.iter().map(|r| *r as u64).sum();
                (c_clr, c_zd, c_rnd, total_decs, total_nat)
            })
            .collect();

        (
            chunk_res.iter().map(|r| r.0 as f64).sum::<f64>(),
            chunk_res.iter().map(|r| r.1 as f64).sum::<f64>(),
            chunk_res.iter().map(|r| r.2 as f64).sum::<f64>(),
            chunk_res.iter().map(|r| r.3 as f64).sum::<f64>(),
            chunk_res.iter().map(|r| r.4 as f64).sum::<f64>(),
        )
    } else {
        let results: Vec<(bool, bool, usize, u64, u64)> = (0..episodes)
            .into_par_iter()
            .map(|i| {
                let mut st = ChallengeState::new(&data, seed_start.wrapping_add(i as u64));
                let mut mask = [false; NUM_ACTIONS];
                let mut cache = LeafCache::new();
                let mut decisions = 0u64;
                let mut native = 0u64;
                let mut cleared = false;
                let mut final_round = 1usize;

                while !st.is_terminal() {
                    st.legal_action_mask(&data, &mut mask);
                    let (cnt, only_act) = first_or_only_legal(&mask);
                    let act = if cnt == 1 {
                        only_act
                    } else {
                        decisions += 1;
                        if max_decisions > 0 && decisions > max_decisions as u64 {
                            break;
                        }
                        select_best_action_cached(&data, &net, &st, &mut cache)
                    };
                    let res = st.step(&data, act);
                    native += 1;
                    final_round = res.round_reached;
                    if res.done {
                        cleared = res.cleared;
                        break;
                    }
                }
                let zero_death = cleared && st.total_busts == 0;
                (cleared, zero_death, final_round, decisions, native)
            })
            .collect();

        (
            results.iter().filter(|r| r.0).count() as f64,
            results.iter().filter(|r| r.1).count() as f64,
            results.iter().map(|r| r.2 as f64).sum::<f64>(),
            results.iter().map(|r| r.3 as f64).sum::<f64>(),
            results.iter().map(|r| r.4 as f64).sum::<f64>(),
        )
    };

    let elapsed = t0.elapsed().as_secs_f64();
    let denom = (episodes.max(1)) as f64;

    let out = unsafe { slice::from_raw_parts_mut(out_stats, 6) };
    out[0] = clears / denom;
    out[1] = rounds / denom;
    out[2] = zds / denom;
    out[3] = decs;
    out[4] = nats;
    out[5] = elapsed;
    0
}

struct EvalSlot {
    env: ChallengeState,
    done: bool,
    cleared: bool,
    final_round: usize,
    final_lp: i32,
    reason: i32,
    ep_decs: i32,
    ep_turns: i32,
    pending_act: i64,
    has_obs: bool,
    obs: [f32; OBS_DIM],
    mask: [u8; NUM_ACTIONS],
    step_decs: u64,
    step_nats: u64,
}

/// Lockstep non-resetting evaluation pool with 20-thread rayon stepping for fast GPU-batched evaluation.
pub struct EvalPool {
    data: GameData,
    cool_act: usize,
    slots: Vec<EvalSlot>,
    active_ids: Vec<usize>,
    decisions: u64,
    native_steps: u64,
}

impl EvalPool {
    fn advance_and_pack(&mut self, obs_out: &mut [f32], mask_out: &mut [u8]) -> usize {
        let data = &self.data;
        let cool_act = self.cool_act;
        self.slots.par_iter_mut().for_each(|s| {
            s.step_decs = 0;
            s.step_nats = 0;
            if s.done {
                s.has_obs = false;
                s.pending_act = -1;
                return;
            }
            if s.pending_act >= 0 {
                let mut m = [false; NUM_ACTIONS];
                s.env.legal_action_mask(data, &mut m);
                let action = pukey_engine::canonical_member(&s.env, s.pending_act as usize, &m);
                s.pending_act = -1;
                let wt = s.env.turn_in_round as i32;
                let was_cool = action == cool_act && s.env.cool_off_would_self_destruct(data);
                let res = s.env.step(data, action);
                s.step_nats += 1;
                s.step_decs += 1;
                s.ep_decs += 1;
                s.final_round = res.round_reached;
                if res.round_cleared {
                    s.ep_turns += wt;
                }
                if res.done {
                    s.done = true;
                    s.cleared = res.cleared;
                    s.final_lp = s.env.lp;
                    s.reason = if res.cleared {
                        0
                    } else if was_cool {
                        3
                    } else if s.env.ended_by_trip {
                        2
                    } else {
                        1
                    };
                    s.has_obs = false;
                    return;
                }
            }
            let mut m = [false; NUM_ACTIONS];
            loop {
                if s.env.is_terminal() {
                    s.done = true;
                    s.cleared = s.env.rounds_cleared() >= 99;
                    s.final_round = s.env.round;
                    s.final_lp = s.env.lp;
                    if s.cleared {
                        s.reason = 0;
                    }
                    s.has_obs = false;
                    break;
                }
                s.env.legal_action_mask(data, &mut m);
                let (cnt, only_act) = first_or_only_legal(&m);
                if cnt == 1 {
                    let wt = s.env.turn_in_round as i32;
                    let was_cool = only_act == cool_act && s.env.cool_off_would_self_destruct(data);
                    let res = s.env.step(data, only_act);
                    s.step_nats += 1;
                    s.final_round = res.round_reached;
                    if res.round_cleared {
                        s.ep_turns += wt;
                    }
                    if res.done {
                        s.done = true;
                        s.cleared = res.cleared;
                        s.final_lp = s.env.lp;
                        s.reason = if res.cleared {
                            0
                        } else if was_cool {
                            3
                        } else if s.env.ended_by_trip {
                            2
                        } else {
                            1
                        };
                        s.has_obs = false;
                        break;
                    }
                } else {
                    s.env.write_obs(data, &mut s.obs);
                    for k in 0..NUM_ACTIONS {
                        s.mask[k] = u8::from(m[k]);
                    }
                    s.has_obs = true;
                    break;
                }
            }
        });
        self.active_ids.clear();
        for (i, s) in self.slots.iter().enumerate() {
            self.decisions += s.step_decs;
            self.native_steps += s.step_nats;
            if s.has_obs {
                let sl = self.active_ids.len();
                self.active_ids.push(i);
                obs_out[sl * OBS_DIM..(sl + 1) * OBS_DIM].copy_from_slice(&s.obs);
                mask_out[sl * NUM_ACTIONS..(sl + 1) * NUM_ACTIONS].copy_from_slice(&s.mask);
            }
        }
        self.active_ids.len()
    }
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn v4_eval_pool_new(
    episodes: usize,
    seed_start: u64,
    obs_out: *mut f32,
    mask_out: *mut u8,
    active_out: *mut usize,
) -> *mut EvalPool {
    let data = GameData::load_embedded().expect("embedded GameData");
    let cool_act = pukey_sim::Action::UseCoolOff.to_index();
    let slots: Vec<EvalSlot> = (0..episodes)
        .into_par_iter()
        .map(|i| EvalSlot {
            env: ChallengeState::new(&data, seed_start.wrapping_add(i as u64)),
            done: false,
            cleared: false,
            final_round: 1,
            final_lp: 0,
            reason: 1,
            ep_decs: 0,
            ep_turns: 0,
            pending_act: -1,
            has_obs: false,
            obs: [0.0; OBS_DIM],
            mask: [0; NUM_ACTIONS],
            step_decs: 0,
            step_nats: 0,
        })
        .collect();
    let mut pool = Box::new(EvalPool {
        data,
        cool_act,
        slots,
        active_ids: Vec::with_capacity(episodes),
        decisions: 0,
        native_steps: 0,
    });
    let obs = unsafe { slice::from_raw_parts_mut(obs_out, episodes * OBS_DIM) };
    let mask = unsafe { slice::from_raw_parts_mut(mask_out, episodes * NUM_ACTIONS) };
    let n_act = pool.advance_and_pack(obs, mask);
    unsafe { *active_out = n_act };
    Box::into_raw(pool)
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn v4_eval_pool_step(
    pool: *mut EvalPool,
    actions: *const i64,
    obs_out: *mut f32,
    mask_out: *mut u8,
) -> usize {
    let pool = unsafe { &mut *pool };
    let k = pool.active_ids.len();
    let acts = unsafe { slice::from_raw_parts(actions, k) };
    for slot in 0..k {
        let i = pool.active_ids[slot];
        pool.slots[i].pending_act = acts[slot];
    }
    let n = pool.slots.len();
    let obs = unsafe { slice::from_raw_parts_mut(obs_out, n * OBS_DIM) };
    let mask = unsafe { slice::from_raw_parts_mut(mask_out, n * NUM_ACTIONS) };
    pool.advance_and_pack(obs, mask)
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn v4_eval_pool_rows(pool: *const EvalPool, out_rows: *mut i32) {
    let pool = unsafe { &*pool };
    let n = pool.slots.len();
    let out = unsafe { slice::from_raw_parts_mut(out_rows, n * 8) };
    for (i, s) in pool.slots.iter().enumerate() {
        let r = [
            i32::from(s.cleared),
            i32::from(s.cleared && s.env.total_busts == 0),
            s.final_round as i32,
            s.final_lp,
            s.env.total_busts as i32,
            s.reason,
            s.ep_decs,
            s.ep_turns,
        ];
        out[i * 8..(i + 1) * 8].copy_from_slice(&r);
    }
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn v4_eval_pool_stats(pool: *const EvalPool, out_stats: *mut f64) {
    let pool = unsafe { &*pool };
    let n = pool.slots.len().max(1) as f64;
    let clears = pool.slots.iter().filter(|s| s.cleared).count() as f64;
    let zds = pool.slots.iter().filter(|s| s.cleared && s.env.total_busts == 0).count() as f64;
    let mean_r: f64 = pool.slots.iter().map(|s| s.final_round as f64).sum::<f64>() / n;
    let mean_lp: f64 = pool.slots.iter().map(|s| s.final_lp as f64).sum::<f64>() / n;
    let out = unsafe { slice::from_raw_parts_mut(out_stats, 6) };
    out[0] = clears / n;
    out[1] = mean_r;
    out[2] = zds / n;
    out[3] = pool.decisions as f64;
    out[4] = pool.native_steps as f64;
    out[5] = mean_lp;
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn v4_eval_pool_free(pool: *mut EvalPool) {
    if !pool.is_null() {
        drop(unsafe { Box::from_raw(pool) });
    }
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn v4_load(path:*const c_char)->*mut CpuNet {
    let name=unsafe{CStr::from_ptr(path)}.to_string_lossy();
    match CpuNet::load_pukey(Path::new(name.as_ref())) {
        Ok(net)=>Box::into_raw(Box::new(net)),
        Err(err)=>{eprintln!("{err}");std::ptr::null_mut()}
    }
}
#[unsafe(no_mangle)]
pub unsafe extern "C" fn v4_drop(net:*mut CpuNet) {
    if !net.is_null() {drop(unsafe{Box::from_raw(net)});}
}
#[unsafe(no_mangle)]
pub unsafe extern "C" fn v4_save(net:*const CpuNet,path:*const c_char)->i32 {
    let name=unsafe{CStr::from_ptr(path)}.to_string_lossy();
    if unsafe{&*net}.save_pukey(Path::new(name.as_ref())).is_ok(){0}else{-1}
}
#[unsafe(no_mangle)]
pub unsafe extern "C" fn v4_batch(net:*const CpuNet,n:usize,obs:*const f32,mask:*const bool,lp:*mut f32,rows:*mut [f32;6]){
    let net=unsafe{&*net};
    let x=unsafe{slice::from_raw_parts(obs,n*OBS_DIM)};
    let y=unsafe{slice::from_raw_parts_mut(rows,n)};
    let tile=n.div_ceil(rayon::current_num_threads()).clamp(8,32);
    if !lp.is_null(){
        let mask=unsafe{slice::from_raw_parts(mask,n*NUM_ACTIONS)};
        let lp=unsafe{slice::from_raw_parts_mut(lp,n*NUM_ACTIONS)};
        lp.par_chunks_mut(tile*NUM_ACTIONS).zip(x.par_chunks(tile*OBS_DIM)).zip(mask.par_chunks(tile*NUM_ACTIONS))
            .for_each(|((out,x),m)|net.infer_batch_actor_seq(x,m,out.len()/NUM_ACTIONS,out));
    }
    y.par_chunks_mut(tile).zip(x.par_chunks(tile*OBS_DIM)).for_each(|(out,x)|net.critic_rows(x,out));
}

/// Legal trajectories for cross-language verification, not an evaluation.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn v4_states(n:usize,obs:*mut f32,mask:*mut bool) {
    let data=GameData::load_embedded().unwrap();
    let x=unsafe{slice::from_raw_parts_mut(obs,n*OBS_DIM)};
    let m=unsafe{slice::from_raw_parts_mut(mask,n*NUM_ACTIONS)};
    let mut st=ChallengeState::new(&data,171);
    let mut rng=pukey_sim::Rng::new(777);
    for (row,legal) in x.chunks_mut(OBS_DIM).zip(m.chunks_mut(NUM_ACTIONS)){
        if st.is_terminal() {st=ChallengeState::new(&data,rng.next_u64());}
        st.write_obs(&data,row);
        let mut a=[false;NUM_ACTIONS];
        st.legal_action_mask(&data,&mut a);
        legal.copy_from_slice(&a);
        let choices:Vec<_>=(0..NUM_ACTIONS).filter(|&i|a[i]).collect();
        st.step(&data,choices[rng.gen_range(choices.len())]);
    }
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn v4_checksum(data:*const u8,n:usize)->u64 {
    pukey_engine::cpu_infer::fnv1a64(unsafe{slice::from_raw_parts(data,n)})
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn v4_from_bytes(data:*const u8,n:usize)->*mut CpuNet {
    match CpuNet::from_bytes(unsafe{slice::from_raw_parts(data,n)}) {
        Ok(net)=>Box::into_raw(Box::new(net)),
        Err(err)=>{eprintln!("{err}");std::ptr::null_mut()}
    }
}
