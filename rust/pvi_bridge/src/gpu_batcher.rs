//! Lockstep-free Dynamic Micro-Batcher for GPU-accelerated Search Leaf Evaluation.
//! Implements KataGo-style Inverted Python-GPU-Pump:
//!   - `N` Rust worker threads expand Expectimax search trees in parallel on all CPU cores.
//!   - Critic leaf batches (`len >= min_gpu_batch`) are queued into a shared `GpuBatcher`
//!     and coalesced into 512..=4096-leaf batches evaluated in one pass on Intel Arc B580 XPU.
//!   - Small batches (`len < min_gpu_batch`) and single-row Actor calls run locally on CPU TLS
//!     for zero queue latency.
//!   - Python main thread drives `poll` -> B580 forward -> `complete` cleanly with zero GIL traps.

use std::cell::RefCell;
use std::collections::VecDeque;
use std::sync::{Arc, Condvar, Mutex};
use std::time::Duration;

use pukey_engine::cpu_infer::CpuNet;
use pukey_engine::search::SearchBackend;
use pukey_sim::{NUM_ACTIONS, OBS_DIM};

thread_local! {
    static TLS_DONE: Arc<(Mutex<bool>, Condvar)> = Arc::new((Mutex::new(false), Condvar::new()));
    static TLS_CRITIC_ROWS: RefCell<Vec<[f32; 6]>> = const { RefCell::new(Vec::new()) };
}

#[inline]
fn take_tls_done() -> Arc<(Mutex<bool>, Condvar)> {
    TLS_DONE.with(|d| {
        *d.0.lock().unwrap() = false;
        Arc::clone(d)
    })
}

struct PendingReq {
    obs_ptr: usize,
    rows_ptr: usize,
    len: usize,
    done: Arc<(Mutex<bool>, Condvar)>,
}

struct InFlightSlice {
    rows_ptr: usize,
    len: usize,
    done: Arc<(Mutex<bool>, Condvar)>,
}

struct QueueState {
    queue: VecDeque<PendingReq>,
    queued_leaves: usize,
    in_flight: Vec<InFlightSlice>,
    active_workers: usize,
    waiting_workers: usize,
    finished: bool,
    aborted: bool,
    // Stats
    total_gpu_batches: u64,
    total_gpu_leaves: u64,
}

pub struct GpuBatcher {
    state: Mutex<QueueState>,
    cv_gpu: Condvar,
    target_batch: usize,
    max_batch: usize,
    min_gpu_batch: usize,
}

impl GpuBatcher {
    pub fn new(n_workers: usize, target_batch: usize, max_batch: usize, min_gpu_batch: usize) -> Arc<Self> {
        Arc::new(Self {
            state: Mutex::new(QueueState {
                queue: VecDeque::with_capacity(n_workers * 2),
                queued_leaves: 0,
                in_flight: Vec::with_capacity(n_workers * 2),
                active_workers: n_workers,
                waiting_workers: 0,
                finished: false,
                aborted: false,
                total_gpu_batches: 0,
                total_gpu_leaves: 0,
            }),
            cv_gpu: Condvar::new(),
            target_batch: target_batch.max(1),
            max_batch: max_batch.max(target_batch.max(1)),
            min_gpu_batch,
        })
    }

    pub fn worker_done(&self) {
        let mut st = self.state.lock().unwrap();
        st.active_workers = st.active_workers.saturating_sub(1);
        if st.waiting_workers >= st.active_workers && st.queued_leaves > 0 {
            self.cv_gpu.notify_one();
        }
        if st.active_workers == 0 {
            self.cv_gpu.notify_one();
        }
    }

    pub fn mark_finished(&self) {
        let mut st = self.state.lock().unwrap();
        st.finished = true;
        self.cv_gpu.notify_all();
    }

    pub fn abort(&self) {
        let mut st = self.state.lock().unwrap();
        st.aborted = true;
        st.finished = true;
        for req in st.queue.drain(..) {
            let (m, cv) = &*req.done;
            *m.lock().unwrap() = true;
            cv.notify_one();
        }
        for sl in st.in_flight.drain(..) {
            let (m, cv) = &*sl.done;
            *m.lock().unwrap() = true;
            cv.notify_one();
        }
        st.queued_leaves = 0;
        self.cv_gpu.notify_all();
    }

    /// Worker submits a leaf batch slice; chunks automatically if `rows.len() > max_batch`.
    pub fn eval_rows(&self, obs: &[f32], rows: &mut [[f32; 6]]) -> bool {
        let total = rows.len();
        if total == 0 {
            return true;
        }
        let mut off = 0usize;
        while off < total {
            let chunk = (total - off).min(self.max_batch);
            let done = take_tls_done();
            let req = PendingReq {
                obs_ptr: obs[off * OBS_DIM..].as_ptr() as usize,
                rows_ptr: rows[off..].as_mut_ptr() as usize,
                len: chunk,
                done: Arc::clone(&done),
            };
            {
                let mut st = self.state.lock().unwrap();
                if st.aborted {
                    return false;
                }
                st.queued_leaves += chunk;
                st.waiting_workers += 1;
                st.queue.push_back(req);
                if st.queued_leaves >= self.target_batch || st.waiting_workers >= st.active_workers {
                    self.cv_gpu.notify_one();
                }
            }
            let (m, cv) = &*done;
            let mut g = m.lock().unwrap();
            while !*g {
                g = cv.wait(g).unwrap();
            }
            if self.state.lock().unwrap().aborted {
                return false;
            }
            off += chunk;
        }
        true
    }

    /// Python GPU server polls for a coalesced batch. Returns 0 when finished and queue is empty.
    pub fn poll_batch(&self, obs_out: &mut [f32], timeout_us: u64) -> usize {
        let max_cap = (obs_out.len() / OBS_DIM).min(self.max_batch);
        let mut st = self.state.lock().unwrap();
        let timeout = Duration::from_micros(timeout_us.max(50));
        loop {
            if st.aborted {
                return 0;
            }
            if st.queued_leaves >= self.target_batch
                || (st.queued_leaves > 0 && st.waiting_workers >= st.active_workers)
                || (st.queued_leaves > 0 && st.finished)
            {
                break;
            }
            if st.finished && st.queued_leaves == 0 {
                return 0;
            }
            let (guard, res) = self.cv_gpu.wait_timeout(st, timeout).unwrap();
            st = guard;
            if res.timed_out() && st.queued_leaves > 0 {
                break;
            }
        }
        st.in_flight.clear();
        let mut taken = 0usize;
        while let Some(front) = st.queue.front() {
            if taken > 0 && taken + front.len > max_cap {
                break;
            }
            let req = st.queue.pop_front().unwrap();
            st.queued_leaves = st.queued_leaves.saturating_sub(req.len);
            let src = unsafe { std::slice::from_raw_parts(req.obs_ptr as *const f32, req.len * OBS_DIM) };
            obs_out[taken * OBS_DIM..(taken + req.len) * OBS_DIM].copy_from_slice(src);
            taken += req.len;
            st.in_flight.push(InFlightSlice {
                rows_ptr: req.rows_ptr,
                len: req.len,
                done: req.done,
            });
            if taken >= max_cap {
                break;
            }
        }
        if taken > 0 {
            st.total_gpu_batches += 1;
            st.total_gpu_leaves += taken as u64;
        }
        taken
    }

    /// Python GPU server delivers computed `[n, 6]` rows and wakes waiting workers.
    pub fn complete_batch(&self, rows_in: &[[f32; 6]]) {
        let slices: Vec<InFlightSlice> = {
            let mut st = self.state.lock().unwrap();
            let drained: Vec<InFlightSlice> = st.in_flight.drain(..).collect();
            st.waiting_workers = st.waiting_workers.saturating_sub(drained.len());
            drained
        };
        let mut off = 0usize;
        for sl in slices {
            let dst = unsafe { std::slice::from_raw_parts_mut(sl.rows_ptr as *mut [f32; 6], sl.len) };
            dst.copy_from_slice(&rows_in[off..off + sl.len]);
            off += sl.len;
            let (m, cv) = &*sl.done;
            *m.lock().unwrap() = true;
            cv.notify_one();
        }
    }

    #[allow(dead_code)]
    pub fn stats(&self) -> (u64, u64) {
        let st = self.state.lock().unwrap();
        (st.total_gpu_batches, st.total_gpu_leaves)
    }
}

pub struct WorkerExitGuard<'a> {
    batcher: &'a GpuBatcher,
}

impl<'a> WorkerExitGuard<'a> {
    pub fn new(batcher: &'a GpuBatcher) -> Self {
        Self { batcher }
    }
}

impl Drop for WorkerExitGuard<'_> {
    fn drop(&mut self) {
        self.batcher.worker_done();
    }
}

#[derive(Copy, Clone)]
pub struct GpuSearchBackend<'a> {
    pub cpu: &'a CpuNet,
    pub batcher: &'a GpuBatcher,
}

impl SearchBackend for GpuSearchBackend<'_> {
    #[inline]
    fn has_twin(self) -> bool {
        self.cpu.has_twin()
    }

    #[inline]
    fn v4_rows(self, obs: &[f32], rows: &mut [[f32; 6]]) {
        if rows.len() < self.batcher.min_gpu_batch {
            self.cpu.critic_rows(obs, rows);
            return;
        }
        if !self.batcher.eval_rows(obs, rows) {
            self.cpu.critic_rows(obs, rows);
        }
    }

    #[inline]
    fn infer_actor_one_tls(self, obs: &[f32], mask: &[bool], out_lp: &mut [f32]) {
        self.cpu.infer_actor_one_tls(obs, mask, out_lp);
    }

    #[inline]
    fn infer_batch_actor_seq(
        self,
        obs_flat: &[f32],
        mask_flat: &[bool],
        batch: usize,
        out_lp: &mut [f32],
    ) {
        self.cpu.infer_batch_actor_seq(obs_flat, mask_flat, batch, out_lp);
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
        if batch < self.batcher.min_gpu_batch {
            self.cpu.infer_batch_critic_seq(obs_flat, batch, out_v, out_pr, out_pc, out_pnd);
            return;
        }
        let ok = TLS_CRITIC_ROWS.with(|cell| {
            let mut tmp = cell.borrow_mut();
            tmp.resize(batch, [0.0f32; 6]);
            if !self.batcher.eval_rows(&obs_flat[..batch * OBS_DIM], &mut tmp[..batch]) {
                return false;
            }
            for i in 0..batch {
                out_v[i] = tmp[i][0];
                out_pr[i] = tmp[i][1];
                out_pc[i] = tmp[i][2];
                out_pnd[i] = tmp[i][3];
            }
            true
        });
        if !ok {
            self.cpu.infer_batch_critic_seq(obs_flat, batch, out_v, out_pr, out_pc, out_pnd);
        }
    }
}

/// Polymorphic batched Actor inference backend for CPU MKL or B580 XPU dynamic micro-batching.
pub trait ActorBackend: Copy + Sync {
    fn infer_batch_actor(self, obs_flat: &[f32], mask_flat: &[bool], batch: usize, out_lp: &mut [f32]);
}

impl ActorBackend for &CpuNet {
    #[inline]
    fn infer_batch_actor(self, obs_flat: &[f32], mask_flat: &[bool], batch: usize, out_lp: &mut [f32]) {
        self.infer_batch_actor_seq(obs_flat, mask_flat, batch, out_lp);
    }
}

struct ActorPendingReq {
    obs_ptr: usize,
    mask_ptr: usize,
    lp_ptr: usize,
    len: usize,
    done: Arc<(Mutex<bool>, Condvar)>,
}

struct ActorInFlightSlice {
    lp_ptr: usize,
    len: usize,
    done: Arc<(Mutex<bool>, Condvar)>,
}

struct ActorQueueState {
    queue: VecDeque<ActorPendingReq>,
    queued_items: usize,
    in_flight: Vec<ActorInFlightSlice>,
    active_workers: usize,
    waiting_workers: usize,
    finished: bool,
    aborted: bool,
    total_gpu_batches: u64,
    total_gpu_items: u64,
}

pub struct ActorGpuBatcher {
    state: Mutex<ActorQueueState>,
    cv_gpu: Condvar,
    target_batch: usize,
    max_batch: usize,
    pub min_gpu_batch: usize,
}

impl ActorGpuBatcher {
    pub fn new(n_workers: usize, target_batch: usize, max_batch: usize, min_gpu_batch: usize) -> Arc<Self> {
        Arc::new(Self {
            state: Mutex::new(ActorQueueState {
                queue: VecDeque::with_capacity(n_workers * 2),
                queued_items: 0,
                in_flight: Vec::with_capacity(n_workers * 2),
                active_workers: n_workers,
                waiting_workers: 0,
                finished: false,
                aborted: false,
                total_gpu_batches: 0,
                total_gpu_items: 0,
            }),
            cv_gpu: Condvar::new(),
            target_batch: target_batch.max(1),
            max_batch: max_batch.max(target_batch.max(1)),
            min_gpu_batch,
        })
    }

    pub fn begin_phase(&self, n_workers: usize) {
        let mut st = self.state.lock().unwrap();
        st.active_workers = n_workers;
        st.waiting_workers = 0;
    }

    pub fn worker_done(&self) {
        let mut st = self.state.lock().unwrap();
        st.active_workers = st.active_workers.saturating_sub(1);
        if st.waiting_workers >= st.active_workers && st.queued_items > 0 {
            self.cv_gpu.notify_one();
        }
        if st.active_workers == 0 {
            self.cv_gpu.notify_one();
        }
    }

    pub fn mark_finished(&self) {
        let mut st = self.state.lock().unwrap();
        st.finished = true;
        self.cv_gpu.notify_all();
    }

    pub fn abort(&self) {
        let mut st = self.state.lock().unwrap();
        st.aborted = true;
        st.finished = true;
        for req in st.queue.drain(..) {
            let (m, cv) = &*req.done;
            *m.lock().unwrap() = true;
            cv.notify_one();
        }
        for sl in st.in_flight.drain(..) {
            let (m, cv) = &*sl.done;
            *m.lock().unwrap() = true;
            cv.notify_one();
        }
        st.queued_items = 0;
        self.cv_gpu.notify_all();
    }

    pub fn eval_actor(&self, obs: &[f32], mask: &[bool], lp: &mut [f32], batch: usize) -> bool {
        if batch == 0 {
            return true;
        }
        let mut off = 0usize;
        while off < batch {
            let chunk = (batch - off).min(self.max_batch);
            let done = take_tls_done();
            let req = ActorPendingReq {
                obs_ptr: obs[off * OBS_DIM..].as_ptr() as usize,
                mask_ptr: mask[off * NUM_ACTIONS..].as_ptr() as usize,
                lp_ptr: lp[off * NUM_ACTIONS..].as_mut_ptr() as usize,
                len: chunk,
                done: Arc::clone(&done),
            };
            {
                let mut st = self.state.lock().unwrap();
                if st.aborted {
                    return false;
                }
                st.queued_items += chunk;
                st.waiting_workers += 1;
                st.queue.push_back(req);
                if st.queued_items >= self.target_batch || st.waiting_workers >= st.active_workers {
                    self.cv_gpu.notify_one();
                }
            }
            let (m, cv) = &*done;
            let mut g = m.lock().unwrap();
            while !*g {
                g = cv.wait(g).unwrap();
            }
            if self.state.lock().unwrap().aborted {
                return false;
            }
            off += chunk;
        }
        true
    }

    pub fn poll_batch(&self, obs_out: &mut [f32], mask_out: &mut [u8], timeout_us: u64) -> usize {
        let max_cap = (obs_out.len() / OBS_DIM)
            .min(mask_out.len() / NUM_ACTIONS)
            .min(self.max_batch);
        let mut st = self.state.lock().unwrap();
        let timeout = Duration::from_micros(timeout_us.max(50));
        loop {
            if st.aborted {
                return 0;
            }
            if st.queued_items >= self.target_batch
                || (st.queued_items > 0 && st.waiting_workers >= st.active_workers)
                || (st.queued_items > 0 && st.finished)
            {
                break;
            }
            if st.finished && st.queued_items == 0 {
                return 0;
            }
            let (guard, res) = self.cv_gpu.wait_timeout(st, timeout).unwrap();
            st = guard;
            if res.timed_out() && st.queued_items > 0 {
                break;
            }
        }
        st.in_flight.clear();
        let mut taken = 0usize;
        while let Some(front) = st.queue.front() {
            if taken > 0 && taken + front.len > max_cap {
                break;
            }
            let req = st.queue.pop_front().unwrap();
            st.queued_items = st.queued_items.saturating_sub(req.len);
            let src_o = unsafe { std::slice::from_raw_parts(req.obs_ptr as *const f32, req.len * OBS_DIM) };
            obs_out[taken * OBS_DIM..(taken + req.len) * OBS_DIM].copy_from_slice(src_o);
            let src_m = unsafe { std::slice::from_raw_parts(req.mask_ptr as *const bool, req.len * NUM_ACTIONS) };
            let dst_m = &mut mask_out[taken * NUM_ACTIONS..(taken + req.len) * NUM_ACTIONS];
            for (d, &s) in dst_m.iter_mut().zip(src_m.iter()) {
                *d = u8::from(s);
            }
            taken += req.len;
            st.in_flight.push(ActorInFlightSlice {
                lp_ptr: req.lp_ptr,
                len: req.len,
                done: req.done,
            });
            if taken >= max_cap {
                break;
            }
        }
        if taken > 0 {
            st.total_gpu_batches += 1;
            st.total_gpu_items += taken as u64;
        }
        taken
    }

    pub fn complete_batch(&self, lp_in: &[f32]) {
        let slices: Vec<ActorInFlightSlice> = {
            let mut st = self.state.lock().unwrap();
            let drained: Vec<ActorInFlightSlice> = st.in_flight.drain(..).collect();
            st.waiting_workers = st.waiting_workers.saturating_sub(drained.len());
            drained
        };
        let mut off = 0usize;
        for sl in slices {
            let n = sl.len * NUM_ACTIONS;
            let dst = unsafe { std::slice::from_raw_parts_mut(sl.lp_ptr as *mut f32, n) };
            dst.copy_from_slice(&lp_in[off..off + n]);
            off += n;
            let (m, cv) = &*sl.done;
            *m.lock().unwrap() = true;
            cv.notify_one();
        }
    }

    #[allow(dead_code)]
    pub fn stats(&self) -> (u64, u64) {
        let st = self.state.lock().unwrap();
        (st.total_gpu_batches, st.total_gpu_items)
    }
}

pub struct ActorWorkerExitGuard<'a> {
    batcher: &'a ActorGpuBatcher,
}

impl<'a> ActorWorkerExitGuard<'a> {
    pub fn new(batcher: &'a ActorGpuBatcher) -> Self {
        Self { batcher }
    }
}

impl Drop for ActorWorkerExitGuard<'_> {
    fn drop(&mut self) {
        self.batcher.worker_done();
    }
}

#[derive(Copy, Clone)]
pub struct GpuActorBackend<'a> {
    pub cpu: &'a CpuNet,
    pub batcher: &'a ActorGpuBatcher,
}

impl ActorBackend for GpuActorBackend<'_> {
    #[inline]
    fn infer_batch_actor(self, obs_flat: &[f32], mask_flat: &[bool], batch: usize, out_lp: &mut [f32]) {
        if batch < self.batcher.min_gpu_batch {
            self.cpu.infer_batch_actor_seq(obs_flat, mask_flat, batch, out_lp);
            return;
        }
        if !self.batcher.eval_actor(obs_flat, mask_flat, out_lp, batch) {
            self.cpu.infer_batch_actor_seq(obs_flat, mask_flat, batch, out_lp);
        }
    }
}

/// THEORY19-T2: Lockstep-free Dynamic Micro-Batcher for Heterogeneous K-Critic Ensemble Leaf Evaluation.
/// Each leaf returns `k_models` consecutive `[f32; 6]` rows (`[leaf_idx * k_models + model_idx]`).
pub struct EnsembleGpuBatcher {
    state: Mutex<QueueState>,
    cv_gpu: Condvar,
    target_batch: usize,
    max_batch: usize,
    k_models: usize,
}

impl EnsembleGpuBatcher {
    pub fn new(n_workers: usize, target_batch: usize, max_batch: usize, k_models: usize) -> Arc<Self> {
        Arc::new(Self {
            state: Mutex::new(QueueState {
                queue: VecDeque::with_capacity(n_workers * 2),
                queued_leaves: 0,
                in_flight: Vec::with_capacity(n_workers * 2),
                active_workers: n_workers,
                waiting_workers: 0,
                finished: false,
                aborted: false,
                total_gpu_batches: 0,
                total_gpu_leaves: 0,
            }),
            cv_gpu: Condvar::new(),
            target_batch: target_batch.max(1),
            max_batch: max_batch.max(target_batch.max(1)),
            k_models: k_models.max(2),
        })
    }

    pub fn worker_done(&self) {
        let mut st = self.state.lock().unwrap();
        st.active_workers = st.active_workers.saturating_sub(1);
        if (st.waiting_workers >= st.active_workers && st.queued_leaves > 0) || st.active_workers == 0 {
            self.cv_gpu.notify_one();
        }
    }

    pub fn mark_finished(&self) {
        let mut st = self.state.lock().unwrap();
        st.finished = true;
        self.cv_gpu.notify_all();
    }

    pub fn abort(&self) {
        let mut st = self.state.lock().unwrap();
        st.aborted = true;
        st.finished = true;
        for req in st.queue.drain(..) {
            let (m, cv) = &*req.done;
            *m.lock().unwrap() = true;
            cv.notify_one();
        }
        for sl in st.in_flight.drain(..) {
            let (m, cv) = &*sl.done;
            *m.lock().unwrap() = true;
            cv.notify_one();
        }
        st.queued_leaves = 0;
        self.cv_gpu.notify_all();
    }

    /// Submit `n_leaves` observations; receives `n_leaves * k_models` `[f32; 6]` rows.
    pub fn eval_ensemble(&self, obs: &[f32], rows: &mut [[f32; 6]], n_leaves: usize) -> bool {
        if n_leaves == 0 {
            return true;
        }
        let k = self.k_models;
        debug_assert_eq!(rows.len(), n_leaves * k);
        let mut off = 0usize;
        while off < n_leaves {
            let chunk = (n_leaves - off).min(self.max_batch);
            let done = take_tls_done();
            let req = PendingReq {
                obs_ptr: obs[off * OBS_DIM..].as_ptr() as usize,
                rows_ptr: rows[off * k..].as_mut_ptr() as usize,
                len: chunk,
                done: Arc::clone(&done),
            };
            {
                let mut st = self.state.lock().unwrap();
                if st.aborted {
                    return false;
                }
                st.queued_leaves += chunk;
                st.waiting_workers += 1;
                st.queue.push_back(req);
                if st.queued_leaves >= self.target_batch || st.waiting_workers >= st.active_workers {
                    self.cv_gpu.notify_one();
                }
            }
            let (m, cv) = &*done;
            let mut g = m.lock().unwrap();
            while !*g {
                g = cv.wait(g).unwrap();
            }
            if self.state.lock().unwrap().aborted {
                return false;
            }
            off += chunk;
        }
        true
    }

    pub fn poll_batch(&self, obs_out: &mut [f32], timeout_us: u64) -> usize {
        let max_cap = (obs_out.len() / OBS_DIM).min(self.max_batch);
        let mut st = self.state.lock().unwrap();
        let timeout = Duration::from_micros(timeout_us.max(50));
        loop {
            if st.aborted {
                return 0;
            }
            if st.queued_leaves >= self.target_batch
                || (st.queued_leaves > 0 && st.waiting_workers >= st.active_workers)
                || (st.queued_leaves > 0 && st.finished)
            {
                break;
            }
            if st.finished && st.queued_leaves == 0 {
                return 0;
            }
            let (guard, res) = self.cv_gpu.wait_timeout(st, timeout).unwrap();
            st = guard;
            if res.timed_out() && st.queued_leaves > 0 {
                break;
            }
        }
        st.in_flight.clear();
        let mut taken = 0usize;
        while let Some(front) = st.queue.front() {
            if taken > 0 && taken + front.len > max_cap {
                break;
            }
            let req = st.queue.pop_front().unwrap();
            st.queued_leaves = st.queued_leaves.saturating_sub(req.len);
            let src = unsafe { std::slice::from_raw_parts(req.obs_ptr as *const f32, req.len * OBS_DIM) };
            obs_out[taken * OBS_DIM..(taken + req.len) * OBS_DIM].copy_from_slice(src);
            taken += req.len;
            st.in_flight.push(InFlightSlice {
                rows_ptr: req.rows_ptr,
                len: req.len,
                done: req.done,
            });
            if taken >= max_cap {
                break;
            }
        }
        if taken > 0 {
            st.total_gpu_batches += 1;
            st.total_gpu_leaves += taken as u64;
        }
        taken
    }

    pub fn complete_batch(&self, rows_in: &[[f32; 6]]) {
        let k = self.k_models;
        let slices: Vec<InFlightSlice> = {
            let mut st = self.state.lock().unwrap();
            let drained: Vec<InFlightSlice> = st.in_flight.drain(..).collect();
            st.waiting_workers = st.waiting_workers.saturating_sub(drained.len());
            drained
        };
        let mut off = 0usize;
        for sl in slices {
            let n_rows = sl.len * k;
            let dst = unsafe { std::slice::from_raw_parts_mut(sl.rows_ptr as *mut [f32; 6], n_rows) };
            dst.copy_from_slice(&rows_in[off..off + n_rows]);
            off += n_rows;
            let (m, cv) = &*sl.done;
            *m.lock().unwrap() = true;
            cv.notify_one();
        }
    }

    pub fn stats(&self) -> (u64, u64) {
        let st = self.state.lock().unwrap();
        (st.total_gpu_batches, st.total_gpu_leaves)
    }

    pub fn k_models(&self) -> usize {
        self.k_models
    }
}

pub struct EnsembleWorkerExitGuard<'a> {
    batcher: &'a EnsembleGpuBatcher,
}

impl<'a> EnsembleWorkerExitGuard<'a> {
    pub fn new(batcher: &'a EnsembleGpuBatcher) -> Self {
        Self { batcher }
    }
}

impl Drop for EnsembleWorkerExitGuard<'_> {
    fn drop(&mut self) {
        self.batcher.worker_done();
    }
}

#[derive(Copy, Clone)]
pub struct EnsembleGpuSearchBackend<'a> {
    pub cpu: &'a CpuNet,
    pub batcher: &'a EnsembleGpuBatcher,
    /// When true (guaranteed in PVI training where slot 0 == live `net.critic`),
    /// route safe-band R15-R97 single-critic batches (`>= 8` leaves) to GPU slot 0
    /// instead of running the 512-wide Critic on CPU (~2x faster, bit-identical FP32).
    pub gpu_single_slot0: bool,
}

impl SearchBackend for EnsembleGpuSearchBackend<'_> {
    #[inline]
    fn has_twin(self) -> bool {
        self.cpu.has_twin()
    }

    #[inline]
    fn ensemble_k(self) -> usize {
        self.batcher.k_models
    }

    #[inline]
    fn eval_ensemble_rows(self, obs: &[f32], n: usize, k: usize, out_rows: &mut [[f32; 6]]) {
        debug_assert_eq!(k, self.batcher.k_models);
        if !self.batcher.eval_ensemble(obs, out_rows, n) {
            // Fallback on abort: replicate primary CPU critic across k slots.
            let mut base = vec![[0.0f32; 6]; n];
            self.cpu.critic_rows(obs, &mut base);
            for i in 0..n {
                for m in 0..k {
                    out_rows[i * k + m] = base[i];
                }
            }
        }
    }

    #[inline]
    fn v4_rows(self, obs: &[f32], rows: &mut [[f32; 6]]) {
        if self.gpu_single_slot0 && rows.len() >= 8 {
            let n = rows.len();
            let k = self.batcher.k_models;
            let mut tmp = vec![[0.0f32; 6]; n * k];
            if self.batcher.eval_ensemble(obs, &mut tmp, n) {
                for i in 0..n {
                    rows[i] = tmp[i * k];
                }
                return;
            }
        }
        self.cpu.critic_rows(obs, rows);
    }

    #[inline]
    fn infer_actor_one_tls(self, obs: &[f32], mask: &[bool], out_lp: &mut [f32]) {
        self.cpu.infer_actor_one_tls(obs, mask, out_lp);
    }

    #[inline]
    fn infer_batch_actor_seq(
        self,
        obs_flat: &[f32],
        mask_flat: &[bool],
        batch: usize,
        out_lp: &mut [f32],
    ) {
        self.cpu.infer_batch_actor_seq(obs_flat, mask_flat, batch, out_lp);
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
        self.cpu.infer_batch_critic_seq(obs_flat, batch, out_v, out_pr, out_pc, out_pnd);
    }
}
