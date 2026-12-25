use anyhow::{Result, bail};
use pukey_sim::data::SoulAppearOn;
use pukey_sim::{ChallengeState, GameData, MAX_SNAPSHOT_JSON_BYTES, NUM_ACTIONS, Phase, Rng};
use std::fs::{File, OpenOptions};
use std::io::{BufRead, BufReader, BufWriter, Read, Write};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};

/// Cap for the short-horizon recent crisis replay ring.
pub const RECENT_CRISIS_CAP: usize = 2048;
/// Cap per round-stratified milestone bucket (`4 * 512 = 2048` total).
pub const MILESTONE_BUCKET_CAP: usize = 512;
/// Number of round-stratified milestone buckets (`1..=9`, `10..=25`, `26..=55`, `56..=99`).
pub const NUM_MILESTONE_BUCKETS: usize = 4;
/// Cap for legal random-play exploration snapshots.
pub const EXPLORE_RANDOM_CAP: usize = 512;
/// Maximum JSONL file size accepted when loading a snapshot bank or cliff bench.
pub const MAX_BANK_JSONL_BYTES: u64 = 64 * 1024 * 1024;
/// Maximum number of entries written when persisting a snapshot bank JSONL.
pub const MAX_BANK_ENTRIES_SAVED: usize = 4608;
/// Default TTL (in updates / iterations) for short-horizon recent crisis snapshots.
pub const RECENT_CRISIS_TTL: usize = 20;
/// Minimum round required for a rewind snapshot to be harvested into the milestone bank.
pub const MIN_MILESTONE_REWIND_ROUND: usize = 5;
/// Maximum `age` accepted when reloading a snapshot bank JSONL, guaranteeing massive clock headroom.
pub const MAX_LOADED_SNAPSHOT_AGE: usize = 1_000_000;

const SNAPSHOT_RNG_MIX: u64 = 0xa5a5_5a5a_1122_3344;
const BASELINE_CRISIS_MIN_POOL: usize = 16;
const BASELINE_CRISIS_FRAC: f32 = 0.25;
const BASELINE_PREFIX_THRESHOLD: f32 = 0.55;
const BANK_LINE_OVERHEAD_BYTES: usize = 4096;
const EXPLORE_MIN_ROUND: usize = 5;
const EXPLORE_MAX_ROUND: usize = 80;
const EXPLORE_MAX_STEPS_PER_EPISODE: usize = 4096;

/// Snapshot replay scheduling mode.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum SnapshotMode {
    Baseline,
    #[default]
    V9,
}

/// Origin stratum for a stored snapshot entry.
#[derive(Debug, Clone, Copy, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
pub enum SnapshotSource {
    RecentCrisis,
    MilestoneRewind,
    MilestoneSurvival,
    ExploreRandom,
}

/// Non-terminal `ChallengeState` snapshot stored in `SnapshotBank`.
#[derive(Debug, Clone)]
pub struct SnapshotEntry {
    pub source: SnapshotSource,
    pub state: ChallengeState,
    pub round: usize,
    pub inserted_clock: usize,
}

/// Reset decision emitted by [`SnapshotBank::sample_reset`].
#[derive(Debug, Clone)]
#[allow(clippy::large_enum_variant)]
pub enum ResetPlan {
    Fresh,
    Prefix(usize),
    Snapshot(ChallengeState),
    TwinPair {
        base: ChallengeState,
        twin: ChallengeState,
        shared_seed: u64,
    },
}

/// Stratified 3-layer snapshot bank for PPO resets, counterfactual twins, and PVI distillation.
#[derive(Debug, Clone)]
pub struct SnapshotBank {
    pub hazard: Option<[f32;6]>,
    clock: usize,
    recent_crisis: Vec<SnapshotEntry>,
    recent_crisis_cursor: usize,
    milestone: [Vec<SnapshotEntry>; NUM_MILESTONE_BUCKETS],
    milestone_cursors: [usize; NUM_MILESTONE_BUCKETS],
    explore_random: Vec<SnapshotEntry>,
    explore_cursor: usize,
}

impl Default for SnapshotBank {
    fn default() -> Self {
        Self::new()
    }
}

/// Maps a Challenge round (`1..=99`) to one of 4 stratified milestone buckets.
#[inline]
pub const fn milestone_bucket(round: usize) -> usize {
    match round {
        0..=9 => 0,
        10..=25 => 1,
        26..=55 => 2,
        _ => 3,
    }
}

#[derive(Clone, Copy)]
enum PoolKind {
    Crisis,
    Milestone,
    Explore,
}

impl SnapshotBank {
    /// Creates an empty 3-layer snapshot bank.
    pub fn new() -> Self {
        Self {
            clock: 0,
            hazard: None,
            recent_crisis: Vec::new(),
            recent_crisis_cursor: 0,
            milestone: std::array::from_fn(|_| Vec::new()),
            milestone_cursors: [0; NUM_MILESTONE_BUCKETS],
            explore_random: Vec::new(),
            explore_cursor: 0,
        }
    }

    /// Inserts a short-horizon crisis snapshot into the recent ring, ignoring terminal or invalid rounds.
    pub fn push_crisis(&mut self, state: ChallengeState) {
        if !is_valid_non_terminal(&state) {
            return;
        }
        let round = state.round;
        let entry = SnapshotEntry {
            source: SnapshotSource::RecentCrisis,
            state,
            round,
            inserted_clock: self.clock,
        };
        push_ring(
            &mut self.recent_crisis,
            &mut self.recent_crisis_cursor,
            RECENT_CRISIS_CAP,
            entry,
        );
    }

    /// Inserts a long-lived milestone snapshot into its round-stratified bucket ring.
    pub fn push_milestone(&mut self, state: ChallengeState, source: SnapshotSource) {
        if !is_valid_non_terminal(&state)
            || !matches!(
                source,
                SnapshotSource::MilestoneRewind | SnapshotSource::MilestoneSurvival
            )
        {
            return;
        }
        let round = state.round;
        let bucket = milestone_bucket(round);
        let entry = SnapshotEntry {
            source,
            state,
            round,
            inserted_clock: self.clock,
        };
        push_ring(
            &mut self.milestone[bucket],
            &mut self.milestone_cursors[bucket],
            MILESTONE_BUCKET_CAP,
            entry,
        );
    }

    /// Inserts a random-shop exploration snapshot into the exploration ring.
    pub fn push_explore(&mut self, state: ChallengeState) {
        if !is_valid_non_terminal(&state) {
            return;
        }
        let round = state.round;
        let entry = SnapshotEntry {
            source: SnapshotSource::ExploreRandom,
            state,
            round,
            inserted_clock: self.clock,
        };
        push_ring(
            &mut self.explore_random,
            &mut self.explore_cursor,
            EXPLORE_RANDOM_CAP,
            entry,
        );
    }

    /// Advances the internal monotonic clock by 1 and evicts recent crisis entries older than `ttl`.
    pub fn advance_clock_and_expire(&mut self, ttl: usize) {
        self.clock = self.clock.saturating_add(1);
        if self
            .recent_crisis
            .iter()
            .any(|e| self.clock.saturating_sub(e.inserted_clock) > ttl)
        {
            // Restore chronological oldest-first order before `retain` shrinks below cap so
            // subsequent appends keep `cursor == 0` invariant intact.
            if self.recent_crisis_cursor > 0 && self.recent_crisis_cursor < self.recent_crisis.len()
            {
                self.recent_crisis.rotate_left(self.recent_crisis_cursor);
            }
            self.recent_crisis_cursor = 0;
            self.recent_crisis
                .retain(|e| self.clock.saturating_sub(e.inserted_clock) <= ttl);
        }
    }

    pub fn recent_crisis_len(&self) -> usize {
        self.recent_crisis.len()
    }

    pub fn milestone_len(&self) -> usize {
        self.milestone.iter().map(Vec::len).sum()
    }

    pub fn explore_random_len(&self) -> usize {
        self.explore_random.len()
    }

    pub fn total_len(&self) -> usize {
        self.recent_crisis_len() + self.milestone_len() + self.explore_random_len()
    }

    pub fn is_empty(&self) -> bool {
        self.total_len() == 0
    }

    /// Samples a reset plan according to `mode`, refreshing RNG seeds on any returned snapshot(s).
    pub fn sample_reset(
        &self,
        data: &GameData,
        mode: SnapshotMode,
        rng: &mut Rng,
        next_seed: u64,
        cliff_target: Option<usize>,
    ) -> ResetPlan {
        let refreshed_rng = Rng::new(next_seed ^ SNAPSHOT_RNG_MIX);
        let u = rng.next_f32();
        match mode {
            SnapshotMode::Baseline => {
                if self.recent_crisis.len() >= BASELINE_CRISIS_MIN_POOL && u < BASELINE_CRISIS_FRAC
                {
                    let mut snap = self.sample_crisis(rng);
                    snap.rng = refreshed_rng;
                    ResetPlan::Snapshot(snap)
                } else if let Some(target) = cliff_target
                    && u < BASELINE_PREFIX_THRESHOLD
                {
                    ResetPlan::Prefix(target)
                } else {
                    ResetPlan::Fresh
                }
            }
            SnapshotMode::V9 => {
                if u < 0.12 {
                    if !self.recent_crisis.is_empty() {
                        let mut snap = self.sample_crisis(rng);
                        snap.rng = refreshed_rng;
                        ResetPlan::Snapshot(snap)
                    } else {
                        ResetPlan::Fresh
                    }
                } else if u < 0.22 {
                    if let Some(mut snap) = self.sample_milestone(rng) {
                        snap.rng = refreshed_rng;
                        ResetPlan::Snapshot(snap)
                    } else {
                        ResetPlan::Fresh
                    }
                } else if u < 0.25 {
                    if !self.explore_random.is_empty() {
                        let mut snap = self.sample_explore(rng);
                        snap.rng = refreshed_rng;
                        ResetPlan::Snapshot(snap)
                    } else {
                        ResetPlan::Fresh
                    }
                } else if u < 0.30 {
                    if let Some(mut base) = self.sample_any_base(rng) {
                        if let Some(mut twin) = make_counterfactual_twin(data, &base, rng) {
                            base.rng = refreshed_rng;
                            twin.rng = refreshed_rng;
                            ResetPlan::TwinPair {
                                base,
                                twin,
                                shared_seed: next_seed,
                            }
                        } else {
                            base.rng = refreshed_rng;
                            ResetPlan::Snapshot(base)
                        }
                    } else {
                        ResetPlan::Fresh
                    }
                } else if u < 0.50 {
                    if let Some(target) = cliff_target {
                        ResetPlan::Prefix(target)
                    } else {
                        ResetPlan::Fresh
                    }
                } else {
                    ResetPlan::Fresh
                }
            }
        }
    }

    /// Samples up to `count` `(state, seed)` items across populated pools for PVI search/distillation.
    ///
    /// With probability `twin_frac` (when at least 2 slots remain), pairs `(base, s)` with a
    /// counterfactual `(twin, s)` sharing the exact same seed `s` and RNG state (CRN).
    pub fn sample_bank_states(
        &self,
        data: &GameData,
        count: usize,
        twin_frac: f32,
        rng: &mut Rng,
        seed_base: u64,
    ) -> Vec<(ChallengeState, u64)> {
        if count == 0 || self.is_empty() {
            return Vec::new();
        }
        let mut out = Vec::with_capacity(count);
        let mut seed_cursor = 0u64;
        while out.len() < count {
            let Some(mut base) = self.sample_any_base(rng) else {
                break;
            };
            let s = seed_base.wrapping_add(seed_cursor);
            seed_cursor = seed_cursor.wrapping_add(1);
            let shared_rng = Rng::new(s ^ SNAPSHOT_RNG_MIX);

            if out.len() + 2 <= count
                && rng.chance_f32(twin_frac)
                && let Some(mut twin) = make_counterfactual_twin(data, &base, rng)
            {
                base.rng = shared_rng;
                twin.rng = shared_rng;
                out.push((base, s));
                out.push((twin, s));
            } else {
                base.rng = shared_rng;
                out.push((base, s));
            }
        }
        out
    }

    /// Atomically persists the bank as compact JSONL (`{ source, round, age, state }` per line).
    pub fn save_jsonl(&self, path: &Path) -> Result<()> {
        #[derive(serde::Serialize)]
        struct BankRecordOut<'a> {
            source: SnapshotSource,
            round: usize,
            age: usize,
            state: &'a ChallengeState,
        }

        let max_line_bytes = MAX_SNAPSHOT_JSON_BYTES + BANK_LINE_OVERHEAD_BYTES;
        write_atomic_bounded_jsonl(path, |writer, line_buf, total_bytes| {
            let entries = iter_ring_oldest_first(&self.recent_crisis, self.recent_crisis_cursor)
                .chain(
                    self.milestone
                        .iter()
                        .zip(self.milestone_cursors.iter())
                        .flat_map(|(b, &c)| iter_ring_oldest_first(b, c)),
                )
                .chain(iter_ring_oldest_first(
                    &self.explore_random,
                    self.explore_cursor,
                ))
                .filter(|e| is_valid_non_terminal(&e.state))
                .take(MAX_BANK_ENTRIES_SAVED);
            for entry in entries {
                let rec = BankRecordOut {
                    source: entry.source,
                    round: entry.round,
                    age: self.clock.saturating_sub(entry.inserted_clock),
                    state: &entry.state,
                };
                write_bounded_json_line(writer, line_buf, total_bytes, max_line_bytes, &rec)?;
                if line_buf.len() > MAX_SNAPSHOT_JSON_BYTES {
                    let state_bytes = serde_json::to_vec(&entry.state)?;
                    if state_bytes.len() > MAX_SNAPSHOT_JSON_BYTES {
                        bail!(
                            "snapshot JSON exceeds maximum size ({} > {} bytes)",
                            state_bytes.len(),
                            MAX_SNAPSHOT_JSON_BYTES
                        );
                    }
                }
            }
            Ok(())
        })
    }

    /// Loads and validates a snapshot bank JSONL using a single file handle and strict size caps.
    pub fn load_jsonl(path: &Path, data: &GameData) -> Result<Self> {
        #[derive(serde::Deserialize)]
        struct BankRecordIn {
            source: SnapshotSource,
            round: usize,
            age: usize,
            state: serde_json::Value,
        }

        struct LoadedEntry {
            source: SnapshotSource,
            state: ChallengeState,
            age: usize,
        }

        let mut reader = open_bounded_jsonl_reader(path)?;
        let mut loaded = Vec::new();
        let mut line = Vec::new();
        let max_line_bytes = MAX_SNAPSHOT_JSON_BYTES + BANK_LINE_OVERHEAD_BYTES;
        while read_bounded_line(&mut reader, max_line_bytes, &mut line)? {
            if line.iter().all(u8::is_ascii_whitespace) {
                continue;
            }
            let rec: BankRecordIn = serde_json::from_slice(&line)?;
            if rec.age > MAX_LOADED_SNAPSHOT_AGE {
                bail!(
                    "snapshot bank JSONL record age {} exceeds maximum {}",
                    rec.age,
                    MAX_LOADED_SNAPSHOT_AGE
                );
            }
            let state_bytes = serde_json::to_vec(&rec.state)?;
            let state = ChallengeState::from_json_bounded(&state_bytes, data)?;
            if state.is_terminal() {
                bail!("snapshot bank JSONL cannot contain terminal state");
            }
            if rec.round != state.round {
                bail!(
                    "snapshot bank JSONL record round {} mismatches state round {}",
                    rec.round,
                    state.round
                );
            }
            loaded.push(LoadedEntry {
                source: rec.source,
                state,
                age: rec.age,
            });
        }

        let mut bank = Self::new();
        bank.clock = loaded.iter().map(|e| e.age).max().unwrap_or(0);
        for item in loaded {
            if !is_valid_non_terminal(&item.state) {
                continue;
            }
            let round = item.state.round;
            let entry = SnapshotEntry {
                source: item.source,
                state: item.state,
                round,
                inserted_clock: bank.clock.saturating_sub(item.age),
            };
            match item.source {
                SnapshotSource::RecentCrisis => push_ring(
                    &mut bank.recent_crisis,
                    &mut bank.recent_crisis_cursor,
                    RECENT_CRISIS_CAP,
                    entry,
                ),
                SnapshotSource::MilestoneRewind | SnapshotSource::MilestoneSurvival => {
                    let bucket = milestone_bucket(round);
                    push_ring(
                        &mut bank.milestone[bucket],
                        &mut bank.milestone_cursors[bucket],
                        MILESTONE_BUCKET_CAP,
                        entry,
                    );
                }
                SnapshotSource::ExploreRandom => push_ring(
                    &mut bank.explore_random,
                    &mut bank.explore_cursor,
                    EXPLORE_RANDOM_CAP,
                    entry,
                ),
            }
        }
        Ok(bank)
    }

    fn weighted<'a>(&self, rng:&mut Rng, pool:impl Iterator<Item=&'a SnapshotEntry>) -> Option<ChallengeState> {
        let q=self.hazard?;
        let mut buckets:[Vec<&SnapshotEntry>;6]=Default::default();
        for entry in pool { buckets[pukey_sim::band(entry.round)].push(entry); }
        if buckets.iter().all(Vec::is_empty) { return None; }
        let b=rng.weighted_index(6,|i| if buckets[i].is_empty() {0.} else {q[i]});
        Some(buckets[b][rng.gen_range(buckets[b].len())].state.clone())
    }

    fn sample_crisis(&self, rng: &mut Rng) -> ChallengeState {
        if let Some(s)=self.weighted(rng,self.recent_crisis.iter()){ return s; }
        let idx = rng.gen_range(self.recent_crisis.len());
        self.recent_crisis[idx].state.clone()
    }

    fn sample_milestone(&self, rng: &mut Rng) -> Option<ChallengeState> {
        if self.hazard.is_some(){return self.weighted(rng,self.milestone.iter().flatten());}
        let mut non_empty = [0usize; NUM_MILESTONE_BUCKETS];
        let mut count = 0usize;
        for (idx, bucket) in self.milestone.iter().enumerate() {
            if !bucket.is_empty() {
                non_empty[count] = idx;
                count += 1;
            }
        }
        if count == 0 {
            return None;
        }
        let bucket_idx = non_empty[rng.gen_range(count)];
        let bucket = &self.milestone[bucket_idx];
        Some(bucket[rng.gen_range(bucket.len())].state.clone())
    }

    fn sample_explore(&self, rng: &mut Rng) -> ChallengeState {
        if let Some(s)=self.weighted(rng,self.explore_random.iter()){return s;}
        let idx = rng.gen_range(self.explore_random.len());
        self.explore_random[idx].state.clone()
    }

    fn sample_any_base(&self, rng: &mut Rng) -> Option<ChallengeState> {
        if self.hazard.is_some(){return self.weighted(rng,self.recent_crisis.iter().chain(self.milestone.iter().flatten()).chain(self.explore_random.iter()));}
        let mut pools = [PoolKind::Crisis; 3];
        let mut count = 0usize;
        if !self.recent_crisis.is_empty() {
            pools[count] = PoolKind::Crisis;
            count += 1;
        }
        if self.milestone.iter().any(|b| !b.is_empty()) {
            pools[count] = PoolKind::Milestone;
            count += 1;
        }
        if !self.explore_random.is_empty() {
            pools[count] = PoolKind::Explore;
            count += 1;
        }
        if count == 0 {
            return None;
        }
        match pools[rng.gen_range(count)] {
            PoolKind::Crisis => Some(self.sample_crisis(rng)),
            PoolKind::Milestone => self.sample_milestone(rng),
            PoolKind::Explore => Some(self.sample_explore(rng)),
        }
    }
}

/// Generates diverse non-terminal snapshots by stepping purely with uniform random legal actions.
pub fn generate_explore_random(data: &GameData, count: usize, seed: u64) -> Vec<ChallengeState> {
    if count == 0 {
        return Vec::new();
    }
    let mut out = Vec::with_capacity(count);
    let max_episodes = count.saturating_mul(64).max(128);
    let mut mask = [false; NUM_ACTIONS];
    let mut legal = [0usize; NUM_ACTIONS];

    for ep_idx in 0..max_episodes {
        if out.len() >= count {
            break;
        }
        let ep_seed = seed
            .wrapping_add((ep_idx as u64).wrapping_mul(0x9e37_79b9_7f4a_7c15))
            .wrapping_add(1);
        let mut act_rng = Rng::new(ep_seed ^ 0x517c_c1b7_2722_0a95);
        let target_round =
            EXPLORE_MIN_ROUND + act_rng.gen_range(EXPLORE_MAX_ROUND - EXPLORE_MIN_ROUND + 1);

        let mut st = ChallengeState::new(data, ep_seed);
        let mut mid_sample: Option<ChallengeState> = None;
        let mut mid_candidates = 0usize;

        for _ in 0..EXPLORE_MAX_STEPS_PER_EPISODE {
            if st.is_terminal() || st.round >= target_round {
                break;
            }
            if st.round >= EXPLORE_MIN_ROUND
                && (st.phase == Phase::SoulShop
                    || (st.phase == Phase::BoardReroll && st.turn_in_round == 1))
            {
                mid_candidates += 1;
                if act_rng.gen_range(mid_candidates) == 0 {
                    mid_sample = Some(st.clone());
                }
            }
            st.legal_action_mask(data, &mut mask);
            let mut legal_len = 0usize;
            for (idx, &ok) in mask.iter().enumerate() {
                if ok {
                    legal[legal_len] = idx;
                    legal_len += 1;
                }
            }
            if legal_len == 0 {
                break;
            }
            let act = legal[act_rng.gen_range(legal_len)];
            st.step(data, act);
        }

        if is_valid_non_terminal(&st) && st.round >= target_round && st.validate(data).is_ok() {
            out.push(st);
        } else if let Some(mid) = mid_sample
            && is_valid_non_terminal(&mid)
            && mid.validate(data).is_ok()
        {
            out.push(mid);
        }
    }
    out
}

/// Builds a legal counterfactual twin of `base` by advancing one eligible `SoulTechTree` prefix.
///
/// Never mutates `base`; returns `None` when `base` is terminal or no tree can legally advance.
pub fn make_counterfactual_twin(
    data: &GameData,
    base: &ChallengeState,
    rng: &mut Rng,
) -> Option<ChallengeState> {
    if base.is_terminal() {
        return None;
    }

    let loss_budget = (base.max_lp - base.lp).max(0) as usize;
    let mut candidates: Vec<(usize, usize, usize)> = Vec::with_capacity(data.soul_tech_trees.len());

    for (tree_idx, tree) in data.soul_tech_trees.iter().enumerate() {
        if tree.is_empty() {
            continue;
        }
        let owned_prefix = tree
            .souls()
            .iter()
            .take_while(|&&s_idx| base.owns_soul(s_idx))
            .count();
        // Skip trees whose unowned suffix contains a gap violating chain prerequisites.
        if tree.souls()[owned_prefix..]
            .iter()
            .any(|&s_idx| base.owns_soul(s_idx))
        {
            continue;
        }
        let max_allowed = match tree.appearance() {
            SoulAppearOn::Lose => tree.len().min(loss_budget),
            SoulAppearOn::Win | SoulAppearOn::Always => tree.len(),
        };
        if owned_prefix < max_allowed {
            candidates.push((tree_idx, owned_prefix, max_allowed));
        }
    }

    if candidates.is_empty() {
        return None;
    }

    let (tree_idx, owned_prefix, max_allowed) = candidates[rng.gen_range(candidates.len())];
    let target_depth = owned_prefix + 1 + rng.gen_range(max_allowed - owned_prefix);

    let mut twin = base.clone();
    let applied = twin.apply_tech_tree_prefix(data, &data.soul_tech_trees[tree_idx], target_depth);
    if applied > 0 && !twin.is_terminal() && twin.validate(data).is_ok() {
        Some(twin)
    } else {
        None
    }
}

/// Atomically writes a non-empty slice of non-terminal cliff-bench states to JSONL.
pub fn save_cliff_bench_jsonl(states: &[ChallengeState], path: &Path) -> Result<()> {
    if states.is_empty() {
        bail!("cannot save empty cliff bench");
    }
    for (idx, st) in states.iter().enumerate() {
        if !is_valid_non_terminal(st) {
            bail!(
                "cliff bench state at index {idx} is terminal or has invalid round {}",
                st.round
            );
        }
    }

    write_atomic_bounded_jsonl(path, |writer, line_buf, total_bytes| {
        for st in states {
            write_bounded_json_line(writer, line_buf, total_bytes, MAX_SNAPSHOT_JSON_BYTES, st)?;
        }
        Ok(())
    })
}

/// Loads and validates a cliff-bench JSONL using a single bounded file handle.
pub fn load_cliff_bench_jsonl(path: &Path, data: &GameData) -> Result<Vec<ChallengeState>> {
    let mut reader = open_bounded_jsonl_reader(path)?;
    let mut states = Vec::new();
    let mut line = Vec::new();
    while read_bounded_line(&mut reader, MAX_SNAPSHOT_JSON_BYTES, &mut line)? {
        if line.iter().all(u8::is_ascii_whitespace) {
            continue;
        }
        let st = ChallengeState::from_json_bounded(&line, data)?;
        if st.is_terminal() {
            bail!("cliff bench JSONL cannot contain terminal state");
        }
        states.push(st);
    }
    Ok(states)
}

#[inline]
fn is_valid_non_terminal(state: &ChallengeState) -> bool {
    !state.is_terminal() && (1..=99).contains(&state.round)
}

fn iter_ring_oldest_first(
    ring: &[SnapshotEntry],
    cursor: usize,
) -> impl Iterator<Item = &SnapshotEntry> {
    let split = if ring.is_empty() {
        0
    } else {
        cursor % ring.len()
    };
    ring[split..].iter().chain(ring[..split].iter())
}

fn push_ring<T>(buf: &mut Vec<T>, cursor: &mut usize, cap: usize, item: T) {
    if buf.len() < cap {
        buf.push(item);
    } else {
        buf[*cursor] = item;
        *cursor = (*cursor + 1) % cap;
    }
}

fn ensure_parent_dir(path: &Path) -> Result<()> {
    if let Some(parent) = path.parent()
        && !parent.as_os_str().is_empty()
    {
        std::fs::create_dir_all(parent)?;
    }
    Ok(())
}

fn create_unique_tmp_file(path: &Path) -> Result<(PathBuf, File)> {
    static TEMP_SEQ: AtomicU64 = AtomicU64::new(0);
    const TMP_CREATE_MAX_RETRIES: usize = 64;

    let pid = std::process::id();
    for _ in 0..TMP_CREATE_MAX_RETRIES {
        let seq = TEMP_SEQ.fetch_add(1, Ordering::Relaxed);
        let mut os = path.as_os_str().to_os_string();
        os.push(format!(".tmp.{pid}.{seq}"));
        let tmp_path = PathBuf::from(os);
        match OpenOptions::new()
            .write(true)
            .create_new(true)
            .open(&tmp_path)
        {
            Ok(file) => return Ok((tmp_path, file)),
            Err(err) if err.kind() == std::io::ErrorKind::AlreadyExists => continue,
            Err(err) => return Err(err.into()),
        }
    }
    bail!(
        "failed to create unique temporary file for {} after {} attempts",
        path.display(),
        TMP_CREATE_MAX_RETRIES
    )
}

fn write_bounded_json_line<T: serde::Serialize>(
    writer: &mut BufWriter<File>,
    line_buf: &mut Vec<u8>,
    total_bytes: &mut usize,
    max_line_bytes: usize,
    value: &T,
) -> Result<()> {
    line_buf.clear();
    serde_json::to_writer(&mut *line_buf, value)?;
    if line_buf.len() > max_line_bytes {
        bail!(
            "JSONL line exceeds maximum size ({} > {} bytes)",
            line_buf.len(),
            max_line_bytes
        );
    }
    let next_total = total_bytes
        .checked_add(line_buf.len() + 1)
        .ok_or_else(|| anyhow::anyhow!("JSONL file size overflow"))?;
    if next_total > MAX_BANK_JSONL_BYTES as usize {
        bail!(
            "JSONL file exceeds maximum size ({} > {} bytes)",
            next_total,
            MAX_BANK_JSONL_BYTES
        );
    }
    writer.write_all(line_buf)?;
    writer.write_all(b"\n")?;
    *total_bytes = next_total;
    Ok(())
}

fn write_atomic_bounded_jsonl<F>(path: &Path, mut write_lines: F) -> Result<()>
where
    F: FnMut(&mut BufWriter<File>, &mut Vec<u8>, &mut usize) -> Result<()>,
{
    ensure_parent_dir(path)?;
    let (tmp_path, file) = create_unique_tmp_file(path)?;
    let mut writer = BufWriter::new(file);
    let mut line_buf = Vec::with_capacity(4096);
    let mut total_bytes = 0usize;
    let write_res = (|| -> Result<()> {
        write_lines(&mut writer, &mut line_buf, &mut total_bytes)?;
        writer.flush()?;
        writer.get_ref().sync_all()?;
        Ok(())
    })();
    if let Err(err) = write_res {
        drop(writer);
        let _ = std::fs::remove_file(&tmp_path);
        return Err(err);
    }
    drop(writer);
    if let Err(err) = std::fs::rename(&tmp_path, path) {
        let _ = std::fs::remove_file(&tmp_path);
        return Err(err.into());
    }
    Ok(())
}

struct BoundedJsonlReader {
    inner: BufReader<std::io::Take<File>>,
    bytes_read: u64,
}

fn open_bounded_jsonl_reader(path: &Path) -> Result<BoundedJsonlReader> {
    let file = File::open(path)?;
    let meta = file.metadata()?;
    if !meta.is_file() {
        bail!("JSONL path is not a regular file: {}", path.display());
    }
    if meta.len() > MAX_BANK_JSONL_BYTES {
        bail!(
            "JSONL file exceeds maximum size ({} > {} bytes): {}",
            meta.len(),
            MAX_BANK_JSONL_BYTES,
            path.display()
        );
    }
    Ok(BoundedJsonlReader {
        inner: BufReader::new(file.take(MAX_BANK_JSONL_BYTES + 1)),
        bytes_read: 0,
    })
}

fn read_bounded_line(
    reader: &mut BoundedJsonlReader,
    max_bytes: usize,
    buf: &mut Vec<u8>,
) -> Result<bool> {
    buf.clear();
    loop {
        let available = reader.inner.fill_buf()?;
        if available.is_empty() {
            return Ok(!buf.is_empty());
        }
        if let Some(nl_pos) = available.iter().position(|&b| b == b'\n') {
            let chunk_len = nl_pos + 1;
            reader.bytes_read += chunk_len as u64;
            if reader.bytes_read > MAX_BANK_JSONL_BYTES {
                bail!("JSONL file exceeds maximum size ({MAX_BANK_JSONL_BYTES} bytes)");
            }
            if buf.len() + nl_pos > max_bytes {
                bail!(
                    "JSONL line exceeds maximum size ({} > {} bytes)",
                    buf.len() + nl_pos,
                    max_bytes
                );
            }
            buf.extend_from_slice(&available[..nl_pos]);
            reader.inner.consume(chunk_len);
            if buf.last() == Some(&b'\r') {
                buf.pop();
            }
            return Ok(true);
        }
        let len = available.len();
        reader.bytes_read += len as u64;
        if reader.bytes_read > MAX_BANK_JSONL_BYTES {
            bail!("JSONL file exceeds maximum size ({MAX_BANK_JSONL_BYTES} bytes)");
        }
        if buf.len() + len > max_bytes {
            bail!("JSONL line exceeds maximum size (> {max_bytes} bytes)");
        }
        buf.extend_from_slice(available);
        reader.inner.consume(len);
    }
}

