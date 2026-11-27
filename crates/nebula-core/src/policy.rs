// SPDX-FileCopyrightText: Copyright (c) 2024-2025 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! PIC (Position-Independent Cache) scatter routing policy.
//!
//! Round-robin keeps persistent cursors. LPT uses the persistent reservation
//! ledger, so a placement includes every dispatched leg that has not closed.
//!
//! Two families:
//! - **scatter**: a miss is computed on a *distributed* prefill
//!   worker (RR or LPT placement), a hit routes to its holder.
//! - **transfer**: a miss is computed
//!   *locally* on the combine `home` worker ("scatter the cache, combine the
//!   compute"), a hit routes to its holder.
//!
//! The persistent segment directory (`seg_token_hash -> holders`) is external
//! and queried through the [`PicDir`] trait implemented by the residency
//! directory. Within a single `assign` call an in-call optimistic
//! map keeps duplicate misses on one worker. Every duplicate leg is still
//! dispatched and therefore contributes its own projected tokens.

use std::cmp::Reverse;
use std::collections::{HashMap, HashSet};
use std::sync::OnceLock;
use std::sync::atomic::{AtomicU64, Ordering};

/// PIC routing variants.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum PicPolicy {
    /// Scatter miss -> round-robin prefill worker.
    ScatterRr,
    /// Scatter miss -> least-loaded prefill worker (longest-first).
    ScatterLpt,
    /// Transfer miss -> combine home (home chosen round-robin).
    TransferRr,
    /// Transfer miss -> combine home (home = least-loaded worker).
    TransferLpt,
    /// Transfer misses -> cache-affine combine home; hits reuse their holders.
    TransferLocality,
    /// Scatter miss -> LPT worker; combine home -> cache-affine worker.
    ScatterLocality,
    /// Jointly select the combine home and home-aware segment placement.
    DynamicSched,
}

/// Segment-cache directory query. `holders_with_flags(h)` returns each worker
/// instance_id that currently holds the segment `h`, mapped to its `is_replica`
/// flag (`false` = durable first-class owner, `true` = transfer-injected replica
/// subject to evict-first). An empty map == miss. The residency directory
/// implements this view; tests use an in-memory double.
pub trait PicDir {
    fn holders_with_flags(&self, seg_token_hash: u64) -> HashMap<u64, bool>;
}

/// Result of an assignment: the per-segment holder (parallel to the input
/// segments) and the combine `home` worker.
///
/// On the empty-`workers` path `per_seg_holder` is empty and `home` is
/// **unspecified** (returned as `0`, which is also a valid u64 instance_id).
/// Downstream MUST gate on `per_seg_holder.is_empty()`, never on `home == 0`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Assignment {
    pub per_seg_holder: Vec<u64>,
    pub home: u64,
    pub source_reservation_ids: Vec<Option<u64>>,
    pub home_reservation_id: Option<u64>,
    pub generation: u64,
    pub closed_frontier: u64,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum CloseResult {
    Applied,
    Duplicate,
    StaleGeneration,
    Invalid,
}

#[derive(Debug)]
struct Reservation {
    worker: u64,
    tokens: u64,
}

static NEXT_GENERATION: AtomicU64 = AtomicU64::new(0);

pub fn pic_load_trace_enabled() -> bool {
    static ENABLED: OnceLock<bool> = OnceLock::new();
    *ENABLED.get_or_init(|| std::env::var("PIC_LOAD_TRACE").as_deref() == Ok("1"))
}

/// Cross-request routing state and its outstanding load reservations.
#[derive(Debug)]
pub struct PicRouteState {
    /// Global round-robin miss cursor, advanced across requests.
    pub rr_cursor: usize,
    /// Round-robin cursor for the combine `home` worker, independent of
    /// `rr_cursor`. Mirrors sglang's `select_pd_pair` RR combine selection
    /// (pd_router.rs:1503) used by scatter_rr / scatter_lpt / transfer_rr.
    pub combine_rr_cursor: usize,
    generation: u64,
    next_reservation_id: u64,
    worker_totals: HashMap<u64, u64>,
    open: HashMap<u64, Reservation>,
    closed_frontier: u64,
    out_of_order_closed: HashSet<u64>,
}

impl PicRouteState {
    pub fn new() -> Self {
        let generation = NEXT_GENERATION
            .fetch_update(Ordering::SeqCst, Ordering::SeqCst, |next| {
                next.checked_add(1)
            })
            .expect("PIC generation overflow");
        Self {
            rr_cursor: 0,
            combine_rr_cursor: 0,
            generation,
            next_reservation_id: 1,
            worker_totals: HashMap::new(),
            open: HashMap::new(),
            closed_frontier: 0,
            out_of_order_closed: HashSet::new(),
        }
    }

    pub fn reserve(&mut self, worker: u64, tokens: u64) -> u64 {
        let id = self.next_reservation_id;
        self.next_reservation_id = self
            .next_reservation_id
            .checked_add(1)
            .expect("PIC reservation id overflow");
        self.adjust_total(worker, 0, tokens);
        let replaced = self.open.insert(id, Reservation { worker, tokens });
        assert!(replaced.is_none(), "PIC reservation id invariant");
        self.trace_reservation("reservation_open", id, worker, tokens, None);
        id
    }

    pub fn set_tokens(&mut self, id: u64, tokens: u64) -> bool {
        let Some(reservation) = self.open.get(&id) else {
            return false;
        };
        let worker = reservation.worker;
        let old_tokens = reservation.tokens;
        self.adjust_total(worker, old_tokens, tokens);
        self.open.get_mut(&id).expect("open reservation").tokens = tokens;
        self.trace_reservation("reservation_set", id, worker, tokens, Some(old_tokens));
        true
    }

    pub fn close_once(&mut self, generation: u64, id: u64) -> CloseResult {
        if generation != self.generation {
            return CloseResult::StaleGeneration;
        }
        if id == 0 {
            return CloseResult::Invalid;
        }
        let Some(reservation) = self.open.remove(&id) else {
            return if id <= self.closed_frontier || self.out_of_order_closed.contains(&id) {
                CloseResult::Duplicate
            } else {
                CloseResult::Invalid
            };
        };
        self.adjust_total(reservation.worker, reservation.tokens, 0);
        self.record_closed(id);
        self.trace_reservation(
            "reservation_close",
            id,
            reservation.worker,
            reservation.tokens,
            None,
        );
        CloseResult::Applied
    }

    pub fn close_once_for_worker(&mut self, generation: u64, id: u64, worker: u64) -> CloseResult {
        if generation != self.generation {
            return CloseResult::StaleGeneration;
        }
        if self
            .open
            .get(&id)
            .is_some_and(|reservation| reservation.worker != worker)
        {
            return CloseResult::Invalid;
        }
        self.close_once(generation, id)
    }

    pub fn close_worker(&mut self, generation: u64, worker: u64) -> Vec<u64> {
        if generation != self.generation {
            return Vec::new();
        }
        let ids: Vec<u64> = self
            .open
            .iter()
            .filter_map(|(&id, reservation)| (reservation.worker == worker).then_some(id))
            .collect();
        for &id in &ids {
            assert_eq!(self.close_once(generation, id), CloseResult::Applied);
        }
        ids
    }

    pub fn load(&self, worker: u64) -> u64 {
        self.worker_totals.get(&worker).copied().unwrap_or(0)
    }

    pub fn generation(&self) -> u64 {
        self.generation
    }

    pub fn frontier(&self) -> u64 {
        self.closed_frontier
    }

    pub fn open_len(&self) -> usize {
        self.open.len()
    }

    fn trace_reservation(
        &self,
        event: &str,
        reservation_id: u64,
        worker: u64,
        tokens: u64,
        old_tokens: Option<u64>,
    ) {
        if pic_load_trace_enabled() {
            tracing::info!(
                "{}",
                self.reservation_trace_line(event, reservation_id, worker, tokens, old_tokens,)
            );
        }
    }

    fn reservation_trace_line(
        &self,
        event: &str,
        reservation_id: u64,
        worker: u64,
        tokens: u64,
        old_tokens: Option<u64>,
    ) -> String {
        let old_tokens = old_tokens
            .map(|tokens| format!(" old_tokens={tokens}"))
            .unwrap_or_default();
        format!(
            "PIC_LOAD_V1 event={event} generation={} reservation_id={reservation_id} worker={worker}{old_tokens} tokens={tokens} worker_total={} open={} frontier={}",
            self.generation,
            self.load(worker),
            self.open.len(),
            self.closed_frontier,
        )
    }

    fn record_closed(&mut self, id: u64) {
        if id
            == self
                .closed_frontier
                .checked_add(1)
                .expect("PIC frontier overflow")
        {
            self.closed_frontier = id;
            while self.out_of_order_closed.remove(
                &self
                    .closed_frontier
                    .checked_add(1)
                    .expect("PIC frontier overflow"),
            ) {
                self.closed_frontier = self
                    .closed_frontier
                    .checked_add(1)
                    .expect("PIC frontier overflow");
            }
        } else {
            assert!(id > self.closed_frontier, "PIC close frontier invariant");
            assert!(
                self.out_of_order_closed.insert(id),
                "PIC close id invariant"
            );
        }
    }

    fn adjust_total(&mut self, worker: u64, old_tokens: u64, new_tokens: u64) {
        let total = self.load(worker);
        let total = total
            .checked_sub(old_tokens)
            .and_then(|total| total.checked_add(new_tokens))
            .expect("PIC load invariant");
        if total == 0 {
            self.worker_totals.remove(&worker);
        } else {
            self.worker_totals.insert(worker, total);
        }
    }
}

impl Default for PicRouteState {
    fn default() -> Self {
        Self::new()
    }
}

/// Deterministic least-loaded worker (min-index tie-break).
fn least_loaded(workers: &[u64], loads: &HashMap<u64, u64>) -> Option<u64> {
    workers
        .iter()
        .copied()
        .min_by_key(|worker| loads.get(worker).copied().unwrap_or(0))
}

/// Rank workers by requested cached tokens. Affinity ties
/// use outstanding load, then retain the input worker order.
pub fn locality_home_order(
    seg_hashes: &[u64],
    seg_token_lens: &[usize],
    workers: &[u64],
    dir: &impl PicDir,
    state: &PicRouteState,
) -> Vec<u64> {
    let mut scores: HashMap<u64, u64> = workers.iter().map(|&worker| (worker, 0)).collect();
    for (&hash, &len) in seg_hashes.iter().zip(seg_token_lens) {
        let len = u64::try_from(len).expect("PIC segment token count exceeds u64");
        for holder in dir.holders_with_flags(hash).keys() {
            if let Some(score) = scores.get_mut(holder) {
                *score = score.checked_add(len).expect("PIC cache affinity overflow");
            }
        }
    }
    let mut ordered = workers.to_vec();
    ordered.sort_by_key(|worker| {
        (
            Reverse(scores.get(worker).copied().unwrap_or(0)),
            state.load(*worker),
        )
    });
    ordered
}

/// Round-robin combine `home` worker (mirrors sglang `select_pd_pair`'s RR
/// combine, pd_router.rs:1503). Advances the dedicated `combine_rr_cursor` once
/// per request, independent of the segment `rr_cursor`. Caller guarantees
/// `workers` is non-empty.
fn combine_rr(workers: &[u64], state: &mut PicRouteState) -> u64 {
    let w = workers[state.combine_rr_cursor % workers.len()];
    state.combine_rr_cursor = state
        .combine_rr_cursor
        .checked_add(1)
        .expect("PIC combine RR cursor overflow");
    w
}

/// Resolve a hit with TIERED, home-preferring, replica-aware selection. Among
/// the directory holders, pick in priority order:
///   1. **home** if it holds the segment → LOCAL cache hit, no remote pull
///      (Lever A: mirrors sglang's combine home serving from its own cache).
///   2. else a durable **first-class** holder (`is_replica == false`), min-id →
///      a remote pull to a holder that WON'T be evict-first'd out from under us.
///   3. else (only replicas remain) the min-id **replica** as a last resort.
/// A holder is a hit only when it is also in `workers`, the router's eligible
/// availability/raw-discovery intersection. This does NOT change home SELECTION
/// (still RR/LPT) — only which already-present holder a hit reads.
/// Duplicate missing segments are separate dispatched legs and each predicts
/// real compute; only physical directory entries count as hits.
fn resolve_directory_holder(
    dir: &impl PicDir,
    h: u64,
    home: Option<u64>,
    workers: &[u64],
) -> Option<u64> {
    let flags = dir.holders_with_flags(h);
    // Tier 1: home holds it (owner OR replica) -> local hit.
    if let Some(home) = home.filter(|home| workers.contains(home) && flags.contains_key(home)) {
        return Some(home);
    }
    // Tier 2: durable first-class holder, deterministic min-id.
    if let Some(w) = flags
        .iter()
        .filter(|&(&inst, &is_replica)| workers.contains(&inst) && !is_replica)
        .map(|(&inst, _)| inst)
        .min()
    {
        return Some(w);
    }
    // Tier 3: only replicas left -> min-id replica (evict-first risk, last resort).
    flags
        .keys()
        .copied()
        .filter(|inst| workers.contains(inst))
        .min()
}

/// Test helper for assignments without a constrained home set.
#[cfg(test)]
#[allow(clippy::too_many_arguments)]
pub(crate) fn assign_with_reservations(
    policy: PicPolicy,
    seg_hashes: &[u64],
    seg_token_lens: &[usize],
    workers: &[u64],
    dir: &impl PicDir,
    state: &mut PicRouteState,
    query_tokens: usize,
) -> Assignment {
    assign_with_reservations_for_home(
        policy,
        seg_hashes,
        seg_token_lens,
        workers,
        dir,
        state,
        query_tokens,
        None,
    )
}

#[allow(clippy::too_many_arguments)]
pub fn assign_with_reservations_for_home(
    policy: PicPolicy,
    seg_hashes: &[u64],
    seg_token_lens: &[usize],
    workers: &[u64],
    dir: &impl PicDir,
    state: &mut PicRouteState,
    query_tokens: usize,
    home_candidates: Option<&[u64]>,
) -> Assignment {
    if workers.is_empty() {
        return Assignment {
            per_seg_holder: Vec::new(),
            home: 0,
            source_reservation_ids: Vec::new(),
            home_reservation_id: None,
            generation: state.generation(),
            closed_frontier: state.frontier(),
        };
    }
    let homes = home_candidates.unwrap_or(workers);
    assert!(!homes.is_empty() && homes.iter().all(|home| workers.contains(home)));
    let dynamic_sched = (policy == PicPolicy::DynamicSched).then(|| {
        let loads: Vec<_> = workers
            .iter()
            .map(|&worker| (worker, state.load(worker)))
            .collect();
        let (home, placement, sources) =
            super::dynamic_sched::plan(seg_token_lens, &loads, |home| {
                homes.contains(&home).then(|| {
                    seg_hashes
                        .iter()
                        .map(|&hash| resolve_directory_holder(dir, hash, Some(home), workers))
                        .collect()
                })
            })
            .expect("non-empty eligible workers");
        (home, placement, sources)
    });
    let home = match policy {
        PicPolicy::DynamicSched => dynamic_sched.as_ref().unwrap().0,
        PicPolicy::TransferLpt => least_loaded(homes, &state.worker_totals).unwrap(),
        PicPolicy::TransferLocality | PicPolicy::ScatterLocality => {
            locality_home_order(seg_hashes, seg_token_lens, homes, dir, state)[0]
        }
        PicPolicy::ScatterRr | PicPolicy::ScatterLpt | PicPolicy::TransferRr => {
            combine_rr(homes, state)
        }
    };
    let home_reservation_id = Some(state.reserve(
        home,
        u64::try_from(query_tokens).expect("PIC query token count exceeds u64"),
    ));
    let mut per_seg_holder = vec![0; seg_hashes.len()];
    let mut source_reservation_ids = vec![None; seg_hashes.len()];
    let mut local = HashMap::new();

    match policy {
        PicPolicy::DynamicSched => {
            let (_, placement, sources) = dynamic_sched.expect("dynamic-sched decision");
            per_seg_holder = placement;
            for (i, source) in sources.iter().enumerate() {
                if source.is_none() {
                    source_reservation_ids[i] = Some(
                        state.reserve(
                            per_seg_holder[i],
                            u64::try_from(seg_token_lens[i])
                                .expect("PIC segment token count exceeds u64"),
                        ),
                    );
                }
            }
        }
        PicPolicy::ScatterRr => {
            for (i, &hash) in seg_hashes.iter().enumerate() {
                if let Some(holder) = resolve_directory_holder(dir, hash, Some(home), workers) {
                    per_seg_holder[i] = holder;
                    continue;
                }
                let worker = *local.entry(hash).or_insert_with(|| {
                    let worker = workers[state.rr_cursor % workers.len()];
                    state.rr_cursor = state
                        .rr_cursor
                        .checked_add(1)
                        .expect("PIC scatter RR cursor overflow");
                    worker
                });
                per_seg_holder[i] = worker;
                source_reservation_ids[i] = Some(state.reserve(
                    worker,
                    u64::try_from(seg_token_lens[i]).expect("PIC segment token count exceeds u64"),
                ));
            }
        }
        PicPolicy::ScatterLpt | PicPolicy::ScatterLocality => {
            let mut misses = Vec::new();
            for (i, &hash) in seg_hashes.iter().enumerate() {
                if let Some(holder) = resolve_directory_holder(dir, hash, Some(home), workers) {
                    per_seg_holder[i] = holder;
                } else {
                    misses.push(i);
                }
            }
            misses.sort_by(|&a, &b| seg_token_lens[b].cmp(&seg_token_lens[a]));
            for i in misses {
                let hash = seg_hashes[i];
                let worker = *local
                    .entry(hash)
                    .or_insert_with(|| least_loaded(workers, &state.worker_totals).unwrap());
                per_seg_holder[i] = worker;
                source_reservation_ids[i] = Some(state.reserve(
                    worker,
                    u64::try_from(seg_token_lens[i]).expect("PIC segment token count exceeds u64"),
                ));
            }
        }
        PicPolicy::TransferRr | PicPolicy::TransferLpt | PicPolicy::TransferLocality => {
            for (i, &hash) in seg_hashes.iter().enumerate() {
                if let Some(holder) = resolve_directory_holder(dir, hash, Some(home), workers) {
                    per_seg_holder[i] = holder;
                } else {
                    per_seg_holder[i] = home;
                    source_reservation_ids[i] = Some(
                        state.reserve(
                            home,
                            u64::try_from(seg_token_lens[i])
                                .expect("PIC segment token count exceeds u64"),
                        ),
                    );
                }
            }
        }
    }
    Assignment {
        per_seg_holder,
        home,
        source_reservation_ids,
        home_reservation_id,
        generation: state.generation(),
        closed_frontier: state.frontier(),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn dynamic_sched_replans_for_selected_home_without_losing_busy_sources() {
        let mut dir = DirDouble::default();
        dir.insert(10, 7);
        let mut state = PicRouteState::new();
        state.reserve(8, 1);
        let assignment = assign_with_reservations_for_home(
            PicPolicy::DynamicSched,
            &[10, 20],
            &[4000, 2],
            &[7, 8],
            &dir,
            &mut state,
            3,
            Some(&[8]),
        );
        assert_eq!(assignment.home, 8);
        assert_eq!(assignment.per_seg_holder, [7, 8]);
        assert_eq!(assignment.source_reservation_ids[0], None);
        assert!(assignment.source_reservation_ids[1].is_some());
        assert_eq!(state.load(7), 0);
        assert_eq!(state.load(8), 6);
    }

    #[test]
    fn dynamic_sched_shared_assignment_reserves_only_cold_compute() {
        let mut dir = DirDouble::default();
        dir.insert(10, 1);
        let mut state = PicRouteState::new();
        let assignment = assign_with_reservations(
            PicPolicy::DynamicSched,
            &[10, 20, 30],
            &[1000, 4000, 2000],
            &[1, 2],
            &dir,
            &mut state,
            100,
        );
        assert_eq!(assignment.home, 1);
        assert_eq!(assignment.per_seg_holder, vec![1, 2, 1]);
        assert!(assignment.source_reservation_ids[0].is_none());
        assert_eq!(state.load(1), 2100);
        assert_eq!(state.load(2), 4000);
        for id in assignment
            .home_reservation_id
            .iter()
            .chain(assignment.source_reservation_ids.iter().flatten())
        {
            assert_eq!(
                state.close_once(assignment.generation, *id),
                CloseResult::Applied
            );
        }
        assert_eq!(state.open_len(), 0);
        assert_eq!(state.load(1), 0);
        assert_eq!(state.load(2), 0);
    }

    #[test]
    fn dynamic_sched_cached_only_home_does_not_add_combine_backlog() {
        let mut dir = DirDouble::default();
        dir.insert(10, 1);
        let mut state = PicRouteState::new();
        state.reserve(1, 5);

        let assignment = assign_with_reservations(
            PicPolicy::DynamicSched,
            &[10],
            &[2],
            &[1, 2],
            &dir,
            &mut state,
            0,
        );

        assert_eq!(assignment.home, 1);
        assert_eq!(assignment.per_seg_holder, vec![1]);
    }

    #[test]
    fn dynamic_sched_cold_compute_sees_outstanding_combine_reservations() {
        let mut state = PicRouteState::new();
        state.reserve(1, 9);
        state.reserve(2, 7);
        let assignment = assign_with_reservations(
            PicPolicy::DynamicSched,
            &[10],
            &[10000],
            &[1, 2],
            &DirDouble::default(),
            &mut state,
            0,
        );

        assert_eq!(assignment.home, 2);
        assert_eq!(assignment.per_seg_holder, vec![2]);
        assert_eq!(state.load(1), 9);
        assert_eq!(state.load(2), 10007);
    }

    #[test]
    fn dynamic_candidate_home_uses_its_local_replica() {
        let mut dir = DirDouble::default();
        dir.insert(10, 1);
        dir.insert_replica(10, 2);
        let mut state = PicRouteState::new();
        state.reserve(1, 5);

        let assignment = assign_with_reservations(
            PicPolicy::DynamicSched,
            &[10],
            &[2],
            &[1, 2],
            &dir,
            &mut state,
            0,
        );

        assert_eq!(assignment.per_seg_holder, vec![assignment.home]);
        assert_eq!(assignment.source_reservation_ids, vec![None]);
    }

    #[test]
    fn home_and_scatter_reservations_share_total_load_lifecycle() {
        let mut state = PicRouteState::new();
        let generation = state.generation();
        let home = state.reserve(1, 5);
        let scatter = state.reserve(1, 3);
        let other_home = state.reserve(2, 4);
        assert_eq!(state.load(1), 8);
        assert_eq!(state.load(2), 4);

        assert!(state.set_tokens(home, 7));
        assert_eq!(state.load(1), 10);
        assert_eq!(
            state.close_once_for_worker(generation, home, 2),
            CloseResult::Invalid
        );
        assert_eq!(
            state.close_once(generation + 1, home),
            CloseResult::StaleGeneration
        );
        assert_eq!(state.load(1), 10);

        assert_eq!(state.close_once(generation, scatter), CloseResult::Applied);
        assert_eq!(state.load(1), 7);
        assert_eq!(
            state.close_once(generation, scatter),
            CloseResult::Duplicate
        );
        assert_eq!(state.load(1), 7);

        assert_eq!(state.close_worker(generation, 1), vec![home]);
        assert_eq!(state.load(1), 0);
        assert_eq!(state.close_worker(generation, 2), vec![other_home]);
        assert_eq!(state.load(2), 0);
    }

    #[test]
    fn dynamic_sched_all_hot_prefers_candidate_local_replicas() {
        let mut dir = DirDouble::default();
        dir.insert(10, 99);
        dir.insert(10, 2);
        dir.insert_replica(10, 1);
        dir.insert_replica(20, 1);
        let mut state = PicRouteState::new();
        state.reserve(1, 9000);
        state.reserve(2, 8000);
        let assignment = assign_with_reservations(
            PicPolicy::DynamicSched,
            &[10, 20],
            &[1000, 100],
            &[1, 2],
            &dir,
            &mut state,
            7,
        );
        assert_eq!(assignment.home, 1);
        assert_eq!(assignment.per_seg_holder, vec![1, 1]);
        assert_eq!(assignment.source_reservation_ids, vec![None, None]);
        assert_eq!(state.load(1), 9007);
        assert_eq!(state.load(2), 8000);
    }

    /// In-memory [`PicDir`] double: seg_token_hash -> {holder instance_id ->
    /// is_replica}. `insert` records a durable first-class owner; `insert_replica`
    /// a transfer-injected replica.
    #[derive(Default)]
    struct DirDouble(HashMap<u64, HashMap<u64, bool>>);
    impl DirDouble {
        fn insert(&mut self, h: u64, w: u64) {
            self.0.entry(h).or_default().insert(w, false);
        }
        fn insert_replica(&mut self, h: u64, w: u64) {
            self.0.entry(h).or_default().insert(w, true);
        }
    }
    impl PicDir for DirDouble {
        fn holders_with_flags(&self, h: u64) -> HashMap<u64, bool> {
            self.0.get(&h).cloned().unwrap_or_default()
        }
    }

    /// Deterministic &str -> u64 for building test fixtures. The real
    /// seg_token_hash is xxh3-over-token-ids (computed only in the preprocessor);
    /// `assign` consumes opaque u64s, so any stable str->u64 works here.
    fn th(s: &str) -> u64 {
        use std::hash::{Hash, Hasher};
        let mut h = std::collections::hash_map::DefaultHasher::new();
        s.hash(&mut h);
        h.finish()
    }

    // Convenience: hashes + synthetic token lengths for segment strings.
    fn prep(segs: &[&str]) -> (Vec<u64>, Vec<usize>) {
        (
            segs.iter().map(|s| th(s)).collect(),
            segs.iter().map(|s| s.len()).collect(),
        )
    }

    #[test]
    fn close_once_is_idempotent_and_frontier_waits_for_gap() {
        let mut state = PicRouteState::new();
        let generation = state.generation();
        let first = state.reserve(7, 3);
        let second = state.reserve(7, 5);

        assert_eq!(state.close_once(generation, second), CloseResult::Applied);
        assert_eq!(state.frontier(), 0, "id 1 remains open");
        assert_eq!(state.load(7), 3);
        assert_eq!(state.close_once(generation, second), CloseResult::Duplicate);
        assert_eq!(state.load(7), 3, "duplicate close cannot subtract twice");

        assert_eq!(state.close_once(generation, first), CloseResult::Applied);
        assert_eq!(state.frontier(), second, "frontier crosses the closed gap");
        assert_eq!(state.load(7), 0);
    }

    #[test]
    fn reservation_trace_formats_replayable_zero_tail() {
        let mut state = PicRouteState::new();
        let generation = state.generation();
        let reservation_id = state.reserve(7, 5);
        let open = state.reservation_trace_line("reservation_open", reservation_id, 7, 5, None);
        assert!(state.set_tokens(reservation_id, 8));
        let set = state.reservation_trace_line("reservation_set", reservation_id, 7, 8, Some(5));
        assert_eq!(
            state.close_once(generation, reservation_id),
            CloseResult::Applied
        );
        let close = state.reservation_trace_line("reservation_close", reservation_id, 7, 8, None);
        let lines = [open, set, close];
        assert_eq!(
            lines,
            [
                format!(
                    "PIC_LOAD_V1 event=reservation_open generation={generation} reservation_id={reservation_id} worker=7 tokens=5 worker_total=5 open=1 frontier=0"
                ),
                format!(
                    "PIC_LOAD_V1 event=reservation_set generation={generation} reservation_id={reservation_id} worker=7 old_tokens=5 tokens=8 worker_total=8 open=1 frontier=0"
                ),
                format!(
                    "PIC_LOAD_V1 event=reservation_close generation={generation} reservation_id={reservation_id} worker=7 tokens=8 worker_total=0 open=0 frontier={reservation_id}"
                ),
            ]
        );
        assert!(lines[2].contains("open=0"));
    }

    mod pic_load {
        use super::*;

        #[test]
        fn close_once_for_worker_rejects_wrong_owner_without_mutation() {
            let mut state = PicRouteState::new();
            let generation = state.generation();
            let first = state.reserve(7, 3);
            let second = state.reserve(8, 5);

            assert_eq!(
                state.close_once_for_worker(generation, first, 8),
                CloseResult::Invalid
            );
            assert_eq!(state.load(7), 3);
            assert_eq!(state.load(8), 5);

            assert_eq!(
                state.close_once_for_worker(generation, first, 7),
                CloseResult::Applied
            );
            assert_eq!(
                state.close_once_for_worker(generation, second, 8),
                CloseResult::Applied
            );
            assert_eq!(state.frontier(), second);
            assert_eq!(
                state.close_once_for_worker(generation, first, 99),
                CloseResult::Duplicate,
                "compacted owner history cannot turn a duplicate into invalid"
            );
        }
    }

    #[test]
    fn stale_generation_and_future_id_do_not_mutate_load() {
        let mut state = PicRouteState::new();
        let id = state.reserve(7, 3);
        let generation = state.generation();

        assert_eq!(
            state.close_once(generation + 1, id),
            CloseResult::StaleGeneration
        );
        assert_eq!(state.load(7), 3);
        assert_eq!(state.close_once(generation, id + 1), CloseResult::Invalid);
        assert_eq!(state.load(7), 3);
    }

    #[test]
    fn close_worker_closes_only_that_worker() {
        let mut state = PicRouteState::new();
        let generation = state.generation();
        state.reserve(7, 3);
        state.reserve(8, 5);
        state.reserve(7, 11);

        state.close_worker(generation, 7);
        assert_eq!(state.load(7), 0);
        assert_eq!(state.load(8), 5);
    }

    #[test]
    fn zero_token_reservations_close_and_retoken_safely() {
        let mut state = PicRouteState::new();
        let generation = state.generation();
        let first = state.reserve(7, 0);
        let second = state.reserve(7, 0);

        assert_eq!(state.load(7), 0);
        assert!(state.set_tokens(first, 3));
        assert_eq!(state.load(7), 3);
        assert!(state.set_tokens(first, 0));
        assert!(state.set_tokens(second, 0));
        assert_eq!(state.load(7), 0);
        assert_eq!(state.close_once(generation, first), CloseResult::Applied);
        assert_eq!(state.close_once(generation, second), CloseResult::Applied);
        assert!(state.worker_totals.is_empty());
    }

    #[test]
    fn reservation_id_zero_is_invalid() {
        let mut state = PicRouteState::new();
        assert_eq!(
            state.close_once(state.generation(), 0),
            CloseResult::Invalid
        );
    }

    #[test]
    fn burst_scatter_lpt_sees_previous_reservation() {
        let mut state = PicRouteState::new();
        let dir = DirDouble::default();
        let (first_hashes, first_lens) = prep(&["first"]);
        let first = assign_with_reservations(
            PicPolicy::ScatterLpt,
            &first_hashes,
            &first_lens,
            &[0, 1],
            &dir,
            &mut state,
            0,
        );
        let (second_hashes, second_lens) = prep(&["second"]);
        let second = assign_with_reservations(
            PicPolicy::ScatterLpt,
            &second_hashes,
            &second_lens,
            &[0, 1],
            &dir,
            &mut state,
            0,
        );

        assert_eq!(first.per_seg_holder, vec![0]);
        assert_eq!(second.per_seg_holder, vec![1]);
    }

    #[test]
    fn burst_transfer_lpt_sees_previous_reservation() {
        let mut state = PicRouteState::new();
        let dir = DirDouble::default();
        let (first_hashes, first_lens) = prep(&["first"]);
        let first = assign_with_reservations(
            PicPolicy::TransferLpt,
            &first_hashes,
            &first_lens,
            &[0, 1],
            &dir,
            &mut state,
            0,
        );
        let (second_hashes, second_lens) = prep(&["second"]);
        let second = assign_with_reservations(
            PicPolicy::TransferLpt,
            &second_hashes,
            &second_lens,
            &[0, 1],
            &dir,
            &mut state,
            0,
        );

        assert_eq!(first.home, 0);
        assert_eq!(second.home, 1);
    }

    #[test]
    fn all_hit_reserves_only_q() {
        let mut state = PicRouteState::new();
        let mut dir = DirDouble::default();
        let (hashes, lens) = prep(&["hot"]);
        dir.insert(hashes[0], 1);

        let assignment = assign_with_reservations(
            PicPolicy::ScatterLpt,
            &hashes,
            &lens,
            &[0, 1],
            &dir,
            &mut state,
            7,
        );

        assert_eq!(assignment.home, 0);
        assert_eq!(assignment.source_reservation_ids, vec![None]);
        assert!(assignment.home_reservation_id.is_some());
        assert_eq!(state.load(0), 7);
        assert_eq!(state.load(1), 0);
    }

    #[test]
    fn duplicate_miss_reserves_each_dispatch() {
        let mut state = PicRouteState::new();
        let dir = DirDouble::default();
        let hashes = vec![th("cold"), th("cold")];

        let assignment = assign_with_reservations(
            PicPolicy::ScatterRr,
            &hashes,
            &[2, 2],
            &[0, 1],
            &dir,
            &mut state,
            1,
        );

        assert_eq!(assignment.per_seg_holder, vec![0, 0]);
        assert!(assignment.source_reservation_ids[0].is_some());
        assert!(assignment.source_reservation_ids[1].is_some());
        assert_ne!(
            assignment.source_reservation_ids[0],
            assignment.source_reservation_ids[1]
        );
        assert_eq!(state.load(0), 5);
    }

    #[test]
    fn directory_holder_outside_eligible_workers_is_a_miss_for_all_policies() {
        for policy in [
            PicPolicy::DynamicSched,
            PicPolicy::ScatterRr,
            PicPolicy::ScatterLpt,
            PicPolicy::TransferRr,
            PicPolicy::TransferLpt,
            PicPolicy::TransferLocality,
            PicPolicy::ScatterLocality,
        ] {
            let mut state = PicRouteState::new();
            let mut dir = DirDouble::default();
            let hash = th("stale");
            // Directory owner 99 and replica 98 have disappeared/flapped out of
            // ScatterRouter's eligible snapshot; only worker 7 may serve it.
            dir.insert(hash, 99);
            dir.insert_replica(hash, 98);

            let assignment =
                assign_with_reservations(policy, &[hash], &[5], &[7], &dir, &mut state, 3);

            assert_eq!(assignment.home, 7, "{policy:?}");
            assert_eq!(assignment.per_seg_holder, vec![7], "{policy:?}");
            assert!(assignment.source_reservation_ids[0].is_some(), "{policy:?}");
        }
    }

    #[test]
    fn resolve_directory_holder_tiered_priority() {
        // Tier 1 (home holds) > Tier 2 (durable first-class, min-id) > Tier 3
        // (replica-only, min-id), plus miss.
        let seg = th("seg");
        let workers = [3, 4, 5, 6, 7, 8, 9];

        // Tier 2: two first-class holders {3,7}, home 9 not among them -> min 3.
        let mut dir = DirDouble::default();
        dir.insert(seg, 7);
        dir.insert(seg, 3);
        assert_eq!(
            resolve_directory_holder(&dir, seg, Some(9), &workers),
            Some(3),
            "first-class min-id"
        );

        // Tier 1: home 7 is among holders -> route to home (local), NOT min 3.
        assert_eq!(
            resolve_directory_holder(&dir, seg, Some(7), &workers),
            Some(7),
            "home-preferring"
        );

        // Tier 2 beats a lower-id replica: holders = {5:replica, 8:owner}, home 9.
        let mut dir2 = DirDouble::default();
        dir2.insert_replica(seg, 5);
        dir2.insert(seg, 8);
        assert_eq!(
            resolve_directory_holder(&dir2, seg, Some(9), &workers),
            Some(8),
            "durable owner 8 preferred over lower-id replica 5"
        );
        // ...but a replica home still wins tier 1 (local read, no pull).
        assert_eq!(
            resolve_directory_holder(&dir2, seg, Some(5), &workers),
            Some(5),
            "replica home = local hit"
        );

        // Tier 3: only replicas {4,6} -> min replica 4 (last resort).
        let mut dir3 = DirDouble::default();
        dir3.insert_replica(seg, 6);
        dir3.insert_replica(seg, 4);
        assert_eq!(
            resolve_directory_holder(&dir3, seg, Some(9), &workers),
            Some(4),
            "replica-only min-id"
        );

        // Miss: empty holders -> None.
        assert_eq!(
            resolve_directory_holder(&dir3, th("cold"), Some(9), &workers),
            None
        );
    }

    #[test]
    fn transfer_hit_routes_to_home_when_home_holds() {
        // combine_rr_cursor=0 -> home 0. Seg held by {0,2}: home-preferring routes
        // the hit LOCALLY to home 0, not to the remote min holder that .min() gave.
        let mut st = PicRouteState::new();
        let mut dir = DirDouble::default();
        dir.insert(th("shared"), 0);
        dir.insert(th("shared"), 2);
        let (h, l) = prep(&["shared"]);
        let assignment =
            assign_with_reservations(PicPolicy::TransferRr, &h, &l, &[0, 1, 2], &dir, &mut st, 0);
        assert_eq!(assignment.home, 0);
        assert_eq!(
            assignment.per_seg_holder,
            vec![0],
            "hit reads home's local copy"
        );
    }

    #[test]
    fn scatter_hit_prefers_home_over_min() {
        // ScatterRr via dispatcher. Force combine home = 2 (cursor pre-set) so it
        // DIFFERS from the min-id holder. Seg "hot" held by {0,2}: home-preferring
        // routes the hit to home 2 (local), NOT the min-id 0 that .min() would give.
        let mut st = PicRouteState::new();
        st.combine_rr_cursor = 2; // combine_rr over [0,1,2] -> home 2
        let mut dir = DirDouble::default();
        dir.insert(th("hot"), 0);
        dir.insert(th("hot"), 2);
        let (h, l) = prep(&["hot", "cold", "tail"]);
        let a = assign_with_reservations(
            PicPolicy::ScatterRr,
            &h[..2],
            &l[..2],
            &[0, 1, 2],
            &dir,
            &mut st,
            0,
        );
        assert_eq!(a.home, 2, "combine_rr home = 2");
        assert_eq!(
            a.per_seg_holder[0], 2,
            "hit 'hot' routes to home 2 (local), not min 0"
        );
    }

    #[test]
    fn assign_dir_hit_then_miss() {
        // segs ["a","b"], workers [0,1]; dir has b -> 1. a miss->RR(0), b hit->1.
        let mut st = PicRouteState::new();
        let mut dir = DirDouble::default();
        dir.insert(th("b"), 1);
        let (h, l) = prep(&["a", "b"]);
        let got = assign_with_reservations_for_home(
            PicPolicy::ScatterRr,
            &h,
            &l,
            &[0, 1],
            &dir,
            &mut st,
            0,
            Some(&[0]),
        )
        .per_seg_holder;
        assert_eq!(got, vec![0, 1]);
    }

    #[test]
    fn rr_cursor_spreads_across_requests() {
        // Two independent single-miss requests must land on different workers
        // (cursor advances across requests).
        let mut st = PicRouteState::new();
        let dir = DirDouble::default();
        let (h1, l1) = prep(&["req1seg"]);
        let r1 = assign_with_reservations_for_home(
            PicPolicy::ScatterRr,
            &h1,
            &l1,
            &[0, 1, 2],
            &dir,
            &mut st,
            0,
            Some(&[0]),
        )
        .per_seg_holder;
        let (h2, l2) = prep(&["req2seg"]);
        let r2 = assign_with_reservations_for_home(
            PicPolicy::ScatterRr,
            &h2,
            &l2,
            &[0, 1, 2],
            &dir,
            &mut st,
            0,
            Some(&[0]),
        )
        .per_seg_holder;
        assert_eq!(r1[0], 0);
        assert_eq!(
            r2[0], 1,
            "consecutive single-miss requests must not pile on w0"
        );
    }

    #[test]
    fn lpt_balances_and_beats_bad_rr() {
        // Segment byte lengths (built from repeated chars so seg.len() == value).
        // Three big segs (100) collide on the same RR residue class (idx 0,4,8),
        // plus a 90; the rest 10 — an arrangement bad for round-robin, where LPT
        // should be strictly better.
        let lens: [usize; 12] = [100, 10, 10, 10, 100, 10, 10, 10, 100, 90, 10, 10];
        let owned: Vec<String> = lens
            .iter()
            .enumerate()
            .map(|(i, &n)| {
                let mut s = format!("s{:02}", i); // 3 unique bytes
                s.push_str(&"x".repeat(n - s.len()));
                s
            })
            .collect();
        let segs: Vec<&str> = owned.iter().map(|s| s.as_str()).collect();
        let workers = [0u64, 1, 2, 3];

        let makespan = |assigned: &[u64], lens: &[usize]| -> usize {
            let mut load = HashMap::<u64, usize>::new();
            for (i, &w) in assigned.iter().enumerate() {
                *load.entry(w).or_insert(0) += lens[i];
            }
            load.values().copied().max().unwrap_or(0)
        };

        let (h, l) = prep(&segs);
        let mut st_rr = PicRouteState::new();
        let dir = DirDouble::default();
        let rr = assign_with_reservations_for_home(
            PicPolicy::ScatterRr,
            &h,
            &l,
            &workers,
            &dir,
            &mut st_rr,
            0,
            Some(&[0]),
        )
        .per_seg_holder;
        let mut st_lpt = PicRouteState::new();
        let lpt = assign_with_reservations_for_home(
            PicPolicy::ScatterLpt,
            &h,
            &l,
            &workers,
            &dir,
            &mut st_lpt,
            0,
            Some(&[0]),
        )
        .per_seg_holder;

        assert!(
            makespan(&lpt, &lens) < makespan(&rr, &lens),
            "lpt makespan {} should beat rr {}",
            makespan(&lpt, &lens),
            makespan(&rr, &lens)
        );

        // LPT is order-independent: reversing the input keeps the makespan.
        let mut rev_owned = owned.clone();
        rev_owned.reverse();
        let rev: Vec<&str> = rev_owned.iter().map(|s| s.as_str()).collect();
        let mut rev_lens = lens;
        rev_lens.reverse();
        let (rh, rl) = prep(&rev);
        let mut st_rev = PicRouteState::new();
        let lpt_rev = assign_with_reservations_for_home(
            PicPolicy::ScatterLpt,
            &rh,
            &rl,
            &workers,
            &dir,
            &mut st_rev,
            0,
            Some(&[0]),
        )
        .per_seg_holder;
        assert_eq!(makespan(&lpt, &lens), makespan(&lpt_rev, &rev_lens));
    }

    #[test]
    fn lpt_duplicate_miss_keeps_holder_but_bills_each_leg() {
        let mut st = PicRouteState::new();
        let dir = DirDouble::default();
        let h = vec![th("dup"), th("dup"), th("other")];
        let lens = vec![4, 4, 4];
        let got = assign_with_reservations_for_home(
            PicPolicy::ScatterLpt,
            &h,
            &lens,
            &[0, 1],
            &dir,
            &mut st,
            0,
            Some(&[0]),
        )
        .per_seg_holder;

        // Both duplicate legs really dispatch to worker 0: after billing 8
        // tokens there, the distinct third leg must move to worker 1.
        assert_eq!(got, vec![0, 0, 1]);
    }

    #[test]
    fn scatter_lpt_reserves_query_on_home_before_placing_misses() {
        let mut st = PicRouteState::new();
        let dir = DirDouble::default();
        let assignment = assign_with_reservations(
            PicPolicy::ScatterLpt,
            &[th("cold")],
            &[8],
            &[0, 1],
            &dir,
            &mut st,
            100,
        );

        assert_eq!(assignment.home, 0);
        assert_eq!(assignment.per_seg_holder, vec![1]);
    }

    #[test]
    fn scatter_lpt_directory_hit_adds_no_compute_load() {
        let mut st = PicRouteState::new();
        let mut dir = DirDouble::default();
        dir.insert(th("hot"), 0);
        let got = assign_with_reservations_for_home(
            PicPolicy::ScatterLpt,
            &[th("hot"), th("cold")],
            &[100, 1],
            &[0, 1],
            &dir,
            &mut st,
            0,
            Some(&[0]),
        )
        .per_seg_holder;

        assert_eq!(got, vec![0, 0]);
    }

    #[test]
    fn transfer_lpt_hit_to_holder_miss_to_least_reserved_home() {
        let mut dir = DirDouble::default();
        dir.insert(th("remote"), 2);
        let (h, l) = prep(&["remote", "cold"]);
        let mut state = PicRouteState::new();
        let Assignment {
            per_seg_holder: got,
            home,
            ..
        } = assign_with_reservations(
            PicPolicy::TransferLpt,
            &h,
            &l,
            &[0, 1, 2],
            &dir,
            &mut state,
            0,
        );
        assert_eq!(home, 0);
        assert_eq!(got, vec![2, 0]);
    }

    #[test]
    fn transfer_rr_hit_home_collapse_and_advance() {
        // TransferRr via the dispatcher: hits->holder, misses->RR combine home,
        // duplicate-miss collapse, and combine home advances via combine_rr_cursor
        // (NOT the segment rr_cursor) across requests.
        let mut st = PicRouteState::new();
        let mut dir = DirDouble::default();
        dir.insert(th("remote"), 2);
        // req1: combine_rr_cursor 0 -> home 0. "remote" hit->2; two "cold" miss->
        // home 0 (second collapses onto the first).
        let (h, l) = prep(&["remote", "cold", "cold"]);
        let a1 = assign_with_reservations(PicPolicy::TransferRr, &h, &l, &[0, 1, 2], &dir, &mut st, 0);
        assert_eq!(a1.home, 0);
        assert_eq!(a1.per_seg_holder, vec![2, 0, 0]);
        // req2: home advances via combine_rr_cursor -> 1.
        let (h2, l2) = prep(&["fresh"]);
        let a2 = assign_with_reservations(PicPolicy::TransferRr, &h2, &l2, &[0, 1], &dir, &mut st, 0);
        assert_eq!(
            a2.home, 1,
            "combine home must advance via combine_rr_cursor"
        );
        assert_eq!(
            st.rr_cursor, 0,
            "transfer_rr must NOT advance the segment rr_cursor"
        );
    }

    #[test]
    fn locality_home_uses_weighted_eligible_owner_and_replica_hits() {
        let hashes = [th("long"), th("short-a"), th("short-b"), th("ineligible")];
        let lens = [100, 10, 10, 999];
        let mut dir = DirDouble::default();
        dir.insert_replica(hashes[0], 7);
        dir.insert(hashes[1], 8);
        dir.insert(hashes[2], 8);
        dir.insert(hashes[3], 9);

        let assignment = assign_with_reservations(
            PicPolicy::ScatterLocality,
            &hashes,
            &lens,
            &[7, 8],
            &dir,
            &mut PicRouteState::new(),
            0,
        );

        assert_eq!(assignment.home, 7);
    }

    #[test]
    fn locality_home_ties_use_reserved_load_then_worker_order() {
        let dir = DirDouble::default();
        let mut loaded = PicRouteState::new();
        loaded.reserve(8, 1);
        let least_loaded = assign_with_reservations(
            PicPolicy::TransferLocality,
            &[],
            &[],
            &[8, 7],
            &dir,
            &mut loaded,
            0,
        );
        assert_eq!(least_loaded.home, 7);

        let stable = assign_with_reservations(
            PicPolicy::TransferLocality,
            &[],
            &[],
            &[8, 7],
            &dir,
            &mut PicRouteState::new(),
            0,
        );
        assert_eq!(stable.home, 8);
    }

    #[test]
    fn transfer_locality_reuses_foreign_hit_and_reserves_only_global_misses() {
        let hashes = [th("home"), th("foreign")];
        let mut dir = DirDouble::default();
        dir.insert(hashes[0], 7);
        dir.insert(hashes[1], 8);
        let mut state = PicRouteState::new();

        let assignment = assign_with_reservations(
            PicPolicy::TransferLocality,
            &hashes,
            &[100, 10],
            &[7, 8],
            &dir,
            &mut state,
            5,
        );

        assert_eq!(assignment.home, 7);
        assert_eq!(assignment.per_seg_holder, vec![7, 8]);
        assert_eq!(assignment.source_reservation_ids, vec![None, None]);
        assert_eq!(state.load(7), 5);
        assert_eq!(state.load(8), 0);

        let miss = assign_with_reservations(
            PicPolicy::TransferLocality,
            &[hashes[0], hashes[1], th("global-miss")],
            &[100, 10, 17],
            &[7, 8],
            &dir,
            &mut state,
            5,
        );
        assert_eq!(miss.home, 7);
        assert_eq!(miss.per_seg_holder, vec![7, 8, 7]);
        assert_eq!(&miss.source_reservation_ids[..2], &[None, None]);
        assert!(miss.source_reservation_ids[2].is_some());
        assert_eq!(state.load(7), 27);
        assert_eq!(state.load(8), 0);
    }

    #[test]
    fn scatter_locality_keeps_remote_hits_and_lpt_miss_placement() {
        let hashes = [th("home"), th("remote"), th("long-miss"), th("short-miss")];
        let mut dir = DirDouble::default();
        dir.insert(hashes[0], 7);
        dir.insert(hashes[1], 8);
        let mut state = PicRouteState::new();

        let assignment = assign_with_reservations(
            PicPolicy::ScatterLocality,
            &hashes,
            &[100, 10, 20, 5],
            &[7, 8],
            &dir,
            &mut state,
            3,
        );

        assert_eq!(assignment.home, 7);
        assert_eq!(assignment.per_seg_holder, vec![7, 8, 8, 7]);
        assert_eq!(assignment.source_reservation_ids[0], None);
        assert_eq!(assignment.source_reservation_ids[1], None);
        assert!(assignment.source_reservation_ids[2].is_some());
        assert!(assignment.source_reservation_ids[3].is_some());
        assert_eq!(state.load(7), 8);
        assert_eq!(state.load(8), 20);
    }

    #[test]
    fn transfer_lpt_empty_workers() {
        let mut st = PicRouteState::new();
        let dir = DirDouble::default();
        let (h, l) = prep(&["a"]);
        let Assignment {
            per_seg_holder: got,
            home,
            ..
        } = assign_with_reservations(PicPolicy::TransferLpt, &h, &l, &[], &dir, &mut st, 0);
        assert!(got.is_empty());
        assert_eq!(home, 0);
    }
}
