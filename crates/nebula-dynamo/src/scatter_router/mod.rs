// SPDX-FileCopyrightText: Copyright (c) 2024-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Distributed PIC (Position-Independent Cache) scatter router.
//!
//! `policy` holds the pure assignment/policy logic (a faithful port of the
//! sglang router's `pic.rs`). [`ScatterRouter`] is the `Operator` that consumes
//! it: it sits in the frontend pipeline just BEFORE `PrefillRouter`, gated
//! per-request on `extra_args.pic_segments` and deployment-wide on a PIC
//! `--router-mode` (e.g. `pic_scatter_lpt`).
//!
//! This module ships the scatter FAN-OUT plus COMBINE: requests without local PIC
//! segments pass through unchanged; marked local spans alone are assigned to
//! prefill workers. It batches same-worker
//! scatter sub-requests, then dispatches the combine leg —
//! the FULL original prompt pinned to the combine `home` (`prefill_worker_id`)
//! with the admitted-leg `pic_combine` list attached — through `next` (the
//! `PrefillRouter` does the pinned prefill + bootstrap + decode). The per-home
//! in-flight permit is held until prefill completes or failed work is reconciled.

mod control_plane;
mod dynamic_cache;
pub(crate) mod integration;
use dynamo_llm::kv_router::extension::PrefillObserver;
#[cfg(test)]
use dynamo_llm::kv_router::extension::PrefillResponseObserver;
pub(crate) use integration::PicPrefillPlugin;
use integration::PrefillStateExt;
pub use nebula_core::policy;

use std::collections::{HashMap, HashSet};
use std::sync::{Arc, Mutex};
use std::time::{SystemTime, UNIX_EPOCH};

use anyhow::Result;
use futures::StreamExt;
use tokio::sync::{OwnedSemaphorePermit, Semaphore};

use dynamo_runtime::{
    pipeline::{
        AsyncEngineContextProvider, Context, ManyOut, Operator,
        PipelineError, PushRouter, RouterMode, ServerStreamingEngine, SingleIn, async_trait,
    },
    protocols::annotated::Annotated,
};

use dynamo_llm::{
    kv_router::PrefillRouter,
    protocols::common::llm_backend::{LLMEngineOutput, PreprocessedRequest},
};

use control_plane::PicWorkClose;
pub(crate) use control_plane::{
    PIC_COMBINE_RECONCILE_KEY, PicCombineReconcileGuard, PicLoadAck, PicLoadEngine,
    pic_scatter_handle_leaf,
};
use nebula_core::directory::PicResidencyDirectory;
use nebula_core::feedback::CacheFeedback;
pub use nebula_core::protocol::PicLoadMeta;
use nebula_core::protocol::{directory_trace_payload, plan_fanout};
pub use policy::{Assignment, PicDir, PicPolicy, PicRouteState};
use policy::{
    CloseResult, assign_with_reservations_for_home, locality_home_order, pic_load_trace_enabled,
};

/// Default cap on in-flight combines per home worker (env `PIC_MAX_COMBINE_INFLIGHT`).
const DEFAULT_MAX_COMBINE_INFLIGHT: usize = 8;

/// A scatter leg only enters the combine gate after its worker has positively
/// ACKed local scheduler admission. This bounds worker loss/discovery races
/// without waiting for the scatter prefill itself to finish.
const SCATTER_ADMISSION_TIMEOUT: std::time::Duration = std::time::Duration::from_secs(2);
const PIC_WORK_CLOSE_ATTEMPT_TIMEOUT: std::time::Duration = std::time::Duration::from_secs(2);
const PIC_WORK_CLOSE_RETRY_DELAY: std::time::Duration = std::time::Duration::from_millis(100);

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum AdmissionOutcome {
    Admitted,
    Rejected,
    Unknown,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum LegState {
    Planned,
    Attempted,
    Admitted,
    Rejected,
    Unknown,
    Cancelled,
}

struct LegReservation {
    source_id: Option<u64>,
    tokens: u64,
    state: LegState,
    reconcile: Option<PicWorkClose>,
}

struct RequestReservations {
    generation: u64,
    home_id: u64,
    q_tokens: u64,
    fallback_tokens: u64,
    combine_will_dispatch: bool,
    legs: Vec<LegReservation>,
}

fn close_owned(route: &mut PicRouteState, generation: u64, reservation_id: u64) {
    assert!(matches!(
        route.close_once(generation, reservation_id),
        CloseResult::Applied | CloseResult::Duplicate
    ));
}

impl RequestReservations {
    fn new(generation: u64, home_id: u64, q_tokens: u64, legs: Vec<(Option<u64>, u64)>) -> Self {
        Self {
            generation,
            home_id,
            q_tokens,
            fallback_tokens: 0,
            combine_will_dispatch: true,
            legs: legs
                .into_iter()
                .map(|(source_id, tokens)| LegReservation {
                    source_id,
                    tokens,
                    state: LegState::Planned,
                    reconcile: None,
                })
                .collect(),
        }
    }

    fn mark_attempted(request: &Arc<Mutex<Self>>, leg_index: usize) {
        let mut request = request.lock().unwrap();
        let leg = request.legs.get_mut(leg_index).expect("PIC admission leg");
        assert_eq!(leg.state, LegState::Planned, "PIC leg attempted once");
        leg.state = LegState::Attempted;
    }

    fn classify(
        request: &Arc<Mutex<Self>>,
        route: &Arc<Mutex<PicRouteState>>,
        leg_index: usize,
        outcome: AdmissionOutcome,
    ) {
        let reconcile = {
            let mut request = request.lock().unwrap();
            let leg = request.legs.get(leg_index).expect("PIC admission leg");
            if leg.state != LegState::Attempted {
                return;
            }

            let source_id = leg.source_id;
            let tokens = leg.tokens;
            if outcome == AdmissionOutcome::Admitted {
                request.legs[leg_index].state = LegState::Admitted;
                request.legs[leg_index].reconcile.take();
                return;
            }

            let fallback_tokens = request
                .fallback_tokens
                .checked_add(tokens)
                .expect("PIC fallback token overflow");
            let home_tokens = request
                .q_tokens
                .checked_add(fallback_tokens)
                .expect("PIC home token overflow");
            let mut route = route.lock().unwrap();
            if outcome == AdmissionOutcome::Rejected
                && let Some(source_id) = source_id
            {
                close_owned(&mut route, request.generation, source_id);
            }
            request.legs[leg_index].state = match outcome {
                AdmissionOutcome::Rejected => LegState::Rejected,
                AdmissionOutcome::Unknown => LegState::Unknown,
                AdmissionOutcome::Admitted => unreachable!(),
            };
            request.fallback_tokens = fallback_tokens;
            if request.combine_will_dispatch {
                let _ = route.set_tokens(request.home_id, home_tokens);
            }
            request.legs[leg_index]
                .reconcile
                .take()
                .filter(|_| outcome == AdmissionOutcome::Unknown)
        };
        if let Some(reconcile) = reconcile {
            reconcile.spawn();
        }
    }
}

struct PlanningGuard {
    request: Arc<Mutex<RequestReservations>>,
    route: Arc<Mutex<PicRouteState>>,
    armed: bool,
}

impl PlanningGuard {
    fn new(request: Arc<Mutex<RequestReservations>>, route: Arc<Mutex<PicRouteState>>) -> Self {
        Self {
            request,
            route,
            armed: true,
        }
    }

    fn mark_combine_attempted(&mut self) {
        self.armed = false;
    }
}

impl Drop for PlanningGuard {
    fn drop(&mut self) {
        if !self.armed {
            return;
        }
        let mut request = self.request.lock().unwrap();
        request.combine_will_dispatch = false;
        let mut route = self.route.lock().unwrap();
        let generation = request.generation;
        for leg in &mut request.legs {
            if leg.state != LegState::Planned {
                continue;
            }
            if let Some(source_id) = leg.source_id {
                close_owned(&mut route, generation, source_id);
            }
            leg.reconcile.take();
            leg.state = LegState::Cancelled;
        }
        close_owned(&mut route, request.generation, request.home_id);
    }
}

fn classify_admission_ack(is_error: bool, admitted: Option<bool>) -> AdmissionOutcome {
    match (is_error, admitted) {
        (false, Some(true)) => AdmissionOutcome::Admitted,
        (false, Some(false)) => AdmissionOutcome::Rejected,
        _ => AdmissionOutcome::Unknown,
    }
}

fn classify_admission_error(error: &anyhow::Error) -> AdmissionOutcome {
    if error.chain().any(|cause| {
        cause
            .downcast_ref::<PipelineError>()
            .is_some_and(|error| matches!(error, PipelineError::TargetGoneBeforeDispatch { .. }))
    }) {
        AdmissionOutcome::Rejected
    } else {
        AdmissionOutcome::Unknown
    }
}

fn spawn_admission_owner(
    request: Arc<Mutex<RequestReservations>>,
    route: Arc<Mutex<PicRouteState>>,
    leg_index: usize,
    admission: impl std::future::Future<Output = AdmissionOutcome> + Send + 'static,
) -> tokio::task::JoinHandle<bool> {
    RequestReservations::mark_attempted(&request, leg_index);
    tokio::spawn(async move {
        let outcome = admission.await;
        RequestReservations::classify(&request, &route, leg_index, outcome);
        outcome == AdmissionOutcome::Admitted
    })
}

/// Immutable directory view used for one assignment so the trace records the
/// exact holder sets the policy consulted.
struct AssignmentDirectory(HashMap<u64, HashMap<u64, bool>>);

impl AssignmentDirectory {
    fn capture(dir: &PicResidencyDirectory, seg_hashes: &[u64]) -> Self {
        Self(dir.snapshot_hashes(seg_hashes))
    }

    fn holder_sets(&self, seg_hashes: &[u64]) -> Vec<Vec<u64>> {
        seg_hashes
            .iter()
            .map(|hash| {
                let mut holders: Vec<_> = self
                    .0
                    .get(hash)
                    .into_iter()
                    .flatten()
                    .map(|(&id, _)| id)
                    .collect();
                holders.sort_unstable();
                holders
            })
            .collect()
    }
}

impl PicDir for AssignmentDirectory {
    fn holders_with_flags(&self, seg_token_hash: u64) -> HashMap<u64, bool> {
        self.0.get(&seg_token_hash).cloned().unwrap_or_default()
    }
}

pub(crate) fn pic_reservable_workers(available: &[u64], raw_workers: &HashSet<u64>) -> Vec<u64> {
    let mut workers: Vec<_> = available
        .iter()
        .copied()
        .filter(|worker| raw_workers.contains(worker))
        .collect();
    workers.sort_unstable();
    workers
}

fn reserve_available_homes(
    homes: &[(u64, Arc<Semaphore>)],
) -> Vec<(u64, tokio::sync::OwnedSemaphorePermit)> {
    homes
        .iter()
        .filter_map(|(home, sem)| sem.clone().try_acquire_owned().ok().map(|p| (*home, p)))
        .collect()
}

fn try_locality_home(
    homes: &[(u64, Arc<Semaphore>)],
    held: Option<(u64, OwnedSemaphorePermit)>,
) -> Option<(u64, OwnedSemaphorePermit)> {
    for (home, sem) in homes {
        if held.as_ref().is_some_and(|(worker, _)| worker == home) {
            return held;
        }
        if let Ok(permit) = sem.clone().try_acquire_owned() {
            return Some((*home, permit));
        }
    }
    None
}

/// Wait for a home permit, or for the processed discovery snapshot to change.
async fn wait_home_capacity(
    homes: Vec<(u64, Arc<Semaphore>)>,
    raw_processed: &mut tokio::sync::watch::Receiver<()>,
) -> Result<Option<(u64, OwnedSemaphorePermit)>> {
    let waits = homes.into_iter().map(|(home, sem)| {
        Box::pin(async move { sem.acquire_owned().await.map(|permit| (home, permit)) })
    });
    tokio::select! {
        (admitted, _, _) = futures::future::select_all(waits) => Ok(Some(admitted?)),
        changed = raw_processed.changed() => {
            changed?;
            Ok(None)
        }
    }
}

/// PIC scatter router. A forward-only `Operator` sibling to `PrefillRouter`,
/// inserted immediately before it in the pipeline. Non-PIC requests (no
/// `pic_segments` in `extra_args`) pass straight through to `next`.
///
/// PIC requests are fanned out to distributed prefill workers per the
/// `policy`/`dir` assignment, then combined on a `home` worker under a per-home
/// in-flight cap.
pub struct ScatterRouter {
    /// Prefill chooser reused for the scatter fan-out. Rather than duplicate
    /// endpoint discovery + client construction, the scatter path borrows the
    /// live simple prefill `PushRouter` this router already built and keeps warm
    /// (via [`PrefillRouter::simple_prefill_push_router`]). `None` while the
    /// prefill router is not-yet-activated / KV / disabled → pass-through.
    prefill_chooser: Arc<PrefillRouter>,
    /// Live segment-residency directory (`seg_token_hash -> holders`), queried
    /// via `assign_with_reservations_for_home(...)` to place segments / pick the combine home.
    dir: Arc<PicResidencyDirectory>,
    /// Which PIC variant to run (drives `assign_with_reservations_for_home(...)`).
    policy: PicPolicy,
    /// Cross-request routing state and outstanding PIC reservations.
    state: Arc<Mutex<PicRouteState>>,
    /// Raw-discovery snapshot processed by the worker watcher. Reservations
    /// intersect fault-detection availability with this set while holding its
    /// lock, so a coalesced raw add/remove cannot create uncloseable work.
    raw_workers: Arc<Mutex<HashSet<u64>>>,
    /// Versioned notification that the reservable raw snapshot has been processed.
    raw_processed: tokio::sync::watch::Receiver<()>,
    /// Serializes admission, assignment, and home reservation.
    planning_gate: tokio::sync::Mutex<()>,
    router_connection_id: u64,
    /// Per-home-worker in-flight combine semaphores, created lazily; a permit is
    /// acquired before the fan-out and held until prefill completes or failed
    /// work is reconciled (see [`PicCombineReconcileGuard`]).
    home_sems: Mutex<HashMap<u64, Arc<Semaphore>>>,
    /// Max in-flight combines per home worker (`PIC_MAX_COMBINE_INFLIGHT`).
    cap: usize,
    scatter_batch:
        Arc<tokio::sync::OnceCell<PushRouter<serde_json::Value, Annotated<serde_json::Value>>>>,
}

/// Build the combine request from the original PIC request: the FULL prompt is
/// left unchanged (all segments incl. the query Q), the request is pinned to the
/// combine `home` via `routing.prefill_worker_id`, and the planned
/// `pic_combine` list is inserted into `extra_args` (other keys — `pic_segments`,
/// `seg_token_hashes`, ... — are preserved). Pure/mock-free so the pin +
/// `pic_combine` attachment is unit-testable WITHOUT a real `PushRouter`/`next`
/// (mirrors the `plan_fanout` seam).
fn build_combine_request(
    mut req: PreprocessedRequest,
    assignment: &Assignment,
    router_connection_id: u64,
    pic_combine: Vec<serde_json::Value>,
    cache_feedback: Option<CacheFeedback>,
) -> PreprocessedRequest {
    req.routing_mut().prefill_worker_id = Some(assignment.home);
    let mut extra = match req.extra_args.take() {
        Some(serde_json::Value::Object(m)) => m,
        _ => serde_json::Map::new(),
    };
    // Keep the empty list as an internal combine marker: if every scatter
    // admission fails, the home still computes the full prompt and must count
    // that work in the same combine lifecycle.
    extra.insert(
        "pic_combine".to_string(),
        serde_json::Value::Array(pic_combine),
    );
    let mut load_meta = serde_json::to_value(PicLoadMeta {
        router_connection_id,
        generation: assignment.generation,
        reservation_id: assignment
            .home_reservation_id
            .expect("non-empty PIC assignment has a home reservation"),
        closed_frontier: assignment.closed_frontier,
    })
    .expect("PIC load metadata is serializable");
    if let Some(feedback) = cache_feedback {
        load_meta["cache_feedback"] =
            serde_json::to_value(feedback).expect("cache feedback is serializable");
    }
    extra.insert("pic_load_meta".to_string(), load_meta);
    req.extra_args = Some(serde_json::Value::Object(extra));
    req
}

impl ScatterRouter {
    /// Construct a scatter router over `dir` running `policy`, reusing
    /// `prefill_chooser` for the fan-out prefill client. `cap` is read from
    /// `PIC_MAX_COMBINE_INFLIGHT` (default [`DEFAULT_MAX_COMBINE_INFLIGHT`]).
    pub fn new(
        dir: Arc<PicResidencyDirectory>,
        policy: PicPolicy,
        prefill_chooser: Arc<PrefillRouter>,
        raw_workers: Arc<Mutex<HashSet<u64>>>,
        raw_processed: tokio::sync::watch::Receiver<()>,
        router_connection_id: u64,
    ) -> Arc<Self> {
        let cap = std::env::var("PIC_MAX_COMBINE_INFLIGHT")
            .ok()
            .and_then(|v| v.parse::<usize>().ok())
            .filter(|&c| c > 0)
            .unwrap_or(DEFAULT_MAX_COMBINE_INFLIGHT);
        let state = prefill_chooser.pic_route_state();
        Arc::new(Self {
            prefill_chooser,
            dir,
            policy,
            state,
            raw_workers,
            raw_processed,
            planning_gate: tokio::sync::Mutex::new(()),
            router_connection_id,
            home_sems: Mutex::new(HashMap::new()),
            scatter_batch: Arc::new(tokio::sync::OnceCell::new()),
            cap,
        })
    }
}

#[async_trait]
impl
    Operator<
        SingleIn<PreprocessedRequest>,
        ManyOut<Annotated<LLMEngineOutput>>,
        SingleIn<PreprocessedRequest>,
        ManyOut<Annotated<LLMEngineOutput>>,
    > for ScatterRouter
{
    async fn generate(
        &self,
        request: SingleIn<PreprocessedRequest>,
        next: ServerStreamingEngine<PreprocessedRequest, Annotated<LLMEngineOutput>>,
    ) -> Result<ManyOut<Annotated<LLMEngineOutput>>> {
        let (mut req, context) = request.into_parts();

        // Parse the per-segment ranges. Absent -> non-PIC: forward verbatim
        // (mirror PrefillRouter's fallthrough).
        let segments: Option<Vec<(usize, usize)>> = req
            .extra_args
            .as_ref()
            .and_then(|v| v.get("pic_segments"))
            .and_then(|v| serde_json::from_value(v.clone()).ok());
        let Some(segments) = segments else {
            return next.generate(context.map(|_| req)).await;
        };

        let n = segments.len();

        let roles: Option<Vec<String>> = req.extra_args.as_ref()
            .and_then(|v| v.get("pic_segment_roles"))
            .filter(|v| !v.is_null())
            .map(|v| serde_json::from_value(v.clone()))
            .transpose()?;
        if let Some(roles) = &roles {
            anyhow::ensure!(roles.len() == n && roles.iter().enumerate().all(|(i, role)|
                role == "chunk" || role == "global" || role == "system" && i == 0 || role == "query" && i == n-1),
                "invalid pic_segment_roles");
        }

        // Per-segment token hashes (directory key), one per segment.
        let seg_hashes: Vec<u64> = req
            .extra_args
            .as_ref()
            .and_then(|v| v.get("seg_token_hashes"))
            .and_then(|v| serde_json::from_value(v.clone()).ok())
            .unwrap_or_default();
        if seg_hashes.len() != n {
            tracing::warn!(
                "scatter: seg_token_hashes len {} != pic_segments len {}; falling through",
                seg_hashes.len(),
                n
            );
            return next.generate(context.map(|_| req)).await;
        }

        let cacheable: Vec<bool> = req.extra_args.as_ref()
            .and_then(|v| v.get("pic_segment_cacheable"))
            .map(|v| serde_json::from_value(v.clone())).transpose()?
            .ok_or_else(|| anyhow::anyhow!("PIC segments require local/global cacheability flags"))?;
        anyhow::ensure!(cacheable.len() == n, "PIC cacheability flags must match segment ranges");
        anyhow::ensure!(segments.iter().all(|&(start,end)| start < end && end <= req.token_ids.len()),
            "PIC segment range is outside the prompt");
        anyhow::ensure!(segments.first().map_or(req.token_ids.is_empty(), |&(s,_)| s == 0)
            && segments.last().map_or(req.token_ids.is_empty(), |&(_,e)| e == req.token_ids.len())
            && segments.windows(2).all(|pair| pair[0].1 == pair[1].0),
            "PIC segment ranges must cover the complete prompt");
        if let Some(roles) = &roles {
            anyhow::ensure!(roles.iter().zip(&cacheable).all(|(role,local)|
                !*local || role == "chunk" || role == "system"), "global/query segments cannot be cacheable");
        }
        let segment_indices: Vec<_> = (0..n).filter(|&i| cacheable[i]).collect();
        if segment_indices.is_empty() {
            return next.generate(context.map(|_| req)).await;
        }
        let query_tokens = segments.iter().zip(&cacheable)
            .filter(|(_,local)| !**local).map(|(&(start,end),_)| end-start).sum();
        let all_segments = segments;
        let segments: Vec<_> = segment_indices.iter().map(|&i| all_segments[i]).collect();
        let seg_hashes: Vec<_> = segment_indices.iter().map(|&i| seg_hashes[i]).collect();
        let k = segments.len();
        let seg_lens: Vec<usize> = segments.iter().map(|(s,e)| e-s).collect();

        // Defensive: prefill router not yet activated (or KV / disabled), so no
        // simple prefill client to fan out through. Fall through rather than fail.
        let Some(prefill) = self.prefill_chooser.simple_prefill_push_router() else {
            tracing::warn!("scatter: prefill router not activated; falling through to next");
            return next.generate(context.map(|_| req)).await;
        };

        let trace_enabled = pic_load_trace_enabled();
        // Include all admission waits in the existing decision-to-dispatch trace.
        let decision_unix_ms = if trace_enabled {
            u64::try_from(
                SystemTime::now()
                    .duration_since(UNIX_EPOCH)
                    .unwrap_or_default()
                    .as_millis(),
            )
            .unwrap_or(u64::MAX)
        } else {
            0
        };
        let mut availability = prefill.client.instance_avail_watcher();
        // Subscribe before reading eligibility so a completed update cannot be lost.
        let mut raw_processed = self.raw_processed.clone();
        raw_processed.borrow_and_update();
        let engine_context = context.context();
        let keep_wake_permit = self.policy == PicPolicy::TransferLocality;
        let mut locality_permit = None;
        let assigned = loop {
            if engine_context.is_stopped() || engine_context.is_killed() {
                anyhow::bail!("PIC combine admission cancelled");
            }
            let planning_gate = self.planning_gate.lock().await;
            let mut waiting_homes = None;
            let assigned = {
                let available = prefill.client.instance_ids_avail();
                // Lock order shared with the raw watcher: raw_workers -> PicRouteState.
                // Recheck after every await, holding raw discovery through reservation.
                let raw_workers = self
                    .raw_workers
                    .lock()
                    .unwrap_or_else(std::sync::PoisonError::into_inner);
                let workers = pic_reservable_workers(&available, &raw_workers);
                if workers.is_empty() {
                    None
                } else {
                    let mut homes: Vec<_> = {
                        let mut sems = self.home_sems.lock().unwrap();
                        workers
                            .iter()
                            .map(|&home| {
                                let sem = sems
                                    .entry(home)
                                    .or_insert_with(|| Arc::new(Semaphore::new(self.cap)))
                                    .clone();
                                (home, sem)
                            })
                            .collect()
                    };
                    let observed_dir = (trace_enabled || self.policy == PicPolicy::DynamicSched)
                        .then(|| AssignmentDirectory::capture(&self.dir, &seg_hashes[..k]));
                    let mut state = self.state.lock().unwrap();
                    let mut permits = Vec::new();
                    let saturated = if keep_wake_permit {
                        let ordered = locality_home_order(
                            &seg_hashes[..k],
                            &seg_lens,
                            &workers,
                            &*self.dir,
                            &state,
                        );
                        homes.sort_by_key(|(home, _)| ordered.iter().position(|w| w == home));
                        locality_permit = try_locality_home(&homes, locality_permit.take());
                        locality_permit.is_none()
                    } else {
                        // Hold candidate slots while planning; waiters also acquire permits.
                        permits = reserve_available_homes(&homes);
                        permits.is_empty()
                    };
                    if saturated {
                        waiting_homes = Some(homes);
                        None
                    } else {
                        let candidates: Vec<_> = if let Some((home, _)) = locality_permit.as_ref() {
                            vec![*home]
                        } else {
                            permits.iter().map(|(home, _)| *home).collect()
                        };
                        let assignment = {
                            let open_before = state.open_len();
                            let assignment = if let Some(observed_dir) = observed_dir.as_ref() {
                                assign_with_reservations_for_home(
                                    self.policy,
                                    &seg_hashes[..k],
                                    &seg_lens,
                                    &workers,
                                    observed_dir,
                                    &mut state,
                                    query_tokens,
                                    Some(&candidates),
                                )
                            } else {
                                assign_with_reservations_for_home(
                                    self.policy,
                                    &seg_hashes[..k],
                                    &seg_lens,
                                    &workers,
                                    &*self.dir,
                                    &mut state,
                                    query_tokens,
                                    Some(&candidates),
                                )
                            };
                            if trace_enabled {
                                tracing::info!(
                                    "PIC_LOAD_V1 event=assignment policy={:?} generation={} home={} home_reservation_id={} source_reservations={} open_before={} open_after={}",
                                    self.policy,
                                    assignment.generation,
                                    assignment.home,
                                    assignment
                                        .home_reservation_id
                                        .expect("non-empty PIC assignment has a home reservation"),
                                    assignment.source_reservation_ids.iter().flatten().count(),
                                    open_before,
                                    state.open_len(),
                                );
                            }
                            let worker_reserved_tokens = if trace_enabled {
                                workers
                                    .iter()
                                    .map(|&worker| (worker, state.load(worker)))
                                    .collect()
                            } else {
                                Vec::new()
                            };
                            (assignment, worker_reserved_tokens)
                        };
                        let (assignment, worker_reserved_tokens) = assignment;
                        let directory_holders = observed_dir
                            .map(|dir| dir.holder_sets(&seg_hashes[..k]))
                            .unwrap_or_default();
                        let permit = if let Some((_, permit)) = locality_permit.take() {
                            permit
                        } else {
                            let selected = permits
                                .iter()
                                .position(|(home, _)| *home == assignment.home)
                                .expect("assigned home holds capacity");
                            permits.swap_remove(selected).1
                        };
                        Some((
                            workers,
                            assignment,
                            directory_holders,
                            worker_reserved_tokens,
                            decision_unix_ms,
                            permit,
                        ))
                    }
                }
            };
            drop(planning_gate);
            let Some(homes) = waiting_homes else {
                break assigned;
            };
            // Release planning locks while waiting; keep an acquired locality permit.
            tokio::select! {
                admitted = wait_home_capacity(homes, &mut raw_processed) => {
                    let admitted = admitted?;
                    if keep_wake_permit {
                        locality_permit = admitted;
                    }
                }
                changed = availability.changed() => {
                    changed?;
                }
                _ = futures::future::select(engine_context.stopped(), engine_context.killed()) => {
                    anyhow::bail!("PIC combine admission cancelled");
                }
            }
        };
        let Some((
            workers,
            assignment,
            directory_holders,
            worker_reserved_tokens,
            decision_unix_ms,
            permit,
        )) = assigned
        else {
            anyhow::bail!("No eligible workers available for PIC scatter");
        };
        let request_reservations = Arc::new(Mutex::new(RequestReservations::new(
            assignment.generation,
            assignment
                .home_reservation_id
                .expect("non-empty PIC assignment has a home reservation"),
            u64::try_from(query_tokens).expect("PIC query token count exceeds u64"),
            assignment
                .source_reservation_ids
                .iter()
                .copied()
                .zip(seg_lens.iter().map(|&tokens| {
                    u64::try_from(tokens).expect("PIC segment token count exceeds u64")
                }))
                .collect(),
        )));
        let (model, namespace) = self.prefill_chooser.scope();
        {
            let mut request = request_reservations.lock().unwrap();
            for (i, source_id) in assignment.source_reservation_ids.iter().enumerate() {
                let Some(source_id) = source_id else {
                    continue;
                };
                request.legs[i].reconcile = Some(PicWorkClose::new(
                    model.to_string(),
                    namespace.to_string(),
                    self.router_connection_id,
                    assignment.generation,
                    *source_id,
                    assignment.per_seg_holder[i],
                    assignment.closed_frontier,
                    self.state.clone(),
                    prefill.client.clone(),
                ));
            }
        }
        let mut planning_guard =
            PlanningGuard::new(request_reservations.clone(), self.state.clone());
        let home = assignment.home;
        if !pic_load_trace_enabled() {
            tracing::info!(
                ?workers,
                per_seg_holder = ?assignment.per_seg_holder,
                home,
                "scatter: assigned segments to prefill holders"
            );
        }

        let cache = self.prefill_chooser.pic_dynamic_cache();
        let cache_feedback = cache.as_ref().map(|cache| {
            cache.feedback(
                &req,
                &all_segments,
                &cacheable,
                roles.as_deref(),
                &segments,
                &seg_hashes,
                &workers,
                &self.dir,
                home,
            )
        });

        // Pure decision: one sub-request per scattered seg (rooms from rand).
        let (mut subs, mut pic_combine) = plan_fanout(
            &req.token_ids,
            &segments,
            &seg_hashes,
            &segment_indices,
            roles.as_deref(),
            &assignment,
            self.router_connection_id,
            || rand::random_range(0..=i64::MAX.cast_unsigned()),
        );
        // Only confirmed home hits omit their source RPC. Cold home legs keep
        // their source reservation and the ordinary scatter lifecycle.
        if self.policy == PicPolicy::DynamicSched {
            for (i, item) in pic_combine.iter_mut().enumerate() {
                if assignment.per_seg_holder[i] == home
                    && assignment.source_reservation_ids[i].is_none()
                {
                    item["inline_local"] = true.into();
                }
            }
        }
        if pic_load_trace_enabled() {
            tracing::info!(
                "PIC_DIRECTORY_V1 {}",
                directory_trace_payload(
                    self.router_connection_id,
                    self.dir.mode(),
                    &assignment,
                    &seg_hashes[..k],
                    &seg_lens,
                    &workers,
                    &directory_holders,
                    &worker_reserved_tokens,
                    &pic_combine,
                    decision_unix_ms,
                )
            );
        }

        // Keep the full segment table for combine, not in each scatter clone.
        let combine_args = req.extra_args.take();
        let scatter_request = |(tokens, extra): (Vec<u32>, serde_json::Value)| {
            let mut sub = req.clone();
            sub.token_ids = tokens.into();
            sub.extra_args = Some(extra);
            sub
        };
        // Batch only this prompt's same-worker legs; each keeps its reservation owner.
        let mut groups: HashMap<u64, Vec<_>> = HashMap::new();
        for (i, item) in pic_combine.iter().enumerate() {
            if item["inline_local"] != true {
                groups.entry(assignment.per_seg_holder[i]).or_default().push(i);
            }
        }
        let mut batched_admissions = HashMap::new();
        for (holder, indices) in groups.into_iter().filter(|(_, legs)| legs.len() > 1) {
            let mut pending = Vec::with_capacity(indices.len());
            let mut requests = Vec::with_capacity(indices.len());
            for index in indices {
                let (tx, rx) = tokio::sync::oneshot::channel();
                pending.push(Some(tx));
                batched_admissions.insert(index, rx);
                requests.push(scatter_request(std::mem::take(&mut subs[index])));
            }
            let batch_client = self.scatter_batch.clone();
            let generate_client = prefill.client.clone();
            let namespace = namespace.to_string();
            tokio::spawn(async move {
                let result = tokio::time::timeout(SCATTER_ADMISSION_TIMEOUT, async {
                    let router = batch_client
                        .get_or_try_init(|| async {
                            let component = generate_client
                                .endpoint
                                .component()
                                .namespace()
                                .component("backend")?;
                            let client = component
                                .endpoint(pic_scatter_handle_leaf(&namespace))
                                .client()
                                .await?;
                            PushRouter::from_client_no_fault_detection(
                                client,
                                RouterMode::RoundRobin,
                            )
                            .await
                        })
                        .await?;
                    let payload = serde_json::json!({"op": "scatter_batch", "requests": requests});
                    let mut stream = router.direct(Context::new(payload), holder).await?;
                    while let Some(ack) = stream.next().await {
                        let Some(data) = ack.data.as_ref().filter(|_| !ack.is_error()) else {
                            continue;
                        };
                        let Some(slot) = data
                            .get("slot")
                            .and_then(serde_json::Value::as_u64)
                            .and_then(|slot| usize::try_from(slot).ok())
                        else {
                            continue;
                        };
                        if let Some(sender) = pending.get_mut(slot).and_then(Option::take) {
                            let _ = sender.send(classify_admission_ack(
                                false,
                                data.get("admitted").and_then(serde_json::Value::as_bool),
                            ));
                        }
                    }
                    Ok::<_, anyhow::Error>(())
                })
                .await;
                let unresolved = match result {
                    Ok(Err(error)) => {
                        tracing::warn!(?error, holder, "scatter batch admission failed");
                        classify_admission_error(&error)
                    }
                    Err(_) => {
                        tracing::warn!(holder, "scatter batch admission timed out");
                        AdmissionOutcome::Unknown
                    }
                    Ok(Ok(())) => AdmissionOutcome::Unknown,
                };
                for sender in pending.into_iter().flatten() {
                    let _ = sender.send(unresolved);
                }
            });
        }

        // Admit all scatter sub-requests concurrently. The first stream item is a
        // dispatch-only ACK from PrefillWorkerHandler, not completion of the
        // prefill. We spawn every leg's admission owner (keeping the reservation
        // ledger intact) but do NOT wait on them — the combine request dispatches
        // concurrently below. A leg that never delivers is caught by the engine's
        // short data-deadline local-recompute backstop.
        let admission_handles: Vec<_> = subs
            .into_iter()
            .enumerate()
            .filter(|(i, _)| pic_combine[*i]["inline_local"] != true)
            .map(|(i, segment)| {
                if let Some(admission) = batched_admissions.remove(&i) {
                    return spawn_admission_owner(
                        request_reservations.clone(),
                        self.state.clone(),
                        i,
                        async move { admission.await.unwrap_or(AdmissionOutcome::Unknown) },
                    );
                }
                let holder = assignment.per_seg_holder[i];
                let sub = Context::new(scatter_request(segment));
                let prefill = prefill.clone();
                let admission = async move {
                    match tokio::time::timeout(SCATTER_ADMISSION_TIMEOUT, async {
                        let mut stream = prefill.direct(sub, holder).await?;
                        let Some(ack) = stream.next().await else {
                            return Ok::<AdmissionOutcome, anyhow::Error>(AdmissionOutcome::Unknown);
                        };
                        let admitted = ack
                            .data
                            .as_ref()
                            .and_then(|output| output.disaggregated_params.as_ref())
                            .and_then(|params| params.get("pic_scatter_admitted"))
                            .and_then(serde_json::Value::as_bool);
                        let outcome = classify_admission_ack(ack.is_error(), admitted);

                        if outcome == AdmissionOutcome::Admitted {
                            // The ACK owns a successfully dispatched scheduler request;
                            // keep consuming its response stream off the request path.
                            tokio::spawn(async move {
                                while let Some(item) = stream.next().await {
                                    if item.is_error() {
                                        tracing::warn!(
                                            "scatter sub-request on worker {holder} returned an error"
                                        );
                                    }
                                }
                            });
                        }
                        Ok::<AdmissionOutcome, anyhow::Error>(outcome)
                    })
                    .await
                    {
                        Ok(Ok(outcome)) => outcome,
                        Ok(Err(error)) => {
                            let outcome = classify_admission_error(&error);
                            tracing::warn!(
                                ?outcome,
                                "scatter admission to worker {holder} failed: {error:#}"
                            );
                            outcome
                        }
                        Err(_) => {
                            tracing::warn!("scatter admission to worker {holder} timed out");
                            AdmissionOutcome::Unknown
                        }
                    }
                };
                spawn_admission_owner(
                    request_reservations.clone(),
                    self.state.clone(),
                    i,
                    admission,
                )
            })
            .collect();
        // Barrier-less scatter: do NOT join the admission owners. Dropping a
        // JoinHandle does not cancel its task, so every owner still runs detached
        // and self-classifies its reservation inside spawn_admission_owner — the
        // reservation ledger stays fully intact without the join_all barrier.
        drop(admission_handles);
        req.extra_args = combine_args;

        // Publish an optimistic placement for EVERY planned scattered leg at
        // dispatch time so concurrent misses reuse the in-flight holder. The short
        // residency TTL self-heals a mispredicted publish if a leg never lands.
        let now = tokio::time::Instant::now();
        for i in 0..k {
            self.dir
                .apply_optimistic(seg_hashes[i], assignment.per_seg_holder[i], now);
        }

        // Combine leg: pin the FULL original prompt to `home`, attach the FULL
        // planned `pic_combine` (all legs from plan_fanout), and dispatch through
        // `next` immediately — concurrent with the fan-out, no wait on admissions.
        // A leg that never delivers is turned into a local recompute by the
        // engine's short data-deadline backstop. The per-home permit is moved into
        // the prefill observer and released when prefill completes or is reconciled.
        let combine_req = build_combine_request(
            req, &assignment, self.router_connection_id, pic_combine, cache_feedback,
        );
        let mut combine_work = PicWorkClose::new(
            model.to_string(),
            namespace.to_string(),
            self.router_connection_id,
            assignment.generation,
            assignment
                .home_reservation_id
                .expect("non-empty PIC assignment has a home reservation"),
            assignment.home,
            assignment.closed_frontier,
            self.state.clone(),
            prefill.client.clone(),
        );
        combine_work.cache = cache;
        combine_work.home_permit = Some(permit);
        let combine_reconcile = PicCombineReconcileGuard::new(combine_work);
        let mut combine_context = context.map(|_| combine_req);
        combine_context.insert_unique(
            PIC_COMBINE_RECONCILE_KEY,
            Box::new(combine_reconcile) as PrefillObserver,
        );
        planning_guard.mark_combine_attempted();
        next.generate(combine_context).await
    }
}

#[cfg(test)]
mod tests {
    use super::control_plane::tests as pic_load;
    use super::*;

    use std::sync::Mutex as StdMutex;

    use dynamo_runtime::pipeline::{
        AsyncEngine, AsyncEngineContextProvider, Context, Error, PipelineError, ResponseStream,
        RouterMode,
    };
    use dynamo_runtime::{DistributedRuntime, Runtime, distributed::DistributedConfig};
    use futures::future::join_all;
    use futures::stream;

    use dynamo_llm::discovery::ModelManager;
    use dynamo_llm::protocols::common::{OutputOptions, SamplingOptions, StopConditions};

    /// A disabled prefill chooser for the pure pass-through / plan tests: its
    /// `simple_prefill_push_router()` returns `None`, so PIC requests fall
    /// through — the `plan_fanout`/`build_combine_request` unit tests don't
    /// depend on a live prefill client.
    fn disabled_prefill() -> Arc<PrefillRouter> {
        crate::register();
        PrefillRouter::disabled(Arc::new(ModelManager::new()), RouterMode::RoundRobin, None)
    }

    /// Stub `next` engine: records the request it receives and returns an empty
    /// stream. Lets the test assert what ScatterRouter forwarded.
    struct RecordingEngine {
        seen: StdMutex<Option<PreprocessedRequest>>,
    }

    impl RecordingEngine {
        fn new() -> Arc<Self> {
            Arc::new(Self {
                seen: StdMutex::new(None),
            })
        }
    }

    #[async_trait]
    impl AsyncEngine<SingleIn<PreprocessedRequest>, ManyOut<Annotated<LLMEngineOutput>>, Error>
        for RecordingEngine
    {
        async fn generate(
            &self,
            request: SingleIn<PreprocessedRequest>,
        ) -> Result<ManyOut<Annotated<LLMEngineOutput>>> {
            let (req, ctx) = request.into_parts();
            *self.seen.lock().unwrap() = Some(req);
            let engine_ctx = ctx.context();
            Ok(ResponseStream::new(Box::pin(stream::empty()), engine_ctx))
        }
    }

    fn mock_request(extra_args: Option<serde_json::Value>) -> PreprocessedRequest {
        let mut req = PreprocessedRequest::builder()
            .model("mock".to_string())
            .token_ids(vec![7, 8, 9])
            .stop_conditions(StopConditions::default())
            .sampling_options(SamplingOptions::default())
            .output_options(OutputOptions::default())
            .eos_token_ids(vec![])
            .annotations(vec![])
            .build()
            .unwrap();
        req.extra_args = extra_args;
        if let Some(extra) = req.extra_args.as_mut() {
            if extra.get("pic_segment_cacheable").is_none() {
                if let Some(segments) = extra.get("pic_segments").and_then(|v| v.as_array()) {
                    let mut flags = vec![true; segments.len()];
                    if flags.len() > 1 { *flags.last_mut().unwrap() = false; }
                    extra["pic_segment_cacheable"] = serde_json::json!(flags);
                }
            }
        }
        req
    }

    #[tokio::test]
    async fn non_pic_request_passes_through_verbatim() {
        let dir = Arc::new(PicResidencyDirectory::new());
        let scatter = ScatterRouter::new(
            dir,
            PicPolicy::ScatterLpt,
            disabled_prefill(),
            Arc::new(Mutex::new(HashSet::new())),
            tokio::sync::watch::channel(()).1,
            41,
        );
        let next = RecordingEngine::new();

        // No `pic_segments` in extra_args -> must forward to `next` unchanged.
        let req = mock_request(None);
        let request = Context::new(req.clone());

        let _stream = Operator::generate(&*scatter, request, next.clone())
            .await
            .expect("pass-through must succeed");

        let seen = next.seen.lock().unwrap().clone().expect("next was called");
        assert_eq!(
            seen.token_ids, req.token_ids,
            "token_ids forwarded verbatim"
        );
        assert!(seen.extra_args.is_none(), "extra_args forwarded verbatim");
    }

    #[tokio::test]
    async fn invalid_segment_roles_fail_before_dispatch() {
        let scatter = ScatterRouter::new(
            Arc::new(PicResidencyDirectory::new()),
            PicPolicy::ScatterLpt,
            disabled_prefill(),
            Arc::new(Mutex::new(HashSet::new())),
            tokio::sync::watch::channel(()).1,
            41,
        );
        for roles in [
            serde_json::json!(["chunk"]),
            serde_json::json!(["query", "chunk"]),
            serde_json::json!(["chunk", "system"]),
            serde_json::json!(["system", "unknown"]),
        ] {
            let next = RecordingEngine::new();
            let req = mock_request(Some(serde_json::json!({
                "pic_segments": [[0, 2], [2, 3]], "pic_segment_roles": roles,
            })));
            assert!(Operator::generate(&*scatter, Context::new(req), next.clone()).await.is_err());
            assert!(next.seen.lock().unwrap().is_none());
        }
    }

    #[tokio::test]
    async fn availability_recovery_without_raw_snapshot_cannot_fall_through_unreserved() {
        let runtime = Runtime::from_current().unwrap();
        let drt = DistributedRuntime::new(runtime, DistributedConfig::process_local())
            .await
            .unwrap();
        let namespace = "scatter-recovery-race";
        let endpoint = drt
            .namespace(namespace)
            .unwrap()
            .component("prefill")
            .unwrap()
            .endpoint("generate");
        endpoint.register_endpoint_instance().await.unwrap();
        dynamo_llm::local_model::register_model_card(
            &endpoint,
            &dynamo_llm::model_card::ModelDeploymentCard::default(),
        )
        .await
        .unwrap();

        let (activation_tx, activation_rx) = tokio::sync::oneshot::channel();
        crate::register();
        let prefill = PrefillRouter::new(
            activation_rx,
            Arc::new(ModelManager::new()),
            RouterMode::RoundRobin,
            16,
            None,
            None,
            None,
            dynamo_llm::session_affinity::SessionAffinityMode::Hard,
            "mock".to_string(),
            namespace.to_string(),
            dynamo_llm::discovery::LoadThresholdHandle::new(Default::default()),
            drt.primary_token().clone(),
        );
        activation_tx.send(endpoint.clone()).unwrap();
        tokio::time::timeout(std::time::Duration::from_secs(2), async {
            loop {
                if prefill
                    .simple_prefill_push_router()
                    .is_some_and(|router| !router.client.instance_ids_avail().is_empty())
                {
                    break;
                }
                tokio::task::yield_now().await;
            }
        })
        .await
        .expect("prefill availability recovered");

        let scatter = ScatterRouter::new(
            Arc::new(PicResidencyDirectory::new()),
            PicPolicy::ScatterLpt,
            prefill,
            Arc::new(Mutex::new(HashSet::new())),
            tokio::sync::watch::channel(()).1,
            41,
        );
        let next = RecordingEngine::new();
        let req = mock_request(Some(serde_json::json!({
            "pic_segments": [[0, 1], [1, 3]],
            "seg_token_hashes": [170, 187],
        })));
        assert!(
            req.routing
                .as_ref()
                .and_then(|r| r.prefill_worker_id)
                .is_none()
        );
        assert!(
            req.extra_args
                .as_ref()
                .unwrap()
                .get("pic_load_meta")
                .is_none()
        );
        assert!(
            req.extra_args
                .as_ref()
                .unwrap()
                .get("pic_combine")
                .is_none()
        );

        let result = Operator::generate(&*scatter, Context::new(req), next.clone()).await;
        let fell_through = next.seen.lock().unwrap().is_some();
        let open_reservations = scatter.state.lock().unwrap().open_len();
        endpoint.unregister_endpoint_instance().await.unwrap();

        assert!(
            !fell_through,
            "unreserved PIC request reached the next router"
        );
        assert!(
            result.is_err(),
            "empty eligible set must fail the PIC request"
        );
        assert_eq!(open_reservations, 0);
    }

    #[test]
    fn locality_assignment_preserves_affinity_sources_and_reservations() {
        let dir = PicResidencyDirectory::new();
        let now = tokio::time::Instant::now();
        dir.apply_optimistic(0xAA, 7, now);
        dir.apply_optimistic(0xBB, 8, now);
        let hashes = [0xAA, 0xBB, 0xCC, 0xDD];
        let lengths = [100, 10, 20, 5];
        let mut state = PicRouteState::new();
        assert_eq!(
            locality_home_order(&hashes, &lengths, &[7, 8], &dir, &state),
            [7, 8]
        );
        let assignment = assign_with_reservations_for_home(
            PicPolicy::ScatterLocality,
            &hashes,
            &lengths,
            &[7, 8],
            &dir,
            &mut state,
            3,
            None,
        );
        assert_eq!(assignment.home, 7);
        assert_eq!(assignment.per_seg_holder, [7, 8, 8, 7]);
        assert_eq!(&assignment.source_reservation_ids[..2], &[None, None]);
        assert!(assignment.source_reservation_ids[2].is_some());
        assert!(assignment.source_reservation_ids[3].is_some());
        assert_eq!(state.load(7), 8);
        assert_eq!(state.load(8), 20);
    }

    #[tokio::test]
    async fn transfer_locality_admission_preserves_affinity_sources_and_reservations() {
        let dir = PicResidencyDirectory::new();
        let now = tokio::time::Instant::now();
        dir.apply_optimistic(0xAA, 7, now);
        dir.apply_optimistic(0xBB, 8, now);
        let hashes = [0xAA, 0xBB, 0xCC, 0xDD];
        let lengths = [100, 10, 20, 5];
        let sem7 = Arc::new(Semaphore::new(1));
        let sem8 = Arc::new(Semaphore::new(1));
        let homes = vec![(7, sem7.clone()), (8, sem8.clone())];
        let mut state = PicRouteState::new();
        assert_eq!(
            locality_home_order(&hashes, &lengths, &[7, 8], &dir, &state),
            [7, 8]
        );
        let preferred = try_locality_home(&homes, None).unwrap();
        assert_eq!(preferred.0, 7);
        // A saturated combine home remains a valid cached-segment source.
        let alternate = try_locality_home(&homes, None).unwrap();
        assert_eq!(alternate.0, 8);
        let assignment = assign_with_reservations_for_home(
            PicPolicy::TransferLocality,
            &hashes,
            &lengths,
            &[7, 8],
            &dir,
            &mut state,
            3,
            Some(&[alternate.0]),
        );
        assert_eq!(assignment.home, 8);
        assert_eq!(assignment.per_seg_holder, [7, 8, 8, 8]);
        assert_eq!(&assignment.source_reservation_ids[..2], &[None, None]);
        assert!(assignment.source_reservation_ids[2].is_some());
        assert!(assignment.source_reservation_ids[3].is_some());
        assert_eq!(state.load(7), 0);
        assert_eq!(state.load(8), 28);
        drop(preferred);
        // Re-ranking may replace a wake permit only after acquiring the better home.
        let promoted = try_locality_home(&homes, Some(alternate)).unwrap();
        assert_eq!(promoted.0, 7);
        assert_eq!(sem8.available_permits(), 1);
        drop(promoted);
        assert_eq!(sem7.available_permits(), 1);
    }

    #[tokio::test]
    async fn locality_admission_wakes_when_raw_snapshot_lags_availability() {
        let sem7 = Arc::new(Semaphore::new(1));
        let sem8 = Arc::new(Semaphore::new(1));
        let occupied7 = sem7.clone().acquire_owned().await.unwrap();
        let raw_workers = Mutex::new(HashSet::from([7]));
        let (processed_tx, mut processed_rx) = tokio::sync::watch::channel(());
        let (available_tx, mut available_rx) = tokio::sync::watch::channel(vec![7]);
        // Availability wakes the request before the PIC raw watcher processes 8.
        available_tx.send(vec![7, 8]).unwrap();
        available_rx.changed().await.unwrap();
        let eligible = pic_reservable_workers(&available_rx.borrow(), &raw_workers.lock().unwrap());
        assert_eq!(eligible, [7]);
        let mut waiting = Box::pin(wait_home_capacity(
            vec![(eligible[0], sem7.clone())],
            &mut processed_rx,
        ));
        assert!(futures::poll!(&mut waiting).is_pending());
        // Only processed raw discovery changes: no new availability or permit event.
        raw_workers.lock().unwrap().insert(8);
        processed_tx.send_replace(());
        let wake = tokio::time::timeout(std::time::Duration::from_secs(1), waiting)
            .await
            .expect("processed raw discovery wakes admission")
            .unwrap();
        assert!(wake.is_none());
        assert!(!available_rx.has_changed().unwrap());
        let eligible = pic_reservable_workers(&available_rx.borrow(), &raw_workers.lock().unwrap());
        assert_eq!(eligible, [7, 8]);
        let homes: Vec<_> = eligible
            .into_iter()
            .map(|home| {
                (
                    home,
                    if home == 7 {
                        sem7.clone()
                    } else {
                        sem8.clone()
                    },
                )
            })
            .collect();
        let admitted = try_locality_home(&homes, wake).unwrap();
        assert_eq!(admitted.0, 8);
        assert_eq!(sem7.available_permits(), 0);
        assert_eq!(sem8.available_permits(), 0);
        drop(admitted);
        drop(occupied7);
        assert_eq!(sem7.available_permits(), 1);
        assert_eq!(sem8.available_permits(), 1);
    }

    #[tokio::test]
    async fn locality_admission_waits_wakes_and_cancels_without_losing_capacity() {
        let (_processed_tx, mut processed_rx) = tokio::sync::watch::channel(());
        let sem7 = Arc::new(Semaphore::new(1));
        let sem8 = Arc::new(Semaphore::new(1));
        let homes = vec![(7, sem7.clone()), (8, sem8.clone())];
        let occupied7 = sem7.clone().acquire_owned().await.unwrap();
        let occupied8 = sem8.clone().acquire_owned().await.unwrap();
        // Zero-query combines still consume admission even with zero token load.
        let mut state = PicRouteState::new();
        let zero_query = assign_with_reservations_for_home(
            PicPolicy::TransferLocality,
            &[],
            &[],
            &[7, 8],
            &PicResidencyDirectory::new(),
            &mut state,
            0,
            Some(&[7]),
        );
        assert_eq!(state.load(7), 0);
        assert_eq!(state.load(8), 0);
        assert_eq!(state.open_len(), 1);
        assert!(try_locality_home(&homes, None).is_none());
        let mut waiting = Box::pin(wait_home_capacity(homes.clone(), &mut processed_rx));
        assert!(futures::poll!(&mut waiting).is_pending());
        drop(occupied8);
        let admitted = tokio::time::timeout(std::time::Duration::from_secs(1), waiting)
            .await
            .unwrap()
            .unwrap();
        let admitted = admitted.expect("permit release admits a home");
        assert_eq!(admitted.0, 8);
        assert_eq!(sem8.available_permits(), 0);
        // Retain the actual wake permit when the affinity winner is still full.
        let admitted = try_locality_home(&homes, Some(admitted)).unwrap();
        assert_eq!(admitted.0, 8);
        let mut cancelled = Box::pin(wait_home_capacity(homes.clone(), &mut processed_rx));
        assert!(futures::poll!(&mut cancelled).is_pending());
        drop(cancelled);
        assert_eq!(state.open_len(), 1);
        assert_eq!(
            state.close_once(
                zero_query.generation,
                zero_query.home_reservation_id.unwrap()
            ),
            CloseResult::Applied
        );
        drop(admitted);
        drop(occupied7);
        assert_eq!(sem7.available_permits(), 1);
        assert_eq!(sem8.available_permits(), 1);
        // A removed home releases its held permit instead of admitting stale work.
        let removed = try_locality_home(&homes, None).unwrap();
        let remaining = try_locality_home(&homes[1..], Some(removed)).unwrap();
        assert_eq!(remaining.0, 8);
        assert_eq!(sem7.available_permits(), 1);
        drop(remaining);
        assert_eq!(sem8.available_permits(), 1);
    }

    #[tokio::test]
    async fn scheduling_uses_idle_homes_and_waits_only_when_all_are_full() {
        let sem7 = Arc::new(Semaphore::new(1));
        let sem8 = Arc::new(Semaphore::new(1));
        let homes = vec![(7, sem7.clone()), (8, sem8.clone())];
        let occupied7 = sem7.clone().acquire_owned().await.unwrap();

        let candidates = reserve_available_homes(&homes);
        assert_eq!(
            candidates.iter().map(|(home, _)| *home).collect::<Vec<_>>(),
            [8]
        );
        assert_eq!(sem8.available_permits(), 0);
        drop(candidates);

        let occupied8 = sem8.clone().acquire_owned().await.unwrap();
        assert!(reserve_available_homes(&homes).is_empty());

        drop(occupied7);
        let candidates = reserve_available_homes(&homes);
        assert_eq!(
            candidates.iter().map(|(home, _)| *home).collect::<Vec<_>>(),
            [7]
        );
        drop(candidates);
        drop(occupied8);
        let candidates = reserve_available_homes(&homes);
        assert_eq!(
            candidates.iter().map(|(home, _)| *home).collect::<Vec<_>>(),
            [7, 8]
        );
    }

    #[test]
    fn home_candidates_hold_capacity_while_the_plan_is_computed() {
        let sem = Arc::new(Semaphore::new(1));
        let candidates = reserve_available_homes(&[(7, sem.clone())]);
        assert_eq!(candidates.len(), 1);
        assert!(sem.clone().try_acquire_owned().is_err());
        drop(candidates);
        assert_eq!(sem.available_permits(), 1);
    }

    /// Combine leg (pure seam): `build_combine_request` pins `home` via
    /// `routing.prefill_worker_id`, attaches the admitted-leg `pic_combine` to
    /// `extra_args`, and preserves the other extra_args keys.
    #[test]
    fn combine_request_pins_home_and_attaches_pic_combine() {
        let req = mock_request(Some(serde_json::json!({
            "pic_segments": [[0, 2], [2, 4], [4, 6]],
            "seg_token_hashes": [170, 187, 204],
            "other_key": 42,
        })));
        let pic_combine = vec![serde_json::json!({
            "seg_index": 1,
            "worker_instance_id": 7u64,
            "combine_instance_id": 5u64,
            "room": 1001u64,
            "is_local": false,
        })];

        let assignment = Assignment {
            per_seg_holder: vec![5, 7],
            home: 5,
            source_reservation_ids: vec![None, Some(77)],
            home_reservation_id: Some(78),
            generation: 9,
            closed_frontier: 4,
        };
        let feedback = CacheFeedback {
            prefixes: vec![(100, 2)],
            known_prefixes: vec![100],
            known_pic: vec![187],
            segments: vec![(2, 4)],
            hashes: vec![187],
            resident: vec![true],
            remember_pic: true,
            pc_end: 0,
        };
        let out = build_combine_request(req, &assignment, 41, pic_combine.clone(), Some(feedback.clone()));

        assert_eq!(
            out.routing.as_ref().and_then(|r| r.prefill_worker_id),
            Some(5),
            "combine pinned to home"
        );
        let ea = out.extra_args.as_ref().expect("extra_args present");
        assert_eq!(ea["pic_load_meta"]["cache_feedback"], serde_json::json!(feedback));
        assert_eq!(
            ea["pic_combine"],
            serde_json::Value::Array(pic_combine),
            "pic_combine attached verbatim"
        );
        assert_eq!(
            ea["other_key"],
            serde_json::json!(42),
            "other keys preserved"
        );
        assert!(ea.get("pic_segments").is_some(), "pic_segments preserved");
        assert!(
            ea.get("seg_token_hashes").is_some(),
            "seg_token_hashes preserved"
        );
    }

    #[test]
    fn combine_metadata_uses_home_reservation() {
        let req = mock_request(Some(serde_json::json!({
            "pic_combine": [{"stale": true}],
        })));
        let assignment = Assignment {
            per_seg_holder: vec![7],
            home: 5,
            source_reservation_ids: vec![Some(77)],
            home_reservation_id: Some(78),
            generation: 9,
            closed_frontier: 4,
        };

        let out = build_combine_request(req, &assignment, 41, vec![], None);
        let extra = out.extra_args.expect("combine metadata");
        assert_eq!(extra["pic_combine"], serde_json::json!([]));
        assert_eq!(
            extra["pic_load_meta"],
            serde_json::json!({
                "router_connection_id": 41,
                "generation": 9,
                "reservation_id": 78,
                "closed_frontier": 4,
            })
        );
    }

    #[test]
    fn combine_request_keeps_marker_when_all_admissions_fail() {
        let req = mock_request(Some(serde_json::json!({
            "pic_segments": [[0, 2], [2, 3]],
            "pic_combine": [{"stale": true}],
        })));
        let assignment = Assignment {
            per_seg_holder: vec![5],
            home: 5,
            source_reservation_ids: vec![Some(77)],
            home_reservation_id: Some(78),
            generation: 9,
            closed_frontier: 4,
        };
        let out = build_combine_request(req, &assignment, 41, vec![], None);

        assert_eq!(
            out.extra_args
                .as_ref()
                .and_then(|extra| extra.get("pic_combine")),
            Some(&serde_json::json!([])),
            "the empty marker keeps full-prompt fallback in combine lifecycle"
        );
    }

    /// Barrier-less scatter: after spawning the (detached) admission owners the
    /// combine request is built and dispatched immediately — WITHOUT awaiting a
    /// slow (>2s) admission — and carries the FULL planned `pic_combine`, not an
    /// admitted-only subset. The detached owner still marks its reservation, so
    /// the ledger stays intact even though nothing joins it.
    #[tokio::test]
    async fn combine_dispatches_without_awaiting_slow_admission() {
        let route = Arc::new(Mutex::new(PicRouteState::new()));
        let request = request_reservations(&route, 3, &[(Some(2), 5)]);

        // A scatter admission that never resolves within the test window — far
        // longer than the old SCATTER_ADMISSION_TIMEOUT (2s) join_all barrier.
        let handle = spawn_admission_owner(request.clone(), route.clone(), 0, async {
            tokio::time::sleep(std::time::Duration::from_secs(3600)).await;
            AdmissionOutcome::Admitted
        });
        // Barrier-less: drop the JoinHandle instead of join_all-ing it. Dropping a
        // handle does not cancel the task; the owner runs detached.
        drop(handle);

        let assignment = Assignment {
            per_seg_holder: vec![7],
            home: 5,
            source_reservation_ids: vec![Some(77)],
            home_reservation_id: Some(78),
            generation: 9,
            closed_frontier: 4,
        };
        // The FULL planned leg list (mirrors plan_fanout output), NOT filtered to
        // admitted legs — the admission above is still pending.
        let pic_combine = vec![serde_json::json!({
            "seg_index": 0,
            "worker_instance_id": 7u64,
            "combine_instance_id": 5u64,
            "room": 1001u64,
            "is_local": false,
        })];

        // Build + dispatch the combine right away, concurrent with the pending
        // admission. Bounded well under the old 2s barrier: a reintroduced
        // join_all on the 3600s admission would blow this timeout.
        let combine = tokio::time::timeout(std::time::Duration::from_millis(200), async {
            build_combine_request(
                mock_request(Some(
                    serde_json::json!({ "pic_segments": [[0, 2], [2, 3]] }),
                )),
                &assignment,
                41,
                pic_combine.clone(),
                None,
            )
        })
        .await
        .expect("combine dispatched without waiting on the slow admission");

        assert_eq!(
            combine.extra_args.as_ref().unwrap()["pic_combine"],
            serde_json::Value::Array(pic_combine),
            "full planned pic_combine carried, not admitted-only",
        );

        // Ledger intact: mark_attempted ran synchronously in spawn_admission_owner,
        // and because we never awaited the owner its source reservation is still
        // open (unclassified) — the barrier removal did not drop accounting.
        assert_eq!(request.lock().unwrap().legs[0].state, LegState::Attempted);
        assert_eq!(route.lock().unwrap().load(2), 5, "source reservation held");
    }

    #[test]
    fn two_scatter_routers_share_prefill_ledger() {
        let prefill = disabled_prefill();
        let first = ScatterRouter::new(
            Arc::new(PicResidencyDirectory::new()),
            PicPolicy::ScatterLpt,
            prefill.clone(),
            Arc::new(Mutex::new(HashSet::new())),
            tokio::sync::watch::channel(()).1,
            41,
        );
        let second = ScatterRouter::new(
            Arc::new(PicResidencyDirectory::new()),
            PicPolicy::ScatterLpt,
            prefill,
            Arc::new(Mutex::new(HashSet::new())),
            tokio::sync::watch::channel(()).1,
            41,
        );

        first.state.lock().unwrap().reserve(7, 11);
        assert_eq!(second.state.lock().unwrap().load(7), 11);
    }

    fn request_reservations(
        route: &Arc<Mutex<PicRouteState>>,
        q_tokens: u64,
        legs: &[(Option<u64>, u64)],
    ) -> Arc<Mutex<RequestReservations>> {
        let mut route = route.lock().unwrap();
        let generation = route.generation();
        let home_id = route.reserve(1, q_tokens);
        let legs = legs
            .iter()
            .map(|&(worker, tokens)| (worker.map(|w| route.reserve(w, tokens)), tokens))
            .collect();
        Arc::new(Mutex::new(RequestReservations::new(
            generation, home_id, q_tokens, legs,
        )))
    }

    #[test]
    fn reject_atomically_moves_source_to_home() {
        let route = Arc::new(Mutex::new(PicRouteState::new()));
        let request = request_reservations(&route, 3, &[(Some(2), 5), (None, 7)]);

        RequestReservations::mark_attempted(&request, 0);
        RequestReservations::classify(&request, &route, 0, AdmissionOutcome::Rejected);
        assert_eq!(route.lock().unwrap().load(2), 0);
        assert_eq!(route.lock().unwrap().load(1), 8);
        RequestReservations::mark_attempted(&request, 1);
        RequestReservations::classify(&request, &route, 1, AdmissionOutcome::Rejected);
        assert_eq!(route.lock().unwrap().load(1), 15);
        let request = request.lock().unwrap();
        assert_eq!(request.legs[0].state, LegState::Rejected);
        assert_eq!(request.legs[1].state, LegState::Rejected);
        assert_eq!(request.fallback_tokens, 12);
    }

    #[test]
    fn unknown_keeps_source_and_adds_home() {
        let route = Arc::new(Mutex::new(PicRouteState::new()));
        let request = request_reservations(&route, 3, &[(Some(2), 5)]);

        RequestReservations::mark_attempted(&request, 0);
        RequestReservations::classify(&request, &route, 0, AdmissionOutcome::Unknown);

        let route = route.lock().unwrap();
        assert_eq!(route.load(2), 5);
        assert_eq!(route.load(1), 8);
        assert_eq!(request.lock().unwrap().legs[0].state, LegState::Unknown);
    }

    #[tokio::test]
    async fn unknown_source_starts_detached_reconcile_after_home_fallback() {
        let route = Arc::new(Mutex::new(PicRouteState::new()));
        let request = request_reservations(&route, 3, &[(Some(2), 5)]);
        let (generation, source_id) = {
            let request = request.lock().unwrap();
            (request.generation, request.legs[0].source_id.unwrap())
        };
        request.lock().unwrap().legs[0].reconcile = Some(PicWorkClose::new(
            "test-model".to_string(),
            "test-ns-unknown".to_string(),
            41,
            generation,
            source_id,
            2,
            0,
            route.clone(),
            pic_load::generate_client("unknown").await,
        ));

        RequestReservations::mark_attempted(&request, 0);
        RequestReservations::classify(&request, &route, 0, AdmissionOutcome::Unknown);

        assert_eq!(route.lock().unwrap().load(1), 8);
        tokio::time::timeout(std::time::Duration::from_secs(1), async {
            while route.lock().unwrap().load(2) != 0 {
                tokio::task::yield_now().await;
            }
        })
        .await
        .expect("detached WORK_CLOSE reconciled the absent raw worker");
    }

    #[test]
    fn duplicate_admission_callback_is_noop() {
        let route = Arc::new(Mutex::new(PicRouteState::new()));
        let request = request_reservations(&route, 3, &[(Some(2), 5)]);

        RequestReservations::mark_attempted(&request, 0);
        RequestReservations::classify(&request, &route, 0, AdmissionOutcome::Unknown);
        RequestReservations::classify(&request, &route, 0, AdmissionOutcome::Rejected);

        let route = route.lock().unwrap();
        assert_eq!(route.load(2), 5);
        assert_eq!(route.load(1), 8);
        let request = request.lock().unwrap();
        assert_eq!(request.legs[0].state, LegState::Unknown);
        assert_eq!(request.fallback_tokens, 5);
    }

    #[test]
    fn late_admission_after_cancel_does_not_revive_home() {
        let route = Arc::new(Mutex::new(PicRouteState::new()));
        let request = request_reservations(&route, 3, &[(Some(2), 5)]);
        let guard = PlanningGuard::new(request.clone(), route.clone());
        RequestReservations::mark_attempted(&request, 0);

        drop(guard);
        RequestReservations::classify(&request, &route, 0, AdmissionOutcome::Unknown);

        let route = route.lock().unwrap();
        assert_eq!(route.load(1), 0);
        assert_eq!(route.load(2), 5);
        assert!(!request.lock().unwrap().combine_will_dispatch);
    }

    #[test]
    fn late_raw_close_then_admission_does_not_panic_or_revive() {
        let route = Arc::new(Mutex::new(PicRouteState::new()));
        let request = request_reservations(&route, 3, &[(Some(2), 5)]);
        let generation = request.lock().unwrap().generation;
        RequestReservations::mark_attempted(&request, 0);

        route.lock().unwrap().close_worker(generation, 1);
        route.lock().unwrap().close_worker(generation, 2);
        RequestReservations::classify(&request, &route, 0, AdmissionOutcome::Unknown);

        let route = route.lock().unwrap();
        assert_eq!(route.load(1), 0);
        assert_eq!(route.load(2), 0);
        assert_eq!(request.lock().unwrap().legs[0].state, LegState::Unknown);
    }

    #[tokio::test]
    async fn cancelled_next_generate_launches_combine_reconcile() {
        let route = Arc::new(Mutex::new(PicRouteState::new()));
        let generation = route.lock().unwrap().generation();
        let home_id = route.lock().unwrap().reserve(1, 3);
        let sem = Arc::new(Semaphore::new(1));
        let mut work = PicWorkClose::new(
            "test-model".to_string(),
            "test-ns-cancelled-combine".to_string(),
            41,
            generation,
            home_id,
            1,
            0,
            route.clone(),
            pic_load::generate_client("cancelled-combine").await,
        );
        work.home_permit = Some(sem.clone().acquire_owned().await.unwrap());
        let guard = PicCombineReconcileGuard::new(work);
        assert_eq!(sem.available_permits(), 0);
        let mut context = Context::new(());
        context.insert_unique(PIC_COMBINE_RECONCILE_KEY, guard);

        let task = tokio::spawn(async move {
            let _context = context;
            futures::future::pending::<()>().await;
        });
        task.abort();
        let _ = task.await;

        tokio::time::timeout(std::time::Duration::from_secs(1), async {
            while route.lock().unwrap().load(1) != 0 || sem.available_permits() != 1 {
                tokio::task::yield_now().await;
            }
        })
        .await
        .expect("cancelling next.generate drops the context guard");
        assert_eq!(sem.available_permits(), 1);
    }

    #[tokio::test]
    async fn background_prefill_error_keeps_guard_until_work_close() {
        let route = Arc::new(Mutex::new(PicRouteState::new()));
        let generation = route.lock().unwrap().generation();
        let home_id = route.lock().unwrap().reserve(1, 3);
        let sem = Arc::new(Semaphore::new(1));
        let mut work = PicWorkClose::new(
            "test-model".to_string(),
            "test-ns-prefill-error".to_string(),
            41,
            generation,
            home_id,
            1,
            0,
            route.clone(),
            pic_load::generate_client("prefill-error").await,
        );
        work.home_permit = Some(sem.clone().acquire_owned().await.unwrap());
        let mut guard = PicCombineReconcileGuard::new(work);
        assert!(
            guard.observe_application_output(&Annotated::from_data(LLMEngineOutput {
                disaggregated_params: Some(serde_json::json!({"bootstrap_host": "prefill"})),
                ..Default::default()
            }))
        );
        assert_eq!(sem.available_permits(), 0);
        let error = Annotated::<LLMEngineOutput>::from_error(
            "prefill failed before application output".to_string(),
        );
        assert!(!guard.observe_application_output(&error));
        drop(guard);

        tokio::time::timeout(std::time::Duration::from_secs(1), async {
            while route.lock().unwrap().load(1) != 0 || sem.available_permits() != 1 {
                tokio::task::yield_now().await;
            }
        })
        .await
        .expect("background error drops the armed guard into WORK_CLOSE");
        assert_eq!(sem.available_permits(), 1);
    }

    #[tokio::test]
    async fn bootstrap_holds_home_permit_until_prefill_complete() {
        let route = Arc::new(Mutex::new(PicRouteState::new()));
        let generation = route.lock().unwrap().generation();
        let home_id = route.lock().unwrap().reserve(1, 3);
        let sem = Arc::new(Semaphore::new(1));
        let mut work = PicWorkClose::new(
            "test-model".to_string(),
            "test-ns-prefill-output".to_string(),
            41,
            generation,
            home_id,
            1,
            0,
            route.clone(),
            pic_load::generate_client("prefill-output").await,
        );
        work.home_permit = Some(sem.clone().acquire_owned().await.unwrap());
        let mut guard = PicCombineReconcileGuard::new(work);
        let output = Annotated::from_data(LLMEngineOutput {
            disaggregated_params: Some(serde_json::json!({"worker_id": 1})),
            ..Default::default()
        });

        assert!(guard.observe_application_output(&output));
        assert_eq!(sem.available_permits(), 0, "bootstrap is not completion");
        guard.on_prefill_complete();
        assert_eq!(sem.available_permits(), 1, "decode need not finish");
        guard.on_prefill_complete();
        drop(guard);
        tokio::task::yield_now().await;
        assert_eq!(sem.available_permits(), 1, "release must be exactly once");
        assert_eq!(route.lock().unwrap().load(1), 3);
    }

    #[test]
    fn planning_drop_rolls_back_unattempted() {
        let route = Arc::new(Mutex::new(PicRouteState::new()));
        let request = request_reservations(&route, 3, &[(Some(2), 5)]);

        drop(PlanningGuard::new(request.clone(), route.clone()));

        assert_eq!(route.lock().unwrap().load(1), 0);
        assert_eq!(route.lock().unwrap().load(2), 0);
        assert_eq!(request.lock().unwrap().legs[0].state, LegState::Cancelled);
    }

    #[test]
    fn drop_after_dispatch_keeps_source() {
        let route = Arc::new(Mutex::new(PicRouteState::new()));
        let request = request_reservations(&route, 3, &[(Some(2), 5), (Some(3), 7)]);
        let guard = PlanningGuard::new(request.clone(), route.clone());
        RequestReservations::mark_attempted(&request, 0);

        drop(guard);

        let route = route.lock().unwrap();
        assert_eq!(route.load(1), 0);
        assert_eq!(route.load(2), 5);
        assert_eq!(route.load(3), 0);
        let request = request.lock().unwrap();
        assert_eq!(request.legs[0].state, LegState::Attempted);
        assert_eq!(request.legs[1].state, LegState::Cancelled);
    }

    #[tokio::test]
    async fn outer_cancel_does_not_cancel_detached_admission_owner() {
        let route = Arc::new(Mutex::new(PicRouteState::new()));
        let request = request_reservations(&route, 3, &[(Some(2), 5)]);
        let guard = PlanningGuard::new(request.clone(), route.clone());
        let (started_tx, started_rx) = tokio::sync::oneshot::channel();
        let (finish_tx, finish_rx) = tokio::sync::oneshot::channel();
        let owner_request = request.clone();
        let owner_route = route.clone();
        let outer = tokio::spawn(async move {
            let _guard = guard;
            let handle = spawn_admission_owner(owner_request, owner_route, 0, async move {
                let _ = started_tx.send(());
                let _ = finish_rx.await;
                AdmissionOutcome::Unknown
            });
            let _ = join_all([handle]).await;
        });

        started_rx.await.unwrap();
        outer.abort();
        let _ = outer.await;
        finish_tx.send(()).unwrap();
        tokio::time::timeout(std::time::Duration::from_secs(1), async {
            while request.lock().unwrap().legs[0].state == LegState::Attempted {
                tokio::task::yield_now().await;
            }
        })
        .await
        .expect("detached admission owner completed");

        let route = route.lock().unwrap();
        assert_eq!(route.load(1), 0);
        assert_eq!(route.load(2), 5);
        assert_eq!(request.lock().unwrap().legs[0].state, LegState::Unknown);
    }

    #[test]
    fn admission_classification_table() {
        for (is_error, admitted, expected) in [
            (false, Some(true), AdmissionOutcome::Admitted),
            (false, Some(false), AdmissionOutcome::Rejected),
            (false, None, AdmissionOutcome::Unknown),
            (true, Some(false), AdmissionOutcome::Unknown),
        ] {
            assert_eq!(classify_admission_ack(is_error, admitted), expected);
        }

        let rejected = anyhow::Error::new(PipelineError::TargetGoneBeforeDispatch {
            instance_id: 7,
            endpoint: "ns.backend.generate".to_string(),
        })
        .context("wrapped admission failure");
        assert_eq!(
            classify_admission_error(&rejected),
            AdmissionOutcome::Rejected
        );
        assert_eq!(
            classify_admission_error(&anyhow::anyhow!("response EOF")),
            AdmissionOutcome::Unknown
        );
    }

    /// Directory write-through (the task-10 fix): applying an OPTIMISTIC write for
    /// EACH scattered (hash, holder) — exactly what `generate` does after
    /// `assign_with_reservations_for_home()` — makes the directory report that holder for the segment, so the
    /// next request's `assign_with_reservations_for_home()` -> `holders()` hits. This is the FULL-HOLDER write
    /// (remote holders included), mirroring baseline pic.rs which records every
    /// assigned holder, so a concurrent same-seg request never re-scatters. With
    /// TTL disabled (default) the optimistic entry never expires (parity).
    #[test]
    fn write_through_populates_directory() {
        let dir = PicResidencyDirectory::new();
        // Two successfully admitted segs: seg0 local (holder == home == 5),
        // seg1 remote (7). Mirror generate's ACK-gated FULL-HOLDER write-through.
        let seg_hashes = [0xAAu64, 0xBB];
        let per_seg_holder = [5u64, 7];
        let now = tokio::time::Instant::now();
        for i in 0..per_seg_holder.len() {
            dir.apply_optimistic(seg_hashes[i], per_seg_holder[i], now);
        }
        // BOTH placements are recorded: each is a genuine in-flight scatter target
        // of this request, so the next request hits the real holder (local or
        // remote) instead of re-scattering.
        assert!(dir.holders(0xAA).contains(&5), "local seg recorded");
        assert!(
            dir.holders(0xBB).contains(&7),
            "remote seg recorded (full-holder)"
        );
    }

    #[test]
    fn assignment_snapshot_reuses_optimistic_work() {
        let dir = PicResidencyDirectory::new();
        dir.apply_optimistic(0xAA, 7, tokio::time::Instant::now());

        let snapshot = AssignmentDirectory::capture(&dir, &[0xAA]);

        assert_eq!(
            snapshot.holders_with_flags(0xAA),
            HashMap::from([(7, false)])
        );
    }
}
