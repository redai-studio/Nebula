// SPDX-FileCopyrightText: Copyright (c) 2024-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Event-driven PIC segment-residency directory.
//!
//! A flat directory mapping a segment's xxh3 `seg_token_hash` to the set of prefill
//! worker `instance_id`s that currently hold that segment's cache. The
//! `ScatterRouter` queries this to place segments and pick combine homes.
//!
//! Unlike sglang's 1-second HTTP poll snapshot, this is a PURE event-driven
//! directory fed by the Dynamo `pic-residency` event plane: workers publish
//! `Store`/`Remove` deltas which [`PicResidencyDirectory::spawn_ingest_with_checkpoint_stores`] applies
//! live, converging exactly onto the worker's real cache. Real residency (an
//! EVENT `Store`) has NO TTL — an entry lives until a real `Remove` (engine evict,
//! picache.py:673) arrives, so the directory never sweeps a still-resident segment
//! out from under the router (the residual-regression root cause: a
//! swept-but-resident segment became a lookup miss → home-to-local recompute →
//! far fewer remote assignments than baseline). Worker-death cleanup — the one
//! real job the old TTL did — is taken over by
//! [`PicResidencyDirectory::purge_instance`], called when a prefill worker leaves
//! the live set; a one-shot bootstrap on (re)subscribe recovers any pre-existing
//! resident set. See the migration doc for the full mirror rationale.
//!
//! ## Optimistic bookkeeping
//!
//! In Hybrid mode, the scatter router records EVERY assigned holder at dispatch
//! ([`apply_optimistic`](PicResidencyDirectory::apply_optimistic)) so a concurrent
//! same-segment request hits the in-flight target instead of re-scattering. If
//! that worker's real cache-write FAILS, the real `Store` event never fires and,
//! since there is no TTL on truth, the optimistic entry would be a PERMANENT
//! phantom holder — every future request for that segment routes to a worker that
//! recomputes (miss). To self-heal, optimistic entries carry an insertion
//! timestamp and expire after `PIC_OPTIMISTIC_TTL_MS` (env, default 5000 ms;
//! explicit 0 disables expiry). A real EVENT `Store` for the same
//! (hash, holder) UPGRADES the optimistic entry to permanent (success path); a
//! failed write lets it age out so the next request re-scatters to a worker that
//! WILL cache it. Truth (event Stores) is never TTL'd.
//!
//! Optimistic-only rejects residency events and reuses the Nebula `PruneManager`:
//! every dispatch refreshes the holder's TTL (default 120 seconds); exceeding
//! `router_max_tree_size` (default 1,048,576 segment-holder entries) prunes the
//! least recently dispatched entries down to `router_prune_target_ratio` (0.8).
//! This is a global index bound, not a simulation of worker memory capacity.
//!
//! ponytail: one lock protects the flat directory. Reads filter expired holders;
//! optimistic-only writes also sweep expiry and prune through the recency heap.
//! No background task is needed while the directory is idle.

use std::collections::{HashMap, HashSet};
use std::sync::Arc;
use std::time::Duration;
use std::{fmt, str::FromStr};

use parking_lot::Mutex;
use rustc_hash::FxHashMap;
use serde::Deserialize;
use tokio::time::Instant;

pub use super::pruning::PicPruneConfig;
use super::pruning::PruneManager;

/// A residency delta: a worker either now holds (`Store`) or no longer holds
/// (`Remove`) a segment.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum ResidencyOp {
    Store,
    Remove,
}

/// Sources allowed to populate the PIC residency directory.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum PicDirectoryMode {
    Events,
    Optimistic,
    #[default]
    Hybrid,
}

impl PicDirectoryMode {
    pub fn from_env() -> Result<Self, String> {
        std::env::var("PIC_DIRECTORY_MODE")
            .unwrap_or_else(|_| "hybrid".to_string())
            .parse()
    }

    pub fn accepts_events(self) -> bool {
        self != Self::Optimistic
    }

    pub fn accepts_optimistic(self) -> bool {
        self != Self::Events
    }
}

impl FromStr for PicDirectoryMode {
    type Err = String;

    fn from_str(value: &str) -> Result<Self, Self::Err> {
        match value {
            "events" => Ok(Self::Events),
            "optimistic" => Ok(Self::Optimistic),
            "hybrid" => Ok(Self::Hybrid),
            _ => Err(format!(
                "invalid PIC_DIRECTORY_MODE={value:?}; expected events, optimistic, or hybrid"
            )),
        }
    }
}

impl fmt::Display for PicDirectoryMode {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(match self {
            Self::Events => "events",
            Self::Optimistic => "optimistic",
            Self::Hybrid => "hybrid",
        })
    }
}

/// Storage tier a holder's resident copy currently lives in. Metadata ONLY —
/// routing (holder selection) is tier-BLIND: a `Host`
/// holder is as valid a hit target as a `Device` one (spec §3.3). Carried per
/// holder so future tier-aware decisions can read it. Wire contract is a plain
/// `tier: str`, `"device"`|`"host"`, default `"device"` (legacy engines omit it).
/// A local minimal enum (not native `StorageTier`, whose 4 variants serialize as
/// `host_pinned`/etc.) so it matches the PIC `"host"` wire token exactly; aligns
/// with the spec's `StorageTier{Device,Host}` naming.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum Tier {
    #[default]
    Device,
    Host,
}

/// Wire format of a `pic-residency` event payload.
#[derive(Debug, Deserialize)]
struct ResidencyDelta {
    seg_token_hash: u64,
    instance_id: u64,
    op: ResidencyOp,
    /// True when the resident copy is a transfer-injected replica (owner lives on
    /// another worker). Absent on legacy payloads → `false`. Consumed by
    /// `policy.rs::resolve_holder`, which prefers first-class holders over replicas.
    #[serde(default)]
    is_replica: bool,
    /// Storage tier this Store places/updates the holder into. Absent on legacy
    /// payloads → `Device`. Metadata only (routing is tier-blind); a later Store
    /// with a different tier overwrites (tier-flip, inv-3). Ignored on `Remove`.
    #[serde(default)]
    tier: Tier,
}

/// Per-holder state: optimistic-write timestamp + replica-ness.
#[derive(Debug, Clone, Copy)]
struct HolderState {
    /// `None` = PERMANENT (real EVENT `Store` / bootstrap); `Some(t)` = OPTIMISTIC
    /// first inserted at `t` in Hybrid, last dispatched at `t` in Optimistic-only.
    ts: Option<Instant>,
    /// Whether this holder holds a transfer-injected replica. Set from the EVENT
    /// `Store`; optimistic entries default `false` (tentative) until upgraded.
    is_replica: bool,
    /// Storage tier of this holder's copy. Set from the EVENT `Store` (a later
    /// Store with a different tier overwrites → tier-flip, inv-3); optimistic /
    /// bootstrap entries default `Device` until an event carries the truth.
    /// Metadata only — routing never reads it (spec §3.3).
    tier: Tier,
}

#[derive(Default)]
struct Inner {
    /// seg_token_hash -> (instance_id -> holder state). See [`HolderState`].
    holders: FxHashMap<u64, HashMap<u64, HolderState>>,
    /// Nebula recency/TTL bookkeeping, used only without residency events.
    pruner: Option<PruneManager<(u64, u64)>>,
}

impl Inner {
    fn remove_holders(&mut self, keys: Vec<(u64, u64)>) {
        for (hash, worker) in keys {
            if let Some(holders) = self.holders.get_mut(&hash) {
                holders.remove(&worker);
                if holders.is_empty() {
                    self.holders.remove(&hash);
                }
            }
        }
    }
}

/// Live directory of which prefill workers hold which PIC segment.
///
/// `Arc<PicResidencyDirectory>` is cheaply cloneable and `Send + Sync`.
#[derive(Default)]
pub struct PicResidencyDirectory {
    inner: Mutex<Inner>,
    mode: PicDirectoryMode,
    /// Optimistic-entry TTL (Nebula router TTL in Optimistic-only,
    /// `PIC_OPTIMISTIC_TTL_MS` in Hybrid). `None` = disabled =
    /// optimistic entries never expire. Truth (event
    /// Stores, `None` timestamp) is NEVER affected by this.
    optimistic_ttl: Option<Duration>,
}

impl PicResidencyDirectory {
    /// Capture one immutable, non-expired holder view.
    pub fn snapshot_hashes(&self, hashes: &[u64]) -> HashMap<u64, HashMap<u64, bool>> {
        let now = Instant::now();
        let inner = self.inner.lock();
        hashes
            .iter()
            .map(|&hash| {
                let holders = inner
                    .holders
                    .get(&hash)
                    .into_iter()
                    .flatten()
                    .filter(|(_, state)| !self.is_expired(&state.ts, now))
                    .map(|(&worker, state)| (worker, state.is_replica))
                    .collect();
                (hash, holders)
            })
            .collect()
    }

    /// A fresh directory with Nebula defaults for Optimistic-only. Hybrid reads
    /// `PIC_OPTIMISTIC_TTL_MS` (absent = 5000, 0 / unparseable = disabled). Real residency
    /// (event `Store`) entries live until an explicit `Remove` or a
    /// [`purge_instance`](Self::purge_instance) regardless of the TTL.
    pub fn new() -> Self {
        Self::new_with_prune_config(PicPruneConfig::default())
    }

    /// Optimistic-only uses the Nebula pruning configuration; Hybrid retains its
    /// separate unconfirmed-prediction deadline from `PIC_OPTIMISTIC_TTL_MS`.
    pub fn new_with_prune_config(prune_config: PicPruneConfig) -> Self {
        let mode = PicDirectoryMode::from_env().unwrap_or_else(|error| panic!("{error}"));
        let optimistic_ttl = std::env::var("PIC_OPTIMISTIC_TTL_MS")
            .ok()
            .map_or(Some(5000), |v| v.parse::<u64>().ok())
            .filter(|&ms| ms > 0)
            .map(Duration::from_millis);
        let mut directory = Self::with_mode_and_ttl(mode, optimistic_ttl);
        if mode == PicDirectoryMode::Optimistic {
            directory.optimistic_ttl = Some(prune_config.ttl);
            directory.inner.get_mut().pruner = Some(PruneManager::new(50, prune_config));
        }
        directory
    }

    /// Explicit-TTL constructor (unit tests). `None` = optimistic entries never
    /// expire (parity with `PIC_OPTIMISTIC_TTL_MS=0`).
    #[cfg(test)]
    pub(crate) fn with_ttl(optimistic_ttl: Option<Duration>) -> Self {
        Self::with_mode_and_ttl(PicDirectoryMode::Hybrid, optimistic_ttl)
    }

    /// Explicit mode/TTL constructor for tests and callers which already parsed
    /// startup configuration.
    pub fn with_mode_and_ttl(mode: PicDirectoryMode, optimistic_ttl: Option<Duration>) -> Self {
        Self {
            inner: Mutex::new(Inner {
                pruner: optimistic_ttl
                    .filter(|_| mode == PicDirectoryMode::Optimistic)
                    .map(|ttl| {
                        PruneManager::new(
                            50,
                            PicPruneConfig {
                                ttl,
                                ..Default::default()
                            },
                        )
                    }),
                ..Default::default()
            }),
            mode,
            optimistic_ttl,
        }
    }

    pub fn mode(&self) -> PicDirectoryMode {
        self.mode
    }

    pub fn optimistic_ttl(&self) -> Option<Duration> {
        self.optimistic_ttl
    }

    /// Whether an entry timestamp is expired under the configured TTL. `None`
    /// (permanent truth) is never expired; `Some(t)` expires only when a TTL is
    /// set and `now - t` exceeds it.
    fn is_expired(&self, ts: &Option<Instant>, now: Instant) -> bool {
        match (self.optimistic_ttl, ts) {
            (Some(ttl), Some(inserted)) => {
                let age = now.saturating_duration_since(*inserted);
                if self.mode == PicDirectoryMode::Optimistic {
                    age >= ttl
                } else {
                    age > ttl
                }
            }
            _ => false,
        }
    }

    /// Current (non-expired) holder set for `seg_token_hash` (empty on miss).
    /// Lazily drops expired optimistic entries for this segment. Advisory — a
    /// stale or empty answer just degrades to a recompute, never wrong output.
    /// Returns ALL live holders (owners AND replicas); routing treats them equally.
    pub fn holders(&self, seg_token_hash: u64) -> HashSet<u64> {
        let now = Instant::now();
        let mut g = self.inner.lock();
        let live: HashSet<u64> = match g.holders.get_mut(&seg_token_hash) {
            Some(map) => {
                if self.optimistic_ttl.is_some() {
                    map.retain(|_, hs| !self.is_expired(&hs.ts, now));
                }
                map.keys().copied().collect()
            }
            None => return HashSet::new(),
        };
        if live.is_empty() {
            g.holders.remove(&seg_token_hash);
        }
        live
    }

    /// Per-holder replica flags for `seg_token_hash` (`instance_id -> is_replica`),
    /// applying the same optimistic-expiry filter as [`holders`](Self::holders).
    /// Consumed by `policy.rs::resolve_holder` for replica-aware selection
    /// (prefer a first-class holder; fall back to a replica). Pure read.
    pub fn holders_with_flags(&self, seg_token_hash: u64) -> HashMap<u64, bool> {
        let now = Instant::now();
        let g = self.inner.lock();
        match g.holders.get(&seg_token_hash) {
            Some(map) => map
                .iter()
                .filter(|(_, hs)| !self.is_expired(&hs.ts, now))
                .map(|(&inst, hs)| (inst, hs.is_replica))
                .collect(),
            None => HashMap::new(),
        }
    }

    /// Per-holder tiers for `seg_token_hash` (`instance_id -> Tier`), applying the
    /// same optimistic-expiry filter as [`holders`](Self::holders). Metadata read
    /// for future tier-aware decisions — routing itself is tier-blind (spec §3.3).
    /// Pure read.
    pub fn holders_with_tiers(&self, seg_token_hash: u64) -> HashMap<u64, Tier> {
        let now = Instant::now();
        let g = self.inner.lock();
        match g.holders.get(&seg_token_hash) {
            Some(map) => map
                .iter()
                .filter(|(_, hs)| !self.is_expired(&hs.ts, now))
                .map(|(&inst, hs)| (inst, hs.tier))
                .collect(),
            None => HashMap::new(),
        }
    }

    /// Inspect non-expired residency in eviction and TTL regression tests.
    #[cfg(test)]
    fn snapshot(&self) -> HashMap<u64, HashSet<u64>> {
        let now = Instant::now();
        let g = self.inner.lock();
        g.holders
            .iter()
            .filter_map(|(&h, map)| {
                let live: HashSet<u64> = map
                    .iter()
                    .filter(|(_, hs)| !self.is_expired(&hs.ts, now))
                    .map(|(&inst, _)| inst)
                    .collect();
                (!live.is_empty()).then_some((h, live))
            })
            .collect()
    }

    /// Apply a single EVENT residency delta (from the `pic-residency` event plane,
    /// i.e. ground truth). `Store` inserts/UPGRADES the holder to PERMANENT
    /// (clearing any optimistic timestamp — the "success ⇒ truth" path — and
    /// recording the event's `is_replica`); `Remove` deletes it and prunes the set
    /// if it becomes empty.
    pub fn apply(
        &self,
        seg_token_hash: u64,
        instance_id: u64,
        op: ResidencyOp,
        is_replica: bool,
        tier: Tier,
    ) {
        if !self.mode.accepts_events() {
            return;
        }
        let mut g = self.inner.lock();
        match op {
            ResidencyOp::Store => {
                // Permanent (ts=None): overwrites any prior optimistic Some(t) and
                // records the truthful replica flag + tier from the event. A later
                // Store with a different tier overwrites this one (tier-flip,
                // inv-3); the engine coalesces per-tick to the last store.
                g.holders.entry(seg_token_hash).or_default().insert(
                    instance_id,
                    HolderState {
                        ts: None,
                        is_replica,
                        tier,
                    },
                );
            }
            ResidencyOp::Remove => {
                if let Some(set) = g.holders.get_mut(&seg_token_hash) {
                    set.remove(&instance_id);
                    if set.is_empty() {
                        g.holders.remove(&seg_token_hash);
                    }
                }
            }
        }
    }

    /// Record an OPTIMISTIC holder at dispatch (scatter router write-through). If
    /// the holder is already PERMANENT (a real event Store landed), it stays
    /// permanent. In Hybrid a still-live prediction keeps its original timestamp
    /// so repeated routing cannot extend an unconfirmed prediction indefinitely; an
    /// expired holder starts a fresh prediction window. Expires after
    /// `PIC_OPTIMISTIC_TTL_MS` unless upgraded by a later event `Store`. The
    /// Optimistic-only instead refreshes the TTL and recency on every
    /// dispatch and applies size-based pruning. The optimistic write is
    /// an owner placement, so `is_replica` is `false`
    /// (tentative) until a real event carries the truth.
    pub fn apply_optimistic(&self, seg_token_hash: u64, instance_id: u64, now: Instant) {
        if !self.mode.accepts_optimistic() {
            return;
        }
        let mut g = self.inner.lock();
        if let Some(pruner) = &mut g.pruner {
            let expired = pruner.pop_expired();
            g.remove_holders(expired);
        }
        match g
            .holders
            .entry(seg_token_hash)
            .or_default()
            .entry(instance_id)
        {
            std::collections::hash_map::Entry::Occupied(mut e) => {
                // Permanent and still-live optimistic entries stay unchanged.
                // An expired entry was absent from assignment and is a new prediction.
                if self.mode == PicDirectoryMode::Optimistic || self.is_expired(&e.get().ts, now) {
                    e.get_mut().ts = Some(now);
                }
            }
            std::collections::hash_map::Entry::Vacant(e) => {
                e.insert(HolderState {
                    ts: Some(now),
                    is_replica: false,
                    // Owner placement at dispatch; real tier arrives with the
                    // event Store. Default Device until then.
                    tier: Tier::Device,
                });
            }
        }
        if let Some(pruner) = &mut g.pruner {
            pruner.insert(vec![(seg_token_hash, instance_id)]);
            let pruned = pruner.prune(pruner.entry_count());
            g.remove_holders(pruned);
        }
    }

    /// Drop every entry held by `instance_id` (worker-death cleanup). A dead
    /// worker never emits `Remove` for its segments, so without this its holdings
    /// would linger forever; this takes over the one real job the old TTL did.
    /// No-op for an instance the directory never saw.
    pub fn purge_instance(&self, instance_id: u64) {
        let mut g = self.inner.lock();
        let Inner { holders, pruner } = &mut *g;
        holders.retain(|&hash, set| {
            set.remove(&instance_id);
            if let Some(pruner) = pruner {
                pruner.remove(&(hash, instance_id));
            }
            !set.is_empty()
        });
    }

    /// Test helper without checkpoint observation.
    #[cfg(test)]
    pub(crate) async fn spawn_ingest(
        dir: Arc<PicResidencyDirectory>,
        deltas: tokio::sync::mpsc::Receiver<Vec<u8>>,
    ) {
        Self::spawn_ingest_with_checkpoint_stores(dir, deltas, |_| {}).await;
    }

    /// Ingest loop: consume residency deltas as JSON payloads and apply each.
    /// Runs until `deltas` is closed.
    ///
    /// The stream is a plain `mpsc::Receiver<Vec<u8>>` so this stays pure and
    /// unit-testable — the frontend forwards the real `pic-residency`
    /// `EventSubscriber` into such a channel. Malformed payloads are logged and
    /// skipped, never fatal.
    pub async fn spawn_ingest_with_checkpoint_stores(
        dir: Arc<PicResidencyDirectory>,
        mut deltas: tokio::sync::mpsc::Receiver<Vec<u8>>,
        remember_checkpoint: impl Fn(u64) + Send,
    ) {
        while let Some(payload) = deltas.recv().await {
            let value = match serde_json::from_slice::<serde_json::Value>(&payload) {
                Ok(value) => value,
                Err(e) => {
                    tracing::warn!(
                        error = %e,
                        "pic-residency: skipping malformed delta payload"
                    );
                    continue;
                }
            };
            let items = match value {
                serde_json::Value::Array(items) => items,
                item => vec![item],
            };
            for item in items {
                // Historical PC facts never become segment holders. Old receivers
                // reject this distinct op rather than interpreting it as PIC Store.
                if item.get("op").and_then(|v| v.as_str()) == Some("pc_checkpoint_store") {
                    if let (Some(hash), Some(_instance)) = (
                        item.get("seg_token_hash").and_then(|v| v.as_u64()),
                        item.get("instance_id").and_then(|v| v.as_u64()),
                    ) {
                        remember_checkpoint(hash);
                    }
                    continue;
                }
                match serde_json::from_value::<ResidencyDelta>(item) {
                    Ok(d) => dir.apply(d.seg_token_hash, d.instance_id, d.op, d.is_replica, d.tier),
                    Err(e) => tracing::warn!(
                    error = %e,
                    "pic-residency: skipping malformed delta payload"
                    ),
                }
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[tokio::test]
    async fn checkpoint_stores_bypass_segment_directory_and_preserve_pic_events() {
        let dir = Arc::new(PicResidencyDirectory::new());
        let (tx, rx) = tokio::sync::mpsc::channel(1);
        tx.send(br#"[{"seg_token_hash":11,"instance_id":7,"op":"pc_checkpoint_store"},{"seg_token_hash":11,"instance_id":7,"op":"remove"},{"seg_token_hash":22,"instance_id":7,"op":"store"},{"seg_token_hash":"bad","instance_id":7,"op":"pc_checkpoint_store"}]"#.to_vec()).await.unwrap();
        drop(tx);
        let remembered = std::sync::Mutex::new(Vec::new());
        PicResidencyDirectory::spawn_ingest_with_checkpoint_stores(dir.clone(), rx, |hash| {
            remembered.lock().unwrap().push(hash);
        })
        .await;
        assert_eq!(*remembered.lock().unwrap(), vec![11]);
        assert!(dir.holders(11).is_empty());
        assert_eq!(dir.holders(22), HashSet::from([7]));
        assert!(serde_json::from_str::<ResidencyDelta>(
            r#"{"seg_token_hash":11,"instance_id":7,"op":"pc_checkpoint_store"}"#
        )
        .is_err());
    }

    #[test]
    fn directory_mode_accepts_exact_values_and_defaults_to_hybrid() {
        assert_eq!(PicDirectoryMode::default(), PicDirectoryMode::Hybrid);
        assert_eq!(
            "events".parse::<PicDirectoryMode>().unwrap(),
            PicDirectoryMode::Events
        );
        assert_eq!(
            "optimistic".parse::<PicDirectoryMode>().unwrap(),
            PicDirectoryMode::Optimistic
        );
        assert_eq!(
            "hybrid".parse::<PicDirectoryMode>().unwrap(),
            PicDirectoryMode::Hybrid
        );

        for invalid in ["", "EVENTS", "bogus"] {
            assert!(
                invalid.parse::<PicDirectoryMode>().is_err(),
                "accepted invalid PIC_DIRECTORY_MODE={invalid:?}"
            );
        }
    }

    #[tokio::test(start_paused = true)]
    async fn directory_modes_accept_only_their_configured_sources() {
        let ttl = Some(Duration::from_millis(2000));

        let events = PicResidencyDirectory::with_mode_and_ttl(PicDirectoryMode::Events, ttl);
        events.apply_optimistic(0x10, 7, Instant::now());
        assert!(
            events.holders(0x10).is_empty(),
            "events accepted a prediction"
        );
        events.apply(0x10, 7, ResidencyOp::Store, false, Tier::Host);
        assert_eq!(events.holders(0x10), HashSet::from([7]));
        assert_eq!(events.holders_with_tiers(0x10).get(&7), Some(&Tier::Host));
        events.apply(0x10, 7, ResidencyOp::Remove, false, Tier::Device);
        assert!(events.holders(0x10).is_empty());

        let optimistic =
            PicResidencyDirectory::with_mode_and_ttl(PicDirectoryMode::Optimistic, ttl);
        optimistic.apply(0x20, 7, ResidencyOp::Store, false, Tier::Host);
        assert!(
            optimistic.holders(0x20).is_empty(),
            "optimistic accepted an event/bootstrap Store"
        );
        optimistic.apply_optimistic(0x20, 7, Instant::now());
        optimistic.apply(0x20, 7, ResidencyOp::Store, false, Tier::Host);
        optimistic.apply(0x20, 7, ResidencyOp::Remove, false, Tier::Device);
        assert_eq!(optimistic.holders(0x20), HashSet::from([7]));
        assert_eq!(
            optimistic.holders_with_tiers(0x20).get(&7),
            Some(&Tier::Device),
            "ignored event must not upgrade an optimistic holder"
        );

        let hybrid = PicResidencyDirectory::with_mode_and_ttl(PicDirectoryMode::Hybrid, ttl);
        hybrid.apply_optimistic(0x30, 7, Instant::now());
        hybrid.apply(0x30, 7, ResidencyOp::Store, false, Tier::Host);

        tokio::time::advance(Duration::from_millis(2001)).await;
        assert!(
            optimistic.holders(0x20).is_empty(),
            "optimistic bootstrap substitute became permanent"
        );
        assert_eq!(
            hybrid.holders(0x30),
            HashSet::from([7]),
            "hybrid truth did not upgrade the prediction"
        );
        assert_eq!(hybrid.holders_with_tiers(0x30).get(&7), Some(&Tier::Host));
    }

    #[test]
    fn purge_instance_applies_in_every_directory_mode() {
        for mode in [
            PicDirectoryMode::Events,
            PicDirectoryMode::Optimistic,
            PicDirectoryMode::Hybrid,
        ] {
            let d = PicResidencyDirectory::with_mode_and_ttl(mode, None);
            d.apply(0x40, 7, ResidencyOp::Store, false, Tier::Device);
            d.apply_optimistic(0x40, 7, Instant::now());
            assert_eq!(d.holders(0x40), HashSet::from([7]));
            d.purge_instance(7);
            assert!(d.holders(0x40).is_empty(), "purge ignored mode {mode:?}");
        }
    }

    #[tokio::test(start_paused = true)]
    async fn assignment_snapshot_filters_expired_predictions_and_stays_immutable() {
        let dir = PicResidencyDirectory::with_ttl(Some(Duration::from_millis(10)));
        dir.apply(1, 7, ResidencyOp::Store, true, Tier::Host);
        dir.apply_optimistic(1, 8, Instant::now());
        let snapshot = dir.snapshot_hashes(&[1, 2]);
        assert_eq!(snapshot[&1], HashMap::from([(7, true), (8, false)]));
        assert!(snapshot[&2].is_empty());
        tokio::time::advance(Duration::from_millis(11)).await;
        dir.apply(1, 7, ResidencyOp::Store, false, Tier::Device);
        assert_eq!(
            dir.snapshot_hashes(&[1])[&1],
            HashMap::from([(7, false)])
        );
        assert_eq!(snapshot[&1], HashMap::from([(7, true), (8, false)]));
    }

    #[test]
    fn store_then_query_then_remove() {
        let d = PicResidencyDirectory::new();
        d.apply(0xabc, 7, ResidencyOp::Store, false, Tier::Device);
        d.apply(0xabc, 9, ResidencyOp::Store, false, Tier::Device);
        assert_eq!(d.holders(0xabc), HashSet::from([7, 9]));
        d.apply(0xabc, 7, ResidencyOp::Remove, false, Tier::Device);
        assert_eq!(d.holders(0xabc), HashSet::from([9]));
        assert!(d.holders(0xdead).is_empty()); // miss -> empty (advisory)
    }

    #[test]
    fn purge_instance_drops_only_that_instances_holdings() {
        let d = PicResidencyDirectory::new();
        // Seg A held by 7 and 9; seg B held by 7 only.
        d.apply(0xa, 7, ResidencyOp::Store, false, Tier::Device);
        d.apply(0xa, 9, ResidencyOp::Store, false, Tier::Device);
        d.apply(0xb, 7, ResidencyOp::Store, false, Tier::Device);

        d.purge_instance(7);

        // A loses 7 but keeps 9; B becomes empty and is pruned.
        assert_eq!(d.holders(0xa), HashSet::from([9]), "only worker 7 removed");
        assert!(d.holders(0xb).is_empty(), "seg held only by 7 is dropped");

        // Purging an instance the directory never saw is a no-op.
        d.purge_instance(12345);
        assert_eq!(d.holders(0xa), HashSet::from([9]));
    }

    #[tokio::test]
    async fn ingest_applies_deltas_and_skips_malformed() {
        let dir = Arc::new(PicResidencyDirectory::new());
        let (tx, rx) = tokio::sync::mpsc::channel::<Vec<u8>>(8);

        // Legacy payload (no tier field) -> defaults to Device.
        tx.send(br#"{"seg_token_hash": 2748, "instance_id": 7, "op": "store"}"#.to_vec())
            .await
            .unwrap();
        // Payload carrying an explicit host tier.
        tx.send(
            br#"{"seg_token_hash": 2748, "instance_id": 9, "op": "store", "tier": "host"}"#
                .to_vec(),
        )
        .await
        .unwrap();
        tx.send(b"this is not json".to_vec()).await.unwrap(); // malformed -> skipped
        tx.send(br#"{"seg_token_hash": 2748, "instance_id": 7, "op": "remove"}"#.to_vec())
            .await
            .unwrap();
        tx.send(
            br#"[{"seg_token_hash": 99, "instance_id": 7, "op": "store"},{"seg_token_hash":"bad","instance_id":8,"op":"store"},{"seg_token_hash":100,"instance_id":9,"op":"store","tier":"host"}]"#.to_vec(),
        )
        .await
        .unwrap();
        drop(tx); // close channel so the loop terminates

        PicResidencyDirectory::spawn_ingest(dir.clone(), rx).await;

        assert_eq!(dir.holders(2748), HashSet::from([9]));
        // Wire tier round-trips: the host-tier holder is recorded as Host.
        assert_eq!(dir.holders_with_tiers(2748).get(&9), Some(&Tier::Host));
        assert_eq!(dir.holders(99), HashSet::from([7]));
        assert_eq!(dir.holders(100), HashSet::from([9]));
        assert_eq!(dir.holders_with_tiers(100).get(&9), Some(&Tier::Host));
    }

    #[tokio::test(start_paused = true)]
    async fn default_optimistic_entry_expires_after_five_seconds() {
        let d = PicResidencyDirectory::new();
        assert_eq!(d.optimistic_ttl(), Some(Duration::from_millis(5000)));
        d.apply_optimistic(0xabc, 7, Instant::now());
        assert_eq!(d.holders(0xabc), HashSet::from([7]), "present before TTL");

        tokio::time::advance(Duration::from_millis(5000)).await;
        assert_eq!(
            d.holders(0xabc),
            HashSet::from([7]),
            "still present at 5000ms"
        );

        tokio::time::advance(Duration::from_millis(1)).await; // now 5001ms
        assert!(
            d.holders(0xabc).is_empty(),
            "optimistic entry self-healed after TTL"
        );
    }

    #[tokio::test(start_paused = true)]
    async fn optimistic_only_redispatch_refreshes_native_ttl() {
        let d = PicResidencyDirectory::with_mode_and_ttl(
            PicDirectoryMode::Optimistic,
            Some(Duration::from_secs(2)),
        );
        d.apply_optimistic(1, 7, Instant::now());
        tokio::time::advance(Duration::from_millis(1500)).await;
        d.apply_optimistic(1, 7, Instant::now());
        tokio::time::advance(Duration::from_millis(501)).await;
        assert_eq!(d.holders(1), HashSet::from([7]));
        tokio::time::advance(Duration::from_millis(1500)).await;
        assert!(d.holders(1).is_empty());
    }

    #[tokio::test(start_paused = true)]
    async fn optimistic_only_prunes_oldest_holders_and_forgets_departed_workers() {
        let mut d = PicResidencyDirectory::with_mode_and_ttl(
            PicDirectoryMode::Optimistic,
            Some(Duration::from_secs(120)),
        );
        d.inner.get_mut().pruner = Some(PruneManager::new(
            50,
            PicPruneConfig {
                ttl: Duration::from_secs(120),
                max_tree_size: 4,
                prune_target_ratio: 0.5,
            },
        ));
        for (hash, worker) in [(1, 7), (1, 8), (2, 7), (3, 8)] {
            d.apply_optimistic(hash, worker, Instant::now());
            tokio::time::advance(Duration::from_millis(1)).await;
        }
        d.apply_optimistic(1, 7, Instant::now());
        tokio::time::advance(Duration::from_millis(1)).await;
        d.apply_optimistic(4, 8, Instant::now());
        assert_eq!(
            d.snapshot(),
            HashMap::from([(1, HashSet::from([7])), (4, HashSet::from([8]))])
        );
        d.purge_instance(8);
        for hash in [5, 6, 7] {
            d.apply_optimistic(hash, 7, Instant::now());
        }
        assert_eq!(
            d.snapshot().len(),
            4,
            "departed worker consumed index capacity"
        );
        tokio::time::advance(Duration::from_secs(121)).await;
        d.apply_optimistic(1, 7, Instant::now());
        assert_eq!(
            d.snapshot(),
            HashMap::from([(1, HashSet::from([7]))]),
            "expiry removed a fresh reinsertion"
        );
    }

    #[tokio::test(start_paused = true)]
    async fn redispatch_does_not_keep_an_unconfirmed_holder_alive() {
        let d = PicResidencyDirectory::with_ttl(Some(Duration::from_millis(2000)));
        d.apply_optimistic(0xabc, 7, Instant::now());

        tokio::time::advance(Duration::from_millis(1500)).await;
        d.apply_optimistic(0xabc, 7, Instant::now());
        tokio::time::advance(Duration::from_millis(501)).await;
        assert!(
            d.snapshot_hashes(&[0xabc])[&0xabc].is_empty(),
            "redispatch extended the original unconfirmed holder deadline"
        );

        d.apply_optimistic(0xabc, 7, Instant::now());
        assert_eq!(
            d.holders(0xabc),
            HashSet::from([7]),
            "a fresh prediction did not replace the expired holder"
        );
    }

    #[tokio::test(start_paused = true)]
    async fn event_store_upgrades_optimistic_to_permanent() {
        let d = PicResidencyDirectory::with_ttl(Some(Duration::from_millis(2000)));
        d.apply_optimistic(0xabc, 7, Instant::now());
        // Real residency event lands (worker actually cached) -> permanent.
        d.apply(0xabc, 7, ResidencyOp::Store, false, Tier::Device);

        tokio::time::advance(Duration::from_millis(5000)).await;
        assert_eq!(
            d.holders(0xabc),
            HashSet::from([7]),
            "event Store upgraded optimistic to permanent; survives TTL"
        );
    }

    #[tokio::test(start_paused = true)]
    async fn ttl_zero_never_expires() {
        // None == explicit PIC_OPTIMISTIC_TTL_MS=0: opt out of expiry.
        let d = PicResidencyDirectory::with_ttl(None);
        d.apply_optimistic(0xabc, 7, Instant::now());
        tokio::time::advance(Duration::from_secs(3600)).await;
        assert_eq!(
            d.holders(0xabc),
            HashSet::from([7]),
            "TTL disabled -> optimistic entry never expires"
        );
    }

    #[tokio::test(start_paused = true)]
    async fn remove_and_snapshot_respect_optimistic_and_truth() {
        let d = PicResidencyDirectory::with_ttl(Some(Duration::from_millis(2000)));
        d.apply(0xa, 7, ResidencyOp::Store, false, Tier::Device); // permanent truth
        d.apply_optimistic(0xa, 9, Instant::now()); // optimistic
        d.apply_optimistic(0xb, 7, Instant::now()); // optimistic

        // Snapshot sees both holders of 0xa and the optimistic 0xb.
        let snap = d.snapshot();
        assert_eq!(snap.get(&0xa), Some(&HashSet::from([7, 9])));
        assert_eq!(snap.get(&0xb), Some(&HashSet::from([7])));

        // Remove works on an optimistic entry.
        d.apply(0xa, 9, ResidencyOp::Remove, false, Tier::Device);
        assert_eq!(d.holders(0xa), HashSet::from([7]));

        // After TTL: optimistic 0xb self-heals; permanent 0xa/7 survives.
        tokio::time::advance(Duration::from_millis(2001)).await;
        let snap = d.snapshot();
        assert_eq!(
            snap.get(&0xa),
            Some(&HashSet::from([7])),
            "truth survives TTL"
        );
        assert!(
            snap.get(&0xb).is_none(),
            "optimistic 0xb expired out of snapshot"
        );
    }

    #[test]
    fn replica_store_is_a_flagged_holder_and_routable() {
        let d = PicResidencyDirectory::new();
        d.apply(0x5e6, 7, ResidencyOp::Store, false, Tier::Device); // owner
        d.apply(0x5e6, 9, ResidencyOp::Store, true, Tier::Device); // transfer-injected replica
        // Routing sees BOTH holders (replica included).
        assert_eq!(d.holders(0x5e6), HashSet::from([7, 9]));
        // Replica-ness is carried per holder for future policy.
        let flags = d.holders_with_flags(0x5e6);
        assert_eq!(flags.get(&7), Some(&false), "owner not a replica");
        assert_eq!(flags.get(&9), Some(&true), "replica flagged");
        // Remove drops the replica holder + its flag.
        d.apply(0x5e6, 9, ResidencyOp::Remove, true, Tier::Device);
        assert_eq!(d.holders(0x5e6), HashSet::from([7]));
        assert!(d.holders_with_flags(0x5e6).get(&9).is_none());
    }

    #[tokio::test(start_paused = true)]
    async fn event_store_upgrades_optimistic_and_sets_replica_flag() {
        let d = PicResidencyDirectory::with_ttl(Some(Duration::from_millis(2000)));
        d.apply_optimistic(0x5e6, 9, Instant::now()); // optimistic → is_replica tentative false
        assert_eq!(d.holders_with_flags(0x5e6).get(&9), Some(&false));
        // Real replica Store lands: upgrades to permanent AND sets the truthful flag.
        d.apply(0x5e6, 9, ResidencyOp::Store, true, Tier::Device);
        tokio::time::advance(Duration::from_millis(5000)).await;
        assert_eq!(
            d.holders(0x5e6),
            HashSet::from([9]),
            "upgraded → survives TTL"
        );
        assert_eq!(
            d.holders_with_flags(0x5e6).get(&9),
            Some(&true),
            "event Store set is_replica=true on upgrade"
        );
    }

    #[test]
    fn store_with_host_tier_records_host_holder() {
        let d = PicResidencyDirectory::new();
        d.apply(0xabc, 7, ResidencyOp::Store, false, Tier::Host);
        // Holder is a normal routable hit target...
        assert_eq!(d.holders(0xabc), HashSet::from([7]));
        // ...and its tier is recorded as Host (metadata).
        assert_eq!(d.holders_with_tiers(0xabc).get(&7), Some(&Tier::Host));
    }

    #[test]
    fn tier_flip_device_host_device_leaves_device() {
        // inv-3: a later Store overwrites the tier; the engine coalesces per-tick
        // to the last store, so device -> host -> device lands on Device.
        let d = PicResidencyDirectory::new();
        d.apply(0xabc, 7, ResidencyOp::Store, false, Tier::Device);
        assert_eq!(d.holders_with_tiers(0xabc).get(&7), Some(&Tier::Device));
        d.apply(0xabc, 7, ResidencyOp::Store, false, Tier::Host);
        assert_eq!(d.holders_with_tiers(0xabc).get(&7), Some(&Tier::Host));
        d.apply(0xabc, 7, ResidencyOp::Store, false, Tier::Device);
        assert_eq!(
            d.holders_with_tiers(0xabc).get(&7),
            Some(&Tier::Device),
            "tier-flip settles on the last store"
        );
        // The holder never stopped being a valid hit target through the flips.
        assert_eq!(d.holders(0xabc), HashSet::from([7]));
    }

    #[test]
    fn host_tier_holder_is_a_routable_hit_target() {
        // Routing is tier-blind (spec §3.3): a host-tier holder is as valid a
        // candidate as a device-tier one — both appear in holders()/snapshot().
        let d = PicResidencyDirectory::new();
        d.apply(0xf00, 7, ResidencyOp::Store, false, Tier::Device); // device holder
        d.apply(0xf00, 9, ResidencyOp::Store, false, Tier::Host); // host holder
        assert_eq!(
            d.holders(0xf00),
            HashSet::from([7, 9]),
            "host-tier holder remains a candidate alongside the device-tier one"
        );
        assert_eq!(d.snapshot().get(&0xf00), Some(&HashSet::from([7, 9])));
        let tiers = d.holders_with_tiers(0xf00);
        assert_eq!(tiers.get(&7), Some(&Tier::Device));
        assert_eq!(tiers.get(&9), Some(&Tier::Host));
    }

    #[tokio::test]
    async fn resync_rebuilds_tiers() {
        // The resync/bootstrap path rebuilds holders via apply(); each Store
        // carries the holder's current tier, so the rebuilt directory reflects it.
        let dir = Arc::new(PicResidencyDirectory::new());
        let (tx, rx) = tokio::sync::mpsc::channel::<Vec<u8>>(8);
        tx.send(
            br#"{"seg_token_hash": 10, "instance_id": 1, "op": "store", "tier": "device"}"#
                .to_vec(),
        )
        .await
        .unwrap();
        tx.send(
            br#"{"seg_token_hash": 10, "instance_id": 2, "op": "store", "tier": "host"}"#.to_vec(),
        )
        .await
        .unwrap();
        drop(tx);
        PicResidencyDirectory::spawn_ingest(dir.clone(), rx).await;

        let tiers = dir.holders_with_tiers(10);
        assert_eq!(tiers.get(&1), Some(&Tier::Device), "resync device holder");
        assert_eq!(tiers.get(&2), Some(&Tier::Host), "resync host holder");
    }

    #[test]
    fn python_replica_hash_matches_rust_directory_key() {
        // The engine (picache.py:_seg_token_hash_from_ids) gives a transfer-injected
        // replica its directory key as xxh3-64 (seed 0) over token ids as u32 LE —
        // byte-identical to the frontend preprocessor's pic_seg_token_hash. If these
        // diverge, replicas land under the WRONG key and poison the directory. Lock
        // the cross-impl contract with values measured from Python
        // (xxhash.xxh3_64_intdigest(np.asarray(ids, "<u4").tobytes(), seed=0)).
        fn h(ids: &[u32]) -> u64 {
            let mut b = Vec::with_capacity(ids.len() * 4);
            for &t in ids {
                b.extend_from_slice(&t.to_le_bytes());
            }
            xxhash_rust::xxh3::xxh3_64(&b)
        }
        assert_eq!(h(&[1, 2, 3]), 7764052002911021640);
        assert_eq!(h(&[100, 200, 300, 400]), 5508883643169753380);
        assert_eq!(h(&[0]), 5238470482016868669);
    }
}
