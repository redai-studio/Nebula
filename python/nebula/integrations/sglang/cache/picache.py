"""PICache: segment-granularity position-independent cache for hybrid models.

"""
from __future__ import annotations

from array import array

import logging
import heapq
import os
import time
from dataclasses import dataclass
from itertools import count
from typing import Any, Dict, List, Optional, Tuple

import torch

logger = logging.getLogger(__name__)

from sglang.srt.mem_cache.base_prefix_cache import (
    BasePrefixCache,
    DecLockRefParams,
    DecLockRefResult,
    EvictParams,
    EvictResult,
    IncLockRefResult,
    MatchPrefixParams,
    MatchResult,
)
from sglang.srt.mem_cache.evict_policy import EvictionStrategy, LFUStrategy, LRUStrategy
from sglang.srt.mem_cache.unified_cache.components import get_and_increase_time_counter
from nebula.integrations.sglang.cache.prefix_keys import segment_cache_key, segment_role_index
from nebula.integrations.sglang.serving.segments import resolve_segment_roles, seg_is_cacheable
from nebula.integrations.sglang.execution.segment_plan import (
    prepare_reuse_plan, reset_reuse_plan,
)
from sglang.srt.runtime_context import get_server_args
from nebula.integrations.sglang.cache import allocation


def _segment_token_ids(origin, start, end):
    # ScopedTokens already stores contiguous int64 IDs; preserve an owned copy.
    if isinstance(origin, array) and origin.typecode == "q" and 0 <= start < end <= len(origin):
        return torch.frombuffer(origin, dtype=torch.int64, count=end-start, offset=start*8).clone()
    return torch.tensor(origin[start:end], dtype=torch.int64)


def pic_global_segments(req):
    """Contextual segments own only request-private storage, at any position."""
    return {tuple(span) for i, span in enumerate(req.pic_segments or ())
            if not seg_is_cacheable(req, i)}


@dataclass
class _HostReload:
    entry: SegmentEntry
    kv: torch.Tensor
    state: Optional[torch.Tensor]
    state_slot: Optional[int]
    layers: Any = None
    completion: Any = None
    safe_to_free: bool = True


@dataclass
class SegmentEntry:
    """One cached segment's footprint.

    Field naming intentionally mirrors `mem_cache/radix_cache.py:TreeNode` so
    that the existing `EvictionStrategy` classes (LRUStrategy/FIFOStrategy/...)
    duck-type on us without modification.
    """
    seg_hash: bytes
    full_kv_slots: torch.Tensor          # int64, len == segment length
    token_ids: torch.Tensor              # for hash-collision fallback compare
    # RedKnot z_off (docs/algorithms.md#redknot):
    # per-layer local-head attention OUTPUT captured at prime, so reuse can skip
    # recomputing local-head attention. Dict {layer_id: tensor}, each tensor is
    # [seg_len, num_local(layer), v_head_dim] on CPU (loaded to GPU at reuse);
    # only layers that have local heads appear. None for non-RedKnot entries.
    z_off: Optional[dict] = None
    # MambaPool slot id, or None for non-hybrid models (e.g. DeepSeek) that
    # have no Mamba/SSM state to cache.
    mamba_state_slot: Optional[int] = None
    lock_ref: int = 0
    last_access_time: float = 0.0
    creation_time: float = 0.0
    hit_count: int = 0
    priority: int = 0
    # Router-directory key (u64 seg_token_hash) for standalone scatter entries.
    seg_token_hash: Optional[int] = None
    # True if obtained via transfer (inject_received_segment) rather than computed
    # locally — i.e. a redundant replica whose owner lives on another worker.
    is_replica: bool = False
    host_value: Optional[torch.Tensor] = None       # KV host indices (device-absent copy)
    mamba_host_value: Optional[int] = None          # mamba host slot
    # Over-quota scatter data lives only until its active transfer/request ends.
    transient: bool = False


def acquire_segment_lock(cache, entry, count=1):
    """Acquire a Python hold and account only the unlocked-to-locked boundary."""
    was_locked = entry.lock_ref > 0
    entry.lock_ref += count
    if not was_locked and entry.lock_ref > 0:
        cache._account_locked_entry(entry, 1)


def release_segment_lock(cache, entry, count=1):
    """Release one request/transfer hold; active-only data has no idle lifetime."""
    if entry.lock_ref > 0:
        entry.lock_ref -= count
        if entry.lock_ref <= 0:
            cache._account_locked_entry(entry, -1)
        if entry.lock_ref == 0 and getattr(entry, "transient", False):
            cache._drop_entry(entry)


def _entry_tier(e: SegmentEntry) -> str:
    """Derived residency tier of a SegmentEntry (spec §3.1).

    Device dominates host: an entry with device slots is device-tier even if a
    host copy also exists. Mirrors the established idiom used throughout this
    file (`full_kv_slots is None and host_value is not None` == host-only; e.g.
    picache.py membership at demote and load-back).
    """
    if e.full_kv_slots is not None:
        return "device"
    if e.host_value is not None:
        return "host"
    raise ValueError(
        f"SegmentEntry seg_hash={getattr(e, 'seg_hash', b'').hex()} has neither "
        "device (full_kv_slots) nor host (host_value) residency; it should have "
        "been dropped"
    )


@dataclass
class _PICMatchLock:
    entries: tuple
    radix_lock: Any = None
    released: bool = False


class PICache(BasePrefixCache):
    """Segment-granularity position-independent cache.

    Match semantics: any subset of pic_segments may hit, in any order;
    last segment is never cached.
    """

    def __init__(
        self,
        req_to_token_pool,
        token_to_kv_pool_allocator,
        mamba_pool,
        page_size: int,
        disable: bool,
        enable_metrics: bool = False,
        *,
        algorithm,
    ):
        if algorithm is None:
            raise ValueError("PICache requires a configured PIC algorithm")
        directory_mode = os.environ.get("PIC_DIRECTORY_MODE", "hybrid")
        if directory_mode not in ("events", "optimistic", "hybrid"):
            raise ValueError(
                f"invalid PIC_DIRECTORY_MODE={directory_mode!r}; expected events, "
                "optimistic, or hybrid"
            )
        self._pic_directory_mode = directory_mode
        self._pic_residency_emission_enabled = directory_mode != "optimistic"
        logger.info("PICache directory mode: %s", directory_mode)
        self.req_to_token_pool = req_to_token_pool
        self.token_to_kv_pool_allocator = token_to_kv_pool_allocator
        self.mamba_pool = mamba_pool
        self.dummy_token_ids: tuple[int, ...] = ()
        # v0.5.14 split slot alloc/free out of MambaPool into MambaSlotAllocator.
        # PICache manages mamba slots directly, so route through the allocator.
        # None for non-hybrid models (e.g. DeepSeek): no Mamba/SSM state exists,
        # so no Mamba slots are ever allocated/read/freed on that branch.
        self.mamba_allocator = getattr(req_to_token_pool, "mamba_allocator", None)
        self.page_size = page_size
        self.disable = disable
        self._backed_evict_first = os.environ.get("PIC_BACKED_EVICT_FIRST", "1") == "1"
        self._host_device_evict_first = (
            os.environ.get("PIC_HOST_DEVICE_EVICT_FIRST", "1") == "1"
        )
        # xxhash is a HARD dependency of the PIC directory: a transfer-injected
        # replica's directory key (`_seg_token_hash_from_ids`) must be byte-
        # identical to the frontend's `pic_seg_token_hash`, or replicas land under
        # the wrong key — and a SILENT fallback would make them permanently
        # invisible, re-opening the ~8pt hit deficit with no signal. Assert at
        # construction (PIC enabled) so we fail LOUD at startup, not on the first
        # replica in the request hot path.
        if not disable:
            try:
                import xxhash  # noqa: F401
            except Exception as e:
                raise RuntimeError(
                    "xxhash required for PIC directory-key parity; refusing to "
                    "run with silent replica-invisibility"
                ) from e
        self.algorithm = algorithm
        # Device->host tier: set during hierarchical cache initialization (R3). B3/B4
        # READ this to drive load-back through the native HiCache controller.
        self._hicache_controller = None
        # Foreign-ack bookkeeping for the shared hicache controller (spec §4.5).
        # Sentinel ids start at -1000 and decrement; -1 is reserved by the
        # controller (merge_ops placeholder, hybrid_cache_controller.py:95) so we
        # never use it. _pic_pending maps sentinel -> (entry, kind, pinned_device_slots).
        self._pic_pending: Dict[int, tuple] = {}
        self._pic_sentinel = -1000
        self._early_loads = {}

        self._active_kv_reqs = {}
        self._entries: Dict[bytes, SegmentEntry] = {}
        self._resident_full_tokens = self._resident_mamba_slots = 0
        self._locked_full_tokens = self._locked_mamba_slots = 0
        self._pic_hit_progress = None
        # host-LRU over SegmentEntry (spec §4.5): membership = host-resident AND
        # device-absent (host_value set, full_kv_slots None). Appended on demote
        # (oldest at front), popped on host-full. A B4 load-back rebind sets
        # full_kv_slots -> the entry auto-drops out of membership (lazily cleaned
        # at pop). Symmetric to the device-side _entries LRU; NOT radix's
        # TreeNode-based drive_host_eviction (spec §4.5). Empty unless hierarchical.
        self._host_lru: List[SegmentEntry] = []
        eviction_policy = os.environ.get("PIC_SEGMENT_EVICT_POLICY", "lru")
        strategies = {"lru": LRUStrategy, "lfu": LFUStrategy}
        if eviction_policy not in strategies:
            raise ValueError("PIC_SEGMENT_EVICT_POLICY must be lru or lfu")
        self.eviction_strategy: EvictionStrategy = strategies[eviction_policy]()
        # Redundancy control (A/B flag, spec §9 取舍1): when set, evict transfer-
        # injected replicas before any locally-owned segment. In the tier regime
        # replicas are DROPPED (not demoted) at eviction and skip host backup
        # (_should_back_to_host). Locally computed provenance does not prove global
        # uniqueness, so replica-first can still change device redundancy. Default
        # ON; set PIC_REPLICA_EVICT_FIRST=0 for uniform LRU within each backup class.
        self._replica_evict_first = (
            os.environ.get("PIC_REPLICA_EVICT_FIRST", "1") == "1"
        )
        self._inflight_full_tokens: int = 0
        self._inflight_mamba_slots: int = 0
        # PIC C3: residency deltas (scatter seg_token_hash store/remove) queued here
        # and drained by the owning Scheduler onto its _pic_out_queue each tick
        # (same channel as scatter envelopes). Untouched for non-scatter caches.
        # Keyed by seg_token_hash so intra-tick churn COALESCES: on this worker a
        # seg_token_hash maps to at most one entry, so the net per-tick op is well
        # defined. A store followed by a remove in the same undrained batch (the
        # inject→evict-first replica storm) cancels to nothing; later ops overwrite
        # earlier ones (latest-wins). This preserves router↔worker view-consistency
        # at every drain boundary while killing the store/remove event storm that
        # regressed high-volume scatter (task-16 scatter@32).
        self._pic_residency_deltas: Dict[int, Any] = {}

        if enable_metrics:
            self.init_metrics_collector()

    def _pic_publish_ready(self, entry, ready_event=None, *, received=False) -> bool:
        progress = self.__dict__.get("_pic_hit_progress")
        if progress is None or self._entries.get(entry.seg_hash) is not entry:
            return False
        if any(en is entry and kind in ("load", "early_load")
               for en, kind, _ in self._pic_pending.values()):
            return False  # Enqueue-rebound device slots still have an H2D writer.
        if received:
            return progress.publish(entry, received=True)
        return progress.publish(entry, ready_event=ready_event)

    def _pic_pin_snapshot(self):
        progress = self.__dict__.get("_pic_hit_progress")
        return None if progress is None else progress.pin_snapshot()

    def _pic_entry_pinned(self, entry, pins=None) -> bool:
        if pins is not None:
            return entry.lock_ref > 0 or id(entry) in pins
        progress = self.__dict__.get("_pic_hit_progress")
        return entry.lock_ref > 0 or (
            progress is not None and progress.pin_count(entry) > 0
        )

    def _pic_retire_ready(self, entry) -> bool:
        progress = self.__dict__.get("_pic_hit_progress")
        # retire rejects both active DMA leases and unapplied native accesses.
        return progress is None or progress.retire(entry)

    def _pic_drain_hit_touches(self) -> None:
        progress = self.__dict__.get("_pic_hit_progress")
        if progress is None or self.__dict__.get("_pic_draining_hit_touches", False):
            return
        if not progress.has_events():
            return
        self._pic_draining_hit_touches = True
        try:
            touches = progress.drain_touches()
            for entry, sequence in touches:
                if self._entries.get(entry.seg_hash) is not entry:
                    continue
                entry.last_access_time = max(entry.last_access_time, sequence)
                self._pic_inc_hit_count(entry)
            if touches:
                progress.ack_touches(touches[-1][1])
            for entry in progress.released_entries():
                if self._entries.get(entry.seg_hash) is not entry:
                    continue
                if entry.transient and entry.lock_ref == 0:
                    self._drop_entry(entry)
                else:
                    self._pic_publish_ready(entry)
        finally:
            self._pic_draining_hit_touches = False

    def _next_sentinel(self) -> int:
        s = self._pic_sentinel
        self._pic_sentinel -= 1
        return s

    def pic_mark_host_xfer(self, entry: SegmentEntry) -> int:
        """Pin a host-only segment against host eviction while its host->peer
        scatter WRITE is in flight (inv-7, symmetric to the device lock_ref pin).

        Registers a NO-FREE "host_xfer" sentinel in the SAME _pic_pending dict the
        device evict exclusion and the host-victim selection read, so the segment
        drops out of host-tier eviction until the DMA drains. Returns the sentinel
        id to hand back to pic_clear_host_xfer on WRITE completion."""
        sentinel = self._next_sentinel()
        self._pic_pending[sentinel] = (entry, "host_xfer", None)
        return sentinel

    def pic_clear_host_xfer(self, sentinel: int) -> None:
        """Release a host_xfer pin on scatter WRITE completion. NO-FREE, like the
        wt_backup ack branch in on_hicache_ack: popping the sentinel is the whole
        effect — the segment becomes host-evictable again."""
        self._pic_pending.pop(sentinel, None)

    def alloc_for_extend(self, batch):
        result = allocation.alloc_for_extend(batch)
        # Native decode increments these lengths from the prefill frontier;
        # release_kv_cache uses them to reclaim the complete row, including decode.
        for req, seq_len in zip(batch.reqs, batch.seq_lens_cpu.tolist()):
            self._active_kv_reqs[id(req.kv)] = req
            req.kv.cache_protected_len = getattr(req, "uni_radix_prefix_len", 0)
            req.kv.kv_allocated_len = seq_len
            req.kv.kv_committed_len = seq_len
        return result

    def checkpoint(self, req, *, up_to, **kwargs):
        self.cache_unfinished_req(req, **kwargs)

    def prefix_device_indices(self, req):
        return req._pic_prefix_indices[:req.prefix_len]

    def lock_request(self, req):
        return self.lock(req)

    def temporary_match_lock(self, req):
        entries = tuple((getattr(req, "pic_segment_entries", None) or {}).values())
        for entry in entries:
            acquire_segment_lock(self, entry)
        return _PICMatchLock(entries)

    def lock(self, node):
        return None if node is None else super().lock(node)

    def supports_prefix_sharing(self):
        return not self.disable

    def root_node_handle(self, extra_key=None):
        return None

    def dfs_weight_order(self, node_handles):
        return list(range(len(node_handles)))

    def free_kv_row(self, kv, ranges):
        req = self._active_kv_reqs.get(id(kv))
        shared = list(req.pic_borrowed_hit_slots.values()) if req is not None else []
        if not shared:
            return super().free_kv_row(kv, ranges)
        # Scatter hit rows borrow the public segment's slots without owning them.
        row = self.req_to_token_pool.req_to_token[kv.req_pool_idx]
        borrowed = torch.cat(shared)
        for start, end in ranges:
            indices = row[start:end]
            owned = indices[~torch.isin(indices, borrowed)]
            if owned.numel():
                self.token_to_kv_pool_allocator.free(owned)

    def on_release(self, req, *, checkpointed):
        # Native release already returned the request-owned KV row.
        self.release_segment_workspace(req)
        miss_slots = getattr(req, "pic_miss_segment_slots", None) or {}
        settled = getattr(req, "pic_settled_miss_segments", ())
        orphan_public, orphan_mamba = [], []
        for key, (priv, public, mamba) in miss_slots.items():
            if key in settled:
                continue
            if public is not None:
                orphan_public.append(public)
            if mamba is not None:
                orphan_mamba.append(mamba)
        if orphan_public:
            self.token_to_kv_pool_allocator.free(torch.cat(orphan_public))
        if orphan_mamba:
            device = next(iter(miss_slots.values()))[0].device
            self.mamba_allocator.free(
                torch.tensor(orphan_mamba, dtype=torch.int64, device=device)
            )
        if req.pic_inflight_tokens or req.pic_inflight_mamba:
            self._remove_req_inflight(req, req.pic_inflight_tokens, req.pic_inflight_mamba)
        miss_slots.clear()
        req.pic_owned_hit_slots.clear()
        if req.kv.mamba_pool_idx is not None and hasattr(self.req_to_token_pool, "free_mamba_cache"):
            self.req_to_token_pool.free_mamba_cache(req)
        if not getattr(req, "_pic_locks_released", False):
            self.release_req_segment_locks(req)
        self._active_kv_reqs.pop(id(req.kv), None)

    def unlock(self, lock):
        if isinstance(lock, _PICMatchLock):
            if not lock.released:
                for entry in lock.entries:
                    release_segment_lock(self, entry)
                lock.released = True
            return
        if lock is not None and not getattr(lock.node, "_pic_locks_released", False):
            self.release_req_segment_locks(lock.node)

    @property
    def full_kv_pool_host(self):
        controller = self._hicache_controller
        return controller.mem_pool_host if controller is not None else None

    def init_hicache(self, controller, write_lru_size: int = 8) -> None:
        # Native method-style tier enablement (mirrors
        # UnifiedRadixCache.init_hicache, spec §3.8): internalize the device->host
        # controller wiring UniCache used to poke in from the factory. B3/B4 READ
        # _hicache_controller to drive load-back through the shared HiCache
        # controller. OFF path never calls this -> _hicache_controller stays None.
        self._hicache_controller = controller
        self.cache_controller = controller
        self.write_lru_size = write_lru_size

    def try_hicache_ack(self, ack_id: int) -> bool:
        if ack_id not in self._pic_pending and ack_id not in self.__dict__.get("_pic_synced_write_acks", ()):
            return False
        self.on_hicache_ack(ack_id)
        return True

    def on_hicache_ack(self, ack_id: int) -> None:
        self._pic_drain_hit_touches()
        # A synchronous demote leaves exactly one delivery on the shared queue.
        if ack_id in self.__dict__.get("_pic_synced_write_acks", ()):
            self._pic_synced_write_acks.remove(ack_id)
            return
        entry, kind, pinned = self._pic_pending.pop(ack_id)
        if kind in ("load", "early_load"):
            self._early_loads.pop(ack_id, None)
        if kind == "early_load":
            if entry.seg_token_hash is not None:
                self._emit_residency(entry.seg_token_hash, "store", entry.is_replica, tier="device")
            release_segment_lock(self, entry)
        elif kind == "write":
            # ONLY safe point to free the device source of a demote write-back
            # (spec §4.3): DMA done, source slot can be reclaimed. Then finalize
            # the entry to host-only (device-absent) and add it to the host-LRU —
            # done HERE, not at submit, so match_prefix never sees a host-only
            # predicate while the host DMA is still in flight (would re-load-back
            # from an incomplete host copy). B5's demote write-back is the sole
            # kind=="write" producer (B3 write-through deliberately does not
            # register), so this finalize only fires for a demote.
            if self._pic_entry_pinned(entry) or not self._pic_retire_ready(entry):
                # Re-locked while the demote write was in flight. Between demote
                # (device still resident: full_kv_slots set) and this ack, a new
                # request matched the segment as a DEVICE hit (match_prefix skips
                # load-back because full_kv_slots is not None) and inc_lock_ref'd
                # it. The device slots are now owned by that live forward — freeing
                # them here corrupts it. The host copy is already complete
                # (host_value/mamba_host_value were set at demote-submit) and
                # persists for a future demote (the write_through-sync branch of
                # _demote_or_drop will free device once lock_ref hits 0). So: leave
                # device resident, do NOT free, do NOT join host-LRU. Sentinel is
                # already popped above.
                self._pic_publish_ready(entry)
                return
            self._free_device_slots(pinned)
            self._set_device_slots(entry, None, None)
            self._host_lru_add(entry)
            # device→host demote (write_back ack landed, entry now host-only): the
            # segment survives on host, so re-advertise it as host-resident (reuse
            # store, tier flips; spec §3.2). Unique-only — replicas never reach the
            # write_back demote path (P1.6 routes them to drop).
            if entry.seg_token_hash is not None:
                self._emit_residency(
                    entry.seg_token_hash, "store", entry.is_replica, tier="host"
                )
        # kind == "load": enqueue-rebind already swapped entry.full_kv_slots at
        # submit time (spec §4.2.3); nothing to do here.
        # kind == "wt_backup": write-through backup completed -> host copy now valid.
        # The segment stays device-resident (write-through is a copy); do NOT free.
        # Popping it above is the whole effect: the entry drops out of evict()'s
        # in-flight exclusion and becomes freely evictable again.
        if (self.__dict__.get("_pic_hit_progress") is not None
                and entry.transient and entry.lock_ref == 0):
            self._drop_entry(entry)
            return
        self._pic_publish_ready(entry)

    def _free_device_slots(self, pinned) -> None:
        # Free the device source slots (KV + mamba) pinned for a demote write-back
        # once its DMA to host is acked. Same two primitives the LRU evictor uses
        # (evict_segments, picache.py free-entry path): token_to_kv_pool_allocator.free
        # + mamba_allocator.free. pinned = (full_kv_slots, mamba_state_slot | None).
        kv_slots, mamba_slot = pinned
        self.token_to_kv_pool_allocator.free(kv_slots)
        if mamba_slot is not None:
            self.mamba_allocator.free(
                torch.tensor([mamba_slot], dtype=torch.int64, device=kv_slots.device)
            )

    def _should_back_to_host(self, e: SegmentEntry) -> bool:
        """Back hierarchical entries that were computed locally. `not is_replica`
        records local provenance; it does not prove this hash is globally unique.
        A transfer-injected replica already has a peer source, so it skips host
        backup and is DROPPED (not demoted) at eviction.

        `_hicache_controller is not None` is the established hierarchical signal in
        this file (every tier behavior gates on it). Returns False on the OFF path
        (controller None) so the plain-nebula path stays bit-identical (inv-5)."""
        return self._hicache_controller is not None and not e.is_replica

    def _pic_inc_hit_count(self, entry: SegmentEntry) -> None:
        """Count an access to `entry` and back it to host per the shared hicache
        write policy — the PIC mirror of native HiRadixCache._inc_hit_count
        (hiradix_cache.py:896). Called on every access (segment registration ==
        first access, and every subsequent match), so a segment's host copy
        appears exactly when native would back the equivalent radix node:

          write_through  (threshold 1): back up on registration (eager).
          write_through_selective (2): back up on the first reuse (2nd access).
          write_through_lru:             never here — selected on the cache tick.
          write_back:                   never here — deferred to demote
                                        (_demote_write_back), device freed on ack.

        Access counts also drive device eviction without a host cache; only
        host backup requires the shared hicache controller.
        """
        entry.hit_count += 1
        if self._hicache_controller is None:
            return
        if not self._should_back_to_host(entry):
            # Transfer-injected replica: keep no extra host copy; eviction drops it
            # and a later request can fetch it from a peer source.
            return
        policy = self._hicache_controller.write_policy
        if policy in ("write_back", "write_through_lru"):
            return  # These policies do not write on the access path.
        threshold = 1 if policy == "write_through" else 2  # selective == 2
        if entry.host_value is None and entry.hit_count >= threshold:
            self._pic_host_write(entry)

    def _pic_host_write(self, entry: SegmentEntry) -> None:
        """Back up a device-resident segment (KV + mamba) to host. Idempotent
        (skips if a host copy already exists) — the sole backup primitive, gated
        by the access or cold-window trigger per the write policy.
        The segment stays DEVICE-RESIDENT — host is a copy (spec
        §4.1). controller.write self-pumps; native `_resolve_pool_transfers_allocation`
        backfills the MAMBA PoolTransfer.host_indices IN PLACE, and the KV host
        indices are the write() return value.

        HAZARD (spec §4.5): this write's completion produces an ack that routes for
        our PIC sentinel via the native tolerant pop -> foreign_ack_handler ->
        on_hicache_ack. We register it as kind=="wt_backup" (a NO-FREE pending op):
        on ack, on_hicache_ack must NOT free the device (write-through keeps the
        segment device-resident — freeing would corrupt the still-live slot; only
        B5's demote kind=="write" frees on ack). The registration exists solely so
        evict() excludes this entry until the ack lands: host_value is set at SUBMIT
        but the host copy is not VALID until the deferred DMA (pic_drain_writes)
        completes, so a same-step evict seeing host_value would free the device
        source before the backup DMA reads it -> dirty host copy (silent corruption).
        """
        if self._hicache_controller is None or entry.host_value is not None:
            return
        from sglang.srt.mem_cache.hicache_storage import PoolName, PoolTransfer

        # Non-hybrid models (e.g. DeepSeek-V2-Lite) have no mamba pool at all,
        # so entries never get a mamba_state_slot -- only back up KV in that
        # case (extra_pools=[]), matching the mamba-less signal used elsewhere
        # (registry.py's `getattr(rtp, "mamba_pool", None)`).
        mamba_transfer = None
        extra_pools = []
        if entry.mamba_state_slot is not None:
            mamba_transfer = PoolTransfer(
                name=PoolName.MAMBA,
                device_indices=torch.tensor(
                    [entry.mamba_state_slot],
                    dtype=torch.int64,
                    device=entry.full_kv_slots.device,
                ),
            )
            extra_pools = [mamba_transfer]
        # flush=False: enqueue only (host alloc + PoolTransfer backfill happen
        # synchronously so host_indices/mamba_host_value are set below), deferring
        # the .cpu() index move + write_stream launch to the per-step pump
        # (pic_drain_writes). This removes the finish-path inline stall.
        sentinel = self._next_sentinel()
        host_indices = self._hicache_controller.write(
            device_indices=entry.full_kv_slots,
            node_id=sentinel,
            extra_pools=extra_pools,
            flush=False,
        )
        if host_indices is None:
            return  # host pool full: no backup this round, device copy still live.
        # KV host = write() return; mamba host = the SAME backfilled PoolTransfer.
        entry.host_value = host_indices
        if mamba_transfer is not None:
            entry.mamba_host_value = int(mamba_transfer.host_indices[0])
        # Register a NO-FREE pending op so evict() skips this entry until the deferred
        # backup DMA completes (its ack no-ops in on_hicache_ack — device stays
        # resident). Prevents a same-step evict from freeing the device source before
        # the backup reads it (dirty host copy).
        self._pic_pending[sentinel] = (entry, "wt_backup", None)

    def prepare_lru_writes(self) -> None:
        """Back up K cold locally computed positions; backed/pending positions count."""
        self._pic_drain_hit_touches()
        if (
            self._hicache_controller is None
            or self._hicache_controller.write_policy != "write_through_lru"
            or self.disable
        ):
            return
        inflight = {
            id(entry)
            for entry, kind, _ in self._pic_pending.values()
            if kind != "wt_backup"
        }
        pins = self._pic_pin_snapshot()
        candidates = [
            entry
            for entry in self._entries.values()
            if not self._pic_entry_pinned(entry, pins)
            and entry.full_kv_slots is not None
            and not entry.is_replica
            and id(entry) not in inflight
        ]
        candidates.sort(key=self.eviction_strategy.get_priority)
        for entry in candidates[: self.write_lru_size]:
            self._pic_host_write(entry)

    def pic_drain_writes(self) -> None:
        """Per-step pump: flush all deferred PIC host-backup writes in ONE batched
        start_writing() (merge_ops coalesces them — plus any radix write-through in
        the shared queue — into a single .cpu() sync). Dormant (controller None) ->
        no-op, so the hierarchical-OFF path is bit-identical. Called from
        UniCache.check_hicache_events BEFORE writing_check drains the acks."""
        if self._hicache_controller is None:
            return
        self._hicache_controller.start_writing()

    def _parked_host_hits(self, scheduler):
        pending = getattr(scheduler, "_pic_scatter_pending", {})
        for parked in getattr(scheduler, "_pic_combine_parked", ()):
            req = parked["req"]
            holds = req._pic_combine_hold_hashes
            if parked.get("aborted") or not holds:
                continue
            if not any(
                (info := pending.get((item["room"], item["seg_index"])))
                and info.get("_pic_sent_to_rpc") and info["combine_hold_hashes"] is holds
                and not info.get("aborted") and not info.get("terminal_error")
                for item in req.pic_combine
            ):
                continue
            for key in dict.fromkeys(holds):
                entry = self._entries.get(key)
                if entry is not None and entry.lock_ref > 0 and self._host_only(entry):
                    yield req, entry

    def stage_home_hits(self):
        from sglang.srt.runtime_context import get_parallel

        self.__dict__.pop("_home_reload_intent", None)
        scheduler_ref = getattr(self, "_pic_scheduler", None)
        adder_ref = getattr(self, "_pic_prefill_adder", None)
        scheduler = scheduler_ref() if scheduler_ref is not None else None
        adder = adder_ref() if adder_ref is not None else None
        if scheduler is None or adder is None or not adder.can_run_list:
            return
        if scheduler.device != "cuda" or adder.is_hybrid_swa or not getattr(
            scheduler, "_pic_combine_parked", ()
        ):
            return
        parallel = get_parallel()
        if any(size != 1 for size in (parallel.pp_size, parallel.dp_size, parallel.attn_cp_size)):
            return
        if ((parallel.tp_size == 1 and not scheduler._pic_scatter_coalescing_enabled())
                or parallel.dcp_size != 1):
            return

        # The admitted batch has not launched. Only snapshot its spare budget;
        # allocation and H2D belong after its forward and result copy submissions.
        candidates = {(req.bootstrap_room, entry.seg_hash): entry
                      for req, entry in self._parked_host_hits(scheduler)}
        if candidates:
            has_state = any(e.mamba_host_value is not None for e in candidates.values())
            tokens, slots = self._host_reload_budget(adder, has_state)
            # prepare_for_extend will charge this batch's immediate allocation
            # before the next drain. Only its remaining headroom is still owed.
            headroom = max(0, adder.memory_budget.total_offset - adder.memory_budget.current_offset)
            self._home_reload_intent = (set(candidates), tokens, slots,
                                        adder._mamba_slot_cost, headroom)

    def _host_reload_budget(self, adder, has_state):
        allocator = self._hicache_controller.mem_pool_device_allocator
        full = getattr(allocator, "full_attn_allocator", allocator)
        budget = adder.memory_budget
        headroom = max(budget.current_offset, budget.total_offset)
        tokens = min(full.available_size() - headroom, budget.remaining_current,
                     budget.remaining_total)
        slots = 0
        if has_state:
            allocator = self.mamba_allocator
            physical = getattr(allocator, "_multi_ended_allocator", allocator)
            slots = physical.available_size() - sum(
                adder._pic_request_mamba_slots(req) for req in adder.can_run_list
            )
        return tokens, slots

    def _reserve_host_hit(self, entry, tokens, slots, state_cost, headroom):
        allocator = self._hicache_controller.mem_pool_device_allocator
        full = getattr(allocator, "full_attn_allocator", allocator)
        n_tokens = entry.host_value.numel()
        has_state = entry.mamba_host_value is not None
        cost = n_tokens + (state_cost if has_state else 0)
        if (n_tokens % full.page_size or cost > min(tokens, full.available_size() - headroom)
                or (has_state and slots < 1)):
            return None
        kv = state = None
        try:
            state_slot = None
            if has_state:
                physical = getattr(self.mamba_allocator, "_multi_ended_allocator", self.mamba_allocator)
                if physical.available_size() < 1:
                    return None
                state = self.mamba_allocator.alloc(1)
                if state is None:
                    return None
                state_slot = int(state.item())
            # Mamba allocation can change the actual FULL capacity.
            if full.available_size() - headroom < n_tokens:
                return None
            kv = full.alloc(n_tokens)
            if kv is None:
                return None
            result = _HostReload(entry, kv, state, state_slot)
            kv = state = None
            return result
        finally:
            if kv is not None:
                full.free(kv)
            if state is not None:
                self.mamba_allocator.free(state)

    def _copy_host_hit(self, reload):
        from sglang.srt.managers.cache_controller import CacheOperation, LayerLoadingEvent
        from sglang.srt.mem_cache.hicache_storage import PoolName, PoolTransfer

        cc = self._hicache_controller
        host = reload.entry.host_value
        sides = ([PoolTransfer(name=PoolName.MAMBA, device_indices=reload.state,
                               host_indices=host.new_tensor([reload.entry.mamba_host_value]))]
                 if reload.state is not None else None)
        op = CacheOperation(host, reload.kv, node_id=-1, pool_transfers=sides)
        transfers = cc._l2_load_transfers(*cc._move_op_indices(op))
        stream = cc.l2_transfer_engine.host_to_device_stream
        if cc.load_fence_stream is not None:
            stream.wait_stream(cc.load_fence_stream)
        reload.layers = LayerLoadingEvent(cc.transfer_layer_id_max)
        reload.safe_to_free = False
        try:
            reload.completion = cc.l2_transfer_engine.submit_host_to_device(
                transfers, transfer_layer_id_max=cc.transfer_layer_id_max,
                on_layer_done=reload.layers.complete,
            )
            cc.mem_pool_device_allocator.set_hicache_transfer_done_event(
                (id(cc), "pic_early_h2d"), reload.completion.finish_event
            )
        except Exception:
            # CUDA can fail after submitting some layers. Retire their destinations
            # only after the stream is known idle, or leave them quarantined.
            stream.synchronize()
            reload.safe_to_free = True
            raise

    def _publish_host_hit(self, reload):
        from sglang.srt.managers.cache_controller import HiCacheAck

        cc = self._hicache_controller
        entry = reload.entry
        sentinel = self._next_sentinel()
        completion = reload.completion
        cc.ack_load_queue.append(HiCacheAck(
            start_event=completion.start_event, finish_event=completion.finish_event,
            node_ids=[sentinel], num_tokens=len(reload.kv),
            timing_enabled=completion.timing_enabled,
        ))
        self._early_loads[sentinel] = reload.layers
        self._pic_pending[sentinel] = (entry, "early_load", None)
        # Matching can use these slots now with a per-layer dependency. Scatter
        # uses the complete Host copy until the shared controller reaps this ACK.
        acquire_segment_lock(self, entry)
        reload.kv._pic_load_ack = sentinel
        self._set_device_slots(entry, reload.kv, reload.state_slot)

    def early_load_consumer(self, native_index):
        if native_index >= 0 or not self._early_loads:
            return native_index
        adder_ref = self.__dict__.get("_pic_prefill_adder")
        adder = adder_ref() if adder_ref is not None else None
        if adder is None:
            return native_index
        # All H2D operations share one stream. Select the latest *submitted*
        # match, including demand loads started without an admitted batch.
        wanted = {
            ack for req in adder.can_run_list
            for entry in (getattr(req, "pic_segment_entries", None) or {}).values()
            if (ack := getattr(entry.full_kv_slots, "_pic_load_ack", None)) in self._early_loads
        }
        return next((layers for ack, layers in reversed(self._early_loads.items())
                     if ack in wanted), native_index)

    def track_idle_load(self, native_index):
        from sglang.srt.managers.cache_controller import LayerLoadingEvent

        cc = self._hicache_controller
        layers = cc.layer_done_counter.events[native_index]
        # No batch owns this index. Keep its actual events for future readers
        # and leave a fresh slot for the producer ring to recycle.
        cc.layer_done_counter.events[native_index] = LayerLoadingEvent(cc.transfer_layer_id_max)
        for ack in cc.ack_load_queue[-1].node_ids:
            self._early_loads[ack] = layers

    def _free_host_reload(self, reload):
        if reload.entry.full_kv_slots is reload.kv:
            return
        if not reload.safe_to_free and reload.completion is not None:
            # A peer failed submission before the TP group could publish. Only
            # this fatal rollback waits for already submitted private copies.
            reload.completion.finish_event.synchronize()
            reload.safe_to_free = True
        if reload.safe_to_free:
            allocator = self._hicache_controller.mem_pool_device_allocator
            getattr(allocator, "full_attn_allocator", allocator).free(reload.kv)
            if reload.state is not None:
                self.mamba_allocator.free(reload.state)

    def submit_parked_home_hits(self, scheduler):
        reserved = self.reserve_home_hits(scheduler)
        try:
            for reload in reserved.values():
                self._copy_host_hit(reload)
                self._publish_host_hit(reload)
        finally:
            for reload in reserved.values():
                self._free_host_reload(reload)

    def reserve_home_hits(self, scheduler):
        reserved = {}
        intent = self.__dict__.get("_home_reload_intent")
        if not intent:
            return reserved
        # Pending bootstrap sends its pages later, without the precomputed
        # indices. A partial prefill also gathers fresh pages for each PD send.
        inflight = getattr(scheduler, "disagg_prefill_inflight_queue", ())
        if getattr(scheduler, "chunked_req", None) is not None or any(req.pending_bootstrap for req in inflight):
            return reserved
        for batch, result in getattr(scheduler, "result_queue", ()):
            if result.copy_done is None or result.delay_sample_func is not None:
                return reserved
            for req in batch.reqs:
                # Final scatter retires to combine without a PD send. Other
                # results need CPU-ready transfer indices before H2D can overlap.
                if req.inflight_middle_chunks > 0:
                    return reserved
                if getattr(req, "pic_scatter_single_seg", False):
                    continue
                if req.pending_bootstrap or getattr(req, "_pic_pd_transfer_indices", None) is None:
                    return reserved
        del self._home_reload_intent
        keys, tokens, slots, state_cost, headroom = intent
        live = {(req.bootstrap_room, entry.seg_hash): entry
                for req, entry in self._parked_host_hits(scheduler)}
        seen = set()
        try:
            for key in sorted(keys.intersection(live)):
                entry = live[key]
                if entry.seg_hash in seen:
                    continue
                reload = self._reserve_host_hit(entry, tokens, slots, state_cost, headroom)
                if reload is not None:
                    reserved[key] = reload
                    seen.add(entry.seg_hash)
                    slots -= int(reload.state is not None)
                    tokens -= len(reload.kv) + (state_cost if reload.state is not None else 0)
        except Exception:
            for reload in reserved.values():
                self._free_host_reload(reload)
            raise
        return reserved

    def finish_tp_home_hits(self, reserved, common_keys, group):
        import torch.distributed as dist

        try:
            if not common_keys:
                return
            error = None
            # Releasing a different room can run storage prefetch and demand-load
            # this shared entry after reservation. Keep that load and its ACK.
            stale = []
            for key in common_keys:
                entry = reserved[key].entry
                stale.append(self._entries.get(entry.seg_hash) is not entry
                             or entry.lock_ref <= 0 or not self._host_only(entry))
            skipped = torch.tensor(stale, dtype=torch.int32, device="cpu")
            dist.all_reduce(skipped, op=dist.ReduceOp.MAX, group=group)
            loads = [reserved[key] for key, skip in zip(common_keys, skipped.tolist()) if not skip]
            if not loads:
                return
            try:
                for reload in loads:
                    self._copy_host_hit(reload)
            except Exception as exc:
                error = exc
            # Every rank submits the same ACKs in the same order. Vote on
            # submission only; GPU layer events remain asynchronous.
            failed = torch.tensor([error is not None], dtype=torch.int32, device="cpu")
            dist.all_reduce(failed, op=dist.ReduceOp.MAX, group=group)
            if failed.item():
                raise RuntimeError("PIC early reload failed on a TP shard") from error
            for reload in loads:
                self._publish_host_hit(reload)
        finally:
            for reload in reserved.values():
                self._free_host_reload(reload)

    def _pic_host_load_back(self, entry: SegmentEntry) -> bool:
        """Load a host-only segment (KV + mamba) back to device and enqueue-rebind
        immediately (spec §4.2). Returns True once the entry is device-resident
        (rebound), False if load-back cannot proceed (controller dormant, or device
        pool full -> entry stays host-only and the caller treats it as a non-hit
        this round; spec §4.2/§5① never falls back to b=0 for the segment).

        Correctness does NOT depend on DMA completion: full_kv_slots /
        mamba_state_slot are swapped at SUBMIT time (spec §4.2.3); the DMA lands
        later and forward waits per-layer via the pool's layer_transfer_counter.
        Matching only queues the load. An admitted batch normally submits it
        through ready_to_load_host_cache and passes its consumer index to forward.
        If admission stalls with no batch in flight, the admission path can
        submit a queue of only PIC demand loads and wait for its ACK before retrying.
        """
        if self._hicache_controller is None:
            return False  # dormant: unreachable (B3 gates write-through); OFF bit-identical.
        adder_ref = self.__dict__.get("_pic_prefill_adder")
        adder = adder_ref() if adder_ref is not None else None
        if adder is not None and not adder._can_load_pic_host(
            entry.host_value.numel(), entry.mamba_host_value is not None
        ):
            return False
        from sglang.srt.mem_cache.hicache_storage import PoolName, PoolTransfer
        from nebula.integrations.sglang.cache.allocation import _alloc_one_mamba

        device = (self.token_to_kv_pool_allocator.device
                  if hasattr(self.token_to_kv_pool_allocator, "device") else "cpu")
        # Non-hybrid models (e.g. DeepSeek-V2-Lite) have no mamba pool at all --
        # _pic_host_write never sets mamba_host_value for such entries (see its
        # own `entry.mamba_state_slot is not None` guard), so its absence here
        # is the load-back-side signal to skip mamba re-allocation entirely.
        new_mamba = None
        mamba_transfer = None
        extra_pools = []
        if entry.mamba_host_value is not None:
            # The controller allocates KV slots. Reclaim Mamba state from both
            # indices when they share the device pool.
            new_mamba = _alloc_one_mamba(
                self.mamba_allocator, getattr(self, "_uni_cache", None) or self,
                required=False,
            )
            if new_mamba is None:
                return False  # Keep the host copy until device state has room.
            # int -> len-1 int64 tensor: the controller measures the mamba pool via
            # len(host_indices), so mamba_host_value must be re-wrapped before the call.
            mamba_transfer = PoolTransfer(
                name=PoolName.MAMBA,
                host_indices=torch.tensor(
                    [entry.mamba_host_value], dtype=torch.int64,
                    device=entry.host_value.device,
                ),
                device_indices=torch.tensor([new_mamba], dtype=torch.int64, device=device),
            )
            extra_pools = [mamba_transfer]
        # BOTH host+device given on the MAMBA transfer -> controller skips its own
        # mamba alloc (alloc_host=False). It still allocs the KV device from
        # host_indices and returns those indices.
        sentinel = self._next_sentinel()
        device_kv = self._hicache_controller.load(
            host_indices=entry.host_value,
            node_id=sentinel,
            extra_pools=extra_pools,
        )
        if device_kv is None:
            # Device KV pool full: cannot rebind. Free the mamba slot we reserved
            # and leave the entry host-only (caller treats as non-hit; never b=0).
            if new_mamba is not None:
                self.mamba_allocator.free(
                    torch.tensor([new_mamba], dtype=torch.int64, device=device)
                )
            return False
        # enqueue-rebind (spec §4.2.3): device-resident NOW; DMA lands later, forward
        # waits per-layer via the pool's layer_transfer_counter. Setting full_kv_slots
        # also clears the host-only predicate automatically (B4 does NOT build a
        # host-LRU — B5 owns that structure).
        # Scatter DMA cannot use per-layer forward waits. Track this
        # allocation by its existing load ACK so scatter can use the complete host copy.
        device_kv._pic_load_ack = sentinel
        self._set_device_slots(entry, device_kv,
                               new_mamba if new_mamba is not None else entry.mamba_state_slot)
        # Register the load ack: B2's load-branch is a deliberate no-op (enqueue-
        # rebind already made it correct). No pinned device slots to free.
        self._pic_pending[sentinel] = (entry, "load", None)
        # host→device promote: re-advertise the holder as device-resident so the
        # router routes to it as a device hit (spec §3.2 — reuse store, tier flips).
        if entry.seg_token_hash is not None:
            self._emit_residency(
                entry.seg_token_hash, "store", entry.is_replica, tier="device"
            )
        return True

    def _emit_residency(
        self, seg_token_hash: int, op: str, is_replica: bool = False, tier: str = "device"
    ) -> None:
        """Queue a scatter-segment residency delta for the Scheduler to drain,
        coalescing per seg_token_hash within the current (undrained) tick. A
        store+remove pair for the same key cancels (the inject→evict-first replica
        churn); otherwise the latest op wins. Net per-tick state is advertised, so
        the router directory stays consistent with physical residency at each drain
        boundary. ponytail: per-key latest-wins collapse; a rare remove-store-remove
        within one tick can leave a transient advisory phantom that self-heals on
        the next real event (directory lookups are advisory — a stale answer only
        degrades to a recompute, never wrong output; the snapshot alarm flags drift).

        tier-flip coalescing (inv-3): a device→demote(host)→load-back(device) burst
        in one tick emits store(device), store(host), store(device) for the same
        hash. Only the remove-after-store pair cancels; a store never cancels a
        store, so each store overwrites its predecessor and the SURVIVING struct
        carries the LATEST tier — exactly the current physical residency at the
        drain boundary."""
        if not getattr(self, "_pic_residency_emission_enabled", True):
            return

        from nebula.integrations.sglang.serving.messages import PicResidencyDeltaOut

        seg_token_hash = int(seg_token_hash)
        prev = self._pic_residency_deltas.get(seg_token_hash)
        if op == "remove" and prev is not None and prev.op == "store":
            # inject→evict-first same tick: net absent -> drop both.
            del self._pic_residency_deltas[seg_token_hash]
            return
        self._pic_residency_deltas[seg_token_hash] = PicResidencyDeltaOut(
            seg_token_hash=seg_token_hash, op=op, is_replica=bool(is_replica), tier=tier
        )

    def _seg_token_hash_from_ids(self, token_ids: torch.Tensor) -> int:
        """Router-directory key (u64) for a segment: xxh3-64 (seed 0) over the
        segment's own token ids as int32/u32 little-endian bytes — byte-identical
        to the frontend's ``pic_seg_token_hash`` (preprocessor.rs). A
        transfer-injected replica is only given the seg_token_hash locally (the
        combine wire never carries it), so we recompute it here so the replica lands
        under the SAME directory key its owner has. xxhash is a hard PIC dependency
        (asserted at construction); an ImportError here propagates rather than
        silently disabling replica visibility."""
        import xxhash

        arr = token_ids.detach().to(torch.int32).cpu().contiguous().numpy().tobytes()
        return int(xxhash.xxh3_64_intdigest(arr, seed=0))

    def supports_mamba(self) -> bool:
        return self.mamba_allocator is not None

    def reset(self) -> None:
        progress = self.__dict__.get("_pic_hit_progress")
        if progress is not None:
            progress.clear()  # Reject an active DMA before any pool/index clear.
        # `Scheduler.flush_cache` calls this immediately before clearing the
        # backing KV allocator and HybridReqToTokenPool/MambaPool wholesale.
        # Freeing thousands of segment entries one by one would repeatedly
        # grow allocator free lists via torch.cat, which is slow and can OOM
        # when HAPIC keeps many segment states. Drop the index here and let
        # the pools' clear() methods rebuild their free lists in one shot.
        self._entries.clear()
        self._disable_eviction_frontier()
        self._resident_full_tokens = self._resident_mamba_slots = 0
        self._locked_full_tokens = self._locked_mamba_slots = 0
        # Hierarchical: flush wholesale-clears the host pool + KV allocator, so a
        # retained host-LRU member or pinned write-back now references reindexed
        # slots -> a later _host_evict_one / late write-ack would free live slots
        # (corruption). Drop both. OFF path: both always empty -> no-op.
        self._host_lru.clear()
        self._pic_pending.clear()
        self._early_loads.clear()
        self.__dict__.pop("_home_reload_intent", None)
        self.__dict__.pop("_pic_idle_load_ack", None)
        self.__dict__.pop("_pic_synced_write_acks", None)
        self._inflight_full_tokens = 0
        self._inflight_mamba_slots = 0
        # Sidecar PIC state is keyed per-entry; a wholesale flush drops every
        # entry, so also drop queued residency deltas and the combine hit-hash
        # set (else stale "store"s / hashes outlive their entries until the next
        # GetInternalState snapshot reconciles the directory).
        self._pic_residency_deltas.clear()
        hit_hashes = self.__dict__.get("_pic_combine_hit_hashes")
        if hit_hashes is not None:
            hit_hashes.clear()

    def _device_entries(self, *, protected=False):
        # Request locks and in-flight DMA pins partition resident device capacity.
        pins = self._pic_pin_snapshot() or frozenset()
        if self._pic_pending:
            pins = pins.union(id(entry) for entry, _, _ in self._pic_pending.values())
        if not pins:
            return (
                entry for entry in self._entries.values()
                if entry.full_kv_slots is not None
                and (entry.lock_ref > 0) == protected
            )
        return (
            entry for entry in self._entries.values()
            if entry.full_kv_slots is not None
            and (entry.lock_ref > 0 or id(entry) in pins) == protected
        )

    def _account_locked_entry(self, entry, delta):
        if (view := self.__dict__.get("_pic_protected_view")) and id(entry) in view[0]:
            self._pic_protected_view = None
        if (self._entries.get(entry.seg_hash) is entry
                and entry.full_kv_slots is not None):
            self._locked_full_tokens += delta * int(entry.full_kv_slots.numel())
            self._locked_mamba_slots += delta * int(entry.mamba_state_slot is not None)
            if delta < 0 and entry.lock_ref <= 0:
                saved = self.__dict__.get("_pic_device_order")
                if saved is not None and (item := saved[3].pop(id(entry), None)) is not None:
                    heapq.heappush(saved[2], item)

    def _account_device_entry(self, entry, delta):
        if (view := self.__dict__.get("_pic_protected_view")) and id(entry) in view[0]:
            self._pic_protected_view = None
        if (self._entries.get(entry.seg_hash) is not entry
                or entry.full_kv_slots is None):
            return
        self._resident_full_tokens += delta * int(entry.full_kv_slots.numel())
        self._resident_mamba_slots += delta * int(entry.mamba_state_slot is not None)
        if entry.lock_ref > 0:
            self._account_locked_entry(entry, delta)

    def _store_entry(self, entry):
        previous = self._entries.get(entry.seg_hash)
        saved = self.__dict__.get("_pic_device_order")
        if (saved is not None and previous is None and not entry.transient
                and entry.full_kv_slots is not None and entry.mamba_state_slot is None
                and self.__dict__.get("_pic_evict_frontier") is None):
            # Registration records its first hit after storage. Read the actual
            # priority at the next reclaim instead of pushing stale zero-hit keys.
            saved[4].append(entry)
        else:
            self._disable_eviction_frontier()
        if previous is not None:
            self._account_device_entry(previous, -1)
        self._entries[entry.seg_hash] = entry
        self._account_device_entry(entry, 1)

    def _set_device_slots(self, entry, kv, state):
        self._disable_eviction_frontier()
        self._account_device_entry(entry, -1)
        entry.full_kv_slots = kv
        entry.mamba_state_slot = state
        self._account_device_entry(entry, 1)

    def _extra_device_protected(self):
        # Only native/pending protection outside Python locks remains dynamic.
        # Resolve native identities through the existing generation-checked view.
        pins = self._pic_pin_snapshot()
        # Only an identical, generation-checked native snapshot can reuse
        # accounting. Changes to overlapping locks or slots invalidate it.
        saved = self.__dict__.get("_pic_protected_view")
        if saved and saved[0] is pins and not self._pic_pending:
            return saved[1]
        entries = {id(entry): entry for entry, _, _ in self._pic_pending.values()}
        if pins:
            records = self._pic_hit_progress.records
            for identity in pins:
                record = records.get(identity)
                if record is not None:
                    entries[identity] = record['entry']
        tokens = states = 0
        for entry in entries.values():
            if (self._entries.get(entry.seg_hash) is entry
                    and entry.full_kv_slots is not None and entry.lock_ref <= 0):
                tokens += int(entry.full_kv_slots.numel())
                states += int(entry.mamba_state_slot is not None)
        if pins and not self._pic_pending:
            self._pic_protected_view = pins, (tokens, states)
        return tokens, states

    def evictable_size(self) -> int:
        extra, _ = self._extra_device_protected()
        return self._resident_full_tokens - self._locked_full_tokens - extra

    def protected_size(self) -> int:
        extra, _ = self._extra_device_protected()
        return self._locked_full_tokens + extra

    def total_size(self) -> int:
        return self._resident_full_tokens

    def resident_seg_token_hashes(self) -> List[int]:
        """Router-directory keys (u64 seg_token_hash) of every currently-resident
        scatter segment. Derived from live _entries, so evicted segments drop
        out — unlike the frontend's grow-only advertisement set."""
        return sorted(
            {int(e.seg_token_hash) for e in self._entries.values()
             if e.seg_token_hash is not None and not e.transient}
        )

    def resident_seg_tiers(self) -> Dict[int, str]:
        """Residency tier ("device"/"host") per currently-resident router-directory
        key, parallel to resident_seg_token_hashes() (which stays the hash list).
        Ground truth for the router's tier-aware resync (inv-3). Device dominates on
        the rare same-key collision (mirrors _entry_tier). Injected replicas carry
        seg_token_hash=None and drop out (as they do from resident_seg_token_hashes).
        OFF path: every entry is device-resident -> all "device" (inv-5)."""
        tiers: Dict[int, str] = {}
        for e in self._entries.values():
            if e.seg_token_hash is None or e.transient:
                continue
            h = int(e.seg_token_hash)
            try:
                load_ack = getattr(e.full_kv_slots, "_pic_load_ack", None)
                transfer = self._pic_pending.get(load_ack) if load_ack is not None else None
                tier = "host" if transfer and transfer[1] == "early_load" else _entry_tier(e)
            except ValueError:
                # Transient double-None entry (device+host both None; should have
                # been dropped): skip it rather than crash the get_internal_state
                # RPC. Intentional asymmetry with resident_seg_token_hashes(), which
                # filters only seg_token_hash — such an entry still appears in
                # `hashes` but is absent here, so the router seeds it tier-less =>
                # Device (graceful degrade, identical to pre-tier behavior).
                continue
            if tiers.get(h) != "device":  # device wins any collision
                tiers[h] = tier
        return tiers

    def resident_seg_hashes(self) -> List[str]:
        """Token-level seg_hash (hex) of every resident entry, replicas included.
        Cross-worker overlap of these = physical cache redundancy (a hot segment
        held on N workers appears N times) — the observability signal behind the
        replica-eviction optimization. Distinct from resident_seg_token_hashes(), which
        is the router-directory key and excludes injected replicas (seg_token_hash=None)."""
        return [e.seg_hash.hex() for e in self._entries.values() if not e.transient]

    def full_evictable_size(self) -> int:
        return self.evictable_size()

    def mamba_evictable_size(self) -> int:
        _, extra = self._extra_device_protected()
        return self._resident_mamba_slots - self._locked_mamba_slots - extra

    def mamba_protected_size(self) -> int:
        _, extra = self._extra_device_protected()
        return self._locked_mamba_slots + extra + self._inflight_mamba_slots

    def full_protected_size(self) -> int:
        return self.protected_size() + self._inflight_full_tokens

    def add_inflight(self, num_tokens: int, num_mamba_slots: int) -> None:
        self._inflight_full_tokens += num_tokens
        self._inflight_mamba_slots += num_mamba_slots

    def remove_inflight(self, num_tokens: int, num_mamba_slots: int) -> None:
        self._inflight_full_tokens = max(0, self._inflight_full_tokens - num_tokens)
        self._inflight_mamba_slots = max(0, self._inflight_mamba_slots - num_mamba_slots)

    def sanity_check(self) -> None:
        pass

    def all_values_flatten(self):
        vals = [e.full_kv_slots for e in self._entries.values()
                if e.full_kv_slots is not None]
        if not vals:
            return torch.empty(0, dtype=torch.int64)
        return torch.cat(vals)

    def all_mamba_values_flatten(self):
        # Filter on mamba_state_slot itself, not full_kv_slots: non-hybrid
        # models (e.g. DeepSeek) have real entries with full_kv_slots set but
        # mamba_state_slot=None (no SSM state) — filtering on full_kv_slots
        # would let those None slots through into torch.tensor(...) and crash.
        slots = [
            e.mamba_state_slot for e in self._entries.values()
            if e.mamba_state_slot is not None
        ]
        if not slots:
            return torch.empty(0, dtype=torch.int64)
        return torch.tensor(slots, dtype=torch.int64)

    def pretty_print(self) -> None:
        import logging

        logging.getLogger(__name__).info(
            "PICache: %d entries, %d tokens cached (%d protected)",
            len(self._entries),
            self.total_size(),
            self.protected_size(),
        )

    def _match_segment(self, seg_hash: bytes, token_ids: torch.Tensor) -> Optional[SegmentEntry]:
        self._pic_drain_hit_touches()
        entry = self._entries.get(seg_hash)
        if entry is None:
            return None
        if entry.token_ids.shape != token_ids.shape or not bool(
            torch.equal(entry.token_ids, token_ids.to(entry.token_ids.dtype))
        ):
            return None
        entry.last_access_time = get_and_increase_time_counter()
        self._pic_inc_hit_count(entry)  # count access + policy-gated host backup
        return entry

    def _insert_segment(
        self,
        seg_hash: bytes,
        token_ids: torch.Tensor,
        full_kv_slots: torch.Tensor,
        mamba_state_slot: Optional[int],
        seg_token_hash: Optional[int] = None,
        is_replica: bool = False,
        allow_transient: bool = False,
    ) -> Optional[SegmentEntry]:
        """Idempotent: if seg_hash already present (and matches token_ids), return existing entry.
        Caller is responsible for freeing its own (full_kv_slots, mamba_state_slot) when this happens.
        """
        existing = self._match_segment(seg_hash, token_ids)
        if existing is not None:
            if seg_token_hash is not None and existing.seg_token_hash is None and not existing.transient:
                existing.seg_token_hash = int(seg_token_hash)
                self._emit_residency(
                    existing.seg_token_hash, "store", existing.is_replica
                )
            return existing
        owner = getattr(self, "_uni_cache", None)
        retained = owner is None or owner._reserve_fixed_cache(
            1, full_kv_slots.numel(), int(mamba_state_slot is not None)
        )
        if not retained and not allow_transient:
            return None  # The caller still owns and releases all incoming slots.
        now = get_and_increase_time_counter()
        entry = SegmentEntry(
            seg_hash=seg_hash,
            # Clone to own storage. Mirrors RadixCache convention
            # (radix_cache.py:767 `new_node.value = value.clone()`):
            # slot-index tensors stored in long-lived cache structures must
            # not be views of the allocator's free_pages buffer, or they
            # pin a fresh ~16 MiB stale storage per entry after the next
            # free() rotates self.free_pages via torch.cat.
            full_kv_slots=full_kv_slots.clone(),
            mamba_state_slot=mamba_state_slot,
            token_ids=token_ids.detach().clone(),
            lock_ref=0,
            last_access_time=now,
            creation_time=now,
            seg_token_hash=int(seg_token_hash) if seg_token_hash is not None else None,
            is_replica=is_replica,
            transient=not retained,
        )
        if (indices := getattr(full_kv_slots, "_pic_xfer_indices", None)) is not None:
            entry.full_kv_slots._pic_xfer_indices = indices
        if (indices_cpu := getattr(full_kv_slots, "_pic_xfer_indices_cpu", None)) is not None:
            entry.full_kv_slots._pic_xfer_indices_cpu = indices_cpu
        self._store_entry(entry)
        if entry.seg_token_hash is not None and retained:
            self._emit_residency(entry.seg_token_hash, "store", entry.is_replica)
        # Registration == a segment's first access (spec §4.1): route it through the
        # hit-count funnel so the host backup fires per the shared write policy
        # (write_through eager here; selective waits for the first reuse; write_back
        # defers to demote). Sole segment-registration funnel: cache_unfinished_req
        # and inject_received_segment both land here, so this covers every new
        # cacheable segment (addition/transition/rope/combine/scatter/replica).
        # Host backup is dormant unless hierarchical; reuse counts remain active.
        if retained:
            self._pic_inc_hit_count(entry)
        # Native DMA uses the pre-forward CPU indices, never the cloned GPU slot list.
        event = None if is_replica else getattr(full_kv_slots, "_pic_scatter_ready", None)
        # Only the initial replica insertion has just passed the DMA vote.
        self._pic_publish_ready(entry, ready_event=event, received=(
            is_replica and self._hicache_controller is None and mamba_state_slot is None
        ))
        return entry

    def inject_received_segment(self, seg_hash, token_ids, full_kv_slots, mamba_state_slot):
        self._pic_drain_hit_touches()
        existing = self._entries.get(seg_hash)
        if existing is not None:
            acquire_segment_lock(self, existing)
            return existing
        # Faithful replica visibility (DEFAULT-ON): give this transfer-injected copy
        # the SAME router-directory key its owner has (xxh3 over the segment's own
        # tokens) and emit a "store" so the router directory sees the physical
        # replica. This yields full router↔worker view-consistency
        # (dir_holders==phys_holders) and deliberate multi-holder. The router's
        # tiered resolve_holder now EXPLOITS this: home-coincidence hits read the
        # local replica, and remote pulls prefer durable owners over evict-first'd
        # replicas. is_replica stays True (drives PIC_REPLICA_EVICT_FIRST); evict()
        # emits the matching "remove". Residency-event churn from the inject→evict
        # storm is coalesced per drain-tick in `_emit_residency`.
        seg_token_hash = self._seg_token_hash_from_ids(token_ids)
        entry = self._insert_segment(
            seg_hash,
            token_ids,
            full_kv_slots,
            mamba_state_slot,
            seg_token_hash=seg_token_hash,
            is_replica=True,
            allow_transient=True,
        )
        acquire_segment_lock(self, entry)
        return entry

    def segment_key(self, req, span, *, original=False, role_index=None):
        settings = self.algorithm.settings
        has_state = self.mamba_pool is not None
        recurrent_prefix = self.algorithm.cold_recompute_prefix_tokens(span[1] - span[0]) if has_state else 0
        return segment_cache_key(req, span, dummy_ids=self.dummy_token_ids,
            recurrent_prefix=recurrent_prefix,
            position_correction=settings.position_correction,
            recurrent_transition=settings.needs_transition_state if has_state else None,
            original=original, role_index=role_index)

    def match_prefix(self, params: MatchPrefixParams) -> MatchResult:
        """Caller-writes; temporary match pins leave lock_ref unchanged on return.
        Admission locks are acquired later in schedule_policy._req_inc_lock_ref.
        """
        req = params.req
        device = (self.token_to_kv_pool_allocator.device
                  if hasattr(self.token_to_kv_pool_allocator, "device") else "cpu")
        empty_indices = torch.empty((0,), dtype=torch.int64, device=device)
        if req is not None:
            req._pic_prefix_indices = empty_indices
        empty = MatchResult(
            device_prefix_len=0,
            last_device_node=None,
            last_host_node=None,
            best_match_node=None,
            pic_segment_entries=None,
        )
        if self.disable or req is None or getattr(req, "pic_segments", None) is None or len(req.pic_segments) == 0:
            return empty

        segments = req.pic_segments
        # The unre-based combine plan already computed these recipe-aware keys.
        prepared_keys = (
            getattr(req, "_pic_combine_seg_hashes", {})
            if getattr(req, "pic_prebase_segments", None) is None else {}
        )
        per_seg: List[Optional[SegmentEntry]] = [None] * len(segments)
        reset_reuse_plan(req, self.algorithm.settings)
        roles = resolve_segment_roles(req)
        role_index = None

        # A later host load can evict any earlier hit from the shared pool.
        pinned = []
        try:
            for i, (start, end) in enumerate(segments):
                if (i == len(segments) - 1 or not seg_is_cacheable(req, i)
                        or i in getattr(req, "_pic_recompute_segments", ())):
                    continue
                min_tokens = getattr(get_server_args(), "pic_segment_min_tokens", -1)
                if min_tokens > 0 and end - start < min_tokens:
                    continue
                seg_token_ids = _segment_token_ids(req.origin_input_ids, start, end)
                h_bytes = prepared_keys.get(i)
                if h_bytes is None:
                    if role_index is None:
                        role_index = segment_role_index(req, roles=roles)
                    h_bytes = self.segment_key(req, (start, end), role_index=role_index)
                entry = self._match_segment(h_bytes, seg_token_ids)
                if entry is not None:
                    acquire_segment_lock(self, entry)
                    pinned.append(entry)
                    if entry.full_kv_slots is None and entry.host_value is not None:
                        # host-only hit (device demoted, host copy live): load back to
                        # device + enqueue-rebind BEFORE we read full_kv_slots below
                        # (spec §4.2). Device full -> stays host-only, non-hit this round.
                        if not self._pic_host_load_back(entry):
                            continue
                    per_seg[i] = entry

            if getattr(req, "_pic_zero_remote_local", False):
                scheduler = self._pic_scheduler() if hasattr(self, "_pic_scheduler") else None
                if getattr(scheduler, "tp_size", 1) > 1:
                    from nebula.integrations.sglang.transfer.scatter_xfer import agree_local_hits

                    agree_local_hits(scheduler, req, per_seg)

            # Execution receives borrowed cache data, never entry ownership.
            hit_slot_tensors = prepare_reuse_plan(
                req,
                self.algorithm,
                [entry.full_kv_slots if entry is not None else None for entry in per_seg],
                has_state=self.mamba_pool is not None,
                roles=roles,
            )

            if hit_slot_tensors:
                device_indices = torch.cat(hit_slot_tensors).to(device)
            else:
                device_indices = empty_indices

            req._pic_prefix_indices = device_indices
            return MatchResult(
                device_prefix_len=int(device_indices.numel()),
                last_device_node=None,
                last_host_node=None,
                best_match_node=None,
                pic_segment_entries=per_seg,
            )
        finally:
            for entry in pinned:
                release_segment_lock(self, entry)

    def cache_unfinished_req(self, req, **kwargs) -> None:
        """Forward completed: register miss segments in the index.

        Pre-condition (set by pic_alloc_for_extend), unified across all policies:
          req.pic_miss_segment_slots[(s, e)] = (private, public_or_None, mamba_or_None)
        A cacheable (non-sub-min) miss seg has public + mamba; the query and
        sub-min segs are private-only (public is None). Cache-only compilation
        behind a reused PC prefix has an empty private slice and separate public
        storage. The cache entry owns the public slots (entry.full_kv_slots = public); the private slots stay with
        the request (req_to_token points at them) and are freed at finish.

        Publication holds follow the execution-provided storage lifetime contract.
        """
        self._pic_drain_hit_touches()
        # Native result processing has joined the forward stream before publication.
        self.release_segment_workspace(req)
        miss_segments: List = list(getattr(req, "pic_miss_segments", []) or [])
        from nebula.integrations.sglang.execution.segment_plan import cache_only_compile_spans

        miss_segments.extend(span for span, _ in cache_only_compile_spans(req)
                             if span not in miss_segments)
        miss_slots: Dict = getattr(req, "pic_miss_segment_slots", {}) or {}
        if not miss_slots:
            return
        protect_registered = req.pic_pin_published

        inflight_tokens = 0
        inflight_mamba = 0
        settled = req.pic_settled_miss_segments
        min_tokens = getattr(get_server_args(), "pic_segment_min_tokens", -1)
        globals_ = pic_global_segments(req)
        # Scatter snapshots use their router-directory key. An omitted stale home
        # scatter is compiled independently by the combine and publishes likewise.
        inline_recompute = getattr(req, "_pic_inline_recompute_spans", ())
        _scatter_meta = getattr(req, "pic_scatter_meta", None)
        _scatter_seg_token_hash = (
            _scatter_meta.get("seg_token_hash")
            if (getattr(req, "pic_scatter_single_seg", False)
                and isinstance(_scatter_meta, dict))
            else None
        )
        for (start, end) in miss_segments:
            if (start, end) in settled:
                continue
            if (start, end) in globals_:
                continue
            # ponytail: on the PD-decode side the req carries pic_miss_segments
            # (from tokenization) but no locally-allocated slots — it received the
            # full KV via PD transfer and must not re-cache segments. Skip those.
            if (start, end) not in miss_slots:
                continue
            slot_tuple = miss_slots[(start, end)]
            # pic_alloc.py's converged contract: every miss segment slot tuple
            # is (private, public_or_None, mamba_or_None) regardless of policy.
            _private_slots, public_slots, mamba_slot = slot_tuple
            inline_fallback = (start, end) in inline_recompute
            fused = getattr(req, "_pic_home_fused_spans", {})
            independent_fused = (
                (start, end) in fused
                and (start, end) in getattr(req, "_pic_independent_compile_spans", ())
            )
            if ((getattr(req, "is_pic_combine", False) and not (inline_fallback or independent_fused))
                    or (min_tokens > 0 and end - start < min_tokens)):
                # Keep request-private KV; discard snapshots ineligible for reuse.
                if public_slots is not None:
                    self.token_to_kv_pool_allocator.free(public_slots)
                    inflight_tokens += public_slots.numel()
                if mamba_slot is not None:
                    self.mamba_allocator.free(
                        torch.tensor([mamba_slot], dtype=torch.int64, device=_private_slots.device)
                    )
                    inflight_mamba += 1
                settled.add((start, end))
                continue
            seg_ids = _segment_token_ids(req.origin_input_ids, start, end)
            seg_hash = self.segment_key(req, (start, end), original=independent_fused)
            seg_token_hash = (fused[(start, end)] if independent_fused
                              else self._seg_token_hash_from_ids(seg_ids)
                              if inline_fallback else _scatter_seg_token_hash)
            assert public_slots is not None, (
                "cacheable miss segment must have a public slot"
            )
            kv_slots = public_slots
            # mamba_allocator is None for non-hybrid models (e.g. DeepSeek):
            # no SSM state exists, so mamba_slot is legitimately None there too.
            assert self.mamba_allocator is None or mamba_slot is not None, (
                "cacheable miss segment must have a mamba slot"
            )
            existing = self._match_segment(seg_hash, seg_ids)
            entry = existing
            if existing is not None:
                if seg_token_hash is not None and existing.seg_token_hash is None and not existing.transient:
                    existing.seg_token_hash = int(seg_token_hash)
                    self._emit_residency(
                        existing.seg_token_hash, "store", existing.is_replica
                    )
                # req_to_token already points at this seg's private slots (the
                # forward wrote the model's K/V there), so no rewrite is needed.
                # Free the now-redundant public + mamba we allocated for the dup.
                self.token_to_kv_pool_allocator.free(kv_slots)
                if mamba_slot is not None:
                    self.mamba_allocator.free(torch.tensor([mamba_slot], dtype=torch.int64, device=kv_slots.device))
                req.pic_segment_entries[seg_hash] = existing
                settled.add((start, end))
            else:
                if (self.mamba_allocator is None and not self.algorithm.settings.position_correction
                        and not (inline_fallback or independent_fused)):
                    # Native full-attention kernels write only request-private KV.
                    allocation.copy_kv_slots(
                        self.token_to_kv_pool_allocator, kv_slots, _private_slots
                    )
                entry = self._insert_segment(
                    seg_hash,
                    seg_ids,
                    kv_slots,
                    mamba_slot,
                    seg_token_hash=seg_token_hash,
                    allow_transient=inline_fallback or independent_fused or getattr(req, "pic_scatter_single_seg", False),
                )
                if entry is None:
                    self.token_to_kv_pool_allocator.free(kv_slots)
                    if mamba_slot is not None:
                        self.mamba_allocator.free(torch.tensor(
                            [mamba_slot], dtype=torch.int64, device=kv_slots.device
                        ))
                    settled.add((start, end))
                    inflight_tokens += kv_slots.numel()
                    inflight_mamba += int(mamba_slot is not None)
                    continue
                captured = getattr(req, "pic_zoff_cap", None)
                # Pin captured local-head outputs once for asynchronous reuse.
                entry.z_off = {
                    layer: values[start:end].to("cpu").contiguous().pin_memory()
                    for layer, values in captured.items()
                } if captured else None
                req.pic_segment_entries[seg_hash] = entry
                settled.add((start, end))

            # Active-only entries must stay pinned until their request hands off.
            if (protect_registered or entry.transient) and seg_hash not in req.pic_entry_locks:
                self._acquire_req_entry_lock(req, entry)

            if protect_registered or entry.transient:
                inflight_tokens += kv_slots.numel()
                inflight_mamba += int(mamba_slot is not None)

        # Released sub-min allocations and protected entries no longer count
        # against the request; unpinned publication retains accounting to finish.
        if inflight_tokens or inflight_mamba:
            self._remove_req_inflight(req, inflight_tokens, inflight_mamba)

    def _remove_req_inflight(self, req, tokens: int, mamba: int) -> None:
        assert 0 <= tokens <= req.pic_inflight_tokens
        assert 0 <= mamba <= req.pic_inflight_mamba
        self.remove_inflight(tokens, mamba)
        req.pic_inflight_tokens -= tokens
        req.pic_inflight_mamba -= mamba

    def release_segment_workspace(self, req) -> None:
        slots = getattr(req, "pic_segment_workspace", None) or {}
        if slots:
            values = torch.cat(list(slots.values()))
            self.token_to_kv_pool_allocator.free(values)
            self._remove_req_inflight(req, values.numel(), 0)
            slots.clear()

    def _settle_radix_adopt(self, req) -> None:
        """Radix owns private/hit/decode KV, including any duplicates it freed.

        PIC releases only its request holds, residual accounting, and the query's
        uncached segment Mamba snapshot; cache-entry snapshots remain cache-owned.
        """
        self.release_segment_workspace(req)
        self.release_req_segment_locks(req)
        miss_slots = getattr(req, "pic_miss_segment_slots", None) or {}
        for span in pic_global_segments(req) if miss_slots else ():
            if span not in miss_slots:
                continue
            private, _public, mamba = miss_slots[span]
            if mamba is not None:
                self.mamba_allocator.free(
                    torch.tensor([mamba], dtype=torch.int64, device=private.device)
                )
        if req.pic_inflight_tokens or req.pic_inflight_mamba:
            self._remove_req_inflight(req, req.pic_inflight_tokens, req.pic_inflight_mamba)
        miss_slots.clear()
        req.pic_owned_hit_slots.clear()

    def has_evictable_device(self, params: EvictParams) -> bool:
        """Device eligibility for dynamic-cache's age-independent share choice."""
        self._pic_drain_hit_touches()
        return next(self._device_candidates(params), None) is not None

    def _device_candidates(self, params):
        # Skip only the empty scan. Callers must still drain native hit touches
        # and releases before the next cache-share census.
        if not params.host_backed_only:
            return self._device_entries()
        if self._hicache_controller is None:
            return iter(())
        return filter(self._device_eviction_is_host_backed, self._device_entries())

    def _disable_eviction_frontier(self):
        self._pic_device_order = None
        if (frontier := self.__dict__.get("_pic_evict_frontier")) is not None:
            frontier["disabled"] = True

    def _device_frontier_snapshot(self, params):
        frontier = self.__dict__.get("_pic_evict_frontier")
        if (frontier is None or frontier["disabled"] or params.host_backed_only
                or params.num_tokens <= 0 or params.swa_num_tokens != 0 or params.mamba_num != 0):
            return None
        pins = self._pic_pin_snapshot()
        inflight = {id(e) for e, _, _ in self._pic_pending.values()}
        # Consecutive admissions can reclaim just one segment each. Reuse only
        # the order; locks, DMA pins and pending transfers are checked afresh.
        reuse_order = self.mamba_allocator is None and self._hicache_controller is None
        if frontier["heap"] is None and reuse_order:
            saved = self.__dict__.get("_pic_device_order")
            if saved is not None and saved[:2] == (self.eviction_strategy, self._replica_evict_first):
                policy, replicas_first, heap, _, appended, indices = saved
                if appended:
                    # A failed insertion must not expose a partially extended heap.
                    self._pic_device_order = None
                    for entry in appended:
                        heapq.heappush(heap, (
                            not entry.is_replica if replicas_first else False,
                            policy.get_priority(entry), next(indices), entry.hit_count, entry,
                        ))
                    appended.clear()
                    self._pic_device_order = saved
                frontier["heap"] = heap
        if frontier["heap"] is None or frontier["dirty"]:
            heap = [
                (not e.is_replica if self._replica_evict_first else False,
                 self.eviction_strategy.get_priority(e), index, e.hit_count, e)
                for index, e in enumerate(self._entries.values())
                if e.full_kv_slots is not None
            ]
            heapq.heapify(heap)
            frontier["heap"], frontier["dirty"] = heap, False
            if reuse_order:
                # Deletions leave gaps, so a fresh key needs a monotonic tie index.
                self._pic_device_order = (self.eviction_strategy, self._replica_evict_first,
                                          heap, {}, [], count(len(self._entries)))
        return frontier["heap"], pins, inflight

    def _pop_device_frontier(self, heap, pins, inflight, held):
        saved = self.__dict__.get("_pic_device_order")
        while heap:
            item = heapq.heappop(heap)
            entry = item[-1]
            if (self._entries.get(entry.seg_hash) is not entry
                    or entry.full_kv_slots is None):
                continue
            # Python locks have an exact final release. Park only these items;
            # DMA pins and pending transfers must be rechecked on every reclaim.
            if entry.lock_ref > 0 and saved is not None and saved[2] is heap:
                saved[3][id(entry)] = item
                continue
            # Hits only raise LRU/LFU keys. Refresh a stale lower bound at
            # the heap head, keeping the original insertion order on ties.
            if item[3] != entry.hit_count:
                heapq.heappush(heap, (item[0], self.eviction_strategy.get_priority(entry),
                                      item[2], entry.hit_count, entry))
                continue
            held.append(item)
            if not self._pic_entry_pinned(entry, pins) and id(entry) not in inflight:
                return entry
        return None

    def _restore_device_frontier(self, heap, held):
        for item in held:
            entry = item[-1]
            if self._entries.get(entry.seg_hash) is entry and entry.full_kv_slots is not None:
                heapq.heappush(heap, item)

    def peek_oldest_evictable(self, params: EvictParams) -> Optional[float]:
        """Read-only: last_access_time of the entry this cache would evict next
        (the LRU-oldest unlocked entry), or None if nothing is evictable.
        Used by UniCache global-LRU to pick the globally-oldest side."""
        self._pic_drain_hit_touches()
        return min((e.last_access_time for e in self._device_candidates(params)), default=None)

    def _device_eviction_is_host_backed(self, e: SegmentEntry) -> bool:
        # Callers exclude in-flight entries: host indices precede the write ACK.
        return (
            self._should_back_to_host(e)
            and e.host_value is not None
            and (e.mamba_state_slot is None or e.mamba_host_value is not None)
        )

    def peek_oldest_evictable_host(self, params: EvictParams) -> Optional[float]:
        """Read-only host-tier mirror of peek_oldest_evictable: last_access_time of
        the host-resident/device-absent entry this cache would evict next, or None
        when the host tier is empty. Host entries are SegmentEntry objects carrying
        last_access_time on the SAME clock (get_and_increase_time_counter) as device
        entries, so ages are comparable across tiers for a cross-cache arbiter.

        Excludes a segment with an in-flight host_xfer (host->peer scatter WRITE):
        its host slots must not be reclaimed mid-DMA (inv-7). Same _pic_pending
        in-flight idiom as evict()."""
        self._pic_drain_hit_touches()
        inflight = {id(en) for (en, _kind, _p) in self._pic_pending.values()}
        if params.device_backed_only or getattr(
            self, "_host_device_evict_first", False
        ):
            pins = self._pic_pin_snapshot()
            backed_ages = [
                e.last_access_time
                for e in self._entries.values()
                if id(e) not in inflight
                and not self._pic_entry_pinned(e, pins)
                and self._host_entry_is_device_backed(e)
            ]
            if backed_ages:
                return min(backed_ages)
            if params.device_backed_only:
                return None
        pins = self._pic_pin_snapshot()
        ages = [
            e.last_access_time
            for e in self._host_lru
            if self._host_only(e) and id(e) not in inflight and not self._pic_entry_pinned(e, pins)
        ]
        return min(ages) if ages else None

    # --- host tier (spec §4.3/§4.5): demote primitives + host-LRU -------------

    @staticmethod
    def _host_only(e: SegmentEntry) -> bool:
        """host-LRU membership predicate: host-resident AND device-absent."""
        return e.host_value is not None and e.full_kv_slots is None

    @staticmethod
    def _host_entry_is_device_backed(e: SegmentEntry) -> bool:
        """Every host component on this entry has a usable device counterpart."""
        return (
            e.host_value is not None
            and e.full_kv_slots is not None
            and (e.mamba_host_value is None or e.mamba_state_slot is not None)
        )

    def _host_lru_add(self, e: SegmentEntry) -> None:
        # identity check, NOT `in` (SegmentEntry.__eq__ compares tensor fields ->
        # ambiguous-truth error). This list tracks membership; victim selection
        # sorts it by each entry's current last_access_time.
        if not any(x is e for x in self._host_lru):
            self._host_lru.append(e)

    def _host_lru_pop_victim(
        self, device_backed_only: bool = False
    ) -> Optional[SegmentEntry]:
        """Oldest safe device-backed entry, or ordinary host-only LRU victim.

        The ordinary pass lazily discards stale members (rebound by B4 load-back,
        or already host-dropped). Both passes keep pending transfers and locks.
        """
        self._pic_drain_hit_touches()
        pins = self._pic_pin_snapshot()
        inflight = {id(en) for (en, _kind, _p) in self._pic_pending.values()}
        if device_backed_only:
            return min(
                (
                    e
                    for e in self._entries.values()
                    if self._host_entry_is_device_backed(e)
                    and id(e) not in inflight
                    and not self._pic_entry_pinned(e, pins)
                ),
                key=lambda e: e.last_access_time,
                default=None,
            )
        self._host_lru.sort(key=lambda e: e.last_access_time)
        skipped: List[SegmentEntry] = []
        victim: Optional[SegmentEntry] = None
        while self._host_lru:
            e = self._host_lru.pop(0)
            if not self._host_only(e):
                continue  # stale: rebound/dropped -> discard permanently
            if id(e) in inflight or self._pic_entry_pinned(e, pins):
                # pinned -> keep on the LRU. host_xfer: WRITE in flight (inv-7).
                # lock_ref>0: a hit-hold (scatter-hit shortcut) or any in-use pin;
                # host eviction must respect lock_ref exactly as device evict()
                # does (`e.lock_ref == 0`, picache.py:1470) — else the shortcut's
                # +1 hit-hold fails to protect a host-only entry through the
                # enqueue->retire window (concern P1.7).
                skipped.append(e)
                continue
            victim = e
            break
        if skipped:
            # restore pinned members to the front (oldest position), order preserved.
            self._host_lru[:0] = skipped
        return victim

    def _pic_host_free(self, kv_host, mamba_host) -> None:
        """Free host-tier slots via the shared free PRIMITIVES (spec §4.5):
        KV -> controller.evict_host(backup_only=True) (cache_controller.py:811);
        mamba -> the MAMBA host pool's free (MambaPoolHost.free,
        memory_pool_host.py:1630), reached through the controller's host pool group
        entry_map. NOT drive_host_eviction (TreeNode-organized; SegmentEntry isn't
        in it)."""
        ctrl = self._hicache_controller
        if kv_host is not None:
            ctrl.evict_host(kv_host, backup_only=True)
        if mamba_host is not None:
            from sglang.srt.mem_cache.hicache_storage import PoolName

            mamba_pool = ctrl.mem_pool_host.entry_map[PoolName.MAMBA].host_pool
            mamba_pool.free(torch.tensor([mamba_host], dtype=torch.int64))

    def _host_evict_one(
        self, device_backed_only: bool = False
    ) -> Optional[Tuple[int, int]]:
        """Drop one host copy, optionally requiring a usable device counterpart.

        A host-only victim is fully evicted and removed from the index. A dual
        resident victim keeps its device slots and index entry.
        """
        victim = self._host_lru_pop_victim(device_backed_only=device_backed_only)
        if victim is None:
            return None
        if not self._pic_retire_ready(victim):
            if self._host_only(victim):
                self._host_lru_add(victim)
            return None
        kv_tokens = (
            int(victim.host_value.numel()) if victim.host_value is not None else 0
        )
        mamba_slots = 1 if victim.mamba_host_value is not None else 0
        self._pic_host_free(victim.host_value, victim.mamba_host_value)
        victim.host_value = None
        victim.mamba_host_value = None
        if victim.full_kv_slots is None:
            # host-only -> gone from both tiers: remove from directory + index.
            if victim.seg_token_hash is not None:
                self._emit_residency(victim.seg_token_hash, "remove", victim.is_replica)
            self.__dict__.get("_pic_combine_hit_hashes", set()).discard(victim.seg_hash)
            self._account_device_entry(victim, -1)
            self._entries.pop(victim.seg_hash, None)
        else:
            self._pic_publish_ready(victim)
        return kv_tokens, mamba_slots

    def evict_host(self, params: EvictParams) -> EvictResult:
        """Evict host-tier entries up to the budgets in `params`, popping the host
        LRU (oldest first) via _host_evict_one until both the token and mamba
        budgets are met or the host tier is empty. Symmetric with
        NebulaRadixCache.evict_host_budget so a cross-cache arbiter can drive either
        identically. Returns the reclaimed counts."""
        need_tokens = params.num_tokens
        need_mamba = params.mamba_num
        evicted_tokens = 0
        evicted_mamba = 0
        passes = (
            (True, False)
            if getattr(self, "_host_device_evict_first", False)
            and not params.device_backed_only
            else (params.device_backed_only,)
        )
        for device_backed_only in passes:
            while evicted_tokens < need_tokens or evicted_mamba < need_mamba:
                freed = self._host_evict_one(
                    device_backed_only=device_backed_only
                )
                if freed is None:
                    break
                evicted_tokens += freed[0]
                evicted_mamba += freed[1]
        return EvictResult(
            num_tokens_evicted=evicted_tokens,
            mamba_num_evicted=evicted_mamba,
        )

    def _demote_write_back(self, e: SegmentEntry) -> bool:
        """Async fallback demote (spec §4.3): no host copy yet -> controller.write
        the device copy, keep the device slot PINNED, and record a write pending so
        on_hicache_ack frees + finalizes it only after the DMA acks. host full ->
        evict a host-LRU victim and retry once. Returns True once the write is in
        flight (device pinned), False if it could not be backed this round (device
        stays resident, no pending)."""
        from sglang.srt.mem_cache.hicache_storage import PoolName, PoolTransfer

        # Non-hybrid models (e.g. DeepSeek-V2-Lite) have no mamba pool at all,
        # so e.mamba_state_slot is always None -- skip the mamba leg entirely
        # (same signal/pattern as _pic_host_write above).
        has_mamba = e.mamba_state_slot is not None

        def _issue():
            mamba_transfer = None
            extra_pools = []
            if has_mamba:
                mamba_transfer = PoolTransfer(
                    name=PoolName.MAMBA,
                    device_indices=torch.tensor(
                        [e.mamba_state_slot], dtype=torch.int64,
                        device=e.full_kv_slots.device,
                    ),
                )
                extra_pools = [mamba_transfer]
            sentinel = self._next_sentinel()
            host_indices = self._hicache_controller.write(
                device_indices=e.full_kv_slots,
                node_id=sentinel,
                extra_pools=extra_pools,
            )
            return sentinel, host_indices, mamba_transfer

        sentinel, host_indices, mamba_transfer = _issue()
        if host_indices is None:
            # host full: route to the UniCache arbiter when hierarchical (may
            # reclaim from radix OR PIC, spec §3.7); self-only when standalone.
            owner = getattr(self, "_uni_cache", None)
            if owner is not None:
                r = owner.evict_host(
                    EvictParams(num_tokens=int(e.full_kv_slots.numel()), mamba_num=1 if has_mamba else 0)
                )
                made_progress = r.num_tokens_evicted > 0 or r.mamba_num_evicted > 0
            else:
                made_progress = self._host_evict_one() is not None
            if made_progress:
                sentinel, host_indices, mamba_transfer = _issue()
        if host_indices is None:
            return False  # host full + nothing to evict: leave device resident.
        e.host_value = host_indices
        if mamba_transfer is not None:
            e.mamba_host_value = int(mamba_transfer.host_indices[0])
        # pin the device source until the write-ack (spec §4.3 sole safe free point).
        self._pic_pending[sentinel] = (
            e, "write", (e.full_kv_slots, e.mamba_state_slot)
        )
        return True

    def _drop_entry(self, e: SegmentEntry) -> tuple:
        """Free the entry's device slots and delete it, keeping no host copy —
        the PIC mirror of native _evict_regular. Used on the dormant (non-tier)
        path and when a demote has no host copy to keep (write_back is off, so
        nothing to back up: a write_through segment whose insert-time backup lost
        the host-pool race, or a write_through_selective segment never reused).
        Returns (tokens, 1) freed this call."""
        active_only = e.transient and self.__dict__.get("_pic_hit_progress") is not None
        if active_only and any(en is e for en, _, _ in self._pic_pending.values()):
            return 0, 0
        if not self._pic_retire_ready(e):
            return 0, 0
        n_tokens = int(e.full_kv_slots.numel()) if e.full_kv_slots is not None else 0
        if e.full_kv_slots is not None:
            self.token_to_kv_pool_allocator.free(e.full_kv_slots)
        # mamba_allocator is None for non-hybrid models (e.g. DeepSeek); such
        # entries also always have mamba_state_slot=None (nothing to free).
        freed_mamba = 0
        if self.mamba_allocator is not None and e.mamba_state_slot is not None:
            self.mamba_allocator.free(torch.tensor(
                [e.mamba_state_slot], dtype=torch.int64, device=e.full_kv_slots.device
            ))
            freed_mamba = 1
        if active_only and (e.host_value is not None or e.mamba_host_value is not None):
            self._pic_host_free(e.host_value, e.mamba_host_value)
            e.host_value = e.mamba_host_value = None
        if e.seg_token_hash is not None and not e.transient:
            self._emit_residency(e.seg_token_hash, "remove", e.is_replica)
        self.__dict__.get("_pic_combine_hit_hashes", set()).discard(e.seg_hash)
        self._account_device_entry(e, -1)
        del self._entries[e.seg_hash]
        if (saved := self.__dict__.get("_pic_device_order")) is not None:
            active = self.__dict__.get("_pic_evict_frontier")
            if e.transient or active is None or active["heap"] is not saved[2]:
                if active is not None and active["heap"] is saved[2] and saved[3]:
                    active["dirty"] = True
                self._pic_device_order = None
        return n_tokens, freed_mamba

    def _demote_or_drop(self, e: SegmentEntry) -> tuple:
        """Reclaim one device-resident entry, returning (tokens, mamba) actually
        freed THIS call (spec §4.3). Mirrors native eviction under the shared write
        policy: dormant -> drop (bit-identical to the pre-tier evictor). Host copy
        present (write_through at insert / selective on reuse) -> free DEVICE sync,
        entry survives host-only, joins host-LRU. No host copy + write_back ->
        controller.write then SYNC-drain the ack (native writing_check(write_back=True)
        mirror) -> device freed this call, returns (tokens, 1). No host copy +
        write_through(_selective) -> drop (native _evict_regular)."""
        if not self._pic_retire_ready(e):
            return 0, 0
        if not self._should_back_to_host(e):
            # Dormant (OFF path, bit-identical to pre-tier) OR a replica: DROP —
            # free device, keep no host copy. A transfer-injected replica is never
            # demoted; it can be fetched from a peer source. Replicas never carry
            # host_value (backup funnel skips them), so this frees device only.
            return self._drop_entry(e)
        if e.host_value is not None:
            # host copy already exists -> free device sync, keep the entry
            # (host-only) + host copy; segment survives (spec §4.3).
            n_tokens = int(e.full_kv_slots.numel())
            self._free_device_slots((e.full_kv_slots, e.mamba_state_slot))
            self._set_device_slots(e, None, None)
            self._host_lru_add(e)
            # device→host demote (host copy already present, device freed sync):
            # entry survives host-only, re-advertise as host-resident (reuse store,
            # tier flips; spec §3.2). Unique-only (replicas drop, P1.6).
            if e.seg_token_hash is not None:
                self._emit_residency(
                    e.seg_token_hash, "store", e.is_replica, tier="host"
                )
            self._pic_publish_ready(e)
            return n_tokens, 1
        if self._hicache_controller.write_policy == "write_back":
            # Allocation retries use the count returned here before the scheduler
            # can drain backup acks. Wait for these slots to become reusable.
            n_tokens = int(e.full_kv_slots.numel())
            if not self._demote_write_back(e):
                self._pic_publish_ready(e)
                return 0, 0  # host full: nothing backed up, device stays resident.
            self._pic_writing_check_sync()
            return n_tokens, 1
        # write_through(_selective) with no host copy: nothing to back up -> drop.
        return self._drop_entry(e)

    def _pic_writing_check_sync(self) -> None:
        """Wait for eviction write-backs so their device slots can be reused.

        Apply PIC acknowledgments here and leave shared queue entries for the
        native drain. Allow one repeat delivery for each acknowledgment consumed here.
        """
        cc = self._hicache_controller
        # controller.write(flush=True) already recorded each demote's finish_event on
        # the write stream (both KV and mamba DMA on that stream before the event), so
        # blocking on every queued write event makes all in-flight demote copies
        # complete. Synchronizing radix's own write-through events too is idempotent.
        for ack in list(cc.ack_write_queue):
            ack.finish_event.synchronize()
            for sentinel in ack.node_ids:
                pending = self._pic_pending.get(sentinel)
                if pending is not None and pending[1] == "write":
                    self.on_hicache_ack(sentinel)
                    self.__dict__.setdefault("_pic_synced_write_acks", set()).add(sentinel)

    def evict(self, params: EvictParams) -> EvictResult:
        self._pic_drain_hit_touches()
        start_time = time.perf_counter()
        need_tokens = params.num_tokens
        need_mamba = params.mamba_num
        if need_tokens <= 0 and need_mamba <= 0:
            return EvictResult()
        # Exclude host-only entries (no device slots) and entries with ANY in-flight
        # hicache op — freeing their device slots mid-flight corrupts data:
        #   "write"     demote write-back: device pinned until ack frees it.
        #   "load"      load-back in flight: device slots are being written by the
        #               load DMA (rebound at submit, DMA lands later) — freeing them
        #               lets another req reuse a slot the load then overwrites.
        #   "wt_backup" write-through backup in flight: host_value is set at submit
        #               but the host copy is NOT valid until the deferred DMA
        #               (pic_drain_writes) completes; freeing the device source now
        #               makes the backup read a reused/overwritten slot -> dirty host
        #               copy (which a later load-back composes into wrong output).
        # All empty on the OFF path (_pic_pending only populated when hierarchical).
        prealloc = self.__dict__.get("_pic_prealloc_frontier") is True
        owns = False
        if ((prealloc or self.mamba_allocator is None)
                and self.__dict__.get("_pic_evict_frontier") is None
                and type(self) is PICache and self._hicache_controller is None
                and type(self.eviction_strategy) in (LRUStrategy, LFUStrategy)
                and need_tokens > 0 and params.swa_num_tokens == 0 and need_mamba == 0
                and not params.host_backed_only):
            # At the share endpoints the arbiter calls us directly. Preallocation
            # owns its transaction, ordinary reclaims own only the current call.
            self._pic_evict_frontier = dict(heap=None, dirty=False, disabled=False)
            owns = not prealloc
        try:
            return self._evict_device(params, start_time)
        finally:
            if owns:
                self.__dict__.pop("_pic_evict_frontier", None)

    def _evict_device(self, params, start_time):
        need_tokens, need_mamba = params.num_tokens, params.mamba_num
        frontier = self._device_frontier_snapshot(params)
        heap, held = None, []
        if frontier is None:
            candidates = list(self._device_candidates(params))
            if self._replica_evict_first:
                # replicas (is_replica=True) sort first -> evicted before owners of
                # equal LRU age; within each group, ordinary strategy order.
                candidates.sort(
                    key=lambda e: (not e.is_replica, self.eviction_strategy.get_priority(e))
                )
            else:
                candidates.sort(key=self.eviction_strategy.get_priority)
            if (self._hicache_controller is not None and getattr(self, "_backed_evict_first", False)
                    and not params.host_backed_only):
                # Stable grouping preserves the E/LRU order within each class.
                candidates.sort(key=lambda e: not self._device_eviction_is_host_backed(e))
        else:
            heap, pins, inflight = frontier
            candidates = iter(lambda: self._pop_device_frontier(heap, pins, inflight, held), None)
        evicted_tokens = 0
        evicted_mamba = 0
        try:
            for e in candidates:
                # Each PIC "drop" becomes "demote first" when hierarchical; dormant ->
                # plain drop (bit-identical). Returns tokens/mamba freed THIS call.
                # _drop_entry/_free_device_slots guard mamba_allocator/mamba_state_slot
                # being None (non-hybrid models, e.g. DeepSeek).
                nt, nm = self._demote_or_drop(e)
                evicted_tokens += nt
                evicted_mamba += nm
                if evicted_tokens >= need_tokens and evicted_mamba >= need_mamba:
                    break
        finally:
            if heap is not None:
                self._restore_device_frontier(heap, held)
        self.update_eviction_metrics(evicted_tokens, start_time)
        return EvictResult(
            num_tokens_evicted=evicted_tokens,
            mamba_num_evicted=evicted_mamba,
        )

    def _acquire_req_entry_lock(self, req, entry) -> None:
        held = req.pic_entry_locks.get(entry.seg_hash)
        count = held[1] if held is not None else 0
        req.pic_entry_locks[entry.seg_hash] = (entry, count + 1)
        acquire_segment_lock(self, entry)
        req._pic_locks_released = False

    def inc_lock_ref(self, node: Any) -> IncLockRefResult:
        entries = getattr(node, "pic_segment_entries", None) or {}
        for entry in entries.values():
            self._acquire_req_entry_lock(node, entry)
        return IncLockRefResult(delta=len(entries))

    def dec_lock_ref(
        self, node: Any, params: Optional[DecLockRefParams] = None
    ) -> DecLockRefResult:
        delta = 0
        for seg_hash, (entry, count) in list(node.pic_entry_locks.items()):
            assert entry.lock_ref >= count
            release_segment_lock(self, entry)
            delta -= 1
            if count == 1:
                del node.pic_entry_locks[seg_hash]
            else:
                node.pic_entry_locks[seg_hash] = (entry, count - 1)
        return DecLockRefResult(delta=delta)

    def release_req_segment_locks(self, req) -> None:
        """Release only this request's acquired holds; DMA holds remain pinned."""
        for entry, count in req.pic_entry_locks.values():
            assert entry.lock_ref >= count
            release_segment_lock(self, entry, count)
        req.pic_entry_locks.clear()
        req._pic_locks_released = True
