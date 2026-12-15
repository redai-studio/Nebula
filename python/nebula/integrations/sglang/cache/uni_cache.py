"""Radix prefix-cache + PIC segment-cache coexistence (spec 2026-08-27).

A single BasePrefixCache presented to the scheduler; internally two independent
sub-caches over one shared physical pool (shared pool, never shared slots).
Radix owns its own real-pos KV + mamba, PIC owns its own per-segment state;
b>0 reuses a radix prefix as synthetic seg0 (spec §5). PIC_DISABLE_UNICACHE
routes back to pure PICache.
"""
from __future__ import annotations

import os
from dataclasses import replace
from typing import Any, Optional

from sglang.srt.arg_groups.overrides import resolving_view
from sglang.srt.mem_cache.base_prefix_cache import (
    BasePrefixCache,
    DecLockRefParams,
    DecLockRefResult,
    EvictParams,
    EvictResult,
    IncLockRefResult,
    MatchPrefixParams,
    MatchResult,
    TreeLock,
)
from sglang.srt.mem_cache.unified_cache.components import ComponentType
from nebula.integrations.sglang.cache.prefix_keys import RADIX_PREFIX_SEG0_HASH, selector_radix_end
from nebula.integrations.sglang.serving.request import uses_only_pic_cache


# Eviction policy across the two indices. prefix_first = radix-first,
# then PIC for the remainder (current behavior, zero regression). pic_first =
# mirror. global_lru = evict the globally-oldest-touched unit across both indices
# (requires the unified clock, Task 1). Sibling PIC_ knob pattern (tp_worker.py:65).
# dynamic-cache = apply the router's soft Prefix/PIC shares within the native
# eviction loop.
_PIC_EVICT_POLICY = os.environ.get("PIC_EVICT_POLICY", "dynamic-cache")
# global_lru granularity: budget handed to the older side per interleave step.
# 1 = exact global-LRU (one victim per step); larger amortizes the per-step
# candidate-set rebuild at the cost of <=chunk cross-side ordering slippage.
_PIC_EVICT_CHUNK = max(1, int(os.environ.get("PIC_EVICT_CHUNK", "1")))


def _prefix_boundary(deep, seg_boundaries_set) -> int:
    """Largest usable radix-prefix length b at the FULL device+host consensus (spec §4.2/§5①).

    `deep` = best_match_node token depth = device consensus `p` + host_hit_length
    (the deepest prefix reachable once the host tail loads back at admission). We
    compute b HERE, at match, from the deep depth — not the shallow device depth —
    so `b` and its COW mamba both anchor to best_match_node, the SAME consensus
    node (§5①: same-node = no silent seg0/mamba mismatch). seg0's host-resident
    slots are patched device-resident in `init_load_back` after native load-back.

    The caller also allows native checkpoints inside global spans.
    b = the deepest segment boundary <= deep (local spans stay whole). `deep<=0`
    (genuine no prefix) -> 0. An existing prefix (deep>0) whose first segment is
    longer than `deep` -> 0 too (can't fold a partial segment; that is the §5.4
    small-seg / non-foldable case, NOT the deprecated divergence b=0). 0 is always
    in seg_boundaries_set, so the result is >=0 and never mispairs mamba.

    OFF-path (non-hierarchical, deep==p) bit-identity note: this snaps DOWN to the
    deepest boundary <= deep (was `p if p in set else 0`). Identical to the old
    behavior ONLY where the consensus node sits on a SEP boundary — guaranteed under
    the target no_buffer config (nodes at request-end = SEP). Under extra_buffer the
    node may be chunk-aligned off-SEP, where old->0 vs new->snap-down differ (§7#1)."""
    if deep <= 0:
        return 0
    return max(x for x in seg_boundaries_set if x <= deep)


class UniCache(BasePrefixCache):
    def __init__(
        self,
        radix: BasePrefixCache,
        pic: BasePrefixCache,
        tp_worker: Optional[Any] = None,
    ):
        self.radix = radix
        self.pic = pic
        self.cache_controller = radix.cache_controller
        # tp_worker handle threaded from the factory so init_hicache can register
        # the layer-transfer counter (spec §3.8 ②). None for direct/OFF-path
        # constructions that never call init_hicache.
        self._tp_worker = tp_worker
        # Trait attrs: both sub-caches share these; expose PIC's (identical obj).
        self.req_to_token_pool = pic.req_to_token_pool
        self.token_to_kv_pool_allocator = pic.token_to_kv_pool_allocator
        self.page_size = pic.page_size
        self.disable = pic.disable
        self._evict_policy = _PIC_EVICT_POLICY
        self._evict_chunk = _PIC_EVICT_CHUNK
        self._dynamic_cache_p = 0.5
        self._dynamic_cache_version = -1
        partition = os.environ.get("PIC_CACHE_PARTITION", "soft")
        if partition not in ("soft", "fixed"):
            raise ValueError("PIC_CACHE_PARTITION must be soft or fixed")
        self._fixed_partition = partition == "fixed"
        if self._fixed_partition:
            allocator = self.token_to_kv_pool_allocator
            full_quota = int(allocator.size_full) // (2 * self.page_size) * self.page_size
            mamba = pic.mamba_allocator
            mamba_size = int(mamba.size) if mamba is not None else 0
            self._fixed_quotas = (full_quota, mamba_size // 2)
        self._backed_evict_first = os.environ.get("PIC_BACKED_EVICT_FIRST", "1") == "1"
        self._host_device_evict_first = (
            os.environ.get("PIC_HOST_DEVICE_EVICT_FIRST", "1") == "1"
        )
        # Load-back and demotion can reclaim state from either cache index.
        pic._uni_cache = self
        # Shared allocator ownership remains visible during radix insertion.
        radix._uni_cache = self
        self._pc_checkpoint_stores = []

    def __getattr__(self, name):
        # PIC-path consumers (scatter_xfer, hicache prefetch, scatter retire in
        # scheduler) reach PICache-specific attrs/methods straight off tree_cache
        # (._entries, release_aborted_request, remove_inflight, the hicache
        # storage hooks, ...). UniCache wraps PICache as self.pic, so anything
        # UniCache does NOT define resolves to the inner PICache. Only fires for
        # attrs missing on UniCache — its own methods (evict/match_prefix/reset/
        # supports_mamba/req_to_token_pool/...) take precedence and never reach
        # here. Guard 'pic'/dunders to avoid recursion before __init__ sets pic.
        if name == "pic" or name.startswith("__"):
            raise AttributeError(name)
        return getattr(self.pic, name)

    def _pic_drain_hit_touches(self):
        drain = getattr(self.pic, "_pic_drain_hit_touches", None)
        if drain is not None:
            drain()

    # --- hicache tick hooks: enable_hierarchical_cache-gated, radix-only ---
    # __getattr__ defaults to self.pic, so each must be forwarded to self.radix
    # by hand or the scheduler's per-tick calls (scheduler.py:3137/3348/3429) +
    # drain-idle reads (:3998-4002) would resolve to PICache -> AttributeError.
    def check_hicache_events(self):
        self._pic_drain_hit_touches()
        # Pump deferred PIC host-backup writes ONCE per step (batched start_writing)
        # BEFORE radix.writing_check drains their acks, so PIC writes leave the
        # per-request finish path. No-op when the tier is off (controller None).
        if (
            self.pic._hicache_controller is not None
            and self.pic._hicache_controller.write_policy == "write_through_lru"
        ):
            # Radix prepares next and flushes both indices as one controller batch.
            self.pic.prepare_lru_writes()
        else:
            self.pic.pic_drain_writes()
        return self.radix.check_hicache_events()

    def ready_to_load_host_cache(self):
        native_index = self.radix.ready_to_load_host_cache()
        if self.pic._hicache_controller is None:
            return native_index
        # Demand copies for the ready batch enter the stream before speculative
        # copies for other rooms. Its native layer events cover all older loads.
        consumer = self.pic.early_load_consumer(native_index)
        self.pic.stage_home_hits()
        return consumer

    def set_consumer(self, consumer):
        counter = self.cache_controller.layer_done_counter
        if not isinstance(consumer, int):
            # Only the worker that begins this batch binds its early H2D fence.
            # This extra reader slot is outside the native producer ring.
            if len(counter.events) == counter.num_counters:
                counter.events.append(consumer)
            else:
                counter.events[counter.num_counters] = consumer
            consumer = counter.num_counters
        counter.set_consumer(consumer)

    def flush_pending_backups(self):
        self.pic.pic_drain_writes()
        self.radix.flush_pending_backups()

    def release_host_resources(self):
        self.radix.release_host_resources()

    def release_aborted_request(self, handle):
        self.radix.release_aborted_request(handle)

    def take_events(self):
        return self.radix.take_events()

    def flush_write_through_acks(self):
        return self.radix.flush_write_through_acks()

    def init_load_back(self, params):
        # Native admission (schedule_policy.py:943-956) calls this AFTER match on
        # every needs_host_load_back() req. The owner (radix) does the real
        # host->device load-back and returns the loaded device slots + the advanced
        # (deep) last_node. For a b>0 UniCache req whose seg0 spans a host-demoted
        # tail (uni_needs_seg0_loadback), we then SPLICE the now-device-resident
        # slots into seg0 and rebuild req._pic_prefix_indices so b, seg0 KV, seg0 mamba
        # and the PIC extend all agree at the deep consensus (spec §4.2 option i /
        # §5①). This is slot-pointer bookkeeping reading the owner's result — NOT a
        # reimplementation of load-back, and NOT a re-derivation of the PIC hit/miss
        # fields (those were already derived at the DEEP b in init_next_round_input
        # because match_prefix baked deep b into req.pic_segments up front).
        req = getattr(params, "req", None)
        seg0 = None
        if req is not None and getattr(req, "uni_needs_seg0_loadback", False):
            seg0 = getattr(req, "pic_segment_entries", {}).get(RADIX_PREFIX_SEG0_HASH)
        loaded = self.radix.init_load_back(params)
        if loaded is None:
            return None
        new_len, new_last_node = loaded
        new_indices = self.radix.path_device_indices(new_last_node)[-new_len:] if new_len else None
        if seg0 is None:
            return new_len, new_last_node

        # PIC extend hit slots sit after seg0's device slots in req._pic_prefix_indices
        # (match returned cat(dev_prefix, pmatch)); capture them BEFORE patching.
        old_len = int(seg0.full_kv_slots.numel()) if seg0.full_kv_slots is not None else 0
        pic_extend = req._pic_prefix_indices[old_len:]
        if new_indices is not None and int(new_indices.numel()) > 0:
            seg0.full_kv_slots = self._cat(seg0.full_kv_slots, new_indices)
        b = int(getattr(req, "uni_radix_prefix_len", 0))
        got = 0 if seg0.full_kv_slots is None else int(seg0.full_kv_slots.numel())
        # Correctness backstop: fail loud on a partial/failed load-back (device
        # full, or host tail beyond p not fully loaded) rather than forward a seg0
        # whose KV is shorter than b -> silent wrong output (§5① hazard). RAISE,
        # not assert: `python -O` strips asserts and the guarantee would evaporate.
        # Proper "defer + re-match next round" needs an admission-layer reject
        # (schedule_policy, outside this task's surface); this raise is the interim.
        if got != b:
            raise RuntimeError(
                f"uni seg0 KV len {got} != b {b} (deep) after load-back "
                f"(device full / host tail beyond p not fully loaded); correctness "
                f"backstop until admission-defer follow-up lands"
            )
        # h(b) is now device-resident at the deep node; re-COW at the (advanced)
        # consensus to fetch the device slot. req.kv.mamba_pool_idx is already set, so
        # native COW only refreshes mamba_cow_src_index (no realloc).
        # Non-hybrid models (e.g. DeepSeek-V2-Lite) have no mamba pool at all --
        # self.pic.mamba_allocator is None for them (registry.py's
        # `mamba_pool=getattr(rtp, "mamba_pool", None)`), so there is no mamba
        # state to COW/re-derive; skip this whole leg rather than treating the
        # legitimately-absent mamba_cow_src_index as a correctness failure.
        if self.pic.mamba_allocator is not None:
            from sglang.srt.mem_cache.radix_cache import RadixKey

            self.radix.match_prefix(
                MatchPrefixParams(
                    key=RadixKey(
                        token_ids=getattr(req, "origin_input_ids", [])[:b],
                        extra_key=getattr(req, "extra_key", None),
                    ),
                    cow_mamba=True,
                    req=req,
                )
            )
            src = getattr(req.kv, "mamba_cow_src_index", None)
            if src is None or int(src.numel()) == 0:
                # Same correctness backstop as above: no device-resident h(b) after
                # load-back -> raise (not assert) so -O keeps the guard.
                raise RuntimeError(
                    f"uni seg0 mamba not device-resident after load-back (b={b}); "
                    f"correctness backstop until admission-defer follow-up lands"
                )
            seg0.mamba_state_slot = int(src[-1])
        req._pic_prefix_indices = self._cat(seg0.full_kv_slots, pic_extend)
        req.uni_needs_seg0_loadback = False
        # Return EMPTY so the caller's cat(req._pic_prefix_indices, new) is a no-op on
        # our rebuilt list; last_node advances to the deep node (locks target it).
        return new_len, new_last_node

    @property
    def ongoing_write_through(self):
        return self.radix.ongoing_write_through

    @property
    def ongoing_load_back(self):
        return self.radix.ongoing_load_back

    @property
    def ongoing_prefetch(self):
        return self.radix.ongoing_prefetch

    @property
    def ongoing_backup(self):
        return self.radix.ongoing_backup

    @property
    def enable_storage(self):
        return self.radix.enable_storage

    # --- write-back / eviction / locks still pure PIC (radix idle here) ---
    def reset(self):
        if self.pic._early_loads:
            # Administrative flush clears both source and destination pools.
            self.pic._hicache_controller.l2_transfer_engine.host_to_device_stream.synchronize()
        # PIC rejects active DMA leases before either index is cleared.
        self.pic.reset()
        self.radix.reset()

    def pin_combine_prefix(self, req):
        """Pin confirmed device FULL KV before this combine waits on PIC arrivals."""
        from sglang.srt.environ import envs
        from sglang.srt.runtime_context import get_parallel
        from sglang.srt.mem_cache.common import _req_radix_key
        from sglang.srt.mem_cache.memory_pool import MHATokenToKVPool
        import torch

        parallel = get_parallel()
        settings = getattr(getattr(self.pic, "algorithm", None), "settings", None)
        if (settings is None or settings.correction_kind != "range" or settings.recompute_positions
                or settings.has_recompute_budget or settings.dummy_tokens
                or settings.dummy_content is not None
                or self.disable or self.pic.mamba_allocator is not None
                or getattr(self.radix, "tree_components", ()) != (ComponentType.FULL,)
                or any(size != 1 for size in (parallel.tp_size, parallel.pp_size,
                    parallel.attn_cp_size, parallel.attn_dcp_size,
                    getattr(parallel, "attn_tp_size", 1), getattr(parallel, "dp_size", 1)))
                or envs.SGLANG_RADIX_FORCE_MISS.get()
                or getattr(req, "is_retracted", False) or getattr(req, "output_ids", ())
                or getattr(req, "session", None) is not None or getattr(req, "lock", None) is not None
                or getattr(req, "positional_embed_overrides", None) is not None
                or getattr(req, "extra_key", None) is not None
                or getattr(req, "_pic_recompute_segments", None)
                or getattr(req, "pic_prebase_segments", None) is not None
                or hasattr(req, "_pic_combine_hold_hashes")
                or getattr(req, "_pic_early_pc_lock", None) is not None):
            return False
        pool = self.token_to_kv_pool_allocator.get_kvcache()
        if (type(pool) is not MHATokenToKVPool or pool.kv_cache_layout != "nhd"
                or pool.is_quantized_kv_cache or getattr(pool, "layer_transfer_counter", None) is not None
                or pool.dtype not in (torch.float16, torch.bfloat16)):
            return False
        from nebula.integrations.sglang.cache.prefix_keys import scope_request_tokens

        flags = getattr(req, "pic_segment_cacheable", None)
        if flags is not None:
            scope_request_tokens(req, self.pic.algorithm, dummy_ids=self.pic.dummy_token_ids)
        key = _req_radix_key(self.radix, req, req.origin_input_ids,
                            req._compute_max_prefix_len(len(req.origin_input_ids)))
        # This native probe never splits nodes or touches access/LRU state.
        matched, node, _ = self.radix.tree_core.match_full_device_prefix(key)
        b = _prefix_boundary(matched, {0, *(end for _, end in req.pic_segments)})
        if flags is not None and any(
            start < matched < end and not flags[i]
            for i, (start, end) in enumerate(req.pic_segments)
        ):
            b = matched
        if b <= 0:
            return False
        keys = {(item["room"], item["seg_index"])
                for item in (getattr(req, "pic_combine", None) or ())
                if not item.get("is_local", False) and not item.get("inline_local", False)
                and req.pic_segments[item["seg_index"]][1] <= b}
        if not keys:
            return False
        lock = self.radix.lock(node)
        if lock is None:
            return False
        req._pic_early_pc_lock = lock
        req._pic_early_pc_keys = keys
        return True

    def release_combine_prefix(self, req):
        lock = req.__dict__.pop("_pic_early_pc_lock", None)
        req.__dict__.pop("_pic_early_pc_keys", None)
        self.radix.unlock(lock)

    def match_prefix(self, params: MatchPrefixParams) -> MatchResult:
        result = self._match_prefix(params)
        if getattr(params.req, "_pic_zero_remote_local", False):
            from nebula.integrations.sglang.transfer.scatter_xfer import classify_local_combine

            classify_local_combine(self, params.req, result)
        return result

    def _match_prefix(self, params: MatchPrefixParams) -> MatchResult:
        self._pic_drain_hit_touches()
        req = params.req
        if req is None or getattr(req, "pic_segments", None) is None:
            return self.pic.match_prefix(params)

        algorithm = getattr(self.pic, "algorithm", None)
        if getattr(algorithm, "requires_global_scoring_prefix", False):
            req.pic_global_scoring_len = 0

        if getattr(req, "_pic_recompute_segments", None):
            # Original forced-miss matching below now owns cold recomputation.
            self.release_combine_prefix(req)

        # Admission may retry after eviction; always re-match the original layout.
        if getattr(req, "pic_prebase_segments", None) is not None:
            req.pic_segments = list(req.pic_prebase_segments)
            req.pic_segment_cacheable = req.pic_prebase_cacheable
            req.pic_segment_roles = getattr(req, "pic_prebase_roles", None)
            req.uni_used_radix = False
            req.uni_needs_seg0_loadback = False

        # §7 guard: multimodal embed-override / extra_key mismatch -> radix
        # forces miss (schedule_batch.py:1177) AND PIC must not hit either.
        # PIC ignores extra_key, so same-tokens/diff-extra_key would wrongly hit.
        has_override = (
            getattr(req, "positional_embed_overrides", None) is not None
            or getattr(req, "extra_key", None) is not None
        )
        if algorithm is not None and getattr(req, "pic_segment_cacheable", None) is not None:
            from nebula.integrations.sglang.cache.prefix_keys import ScopedTokens, scope_request_tokens

            scope_request_tokens(
                req, algorithm, dummy_ids=self.pic.dummy_token_ids, contextual_only=has_override
            )
            if params.key is not None and not isinstance(params.key.token_ids, ScopedTokens):
                params.key.token_ids = ScopedTokens(params.key.token_ids, req.origin_input_ids.scopes)
        if has_override:
            # Whole seq to a forced-miss PIC path: last seg only, no hits.
            return self._forced_miss(req)

        # 1. radix.match(full seq) with cow_mamba=False: computes the consensus
        # match length p but runs NO COW -> no per-request req.kv.mamba_cow_src_index
        # / mamba_pool_idx side effects on the b==0 path (COW runs only in phase-2
        # once b>0 is proven).
        # Agreed scatter fallback must not be hidden inside a rank-local PC hit.
        match_key = (self._truncate_key(params.key, 0)
                     if getattr(req, "_pic_recompute_segments", None) else params.key)
        rmatch = self.radix.match_prefix(
            MatchPrefixParams(key=match_key, cow_mamba=False, req=req)
        )
        p = int(rmatch.device_prefix_len)
        # Deep = full device+host consensus depth (best_match_node): device slots p
        # + host tail that native admission will load back. Compute b HERE at the
        # deep depth so b and its COW mamba share best_match_node (spec §5①), not
        # the shallow device node. host_hit_length==0 (no demote / non-hierarchical)
        # -> deep==p -> identical to prior device-depth behavior (zero regression).
        host_hit = int(getattr(rmatch, "host_hit_length", 0) or 0)
        deep = p + host_hit
        seg_boundaries = {0} | {e for (_s, e) in req.pic_segments}
        b = _prefix_boundary(deep, seg_boundaries)
        flags = getattr(req, "pic_segment_cacheable", None)
        if flags is not None and any(
            s < deep < e and not flags[i]
            for i, (s, e) in enumerate(req.pic_segments)
        ):
            b = deep  # Contextual spans may reuse any native prefix checkpoint.
        # Radix-shared prefix length: the ONLY part of req_to_token that is
        # physically the radix tree's own slots (b>0 seg0 reads rmatch.device_indices
        # = the tree prefix KV). Everything else is fresh PIC-allocated real-pos KV.
        # checkpoint sets this as the radix insert's prev_prefix_len so radix
        # frees the fresh dups vs the tree (b==0 -> 0 -> free ALL matched dups).
        req.uni_radix_prefix_len = b

        if b == 0:
            # radix miss -> pure PIC extend (always correct, spec §5.1 fallback).
            res = (self.pic.match_prefix(params) if uses_only_pic_cache(req)
                   else self._match_pic_with_radix(params, rmatch))
            # Worker role (spec §4): scatter worker legs (pic_scatter_single_seg)
            # and decode-side combine carriers (pic_combine set, is_pic_combine
            # False) are PIC-only — not request-level, and they never ran
            # pic_alloc_for_extend / hold no radix linkage, so expose NO radix
            # linkage and let the finish stay pure-PIC (exposing linkage would
            # inc_lock_ref a radix node with no matching dec -> lock leak).
            # The prefill combine req and other non-scatter reqs DO go to radix:
            # expose the radix node linkage the phase-1 probe found so the finish
            # checkpoint can insert the request-level real-pos
            # seq (needs req.last_node for dec_lock_ref + insert). The next turn can
            # then match that prefix and fire b>0. PIC_DISABLE_UNICACHE routes to
            # pure PICache (escape hatch).
            if not uses_only_pic_cache(req):
                return res._replace(
                    last_device_node=rmatch.last_device_node,
                    best_match_node=rmatch.best_match_node,
                    last_host_node=rmatch.last_host_node,
                    host_hit_length=rmatch.host_hit_length,
                    mamba_host_hit_length=rmatch.mamba_host_hit_length,
                )
            return res

        # b>0: phase-2 re-match WITH COW at b's node so b and its mamba share ONE
        # consensus node (spec §5①). b==deep -> COW on the full key (best_match_node
        # == the deep node == b). b<deep (deep inside a local span, so b
        # snapped to the preceding segment boundary) -> COW on the key truncated to b
        # so best_match_node lands at node b, NOT the deeper node (else b/mamba
        # diverge -> silent wrong output). COW runs only once b>0 is proven.
        cow_key = params.key if b == deep else self._truncate_key(params.key, b)
        needs_clear_before_cow = getattr(req.kv, "mamba_needs_clear", False)
        rmatch = self.radix.match_prefix(
            MatchPrefixParams(key=cow_key, cow_mamba=True, req=req)
        )
        src = getattr(req.kv, "mamba_cow_src_index", None)
        has_mamba = self.pic.mamba_allocator is not None
        mamba_ok = not has_mamba or (src is not None and int(src.numel()) > 0)
        cow_deep = int(rmatch.device_prefix_len) + int(rmatch.host_hit_length or 0)
        if cow_deep != b or (
            not mamba_ok
            and not rmatch.host_hit_length
            and not rmatch.mamba_host_hit_length
        ):
            # Truncation can lose the checkpoint or match a shallower h(a).
            # Cancel deferred COW and all shared-prefix claims before PIC alloc
            # derives abort/finish ownership from uni_radix_prefix_len. Keep the
            # native request slot allocated; its normal release still owns it.
            req.uni_radix_prefix_len = 0
            req.uni_used_radix = False
            req.uni_needs_seg0_loadback = False
            req.kv.mamba_cow_src_index = None
            req.kv.mamba_needs_clear = needs_clear_before_cow
            return self.pic.match_prefix(params)

        # Physical device slots present NOW = min(b, p); [min(b,p), b) is host-only
        # (patched device-resident in init_load_back). mamba placeholder (-1) when
        # the deep node's mamba is on host -> also patched at load-back.
        dev_len = min(b, p)
        dev_prefix = self.radix.path_device_indices(rmatch.last_device_node)[:dev_len]
        hb = int(src[-1]) if src is not None and src.numel() else (-1 if has_mamba else None)
        needs_loadback = (b > dev_len) or (not mamba_ok)

        # 2. rebase pic_segments to extend区 (drop segs fully inside [0,b)).
        # Preserve the pre-rebase list first: rebasing folds the k leading
        # segments in [0,b) into ONE synthetic seg0, so req.pic_segments no longer
        # matches the frontend's original seg_index numbering (index-aligned to the
        # un-rebased segments, router pd_router.rs:1588). pic_combine billing bills
        # by that original seg_index, so it must index THIS saved list, not the
        # rebased one (else IndexError / wrong (s,t) on multi-turn b>0 reuse).
        req.pic_prebase_segments = list(req.pic_segments)
        flags = getattr(req, "pic_segment_cacheable", None)
        req.pic_prebase_cacheable = flags
        roles = getattr(req, "pic_segment_roles", None)
        req.pic_prebase_roles = roles
        extend_indices = [i for i, (s, e) in enumerate(req.pic_segments) if e > b]
        extend = [(max(b, req.pic_segments[i][0]), req.pic_segments[i][1])
                  for i in extend_indices]
        extend_flags = [flags[i] for i in extend_indices] if flags is not None else None
        extend_roles = [("global" if roles[i] == "system" else roles[i])
                        for i in extend_indices] if roles is not None else None
        req.pic_segments = [(0, b)] + extend
        if flags is not None:
            req.pic_segment_cacheable = [True] + extend_flags
        if roles is not None:
            req.pic_segment_roles = ["system"] + extend_roles

        # 3. PIC.match on extend区 only (temporarily present extend as segments).
        saved = req.pic_segments
        saved_flags = getattr(req, "pic_segment_cacheable", None)
        saved_roles = getattr(req, "pic_segment_roles", None)
        req.pic_segments = extend if extend else [(b, b)]
        if flags is not None:
            req.pic_segment_cacheable = extend_flags if extend else [False]
        if roles is not None:
            req.pic_segment_roles = extend_roles if extend else ["query"]
        try:
            pmatch = self._match_pic_with_radix(
                MatchPrefixParams(key=params.key, req=req), rmatch
            )
        finally:
            req.pic_segments = saved
            if flags is not None:
                req.pic_segment_cacheable = saved_flags
            if roles is not None:
                req.pic_segment_roles = saved_roles

        # 4. synthetic seg0 = radix prefix [0,b): full-attn real-pos KV + h(b).
        seg0 = self._synth_prefix_entry(b, dev_prefix, hb)
        # init_load_back patches seg0 KV/mamba to the deep node after load-back.
        req.uni_needs_seg0_loadback = needs_loadback
        per_seg = [seg0] + list(pmatch.pic_segment_entries or [None] * len(extend))
        device_indices = self._cat(dev_prefix, req._pic_prefix_indices)

        # Mark that radix prefix is actually used -> writeback hands the full-seq
        # real-pos KV to radix (§5.5/§5.6).
        req.uni_used_radix = True

        # Propagate radix host-hit ONLY when seg0 still needs the deep load-back
        # (its KV/mamba are host at match) so native admission fires init_load_back
        # (A4). A fully device-resident seg0 (b<=p, mamba device) is self-contained
        # -> host_hit=0 so no load-back appends slots that would corrupt the layout.
        if needs_loadback:
            host_len, mamba_len = rmatch.host_hit_length, rmatch.mamba_host_hit_length
            host_node = rmatch.last_host_node
        else:
            host_len, mamba_len, host_node = 0, 0, rmatch.last_device_node

        req._pic_prefix_indices = device_indices
        return MatchResult(
            device_prefix_len=int(device_indices.numel()),
            last_device_node=rmatch.last_device_node,
            last_host_node=host_node,
            best_match_node=rmatch.best_match_node,
            host_hit_length=host_len,
            mamba_host_hit_length=mamba_len,
            pic_segment_entries=per_seg,
        )

    def _match_pic_with_radix(self, params, rmatch):
        # PIC host loads share eviction with radix; retain the borrowed linkage.
        node = rmatch.best_match_node
        device_lock = self.radix.inc_lock_ref(node).to_dec_params()
        try:
            host_lock = self.radix.inc_host_lock_ref(node).to_dec_params()
            try:
                return self.pic.match_prefix(params)
            finally:
                self.radix.dec_host_lock_ref(node, host_lock)
        finally:
            self.radix.dec_lock_ref(node, device_lock)

    def _truncate_key(self, key, b):
        """RadixKey over the first b tokens (page_size=1 target) so a COW re-match
        anchors best_match_node at node b, not deeper (spec §5① same-node)."""
        if key is None:
            return None
        from sglang.srt.mem_cache.radix_cache import RadixKey

        return RadixKey(
            token_ids=key.token_ids[:b],
            extra_key=key.extra_key,
            is_bigram=getattr(key, "is_bigram", False),
            cache_salt=getattr(key, "cache_salt", None),
        )

    def _synth_prefix_entry(self, b, prefix_slots, hb):
        """Borrow the radix prefix KV and its same-boundary recurrent checkpoint.

        Host-only slots are completed by init_load_back. With extra buffers the
        finish checkpoint seeds the native keep slot from the composed PIC state.
        """
        from nebula.integrations.sglang.cache.picache import SegmentEntry

        return SegmentEntry(
            seg_hash=RADIX_PREFIX_SEG0_HASH,
            token_ids=None,
            full_kv_slots=prefix_slots,
            mamba_state_slot=hb,
        )

    @staticmethod
    def _cat(a, b):
        import torch

        if a is None or a.numel() == 0:
            return b
        if b is None or b.numel() == 0:
            return a
        return torch.cat([a, b.to(a.device)])

    def _forced_miss(self, req):
        """override/extra_key mismatch: no PIC hit, no radix prefix (§7)."""
        import torch

        per = [None] * len(req.pic_segments)
        dev = torch.empty(0, dtype=torch.int64)
        req._pic_prefix_indices = dev
        return MatchResult(0, None, None, None, pic_segment_entries=per)

    def prefix_device_indices(self, req):
        return self.pic.prefix_device_indices(req)

    def lock_request(self, req):
        lock = self.lock(req)
        # Native admission now owns the PC path, or owns cold-miss execution.
        self.release_combine_prefix(req)
        return lock

    def temporary_match_lock(self, req):
        lock = self.pic.temporary_match_lock(req)
        try:
            if req.last_node is not None:
                lock.radix_lock = self.radix.lock(req.last_node)
                if lock.radix_lock is not None:
                    # The exact native match now protects the prefix while
                    # admission checks its budget; leave the suffix evictable.
                    self.release_combine_prefix(req)
            return lock
        except BaseException:
            self.unlock(lock)
            raise

    def lock(self, node):
        if node is None:
            return None
        if isinstance(node, int):
            return self.radix.lock(node)
        return super().lock(node)

    def supports_prefix_sharing(self):
        return not self.disable

    def root_node_handle(self, extra_key=None):
        return self.radix.root_node_handle(extra_key=extra_key)

    def dfs_weight_order(self, node_handles):
        if any(node is None for node in node_handles):
            return list(range(len(node_handles)))
        return self.radix.dfs_weight_order(node_handles)

    def path_device_indices(self, node):
        return self.radix.path_device_indices(node)

    def load_back_is_cache_owned(self):
        return self.radix.load_back_is_cache_owned()

    def checkpoint(self, req, *, up_to, **kwargs):
        self.pic.cache_unfinished_req(req)
        if req.finished() and not uses_only_pic_cache(req) and getattr(req, "pic_segments", None) is not None:
            req.kv.cache_protected_len = getattr(req, "uni_radix_prefix_len", 0)
            receipt = getattr(req, "_pic_radix_lock", None)
            req.lock = TreeLock(req.last_node, receipt) if receipt is not None else None
            req._pic_radix_lock = None
            if getattr(self.pic.algorithm, "requires_global_scoring_prefix", False):
                end = selector_radix_end(req, up_to, self.pic.algorithm.settings, self.pic.dummy_token_ids)
                if end <= req.kv.cache_protected_len or (end < up_to and self.radix.supports_mamba()):
                    req._pic_radix_adopted = False
                    return
                up_to = end
            req._pic_radix_adopted = self._checkpoint_radix(req, up_to=up_to, **kwargs)

    def free_kv_row(self, kv, ranges):
        return self.pic.free_kv_row(kv, ranges)

    def on_release(self, req, *, checkpointed):
        if getattr(req, "_pic_radix_adopted", False):
            self.pic._settle_radix_adopt(req)
            self.radix.on_release(req, checkpointed=True)
            self.pic._active_kv_reqs.pop(id(req.kv), None)
        else:
            self.pic.on_release(req, checkpointed=checkpointed)

    def unlock(self, lock):
        from nebula.integrations.sglang.cache.picache import _PICMatchLock

        if isinstance(lock, _PICMatchLock):
            if not lock.released:
                try:
                    self.radix.unlock(lock.radix_lock)
                finally:
                    self.pic.unlock(lock)
            return
        if lock is None:
            return
        if isinstance(lock.node, int):
            return self.radix.unlock(lock)
        self.dec_lock_ref(lock.node, lock.receipt)

    def set_cache_partition(self, p, version) -> bool:
        if (
            type(p) not in (int, float)
            or not 0 <= p <= 1
            or type(version) is not int
            or not 0 <= version < 2**64
            or version < self._dynamic_cache_version
            or (version == self._dynamic_cache_version and p != self._dynamic_cache_p)
            or (self._fixed_partition and p != 0.5)
            or (not self._fixed_partition and self._evict_policy != "dynamic-cache")
        ):
            return False
        self._dynamic_cache_p, self._dynamic_cache_version = p, version
        return True

    def fixed_partition_residency(self):
        """Retained (KV tokens, Mamba slots), excluding active-only transfers."""
        core = self.radix.tree_core
        pc = tuple(
            core.component_evictable_size(ct)
            + core.component_protected_size(ct)
            for ct in (ComponentType.FULL, ComponentType.MAMBA)
        )
        entries = [e for e in self.pic._entries.values() if not e.transient]
        pic = (
            sum(e.full_kv_slots.numel() for e in entries if e.full_kv_slots is not None),
            sum(e.mamba_state_slot is not None for e in entries),
        )
        return pc, pic

    def _reserve_fixed_cache(self, side, full, mamba):
        if not self._fixed_partition:
            return True
        if any(n > limit for n, limit in zip((full, mamba), self._fixed_quotas)):
            return False
        used = self.fixed_partition_residency()[side]
        excess = tuple(max(0, u + n - limit) for u, n, limit in zip(used, (full, mamba), self._fixed_quotas))
        if not any(excess):
            return True
        cache = self.radix if side == 0 else self.pic
        evict = cache.evict_local if side == 0 else cache.evict
        evict(EvictParams(num_tokens=excess[0], mamba_num=excess[1]))
        return all(u + n <= limit for u, n, limit in zip(
            self.fixed_partition_residency()[side], (full, mamba), self._fixed_quotas
        ))

    def _checkpoint_radix(self, req, *, up_to, **kwargs):
        self._pic_drain_hit_touches()
        if not self._fixed_partition:
            self.radix.checkpoint(req, up_to=up_to, **kwargs)
            return True
        from sglang.srt.mem_cache.radix_cache import RadixKey

        cache_len = up_to
        if self.radix.supports_mamba() and not self.radix.enable_mamba_extra_buffer:
            write_pos = self.req_to_token_pool.mamba_pool.replayssm_write_pos
            if write_pos is not None and req.finished():
                cache_len -= int(write_pos[req.kv.mamba_pool_idx].item())
        key = RadixKey(req.full_untruncated_fill_ids[:cache_len], req.extra_key,
            is_bigram=self.radix.tree_core.is_eagle, cache_salt=req.cache_salt).page_aligned(self.page_size)
        # A hybrid checkpoint names the request-end state; a partial key cannot
        # retain that state. Decline the checkpoint and let normal release free it.
        if len(key) > self._fixed_quotas[0]:
            return False
        node = self.radix.resolve_node_handle(self.radix.root_node_handle(req.extra_key))
        offset, existing_full = 0, 0
        existing_mamba = False
        while offset < len(key):
            child = node.children.get(key.child_key_at(offset, self.page_size))
            if child is None:
                break
            shared = child.key.match_at(key, offset, self.page_size)
            if shared == 0:
                break
            if child.component_data[ComponentType.FULL].value is not None:
                existing_full += shared
            offset += shared
            node = child
            if offset == len(key) and shared == len(child.key):
                existing_mamba = child.component_data[ComponentType.MAMBA].value is not None
            if shared < len(child.key):
                break
        # Keep deduplicated slots live through both admission eviction and native
        # Mamba allocation; otherwise the projected new-token count can grow.
        lock = self.radix.lock(node.id)
        try:
            new_mamba = int(self.radix.supports_mamba() and not existing_mamba and len(key) > 0)
            if not self._reserve_fixed_cache(0, len(key) - existing_full, new_mamba):
                return False
            self.radix.checkpoint(req, up_to=up_to, **kwargs)
            return True
        finally:
            self.radix.unlock(lock)

    def _dynamic_cache_sizes(self, host):
        """PC/PIC occupancy in native (Full, SWA, Mamba) units, including locks."""
        from nebula.integrations.sglang.cache.picache import PICache

        types = (ComponentType.FULL, ComponentType.SWA, ComponentType.MAMBA)
        if host:
            pc = [0, 0, 0]
            # ponytail: one tree walk per host eviction; add native host counters
            # only if this bounded scan is measurable. Include GPU-backed copies.
            stack = list(self.radix.root_node.children.values())
            while stack:
                node = stack.pop()
                stack.extend(node.children.values())
                for i, ct in enumerate(types):
                    value = node.component_data[ct].host_value
                    if value is not None:
                        pc[i] += value.numel()
        else:
            core = self.radix.tree_core
            pc = [
                core.component_evictable_size(ct)
                + core.component_protected_size(ct)
                for ct in types
            ]
        if not host and type(self.pic) is PICache:
            states = 0 if self.pic.mamba_allocator is None else sum(
                entry.mamba_state_slot is not None for entry in self.pic._entries.values()
            )
            return [pc, [self.pic.total_size(), 0, states]]
        pic = [0, 0, 0]
        for entry in self.pic._entries.values():
            value = entry.host_value if host else entry.full_kv_slots
            slot = entry.mamba_host_value if host else entry.mamba_state_slot
            if value is not None:
                pic[0] += value.numel()
            pic[2] += int(slot is not None)
        return [pc, pic]

    def _empty_backup_pass(self, params):
        return (
            self.__dict__.get("_device_only_full", False)
            and self.radix.cache_controller is None and self.pic._hicache_controller is None
            and not params.host_backed_only and not params.device_backed_only
            and params.num_tokens > 0 and params.swa_num_tokens == 0 and params.mamba_num == 0
        )

    def evict(self, params: EvictParams) -> EvictResult:
        self._pic_drain_hit_touches()
        # DEVICE tier: arbitrate with the device evict/peek primitives.
        backed_first = getattr(self, "_backed_evict_first", False) and not params.host_backed_only
        if backed_first and self._empty_backup_pass(params):
            # Even the empty pass drains PIC touches once before the next census.
            self._pic_drain_hit_touches()
        elif backed_first:
            # Exhaust backups across BOTH indices before the ordinary policy.
            return self._evict_ordered(
                params,
                True,
                False,
                lambda backed_only, p: self._evict_dispatch(
                    replace(p, host_backed_only=backed_only),
                    lambda c, budget: (
                        c.evict_local if c is self.radix else c.evict
                    )(budget),
                    lambda c, budget: c.peek_oldest_evictable(budget),
                ),
            )
        return self._evict_dispatch(
            params,
            lambda c, p: (c.evict_local if c is self.radix else c.evict)(p),
            lambda c, p: c.peek_oldest_evictable(p),
        )

    def evict_host(self, params: EvictParams) -> EvictResult:
        self._pic_drain_hit_touches()
        # HOST tier: same policy arbitration (spec §3.8), driven by the host
        # evict/peek primitives (P0.2). One implementation, two tiers — the only
        # difference is the (evict_fn, peek_fn) selectors. Ages returned by
        # peek_oldest_evictable_host come off the shared get_and_increase_time_counter
        # clock, so global_lru compares them across radix/PIC exactly as on device.
        if (
            getattr(self, "_host_device_evict_first", False)
            and not params.device_backed_only
        ):
            return self._evict_ordered(
                params,
                True,
                False,
                lambda backed_only, p: self._evict_dispatch(
                    replace(p, device_backed_only=backed_only),
                    lambda c, budget: (
                        c.evict_host_budget if c is self.radix else c.evict_host
                    )(budget),
                    lambda c, budget: c.peek_oldest_evictable_host(budget),
                    host=True,
                ),
            )
        return self._evict_dispatch(
            params,
            lambda c, p: (
                c.evict_host_budget if c is self.radix else c.evict_host
            )(p),
            lambda c, p: c.peek_oldest_evictable_host(p),
            host=True,
        )

    def _evict_dispatch(self, params, evict_fn, peek_fn, host=False) -> EvictResult:
        policy = self._evict_policy
        if policy == "dynamic-cache" and self._dynamic_cache_p in (0.0, 1.0):
            # Endpoints use the exact native ordered budgets, inside the same
            # cross-class backup filter as every other policy.
            policy = "prefix_first" if self._dynamic_cache_p == 0.0 else "pic_first"
        if policy in ("global_lru", "dynamic-cache"):
            sizes = (
                self._dynamic_cache_sizes(host) if policy == "dynamic-cache" else None
            )
            return self._evict_global_lru(params, evict_fn, peek_fn, sizes, host=host)
        if policy == "pic_first":
            return self._evict_ordered(params, self.pic, self.radix, evict_fn)
        # prefix_first: radix first, PIC for the remainder only. Handing
        # BOTH the full budget over-evicts hot primed PIC segments (single-turn hit
        # 0.995->0.62); radix-first covers the (cold) combine entries and leaves
        # PIC's hot segments resident.
        return self._evict_ordered(params, self.radix, self.pic, evict_fn)

    def _evict_ordered(self, params, first, second, evict_fn) -> EvictResult:
        r = evict_fn(first, params)
        rem = replace(
            params,
            num_tokens=params.num_tokens - r.num_tokens_evicted,
            swa_num_tokens=params.swa_num_tokens - r.swa_num_tokens_evicted,
            mamba_num=params.mamba_num - r.mamba_num_evicted,
        )
        if rem.num_tokens > 0 or rem.swa_num_tokens > 0 or rem.mamba_num > 0:
            p = evict_fn(second, rem)
        else:
            p = EvictResult()
        return EvictResult(
            num_tokens_evicted=r.num_tokens_evicted + p.num_tokens_evicted,
            swa_num_tokens_evicted=r.swa_num_tokens_evicted + p.swa_num_tokens_evicted,
            mamba_num_evicted=r.mamba_num_evicted + p.mamba_num_evicted,
        )

    def _evict_global_lru(
        self, params: EvictParams, evict_fn, peek_fn, sizes=None, host=False
    ) -> EvictResult:
        # Interleave: peek each side's oldest evictable last_access, hand a chunk
        # budget to the older side, repeat until the budget is met or nothing is
        # evictable. chunk=1 -> one victim per step -> exact global-LRU (Task 1
        # made the two clocks comparable). Each side's own evict does the real
        # per-dimension accounting; the peek only decides which side goes next, so
        # a slightly-off peek costs ordering optimality, never correctness.
        nt, sw, mb = params.num_tokens, params.swa_num_tokens, params.mamba_num
        pic_eligibility_only = (
            sizes is not None and not host and nt > 0 and sw == 0 and mb == 0
        )
        from nebula.integrations.sglang.cache.picache import PICache, LRUStrategy, LFUStrategy

        frontier = None
        if (pic_eligibility_only and self._evict_policy == "dynamic-cache"
                and 0 < self._dynamic_cache_p < 1 and type(self.pic) is PICache
                and self.pic._hicache_controller is None
                and type(self.pic.eviction_strategy) in (LRUStrategy, LFUStrategy)
                and not params.host_backed_only
                and self.pic.__dict__.get("_pic_evict_frontier") is None):
            frontier = dict(heap=None, dirty=False, disabled=False)
            self.pic._pic_evict_frontier = frontier
        try:
            tot = EvictResult()
            while nt > 0 or sw > 0 or mb > 0:
                rem = replace(
                    params,
                    num_tokens=max(nt, 0), swa_num_tokens=max(sw, 0), mamba_num=max(mb, 0)
                )
                r_age = peek_fn(self.radix, rem)
                if pic_eligibility_only:
                    # Share arbitration replaces the age comparison when both sides
                    # are eligible; PIC's actual eviction still chooses its victim.
                    p_eligible = self.pic.has_evictable_device(rem)
                    pick_radix = not p_eligible
                else:
                    p_age = peek_fn(self.pic, rem)
                    p_eligible = p_age is not None
                    pick_radix = p_age is None or (r_age is not None and r_age <= p_age)
                if r_age is None and not p_eligible:
                    break
                if sizes is not None and r_age is not None and p_eligible:
                    # Mamba pressure wins on hybrid models; never compare slots to
                    # token counts. p is a soft share of this tier's resident cache.
                    dim = 2 if mb > 0 else (0 if nt > 0 else 1)
                    pick_radix = sizes[0][dim] > self._dynamic_cache_p * (
                        sizes[0][dim] + sizes[1][dim]
                    )
                chunk = replace(
                    params,
                    num_tokens=min(self._evict_chunk, nt) if nt > 0 else 0,
                    swa_num_tokens=min(self._evict_chunk, sw) if sw > 0 else 0,
                    mamba_num=min(self._evict_chunk, mb) if mb > 0 else 0,
                )
                res = evict_fn(self.radix if pick_radix else self.pic, chunk)
                if (
                    res.num_tokens_evicted == 0
                    and res.swa_num_tokens_evicted == 0
                    and res.mamba_num_evicted == 0
                ):
                    # picked side freed nothing (raced lock / peek stale): try the
                    # other side once; if both stuck, stop to avoid an infinite loop.
                    pick_radix = not pick_radix
                    res = evict_fn(self.radix if pick_radix else self.pic, chunk)
                    if (
                        res.num_tokens_evicted == 0
                        and res.swa_num_tokens_evicted == 0
                        and res.mamba_num_evicted == 0
                    ):
                        break
                if sizes is not None:
                    own = sizes[0 if pick_radix else 1]
                    for i, freed in enumerate(
                        (
                            res.num_tokens_evicted,
                            res.swa_num_tokens_evicted,
                            res.mamba_num_evicted,
                        )
                    ):
                        own[i] = max(0, own[i] - freed)
                nt -= res.num_tokens_evicted
                sw -= res.swa_num_tokens_evicted
                mb -= res.mamba_num_evicted
                tot = EvictResult(
                    num_tokens_evicted=tot.num_tokens_evicted + res.num_tokens_evicted,
                    swa_num_tokens_evicted=tot.swa_num_tokens_evicted
                    + res.swa_num_tokens_evicted,
                    mamba_num_evicted=tot.mamba_num_evicted + res.mamba_num_evicted,
                )
            return tot
        finally:
            if frontier is not None and not self.pic.__dict__.get("_pic_prealloc_frontier"):
                self.pic.__dict__.pop("_pic_evict_frontier", None)

    def inc_lock_ref(self, node: Any) -> IncLockRefResult:
        # scheduler passes the req here (see schedule_policy._req_inc_lock_ref);
        # radix wants a node (req.last_node), PICache wants the req.
        req = node
        if getattr(req, "last_node", None) is not None:
            # protects synthetic seg0 h(b) when b>0 (§6.4/§9.1). In the §11 gate
            # config b==0 -> last_node is None -> radix idle, no node to lock.
            req._pic_radix_lock = self.radix.inc_lock_ref(req.last_node).to_dec_params()
        return self.pic.inc_lock_ref(req)

    def dec_lock_ref(
        self, node: Any, params: Optional[DecLockRefParams] = None
    ) -> DecLockRefResult:
        req = node
        if getattr(req, "last_node", None) is not None:
            receipt = getattr(req, "_pic_radix_lock", None)
            if receipt is not None:
                self.radix.dec_lock_ref(req.last_node, receipt)
                req._pic_radix_lock = None
        if not getattr(req, "_pic_locks_released", False):
            self.pic.release_req_segment_locks(req)
        return DecLockRefResult(delta=0)

    def evictable_size(self) -> int:
        return self.radix.evictable_size() + self.pic.evictable_size()

    def protected_size(self) -> int:
        return self.radix.protected_size() + self.pic.protected_size()

    def full_evictable_size(self) -> int:
        return self.radix.full_evictable_size() + self.pic.full_evictable_size()

    def full_protected_size(self) -> int:
        # base returns 0 -> would false-report a leak (invariant_checker.py:84/88).
        return self.radix.full_protected_size() + self.pic.full_protected_size()

    def mamba_evictable_size(self) -> int:
        return self.radix.mamba_evictable_size() + self.pic.mamba_evictable_size()

    def mamba_protected_size(self) -> int:
        return self.radix.mamba_protected_size() + self.pic.mamba_protected_size()

    def total_size(self) -> int:
        # radix.total_size() -> (full_slots, aux_slots) tuple; pic -> int full.
        # Report full-pool slots held across both indices (shared pool, §4).
        r = self.radix.total_size()
        r_full = r[0] if isinstance(r, tuple) else r
        return r_full + self.pic.total_size()

    def pretty_print(self) -> None:
        # both sub-caches print so the OOM error path (common.py:292) isn't masked.
        self.radix.pretty_print()
        self.pic.pretty_print()

    def supports_mamba(self) -> bool:
        return self.pic.supports_mamba()

    def sanity_check(self) -> None:
        self.radix.sanity_check()

    def init_hicache(self, server_args, params) -> None:
        """Native method-style tier enablement (spec §3.8; mirrors
        UnifiedRadixCache.init_hicache + registry.py:167-172). Internalizes ALL
        the wiring the factory used to poke in at build so OFF/ON stay
        bit-identical to the pre-refactor build. Called only when hierarchical.
        """
        if self._fixed_partition:
            raise ValueError("fixed cache partition does not support hierarchical cache")
        radix = self.radix
        pic = self.pic
        # ① Turn the device->host tier ON: init the native HiCache controller.
        radix.init_hicache(server_args, params)
        self.cache_controller = radix.cache_controller
        # ② Route the layer-done counter to the worker (needs the tp_worker handle).
        self._tp_worker.register_hicache_layer_transfer_counter(self)
        # ③ small-seg single source of truth: radix host-tail load-back threshold
        # tracks pic_segment_min_tokens (spec §5①④). -1 => load back all; N>0 =>
        # N. Overrides init_hicache's default load_back_threshold=10.
        knob = getattr(resolving_view(server_args), "pic_segment_min_tokens", -1)
        radix.load_back_threshold = knob if (knob and knob > 0) else -1
        # ④ foreign (PIC-owned host-tail) acks route to PIC; PIC drives load-back
        # through the controller (B3/B4 READ pic._hicache_controller).
        radix.foreign_ack_handler = pic.try_hicache_ack
        # ⑤ wire the shared controller into PIC (native method-style).
        pic.init_hicache(
            radix.cache_controller, getattr(resolving_view(server_args), "hicache_write_lru_size", 8)
        )
