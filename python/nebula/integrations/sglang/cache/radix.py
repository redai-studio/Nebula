"""Nebula radix policies over SGLang's native cache lifecycle."""

from __future__ import annotations

import os
from collections import defaultdict
from collections.abc import Iterator
from dataclasses import replace
from heapq import nsmallest
from typing import Optional

import torch

from sglang.srt.arg_groups.overrides import resolving_view
from sglang.srt.disaggregation.kv_events import StorageMedium
from sglang.srt.mem_cache.base_prefix_cache import EvictParams, EvictResult
from sglang.srt.mem_cache.evict_policy import LFUStrategy
from sglang.srt.mem_cache.unified_cache.components import (
    BASE_COMPONENT_TYPE,
    ComponentType,
    EvictLayer,
    TreeComponent,
    FullComponent,
    MambaComponent,
    SWAComponent,
)
from sglang.srt.mem_cache.unified_cache.tree_core_registry import register_tree_core_backend
from sglang.srt.mem_cache.unified_cache.unified_tree_core import UnifiedTreeCore
from sglang.srt.mem_cache.unified_radix_cache import UnifiedRadixCache, UnifiedTreeNode

from nebula.integrations.sglang.serving.request import uses_only_pic_cache


class _NebulaLFUTreeCore(UnifiedTreeCore):
    def _match_post_processor(self, params, value, best_match_node, *args):
        # Count actual matched paths, including host hits; splits inherit history.
        node = best_match_node
        while node is not self.root_node:
            node.hit_count += 1
            node = node.parent
        return super()._match_post_processor(params, value, best_match_node, *args)

    def _inc_hit_count_and_check(self, node):
        # Native write-back skips frequency updates along with backup thresholds.
        if self.is_write_back and not node.evicted:
            node.hit_count += 1
        return super()._inc_hit_count_and_check(node)


register_tree_core_backend("nebula_lfu", _NebulaLFUTreeCore)


class NebulaFullComponent(FullComponent):
    def cleanup_after_caching_req(self, req, is_finished, insert_result=None, insert_params=None):
        super().cleanup_after_caching_req(req, is_finished, insert_result, insert_params)
        uni = getattr(self.cache, "_uni_cache", None)
        if (uni is None or self.cache.tree_components != (ComponentType.FULL,)
                or not is_finished or not getattr(req, "is_pic_combine", False)
                or not getattr(req, "_pic_cache_feedback_ready", False)
                or insert_result is None or insert_result.rotation_tail_declined
                or insert_params is None or insert_params.key is None):
            return
        meta = getattr(req, "pic_load_meta", None)
        body = meta.get("cache_feedback") if isinstance(meta, dict) else None
        prefixes = body.get("prefixes") if isinstance(body, dict) else None
        if not isinstance(prefixes, list):
            return
        from nebula.integrations.sglang.serving.messages import PicResidencyDeltaOut

        # FULL can reuse every aligned boundary, without a Mamba endpoint state.
        # Publish actual insertion facts, including prefixes never hit before eviction.
        stored_len = min(len(insert_params.key), req.kv.cache_protected_len)
        for pair in prefixes:
            if (isinstance(pair, (list, tuple)) and len(pair) == 2
                    and type(pair[0]) is int and 0 <= pair[0] < 1 << 64
                    and type(pair[1]) is int and 0 < pair[1] <= stored_len
                    and pair[1] % self.cache.page_size == 0):
                uni._pc_checkpoint_stores.append(PicResidencyDeltaOut(
                    seg_token_hash=pair[0], op="pc_checkpoint_store"
                ))

    def update_component_on_insert_overlap(self, **kwargs):
        dup_start = max(0, kwargs["params"].prev_prefix_len - kwargs["total_prefix_len"])
        self.cache._reconcile_inserted_prefix(
            kwargs["node"].component_data[BASE_COMPONENT_TYPE].value,
            kwargs["value_slice"], dup_start, kwargs["prefix_len"],
        )
        return super().update_component_on_insert_overlap(**kwargs)

    def _evict_device_next_node(self, tracker, device_frees, host_frees):
        while True:
            node_id = super()._evict_device_next_node(tracker, device_frees, host_frees)
            if node_id is None or self.cache._device_eviction_allowed(
                self.tree_core.node_by_id(node_id), self, self.cache._eviction_params
            ):
                return node_id


class _NebulaStateEviction:
    def _evict_device_next_node(self, tracker, device_frees, host_frees):
        lru = self.tree_core.lru_lists[self.component_type]
        if isinstance(self.tree_core.eviction_strategy, LFUStrategy):
            self._evict_device_cursor = min(
                (node for node in lru.cache.values()
                 if node.component_data[self.component_type].lock_ref == 0
                 and self.cache._device_eviction_allowed(
                     node, self, self.cache._eviction_params
                 )),
                key=self._lfu_priority, default=None,
            )
        while self._evict_device_cursor is not None and lru.in_list(self._evict_device_cursor):
            if self.cache._device_eviction_allowed(
                self._evict_device_cursor, self, self.cache._eviction_params
            ):
                break
            self._evict_device_cursor = lru.get_prev_no_lock(self._evict_device_cursor)
        return super()._evict_device_next_node(tracker, device_frees, host_frees)

    def _lfu_priority(self, node):
        return (self.session_ref(node) > 0,
                self.tree_core.eviction_strategy.get_priority(node))

    def drive_host_eviction(self, num_tokens, tracker, device_frees, host_frees):
        if not isinstance(self.tree_core.eviction_strategy, LFUStrategy):
            return super().drive_host_eviction(
                num_tokens, tracker, device_frees, host_frees
            )
        ct = self.component_type
        lru = self.tree_core.host_lru_lists[ct]
        for node in sorted(lru.cache.values(), key=self._lfu_priority):
            if tracker[ct] >= num_tokens:
                break
            if not lru.in_list(node) or node.component_data[ct].host_lock_ref > 0:
                continue
            if node in self.tree_core.evictable_host_leaves and (
                not self.tree_core.enable_session_radix_cache
                or self._can_evict_leaf_atomically(node)
            ):
                self.tree_core._evict_host_leaf(node, tracker, device_frees, host_frees)
            else:
                self.tree_core._evict_component_and_detach_lru(
                    node, self, target=EvictLayer.HOST, tracker=tracker,
                    device_frees=device_frees, host_frees=host_frees,
                )
                self.tree_core._cascade_evict(
                    node, self, tracker, target=EvictLayer.HOST,
                    device_frees=device_frees, host_frees=host_frees,
                )
                self.tree_core._update_evictable_leaf_sets(node)


class NebulaMambaComponent(_NebulaStateEviction, MambaComponent):
    pass


class UniCacheMambaComponent(NebulaMambaComponent):
    """Keep native COW and publish composed Mamba checkpoints without retracking."""

    def finalize_match_result_in_tree_core(self, result, params, value_chunks, best_value_len):
        r = super().finalize_match_result_in_tree_core(result, params, value_chunks, best_value_len)
        return r._replace(mamba_branching_seqlen=None)

    def prepare_for_caching_req(self, req, insert_params, token_ids_len, is_finished):
        # Option A — keep extra_buffer + overlap on (spec §6.3 / §5.5). The PIC
        # forward writes only req.kv.mamba_pool_idx (the composed final state); it
        # never runs the native mamba-track path, so the ping-pong track buffer
        # stays empty for PIC reqs -> the stock extra_buffer commit would donate an
        # empty h(request-end). Fix: at finish seed the ping-pong keep-slot from
        # mamba_pool_idx (copy_from carries conv+ssm+transition+conv_tails for all
        # layers) and set the request-end track seqlen, then let the stock commit
        # run unchanged. Finish-time -> overlap-safe; no forward-kernel change.
        # Includes request-level combines. Scatter workers and decode combine
        # carriers never take the radix checkpoint path.
        if (
            is_finished
            and self.cache.enable_mamba_extra_buffer
            and req.kv.mamba_pool_idx is not None
            and not uses_only_pic_cache(req)
        ):
            pool = self.cache.req_to_token_pool
            keep_idx = pool.get_mamba_ping_pong_keep_idx(req)
            dst = req.kv.mamba_ping_pong_track_buffer[keep_idx]
            pool.mamba_pool.copy_from(req.kv.mamba_pool_idx.unsqueeze(0), dst.unsqueeze(0))
            req.kv.mamba_last_track_seqlen = token_ids_len
        return super().prepare_for_caching_req(
            req, insert_params, token_ids_len, is_finished
        )

    def cleanup_after_caching_req(self, req, is_finished, insert_result=None, insert_params=None):
        checkpoint_hash = None
        uni = getattr(self.cache, "_uni_cache", None)
        if (uni is not None and is_finished
                and getattr(req, "is_pic_combine", False)
                and getattr(req, "_pic_cache_feedback_ready", False)
                and insert_result is not None
                and not insert_result.mamba_exist
                and not insert_result.rotation_tail_declined
                and insert_params is not None and insert_params.key is not None):
            node = self.cache.tree_core.node_by_id(insert_result.last_device_node)
            if node is not None and node.component_data[ComponentType.MAMBA].value is not None:
                meta = getattr(req, "pic_load_meta", None)
                body = meta.get("cache_feedback") if isinstance(meta, dict) else None
                prefixes = body.get("prefixes") if isinstance(body, dict) else None
                if isinstance(prefixes, list):
                    for pair in prefixes:
                        if (isinstance(pair, (list, tuple)) and len(pair) == 2
                                and type(pair[0]) is int and 0 <= pair[0] < 1 << 64
                                and type(pair[1]) is int and pair[1] == len(insert_params.key)
                                and pair[1] > 0):
                            checkpoint_hash = pair[0]
                            break
        super().cleanup_after_caching_req(req, is_finished, insert_result, insert_params)
        if checkpoint_hash is not None:
            from nebula.integrations.sglang.serving.messages import PicResidencyDeltaOut

            # Historical insertion fact: never cancel it with PIC net-residency deltas.
            uni._pc_checkpoint_stores.append(PicResidencyDeltaOut(
                seg_token_hash=checkpoint_hash, op="pc_checkpoint_store"
            ))


class NebulaSWAComponent(_NebulaStateEviction, SWAComponent):
    pass


class NebulaRadixCache(UnifiedRadixCache):
    def __init__(self, params):
        self._backed_evict_first = os.environ.get("PIC_BACKED_EVICT_FIRST", "1") == "1"
        self._host_device_evict_first = (
            os.environ.get("PIC_HOST_DEVICE_EVICT_FIRST", "1") == "1"
        )
        params = replace(params, component_registry_override={
            ComponentType.FULL: NebulaFullComponent,
            ComponentType.MAMBA: NebulaMambaComponent,
            ComponentType.SWA: NebulaSWAComponent,
            **(params.component_registry_override or {}),
        })
        if params.eviction_policy == "lfu":
            params = replace(params, tree_core_backend="nebula_lfu")
        self._eviction_params = EvictParams()
        super().__init__(params)

    def init_hicache(self, server_args, params):
        super().init_hicache(server_args, params)
        self.write_lru_size = getattr(resolving_view(server_args), "hicache_write_lru_size", 8)
        if self.cache_controller.write_policy == "write_through_lru":
            self.write_through_threshold = float("inf")

    def check_hicache_events(self) -> None:
        if (
            self.cache_controller is not None
            and self.cache_controller.write_policy == "write_through_lru"
        ):
            self.prepare_lru_writes()
            self.cache_controller.start_writing()
        super().check_hicache_events()

    def prepare_lru_writes(self) -> None:
        """Queue K cold device positions, including protected writes and Mamba.

        Required ancestor backups are additional. Take the window before writing:
        native write locks must not shift it progressively toward hotter nodes.
        """
        if (
            self.cache_controller is None
            or self.cache_controller.write_policy != "write_through_lru"
            or self.disable
        ):
            return
        candidates = set(self.tree_core.evictable_device_leaves)
        mamba_lru = self.tree_core.lru_lists.get(ComponentType.MAMBA)
        if mamba_lru is not None:
            candidates.update(
                node
                for node in mamba_lru.cache.values()
                if not node.evicted
                and node.component_data[ComponentType.MAMBA].lock_ref == 0
                # A child's backup locks FULL ancestors, but their backed Mamba
                # positions remain evictable. Only fresh sources require no locks.
                and (
                    node.backuped
                    or not any(cd.lock_ref > 0 for cd in node.component_data)
                )
            )
        # Pending publish_nodes follows splits; lock_node alone loses fragments.
        for pending in self.ongoing_write_through.values():
            for node_id in pending.publish_node_ids:
                node = self.tree_core.node_by_id(node_id)
                if not node.evicted and (
                    node.component_data[ComponentType.MAMBA].value is not None
                    or not any(not child.evicted for child in node.children.values())
                ):
                    candidates.add(node)
        for node in nsmallest(
            self.write_lru_size, candidates, key=self.tree_core.eviction_strategy.get_priority
        ):
            if not node.backuped:
                self._execute_and_commit_kv_backup(self.tree_core.build_backup_kv_action(node.id))

    def _device_eviction_passes(self, params: EvictParams) -> tuple[EvictParams, ...]:
        if self._backed_evict_first and not params.host_backed_only:
            empty = getattr(getattr(self, "_uni_cache", None), "_empty_backup_pass", None)
            if empty is not None and empty(params):
                return (params,)
            return (replace(params, host_backed_only=True), params)
        return (params,)

    def evict(self, params: EvictParams) -> EvictResult:
        owner = getattr(self, "_uni_cache", None)
        return owner.evict(params) if owner is not None else self.evict_local(params)

    def evict_for_alloc(self, params: EvictParams) -> EvictResult:
        owner = getattr(self, "_uni_cache", None)
        return owner.evict_for_alloc(params) if owner is not None else super().evict_for_alloc(params)

    def evict_local(self, params: EvictParams) -> EvictResult:
        """Physical radix eviction, called by the shared-cache arbiter."""
        tracker = EvictResult()
        for budget in self._device_eviction_passes(params):
            remaining = replace(budget,
                num_tokens=max(0, params.num_tokens - tracker.num_tokens_evicted),
                swa_num_tokens=max(0, params.swa_num_tokens - tracker.swa_num_tokens_evicted),
                mamba_num=max(0, params.mamba_num - tracker.mamba_num_evicted),
            )
            self._eviction_params = remaining
            try:
                result = super().evict(remaining)
            finally:
                self._eviction_params = EvictParams()
            tracker.num_tokens_evicted += result.num_tokens_evicted
            tracker.swa_num_tokens_evicted += result.swa_num_tokens_evicted
            tracker.mamba_num_evicted += result.mamba_num_evicted
        return tracker

    def evict_host(
        self, num_tokens: int, component_type: ComponentType = BASE_COMPONENT_TYPE
    ) -> int:
        dimension = {
            BASE_COMPONENT_TYPE: "num_tokens",
            ComponentType.SWA: "swa_num_tokens",
            ComponentType.MAMBA: "mamba_num",
        }[component_type]
        params = EvictParams(**{dimension: num_tokens})
        owner = getattr(self, "_uni_cache", None)
        result = (
            owner.evict_host(params)
            if owner is not None
            else self.evict_host_budget(params)
        )
        return getattr(result, f"{dimension}_evicted")

    def evict_host_budget(self, params: EvictParams) -> EvictResult:
        """Share cascade accounting across all requested host-pool budgets."""
        tracker = {ct: 0 for ct in self.tree_components}
        if params.device_backed_only or self._host_device_evict_first:
            self._evict_device_backed_host(params, tracker)
        if not params.device_backed_only:
            for component_type, budget in (
                (BASE_COMPONENT_TYPE, params.num_tokens),
                (ComponentType.SWA, params.swa_num_tokens),
                (ComponentType.MAMBA, params.mamba_num),
            ):
                comp = self.components.get(component_type)
                if budget > 0 and comp is not None:
                    remaining = max(0, budget - tracker[component_type])
                    if remaining:
                        result = self.tree_core.drive_host_eviction(component_type, remaining)
                        try:
                            self._accumulate_tracker(tracker, result.tracker)
                        finally:
                            self._free_values(result.device_frees, result.host_frees)
        return EvictResult(
            num_tokens_evicted=tracker[BASE_COMPONENT_TYPE],
            swa_num_tokens_evicted=tracker.get(ComponentType.SWA, 0),
            mamba_num_evicted=tracker.get(ComponentType.MAMBA, 0),
        )

    def _reconcile_inserted_prefix(
        self, node_value, value_slice, dup_start: int, prefix_len: int
    ) -> None:
        """Reclaim stale prefix slots after excluding live and deferred-free slots."""
        uni = getattr(self, "_uni_cache", None)
        if uni is None:
            return
        assert self.page_size == 1, "Nebula prefix reconciliation requires page_size=1"
        if dup_start <= 0 or node_value is None:
            return
        count = min(dup_start, prefix_len, len(node_value))
        if count <= 0:
            return

        claimed = value_slice[:count]
        mismatch = claimed != node_value[:count]
        if not mismatch.any().item():
            return
        candidates = claimed[mismatch]
        allocator = self.token_to_kv_pool_allocator
        owners = (
            self.all_values_flatten(),
            uni.pic.all_values_flatten(),
            getattr(allocator, "free_pages", None),
            getattr(allocator, "release_pages", None),
            # Native checkpoints may reinsert before grouped frees flush.
            *(getattr(allocator, "free_group", None) or ()),
        )
        occupied = [slots for slots in owners if slots is not None and slots.numel()]
        if occupied:
            live = torch.cat(occupied) if len(occupied) > 1 else occupied[0]
            candidates = candidates[~torch.isin(candidates, live)]
        if candidates.numel():
            allocator.free(candidates)

    def _device_eviction_allowed(
        self, node: UnifiedTreeNode, trigger: TreeComponent, params: EvictParams
    ) -> bool:
        return not params.host_backed_only or self._device_eviction_is_host_backed(
            node, trigger
        )

    def _device_eviction_is_host_backed(
        self, node: UnifiedTreeNode, trigger: TreeComponent
    ) -> bool:
        """All device components freed by this trigger have completed backups."""
        if node.write_through_pending_id is not None:
            return False
        is_leaf = node in self.tree_core.evictable_device_leaves
        # A D-leaf always goes through FULL demotion, including aux triggers.
        if is_leaf:
            trigger = self.components[BASE_COMPONENT_TYPE]
        priority = trigger.eviction_priority(is_leaf)
        for comp in self._components_tuple:
            cd = node.component_data[comp.component_type]
            if cd.value is not None and comp.eviction_priority(is_leaf) <= priority:
                if cd.lock_ref > 0 or cd.host_value is None:
                    return False
        return True

    def peek_oldest_evictable(self, params: EvictParams) -> Optional[float]:
        """Read-only: last_access_time of the node this cache would evict next
        for the requested dimension, or None if nothing is evictable. Does not
        mutate any eviction structure."""
        if self.disable:
            return None
        ages = []
        if params.host_backed_only:
            if params.num_tokens > 0:
                ages.extend(
                    n.last_access_time
                    for n in self.tree_core.evictable_device_leaves
                    if self._device_eviction_is_host_backed(
                        n, self.components[BASE_COMPONENT_TYPE]
                    )
                )
            for ct, request in (
                (ComponentType.SWA, params.swa_num_tokens),
                (ComponentType.MAMBA, params.mamba_num),
            ):
                lru = self.tree_core.lru_lists.get(ct)
                node = lru.get_lru_no_lock() if lru is not None and request > 0 else None
                while node is not None:
                    if self._device_eviction_is_host_backed(node, self.components[ct]):
                        ages.append(node.last_access_time)
                        break
                    node = lru.get_prev_no_lock(node)
            return min(ages) if ages else None
        if params.num_tokens > 0 or params.swa_num_tokens > 0:
            leaves = self.tree_core.evictable_device_leaves
            if leaves:
                ages.append(min(n.last_access_time for n in leaves))
        if params.mamba_num > 0:
            lru = self.tree_core.lru_lists.get(ComponentType.MAMBA)
            node = lru.get_lru_no_lock() if lru is not None else None
            if node is not None:
                ages.append(node.last_access_time)
        return min(ages) if ages else None

    def _host_component_is_device_backed(
        self, node: UnifiedTreeNode, component_type: ComponentType
    ) -> bool:
        """The selected host component has a complete, unlocked device copy."""
        if (
            node.write_through_pending_id is not None
            or node.id in getattr(self, "ongoing_load_back", {})
        ):
            return False
        cd = node.component_data[component_type]
        if (
            cd.value is None
            or cd.host_value is None
            or cd.lock_ref != 0
            or cd.host_lock_ref != 0
        ):
            return False
        if component_type != BASE_COMPONENT_TYPE:
            return True
        return not node.children and all(
            other.host_value is None
            or (
                other.value is not None
                and other.lock_ref == 0
                and other.host_lock_ref == 0
            )
            for other in node.component_data
        )

    def _iter_device_backed_host_candidates(
        self, component_type: ComponentType
    ) -> Iterator[UnifiedTreeNode]:
        if component_type == BASE_COMPONENT_TYPE:
            for node in self.tree_core.evictable_device_leaves:
                if self._host_component_is_device_backed(node, component_type):
                    yield node
            return
        lru = self.tree_core.lru_lists.get(component_type)
        node = lru.get_lru_no_lock() if lru is not None else None
        while node is not None and lru.in_list(node):
            if self._host_component_is_device_backed(node, component_type):
                yield node
            node = lru.get_prev_no_lock(node)

    def _evict_device_backed_host(
        self, params: EvictParams, tracker: dict[ComponentType, int]
    ) -> None:
        for component_type, budget in (
            (BASE_COMPONENT_TYPE, params.num_tokens),
            (ComponentType.SWA, params.swa_num_tokens),
            (ComponentType.MAMBA, params.mamba_num),
        ):
            comp = self.components.get(component_type)
            if budget <= 0 or comp is None:
                continue
            # Snapshot before eviction can mutate the candidate sets or LRU.
            candidates = list(self._iter_device_backed_host_candidates(component_type))
            strategy = self.tree_core.eviction_strategy
            if component_type == BASE_COMPONENT_TYPE:
                candidates.sort(key=strategy.get_priority)
            elif isinstance(strategy, LFUStrategy):
                candidates.sort(key=lambda node: (
                    comp.session_ref(node) > 0, strategy.get_priority(node),
                ))
            for node in candidates:
                if tracker[component_type] >= budget:
                    break
                if component_type == BASE_COMPONENT_TYPE:
                    self.tree_core.kv_events.record_remove(node, medium=StorageMedium.CPU)
                device_frees, host_frees = defaultdict(list), defaultdict(list)
                try:
                    self.tree_core._evict_component_and_detach_lru(
                        node, comp, target=EvictLayer.HOST, tracker=tracker,
                        device_frees=device_frees, host_frees=host_frees,
                    )
                    if component_type == BASE_COMPONENT_TYPE:
                        self.tree_core._cascade_evict(
                            node, comp, tracker, target=EvictLayer.HOST,
                            device_frees=device_frees, host_frees=host_frees,
                        )
                finally:
                    self._free_values(device_frees, host_frees)

    def peek_oldest_evictable_host(self, params: EvictParams) -> Optional[float]:
        """Read-only host-tier mirror of peek_oldest_evictable: last_access_time of
        the host entry this cache would evict next for the requested dimension, or
        None if the host tier has nothing evictable. Host leaves are the same
        UnifiedTreeNodes as device leaves, so their last_access_time is on the SAME
        clock (get_and_increase_time_counter) — ages are comparable across tiers.
        Does not mutate any eviction structure."""
        if self.disable:
            return None
        if params.device_backed_only or getattr(
            self, "_host_device_evict_first", False
        ):
            oldest_backed = min(
                (node.last_access_time
                 for component_type, budget in (
                     (BASE_COMPONENT_TYPE, params.num_tokens),
                     (ComponentType.SWA, params.swa_num_tokens),
                     (ComponentType.MAMBA, params.mamba_num),
                 )
                 if budget > 0 and component_type in self.components
                 for node in self._iter_device_backed_host_candidates(component_type)),
                default=None,
            )
            if oldest_backed is not None:
                return oldest_backed
            if params.device_backed_only:
                return None
        ages = []
        if params.num_tokens > 0 or params.swa_num_tokens > 0:
            leaves = self.tree_core.evictable_host_leaves
            if leaves:
                ages.append(min(n.last_access_time for n in leaves))
        if params.mamba_num > 0:
            lru = self.tree_core.host_lru_lists.get(ComponentType.MAMBA)
            node = lru.get_lru_no_host_lock() if lru is not None else None
            if node is not None:
                ages.append(node.last_access_time)
        return min(ages) if ages else None
