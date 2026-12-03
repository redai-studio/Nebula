"""Reserve PIC KV copies and snapshots alongside native prefill admission."""

from weakref import ref

from sglang.srt.managers.schedule_policy import AddReqResult, PrefillAdder

from nebula.integrations.sglang.execution.segment_plan import (
    cache_only_compile_spans, cold_recompute_tokens, scores_independent_hits, segment_forward_rows,
)
from nebula.integrations.sglang.cache.allocation import resolve_request_storage
from nebula.integrations.sglang.serving.segments import segment_dummy_ids
from sglang.srt.runtime_context import get_server_args


def _reap_idle_host_load(pic, *, peers_ready):
    if peers_ready:
        ack = pic.__dict__.pop("_pic_idle_load_ack", None)
        if ack is not None:
            for node_id in ack.node_ids:
                pic.on_hicache_ack(node_id)


class NebulaPrefillAdder(PrefillAdder):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        pic = getattr(self.tree_cache, "pic", self.tree_cache)
        if getattr(pic, "_hicache_controller", None) is not None:
            pic._pic_prefill_adder = ref(self)

    def _pic_extra_forward_tokens(self, req):
        pic = getattr(self.tree_cache, "pic", self.tree_cache)
        settings = pic.algorithm.settings
        dummy_ids = pic.dummy_token_ids
        pool = getattr(self.tree_cache, "req_to_token_pool", None)
        cold_seams = cold_recompute_tokens(
            req, pic.algorithm, has_state=getattr(pool, "mamba_allocator", None) is not None
        )
        scoring = scores_independent_hits(req, settings)
        extra_compile_rows = sum(
            end - start + len(segment_dummy_ids(dummy_ids, role, local=True))
            for (start, end), role in cache_only_compile_spans(req)
        )
        if not dummy_ids and not scoring and not any(cold_seams.values()):
            return extra_compile_rows
        misses = set(req.pic_miss_segments)
        physical_rows = sum(
            len(positions) + len(dummy)
            for _, _, _, _, positions, dummy in segment_forward_rows(
                req, misses, cold_seams, scoring=scoring, dummy_ids=dummy_ids
            )
        )
        # Native admission already bills logical misses and recomputed hit seams.
        hit_seams = getattr(req, "pic_hit_seam_positions", {})
        logical_rows = sum(end - start for start, end in misses) + sum(map(len, hit_seams.values()))
        return physical_rows - logical_rows + extra_compile_rows

    def _pic_storage(self, req):
        pic = getattr(self.tree_cache, "pic", self.tree_cache)
        return resolve_request_storage(
            req, pic.algorithm,
            has_state=getattr(self.tree_cache.req_to_token_pool, "mamba_allocator", None) is not None,
            min_tokens=getattr(get_server_args(), "pic_segment_min_tokens", -1),
            dummy_ids=pic.dummy_token_ids,
        )

    def _request_slot_reserve_for_req(self, req, *, extend_input_len=None):
        reserve = super()._request_slot_reserve_for_req(
            req, extend_input_len=extend_input_len
        )
        storage = self._pic_storage(req)
        physical = sum((miss.end - miss.start) * (miss.private + miss.public) + miss.temporary_tokens for miss in storage.misses)
        physical += sum(hit.end - hit.start for hit in storage.hits if hit.private)
        if extend_input_len is None:
            extend_input_len = (len(req.full_untruncated_fill_ids) - req.prefix_len
                                - max(req.host_hit_length - req.host_loaded_length, 0))
        # The native check and commit both charge the extension already. Add
        # only the physical KV beyond it; seam recompute tokens are included in
        # that extension, while even a truncated forward allocates all PIC KV.
        return reserve + max(physical - extend_input_len, 0)

    def _pic_mamba_slots(self, req):
        return sum(miss.state for miss in self._pic_storage(req).misses)

    def _pic_request_mamba_slots(self, req):
        pool = self.tree_cache.req_to_token_pool
        return (int(not req.kv.holds_mamba)
                + (pool.mamba_initial_tracking_slots
                   if req.kv.mamba_ping_pong_track_buffer is None else 0)
                + self._pic_mamba_slots(req))

    def _can_load_pic_host(self, num_tokens, has_state):
        # Matching a later candidate cannot spend slots promised to this batch.
        if not self.can_run_list:
            return True
        if num_tokens + has_state * self._mamba_slot_cost > self.memory_budget.remaining_current:
            return False
        if has_state:
            allocator = self.tree_cache.req_to_token_pool.mamba_allocator
            allocator.alloc_group_end()
            reserved = sum(self._pic_request_mamba_slots(req) for req in self.can_run_list)
            available = allocator.schedulable_available_size() + self.tree_cache.mamba_evictable_size()
            if reserved + 1 > available:
                return False
        return True

    def _mamba_gap_budget_for_req(self, req, *, include_host_hit=False):
        reserve = super()._mamba_gap_budget_for_req(req, include_host_hit=include_host_hit)
        if self._mamba_slot_cost:
            reserve += self._pic_mamba_slots(req) * self._mamba_slot_cost
        return reserve

    def add_one_req(self, req, has_chunked_req, truncation_align_size):
        pool = self.tree_cache.req_to_token_pool
        allocator = getattr(pool, "mamba_allocator", None)
        if allocator is not None:
            # Unused bulk COW reservations return before this batch allocates PIC snapshots.
            allocator.alloc_group_end()
            needed = sum(
                self._pic_request_mamba_slots(r)
                for r in [*self.can_run_list, req]
            ) + getattr(req, "mamba_host_hit_length", 0)
            with self._lock_node(req.last_node, req=req):
                available = (
                    allocator.schedulable_available_size()
                    + self.tree_cache.mamba_evictable_size()
                )
                if needed > available:
                    self._release_waiting_combine_holds(req)
                    return AddReqResult.NO_TOKEN
        extra = self._pic_extra_forward_tokens(req)
        self.rem_input_tokens -= extra
        try:
            result = super().add_one_req(req, has_chunked_req, truncation_align_size)
        finally:
            if req not in self.can_run_list:
                self.rem_input_tokens += extra
        if result == AddReqResult.NO_TOKEN and req not in self.can_run_list:
            self._release_waiting_combine_holds(req)
        return result

    def _release_waiting_combine_holds(self, blocked_req):
        from sglang.srt.disaggregation.utils import DisaggregationMode
        from sglang.srt.runtime_context import get_parallel
        from nebula.integrations.sglang.transfer.scatter_xfer import (
            release_combine_holds, _fallback_terminal_segment,
        )

        scheduler_ref = getattr(self.tree_cache, "_pic_scheduler", None)
        scheduler = scheduler_ref() if scheduler_ref is not None else None
        if scheduler is None:
            return
        if not self.can_run_list and getattr(blocked_req, "is_pic_combine", False):
            blocked_req._pic_admission_deferred_at = scheduler.forward_ct
        # Ready transfers must not pin the space their queued private copies need.
        # Native admission re-matches on retry; admitted requests keep their holds.
        bootstrap = getattr(scheduler, "disagg_prefill_bootstrap_queue", None)
        for queue in (scheduler.waiting_queue, getattr(bootstrap, "queue", ())):
            for req in queue:
                if getattr(req, "is_pic_combine", False) and req not in self.can_run_list:
                    release_combine_holds(scheduler, req)
        for entry in getattr(scheduler, "_pic_combine_parked", ()):
            req = entry["req"]
            keys = getattr(req, "_pic_early_pc_keys", ())
            if getattr(req, "_pic_early_pc_lock", None) is not None and keys:
                for key in tuple(keys):
                    _fallback_terminal_segment(
                        scheduler, entry, key, "PC prefix pin released for source admission"
                    )
                self.tree_cache.release_combine_prefix(req)

        # Matching can enqueue demand loads before this admission fails. With
        # no forward to submit them, their DMA pins prevent the next retry from
        # reclaiming those slots. Submit independently of a forward or peer admission.
        pic = getattr(self.tree_cache, "pic", None)
        cc = getattr(pic, "_hicache_controller", None)
        if (not self.can_run_list and cc is not None and cc.load_queue
                and not cc.ack_load_queue and getattr(pic, "_pic_idle_load_ack", None) is None
                and scheduler.disaggregation_mode == DisaggregationMode.PREFILL and get_parallel().pp_size == 1
                and scheduler.last_batch is None and not getattr(scheduler, "result_queue", ())
                and not getattr(scheduler, "disagg_prefill_inflight_queue", ())
                and scheduler.running_batch.is_empty()
                and all(node_id in pic._pic_pending and pic._pic_pending[node_id][1] == "load"
                        for op in cc.load_queue for node_id in op.node_ids)):
            pic.track_idle_load(cc.start_loading())
            # This rank-local submission cannot enter the shared native ACK FIFO.
            # Keep the source pinned until the scheduler observes completion.
            pic._pic_idle_load_ack = cc.ack_load_queue.pop()
