"""Nebula request admission, per-tick progress and TP-safe control delivery.

The engine Scheduler delegates here. Slot ownership and NIXL completion stay
in scatter_xfer and the cache; all TP collectives retain their tick ordering.
"""

from __future__ import annotations

import logging
import os
import time
from typing import TYPE_CHECKING
from weakref import WeakValueDictionary, ref

from sglang.srt.runtime_context import get_parallel

from nebula.integrations.sglang.diagnostics import pic_perf

if TYPE_CHECKING:
    from sglang.srt.managers.io_struct import PicScatterHandleReq
    from sglang.srt.managers.schedule_batch import Req

logger = logging.getLogger(__name__)


def run_batch(original, self, batch, *args, **kwargs):
    self._pic_prefill_control_intake(batch)
    self._pic_prepare_pd_transfer_indices(batch)
    return original(self, batch, *args, **kwargs)


class NebulaSchedulerMixin:
    def _pic_prepare_pd_transfer_indices(self, batch):
        from sglang.srt.disaggregation.base.conn import StateType
        from sglang.srt.disaggregation.utils import DisaggregationMode
        from sglang.srt.mem_cache.allocator.base import BaseTokenToKVPoolAllocator
        from sglang.srt.model_executor.forward_batch_info import ForwardMode
        from sglang.srt.utils.common import async_d2h
        from nebula.integrations.sglang.cache.uni_cache import UniCache

        if self.disaggregation_mode != DisaggregationMode.PREFILL or batch.forward_mode != ForwardMode.EXTEND:
            return
        for req in batch.reqs:
            req.__dict__.pop("_pic_pd_transfer_indices", None)
        if (type(self.tree_cache) is not UniCache or not self.enable_overlap
                or not self.is_generation or self.device != "cuda"
                or not batch.spec_algorithm.is_none() or batch.is_dllm()
                or batch.model_config.is_encoder_decoder or batch.hisparse_coordinator is not None
                or self.kv_checksum_computer is not None):
            return
        parallel = get_parallel()
        pool = self.req_to_token_pool
        allocator = self.token_to_kv_pool_allocator
        if (parallel.pp_size != 1 or parallel.attn_cp_size != 1 or parallel.dcp_size != 1
                or type(allocator).translate_kv_indices_for_transfer
                is not BaseTokenToKVPoolAllocator.translate_kv_indices_for_transfer):
            return
        state = self.disagg_prefill_bootstrap_queue.kv_manager.kv_args.state_types
        if state and (state != [StateType.MAMBA] or not getattr(pool, "mamba_translate_is_fusable", False)
                      or pool.mamba_v2p_table is not None):
            return
        host_enabled = self.tree_cache.pic._hicache_controller is not None
        for req in batch.reqs:
            if not host_enabled and not (state and getattr(req, "is_pic_combine", False)):
                continue
            if (getattr(req, "pic_scatter_single_seg", False) or req.pending_bootstrap
                    or req.is_retracted or req.retracted_stain or req.finished() or req.to_finish is not None
                    or req.discard_output_reason is not None or req.inflight_middle_chunks
                    or req.extend_batch_idx != 1 or req.extend_end != len(req.origin_input_ids)):
                continue
            idx = req.kv.req_pool_idx
            # Native forward waits on this schedule stream. Its result copy_done
            # fences these snapshots before the final PD send can read the row.
            req._pic_pd_transfer_indices = (
                async_d2h(pool.req_to_token[idx, :req.extend_end]),
                async_d2h(pool.req_index_to_mamba_index_mapping[idx]) if state else None,
            )

    def _pic_init_hit_progress(self):
        from nebula.integrations.sglang.transfer.hit_progress import configure_hit_progress

        configure_hit_progress(self)

    def _pic_prefill_control_intake(self, batch):
        from sglang.srt.disaggregation.utils import DisaggregationMode
        from sglang.srt.model_executor.forward_batch_info import ForwardMode

        parallel = get_parallel()
        if (self.disaggregation_mode != DisaggregationMode.PREFILL
                or not getattr(self.server_args, "pic_algorithm", None)
                or self.device != "cuda" or batch.forward_mode != ForwardMode.EXTEND
                or not batch.reqs
                or any(size != 1 for size in (parallel.tp_size, parallel.dp_size,
                                             parallel.pp_size, parallel.attn_cp_size))):
            return
        receiver = self.request_receiver
        cache = self.tree_cache
        pic = getattr(cache, "pic", None)
        if (pic is None or getattr(pic, "_hicache_controller", True) is not None
                or getattr(cache, "_fixed_partition", True)
                or getattr(self, "enable_hierarchical_cache", True)
                or getattr(self, "enable_lmcache", True)
                or getattr(self, "enable_unified_cache_external_linker", True)
                or receiver.input_blocker is not None or receiver.recv_skipper is not None
                or receiver.mm_receiver is not None
                or receiver.scripted_scheduler_hook is not None):
            return
        from nebula.integrations.sglang.cache.prefix_keys import RADIX_PREFIX_SEG0_HASH
        from sglang.srt.managers.io_struct import (
            TokenizedGenerateReqInput, TokenizedEmbeddingReqInput,
            BatchTokenizedGenerateReqInput, BatchTokenizedEmbeddingReqInput,
            PicScatterHandleReq,
        )

        ordinary = (TokenizedGenerateReqInput, TokenizedEmbeddingReqInput,
                    BatchTokenizedGenerateReqInput, BatchTokenizedEmbeddingReqInput)
        if any(not isinstance(req, ordinary) for req in self._deferred_input_requests):
            return
        parked = {id(item["req"]) for item in getattr(self, "_pic_combine_parked", ())}
        for req in batch.reqs:
            if (not getattr(req, "is_pic_combine", False)
                    or getattr(req, "pic_scatter_single_seg", False) or id(req) in parked
                    or getattr(getattr(req, "lock", None), "node", None) is not req):
                return
            for key, entry in req.pic_segment_entries.items():
                if key == RADIX_PREFIX_SEG0_HASH:
                    # Synthetic seg0 borrows native radix slots, not a PIC entry.
                    if (not getattr(req, "uni_used_radix", False) or req.last_node is None
                            or getattr(req, "_pic_radix_lock", None) is None):
                        return
                    continue
                held = req.pic_entry_locks.get(key)
                if (held is None or held[0] is not entry or held[1] <= 0
                        or entry.lock_ref < held[1] or cache._entries.get(key) is not entry):
                    return
        import torch
        if torch.cuda.is_current_stream_capturing():
            return

        def receive_handle(handle):
            self.handle_pic_scatter_handle(handle)
            return True

        receiver.progress_raw_request(receive_handle)
        # A deferred admin/terminal frame must first pass normal dispatch.
        if any(not isinstance(req, (*ordinary, PicScatterHandleReq))
               or (isinstance(req, PicScatterHandleReq) and req.terminal_error is not None)
               for req in receiver.raw_staging):
            return
        from nebula.integrations.sglang.transfer.scatter_xfer import (
            drain_transfers, try_push_pending,
        )

        # No new request is admitted here. A cached entry alone does not prove
        # DONE/r0 publication; only original retired-source pending holds can WRITE.
        try_push_pending(self, ready_only=True)
        drain_transfers(self)

    def _pic_init_dummy_ids(self):
        from nebula.integrations.sglang.cache.picache import PICache
        from nebula.integrations.sglang.server_args import resolve_dummy_ids

        cache = getattr(self.tree_cache, "pic", self.tree_cache)
        if isinstance(cache, PICache):
            cache.dummy_token_ids = resolve_dummy_ids(
                cache.algorithm.settings, self.server_args, self.tokenizer
            )

    def maybe_send_cached_prefix_chunk(self, req):
        if getattr(req, "_pic_loading_hit_spans", ()):
            # The ordinary post-forward PD send owns these layer-fenced slots.
            return
        if getattr(req, "pic_owned_hit_slots", None):
            import torch
            from sglang.srt.environ import envs
            from sglang.srt.mem_cache.memory_pool import MHATokenToKVPool, MLATokenToKVPool
            from sglang.srt.mem_cache.unified_memory_pool import UnifiedMHATokenToKVPool
            from nebula.integrations.sglang.cache.allocation import copy_kv_slots

            cache = getattr(self.tree_cache, "pic", self.tree_cache)
            settings = cache.algorithm.settings
            if not self.enable_overlap or not envs.SGLANG_DISAGG_PREFILL_EARLY_SEND_CACHED_PREFIX.get():
                return
            allocator = self.token_to_kv_pool_allocator
            raw_pool = allocator.get_kvcache()
            if settings.recompute_positions:
                # Never expose an owned seam before forward. The borrowed radix
                # prefix stays at its original positions throughout recomputation.
                if (type(raw_pool) is MHATokenToKVPool and cache.algorithm.name == "epic"
                        and raw_pool.layer_transfer_counter is None and not self.enable_staging
                        and not req.pending_bootstrap and not req.host_hit_length
                        and getattr(req, "uni_used_radix", False)):
                    end = req.uni_radix_prefix_len
                    if (req.start_send_idx < end <= min(req.prefix_len, req.kv.cache_protected_len)
                            and end % allocator.page_size == 0
                            and (0, end) in req.pic_borrowed_hit_slots
                            and not req.pic_hit_seam_positions.get((0, end))
                            and (parallel := get_parallel()).tp_size == parallel.pp_size == parallel.attn_cp_size == 1
                            and not parallel.dcp_enabled and self.forward_stream.query()):
                        # The sender reads only already-completed device writes;
                        # normal final send resumes at the updated start_send_idx.
                        self.send_kv_chunk(req, last_chunk=False, end_idx=end)
                return
            if (settings.correction_kind not in (None, "range")
                    or any(start < req.prefix_len for start, _ in req.pic_miss_segments)):
                return
            pool = getattr(raw_pool, "full_kv_pool", None)
            if settings.position_correction:
                # Restore raw KV before early transfer; HiCache MHA waits for the batch consumer.
                if ((type(raw_pool) is MHATokenToKVPool and raw_pool.kv_cache_layout == "nhd"
                         and not raw_pool.is_quantized_kv_cache)
                        or (type(raw_pool) is MLATokenToKVPool
                            and not req.host_hit_length
                            and (raw_pool.layer_transfer_counter is None
                                 or not settings.dummy_tokens and settings.dummy_content is None)
                            and getattr(self, "_war_barrier_enabled", False))):
                    req._pic_early_send = super().maybe_send_cached_prefix_chunk
                    runner = getattr(getattr(self, "tp_worker", None), "model_runner", None)
                    if (raw_pool.layer_transfer_counter is None and runner is not None
                            and getattr(self, "_war_barrier_enabled", False)):
                        from types import SimpleNamespace
                        from nebula.integrations.sglang.execution.backend import _restore_early_prefix

                        # The existing WAR wait already guards this schedule stream.
                        # Native index D2H fences these restores before transfer enqueue.
                        _restore_early_prefix(runner, SimpleNamespace(reqs=[req]), settings)
                return
            if not (type(pool) is MHATokenToKVPool or isinstance(pool, UnifiedMHATokenToKVPool)):
                return
            static = type(pool) is MHATokenToKVPool
            if static and (pool.kv_cache_layout != "nhd" or pool.is_quantized_kv_cache):
                return
            cached_end = req.early_send_prefix_end if self.enable_staging else None
            if cached_end is None:
                cached_end = req.prefix_len - req.host_hit_length
            if (req.pending_bootstrap or cached_end <= req.start_send_idx
                    or cached_end % allocator.page_size):
                return super().maybe_send_cached_prefix_chunk(req)
            targets, sources = [], []
            for start, end, key in req.pic_hit_segments:
                private = req.pic_owned_hit_slots.get((start, end))
                begin = max(start, req.start_send_idx) - start
                stop = min(end, cached_end) - start
                if private is not None and begin < stop:
                    targets.append(private[begin:stop])
                    sources.append(req.pic_segment_entries[key].full_kv_slots[begin:stop])
            if not targets:
                return super().maybe_send_cached_prefix_chunk(req)
            with self.forward_stream_ctx:
                self.forward_stream.wait_stream(self.schedule_stream)
                copy_kv_slots(allocator, torch.cat(targets), torch.cat(sources))
                # NIXL's index D2H must share the copy stream before DMA is queued.
                return super().maybe_send_cached_prefix_chunk(req)
        return super().maybe_send_cached_prefix_chunk(req)

    def process_batch_result_disagg_prefill(self, batch, result):
        retire = super().process_batch_result_disagg_prefill
        if not getattr(self, "_pic_hit_progress", None) or not self.enable_overlap:
            return retire(batch, result)
        from sglang.srt.model_executor.forward_batch_info import ForwardMode

        event = result.copy_done
        cache = getattr(self.tree_cache, "pic", self.tree_cache)
        parallel = get_parallel()
        if (batch.forward_mode != ForwardMode.EXTEND or result.delay_sample_func is not None
                or not getattr(event, "cuda_event", None) or not self.spec_algorithm.is_none()
                or parallel.pp_size != 1 or parallel.attn_cp_size != 1 or parallel.dcp_size != 1
                or cache._hicache_controller is not None or cache.mamba_allocator is not None
                or cache.algorithm.name != "epic" or not cache.algorithm.settings.position_correction):
            return retire(batch, result)

        # Schedule-stream index D2H -> forward on public slots -> this rank's
        # result copy. Native retirement joins it before checkpointing.
        marked = []
        try:
            for req in batch.reqs:
                if (not getattr(req, "pic_scatter_single_seg", False) or req.pending_bootstrap
                        or req.inflight_middle_chunks or req.extend_batch_idx != 1
                        or req.extend_end != len(req.origin_input_ids)):
                    continue
                span = (0, req.extend_end)
                if span not in getattr(req, "_pic_independent_compile_spans", ()):
                    continue
                record = (getattr(req, "pic_miss_segment_slots", None) or {}).get(span)
                if record is None:
                    continue
                _, slots, state = record
                indices = getattr(slots, "_pic_xfer_indices_cpu", None)
                if (state is None and indices is not None and indices.device.type == "cpu"
                        and indices.numel() == slots.numel() == req.extend_end
                        and slots.is_cuda and slots.device == event.device):
                    slots._pic_scatter_ready = event
                    marked.append(slots)
            return retire(batch, result)
        finally:
            for slots in marked:
                del slots._pic_scatter_ready

    def _pic_process_ready_final_result(self, next_batch=None):
        # With a younger result, its delayed sampling still owns the loop locals.
        parallel = get_parallel()
        if (not getattr(self.server_args, "pic_algorithm", None) or len(self.result_queue) != 1
                or not self.is_generation or not self.spec_algorithm.is_none()
                or self.enable_lora or self.chunked_req is not None
                or any(size != 1 for size in (parallel.tp_size, parallel.dp_size,
                                             parallel.pp_size, parallel.attn_cp_size))):
            return False
        from sglang.srt.model_executor.forward_batch_info import ForwardMode

        old_batch, result = self.result_queue[0]
        if old_batch.forward_mode != ForwardMode.EXTEND or not old_batch.reqs:
            return False
        reqs = old_batch.reqs
        if next_batch is not None:
            if (next_batch.forward_mode != ForwardMode.EXTEND or not next_batch.reqs
                    or {id(req) for req in old_batch.reqs} & {id(req) for req in next_batch.reqs}):
                return False
            reqs = (*reqs, *next_batch.reqs)
        if any(not (getattr(req, "is_pic_combine", False)
                    or getattr(req, "pic_scatter_single_seg", False))
               or req.inflight_middle_chunks != 0 or req.grammar is not None
               or req.extend_end != len(req.origin_input_ids)
               for req in reqs):
            return False
        if (result.delay_sample_func is not None or result.copy_done is None
                or not result.copy_done.query()):
            return False
        self.result_queue.popleft()
        self.process_batch_result(old_batch, result)
        return True

    def _pic_retire_cached_hits(self):
        hit_retire = getattr(self, "_pic_hit_retire", None)
        if hit_retire:
            from nebula.integrations.sglang.transfer.scatter_xfer import pic_scatter_retire

            self._pic_hit_retire = []
            for req, seg_hash in hit_retire:
                try:
                    pic_scatter_retire(self, req, seg_hash, recomputed=False)
                except Exception as e:
                    logger.warning("pic hit-retire failed rid=%s: %s", req.rid, e)

    def _pic_drain(self):
        progress = getattr(self, "_pic_hit_progress", None)
        if progress is not None:
            progress.drain_local()
            getattr(self.tree_cache, "pic", self.tree_cache)._pic_drain_hit_touches()
        # PIC Scatter: every-tick hook.
        #  - try_push_pending: worker side — fire any scatter seg whose combine
        #    dst handle has now arrived (non-blocking).
        #  - drain_transfers: agree source-pin release and destination publication
        #    together, so seg i+1 prefill overlaps seg i WRITE.
        # TP shards agree even when one shard's local queues are empty.
        from nebula.integrations.sglang.transfer.scatter_xfer import (
            drain_transfers,
            try_push_pending,
        )

        coalescing = self._pic_scatter_coalescing_enabled()
        if coalescing:
            self._pic_retire_cached_hits()
        try_push_pending(self)
        drain_transfers(self)
        if coalescing:
            self.waiting_queue = [
                req for req in self.waiting_queue if not self._pic_scatter_hit(req)
            ]
            # A notification can make another waiting source a cache hit.
            self._pic_retire_cached_hits()

        # PIC C2 sender-escape: drain scatter handle-envelopes OUT to the main
        # process (one drain per tick, non-blocking). send_output with recv_obj
        # unset just does socket.send_pyobj; no-op on non-rank-zero (socket None).
        out_q = self.__dict__.get("_pic_out_queue", [])
        self._pic_out_queue = []  # take ownership now (we consume it below)
        checkpoints = getattr(self.tree_cache, "_pc_checkpoint_stores", None)
        if checkpoints:
            out_q.extend(checkpoints)
            checkpoints.clear()
        # PIC C3: fold PICache residency deltas onto the same out-queue so one
        # drain carries both scatter envelopes and store/remove events. The buffer
        # is a per-seg_token_hash dict (intra-tick store/remove coalesced in
        # picache._emit_residency); drain its net values and clear.
        resid = getattr(self.tree_cache, "_pic_residency_deltas", None)
        if resid:
            out_q.extend(resid.values())
            resid.clear()

        # PIC (a) TP-aware scatter delivery: the escape socket exists only on
        # attn-TP rank 0, so on attn-TP>1 each rank's own scatter envelopes must
        # be gathered to rank 0, which escapes the union (each handle carries
        # home_tp_rank; the holder writes each shard back to its matching home
        # rank). Residency deltas stay per-worker (rank-0 escape, as before).
        # Every TP rank votes before skipping an empty gather.
        import torch.distributed as dist

        from sglang.srt.disaggregation.utils import DisaggregationMode
        from nebula.integrations.sglang.serving.messages import (
            PicControlBatchOut, PicScatterEnvelopeOut,
        )
        from nebula.integrations.sglang.transfer.scatter_xfer import _attn_tp_gt1

        # Configuration-derived gating keeps every shard on the same collective path.
        pic_tp_lockstep = (
            self.disaggregation_mode == DisaggregationMode.PREFILL
            and _attn_tp_gt1(self)
        )

        pic = getattr(self.tree_cache, "pic", None)
        idle_ack = getattr(pic, "_pic_idle_load_ack", None)
        idle_busy = idle_ack is not None and not idle_ack.finish_event.query()
        if pic_tp_lockstep:
            import torch

            # (a) TP-aware scatter delivery: all-gather each rank's scatter
            # envelopes; rank 0 escapes the union (handles carry home_tp_rank).
            mine = [it for it in out_q if isinstance(it, PicScatterEnvelopeOut)]
            rest = [it for it in out_q if not isinstance(it, PicScatterEnvelopeOut)]
            local_rooms = {
                entry["req"].bootstrap_room
                for entry in (self.__dict__.get("_pic_combine_parked") or [])
                if entry["req"].bootstrap_room is not None
            }
            has_host = pic is not None and pic._hicache_controller is not None
            reserved = {}
            reserve_error = None
            if has_host:
                try:
                    reserved = pic.reserve_home_hits(self)
                except Exception as exc:
                    reserve_error = exc
            active = torch.tensor([bool(mine or local_rooms or reserve_error), idle_busy],
                                  dtype=torch.int32, device="cpu")
            dist.all_reduce(active, op=dist.ReduceOp.MAX, group=self.attn_tp_cpu_group)
            has_rooms_or_control, idle_busy = active.tolist()
            gathered = [([], set())]
            if has_rooms_or_control:
                gathered = [None] * dist.get_world_size(self.attn_tp_cpu_group)
                payload = (mine, local_rooms)
                if has_host:
                    # All shards must restore the same span and state components.
                    layouts = {(key, len(reload.kv), reload.state is not None)
                               for key, reload in reserved.items()}
                    payload += (layouts, reserve_error is not None)
                dist.all_gather_object(gathered, payload, group=self.attn_tp_cpu_group)
            rooms = sorted(set.intersection(*(payload[1] for payload in gathered)))
            common_keys = []
            if has_host and has_rooms_or_control:
                if any(payload[3] for payload in gathered):
                    pic.finish_tp_home_hits(reserved, (), self.attn_tp_cpu_group)
                    raise RuntimeError("PIC early reload reservation failed on a TP shard") from reserve_error
                common_keys = sorted(key for key, _, _ in
                                     set.intersection(*(payload[2] for payload in gathered)))
            if get_parallel().attn_tp_rank == 0:
                out_q = rest + [env for payload in gathered for env in payload[0]]
            else:
                # scatter envelopes escape only from rank 0 (union above);
                # non-rank-0 keeps just its residency deltas (a no-op send anyway).
                out_q = rest

        if idle_ack is not None:
            from nebula.integrations.sglang.serving.admission import _reap_idle_host_load

            _reap_idle_host_load(pic, peers_ready=not idle_busy)
        if out_q:
            self.ipc_channels.send_to_tokenizer.send_output(
                PicControlBatchOut(items=out_q)
            )
            # Only envelopes handed to the independently running RPC sender qualify.
            if coalescing and getattr(self.tree_cache, "_hicache_controller", None) is not None:
                from nebula.integrations.sglang.serving.control_plane import mark_remote_handles

                mark_remote_handles(self, out_q)

        # Room intersection and handle envelopes share the same unconditional TP vote.
        if pic_tp_lockstep:
            from nebula.integrations.sglang.transfer.scatter_xfer import _release_combines_lockstep

            waiting = _release_combines_lockstep(self, rooms)
            if has_host:
                from nebula.integrations.sglang.serving.control_plane import mark_remote_handles

                # Rank zero sent all envelopes before the lockstep room vote;
                # each rank owns only its local shard's destination handles.
                mark_remote_handles(self, mine)
                remaining = [key for key in common_keys if key[0] in waiting]
                pic.finish_tp_home_hits(reserved, remaining, self.attn_tp_cpu_group)
        elif coalescing and getattr(pic, "_home_reload_intent", None):
            # drain_transfers already handled arrivals and released ready rooms.
            pic.submit_parked_home_hits(self)

        if not coalescing:
            self._pic_retire_cached_hits()

        if pic_perf.PIC_PERF_ENABLED:
            pic_perf.drain_forward_events(self)

    def _pic_scatter_coalescing_enabled(self):
        from nebula.integrations.sglang.transfer.scatter_xfer import _attn_tp_gt1
        from sglang.srt.disaggregation.utils import DisaggregationMode

        # ponytail: single-rank PD only; broader loops need active-state and
        # collective-safe cache-hit agreement before enabling this shortcut.
        return (
            self.disaggregation_mode == DisaggregationMode.PREFILL
            and getattr(self.server_args, "pp_size", 1) == 1
            and getattr(self.server_args, "attn_cp_size", 1) == 1
            and not _attn_tp_gt1(self)
        )

    def _pic_scatter_fresh(self, req: Req):
        # Req starts with empty fill/prefix state. A previous match or admission
        # can own resources that recomputed=False retirement does not release.
        return (
            getattr(req, "pic_scatter_single_seg", False)
            and not getattr(req, "is_retracted", False)
            and getattr(req, "to_finish", None) is None
            and getattr(req, "finished_reason", None) is None
            and getattr(req.kv, "req_pool_idx", None) is None
            and getattr(req.kv, "mamba_pool_idx", None) is None
            and getattr(req, "last_node", None) is None
            and getattr(req, "last_host_node", None) is None
            and getattr(req, "best_match_node", None) is None
            and not req.prefix_len
            and not getattr(req, "full_untruncated_fill_ids", ())
            and not getattr(req, "pic_segment_entries", {})
            and not getattr(req, "pic_hit_segments", ())
            and not getattr(req, "output_ids", ())
            and not getattr(req, "inflight_middle_chunks", 0)
        )

    def _pic_scatter_hit(self, req: Req, *, agree_tp=False):
        from nebula.integrations.sglang.cache.picache import acquire_segment_lock
        from sglang.srt.mem_cache.unified_cache.components.base import (
            get_and_increase_time_counter,
        )

        # Raw lookup deliberately serves host-only entries in place via
        # scatter_xfer._fire_write; prefix matching would promote them to device.
        entry = None
        if self._pic_scatter_fresh(req):
            seg_hash = self.tree_cache.segment_key(req, (0, len(req.origin_input_ids)))
            entry = self.tree_cache._entries.get(seg_hash)
        if agree_tp:
            import torch
            import torch.distributed as dist

            # Ingress is broadcast to every shard. Vote before taking a hit
            # hold or choosing between retirement and a model forward.
            count = torch.tensor(int(entry is not None), dtype=torch.int32, device="cpu")
            dist.all_reduce(count, op=dist.ReduceOp.SUM, group=self.attn_tp_cpu_group)
            hits = count.item()
            if hits != dist.get_world_size(self.attn_tp_cpu_group):
                if hits:
                    # The scatter request has one local span, independent of
                    # the original combine's segment number. Bypass radix too.
                    req.__dict__.setdefault("_pic_recompute_segments", set()).add(0)
                return False
        if entry is None:
            return False
        acquire_segment_lock(self.tree_cache, entry)  # hit-hold until tick-driven retire
        entry.last_access_time = get_and_increase_time_counter()
        self.tree_cache._pic_inc_hit_count(entry)
        if not hasattr(self, "_pic_hit_retire"):
            self._pic_hit_retire = []
        self._pic_hit_retire.append((req, seg_hash))
        return True

    def process_decode_queue(self):
        # Decode has no NIXL progress thread. Keep exactly one consumer:
        # the scheduler's normal notification path, even while idle at startup.
        if getattr(self, "_pd_connecting", None) and not self._pd_connecting.progress_connect():
            self._pd_connecting = None
        return super().process_decode_queue()

    def handle_pic_scatter_handle(self, recv_req: PicScatterHandleReq) -> None:
        if recv_req.room == -2:  # Local IPC only; peer RPC rejects negative rooms.
            manager = getattr(self.disagg_decode_prealloc_queue, "kv_manager", None)
            if hasattr(manager, "connect_prefills") and manager.connect_prefills(recv_req.pd_bootstrap_addrs):
                self._pd_connecting = manager
            return None
        # A source rank's terminal ACK fences only its matching destination shard.
        if (
            recv_req.home_tp_rank is not None
            and recv_req.home_tp_rank != get_parallel().attn_tp_rank
        ):
            return None
        if recv_req.room == -1:  # Reserved for local IPC; peer RPC rejects negative rooms.
            from nebula.integrations.sglang.transfer.scatter_xfer import bootstrap_peer

            return bootstrap_peer(self, recv_req, get_parallel().attn_tp_rank)
        if recv_req.terminal_error is not None:
            from nebula.integrations.sglang.transfer.scatter_xfer import handle_scatter_terminal

            handle_scatter_terminal(
                self,
                recv_req.room,
                recv_req.seg_index,
                recv_req.terminal_error,
                dma_terminal=recv_req.home_tp_rank is not None,
            )
            return None
        # PIC (a) TP-aware: home rank i and rank j each pushed their own dst
        # handle for this (room, seg). This holder rank writes only the shard for
        # the matching home rank (equal-TP i↔i), so drop the non-matching handle
        # BEFORE remember_handle_key — otherwise the sibling rank's handle would
        # be mistaken for a duplicate retry and lost.
        from nebula.integrations.sglang.transfer.scatter_xfer import remember_handle_key

        key = (recv_req.room, recv_req.seg_index)
        if not remember_handle_key(self, key):
            return None
        # Worker side (scatter opt A): stash the dst handle combine pushed so
        # maybe_push_after_prefill / try_push_pending can RDMA WRITE directly.
        # Fire-and-forget: combine's POST does not await a response (see
        # tokenizer pic_scatter_handle), so return None → no dangling output.
        if not hasattr(self, "_pic_scatter_handles"):
            self._pic_scatter_handles = {}
        self._pic_scatter_handles[key] = recv_req
        pic_perf.log_pic_perf("handle_recv", recv_req.room, seg=recv_req.seg_index)
        return None

    def _pic_park_combine_until_ready(self, req):
        from nebula.integrations.sglang.cache.uni_cache import UniCache
        from nebula.integrations.sglang.transfer.scatter_xfer import (
            _attn_tp_gt1,
            combine_gate_hashes,
            combine_ready,
            prealloc_and_push_handles,
            prepare_local_combine,
        )

        # Eligibility depends only on the broadcast plan. Actual hits are
        # reconciled at admission, after any eviction while queued.
        if isinstance(self.tree_cache, UniCache) and prepare_local_combine(req):
            return False

        # Snapshot the combine's leg keys from the (broadcast, identical
        # across ranks) request body BEFORE prealloc — prealloc mutates
        # req.pic_combine per-rank (local-hit eviction, alloc failure), so
        # only this pre-prealloc set is rank-invariant. The lockstep releaser
        # keys its reduce tensor off this fixed width; otherwise attn-TP ranks
        # would all_reduce different-length tensors and re-wedge.
        orig_combine_keys = sorted(
            (it["room"], it["seg_index"])
            for it in (getattr(req, "pic_combine", None) or [])
        )

        # Preallocation is transactional. Failed/terminal legs are removed
        # first and become ordinary local PIC misses.
        from nebula.integrations.sglang.cache.picache import PICache

        if (isinstance(self.tree_cache, UniCache) and not _attn_tp_gt1(self)
                and getattr(self, "_pic_skip_transfer", os.environ.get("PIC_SKIP_TRANSFER", "1") == "1")):
            self.tree_cache.pin_combine_prefix(req)
        pic = self.tree_cache.pic if type(self.tree_cache) is UniCache else None
        owns_frontier = (
            type(pic) is PICache and not _attn_tp_gt1(self) and pic._hicache_controller is None
            and getattr(self.tree_cache.req_to_token_pool, "mamba_allocator", None) is None
            and "_pic_evict_frontier" not in pic.__dict__
            and "_pic_prealloc_frontier" not in pic.__dict__
        )
        if owns_frontier:
            pic._pic_prealloc_frontier = True
        try:
            write_keys = prealloc_and_push_handles(self, req)
        except BaseException:
            if isinstance(self.tree_cache, UniCache):
                self.tree_cache.release_combine_prefix(req)
            raise
        finally:
            if owns_frontier:
                pic.__dict__.pop("_pic_evict_frontier", None)
                pic.__dict__.pop("_pic_prealloc_frontier", None)
        if not _attn_tp_gt1(self):
            from nebula.integrations.sglang.transfer.scatter_xfer import take_over_home_cold

            take_over_home_cold(self, {"req": req})
        gated = combine_gate_hashes(req)
        req._pic_combine_hashes = gated
        req.is_pic_combine = True
        if logger.isEnabledFor(logging.DEBUG):
            logger.debug(
                "PIC combine gating: rid=%s n_seg=%s gated=%s present=%s t=%.1f",
                req.rid,
                len(req.pic_segments) if req.pic_segments else 0,
                [h.hex()[:12] for h in gated],
                [h in self.tree_cache._entries for h in gated],
                time.time() * 1000,
            )
        # attn-TP>1: always park (skip the ready-at-gate fast path) so the
        # park decision is lockstep across ranks — release/terminate is then
        # owned by the every-tick _release_combines_lockstep. TP1 keeps the
        # fast path. See the tp2-combine-lockstep design spec.
        from nebula.integrations.sglang.transfer.scatter_xfer import _attn_tp_gt1

        if _attn_tp_gt1(self) or not combine_ready(self, req, gated):
            if not hasattr(self, "_pic_combine_parked"):
                self._pic_combine_parked = []
            now = time.monotonic()
            self._pic_combine_parked.append(
                {
                    "req": req,
                    "hashes": gated,
                    # Rank-invariant snapshot for the TP>1 lockstep reduce
                    # width (see _release_combines_lockstep).
                    "combine_keys": orig_combine_keys,
                    "write_keys": write_keys,
                    # Short per-leg data deadline: a still-missing gated leg
                    # falls back to LOCAL RECOMPUTE past this (barrier-less
                    # safety). The longer `deadline` below stays the hard
                    # whole-request abort.
                    "data_deadline": now
                    + self.server_args.pic_scatter_data_deadline_s,
                    "deadline": now + self.server_args.pic_scatter_timeout_s,
                }
            )
            return True
        return False

    def redknot_profile_reset(self, **kwargs):
        """Clear the scheduler-local collector before running calibration texts."""
        from nebula.integrations.sglang.execution.redknot_profile import reset_profile_collector

        reset_profile_collector(**kwargs)

    def redknot_profile_export(self, **kwargs):
        """RPC entry point for `tools/redknot/profile_heads.py`: same
        subprocess-isolation reason as `redknot_profile_reset`. Classifies
        the collector's fully-accumulated stats (every calibration text run
        so far) and writes the resulting `HeadClassConfig` straight to a JSON
        path for the driver to read back — one classification pass total,
        see `head_profiler.classify_heads`."""
        from nebula.integrations.sglang.execution.redknot_profile import export_profile_result

        export_profile_result(**kwargs)

    def redknot_profile_set_mode(self, **kwargs):
        """Switch the scheduler-local collector between baseline and prefixed passes."""
        from nebula.integrations.sglang.execution.redknot_profile import set_profile_mode

        set_profile_mode(**kwargs)

    def _pic_terminalize_before_forward(self, req, message):
        from nebula.integrations.sglang.transfer.scatter_xfer import terminalize_pic_before_forward

        return terminalize_pic_before_forward(self, req, message)

    def _pic_abort_chunked_request(self, req):
        from sglang.srt.disaggregation.utils import DisaggregationMode, prepare_abort

        self._pic_terminalize_before_forward(req, "Aborted")
        if self.disaggregation_mode != DisaggregationMode.PREFILL or getattr(
            req, "pic_scatter_single_seg", False
        ):
            return False
        req.disagg_kv_sender.abort()
        is_transfer_active = getattr(req.disagg_kv_sender, "is_transfer_active", None)
        if is_transfer_active is None or not is_transfer_active():
            return False
        prepare_abort(req, "Aborted")
        req.time_stats.trace_ctx.abort(abort_info={"reason": "Aborted"})
        req.to_finish = None
        if req not in self.disagg_prefill_inflight_queue:
            self.disagg_prefill_inflight_queue.append(req)
        self.chunked_req = None
        self._chunked_req_scheduled_last_iter = False
        self._pending_chunked_abort_req = None
        return True

    def _pic_enqueue_request(self, req: Req, is_retracted: bool = False):
        from sglang.srt.disaggregation.utils import DisaggregationMode

        if getattr(req, "pic_scatter_single_seg", False) and not is_retracted:
            from nebula.integrations.sglang.transfer.scatter_xfer import take_over_late_home_scatter

            if take_over_late_home_scatter(self, req):
                return True

        terminal_reason = getattr(req, "to_finish", None) or getattr(
            req, "finished_reason", None
        )
        if terminal_reason is not None and (
            getattr(req, "pic_scatter_meta", None)
            or getattr(req, "pic_combine", None) is not None
        ):
            from sglang.srt.managers.io_struct import AbortReq

            abort_info = (
                terminal_reason.to_json()
                if hasattr(terminal_reason, "to_json")
                else {
                    "type": "abort",
                    "message": str(terminal_reason),
                }
            )
            self._pic_terminalize_before_forward(
                req,
                getattr(
                    terminal_reason,
                    "message",
                    "scatter request rejected before forward",
                ),
            )
            req.time_stats.trace_ctx.abort(abort_info=abort_info)
            self.ipc_channels.send_to_tokenizer.send_output(
                AbortReq(finished_reason=abort_info, rid=req.rid), req
            )
            return True
        from nebula.integrations.sglang.cache.picache import PICache

        cache = getattr(self.tree_cache, "pic", self.tree_cache)
        if isinstance(cache, PICache):
            cache.__dict__.setdefault("_pic_requests", WeakValueDictionary())[id(req)] = req
            cache._pic_scheduler = ref(self)
        # PIC Scatter: 单段子请求做普通本地 prefill，绕过 PD bootstrap（不发真 decode）。
        # ponytail: scatter 子请求与原生 PD 请求互斥（前者带 single_seg），不影响后者路由。
        if getattr(req, "pic_scatter_single_seg", False):
            if not is_retracted:
                from nebula.integrations.sglang.transfer.scatter_xfer import _attn_tp_gt1

                agree_tp = self.disaggregation_mode == DisaggregationMode.PREFILL and _attn_tp_gt1(self)
                if self._pic_scatter_hit(req, agree_tp=agree_tp):
                    return True
            req.time_stats.set_wait_queue_entry_time()
            self.waiting_queue.append(req)
            return True
        # PIC Scatter: combine 请求门控——等所有 scattered 段到达 PICache 再入原生 PD。
        # ponytail: 门控键=全 scattered 段在 PICache；Q 段不 gate（combine forward 现 prefill）。
        # ONLY the prefill (combine) worker gates; the decode worker receives the same
        # body (with pic_combine) but must run the plain PD-decode role, not gate.
        if (
            getattr(req, "pic_combine", None) is not None
            and self.disaggregation_mode == DisaggregationMode.PREFILL
        ):
            if self._pic_park_combine_until_ready(req):
                return True
            # tp==1 & all present → fall through to normal enqueue (native PD prefill).
        return False

    def _pic_prioritize_combines(self):
        # PIC Scatter ②: ready combine = highest priority. Combines only reach
        # waiting_queue after all their scattered segments landed (parked until
        # then), so any is_pic_combine req here is ready. Sort them ahead of
        # scatter segment prefills so they run this batch, drain their dst mamba
        # slots + hand KV to decode ASAP (fast turnover at the fixed router cap).
        # Rejected combines yield until a batch runs so scatter can make progress.
        # Segments backfill with the remaining prefill budget. Env-gated for A/B.
        if getattr(self, "_pic_combine_priority", None) is None:
            self._pic_combine_priority = (
                os.environ.get("PIC_COMBINE_PRIORITY", "1") == "1"
            )
        if self._pic_combine_priority and any(
            getattr(r, "is_pic_combine", False) for r in self.waiting_queue
        ):
            from nebula.integrations.sglang.transfer.scatter_xfer import partition_combine_first

            partition_combine_first(self.waiting_queue, self.forward_ct)

    def _pic_finish_disagg_prefill(self, req):
        # Local scatter retires to the combine worker instead of PD decode.
        if getattr(req, "pic_scatter_single_seg", False):
            from nebula.integrations.sglang.transfer.scatter_xfer import pic_scatter_retire

            seg_hash = self.tree_cache.segment_key(req, (0, len(req.origin_input_ids)))
            pic_scatter_retire(self, req, seg_hash, recomputed=True)
            return True
        # The completed combine is the sole owner allowed to release its holds.
        if getattr(req, "is_pic_combine", False):
            from nebula.integrations.sglang.transfer.scatter_xfer import (
                finish_home_takeovers,
                pic_combine_cached_tokens,
                release_combine_holds,
            )

            from sglang.srt.managers.schedule_batch import FINISH_ABORT
            from nebula.integrations.sglang.serving.control_plane import emit_pic_compute_done_once

            req._pic_cache_feedback_ready = (
                getattr(req, "inflight_middle_chunks", 0) <= 0
                and not isinstance(getattr(req, "to_finish", None), FINISH_ABORT)
                and not isinstance(getattr(req, "finished_reason", None), FINISH_ABORT)
                and getattr(req, "discard_output_reason", None) is None
            )
            emit_pic_compute_done_once(self, req)
            if getattr(req, "inflight_middle_chunks", 0) <= 0:
                finish_home_takeovers(self, req)
            release_combine_holds(self, req)
            # Rebill recomputed segments before native metadata reaches decode.
            req.cached_tokens = pic_combine_cached_tokens(self, req)
        return False

    def _retire_aborted_prefill_result(self, req):
        retired = super()._retire_aborted_prefill_result(req)
        meta = getattr(req, "pic_scatter_meta", None) or {}
        sender = getattr(req, "disagg_kv_sender", None)
        dma_active = sender is not None and getattr(
            sender, "is_transfer_active", lambda: False
        )()
        if (not req.kv.holds_kv and not req.kv.holds_mamba and not dma_active
                and getattr(req, "metadata_buffer_index", -1) < 0):
            # This hook runs after native result synchronization, including
            # the case where an earlier abort already freed its resources.
            if meta.get("is_local"):
                from nebula.integrations.sglang.serving.control_plane import emit_pic_compute_done_once

                req._pic_home_retired = True
                req._pic_home_failed = True
                emit_pic_compute_done_once(self, req)
            if getattr(req, "is_pic_combine", False):
                from nebula.integrations.sglang.transfer.scatter_xfer import terminalize_pic_combine

                terminalize_pic_combine(self, req)
        return retired

    def _pic_check_scatter_admission(self, req, scatter_hashes):
        dependencies = getattr(req, "_pic_home_native_dependencies", None)
        if dependencies:
            # Native overlap admits before resolving the previous GPU result.
            # Its exact producer must publish and retire before prefix matching.
            from nebula.integrations.sglang.transfer.scatter_xfer import (
                _attn_tp_gt1, _fallback_terminal_segment,
            )

            keys = sorted(dependencies)
            ready = all(getattr(source, "_pic_home_retired", False)
                        for source in dependencies.values())
            failed = [int(getattr(dependencies[key], "_pic_home_failed", False))
                      for key in keys]
            if _attn_tp_gt1(self):
                import torch
                import torch.distributed as dist

                votes = torch.tensor([int(not ready)] + failed,
                                     dtype=torch.int32, device="cpu")
                dist.all_reduce(votes, op=dist.ReduceOp.MAX, group=self.attn_tp_cpu_group)
                dist.all_reduce(votes, op=dist.ReduceOp.MAX, group=self.attn_cp_cpu_group)
                values = votes.tolist()
                ready, failed = not values[0], values[1:]
            if not ready:
                return None, True
            for key, did_fail in zip(keys, failed):
                if did_fail:
                    _fallback_terminal_segment(self, {"req": req}, key,
                                               "native home scatter aborted")
                    self.__dict__.get("_pic_scatter_terminal_errors", {}).pop(key, None)
            req._pic_home_native_dependencies = {}
        if scatter_hashes is None or not getattr(req, "pic_scatter_single_seg", False):
            return None, False

        key = self.tree_cache.segment_key(req, (0, len(req.origin_input_ids)))
        return key, key in scatter_hashes and self._pic_scatter_fresh(req)

    def _pic_update_cache_partition(self, server_args_dict):
        if set(server_args_dict) != {"pic_cache_partition"}:
            return None
        from nebula.integrations.sglang.cache.uni_cache import UniCache
        from sglang.srt.managers.io_struct import SetInternalStateReqOutput

        update = server_args_dict["pic_cache_partition"]
        updated = (
            isinstance(self.tree_cache, UniCache)
            and isinstance(update, dict)
            and set(update) == {"p", "version"}
            and self.tree_cache.set_cache_partition(**update)
        )
        return SetInternalStateReqOutput(updated=updated)

    def _pic_active_scatter_hashes(self, adder):
        scatter_hashes = None
        if self._pic_scatter_coalescing_enabled():

            # The overlap loop publishes the previous result AFTER admission.
            # Native queues and accepted chunks are the only live producers.
            active_reqs = [
                req
                for batch, _ in getattr(self, "result_queue", ())
                for req in batch.reqs
            ] + adder.can_run_list
            if self.chunked_req is not None:
                active_reqs.append(self.chunked_req)
            scatter_hashes = {
                self.tree_cache.segment_key(r, (0, len(r.origin_input_ids)))
                for r in active_reqs
                if getattr(r, "pic_scatter_single_seg", False)
            }
        return scatter_hashes

    def _pic_add_cache_residency(self, ret):
        progress = getattr(self, "_pic_hit_progress", None)
        if progress is not None:
            ret["pic_hit_progress"] = progress.stats()
        # PIC scatter directory: report true residency (evicted segments drop
        # out) so the router's /pic_scatter/cached_segments rebuild is accurate.
        resident_fn = getattr(self.tree_cache, "resident_seg_token_hashes", None)
        if resident_fn is not None:
            ret["pic_cache_residency"] = {
                "text_hashes": resident_fn(),
                "resident_entries": len(getattr(self.tree_cache, "_entries", {})),
            }
            seg_fn = getattr(self.tree_cache, "resident_seg_hashes", None)
            if seg_fn is not None:  # physical-redundancy observability signal
                ret["pic_cache_residency"]["seg_hashes"] = seg_fn()
            # Per-holder residency tier ("device"/"host") keyed by directory hash:
            # ground truth for the router's tier-aware resync (inv-3). Absent on a
            # device-only deployment's snapshot means "all device" to the router.
            tiers_fn = getattr(self.tree_cache, "resident_seg_tiers", None)
            if tiers_fn is not None:
                ret["pic_cache_residency"]["tiers"] = tiers_fn()


class NebulaBatchResultMixin:
    __slots__ = ()

    def _pic_process_prefill_result(self, req: Req):
        if getattr(req, "pic_scatter_meta", None):
            from nebula.integrations.sglang.transfer.scatter_xfer import maybe_push_after_prefill

            maybe_push_after_prefill(req, self.metrics_reporter.scheduler)

        # Goal 2: prefill->decode boundary. The req has read its
        # hit segs / registered its miss segs; during decode it
        # uses its own private KV + own mamba, never the entry.
        # Release the PIC entry locks now so the segments become
        # evictable under pool pressure (finish skips the double
        # release via req._pic_locks_released).
        _pic = getattr(self.tree_cache, "pic", self.tree_cache)
        if hasattr(_pic, "release_req_segment_locks"):
            _pic.release_req_segment_locks(req)

    def _pic_chunked_compute_done(self, req: Req):
        if getattr(req, "_pic_compute_done_deferred", False):
            from nebula.integrations.sglang.serving.control_plane import emit_deferred_pic_compute_done_once

            emit_deferred_pic_compute_done_once(self.metrics_reporter.scheduler, req)
