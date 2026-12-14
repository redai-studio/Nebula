"""Nebula destination allocation, NIXL transfer and completion lifecycle.

Cache slots, holds, source pins and late-WRITE quarantine remain scheduler-owned.
Outgoing Dynamo messages are constructed in control_plane; this module reuses
only the engine's existing prefill NIXL manager for device and host transfers.
"""

import base64
import logging
import os
import time

import numpy as np
import torch

from sglang.srt.disaggregation.base.conn import StateType
from sglang.srt.mem_cache.allocation import alloc_token_slots
from sglang.srt.mem_cache.allocator.token import TokenToKVPoolAllocator
from sglang.srt.runtime_context import get_parallel
from nebula.integrations.sglang.serving.control_plane import (
    dispatch_handle_envelope as _dispatch_envelope,
    emit_pic_compute_done_once,
)
from nebula.integrations.sglang.serving.messages import PEER_GUARD_BYTES
from nebula.integrations.sglang.diagnostics.pic_perf import log_pic_perf
from nebula.integrations.sglang.cache.allocation import _alloc_one_mamba
from nebula.integrations.sglang.cache.prefix_keys import ScopedTokens, segment_role_index
from nebula.integrations.sglang.cache.picache import _entry_tier, acquire_segment_lock, release_segment_lock

logger = logging.getLogger(__name__)

def _get_manager(scheduler):
    # Reuse the prefill-role NixlKVManager (bootstrap queue .kv_manager) so
    # callers reach send_kvcache / maybe_send_extra without a new agent.
    queue = getattr(scheduler, "disagg_prefill_bootstrap_queue", None)
    mgr = getattr(queue, "kv_manager", None) if queue is not None else None
    if mgr is None:
        raise RuntimeError("scatter_xfer: prefill NixlKVManager not found")
    return mgr


def _dst_buf_info(kv_args):
    """Use the registered target buffers, excluding draft KV and other state."""
    kv_end = len(kv_args.kv_data_ptrs) - kv_args.num_draft_entries
    state_index = next(
        (i for i, kind in enumerate(kv_args.state_types) if kind == StateType.MAMBA),
        None,
    )
    st_ptrs = kv_args.state_data_ptrs[state_index] if state_index is not None else []
    st_item = kv_args.state_item_lens[state_index] if state_index is not None else []
    st_dim = kv_args.state_dim_per_tensor[state_index] if state_index is not None else None
    return {
        "dst_gpu_id": int(kv_args.gpu_id),
        "dst_kv_ptrs": [int(x) for x in kv_args.kv_data_ptrs[:kv_end]],
        "dst_kv_item_len": [int(x) for x in kv_args.kv_item_lens[:kv_end]],
        "dst_state_data_ptrs": [int(x) for x in st_ptrs],
        "dst_state_item_lens": [int(x) for x in st_item],
        "dst_state_dim_per_tensor": [int(x) for x in st_dim] if st_dim is not None else None,
    }


def _get_dst_meta(scheduler):
    mgr = _get_manager(scheduler)
    cached = scheduler.__dict__.get("_pic_dst_meta_cache")
    if cached is not None and cached[0] is mgr:
        return cached[1], cached[2]
    agent_meta_b64 = base64.b64encode(mgr.agent.get_agent_metadata()).decode()
    dst_buf_info = _dst_buf_info(mgr.kv_args)
    scheduler._pic_dst_meta_cache = (mgr, agent_meta_b64, dst_buf_info)
    return agent_meta_b64, dst_buf_info


def _alloc_dst_slots(
    scheduler,
    room,
    seg_index,
    n_tokens,
    seg_hash,
    token_ids,
    combine_hold_hashes,
    kv_slots=None,
):
    """Allocate dst KV+mamba slots and stash pending state with rollback on failure."""
    tc = scheduler.tree_cache
    mamba_pool = getattr(scheduler.req_to_token_pool, "mamba_allocator", None)
    mamba_slot = None
    inflight = False
    stashed = False
    try:
        if kv_slots is None:
            kv_slots = alloc_token_slots(tc, n_tokens).clone()
        # I-1: coerce to Python int at alloc so the except block's
        # torch.tensor([mamba_slot]) can't hit a numpy scalar.
        if mamba_pool is not None:
            mamba_slot = int(_alloc_one_mamba(mamba_pool, tc))
        tc.add_inflight(n_tokens, 1)
        inflight = True
        if not hasattr(scheduler, "_pic_scatter_pending"):
            scheduler._pic_scatter_pending = {}
        scheduler._pic_scatter_pending[(room, seg_index)] = {
            "kv_slots": kv_slots,
            "mamba_slot": mamba_slot,
            "n_tokens": n_tokens,
            "seg_hash": seg_hash,
            "token_ids": token_ids,
            "combine_hold_hashes": combine_hold_hashes,
        }
        stashed = True
    except Exception:
        if stashed:
            scheduler._pic_scatter_pending.pop((room, seg_index), None)
        if inflight:
            try:
                tc.remove_inflight(n_tokens, 1)
            except Exception:
                logger.exception("scatter_xfer: inflight allocation rollback failed")
        if mamba_slot is not None:
            try:
                mamba_pool.free(
                    torch.tensor(
                        [mamba_slot], dtype=torch.int64, device=kv_slots.device
                    )
                )
            except Exception:
                logger.exception("scatter_xfer: mamba allocation rollback failed")
        if kv_slots is not None:
            try:
                scheduler.token_to_kv_pool_allocator.free(kv_slots)
            except Exception:
                logger.exception("scatter_xfer: KV allocation rollback failed")
        raise
    return kv_slots, mamba_slot


def _build_dst_handle(
    room,
    seg_index,
    seg_hash,
    combine_instance_id,
    dst_buf_info,
    agent_meta_b64,
    kv_slots,
    mamba_slot,
    dst_kv_indices,
):
    if isinstance(dst_kv_indices, np.ndarray):
        # The cache owns just this segment, not a view of all pending destinations.
        kv_slots._pic_xfer_indices = dst_kv_indices.copy()
        dst_kv_indices = dst_kv_indices.tolist()
    else:
        kv_slots._pic_xfer_indices = np.asarray(dst_kv_indices, dtype=np.int32)
    return {
        "room": room,
        "seg_index": seg_index,
        "combine_instance_id": combine_instance_id,
        "agent_meta_b64": agent_meta_b64,
        **dst_buf_info,
        "dst_kv_indices": dst_kv_indices,
        "dst_state_indices": [int(mamba_slot)] if mamba_slot is not None else [],
        "notif_kv": f"{room}|{seg_index}|kv",
        "notif_mamba": f"{room}|{seg_index}|mamba",
        "segment_cache_key": seg_hash.hex(),
    }


def _alloc_dst(
    scheduler,
    room,
    seg_index,
    n_tokens,
    seg_hash,
    token_ids,
    combine_hold_hashes,
    combine_instance_id,
    dst_buf_info,
    agent_meta_b64,
):
    """Allocate dst KV+mamba slots on the combine node for one scattered seg,
    stash pending (with seg_hash+token_ids for later inject), and return a
    handle dict organized by KVArgsRegisterInfo+TransferInfo fields. Rollback
    order frees kv_slots / mamba_slot / inflight on any mid-alloc failure."""
    kv_slots, mamba_slot = _alloc_dst_slots(
        scheduler, room, seg_index, n_tokens, seg_hash, token_ids, combine_hold_hashes
    )
    try:
        dst_kv_indices = [int(x) for x in kv_slots.cpu().tolist()]
        return _build_dst_handle(
            room,
            seg_index,
            seg_hash,
            combine_instance_id,
            dst_buf_info,
            agent_meta_b64,
            kv_slots,
            mamba_slot,
            dst_kv_indices,
        )
    except Exception:
        info = scheduler._pic_scatter_pending.get((room, seg_index))
        if info is not None:
            _drop_pending_segment(scheduler, (room, seg_index), info)
        raise


_DEFAULT_ALLOC_DST = _alloc_dst


def prepare_local_combine(req):
    """Retain an all-inline plan for native admission, without arrival holds."""
    # Retraction may enqueue a request whose live segments are radix-rebased.
    # The initial validation owns the immutable original span/index mapping.
    if getattr(req, "_pic_zero_remote_local", False):
        return True
    plan = getattr(req, "pic_combine", None)
    segments = getattr(req, "pic_segments", None)
    flags = getattr(req, "pic_segment_cacheable", None)
    if (not isinstance(plan, (list, tuple)) or not plan
            or not isinstance(segments, (list, tuple)) or not segments
            or not isinstance(flags, (list, tuple)) or len(flags) != len(segments)
            or hasattr(req, "_pic_combine_hold_hashes")):
        return False
    spans = []
    seen = set()
    for item in plan:
        if (not isinstance(item, dict) or item.get("inline_local") is not True
                or item.get("is_local") is not True or item.get("source_load_meta") is not None):
            return False
        index = item.get("seg_index")
        if (type(index) is not int or index in seen or not 0 <= index < len(segments)
                or index >= len(flags) or not flags[index]
                or type(item.get("room")) not in (int, str)
                or type(item.get("seg_token_hash")) is not int
                or type(item.get("inline_cold", False)) is not bool):
            return False
        span = segments[index]
        if (not isinstance(span, (list, tuple)) or len(span) != 2
                or any(type(x) is not int for x in span)
                or not 0 <= span[0] < span[1] <= len(req.origin_input_ids)):
            return False
        seen.add(index)
        spans.append((tuple(span), item["seg_token_hash"], item.get("inline_cold", False)))
    req._pic_zero_remote_local = True
    req._pic_local_combine_spans = tuple(spans)
    req._pic_combine_hashes = []
    req.is_pic_combine = True
    return True


def agree_local_hits(scheduler, req, entries):
    """Vote once at native match, before building per-shard reuse plans."""
    cache = scheduler.tree_cache
    prefix = int(getattr(req, "uni_radix_prefix_len", 0))
    covered = {span: cache.segment_key(req, span, original=True) not in cache._entries
               for span, _, _ in req._pic_local_combine_spans if span[1] <= prefix}
    # The native radix prefix is shared. Keep the vote width independent of
    # rebasing so a mismatched prefix cannot hang the collective.
    width = len(getattr(req, "pic_prebase_segments", None) or req.pic_segments)
    votes = [entry is None for entry in entries] + list(covered.values())
    votes += [0] * (2 * width - len(votes))
    result = _home_takeover_max(scheduler, votes + [prefix, -prefix])
    if result[-2] != -result[-1]:
        raise RuntimeError("local combine requires a consistent radix prefix across shards")
    for i in range(len(entries)):
        if result[i]:
            entries[i] = None
    req._pic_local_prefix_missing = {
        span for span, missing in zip(covered, result[len(entries):]) if missing
    }


def classify_local_combine(cache, req, matched):
    """Rebuild local ownership metadata from this native admission attempt."""
    from nebula.integrations.sglang.cache.prefix_keys import RADIX_PREFIX_SEG0_HASH

    hit_spans = {tuple(span) for span, entry in
                 zip(req.pic_segments, matched.pic_segment_entries or ())
                 if entry is not None and entry.seg_hash != RADIX_PREFIX_SEG0_HASH}
    prefix = (int(getattr(req, "uni_radix_prefix_len", 0))
              if getattr(req, "uni_used_radix", False) else 0)
    fused, recompute = {}, set()
    missing = req.__dict__.pop("_pic_local_prefix_missing", None)
    for span, token_hash, cold in req._pic_local_combine_spans:
        if span in hit_spans:
            continue
        if span[1] <= prefix:
            # A PC hit needs no independent PIC lookup or lock. Retain a cold
            # snapshot obligation, or restore a directory hit evicted in queue.
            if missing is None:
                if cache.segment_key(req, span, original=True) in cache._entries:
                    continue
            elif span not in missing:
                continue
        if cold or span[1] <= prefix:
            fused[span] = token_hash
        else:
            recompute.add(span)
    req._pic_local_native_hit_spans = hit_spans
    req._pic_home_fused_spans = fused
    req._pic_inline_recompute_spans = recompute


def prealloc_and_push_handles(scheduler, req):
    """Combine side, on combine-request arrival (before self forward): batch
    pre-allocate every remote destination, then dispatch all handles atomically.
    Local legs take a request-owned cache hold but allocate no transfer target.
    Return the allocated remote keys for polling while the combine is parked."""
    pic_combine = getattr(req, "pic_combine", None)
    if not pic_combine:
        return
    segments = getattr(req, "pic_segments", None)
    if not segments:
        return
    flags = req.pic_segment_cacheable
    if any(not 0 <= item["seg_index"] < len(flags) or not flags[item["seg_index"]]
           for item in pic_combine):
        raise ValueError("Only local PIC segments may be scattered or independently reused")
    if hasattr(req, "_pic_combine_hold_hashes"):
        return
    role_index = segment_role_index(req, original=True, pack_ids=True)
    original_combine = list(pic_combine)

    terminal_errors = scheduler.__dict__.get("_pic_scatter_terminal_errors", {})
    early_errors = {
        (item["room"], item["seg_index"])
        for item in pic_combine
        if (item["room"], item["seg_index"]) in terminal_errors
    }
    deadlines = scheduler.__dict__.get("_pic_scatter_orphan_deadlines", {})
    for key in early_errors:
        terminal_errors.pop(key, None)
        deadlines.pop(key, None)
    if early_errors:
        req.pic_combine = [
            item
            for item in pic_combine
            if (item["room"], item["seg_index"]) not in early_errors
        ]
        pic_combine = req.pic_combine
        logger.warning(
            "scatter_xfer: %s sources failed before preallocation; "
            "recomputing locally",
            len(early_errors),
        )

    hold_hashes = []
    req._pic_combine_hold_hashes = hold_hashes
    seg_hashes = {}
    req._pic_combine_seg_hashes = seg_hashes
    if not hasattr(scheduler, "_pic_skip_transfer"):
        scheduler._pic_skip_transfer = os.environ.get("PIC_SKIP_TRANSFER", "1") == "1"
        logger.info(
            "PIC scatter config: PIC_SKIP_TRANSFER=%s", int(scheduler._pic_skip_transfer)
        )

    # Pin omitted home hits immediately on arrival, before destination
    # allocation or the combine gate can yield to eviction. A directory hit
    # may have gone stale; all TP shards must then recompute the same span.
    inline_items = [item for item in original_combine if item.get("inline_local", False)]
    inline_entries = []
    for item in inline_items:
        seg_index = item["seg_index"]
        seg_hash = scheduler.tree_cache.segment_key(req, segments[seg_index], original=True, role_index=role_index)
        seg_hashes[seg_index] = seg_hash
        entry = scheduler.tree_cache._entries.get(seg_hash)
        inline_entries.append(entry)
        if entry is not None:
            acquire_segment_lock(scheduler.tree_cache, entry)
            hold_hashes.append(seg_hash)
            # The omitted scatter hit still owns its original cache access.
            from sglang.srt.mem_cache.unified_cache.components.base import (
                get_and_increase_time_counter,
            )
            entry.last_access_time = get_and_increase_time_counter()
            scheduler.tree_cache._pic_inc_hit_count(entry)

    handles_by_worker = {}
    allocated_keys = []
    pending_dsts = []
    # In the static token allocator, consecutive allocations from free_pages
    # are slices of the same prefix. Stop before an eviction or a merge/sort.
    tc = scheduler.tree_cache
    allocator = getattr(tc, "token_to_kv_pool_allocator", None)
    batch_free = (
        type(allocator) is TokenToKVPoolAllocator
        and getattr(getattr(scheduler, "req_to_token_pool", None), "mamba_allocator", None) is None
    )
    group = []
    count = 0

    def flush_free():
        nonlocal count
        raw = alloc_token_slots(tc, count)
        claimed = 0
        try:
            packed = raw.clone()
            parts = packed.split([len(row[-1]) for row in group]) if len(group) > 1 else (packed,)
            for (target, room, index, digest, home, ids), slots in zip(group, parts):
                # _alloc_dst_slots owns this slice even when registration fails.
                claimed += len(ids)
                _alloc_dst_slots(scheduler, room, index, len(ids), digest, ids, hold_hashes, slots)
                allocated_keys.append((room, index))
                pending_dsts.append((target, room, index, digest, home, slots, None))
        finally:
            if claimed < count:
                allocator.free(raw[claimed:])
        group.clear()
        count = 0

    agent_meta_b64 = None
    dst_buf_info = None
    allocation_error = None
    ids = req.origin_input_ids
    if type(ids) is ScopedTokens:
        # Pending transfers retain plain token IDs, never radix scopes.
        ids = memoryview(ids)
    try:
        for item in pic_combine.copy():
            if item.get("inline_local", False):
                continue  # The request already owns its hold above.
            seg_index = item["seg_index"]
            room = item["room"]
            s, t = segments[seg_index]
            n_tokens = t - s
            seg_hash = scheduler.tree_cache.segment_key(req, (s, t), original=True, role_index=role_index)
            seg_hashes[seg_index] = seg_hash
            key = (room, seg_index)
            entry = scheduler.tree_cache._entries.get(seg_hash)

            if item.get("is_local", False):
                deadlines.pop(key, None)
                arrived = scheduler.__dict__.setdefault(
                    "_pic_scatter_seg_recomputed", {}
                )
                if entry is not None:
                    acquire_segment_lock(scheduler.tree_cache, entry)
                    hold_hashes.append(seg_hash)
                    arrived.setdefault(key, False)
                    scheduler.tree_cache.__dict__.setdefault(
                        "_pic_combine_hit_hashes", set()
                    ).add(seg_hash)
                elif key in arrived:
                    # The local source already retired but its entry was evicted.
                    # Remove this gate and let the combine recompute the segment.
                    arrived.pop(key)
                    req.pic_combine.remove(item)
                else:
                    scheduler.__dict__.setdefault("_pic_local_hold_claims", {})[
                        key
                    ] = {
                        "held": False,
                        "hold_hashes": hold_hashes,
                        "seg_hash": seg_hash,
                    }
                continue

            target_instance_id = item.get("worker_instance_id")
            combine_instance_id = item.get("combine_instance_id")
            if target_instance_id is None or combine_instance_id is None:
                raise ValueError(
                    "remote pic_combine item requires worker_instance_id and "
                    "combine_instance_id"
                )
            if key in getattr(req, "_pic_early_pc_keys", ()):
                # The fixed source leg still retires through the existing no-DMA protocol.
                handles_by_worker.setdefault(target_instance_id, []).append({
                    "room": room, "seg_index": seg_index,
                    "combine_instance_id": combine_instance_id, "skip_transfer": True,
                    "segment_cache_key": seg_hash.hex(),
                })
                log_pic_perf("handle_skip", room, seg=seg_index)
                continue
            if scheduler._pic_skip_transfer and entry is not None:
                acquire_segment_lock(scheduler.tree_cache, entry)
                hold_hashes.append(seg_hash)
                scheduler.__dict__.setdefault("_pic_scatter_seg_recomputed", {})[
                    key
                ] = False
                scheduler.tree_cache.__dict__.setdefault(
                    "_pic_combine_hit_hashes", set()
                ).add(seg_hash)
                skip_handle = {
                    "room": room,
                    "seg_index": seg_index,
                    "combine_instance_id": combine_instance_id,
                    "skip_transfer": True,
                    "segment_cache_key": seg_hash.hex(),
                }
                handles_by_worker.setdefault(target_instance_id, []).append(
                    skip_handle
                )
                log_pic_perf("handle_skip", room, seg=seg_index)
                continue
            token_ids = list(ids[s:t])
            if agent_meta_b64 is None:
                agent_meta_b64, dst_buf_info = _get_dst_meta(scheduler)
            if _alloc_dst is not _DEFAULT_ALLOC_DST:
                handle = _alloc_dst(
                    scheduler,
                    room,
                    seg_index,
                    n_tokens,
                    seg_hash,
                    token_ids,
                    hold_hashes,
                    combine_instance_id,
                    dst_buf_info,
                    agent_meta_b64,
                )
                allocated_keys.append(key)
                handles_by_worker.setdefault(target_instance_id, []).append(handle)
                log_pic_perf("handle_post", room, seg=seg_index)
            else:
                if batch_free:
                    if len(token_ids) == n_tokens and count + n_tokens <= len(allocator.free_pages):
                        group.append((target_instance_id, room, seg_index, seg_hash,
                                      combine_instance_id, token_ids))
                        count += n_tokens
                        continue
                    if group:
                        flush_free()
                kv_slots, mamba_slot = _alloc_dst_slots(
                    scheduler,
                    room,
                    seg_index,
                    n_tokens,
                    seg_hash,
                    token_ids,
                    hold_hashes,
                )
                allocated_keys.append(key)
                pending_dsts.append(
                    (
                        target_instance_id,
                        room,
                        seg_index,
                        seg_hash,
                        combine_instance_id,
                        kv_slots,
                        mamba_slot,
                    )
                )
        if group:
            flush_free()
        if pending_dsts:
            if len(pending_dsts) == 1:
                index_lists = [[int(x) for x in pending_dsts[0][5].cpu().tolist()]]
            elif all(
                isinstance(item[5], torch.Tensor) for item in pending_dsts
            ) and len({item[5].device for item in pending_dsts}) == 1:
                packed = torch.cat([item[5] for item in pending_dsts]).cpu()
                # Form the local int32 index once, before building the wire lists.
                flat_indices = None
                # Below 64 IDs the two range reductions cost more than the conversions.
                if packed.ndim == 1 and packed.numel() >= 64 and packed.dtype in (torch.int32, torch.int64):
                    indices = packed.numpy()
                    if indices.min(initial=0) >= 0 and indices.max(initial=0) < 2**31:
                        flat_indices = indices.astype(np.int32, copy=False)
                if flat_indices is None:
                    flat_indices = [int(x) for x in packed.tolist()]
                index_lists = []
                offset = 0
                for item in pending_dsts:
                    length = item[5].numel()
                    index_lists.append(flat_indices[offset:offset + length])
                    offset += length
            else:
                index_lists = [
                    [int(x) for x in item[5].cpu().tolist()] for item in pending_dsts
                ]
            for (
                target_instance_id,
                room,
                seg_index,
                seg_hash,
                combine_instance_id,
                kv_slots,
                mamba_slot,
            ), dst_kv_indices in zip(pending_dsts, index_lists):
                handle = _build_dst_handle(
                    room,
                    seg_index,
                    seg_hash,
                    combine_instance_id,
                    dst_buf_info,
                    agent_meta_b64,
                    kv_slots,
                    mamba_slot,
                    dst_kv_indices,
                )
                handles_by_worker.setdefault(target_instance_id, []).append(handle)
                log_pic_perf("handle_post", room, seg=seg_index)
    except Exception as e:
        allocation_error = f"PIC scatter destination allocation failed: {e}"
        logger.exception("scatter_xfer: %s", allocation_error)

    from sglang.srt.disaggregation.utils import DisaggregationMode
    import torch.distributed as dist

    allocation_failed = allocation_error is not None or len(req.pic_combine) != len(original_combine)
    tp_vote = (getattr(scheduler, "disaggregation_mode", None) == DisaggregationMode.PREFILL
               and _attn_tp_gt1(scheduler))
    failed = None
    if inline_items or tp_vote:
        failed = torch.tensor(
            [allocation_failed] + [entry is None for entry in inline_entries],
            dtype=torch.int32, device="cpu",
        )
        if tp_vote:
            # Vote on inline availability with the existing allocation collective.
            dist.all_reduce(failed, op=dist.ReduceOp.MAX, group=scheduler.attn_tp_cpu_group)
        allocation_failed = bool(failed[0].item())
    for item, entry, stale in zip(inline_items, inline_entries, failed.tolist()[1:] if inline_items else ()):
        seg_hash = seg_hashes[item["seg_index"]]
        key = (item["room"], item["seg_index"])
        if stale:
            if entry is not None:
                release_segment_lock(scheduler.tree_cache, entry)
                hold_hashes.remove(seg_hash)
            req.__dict__.setdefault("_pic_recompute_segments", set()).add(item["seg_index"])
            req.__dict__.setdefault("_pic_inline_recompute_spans", set()).add(
                tuple(segments[item["seg_index"]])
            )
            if item in req.pic_combine:
                req.pic_combine.remove(item)
        else:
            scheduler.__dict__.setdefault("_pic_scatter_seg_recomputed", {})[key] = False
            scheduler.tree_cache.__dict__.setdefault("_pic_combine_hit_hashes", set()).add(seg_hash)
    if allocation_failed:
        error = allocation_error or "PIC scatter preallocation unavailable on a TP shard"
        logger.warning("scatter_xfer: %s; recomputing locally", error)
        pending = getattr(scheduler, "_pic_scatter_pending", {})
        for key in allocated_keys:
            info = pending.get(key)
            if info is not None:
                try:
                    _drop_pending_segment(scheduler, key, info)
                except Exception:
                    logger.exception("scatter_xfer: prealloc rollback failed for %s", key)
                    info["terminal_error"] = error
                    info["dma_terminal"] = True  # No handles were dispatched.
        cleanup_aborted_combine(scheduler, req)
        req.__dict__.setdefault("_pic_recompute_segments", set()).update(
            item["seg_index"] for item in original_combine
        )
        req.pic_combine = []
        # No handles were sent: release source holds instead of waiting 600s.
        handles_by_worker.clear()
        for item in original_combine:
            worker = item.get("worker_instance_id")
            home = item.get("combine_instance_id")
            if not item.get("is_local", False) and worker is not None and home is not None:
                handles_by_worker.setdefault(worker, []).append({
                    "room": item["room"],
                    "seg_index": item["seg_index"],
                    "combine_instance_id": home,
                    "skip_transfer": True,
                })

    # Tag every handle with this home scheduler's attn-TP rank so the holder can
    # write each shard back to the matching home rank (equal-TP i↔i). The rank-0
    # escape only carries rank-0's handles today; _pic_drain all-gathers the other
    # ranks' handles across attn_tp_cpu_group and rank 0 escapes the union.
    if handles_by_worker:
        home_tp_rank = get_parallel().attn_tp_rank
        for target_instance_id, handles in handles_by_worker.items():
            for h in handles:
                h["home_tp_rank"] = home_tp_rank
            _dispatch_envelope(scheduler, target_instance_id, handles)
    return allocated_keys if not allocation_failed else None


def combine_gate_hashes(req):
    """Hashes still owned by live local/remote scatter legs."""
    seg_hashes = getattr(req, "_pic_combine_seg_hashes", {})
    dependencies = getattr(req, "_pic_home_native_dependencies", {})
    return [seg_hashes[item["seg_index"]] for item in req.pic_combine
            if (item["room"], item["seg_index"]) not in dependencies
            and (item["room"], item["seg_index"]) not in getattr(req, "_pic_early_pc_keys", ())]


def remember_handle_key(scheduler, key):
    """Deduplicate retries and retain no-DMA tombstones for one timeout."""
    now = time.monotonic()
    seen = scheduler.__dict__.setdefault("_pic_scatter_handle_seen", {})
    duplicate = key in seen
    seen[key] = now + scheduler.server_args.pic_scatter_timeout_s
    if duplicate:
        return False
    deadlines = scheduler.__dict__.setdefault("_pic_scatter_orphan_deadlines", {})
    deadlines[key] = now + scheduler.server_args.pic_scatter_timeout_s
    return True


def _expire_scatter_state(scheduler):
    now = time.monotonic()
    if now < getattr(scheduler, "_pic_scatter_next_gc", 0.0):
        return
    scheduler._pic_scatter_next_gc = now + 1.0
    deadlines = scheduler.__dict__.get("_pic_scatter_orphan_deadlines", {})
    for key, deadline in list(deadlines.items()):
        if deadline > now:
            continue
        deadlines.pop(key, None)
        scheduler.__dict__.get("_pic_scatter_seg_recomputed", {}).pop(key, None)
        scheduler.__dict__.get("_pic_scatter_terminal_errors", {}).pop(key, None)
        scheduler.__dict__.get("_pic_scatter_handles", {}).pop(key, None)
        scheduler.__dict__.get("_pic_scatter_terminal_sent", {}).pop(key, None)
    seen = scheduler.__dict__.get("_pic_scatter_handle_seen", {})
    for key, deadline in list(seen.items()):
        if deadline <= now:
            seen.pop(key, None)
    fences = scheduler.__dict__.get("_pic_home_takeover_fences", {})
    wall_ms = time.time() * 1000
    for key, fence in list(fences.items()):
        if fence["owner"] is None and fence["deadline"] <= wall_ms:
            fences.pop(key, None)
    # Retry confirmed terminal cleanup; elapsed time cannot fence a remote DMA.
    if not _attn_tp_gt1(scheduler):
        _reclaim_quarantine(scheduler, lambda key, info: info.get("dma_terminal", False))


def _reclaim_quarantine(scheduler, ready):
    """Physically free + drop quarantined dst slots for which `ready(key, info)`
    holds (WRITE landed, or this shard's DMA is confirmed terminal). Frees exactly
    once via _finish_pending_cleanup idempotent flags. Never injects — the leg
    was already recomputed locally. Returns the number reclaimed."""
    quarantine = scheduler.__dict__.get("_pic_scatter_quarantine", None)
    if not quarantine:
        return 0
    notif_seen = scheduler.__dict__.get("_pic_scatter_seen_notifs", set())
    reclaimed = 0
    for (room, seg_index), info in list(quarantine.items()):
        if not ready((room, seg_index), info):
            continue
        try:
            _finish_pending_cleanup(scheduler, info, free_slots=True)
        except Exception as e:
            logger.warning(
                "scatter_xfer: quarantine reclaim failed for %s: %s",
                (room, seg_index), e,
            )
            continue
        quarantine.pop((room, seg_index), None)
        scheduler.__dict__.get("_pic_scatter_terminal_errors", {}).pop(
            (room, seg_index), None
        )
        notif_seen.discard(f"{room}|{seg_index}|kv".encode())
        notif_seen.discard(f"{room}|{seg_index}|mamba".encode())
        reclaimed += 1
    return reclaimed


def release_combine_holds(scheduler, req):
    """Release cache holds, including admission retries that still own work."""
    release_pc = getattr(scheduler.tree_cache, "release_combine_prefix", None)
    if release_pc is not None:
        release_pc(req)
    entries = scheduler.tree_cache._entries
    hold_hashes = getattr(req, "_pic_combine_hold_hashes", [])
    for seg_hash in hold_hashes:
        entry = entries.get(seg_hash)
        if entry is not None and entry.lock_ref > 0:
            release_segment_lock(scheduler.tree_cache, entry)
    hold_hashes.clear()

    claims = scheduler.__dict__.get("_pic_local_hold_claims", {})
    for key in _combine_keys(req):
        claim = claims.get(key)
        if claim is not None and claim["hold_hashes"] is hold_hashes:
            claims.pop(key, None)


def _combine_keys(req):
    return {
        (item.get("room"), item.get("seg_index"))
        for item in getattr(req, "pic_combine", None) or []
    }


def cleanup_aborted_combine(scheduler, req):
    """Idempotently release PIC state on a pre-forward terminal path."""
    release_pc = getattr(scheduler.tree_cache, "release_combine_prefix", None)
    if release_pc is not None:
        release_pc(req)
    if not hasattr(req, "_pic_combine_hold_hashes"):
        return 0
    keys = _combine_keys(req)
    pending = getattr(scheduler, "_pic_scatter_pending", None) or {}
    quarantined = 0
    for key in keys:
        info = pending.get(key)
        if info is not None and not info.get("aborted"):
            info["aborted"] = True
            quarantined += 1
    release_combine_holds(scheduler, req)
    flags = scheduler.__dict__.get("_pic_scatter_seg_recomputed", {})
    deadlines = scheduler.__dict__.get("_pic_scatter_orphan_deadlines", {})
    for key in keys:
        flags.pop(key, None)
        deadlines.pop(key, None)
    return quarantined


def finish_home_takeovers(scheduler, req):
    """Close transferred work only at the owner's actual terminal boundary."""
    req._pic_home_takeover_done = True
    for key in req.__dict__.pop("_pic_home_takeover_keys", []):
        fence = scheduler.__dict__.get("_pic_home_takeover_fences", {}).get(key)
        if fence is not None and fence["owner"] is req:
            emit_pic_compute_done_once(scheduler, fence)
            fence["owner"] = None
    for source in req.__dict__.pop("_pic_home_taken_sources", []):
        meta = getattr(source, "pic_scatter_meta", None) or {}
        fence = scheduler.__dict__.get("_pic_home_takeover_fences", {}).get(
            (meta.get("scatter_room"), meta.get("seg_index"))
        )
        if fence is not None and fence.get("_pic_compute_done_emitted", False):
            source._pic_compute_done_emitted = True
        else:
            emit_pic_compute_done_once(scheduler, source)


def terminalize_pic_combine(scheduler, req):
    finish_home_takeovers(scheduler, req)
    emit_pic_compute_done_once(scheduler, req)
    return cleanup_aborted_combine(scheduler, req)


def terminalize_pic_before_forward(scheduler, req, reason):
    if getattr(req, "pic_combine", None) is not None:
        terminalize_pic_combine(scheduler, req)
    elif getattr(req, "pic_scatter_meta", None) or getattr(
        req, "pic_scatter_single_seg", False
    ):
        terminalize_pic_scatter_before_dma(scheduler, req, reason)


def _abort_parked_entry(scheduler, parked, entry, abort_req):
    """Return one terminal result without freeing a possibly-live DMA target."""
    if entry.get("aborted"):
        return
    entry["aborted"] = True
    req = entry["req"]
    quarantined = terminalize_pic_combine(scheduler, req)

    from sglang.srt.managers.io_struct import AbortReq

    scheduler.ipc_channels.send_to_tokenizer.send_output(
        AbortReq(
            rid=req.rid,
            finished_reason=getattr(abort_req, "finished_reason", None),
            abort_message=getattr(abort_req, "abort_message", None),
        ),
        req,
    )
    parked.remove(entry)
    if quarantined:
        logger.error(
            "scatter_xfer: quarantined %s live dst segments for aborted rid=%s",
            quarantined,
            req.rid,
        )


def abort_parked_combines(scheduler, abort_req):
    """Abort PIC combines, which live outside standard scheduler queues."""
    parked = getattr(scheduler, "_pic_combine_parked", None)
    if not parked:
        return
    for entry in list(parked):
        req = entry["req"]
        if abort_req.abort_all or req.rid.startswith(abort_req.rid):
            _abort_parked_entry(scheduler, parked, entry, abort_req)


def combine_ready(scheduler, req, hashes, *, ignore_keys=()):
    """Return true only after this combine's own local/remote arrivals land."""
    if not all(seg_hash in scheduler.tree_cache._entries for seg_hash in hashes):
        return False
    pending = getattr(scheduler, "_pic_scatter_pending", None) or {}
    claims = scheduler.__dict__.get("_pic_local_hold_claims", {})
    if not pending and not claims:
        return True
    keys = _combine_keys(req) - set(ignore_keys) - set(
        getattr(req, "_pic_home_native_dependencies", {})
    ) - set(getattr(req, "_pic_early_pc_keys", ()))
    if pending and not pending.keys().isdisjoint(keys):
        return False
    if not claims:
        return True
    hold_hashes = getattr(req, "_pic_combine_hold_hashes", [])
    return not any(
        (claim := claims.get(key)) is not None
        and claim["hold_hashes"] is hold_hashes
        and not claim["held"]
        for key in keys
    )



def _unstarted_home_scatter(req):
    """A rejected prefix match borrows metadata but owns no execution state."""
    kv = getattr(req, "kv", None)
    return (
        getattr(req, "pic_scatter_single_seg", False)
        and kv is not None
        and getattr(kv, "req_pool_idx", None) is None
        and getattr(kv, "mamba_pool_idx", None) is None
        and not getattr(req, "is_retracted", False)
        and getattr(req, "to_finish", None) is None
        and getattr(req, "finished_reason", None) is None
        and getattr(req, "session", None) is None
        and getattr(req, "lock", None) is None
        and getattr(req, "_pic_radix_lock", None) is None
        and not getattr(req, "output_ids", ())
        and not getattr(req, "inflight_middle_chunks", 0)
        and not getattr(req, "pic_inflight_tokens", 0)
        and not getattr(req, "pic_inflight_mamba", 0)
        and not getattr(req, "pic_entry_locks", {})
        and not getattr(req, "pic_miss_segment_slots", {})
        and not getattr(req, "pic_owned_hit_slots", {})
        and not getattr(req, "pic_borrowed_hit_slots", {})
        and not getattr(req, "pic_segment_workspace", {})
    )

def _finish_taken_home_scatter(scheduler, req, owner):
    """Retire an unstarted scatter after its exact room moved to combine."""
    from sglang.srt.managers.schedule_batch import FINISH_LENGTH
    from sglang.srt.mem_cache.base_prefix_cache import CacheRequestOutcome

    if getattr(req, "_pic_home_taken", False):
        return
    req._pic_home_taken = True
    meta = getattr(req, "pic_scatter_meta", None) or {}
    fence = scheduler.__dict__.get("_pic_home_takeover_fences", {}).get(
        (meta.get("scatter_room"), meta.get("seg_index"))
    )
    if fence is not None and fence.get("_pic_compute_done_emitted", False):
        req._pic_compute_done_emitted = True
    scheduler.tree_cache.finish(req.cache_request_handle, CacheRequestOutcome.ABORT)
    if owner is not None and not getattr(owner, "_pic_home_takeover_done", False):
        owner.__dict__.setdefault("_pic_home_taken_sources", []).append(req)
    else:
        emit_pic_compute_done_once(scheduler, req)
    req.finished_reason = FINISH_LENGTH(length=0)
    scheduler.output_streamer.stream_output([req], req.return_logprob)



def _home_takeover_max(scheduler, values):
    """Agree time-sensitive admission and takeover on both attention groups."""
    import torch.distributed as dist

    if not dist.is_initialized():
        return values
    votes = torch.tensor(values, dtype=torch.int32, device="cpu")
    for name in ("attn_tp_cpu_group", "attn_cp_cpu_group"):
        group = getattr(scheduler, name, None)
        if group is not None and dist.get_world_size(group) > 1:
            dist.all_reduce(votes, op=dist.ReduceOp.MAX, group=group)
    return votes.tolist()


def _home_takeover_deadline(scheduler, meta):
    issued = meta.get("home_takeover_issued_unix_ms")
    if type(issued) is int and issued > 0:
        return issued + scheduler.server_args.pic_scatter_timeout_s * 1000
    return None


def take_over_late_home_scatter(scheduler, req):
    """Fence a late RPC before cache matching or execution allocation."""
    meta = getattr(req, "pic_scatter_meta", None) or {}
    deadline = _home_takeover_deadline(scheduler, meta)
    if not meta.get("is_local") or deadline is None:
        return False
    expired = _home_takeover_max(scheduler, [int(time.time() * 1000 >= deadline)])[0]
    key = (meta.get("scatter_room"), meta.get("seg_index"))
    fence = scheduler.__dict__.get("_pic_home_takeover_fences", {}).get(key)
    if fence is not None and fence["owner"] is not None:
        _finish_taken_home_scatter(scheduler, req, fence["owner"])
        return True
    # A finished fence may already be GC'd on a sibling TP rank; both must
    # take the same no-DMA terminal path after the agreed wire deadline.
    if expired:
        terminalize_pic_scatter_before_dma(scheduler, req, "home scatter wire deadline expired")
        _finish_taken_home_scatter(scheduler, req, None)
        return True
    if fence is not None:
        _finish_taken_home_scatter(scheduler, req, None)
        return True
    return False


def _remote_gate_hashes(req):
    hashes = getattr(req, "_pic_combine_seg_hashes", {})
    early = getattr(req, "_pic_early_pc_keys", ())
    for item in req.pic_combine:
        if not item.get("is_local", False) and (item["room"], item["seg_index"]) not in early:
            yield hashes[item["seg_index"]]


def take_over_home_cold(scheduler, parked_entry):
    """Once remote data lands, move unstarted home work into the combine.

    PIC v1 disables chunking. Submitted whole-segment forwards retain every
    slot and publish through their native result callback; admission waits for
    that callback, rather than duplicating their compute in the combine.
    """
    req = parked_entry["req"]
    local = {(item["room"], item["seg_index"]): item
             for item in req.pic_combine if item.get("is_local", False)}
    if not local:
        return
    dependencies = getattr(req, "_pic_home_native_dependencies", {})
    keys = parked_entry.get("combine_keys")
    if keys is None:
        keys = sorted(_combine_keys(req))
    hashes = getattr(req, "_pic_combine_seg_hashes", {})
    remote_ready = combine_ready(scheduler, req, _remote_gate_hashes(req), ignore_keys=local)
    if not remote_ready or all(hashes.get(k[1]) in scheduler.tree_cache._entries for k in local):
        # A remote veto prevents takeover everywhere. All-local hits vote
        # state zero on every leg. Neither case needs to inspect either queue.
        _home_takeover_max(scheduler, [int(not remote_ready)] + [0] * (2 * len(keys)))
        return
    queued = {}
    present = set()
    for source in getattr(scheduler, "waiting_queue", ()):
        meta = getattr(source, "pic_scatter_meta", None) or {}
        key = (meta.get("scatter_room"), meta.get("seg_index"))
        if key in local:
            present.add(key)
            if _unstarted_home_scatter(source):
                queued[key] = source
    active = {}
    for batch, _ in getattr(scheduler, "result_queue", ()):
        for source in batch.reqs:
            meta = getattr(source, "pic_scatter_meta", None) or {}
            key = (meta.get("scatter_room"), meta.get("seg_index"))
            if key in local:
                active[key] = source
    states = []
    for key in keys:
        if key not in local or hashes.get(key[1]) in scheduler.tree_cache._entries:
            states.append(0)
        elif key in dependencies or key in active:
            states.append(2)
        elif key in queued:
            states.append(1)
        elif (key not in present
              and _home_takeover_deadline(scheduler, local[key]) is not None
              and "seg_token_hash" in local[key]):
            states.append(1)
        else:
            # Legacy RPCs without a wire horizon, and queued requests still
            # owning execution state, retain their gate.
            states.append(0)
    # Fixed preallocation key order; both extrema must agree before any
    # rank changes request/slot ownership. Remote completion is also TP/CP-wide.
    values = _home_takeover_max(
        scheduler, [0] + states + [-x for x in states]
    )
    if values[0]:
        return
    width = len(states)
    states = [hi if hi == -lo else 0 for hi, lo in
              zip(values[1:1+width], values[1+width:])]
    for key, state in zip(keys, states):
        if state == 2:
            req.__dict__.setdefault("_pic_home_native_dependencies", {})[key] = (
                dependencies.get(key) or active[key]
            )
        elif state == 1:
            item = local[key]
            deadline = _home_takeover_deadline(scheduler, item)
            if deadline is not None:
                # Install before gate removal; ingress and takeover run on the
                # same scheduler thread, so no RPC can enter the gap.
                scheduler.__dict__.setdefault("_pic_home_takeover_fences", {})[key] = {
                    "owner": req, "deadline": deadline,
                    "pic_load_meta": item.get("source_load_meta"),
                }
                req.__dict__.setdefault("_pic_home_takeover_keys", []).append(key)
            source = queued.get(key)
            if source is not None:
                scheduler.waiting_queue.remove(source)
                _finish_taken_home_scatter(scheduler, source, req)
                seg_token_hash = source.pic_scatter_meta["seg_token_hash"]
            else:
                seg_token_hash = item["seg_token_hash"]
            span = tuple(req.pic_segments[key[1]])
            req.__dict__.setdefault("_pic_home_fused_spans", {})[span] = seg_token_hash
            # Unstarted sources have no KV, mamba, or publication ownership.
            scheduler.__dict__.get("_pic_local_hold_claims", {}).pop(key, None)
            req.__dict__.setdefault("_pic_home_taken_segments", set()).add(key[1])
            req.pic_combine = [item for item in req.pic_combine
                               if (item["room"], item["seg_index"]) != key]
    parked_entry["hashes"] = combine_gate_hashes(req)


def _finish_pending_cleanup(scheduler, info, *, free_slots):
    """Release destination resources exactly once across retryable failures."""
    if free_slots and not info.get("kv_freed"):
        scheduler.token_to_kv_pool_allocator.free(info["kv_slots"])
        info["kv_freed"] = True
    if free_slots and not info.get("mamba_freed"):
        if info.get("mamba_slot") is not None:
            scheduler.req_to_token_pool.mamba_allocator.free(
                torch.tensor(
                    [info["mamba_slot"]],
                    dtype=torch.int64,
                    device=info["kv_slots"].device,
                )
            )
        info["mamba_freed"] = True
    if not info.get("inflight_removed"):
        scheduler.tree_cache.remove_inflight(info["n_tokens"], 1)
        info["inflight_removed"] = True


def _drop_pending_segment(scheduler, key, info):
    _finish_pending_cleanup(
        scheduler, info, free_slots=not info.get("injected") or info.get("was_present", False)
    )
    scheduler._pic_scatter_pending.pop(key, None)
    room, seg_index = key
    seen = scheduler.__dict__.get("_pic_scatter_seen_notifs", set())
    seen.discard(f"{room}|{seg_index}|kv".encode())
    seen.discard(f"{room}|{seg_index}|mamba".encode())
    scheduler.__dict__.get("_pic_scatter_seg_recomputed", {}).pop(key, None)
    deadlines = scheduler.__dict__.setdefault("_pic_scatter_orphan_deadlines", {})
    deadlines.pop(key, None)
    if key in scheduler.__dict__.get("_pic_scatter_terminal_errors", {}):
        deadlines[key] = time.monotonic() + scheduler.server_args.pic_scatter_timeout_s


def _fallback_terminal_segment(scheduler, entry, key, error, *, quarantine=False):
    """Turn one scatter leg into a normal local PIC miss (LOGICAL drop).

    Physical release requires this shard's terminal ACK. A data deadline or a
    sibling shard's failure only permits local recompute: retain its destination
    in quarantine until all WRITE notifications or its own terminal ACK arrive.
    """
    req = entry["req"]
    # A sibling may already have cached this leg; matching must still agree.
    req.__dict__.setdefault("_pic_recompute_segments", set()).add(key[1])
    if key not in _combine_keys(req):
        return False
    claim = scheduler.__dict__.get("_pic_local_hold_claims", {}).get(key)
    if claim is not None:
        if claim["held"]:
            held_entry = scheduler.tree_cache._entries.get(claim["seg_hash"])
            if held_entry is not None and held_entry.lock_ref > 0:
                release_segment_lock(scheduler.tree_cache, held_entry)
            if claim["seg_hash"] in claim["hold_hashes"]:
                claim["hold_hashes"].remove(claim["seg_hash"])
        scheduler._pic_local_hold_claims.pop(key, None)
    pending = getattr(scheduler, "_pic_scatter_pending", None) or {}
    info = pending.get(key)
    if _attn_tp_gt1(scheduler):
        # Every shard keeps a completion record until collective reclamation.
        quarantine = True
        if info is None:
            scheduler.__dict__.setdefault("_pic_scatter_quarantine", {}).setdefault(
                key, dict(dma_terminal=True, kv_freed=True,
                          mamba_freed=True, inflight_removed=True)
            )
    if info is not None:
        info["aborted"] = True
        info["terminal_error"] = error
        quarantine = quarantine or not info.get("dma_terminal", False)
        if quarantine:
            pending.pop(key, None)
            scheduler.__dict__.setdefault("_pic_scatter_quarantine", {})[key] = info
        else:
            try:
                _drop_pending_segment(scheduler, key, info)
            except Exception as cleanup_error:
                logger.warning(
                    "scatter_xfer: terminal cleanup retry needed for %s: %s",
                    key,
                    cleanup_error,
                )
                pending.pop(key, None)
                scheduler.__dict__.setdefault("_pic_scatter_quarantine", {})[key] = info
    req.pic_combine = [
        item
        for item in req.pic_combine
        if (item["room"], item["seg_index"]) != key
    ]
    scheduler.__dict__.get("_pic_scatter_seg_recomputed", {}).pop(key, None)
    entry["hashes"] = combine_gate_hashes(req)
    logger.warning(
        "scatter_xfer: segment %s will be recomputed on combine (%s): %s",
        key,
        "quarantined dst" if quarantine else "terminal",
        error,
    )
    return True


def handle_scatter_terminal(scheduler, room, seg_index, error, *, dma_terminal=True):
    """Record failure, with a physical ACK only for this destination shard."""
    key = (room, seg_index)
    terminal_errors = scheduler.__dict__.setdefault(
        "_pic_scatter_terminal_errors", {}
    )
    terminal_errors.setdefault(key, error)
    pending = getattr(scheduler, "_pic_scatter_pending", None) or {}
    info = pending.get(key)
    if info is None:
        info = scheduler.__dict__.get("_pic_scatter_quarantine", {}).get(key)
    if info is not None:
        info["aborted"] = True
        info["terminal_error"] = error
        if dma_terminal:
            info["dma_terminal"] = True
    else:
        scheduler.__dict__.setdefault("_pic_scatter_orphan_deadlines", {})[
            key
        ] = time.monotonic() + scheduler.server_args.pic_scatter_timeout_s
    _try_release_combines(scheduler)


def _attn_tp_gt1(scheduler):
    """True when attn-TP is a real multi-rank group → combine release/park must be
    lockstep across ranks. Single source for the gate used by _try_release_combines,
    _pic_drain, and the combine-gating park decision."""
    import torch.distributed as dist

    return (
        dist.is_initialized()
        and getattr(scheduler, "attn_tp_cpu_group", None) is not None
        and dist.get_world_size(scheduler.attn_tp_cpu_group) > 1
    )


def _completed_on_all_ranks(scheduler, completed):
    """Publish transfer state in the same order on every attention TP shard."""
    from sglang.srt.disaggregation.utils import DisaggregationMode
    import torch.distributed as dist

    if (getattr(scheduler, "disaggregation_mode", None) != DisaggregationMode.PREFILL
            or not _attn_tp_gt1(scheduler)):
        return completed
    # Empty polling ticks need no object serialization once all shards agree.
    any_completed = torch.tensor([bool(completed)], dtype=torch.int32, device="cpu")
    dist.all_reduce(any_completed, op=dist.ReduceOp.MAX, group=scheduler.attn_tp_cpu_group)
    if not any_completed.item():
        return {}
    gathered = [None] * dist.get_world_size(scheduler.attn_tp_cpu_group)
    dist.all_gather_object(gathered, completed, group=scheduler.attn_tp_cpu_group)
    common = set.intersection(*(set(items) for items in gathered))
    return {key: all(items[key] for items in gathered) for key in sorted(common)}


def _release_parked_entry(scheduler, parked, entry):
    """Release a ready combine to the prefill bootstrap queue and unpark it.
    Shared by the TP1 (_try_release_combines) and TP>1 (_release_combines_lockstep)
    paths so the release side-effects stay identical."""
    from sglang.srt.disaggregation.utils import DisaggregationMode

    req = entry["req"]
    room = getattr(req, "bootstrap_room", None)
    try:
        assert scheduler.disaggregation_mode == DisaggregationMode.PREFILL
        scheduler._prefetch_kvcache(req)
        scheduler.disagg_prefill_bootstrap_queue.add(
            req, scheduler.model_config.num_key_value_heads
        )
        req.time_stats.set_prefill_bootstrap_queue_entry_time()
        logger.info("PIC combine RELEASED to bootstrap queue: rid=%s", req.rid)
        log_pic_perf("combine_released", room, rid=req.rid, nseg=len(entry["hashes"]))
    except Exception as e:
        logger.error("PIC combine release FAILED: rid=%s err=%r", req.rid, e)
        raise
    parked.remove(entry)


def _agree_dispositions(ready_all, abort_any, kfail_any):
    """Map cross-rank-reduced per-entry flags to identical dispositions.

    Priority mirrors _try_release_combines: fallback > abort(+timeout) > release.
    Inputs are already reduced (MIN ready / MAX abort / MAX per-key fail) so the
    output is identical on every rank by construction."""
    out = []
    for ready, abort, kfail in zip(ready_all, abort_any, kfail_any):
        fail_idx = [i for i, f in enumerate(kfail) if f]
        if fail_idx:
            out.append({"action": "fallback", "fail_idx": fail_idx})
        elif abort:
            out.append({"action": "abort", "fail_idx": []})
        elif ready:
            out.append({"action": "release", "fail_idx": []})
        else:
            out.append({"action": "wait", "fail_idx": []})
    return out


def _try_release_combines(scheduler, *, periodic=False):
    """Release ready combines; safely terminate timed-out/aborted ones."""
    parked = getattr(scheduler, "_pic_combine_parked", None)
    if not parked:
        return
    if _attn_tp_gt1(scheduler):
        # attn-TP>1: parked removal must be lockstep across ranks.
        # Per-rank callers only update local state before reaching here; the
        # every-tick _release_combines_lockstep owns release/abort/fallback so
        # every rank mutates _pic_combine_parked / the bootstrap queue in
        # lockstep. The TP1 path below is unchanged.
        return
    if periodic:
        now = time.monotonic()
        if now < getattr(scheduler, "_pic_combine_next_check", 0.0):
            return
        scheduler._pic_combine_next_check = now + 0.1
    cp = getattr(scheduler, "attn_cp_cpu_group", None)
    # Every CP rank must participate in the takeover vote.
    single_rank = not (
        cp is not None and torch.distributed.is_initialized()
        and torch.distributed.get_world_size(cp) > 1
    )
    terminal_errors = scheduler.__dict__.get("_pic_scatter_terminal_errors", {})
    manager = _get_manager(scheduler)
    for entry in list(parked):
        req = entry["req"]
        failed = terminal_errors and next(
            (
                (key, terminal_errors[key])
                for key in _combine_keys(req)
                if key in terminal_errors
            ),
            None,
        )
        if failed:
            failed_key, error = failed
            if not _fallback_terminal_segment(scheduler, entry, failed_key, error):
                continue
            terminal_errors.pop(failed_key, None)
            scheduler.__dict__.get("_pic_scatter_orphan_deadlines", {}).pop(
                failed_key, None
            )

        # Barrier-less scatter safety: past the data deadline (default 300s),
        # turn every still-missing gated leg into a local recompute instead of
        # riding to the 600s hard abort. A leg is "missing" if its gated seg_hash
        # has not landed in the tree cache OR its (room, seg_index) is still
        # pending a WRITE. Its dst slot is QUARANTINED (not freed) because the
        # WRITE may still be in flight — see _fallback_terminal_segment. It is
        # idempotent (a leg already removed from pic_combine is skipped), so
        # re-entry per tick is exact-once.
        if time.monotonic() > entry.get("data_deadline", float("inf")) and not combine_ready(
            scheduler, req, entry["hashes"]
        ):
            pending = getattr(scheduler, "_pic_scatter_pending", None) or {}
            seg_hashes = getattr(req, "_pic_combine_seg_hashes", {})
            for item in list(req.pic_combine):  # snapshot: _fallback mutates it
                key = (item["room"], item["seg_index"])
                seg_hash = seg_hashes.get(item["seg_index"])
                if seg_hash not in scheduler.tree_cache._entries or key in pending:
                    _fallback_terminal_segment(
                        scheduler,
                        entry,
                        key,
                        "scatter data deadline: local recompute",
                        quarantine=True,
                    )

        # A destination still owned by this request vetoes both takeover and
        # release, even when another request has published the same hash.
        # The allocation list only shrinks. Always recheck the full gate once
        # the last WRITE leaves pending, including after terminal fallback.
        writes = entry.get("write_keys") if single_rank else None
        if writes:
            pending = scheduler._pic_scatter_pending
            while writes and writes[-1] not in pending:
                writes.pop()
        if not writes and (not single_rank or all(
            h in scheduler.tree_cache._entries for h in _remote_gate_hashes(req)
        )):
            take_over_home_cold(scheduler, entry)
        room = getattr(req, "bootstrap_room", None)
        if room is not None and manager.is_room_aborted(room):
            from sglang.srt.managers.io_struct import AbortReq

            _abort_parked_entry(
                scheduler,
                parked,
                entry,
                AbortReq(rid=req.rid, abort_message="PIC combine aborted by decode"),
            )
        elif time.monotonic() > entry["deadline"]:
            from sglang.srt.managers.io_struct import AbortReq

            logger.warning(
                "scatter_xfer: combine req %s timed out waiting for segments", req.rid
            )
            _abort_parked_entry(
                scheduler,
                parked,
                entry,
                AbortReq(
                    rid=req.rid,
                    abort_message="PIC scatter timed out waiting for segments",
                ),
            )
        elif not writes and combine_ready(scheduler, req, entry["hashes"]):
            _release_parked_entry(scheduler, parked, entry)


def _release_combines_lockstep(scheduler, rooms):
    """Apply a shared disposition to rooms already agreed by the drain tick."""
    import torch
    import torch.distributed as dist

    if not rooms:
        return ()
    parked = getattr(scheduler, "_pic_combine_parked", None) or []
    by_room = {entry["req"].bootstrap_room: entry for entry in parked}
    entries = [by_room[r] for r in rooms]
    manager = _get_manager(scheduler)
    terminal_errors = scheduler.__dict__.get("_pic_scatter_terminal_errors", {})

    # Local flags in a deterministic per-entry / per-key order. The key width is
    # taken from the rank-invariant snapshot captured before prealloc (req.pic_combine
    # is mutated per-rank), so every rank's reduce tensors have identical length.
    ready = []
    max_vec = []  # flattened [abort_i, *kfail_i] per entry, MAX-reduced
    keys_per_entry = []
    kwidths = []
    for entry in entries:
        take_over_home_cold(scheduler, entry)
        req = entry["req"]
        # combine_keys is the rank-invariant snapshot; combine gating always sets
        # it when attn-TP>1 (the only path that reaches here).
        keys = entry["combine_keys"]
        keys_per_entry.append(keys)
        kwidths.append(len(keys))
        room = getattr(req, "bootstrap_room", None)
        ready.append(1 if combine_ready(scheduler, req, entry["hashes"]) else 0)
        aborted = (room is not None and manager.is_room_aborted(room)) or (
            time.monotonic() > entry["deadline"]
        )
        max_vec.append(1 if aborted else 0)
        # A missing shard requires the same leg to be recomputed on every rank.
        missing = set()
        if time.monotonic() > entry.get("data_deadline", float("inf")):
            pending = getattr(scheduler, "_pic_scatter_pending", None) or {}
            seg_hashes = getattr(req, "_pic_combine_seg_hashes", {})
            missing = {
                k for k in _combine_keys(req)
                if k in pending or seg_hashes.get(k[1]) not in scheduler.tree_cache._entries
            }
        removed = set(keys) - set(_combine_keys(req))
        recompute = (set(getattr(req, "_pic_recompute_segments", ()))
                     | set(getattr(req, "_pic_home_taken_segments", ())))
        max_vec.extend(int(k in terminal_errors or k in missing
                          or (k in removed and k[1] not in recompute)) for k in keys)

    # MAX(not-ready, abort, failures) combines both votes in one reduction.
    votes = torch.tensor([1 - value for value in ready] + max_vec,
                         dtype=torch.int32, device="cpu")
    dist.all_reduce(votes, op=dist.ReduceOp.MAX, group=scheduler.attn_tp_cpu_group)
    dist.all_reduce(votes, op=dist.ReduceOp.MAX, group=scheduler.attn_cp_cpu_group)
    values = votes.tolist()
    ready = [1 - value for value in values[:len(entries)]]
    max_vec = values[len(entries):]

    # Unflatten max_vec → abort_any / kfail_any.
    abort_any, kfail_any, off = [], [], 0
    for w in kwidths:
        abort_any.append(max_vec[off])
        off += 1
        kfail_any.append(max_vec[off : off + w])
        off += w

    dispositions = _agree_dispositions(ready, abort_any, kfail_any)

    for entry, keys, disp in zip(entries, keys_per_entry, dispositions):
        if entry not in parked:
            continue
        req = entry["req"]
        action = disp["action"]
        if action == "fallback":
            for idx in disp["fail_idx"]:
                key = keys[idx]
                # Local dst cleanup is a no-op on ranks that never allocated this
                # key. req.pic_combine may end up per-rank here (a rank whose
                # cleanup raised keeps the leg), but the reduce width is keyed off
                # the fixed entry["combine_keys"] snapshot, so that divergence can
                # no longer mismatch the collective — it only affects which seg
                # each rank recomputes locally (inherently per-rank in PIC).
                _fallback_terminal_segment(
                    scheduler, entry, key,
                    terminal_errors.get(key, "scatter leg unavailable on a rank: local recompute"),
                )
                terminal_errors.pop(key, None)
                scheduler.__dict__.get("_pic_scatter_orphan_deadlines", {}).pop(
                    key, None
                )
        elif action == "abort":
            from sglang.srt.managers.io_struct import AbortReq

            room = getattr(req, "bootstrap_room", None)
            msg = (
                "PIC combine aborted by decode"
                if room is not None and manager.is_room_aborted(room)
                else "PIC scatter timed out waiting for segments"
            )
            logger.warning(
                "scatter_xfer: combine req %s terminated (lockstep): %s",
                req.rid,
                msg,
            )
            _abort_parked_entry(
                scheduler, parked, entry, AbortReq(rid=req.rid, abort_message=msg)
            )
        elif action == "release":
            _release_parked_entry(scheduler, parked, entry)
        # "wait": leave parked for the next tick.
    return [room for room, disp in zip(rooms, dispositions) if disp["action"] == "wait"]


def drain_transfers(scheduler):
    """Poll source completions and destination notifications in one TP vote. Inject
    any segment whose kv+mamba WRITEs have both landed into PICache. token_ids
    and seg_hash come from the pending stash (combine self-computed them; the
    worker sends nothing back). Non-blocking: process whatever notifs arrived,
    leave not-yet-complete segments pending for the next tick. Per-seg failure
    retries local cleanup; TP cache-commit failures stop divergent execution."""
    from sglang.srt.disaggregation.utils import DisaggregationMode

    _expire_scatter_state(scheduler)
    writes = _poll_writes(scheduler)
    pending = getattr(scheduler, "_pic_scatter_pending", None) or {}
    quarantine = scheduler.__dict__.get("_pic_scatter_quarantine", None)
    # Poll notifs even with only quarantined slots outstanding: a landed WRITE
    # lets us reclaim them (bounds VRAM so the mamba pool can't starve).
    lockstep = (getattr(scheduler, "disaggregation_mode", None) == DisaggregationMode.PREFILL
                and _attn_tp_gt1(scheduler))
    if not pending and not quarantine and not writes and not lockstep:
        if getattr(scheduler, "_pic_combine_parked", None):
            _try_release_combines(scheduler, periodic=True)
        return
    tc = scheduler.tree_cache
    # Task3 minor #2: agent lookup + notif poll must not bubble into the event
    # loop (a dead nixl agent would crash the scheduler); warn + retry next tick.
    seen = scheduler.__dict__.setdefault("_pic_scatter_seen_notifs", set())
    try:
        agent = _get_manager(scheduler).agent
        flags = scheduler.__dict__.setdefault("_pic_scatter_seg_recomputed", {})
        for _peer, messages in agent.get_new_notifs().items():
            for m in messages:
                parts = m.split(b"|")
                # remote mamba notif carries hit/miss: {room}|{seg}|mamba|r{0,1}
                # v0.5.14 maybe_send_extra appends a per-component suffix
                # ("_{i}") to the notif, so parts[3] is "r0_0"/"r1_0" not "r0"/
                # "r1" — match the r1 prefix, not the whole token. Models with no
                # mamba state piggyback the same flag on the KV notif instead
                # ({room}|{seg}|kv|r{0,1}, no "_{i}" suffix since _fire_write
                # builds it directly) — accept either notif as the flag carrier.
                if (
                    len(parts) == 4
                    and parts[2] in (b"kv", b"mamba")
                    and parts[3][:1] == b"r"
                ):
                    # room is a u64 int on the wire; key as int to match the
                    # pic_combine / pic_scatter_meta lookups (JSON number → int).
                    room_i, seg_i = int(parts[0]), int(parts[1])
                    is_r1 = parts[3][:2] == b"r1"
                    flags[(room_i, seg_i)] = is_r1
                    # PIC combine hit-hash fallback: on a confirmed cross-request
                    # HIT (r0), record the seg_hash so billing can recover it if
                    # this per-(room,seg) flag is polled AFTER the forward gate
                    # already unparked (a concurrent same-home same-seg WRITE from
                    # a different room can inject the seg before our own notif is
                    # drained). Never record on r1 (real recompute miss).
                    if not is_r1:
                        pinfo = pending.get((room_i, seg_i))
                        if pinfo is not None and pinfo.get("seg_hash") is not None:
                            tc.__dict__.setdefault(
                                "_pic_combine_hit_hashes", set()
                            ).add(pinfo["seg_hash"])
                    seen.add(b"|".join(parts[:3]))  # base tag for exact match
                else:
                    seen.add(m)
    except Exception as e:
        logger.warning("scatter_xfer: drain_transfers notif poll failed: %s", e)

    progress = False
    local_ready = {
        (0, *key): not info.get("aborted", False)
        for key, info in pending.items()
        if info.get("dma_terminal") or (
            f"{key[0]}|{key[1]}|kv".encode() in seen
            and (info.get("mamba_slot") is None or f"{key[0]}|{key[1]}|mamba".encode() in seen)
        )
    }
    # Both sets depend on the same notification snapshot; share the TP vote.
    local_ready.update({
        (1, *key): True for key, info in (quarantine or {}).items()
        if (info.get("dma_terminal", False)
            or (f"{key[0]}|{key[1]}|kv".encode() in seen
                and (info.get("mamba_slot") is None
                     or f"{key[0]}|{key[1]}|mamba".encode() in seen)))
    })
    local_ready.update({(2, *key): success for key, success in writes.items()})
    agreed = _completed_on_all_ranks(scheduler, local_ready)
    inflight = getattr(scheduler, "_pic_write_inflight", None) or []
    by_key = {(item["room"], item["seg_index"]): item for item in inflight}
    for key, success in agreed.items():
        if key[0] != 2:
            continue
        item = by_key[key[1:]]
        _reap_inflight(scheduler, inflight, item)
        if success:
            log_pic_perf("write_done", item["room"], seg=item["seg_index"])
        else:
            logger.warning(
                "scatter_xfer: WRITE %s failed after all TP shards became terminal", key[1:]
            )
            _queue_terminal_failure(
                scheduler, item["room"], item["seg_index"],
                item.get("combine_instance_id"),
                item.get("submission_error") or "NIXL WRITE reached ERR",
            )
    agreed = {key: success for key, success in agreed.items() if key[0] != 2}
    completed = {key[1:]: value for key, value in agreed.items() if key[0] == 0}
    reclaimable = {key[1:] for key in agreed if key[0] == 1}
    for (room, seg_index), success in completed.items():
        key = (room, seg_index)
        info = pending[key]
        if not success:
            info["dma_terminal"] = True
            scheduler.__dict__.setdefault("_pic_scatter_terminal_errors", {}).setdefault(
                key, "scatter transfer failed on a TP shard"
            )
        if info.get("dma_terminal"):
            try:
                _drop_pending_segment(scheduler, key, info)
                progress = True
            except Exception as e:
                logger.warning(
                    "scatter_xfer: terminal cleanup retry failed for %s: %s",
                    key,
                    e,
                )
            continue
        want_kv = f"{room}|{seg_index}|kv".encode()
        want_mamba = f"{room}|{seg_index}|mamba".encode()
        need_mamba = info.get("mamba_slot") is not None
        if not (want_kv in seen and (not need_mamba or want_mamba in seen)):
            continue
        if info.get("aborted"):
            try:
                _finish_pending_cleanup(
                    scheduler,
                    info,
                    free_slots=(
                        not info.get("injected") or info.get("was_present", False)
                    ),
                )
            except Exception as e:
                logger.warning(
                    "scatter_xfer: aborted arrival cleanup failed for %s: %s",
                    key,
                    e,
                )
                continue
            scheduler.__dict__.get("_pic_scatter_seg_recomputed", {}).pop(
                key, None
            )
            seen.discard(want_kv)
            seen.discard(want_mamba)
            pending.pop(key, None)
            progress = True
            continue
        try:
            if not info.get("injected"):
                seg_hash = info["seg_hash"]
                token_ids = torch.tensor(info["token_ids"], dtype=torch.int64)
                info["was_present"] = seg_hash in tc._entries
                tc.inject_received_segment(
                    seg_hash, token_ids, info["kv_slots"], info["mamba_slot"]
                )
                info["injected"] = True
            if not info.get("hold_recorded"):
                hold_hashes = info.get("combine_hold_hashes")
                if hold_hashes is not None:
                    hold_hashes.append(info["seg_hash"])
                info["hold_recorded"] = True
            _finish_pending_cleanup(
                scheduler, info, free_slots=info["was_present"]
            )
        except Exception as e:
            logger.warning(
                "scatter_xfer: inject failed for %s: %s", (room, seg_index), e
            )
            continue
        logger.info(
            "PIC inject: room=%s seg=%s hash=%s n_tok=%s dup=%s entries=%s",
            room,
            seg_index,
            info["seg_hash"].hex()[:12],
            len(info["token_ids"]),
            info["was_present"],
            len(tc._entries),
        )
        seen.discard(want_kv)
        seen.discard(want_mamba)
        pending.pop(key, None)
        progress = True

    # Reclaim-on-notif: a quarantined leg whose kv+mamba WRITEs BOTH landed is now
    # safe to free (the WRITE completed into a slot this request still owned). Do
    # NOT inject — the leg was recomputed locally on combine; injecting would
    # double-insert.
    if _reclaim_quarantine(scheduler, lambda key, info: key in reclaimable):
        progress = True
    if lockstep and agreed:
        import torch.distributed as dist

        # The key set is already shared; only the commit-failure bit needs voting.
        failed = torch.tensor([any(
            key[1:] in (pending if key[0] == 0 else (quarantine or {}))
            for key in agreed
        )], dtype=torch.int32, device="cpu")
        dist.all_reduce(failed, op=dist.ReduceOp.MAX, group=scheduler.attn_tp_cpu_group)
        if failed.item():
            raise RuntimeError("PIC transfer cleanup failed on a TP shard; refusing a divergent forward")

    _try_release_combines(scheduler, periodic=not progress)


def _host_mamba_transfer_ptrs(src_ptrs, dst_ptrs, item_lens, layer_count, dst_indices):
    """Interleave packed Mamba fields by layer for contiguous UCX descriptor batches."""
    count = len(src_ptrs)
    original = (src_ptrs, dst_ptrs, item_lens)
    if (layer_count <= 1 or count <= layer_count or count % layer_count
            or len(dst_ptrs) != count or len(item_lens) != count or len(dst_indices) != 1):
        return original

    # Native NIXL elides missing entries. Keep its original order for sparse
    # layouts and for writes whose destinations alias in this particular slot.
    dst_slot = int(dst_indices[0])
    ranges = []
    for src, dst, length in zip(src_ptrs, dst_ptrs, item_lens):
        if not src or not dst or length <= 0:
            return original
        start = dst + length * dst_slot
        ranges.append((start, start + length))
    ranges.sort()
    if any(left[1] > right[0] for left, right in zip(ranges, ranges[1:])):
        return original

    order = [i for layer in range(layer_count) for i in range(layer, count, layer_count)]
    return [src_ptrs[i] for i in order], [dst_ptrs[i] for i in order], [item_lens[i] for i in order]


def _fire_write_host(scheduler, mgr, peer, h, entry, room, seg_index):
    """Send the committed host copy when device slots are absent or still loading.
    The source uses the NIXL-registered DRAM buffers. The destination is remote VRAM.

    Bypasses send_kvcache/maybe_send_extra — those hardcode the DEVICE kv_args src
    ptrs — and calls the lower send primitives directly with the HOST src ptrs. The
    src *indices* come from entry.host_value / entry.mamba_host_value; NO device
    field (full_kv_slots / mamba_state_slot) is read here (inv-4)."""
    host_kv = entry.host_value
    n_tokens = int(host_kv.numel())
    log_pic_perf("push_start", room, seg=seg_index, ntok=n_tokens)
    src_kv = np.asarray(
        host_kv.detach().numpy(), dtype=np.int32
    )
    # host_kv_data_ptrs (per-layer host base ptrs, P1.3) != kv_args.kv_data_ptrs,
    # so _send_kvcache_generic falls through to the non-prepped DRAM-src path.
    # True hit/miss for this seg normally rides the mamba notif (below) so the
    # combine side can bill cached_tokens (default miss if retire didn't record
    # it). pop: single use. Models with no mamba state never send a mamba notif
    # (nothing to piggyback on) — carry the flag on the KV notif instead so
    # combine-side billing still sees a real r0/r1 flag rather than defaulting
    # every scattered segment to "miss".
    has_mamba = entry.mamba_host_value is not None
    recomputed = scheduler.__dict__.get("_pic_push_recomputed", {}).pop(
        (room, seg_index), True
    )
    notif_kv = h.notif_kv
    if not has_mamba:
        notif_kv = notif_kv + ("|r1" if recomputed else "|r0")
    mgr._send_kvcache_generic(
        peer_name=peer,
        src_data_ptrs=mgr.kv_args.host_kv_data_ptrs,
        dst_data_ptrs=h.dst_kv_ptrs,
        item_lens=mgr.kv_args.kv_item_lens,
        prefill_data_indices=src_kv,
        dst_data_indices=np.asarray(h.dst_kv_indices, dtype=np.int32),
        dst_gpu_id=h.dst_gpu_id,
        notif=notif_kv,
        src_mem_kind="DRAM",
        # page_first host slots step item_len*layer_num, not item_len (P1.5).
        src_slot_stride_mult=mgr.kv_args.host_kv_slot_mult,
    )
    if not has_mamba:
        return
    mamba_notif = h.notif_mamba + ("|r1" if recomputed else "|r0")
    # Mirror maybe_send_extra's single-MAMBA-component dispatch, but with the host
    # DRAM src ptrs (kv_args.host_state_data_ptrs, flat, aligned to the device mamba
    # component's ptr list — P1.4). decode_tp==attn_tp so this is always the
    # non-slice _send_mamba_state; comp_notif = f"{mamba_notif}_{i}" exactly as
    # maybe_send_extra builds it, so the combine side matches the same notif.
    state_types = getattr(mgr.kv_args, "state_types", []) or []
    src_state_item_lens = mgr.kv_args.state_item_lens or []
    for i, st in enumerate(state_types):
        if st != StateType.MAMBA:
            continue
        src_ptrs = mgr.kv_args.host_state_data_ptrs
        dst_ptrs = h.dst_state_data_ptrs
        lengths = src_state_item_lens[i] if i < len(src_state_item_lens) else []
        dst_indices = [int(x) for x in h.dst_state_indices]
        if getattr(mgr, "pp_size", None) == 1:
            src_ptrs, dst_ptrs, lengths = _host_mamba_transfer_ptrs(
                src_ptrs, dst_ptrs, lengths, mgr.kv_args.host_state_slot_mult, dst_indices
            )
        mgr._send_mamba_state(
            peer,
            [int(entry.mamba_host_value)],
            src_ptrs,
            lengths,
            dst_ptrs,
            dst_indices,
            h.dst_gpu_id,
            f"{mamba_notif}_{i}",
            src_mem_kind="DRAM",
            # page_first mamba slots step num_mamba_layers*item_len (P1.5).
            src_slot_stride_mult=mgr.kv_args.host_state_slot_mult,
        )


def _remote_agent(scheduler, mgr, metadata):
    """Reuse a registration only for the exact local manager and remote agent."""
    if scheduler.__dict__.get("_pic_remote_agent_mgr") is not mgr:
        scheduler._pic_remote_agent_mgr = mgr
        scheduler._pic_remote_agent_cache = {}
    peer_cache = scheduler._pic_remote_agent_cache
    peer = peer_cache.get(metadata)
    if peer is None:
        peer = mgr.agent.add_remote_agent(base64.b64decode(metadata))
        peer_cache[metadata] = peer
    return peer


def _prepare_guard_read(mgr, peer, gpu, guards, lengths, slot):
    agent, width = mgr.agent, PEER_GUARD_BYTES
    # Require each guard at a registration's end. A shifted pointer into
    # regular KV either lacks the necessary prefix or still has a suffix.
    if any(p <= n for p, n in zip(guards, lengths)):
        return
    spans = [(p - n, n + width, gpu) for p, n in zip(guards, lengths)]
    if not agent.check_remote_metadata(peer, agent.get_xfer_descs(spans, "VRAM")):
        return
    if any(agent.check_remote_metadata(peer, agent.get_xfer_descs([(p, width + 1, gpu)], "VRAM"))
           for p in guards):
        return

    dst = mgr._pic_guard_scratch[0][slot].data_ptr()
    local = [(dst + i * width, width, int(mgr.kv_args.gpu_id)) for i in range(len(guards))]
    remote = [(p, width, gpu) for p in guards]
    return agent.initialize_xfer("READ", agent.get_xfer_descs(local, "VRAM"),
                                 agent.get_xfer_descs(remote, "VRAM"), peer, b"")


def _read_peer_guards(scheduler, mgr, peer, request):
    guards = getattr(request, "probe_guards", ())
    if not guards or not getattr(mgr, "_pic_guard_slots", None):
        return
    lengths = mgr.kv_args.kv_data_lens
    if len(guards) != len(lengths) or not mgr._pic_guard_ready.query():
        return
    slot = mgr._pic_guard_slots[-1]
    handle = _prepare_guard_read(mgr, peer, request.dst_gpu_id, guards, lengths, slot)
    if not handle:
        return
    # Retain the handle and private destination even if posting raises after DMA.
    scheduler.__dict__.setdefault("_pic_peer_reads", []).append(
        (mgr, handle, slot, request.agent_meta_b64, peer)
    )
    mgr._pic_guard_slots.pop()
    mgr.agent.transfer(handle)
    return guards


def bootstrap_peer(scheduler, request, rank):
    """Internal startup handshake. A missing registration still loads on first WRITE."""
    try:
        mgr = _get_manager(scheduler)
        if not request.agent_meta_b64:
            metadata, dest = _get_dst_meta(scheduler)
            views = getattr(mgr, "_pic_guard_views", ())
            guards = ([v.data_ptr() + v.nbytes for v in views]
                      if views and views[0]._pic_guard_ready.query() else [])
            _dispatch_envelope(scheduler, -1, [dict(home_tp_rank=rank, agent_meta_b64=metadata,
                                                    guards=guards, dst_gpu_id=dest["dst_gpu_id"])])
            return
        if (getattr(scheduler, "_pic_remote_agent_mgr", None) is mgr
                and request.agent_meta_b64 in scheduler._pic_remote_agent_cache):
            return  # A real WRITE has already loaded this peer.
        peer = _remote_agent(scheduler, mgr, request.agent_meta_b64)
        try:
            mgr.agent.make_connection(peer)
        except Exception:
            scheduler._pic_remote_agent_cache.pop(request.agent_meta_b64, None)
            raise
        # Pass only tails verified against this exact registration by the
        # Python agent. The native agent imports the same metadata.
        guards = _read_peer_guards(scheduler, mgr, peer, request)
        native = getattr(scheduler, "_pic_hit_progress", None)
        if native is not None and native.manager is mgr and native.handle:
            native.prime_peer(request.agent_meta_b64, request.dst_gpu_id, guards or ())
        logger.info("PIC NIXL peer registered on rank %d", rank)
    except Exception as exc:
        logger.warning("PIC NIXL peer setup deferred to first WRITE (%s)", type(exc).__name__)


def _fire_write(scheduler, h, entry, room, seg_index, handles, *, from_host):
    """Fire (non-blocking) an RDMA WRITE of one segment's KV+mamba state to the
    combine dst described by handle `h`, reusing the NixlKVManager send
    primitives. Capture each handle before submission so the caller can pin
    the source until drain_transfers observes all posted DMA as terminal."""
    mgr = _get_manager(scheduler)
    log_pic_perf("fire_enter", room, seg=seg_index)
    peer = _remote_agent(scheduler, mgr, h.agent_meta_b64)

    capture = mgr._worker_handles
    missing = object()
    previous = getattr(capture, "value", missing)
    capture.value = handles
    try:
        if from_host:
            _fire_write_host(scheduler, mgr, peer, h, entry, room, seg_index)
        else:
            n_tokens = len(entry.full_kv_slots)
            log_pic_perf("push_start", room, seg=seg_index, ntok=n_tokens)
            # Slot vectors are immutable; remapping replaces the tensor.
            src_kv = getattr(entry.full_kv_slots, "_pic_xfer_indices", None)
            if src_kv is None:
                indices_cpu = getattr(entry.full_kv_slots, "_pic_xfer_indices_cpu", None)
                if indices_cpu is None:
                    indices_cpu = entry.full_kv_slots.detach().cpu()
                # Publication follows copy_done; convert only after the host copy.
                src_kv = np.asarray(indices_cpu.numpy(), dtype=np.int32)
                entry.full_kv_slots._pic_xfer_indices = src_kv
                if hasattr(entry.full_kv_slots, "_pic_xfer_indices_cpu"):
                    del entry.full_kv_slots._pic_xfer_indices_cpu
            # true hit/miss for this seg normally rides the mamba notif so the combine
            # side can bill cached_tokens (default miss if retire didn't record it).
            # pop: single use. Models with no mamba state never send a mamba notif
            # (nothing to piggyback on) — carry the flag on the KV notif instead so
            # combine-side billing still sees a real r0/r1 flag rather than defaulting
            # every scattered segment to "miss".
            has_mamba = entry.mamba_state_slot is not None
            recomputed = scheduler.__dict__.get("_pic_push_recomputed", {}).pop(
                (room, seg_index), True
            )
            notif_kv = h.notif_kv
            if not has_mamba:
                notif_kv = notif_kv + ("|r1" if recomputed else "|r0")
            progress = getattr(scheduler, "_pic_hit_progress", None)
            if (recomputed and not has_mamba and progress is not None
                    # No post-forward snapshot copy may still be touching the source.
                    and progress.cache.algorithm.settings.position_correction
                    and progress.manager is mgr and src_kv.dtype == np.int32
                    and src_kv.ndim == 1 and src_kv.flags.c_contiguous
                    and progress.post_kv(entry, src_kv, h, handles)):
                return
            mgr.send_kvcache(
                peer,
                src_kv,
                h.dst_kv_ptrs,
                np.asarray(h.dst_kv_indices, dtype=np.int32),
                h.dst_gpu_id,
                notif_kv,
            )
            if has_mamba:
                mamba_notif = h.notif_mamba + ("|r1" if recomputed else "|r0")
                # v0.5.14 restructured maybe_send_extra to per-state-component nesting:
                # every state arg is List[List[int]] indexed by kv_args.state_types, and
                # maybe_send_extra does prefill_state_indices[i] then len(...). This model
                # has exactly one state component (StateType.MAMBA), so wrap each flat
                # handle list in a single-element outer list. Without this the inner value
                # is an int and len() raises -> the WRITE never fires (combine deadlocks).
                _dims = h.dst_state_dim_per_tensor
                mgr.maybe_send_extra(
                    peer,
                    [[int(entry.mamba_state_slot)]],
                    [h.dst_state_data_ptrs],
                    [[int(x) for x in h.dst_state_indices]],
                    h.dst_gpu_id,
                    mamba_notif,
                    decode_tp_size=mgr.attn_tp_size,
                    dst_state_item_lens=[h.dst_state_item_lens],
                    dst_state_dim_per_tensor=[_dims if _dims is not None else []],
                )
    except Exception:
        scheduler._pic_remote_agent_cache.pop(h.agent_meta_b64, None)
        raise
    finally:
        if previous is missing:
            del capture.value
        else:
            capture.value = previous


def _queue_terminal_failure(
    scheduler, room, seg_index, combine_instance_id, error
):
    """Send one idempotent terminal frame back over the Dynamo RPC bridge."""
    if combine_instance_id is None:
        logger.error(
            "scatter_xfer: cannot route terminal for %s without combine_instance_id",
            (room, seg_index),
        )
        return
    key = (room, seg_index)
    now = time.monotonic()
    sent = scheduler.__dict__.setdefault("_pic_scatter_terminal_sent", {})
    if sent.get(key, 0.0) > now:
        return
    _dispatch_envelope(
        scheduler,
        combine_instance_id,
        [
            {
                "room": room,
                "seg_index": seg_index,
                "combine_instance_id": combine_instance_id,
                "terminal_error": str(error)[:512],
                "home_tp_rank": get_parallel().attn_tp_rank,
            }
        ],
    )
    sent[key] = now + scheduler.server_args.pic_scatter_timeout_s


def _terminal_without_dma(
    scheduler, room, seg_index, combine_instance_id, error, *, held_hash=None
):
    """Tombstone late handles before proving that no DMA can start."""
    key = (room, seg_index)
    remember_handle_key(scheduler, key)
    getattr(scheduler, "_pic_scatter_handles", {}).pop(key, None)
    scheduler.__dict__.get("_pic_push_recomputed", {}).pop(key, None)
    if _attn_tp_gt1(scheduler):
        inflight = scheduler.__dict__.setdefault("_pic_write_inflight", [])
        if not any((item["room"], item["seg_index"]) == key for item in inflight):
            inflight.append(dict(room=room, seg_index=seg_index, handles=[],
                                 seg_hash=held_hash, submission_error=error,
                                 combine_instance_id=combine_instance_id))
    elif held_hash is not None:
        entry = scheduler.tree_cache._entries.get(held_hash)
        if entry is not None:
            release_segment_lock(scheduler.tree_cache, entry)
    _queue_terminal_failure(
        scheduler, room, seg_index, combine_instance_id, error
    )


def terminalize_pic_scatter_before_dma(scheduler, req, reason):
    """Terminalize a scatter request at a caller-proven pre-forward exit.

    Callers are limited to scheduler admission/waiting-queue exits, where the
    request has not entered a forward or started DMA. The request marker makes
    repeated abort/timeout handling exact-once; the wire-level terminal sender
    provides a second idempotency guard for the segment key.
    """
    emit_pic_compute_done_once(scheduler, req)
    meta = getattr(req, "pic_scatter_meta", None)
    if not meta or getattr(req, "_pic_scatter_pre_dma_terminalized", False):
        return False
    try:
        room = meta["scatter_room"]
        seg_index = meta["seg_index"]
        combine_instance_id = meta["combine_instance_id"]
    except (KeyError, TypeError):
        logger.error(
            "scatter_xfer: cannot terminalize pre-DMA request %s; "
            "incomplete scatter metadata",
            getattr(req, "rid", ""),
        )
        return False

    _terminal_without_dma(
        scheduler,
        room,
        seg_index,
        combine_instance_id,
        reason,
    )
    req._pic_scatter_pre_dma_terminalized = True
    return True


def _start_write(
    scheduler,
    h,
    entry,
    room,
    seg_index,
    seg_hash,
    combine_instance_id=None,
):
    """Pin the source until every submitted NIXL handle is terminal."""
    expected = getattr(h, "segment_cache_key", None)
    if expected != seg_hash.hex():
        _terminal_without_dma(scheduler, room, seg_index, combine_instance_id,
                              "missing or incompatible segment compilation recipe")
        return
    acquire_segment_lock(scheduler.tree_cache, entry)
    # A load ACK may land before the outbound WRITE completes. Pin its actual
    # source independently through completion.
    host_xfer_sentinel = None
    tc = scheduler.tree_cache
    load_ack = getattr(entry.full_kv_slots, "_pic_load_ack", None)
    from_host = _entry_tier(entry) == "host" or (
        load_ack is not None and load_ack in tc._pic_pending
    )
    if from_host and hasattr(tc, "pic_mark_host_xfer"):
        host_xfer_sentinel = tc.pic_mark_host_xfer(entry)
    handles = []
    submission_error = None
    skip = getattr(h, "skip_transfer", False)
    try:
        if skip:
            scheduler.__dict__.get("_pic_push_recomputed", {}).pop((room, seg_index), None)
        else:
            _fire_write(scheduler, h, entry, room, seg_index, handles, from_host=from_host)
    except Exception as e:
        submission_error = str(e)
        logger.exception(
            "scatter_xfer: WRITE submission failed for %s; tracking %s handles",
            (room, seg_index),
            len(handles),
        )
    if not handles and not _attn_tp_gt1(scheduler):
        release_segment_lock(scheduler.tree_cache, entry)
        if host_xfer_sentinel is not None:
            tc.pic_clear_host_xfer(host_xfer_sentinel)
        if not skip:
            _queue_terminal_failure(
                scheduler, room, seg_index, combine_instance_id,
                submission_error or "no NIXL transfer handle was submitted",
            )
        return
    if not handles and not skip and submission_error is None:
        submission_error = "no NIXL transfer handle was submitted"
    if not hasattr(scheduler, "_pic_write_inflight"):
        scheduler._pic_write_inflight = []
    # ponytail: unbounded in-flight list — bounded by segments-per-worker (small).
    # Add a cap here if a single request ever fans out to very many segments.
    scheduler._pic_write_inflight.append(
        {
            "handles": handles,
            "seg_hash": seg_hash,
            "room": room,
            "seg_index": seg_index,
            "submission_error": submission_error,
            "combine_instance_id": combine_instance_id,
            # non-None only for a host-src WRITE -> lets _reap_inflight tell a
            # host_xfer from a device write and clear the right pin on completion.
            "host_xfer_sentinel": host_xfer_sentinel,
        }
    )


def _reap_inflight(scheduler, inflight, item):
    """Release the source entry's in-flight WRITE hold and drop the item."""
    ent = scheduler.tree_cache._entries.get(item["seg_hash"])
    if ent is not None and ent.lock_ref > 0:
        release_segment_lock(scheduler.tree_cache, ent)
    # host-src WRITE: clear the host_xfer pin so the segment is host-evictable
    # again (the ack point for a host-tier transfer; device writes have None).
    sentinel = item.get("host_xfer_sentinel")
    if sentinel is not None:
        scheduler.tree_cache.pic_clear_host_xfer(sentinel)
    inflight.remove(item)


def _poll_writes(scheduler):
    """Collect terminal source WRITEs without releasing their pins."""
    reads = scheduler.__dict__.get("_pic_peer_reads")
    if reads:
        for item in tuple(reads):
            mgr, handle, slot, metadata, peer = item
            try:
                state = mgr.agent.check_xfer_state(handle)
                if state not in ("DONE", "ERR"):
                    continue
                mgr.agent.release_xfer_handle(handle)
                mgr._pic_guard_slots.append(slot)
            except Exception:
                # Unknown DMA state: quarantine the slot through teardown.
                scheduler.__dict__.setdefault("_pic_peer_read_errors", []).append(item)
                state = "ERR"
            if (state == "ERR" and getattr(scheduler, "_pic_remote_agent_mgr", None) is mgr
                    and scheduler._pic_remote_agent_cache.get(metadata) is peer):
                del scheduler._pic_remote_agent_cache[metadata]
            reads.remove(item)
    inflight = getattr(scheduler, "_pic_write_inflight", None) or []
    completed = {}
    for item in inflight:
        try:
            agent = _get_manager(scheduler).agent
            from nebula.integrations.sglang.transfer.hit_progress import _SchedulerWrite
            states = [h.poll() if isinstance(h, _SchedulerWrite) else agent.check_xfer_state(h)
                      for h in item["handles"]]
        except Exception as e:
            logger.warning(
                "scatter_xfer: check_xfer_state failed for %s: %s",
                (item["room"], item["seg_index"]), e,
            )
            continue
        if not all(state in ("DONE", "ERR") for state in states):
            continue
        failed = item.get("submission_error") is not None or any(
            state == "ERR" for state in states
        )
        completed[(item["room"], item["seg_index"])] = not failed
    return completed


def maybe_push_after_prefill(req, scheduler, *, seg_hash=None):
    """After a scatter sub-request finishes prefill, push its segment to the
    combine worker. Non-blocking: if the combine's dst handle has already been
    POSTed (stashed in scheduler._pic_scatter_handles) WRITE now; otherwise
    register the segment in scheduler._pic_push_pending for try_push_pending to
    retry on later ticks (once the handle arrives via recv). We never poll here —
    the scheduler thread must stay free to recv the handle. On any failure: log +
    return (never crash the scheduler)."""
    meta = getattr(req, "pic_scatter_meta", None)
    if not meta:
        return
    room = None
    seg_index = None
    combine_instance_id = None
    write_started = False
    try:
        room = meta["scatter_room"]
        seg_index = meta["seg_index"]
        combine_instance_id = meta.get("combine_instance_id")
        if seg_hash is None:
            seg_hash = scheduler.tree_cache.segment_key(req, (0, len(req.origin_input_ids)))
        key = (room, seg_index)

        if meta.get("is_local"):
            ent = scheduler.tree_cache._entries.get(seg_hash)
            claims = scheduler.__dict__.get("_pic_local_hold_claims", {})
            claim = claims.get(key)
            if claim is not None:
                if claim["held"]:
                    claims.pop(key, None)
                elif ent is not None:
                    acquire_segment_lock(scheduler.tree_cache, ent)
                    claim["held"] = True
                    claim["hold_hashes"].append(claim["seg_hash"])
                    claims.pop(key, None)
            _try_release_combines(scheduler)
            return

        h = getattr(scheduler, "_pic_scatter_handles", {}).get(key)
        if h is not None:
            # handle already here → fire WRITE (non-blocking) + pin source entry
            # so seg i+1 can compute while this WRITE drains on later ticks.
            entry = scheduler.tree_cache._entries[seg_hash]
            scheduler._pic_scatter_handles.pop(key, None)
            scheduler.__dict__.get("_pic_scatter_orphan_deadlines", {}).pop(
                key, None
            )
            write_started = True
            _start_write(
                scheduler,
                h,
                entry,
                room,
                seg_index,
                seg_hash,
                getattr(h, "combine_instance_id", combine_instance_id),
            )
            return

        # handle not here yet → register for loop-driven retry. Store only
        # seg_hash (+ room/seg_index/deadline): try_push_pending re-fetches
        # full_kv_slots/mamba slot from _entries[seg_hash] rather than pinning
        # kv_slots here. Take a pending-hold (+1 lock_ref) so the entry can't be
        # evicted while it sits in _pic_push_pending — released exactly once in
        # try_push_pending when the WRITE fires or the item is timeout-dropped.
        ent = scheduler.tree_cache._entries.get(seg_hash)
        if ent is not None:
            acquire_segment_lock(scheduler.tree_cache, ent)  # pending-hold: protect entry until try_push_pending fires/drops it
        if not hasattr(scheduler, "_pic_push_pending"):
            scheduler._pic_push_pending = []
        scheduler._pic_push_pending.append(
            {
                "room": room,
                "seg_index": seg_index,
                "seg_hash": seg_hash,
                "combine_instance_id": combine_instance_id,
                "deadline": time.monotonic()
                + scheduler.server_args.pic_scatter_timeout_s,
                "hold_released": False,
            }
        )
        log_pic_perf("push_pend", room, seg=seg_index)
    except Exception as e:
        logger.warning("scatter_xfer: push after prefill failed: %s", e)
        if room is None or seg_index is None or write_started:
            return
        if meta.get("is_local"):
            handle_scatter_terminal(scheduler, room, seg_index, str(e))
        else:
            _terminal_without_dma(
                scheduler,
                room,
                seg_index,
                combine_instance_id,
                f"scatter source could not start DMA: {e}",
            )


def pic_scatter_retire(scheduler, req, seg_hash, *, recomputed: bool):
    """Retire a scatter single-seg sub-request: push its (already-cached)
    segment state to combine, release the protect/hit lock_ref, optionally free
    the forward's mamba/req_pool slots, then finish the sub-request (no PD KV
    transfer to decode). Shared by the miss path (recomputed=True, after a
    forward) and the hit short-circuit (recomputed=False, no forward).

    Contract: on entry, _entries[seg_hash] holds a +1 protect/hit lock_ref for
    this request (miss: from cache_unfinished_req; hit: taken at enqueue). This
    fn releases exactly that +1. Net lock_ref per segment = 0. Must run in
    event-loop/tick context (uses stream_output)."""
    from sglang.srt.managers.schedule_batch import FINISH_LENGTH
    from sglang.srt.mem_cache.common import release_kv_cache

    done = emit_pic_compute_done_once(scheduler, req)

    # Record ground-truth hit/miss for this segment so the combine engine can
    # bill cached_tokens correctly (exclude segments this request recomputed).
    # This is the fallback for a stale router directory: if it said "hit" but the
    # worker had evicted the seg, we recomputed here → recomputed=True → miss.
    meta = getattr(req, "pic_scatter_meta", None)
    if meta:
        room, seg_index = meta["scatter_room"], meta["seg_index"]
        if meta.get("is_local"):
            key = (room, seg_index)
            claim = scheduler.__dict__.get("_pic_local_hold_claims", {}).get(key)
            flags = scheduler.__dict__.setdefault(
                "_pic_scatter_seg_recomputed", {}
            )
            if claim is None and key not in flags:
                scheduler.__dict__.setdefault(
                    "_pic_scatter_orphan_deadlines", {}
                )[key] = (
                    time.monotonic() + scheduler.server_args.pic_scatter_timeout_s
                )
            flags.setdefault(key, recomputed)
            # Keep the seg-hash accounting fallback for old/partial plans that do
            # not list a local leg. Current Dynamo plans use the request-owned
            # (room, seg_index) flag above for both local and remote legs.
            scheduler.__dict__.setdefault("_pic_local_seg_recomputed", {}).setdefault(
                seg_hash, recomputed
            )
        else:
            # remote segment: stash for _fire_write to append onto the notif.
            scheduler.__dict__.setdefault("_pic_push_recomputed", {})[
                (room, seg_index)
            ] = recomputed

    maybe_push_after_prefill(req, scheduler, seg_hash=seg_hash)
    if recomputed:
        # The prefill checkpoint already published the public segment.
        release_kv_cache(req, scheduler.tree_cache, checkpoint=False)
    else:
        # The no-forward shortcut owns an enqueue hold, not an admission hold.
        ent = scheduler.tree_cache._entries.get(seg_hash)
        if ent is not None and ent.lock_ref > 0:
            release_segment_lock(scheduler.tree_cache, ent)
    req.finished_reason = FINISH_LENGTH(length=0)
    req._pic_home_retired = True
    streamer = scheduler.output_streamer
    if (done and getattr(req, "pic_retire_only", False) and not req.return_logprob
            and not req.return_sampling_mask and req.beam_group is None
            and not req.return_hidden_states and not req.return_routed_experts
            and not req.return_indexer_topk and not req.return_pooled_hidden_states
            and streamer.spec_algorithm.is_none()
            and not streamer.has_additional_customized_info and streamer.rust_server is None):
        # The RPC already returned at admission. Finish via that request's queued
        # compute event only after normal transfer submission and KV release.
        assert not req.finished_output
        req.finished_output = True
        if req.finished_len is None:
            req.finished_len = len(req.output_ids)
        done.retired = (req.rid, len(req.origin_input_ids), len(req.output_ids_through_stop),
                        req.cached_tokens, streamer.get_cached_tokens_details(req))
        streamer._maybe_log_time_stats(req=req)
        return
    streamer.stream_output([req], req.return_logprob)


def pic_combine_cached_tokens(scheduler, req):
    """True combine cache hits: the actually used radix prefix, then only the
    uncovered portion of segments their source worker did NOT recompute. The
    combine node sees injected scatter segments as cached, so PIC hits must be
    rebilled from source recomputed flags. Missing flag → miss (conservative,
    never inflates). Consume source flags even under the PC prefix.

    Current plans list every local/remote leg in req.pic_combine and key its
    result by (room, seg_index). The seg-hash pass remains a compatibility
    fallback for older plans that omitted home-local legs."""
    if getattr(req, "_pic_zero_remote_local", False):
        prefix = (int(getattr(req, "uni_radix_prefix_len", 0))
                  if getattr(req, "uni_used_radix", False) else 0)
        return prefix + sum(max(0, end - max(start, prefix)) for start, end in
                            getattr(req, "_pic_local_native_hit_spans", ()))
    flags = scheduler.__dict__.get("_pic_scatter_seg_recomputed", {})
    local_flags = scheduler.__dict__.get("_pic_local_seg_recomputed", {})
    # PIC combine hit-hash fallback: confirmed cross-request hits keyed by
    # seg_hash, co-located on tree_cache so eviction can prune them. Used ONLY
    # when a per-(room,seg) / local flag is truly absent (flag late vs the
    # forward gate). A present flag (r0 OR r1) always wins over this fallback.
    _tc = getattr(scheduler, "tree_cache", None)
    hit_hashes = (
        _tc.__dict__.get("_pic_combine_hit_hashes", set())
        if _tc is not None
        else set()
    )
    segments = getattr(req, "pic_prebase_segments", None)
    if segments is None:
        segments = getattr(req, "pic_segments", None) or []
    # ^ item["seg_index"] uses the frontend's ORIGINAL segment numbering. When a
    # radix prefix reuse fired (b>0), UniCache.match_prefix folded the k leading
    # segments into a synthetic seg0 and overwrote req.pic_segments, so the live
    # list no longer matches those indexes (overrun -> IndexError on multi-turn).
    # pic_prebase_segments is the un-rebased list; bill against it. Absent (b==0)
    # -> req.pic_segments IS the original numbering, so no offset needed.
    cacheable = getattr(req, "pic_prebase_cacheable", None)
    if cacheable is None:
        cacheable = req.pic_segment_cacheable
    origin = getattr(req, "origin_input_ids", None)
    pc_end = (int(getattr(req, "uni_radix_prefix_len", 0) or 0)
              if getattr(req, "uni_used_radix", False) else 0)
    # A released transfer can be evicted and recomputed before admission.
    local_misses = set(map(tuple, getattr(req, "pic_miss_segments", None) or ()))
    total = pc_end
    listed_seg_indexes = set()
    for item in getattr(req, "pic_combine", None) or []:
        listed_seg_indexes.add(item["seg_index"])
        s, t = segments[item["seg_index"]]
        key = (item["room"], item["seg_index"])
        if not cacheable[item["seg_index"]] or (s, t) in local_misses:
            flags.pop(key, None)
            continue
        if key in flags:
            # present flag wins (r0 hit / r1 miss) over the hash fallback.
            if not flags.pop(key):
                total += max(0, t - max(s, pc_end))
        elif (
            origin is not None
            and hit_hashes
            and scheduler.tree_cache.segment_key(req, (s, t), original=True) in hit_hashes
        ):
            # PIC combine hit-hash fallback: flag not polled yet but seg_hash is a
            # confirmed cross-request hit on this home → bill as hit.
            total += max(0, t - max(s, pc_end))
        # else: no flag, no confirmed hash → conservative miss (never inflates).
    # Compatibility for omitted home-local legs. Current plans list them above,
    # so only unlisted scattered segments reach this hash-keyed fallback.
    if origin is not None and (local_flags or hit_hashes):
        for seg_index in range(len(segments)):
            if not cacheable[seg_index] or seg_index in listed_seg_indexes:
                continue
            s, t = segments[seg_index]
            seg_hash = scheduler.tree_cache.segment_key(req, (s, t), original=True)
            if (s, t) in local_misses:
                local_flags.pop(seg_hash, None)
                continue
            if seg_hash in local_flags:
                if not local_flags.pop(seg_hash):  # present flag wins
                    total += max(0, t - max(s, pc_end))
            elif seg_hash in hit_hashes:
                # PIC combine hit-hash fallback: local flag absent but seg_hash
                # is a confirmed hit on this home → bill as hit.
                total += max(0, t - max(s, pc_end))
    return total


def try_push_pending(scheduler, *, ready_only=False):
    """Scheduler-tick hook (worker side): drain _pic_push_pending — for each
    registered scatter segment whose combine dst handle has now arrived, WRITE
    it and drop the pending entry. Expired (deadline passed) or evicted
    (seg_hash gone from _entries) items are dropped with a warning. Per-item
    try/except so one bad push never strands the rest or crashes the loop."""
    pending = getattr(scheduler, "_pic_push_pending", None)
    if not pending:
        return
    handles = getattr(scheduler, "_pic_scatter_handles", {})
    tc = scheduler.tree_cache
    for item in list(pending):  # copy: we mutate `pending`
        try:
            room = item["room"]
            seg_index = item["seg_index"]
            key = (room, seg_index)
            h = handles.get(key)
            if h is not None:
                entry = tc._entries.get(item["seg_hash"])
                if ready_only and (entry is None or entry.full_kv_slots is None
                        or getattr(entry, "transient", False) or entry.lock_ref < 1
                        or item.get("hold_released")
                        or any(record[0] is entry for record in tc._pic_pending.values())
                        or (entry.mamba_state_slot is not None
                            and not isinstance(entry.mamba_state_slot, (int, np.integer)))
                        or (getattr(entry.full_kv_slots, "_pic_xfer_indices", None) is None
                            and getattr(getattr(entry.full_kv_slots, "_pic_xfer_indices_cpu", None),
                                        "device", None) != torch.device("cpu"))):
                    continue  # Normal drain owns first D2H, loading and cleanup.
                if entry is None:
                    logger.warning(
                        "scatter_xfer: push-pending %s entry evicted; drop", key
                    )
                    handles.pop(key, None)
                    scheduler.__dict__.get(
                        "_pic_scatter_orphan_deadlines", {}
                    ).pop(key, None)
                    pending.remove(item)
                    _terminal_without_dma(
                        scheduler,
                        room,
                        seg_index,
                        item.get("combine_instance_id"),
                        "scatter source entry disappeared before DMA",
                    )
                    continue
                # Hold the source through the write-pin handoff, including
                # active-only entries that are freed on their last unlock.
                item["hold_released"] = True
                handles.pop(key, None)
                scheduler.__dict__.get("_pic_scatter_orphan_deadlines", {}).pop(
                    key, None
                )
                pending.remove(item)
                try:
                    _start_write(
                        scheduler,
                        h,
                        entry,
                        room,
                        seg_index,
                        item["seg_hash"],
                        getattr(
                            h,
                            "combine_instance_id",
                            item.get("combine_instance_id"),
                        ),
                    )
                finally:
                    release_segment_lock(tc, entry)
            elif time.monotonic() > item["deadline"]:
                logger.warning(
                    "scatter_xfer: handle for %s not received within timeout; "
                    "drop push", key,
                )
                item["hold_released"] = True
                pending.remove(item)
                _terminal_without_dma(
                    scheduler,
                    room,
                    seg_index,
                    item.get("combine_instance_id"),
                    "destination handle was not received before timeout; no DMA started",
                    held_hash=item["seg_hash"],
                )
        except Exception as e:
            logger.warning("scatter_xfer: try_push_pending item failed: %s", e)
            if item in pending:
                held_hash = None
                if not item.get("hold_released"):
                    held_hash = item["seg_hash"]
                    item["hold_released"] = True
                pending.remove(item)
                _terminal_without_dma(
                    scheduler,
                    item["room"],
                    item["seg_index"],
                    item.get("combine_instance_id"),
                    f"scatter source failed before DMA: {e}",
                    held_hash=held_hash,
                )


def partition_combine_first(waiting_queue, forward_ct):
    """Retry blocked combines after scatter has had a chance to run."""
    waiting_queue.sort(
        key=lambda req: (
            getattr(req, "_pic_admission_deferred_at", None) == forward_ct,
            not getattr(req, "is_pic_combine", False),
        )
    )
