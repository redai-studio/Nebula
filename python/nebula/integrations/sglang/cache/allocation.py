"""Plan and allocate PIC storage in the shared SGLang pools."""
from __future__ import annotations

from dataclasses import dataclass

import torch

from sglang.srt.mem_cache.allocation import alloc_req_slots, alloc_token_slots
from sglang.srt.runtime_context import get_parallel, get_server_args
from sglang.srt.utils.common import async_d2h

from nebula.algorithms.interface import FullAttentionPIC
from nebula.integrations.sglang.cache.prefix_keys import RADIX_PREFIX_SEG0_HASH
from nebula.integrations.sglang.execution.segment_plan import cache_only_compile_spans, cold_recompute_tokens, scores_independent_hits
from nebula.integrations.sglang.serving.request import uses_only_pic_cache
from nebula.integrations.sglang.serving.segments import (
    resolve_segment_roles, seg_is_cacheable, segment_dummy_ids,
)


def copy_kv_slots(allocator, target, source):
    """Copy virtual token slots through the pool's physical storage layout."""
    from sglang.srt.mem_cache.memory_pool import MHATokenToKVPool, move_kv_cache_native

    pool = allocator.get_kvcache()
    pool = getattr(pool, "full_kv_pool", pool)
    target = allocator.translate_kv_indices_for_transfer(target)
    source = allocator.translate_kv_indices_for_transfer(source)
    if (type(pool) is MHATokenToKVPool and pool.kv_cache_layout == "nhd"
            and not pool.is_quantized_kv_cache):
        # Long prefixes avoid speculative-copy tiles and their optional setup.
        move_kv_cache_native(pool.k_buffer, pool.v_buffer, target, source)
    else:
        pool.move_kv_cache(target, source)


@dataclass(frozen=True)
class MissStorage:
    start: int
    end: int
    public: bool
    state: bool
    temporary_tokens: int = 0
    private: bool = True


@dataclass(frozen=True)
class HitStorage:
    start: int
    end: int
    source: torch.Tensor
    private: bool


@dataclass(frozen=True)
class RequestStorage:
    misses: list[MissStorage]
    hits: list[HitStorage]
    # None preserves miss-segment order; otherwise gather these exact positions.
    forward_positions: torch.Tensor | None = None


def resolve_request_storage(req, algorithm, *, has_state, min_tokens, dummy_ids=()):
    """Resolve the same physical requirements for admission and allocation."""
    settings = algorithm.settings if algorithm is not None else None
    rope = settings is not None and settings.position_correction
    segment_index = {tuple(s): i for i, s in enumerate(req.pic_segments or ())}
    scores_hits = scores_independent_hits(req, settings)
    cold_seams = cold_recompute_tokens(req, algorithm, has_state=has_state)
    roles = (getattr(req, "pic_segment_roles", None) or resolve_segment_roles(req)) if dummy_ids or scores_hits else None
    misses = []
    for start, end in getattr(req, "pic_miss_segments", None) or ():
        cacheable = seg_is_cacheable(req, segment_index[(start, end)])
        # Standard-mode sub-min segments keep only private forward storage.
        sub_min = not rope and cacheable and min_tokens > 0 and end - start < min_tokens
        public = cacheable and not sub_min
        role = roles[segment_index[(start, end)]] if roles is not None else None
        temporary = len(segment_dummy_ids(dummy_ids, role, local=cacheable))
        if cacheable and not public and ((scores_hits and role == "chunk") or cold_seams.get((start,end))):
            temporary += end-start  # Independent compile and global scoring cannot alias KV.
        misses.append(MissStorage(start, end, public, has_state and public, temporary))
    for (start, end), role in cache_only_compile_spans(req):
        sub_min = not rope and min_tokens > 0 and end - start < min_tokens
        public = not sub_min
        temporary = len(segment_dummy_ids(dummy_ids, role, local=True))
        if not public:
            temporary += end - start
        misses.append(MissStorage(start, end, public, has_state and public,
                                  temporary, private=False))
    hits = [
        HitStorage(
            start, end, req.pic_segment_entries[key].full_kv_slots,
            (settings is not None and settings.correction_kind == "token" and settings.has_recompute_budget)
            or (key != RADIX_PREFIX_SEG0_HASH and (rope or not uses_only_pic_cache(req))),
        )
        for start, end, key in getattr(req, "pic_hit_segments", None) or ()
    ]
    positions = getattr(req, "pic_miss_token_positions", None) if settings is not None and settings.recompute_positions else None
    return RequestStorage(misses, hits, positions)


def alloc_for_extend(batch):
    cache = getattr(batch.tree_cache, "pic", batch.tree_cache)
    algorithm = cache.algorithm
    if not isinstance(algorithm, FullAttentionPIC):
        algorithm = None
    settings = algorithm.settings if algorithm is not None else None
    rope = settings is not None and settings.position_correction
    recompute = settings is not None and settings.recompute_positions
    has_state = getattr(batch.req_to_token_pool, "mamba_allocator", None) is not None
    min_tokens = getattr(get_server_args(), "pic_segment_min_tokens", -1)
    requirements = []
    for req in batch.reqs:
        req.pic_pin_published = settings is not None and settings.keep_published_kv
        storage = resolve_request_storage(
            req, algorithm, has_state=has_state, min_tokens=min_tokens,
            dummy_ids=cache.dummy_token_ids,
        )
        if recompute and storage.forward_positions is None:
            storage = RequestStorage(storage.misses, storage.hits,
                torch.empty(0, dtype=torch.int64, device=batch.device))
        requirements.append(storage)

    result = pic_alloc_for_extend(batch, requirements)
    copies = []
    for req, storage in zip(batch.reqs, requirements):
        if settings is not None and settings.correction_kind == "token" and settings.has_recompute_budget:
            # The dense selection pass writes the prefix's private copy as well.
            req.uni_radix_prefix_len = 0
            req.kv.cache_protected_len = 0
        if rope or has_state:
            continue
        for hit in storage.hits:
            if not hit.private:
                continue
            key = (hit.start, hit.end)
            private = req.pic_owned_hit_slots[key]
            source = hit.source.to(batch.device)
            seam = getattr(req, "pic_hit_seam_positions", {}).get(key) if recompute else None
            # Eager copies into native MLA slots leave recomputed seam rows alone.
            if seam:
                seam_offsets = {int(position) - hit.start for position in seam}
                keep = [i for i in range(hit.end - hit.start) if i not in seam_offsets]
                index = torch.tensor(keep, dtype=torch.int64, device=batch.device)
                private, source = private[index], source[index]
            copies.append((private, source))
    if copies:
        # Native full-attention forwarding consumes these private slots directly.
        copy_kv_slots(cache.token_to_kv_pool_allocator,
            torch.cat([private for private, _ in copies]),
            torch.cat([source for _, source in copies]),
        )
    return result


def pic_alloc_for_extend(batch, requirements):
    """Allocate [miss private | miss public | hit private] without policy rules.

    Owned hit slots retain the full allocation independently of execution views.
    Borrowed slots remain owned by the cache and never enter inflight accounting.
    """
    for req in batch.reqs:
        req._pic_pd_transfer_indices = None
    assert len(requirements) == len(batch.reqs), "storage requirements must match requests"
    tree_cache = getattr(batch.tree_cache, "pic", batch.tree_cache)
    full_cache = batch.tree_cache
    device = batch.device
    # Request state and segment storage must both be able to evict radix entries.
    req_pool_indices = alloc_req_slots(
        batch.req_to_token_pool, batch.reqs, full_cache
    )
    req_pool_indices_cpu = torch.tensor(req_pool_indices, dtype=torch.int64)
    req_pool_indices_device = req_pool_indices_cpu.to(device, non_blocking=True)

    total_private = sum(m.end - m.start for r in requirements for m in r.misses if m.private)
    total_public = sum(m.end - m.start for r in requirements for m in r.misses if m.public)
    total_hit = sum(h.end - h.start for r in requirements for h in r.hits if h.private)
    total_temporary = sum(m.temporary_tokens for r in requirements for m in r.misses)
    all_slots = alloc_token_slots(full_cache, total_private + total_public + total_hit + total_temporary)
    private_pool = all_slots[:total_private]
    public_pool = all_slots[total_private:total_private + total_public]
    hit_pool = all_slots[total_private + total_public:total_private + total_public + total_hit]
    temporary_pool = all_slots[total_private + total_public + total_hit:]

    mamba_pool = getattr(batch.req_to_token_pool, "mamba_allocator", None)
    private_cursor = public_cursor = hit_cursor = temporary_cursor = total_mamba = 0
    for req, req_idx, storage in zip(batch.reqs, req_pool_indices, requirements):
        req.pic_miss_segment_slots = {}
        req.pic_segment_workspace = {}
        req.pic_owned_hit_slots = {}
        req.pic_borrowed_hit_slots = {}
        req.pic_settled_miss_segments = set()
        req.pic_inflight_tokens = 0
        req.pic_inflight_mamba = 0
        for hit in storage.hits:
            start, end = hit.start, hit.end
            n = end - start
            if hit.private:
                # Persisted slot lists must not pin the allocator's backing tensor.
                slots = hit_pool[hit_cursor:hit_cursor + n].clone()
                hit_cursor += n
                req.pic_owned_hit_slots[(start, end)] = slots
                req.pic_inflight_tokens += n
            else:
                slots = hit.source.to(device)
                req.pic_borrowed_hit_slots[(start, end)] = slots
            batch.req_to_token_pool.write((req_idx, slice(start, end)), slots)

        for miss in storage.misses:
            start, end = miss.start, miss.end
            n = end - start
            private = (private_pool[private_cursor:private_cursor + n].clone()
                       if miss.private else private_pool[:0])
            if miss.public:
                public = public_pool[public_cursor:public_cursor + n].clone()
                public_cursor += n
            else:
                public = None
            state = _alloc_one_mamba(mamba_pool, full_cache) if miss.state else None
            if (public is not None and public.is_cuda and batch.enable_overlap
                    and mamba_pool is not None
                    and getattr(req, "pic_scatter_single_seg", False)
                    and get_parallel().pp_size == 1):
                # Public IDs stay fixed; the original result join fences this copy.
                public._pic_xfer_indices_cpu = async_d2h(public)
            req.pic_miss_segment_slots[(start, end)] = (private, public, state)
            if miss.temporary_tokens:
                req.pic_segment_workspace[(start, end)] = temporary_pool[temporary_cursor:temporary_cursor + miss.temporary_tokens].clone()
                temporary_cursor += miss.temporary_tokens
            req.pic_inflight_tokens += private.numel() + (n if public is not None else 0) + miss.temporary_tokens
            req.pic_inflight_mamba += int(state is not None)
            if miss.private:
                batch.req_to_token_pool.write((req_idx, slice(start, end)), private)
                private_cursor += n
        total_mamba += req.pic_inflight_mamba

    if any(storage.forward_positions is not None for storage in requirements):
        chunks = []
        for req, req_idx, storage in zip(batch.reqs, req_pool_indices, requirements):
            if storage.forward_positions is None:
                chunks.extend(slots[0] for slots in req.pic_miss_segment_slots.values())
            elif storage.forward_positions.numel():
                positions = storage.forward_positions.to(device=device, dtype=torch.int64)
                chunks.append(batch.req_to_token_pool.req_to_token[req_idx, positions])
        out_cache_loc = (
            torch.cat(chunks).to(dtype=private_pool.dtype) if chunks else private_pool[:0]
        )
    else:
        out_cache_loc = private_pool

    tree_cache.add_inflight(total_private + total_public + total_hit + total_temporary, total_mamba)
    from nebula.integrations.sglang.cache.picache import PICache
    from nebula.integrations.sglang.cache.uni_cache import UniCache
    from sglang.srt.disaggregation.utils import DisaggregationMode
    from sglang.srt.mem_cache.allocator.base import BaseTokenToKVPoolAllocator
    from sglang.srt.runtime_context import get_disagg

    pool = batch.req_to_token_pool
    allocator = tree_cache.token_to_kv_pool_allocator
    if (
        type(full_cache) is UniCache and type(tree_cache) is PICache
        and batch.enable_overlap and pool.req_to_token.is_cuda
        and get_parallel().pp_size == 1 and get_parallel().attn_cp_size == 1
        and DisaggregationMode(get_disagg().disaggregation_mode) == DisaggregationMode.PREFILL
        and batch.forward_mode.is_extend() and batch.spec_algorithm.is_none()
        and not batch.is_dllm() and not batch.model_config.is_encoder_decoder
        and type(allocator).translate_kv_indices_for_transfer
        is BaseTokenToKVPoolAllocator.translate_kv_indices_for_transfer
        and getattr(pool, "mamba_translate_is_fusable", False)
        and pool.mamba_v2p_table is None
    ):
        for req, req_idx in zip(batch.reqs, req_pool_indices):
            if (
                getattr(req, "is_pic_combine", False)
                and not getattr(req, "pic_scatter_single_seg", False)
                and not req.pending_bootstrap and not req.is_retracted
                and not req.finished() and req.to_finish is None
                and req.discard_output_reason is None
                and req.extend_batch_idx == 0 and req.inflight_middle_chunks == 0
                and req.extend_end == len(req.origin_input_ids)
            ):
                # Only the final result handler may consume these after copy_done.
                req._pic_pd_transfer_indices = (
                    async_d2h(pool.req_to_token[req_idx, :req.extend_end]),
                    async_d2h(pool.req_index_to_mamba_index_mapping[req_idx]),
                )
    return out_cache_loc, req_pool_indices_device, req_pool_indices_cpu


def _alloc_one_mamba(mamba_pool, tree_cache, *, required=True) -> int | None:
    """Allocate one segment state, evicting unlocked state from the shared cache."""
    slot = mamba_pool.alloc(1)
    if slot is None and tree_cache is not None:
        from sglang.srt.mem_cache.base_prefix_cache import EvictParams

        while slot is None:
            evicted = tree_cache.evict(EvictParams(num_tokens=0, mamba_num=1))
            if evicted.mamba_num_evicted <= 0:
                break
            slot = mamba_pool.alloc(1)
    if slot is None:
        if not required:
            return None
        raise RuntimeError(
            f"mamba_pool exhausted and cache cannot evict "
            f"(available={mamba_pool.available_size()}, pool_size={mamba_pool.size}, need=1)"
        )
    return int(slot[0].item())
