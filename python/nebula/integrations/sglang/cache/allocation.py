"""Plan and allocate PIC storage in the shared SGLang pools."""
from __future__ import annotations

from dataclasses import dataclass

import torch

from sglang.srt.mem_cache.allocation import alloc_req_slots, alloc_token_slots
from sglang.srt.runtime_context import get_parallel, get_server_args
from sglang.srt.utils.common import async_d2h, is_pin_memory_available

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
            key != RADIX_PREFIX_SEG0_HASH and (scores_hits or rope or not uses_only_pic_cache(req)),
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
    pending = getattr(cache, "_pic_pending", ())
    for req, storage in zip(batch.reqs, requirements):
        # A private slot for an in-flight hit is restored by its consuming layer.
        req._pic_loading_hit_spans = {
            (hit.start, hit.end) for hit in storage.hits
            if getattr(hit.source, "_pic_load_ack", None) in pending
        } if pending else ()
        if rope or has_state:
            continue
        for hit in storage.hits:
            key = (hit.start, hit.end)
            if not hit.private or key in req._pic_loading_hit_spans:
                continue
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


def _scatter_runs(batch, requirements, rows):
    """Adjacent cold scatter rows have the same layout in both slot ranges."""
    from sglang.srt.mem_cache.memory_pool import ReqToTokenPool

    pool = batch.req_to_token_pool
    if type(pool) is not ReqToTokenPool or len(set(rows)) != len(rows):
        return {}
    table = pool.req_to_token
    if (not table.is_contiguous() or table.dtype != torch.int32
            or batch.seq_lens.device != table.device
            or not all(0 < row < table.shape[0] for row in rows)):
        return {}
    runs = {}
    lengths = []
    width = table.shape[1]
    for i, (req, storage, n) in enumerate(zip(batch.reqs, requirements, batch.seq_lens_cpu.tolist())):
        miss = storage.misses[0] if len(storage.misses) == 1 else None
        if (getattr(req, "pic_scatter_single_seg", False) and not storage.hits
                and miss and miss.private and miss.public and not miss.state
                and not miss.temporary_tokens and miss.start == 0 and miss.end == n
                and 0 < n <= width):
            lengths.append(n)
        else:
            if len(lengths) >= 16:
                runs[i - len(lengths)] = lengths
            lengths = []
    if len(lengths) >= 16:
        runs[len(rows) - len(lengths)] = lengths
    return runs


def pic_alloc_for_extend(batch, requirements):
    """Allocate request KV, publishable segment KV, and workspace from one allocator.

    Owned hit slots retain the full allocation independently of execution views.
    Borrowed slots remain owned by the cache and never enter inflight accounting.
    """
    assert len(requirements) == len(batch.reqs), "storage requirements must match requests"
    tree_cache = getattr(batch.tree_cache, "pic", batch.tree_cache)
    full_cache = batch.tree_cache
    device = batch.device
    # Request state and segment storage must both be able to evict radix entries.
    req_pool_indices = alloc_req_slots(
        batch.req_to_token_pool, batch.reqs, full_cache
    )
    req_pool_indices_cpu = torch.tensor(
        req_pool_indices, dtype=torch.int64, pin_memory=is_pin_memory_available(device)
    )
    req_pool_indices_device = req_pool_indices_cpu.to(device, non_blocking=True)

    total_private = sum(m.end - m.start for r in requirements for m in r.misses if m.private)
    total_public = sum(m.end - m.start for r in requirements for m in r.misses if m.public)
    total_hit = sum(h.end - h.start for r in requirements for h in r.hits if h.private)
    total_temporary = sum(m.temporary_tokens for r in requirements for m in r.misses)
    all_slots = alloc_token_slots(full_cache, total_private + total_public + total_hit + total_temporary)
    request_miss_slots = all_slots[:total_private]
    pic_publish_slots = all_slots[total_private:total_private + total_public]
    pic_publish_slots_cpu = (
        async_d2h(pic_publish_slots)
        if (
            total_public > 0
            and pic_publish_slots.is_cuda
            and getattr(batch, "enable_overlap", False)
            and get_parallel().pp_size == 1
        )
        else None
    )
    request_hit_slots = all_slots[total_private + total_public:total_private + total_public + total_hit]
    workspace_slots = all_slots[total_private + total_public + total_hit:]

    mamba_pool = getattr(batch.req_to_token_pool, "mamba_allocator", None)
    runs = {}
    if (len(requirements) >= 16 and pic_publish_slots_cpu is not None
            and mamba_pool is None and all_slots.is_contiguous()
            and all_slots.ndim == 1 and all_slots.dtype == torch.int64):
        runs = _scatter_runs(batch, requirements, req_pool_indices)
    private_cursor = public_cursor = hit_cursor = temporary_cursor = total_mamba = 0
    run_end = 0
    for i, (req, req_idx, storage) in enumerate(zip(batch.reqs, req_pool_indices, requirements)):
        req.pic_miss_segment_slots = {}
        req.pic_segment_workspace = {}
        req.pic_owned_hit_slots = {}
        req.pic_borrowed_hit_slots = {}
        req.pic_settled_miss_segments = set()
        req.pic_inflight_tokens = 0
        req.pic_inflight_mamba = 0
        if i in runs:
            from sglang.kernels.ops.memory.common import write_req_to_token_pool_triton

            lengths = runs[i]
            count = sum(lengths)
            run_end = i + len(lengths)
            private_range = slice(private_cursor, private_cursor + count)
            public_range = slice(public_cursor, public_cursor + count)
            # Keep only the compact request-owned buffers, never allocator views.
            src = request_miss_slots[private_range].clone()
            packed = zip(
                src.split(lengths),
                pic_publish_slots[public_range].clone().split(lengths),
                pic_publish_slots_cpu[public_range].split(lengths),
            )
            table = batch.req_to_token_pool.req_to_token
            sizes = batch.seq_lens[i:run_end]
            zeros = torch.zeros_like(sizes)
            write_req_to_token_pool_triton[(len(lengths),)](
                table, req_pool_indices_device[i:run_end], zeros, zeros,
                sizes, sizes, src, table.shape[1]
            )
            private_cursor += count
            public_cursor += count
        if i < run_end:
            private, public, cpu = next(packed)
            public._pic_xfer_indices_cpu = cpu
            end = storage.misses[0].end
            req.pic_miss_segment_slots[(0, end)] = (private, public, None)
            req.pic_inflight_tokens = 2 * end
            continue
        hits = storage.hits
        width = 0
        if len(hits) > 1 and getattr(req, "is_pic_combine", False):
            from sglang.srt.mem_cache.memory_pool import ReqToTokenPool

            if type(batch.req_to_token_pool) is ReqToTokenPool and request_hit_slots.ndim == 1:
                width = batch.req_to_token_pool.req_to_token.shape[1]
        j = 0
        while j < len(hits):
            first, hit = j, hits[j]
            j += 1
            start, end = hit.start, hit.end
            if hit.private:
                # The allocator packs private slot lists in hit order. Copy the
                # run once, retaining a disjoint view per logical span.
                while 0 <= start < end <= width and j < len(hits):
                    following = hits[j]
                    if (not following.private or following.start != end
                            or not end < following.end <= width):
                        break
                    end = following.end
                    j += 1
                n = end - start
                slots = request_hit_slots[hit_cursor:hit_cursor + n].clone()
                hit_cursor += n
                if j == first + 1:
                    req.pic_owned_hit_slots[(start, end)] = slots
                else:
                    run = hits[first:j]
                    parts = slots.split([h.end - h.start for h in run])
                    for h, part in zip(run, parts):
                        req.pic_owned_hit_slots[(h.start, h.end)] = part
                req.pic_inflight_tokens += n
            else:
                slots = hit.source.to(device)
                req.pic_borrowed_hit_slots[(start, end)] = slots
            batch.req_to_token_pool.write((req_idx, slice(start, end)), slots)

        for miss in storage.misses:
            start, end = miss.start, miss.end
            n = end - start
            private = (request_miss_slots[private_cursor:private_cursor + n].clone()
                       if miss.private else request_miss_slots[:0])
            if miss.public:
                public = pic_publish_slots[public_cursor:public_cursor + n].clone()
                if pic_publish_slots_cpu is not None:
                    # Public IDs stay fixed; the original result join fences this copy.
                    public._pic_xfer_indices_cpu = pic_publish_slots_cpu[
                        public_cursor:public_cursor + n
                    ]
                public_cursor += n
            else:
                public = None
            state = _alloc_one_mamba(mamba_pool, full_cache) if miss.state else None
            req.pic_miss_segment_slots[(start, end)] = (private, public, state)
            if miss.temporary_tokens:
                req.pic_segment_workspace[(start, end)] = workspace_slots[temporary_cursor:temporary_cursor + miss.temporary_tokens].clone()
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
            torch.cat(chunks).to(dtype=request_miss_slots.dtype) if chunks else request_miss_slots[:0]
        )
    else:
        out_cache_loc = request_miss_slots

    tree_cache.add_inflight(total_private + total_public + total_hit + total_temporary, total_mamba)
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
