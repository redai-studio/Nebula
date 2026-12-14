from __future__ import annotations

from dataclasses import dataclass, field
from typing import Optional

import torch

from nebula.algorithms.a3 import A3Algorithm
from nebula.algorithms.cacheblend import CacheBlendAlgorithm
from nebula.algorithms.epic import EPICSetting

from sglang.srt.layers.attention.flashattention_backend import (
    FlashAttentionBackend as NativeFlashAttentionBackend,
)
from sglang.srt.layers.attention.base_attn_backend import SharedReadEnds
from sglang.srt.layers.radix_attention import RadixAttention
from sglang.srt.layers.rotary_embedding.utils import apply_rotary_emb
from sglang.srt.model_executor.cuda_graph_config import Backend, Phase, check_cuda_graph_backend
from sglang.srt.model_executor.forward_batch_info import ForwardBatch, ForwardMode
from sglang.srt.runtime_context import get_parallel


_PIC_SCRATCH_PAGE_SIZE = 64


@dataclass
class FlashAttentionPICMetadata:
    # PIC kernel metadata is built from SegmentForward and reused across layers.
    # See
    # docs/integrations/sglang.md#physical-ownership
    # Phase A: physical source/target slots for segment-anchored public KV writes.
    pic_pub_source_slot: Optional[torch.Tensor] = None
    pic_pub_seg_start_pos: Optional[torch.Tensor] = None
    pic_pub_target_slot: Optional[torch.Tensor] = None
    # Phase B: flattened local-hit rerotate (public slot -> private slot).
    pic_hit_priv: Optional[torch.Tensor] = None
    pic_hit_pub: Optional[torch.Tensor] = None
    pic_hit_new_pos: Optional[torch.Tensor] = None
    pic_hit_may_alias: bool = False
    # Phase C: flat KV gather (per request, full context) + per-segment
    # (redundant, overlapping) expansion index + FA3 varlen bookkeeping.
    pic_kv_gather_slots: Optional[torch.Tensor] = None
    pic_local_kv_slots: Optional[torch.Tensor] = None
    pic_k_gather_index: Optional[torch.Tensor] = None
    pic_dense_q_index: Optional[torch.Tensor] = None
    pic_page_table: Optional[torch.Tensor] = None
    pic_selected_prefix: object | None = None
    pic_gqa_page_table: Optional[torch.Tensor] = None
    pic_cache_seqlens: Optional[torch.Tensor] = None
    pic_rotary_cache: dict = field(default_factory=dict)
    pic_cu_seqlens_q: Optional[torch.Tensor] = None
    pic_cu_seqlens_k: Optional[torch.Tensor] = None
    pic_max_seqlen_q: Optional[int] = None
    pic_max_seqlen_k: Optional[int] = None
    # RedKnot v3 only (docs/algorithms.md#redknot):
    # per-hit-segment offline pub slots / real positions / absolute row range
    # (into the Phase C k_flat/v_flat) used to splice the cheap offline value
    # back in for LOCAL head channels only.
    pic_redknot_local_pub: Optional[torch.Tensor] = None
    pic_redknot_local_new_pos: Optional[torch.Tensor] = None
    pic_redknot_local_row_idx: Optional[torch.Tensor] = None
    # z_off: {layer_id: [num_hit_rows, num_local(layer), v_head_dim]} on CPU,
    # aligned with pic_redknot_zoff_row_idx — cached prime-time local-head
    # output that reuse fills in instead of recomputing local attention.
    #
    # NOTE: an earlier version batched this into ONE flat CPU->GPU transfer
    # per forward (all layers concatenated along the head dim) instead of 27
    # small per-layer ones, expecting fewer transfers to win. Measured
    # regression:
    # TTFT did not recover even after undoing the other regression alongside
    # it, most likely because the batched version pays its CPU-side `cat` +
    # the whole transfer UP FRONT, blocking before layer 0 even starts,
    # whereas the small per-layer transfers here get issued throughout the
    # 27-layer loop and can overlap with other layers' compute. Reverted.
    pic_redknot_zoff: Optional[dict] = None
    # q/out row-space indices (NOT k_flat space) of the hit rows z_off fills.
    pic_redknot_zoff_row_idx: Optional[torch.Tensor] = None
    pic_redknot_partial_zoff: bool = False
    # q/out row-space indices of rows belonging to a cacheable-miss segment
    # (being cached this forward) — these need DENSE local-head attention
    # regardless of what other rows in the same request need. Per-segment,
    pic_redknot_dense_row_idx: Optional[torch.Tensor] = None
    pic_redknot_cu_seqlens: Optional[tuple] = None
    pic_redknot_runs: Optional[tuple] = None


def _pic_cos_sin(rotary_emb, positions, inverse, cache):
    table = rotary_emb.cos_sin_cache
    if cache is not None:
        key = (id(table), id(positions), inverse)
        if (entry := cache.get(key)) is not None:
            return entry[2:]
    cos, sin = table.index_select(0, positions.abs()).chunk(2, dim=-1)
    offsets = positions[:, None]
    negate = offsets >= 0 if inverse else offsets < 0
    sin = torch.where(negate, -sin, sin)
    if cache is not None:
        # Keep the tensors alive so their identities cannot be reused this forward.
        cache[key] = (table, positions, cos, sin)
    return cos, sin


def _pic_rotate(k: torch.Tensor, rotary_emb, positions: torch.Tensor, *, inverse=False, fused=False, rotary_cache=None) -> torch.Tensor:
    """Rotate the key's RoPE channels between segment-local and request positions."""
    if rotary_emb is None:  # KimiLinear MLA uses NoPE.
        return k
    cos, sin = _pic_cos_sin(rotary_emb, positions, inverse, rotary_cache)
    dim = cos.shape[-1] + sin.shape[-1]
    rotary_k = k[..., :dim]
    rotated = None
    if fused:
        from nebula.integrations.sglang.attention.rotary import apply_rope

        rotated = apply_rope(rotary_k, cos, sin, rotary_emb.is_neox_style)
    if rotated is None:
        rotated = apply_rotary_emb(rotary_k, cos, sin, rotary_emb.is_neox_style)
    return torch.cat((rotated, k[..., dim:]), dim=-1) if dim < k.shape[-1] else rotated


def _decompress_mla_kv(layer, kv_a, k_pe, forward_batch, *, num_heads, concat_k):
    nope_dim = layer.qk_nope_head_dim
    full = layer.kv_b_proj(kv_a)[0].view(-1, num_heads, nope_dim + layer.v_head_dim)
    return concat_k(full[..., :nope_dim], k_pe, forward_batch), full[..., nope_dim:]


def _set_pic_page_table(metadata, lengths, bases, max_seqlen_k, device):
    size = _PIC_SCRATCH_PAGE_SIZE
    columns = torch.arange((max_seqlen_k + size - 1) // size, device=device)[None, :]
    lengths = torch.tensor(lengths, dtype=torch.int32, device='cpu').to(device, non_blocking=True)
    bases = torch.tensor(bases, device='cpu').to(device, non_blocking=True)
    metadata.pic_page_table = torch.where(
        columns < (lengths[:, None] + size - 1) // size, bases[:, None] + columns, 0
    ).int()
    metadata.pic_cache_seqlens = lengths


class FlashAttentionPICMixin:
    def _init_segment_metadata(self, forward_batch, metadata, device, *, complete=False):
        plan = forward_batch.pic_segment_forward
        settings = forward_batch.pic_algorithm.settings
        reqs = forward_batch.pic_reqs
        req_indices = [req.kv.req_pool_idx for req in reqs]
        seq_lengths = forward_batch.seq_lens_cpu.tolist()
        scoring = {work.request for work in plan.works if work.kind == "score"}
        recompute = {(work.request,work.span):set(work.real_positions)
                     for work in plan.works if work.kind == "link"}
        local_contexts, global_contexts, groups = {}, {}, []
        all_cold_public = True
        pub_sources, pub_deltas, pub_slots = [], [], []
        copy_private, copy_public, copy_delta = [], [], []

        def copy_view(private, source, delta):
            if private.numel():
                copy_private.append(private.long())
                copy_public.append(source.long())
                if settings.position_correction:
                    copy_delta.append(delta)

        for index, work in enumerate(plan.works):
            if work.kind == "compile":
                key = ("local", index)
                write_slots = plan.out_cache_loc[work.row_start:work.row_end]
                local_contexts[key] = write_slots.long()
                groups.append((work.row_start, work.row_end, key, write_slots.numel()))
                private, public, _ = reqs[work.request].pic_miss_segment_slots[work.span]
                all_cold_public &= public is not None
                dummy = work.real_row_start-work.row_start
                if public is not None and dummy and settings.position_correction:
                    pub_sources.append(forward_batch.out_cache_loc[work.real_row_start:work.row_end].long())
                    pub_deltas.append(torch.full((len(work.real_positions),), dummy, dtype=torch.int64, device=device))
                    pub_slots.append(public)
                # A standalone scatter publishes its public rows and retires
                # without radix adoption or decode. Only links read private KV.
                req = reqs[work.request]
                if (getattr(req, "pic_scatter_single_seg", False)
                        and isinstance(settings, EPICSetting) and not getattr(self, "use_mla", True)
                        and public is not None and not dummy and not settings.has_recompute_budget
                        and work.local and not req.pic_hit_segments
                        and getattr(self.req_to_token_pool, "mamba_allocator", None) is None
                        and self._model_runner.server_args.disaggregation_mode == "prefill"
                        and work.span == (0, len(req.origin_input_ids))
                        and (work.request, work.span) not in recompute):
                    continue
                if work.request not in scoring:
                    source = write_slots[dummy:]
                    delta = work.span[0] if public is not None else work.span[0]-dummy
                    repaired = recompute.get((work.request,work.span),set())
                    prefix = len(repaired)
                    assert repaired == set(work.real_positions[:prefix]), 'cold correction must be a prefix'
                    metadata.pic_hit_may_alias |= public is None and private.numel() > prefix
                    copy_view(private[prefix:], source[prefix:], delta)
                continue
            key = ("global", work.request)
            if key not in global_contexts:
                global_contexts[key] = self.req_to_token_pool.req_to_token[
                    req_indices[work.request], :seq_lengths[work.request]
                ].long()
            positions = work.real_positions
            run = 0
            for end in range(1, len(positions)+1):
                if end < len(positions) and positions[end] == positions[end-1]+1:
                    continue
                row_start, row_end = work.real_row_start+run, work.real_row_start+end
                if groups and groups[-1][2] == key and groups[-1][1] == row_start and groups[-1][3] == positions[run]:
                    groups[-1] = (groups[-1][0], row_end, key, positions[end-1]+1)
                else:
                    groups.append((row_start, row_end, key, positions[end-1]+1))
                run = end

        if pub_sources:
            metadata.pic_pub_source_slot = torch.cat(pub_sources)
            metadata.pic_pub_seg_start_pos = torch.cat(pub_deltas)
            metadata.pic_pub_target_slot = torch.cat(pub_slots).long()
        if settings.correction_kind == "head":
            compile_rows = [torch.arange(work.row_start, work.row_end, device=device)
                            for work in plan.works if work.kind == "compile"]
            if compile_rows:
                metadata.pic_redknot_dense_row_idx = torch.cat(compile_rows).long()
        # Allocation copies resident identity hits; in-flight hits wait in this layer.
        needs_warm_copy = (settings.position_correction
                           or getattr(self.req_to_token_pool, "mamba_allocator", None) is not None)
        for index, req in enumerate(reqs):
            loading = getattr(req, "_pic_loading_hit_spans", ())
            if index in scoring or not (needs_warm_copy or loading):
                continue
            for start, end, key in req.pic_hit_segments:
                if not needs_warm_copy and (start, end) not in loading:
                    continue
                private = req.pic_owned_hit_slots.get((start, end))
                if private is None:
                    continue  # Borrowed radix KV is already at global positions.
                recomputed = recompute.get((index,(start,end)),set())
                ready = getattr(req, "_pic_restored_prefix", None)
                # Allocation identity, not decode-prefix/send offsets, certifies these rows.
                restored = max(0, min(end, ready[1])-start) if ready is not None and ready[0] is req.pic_owned_hit_slots else 0
                keep = (slice(max(restored, len(recomputed)), None)
                        if recomputed == set(range(start, start + len(recomputed))) else
                        torch.tensor([p - start for p in range(start + restored, end) if p not in recomputed], dtype=torch.int64, device='cpu').to(device, non_blocking=True))
                public = req.pic_segment_entries[key].full_kv_slots.to(device)[keep]
                copy_view(private[keep], public, start)
        if copy_private:
            metadata.pic_hit_priv = torch.cat(copy_private)
            metadata.pic_hit_pub = torch.cat(copy_public)

        contexts = {**local_contexts, **global_contexts}
        direct_layout = (
            not getattr(self, "use_mla", True)
            and getattr(self, "page_size", None) == 1
            and getattr(self, "fa_impl_ver", None) == 3
            and getattr(self, "kv_cache_dtype", None) in (torch.float16, torch.bfloat16)
            and settings.correction_kind != "head"
        )
        # Restoring private KV leaves disjoint, dummy-free public rows unchanged.
        stable_local = (
            getattr(self.req_to_token_pool, "mamba_allocator", None) is None
            and getattr(settings, "dummy_tokens", None) == 0
            and getattr(settings, "dummy_content", True) is None
            and metadata.pic_pub_source_slot is None and not metadata.pic_hit_may_alias
        )
        direct_paged = direct_layout and (not local_contexts or (
            stable_local and settings.correction_kind in (None, "range")
            and ((not getattr(settings, "recompute_positions", True)
                  and not getattr(settings, "has_recompute_budget", True))
                 # Cold compile reads its public rows; seam links read the request rows.
                 or (isinstance(settings, EPICSetting) and settings.recompute_tokens == 16
                     and all_cold_public and not getattr(self, "has_swa", True)))
        ))
        # Amortize small launches only on fragmented EPIC D0/R0 batches.
        pack_pages = (direct_paged and local_contexts and len(groups) >= 8
                      and isinstance(settings, EPICSetting) and not settings.has_recompute_budget
                      and self.kv_cache_dtype == torch.bfloat16 and not getattr(self, "has_swa", True))
        if copy_delta:
            if pack_pages:
                runs = torch.tensor([copy_delta, [v.numel() for v in copy_private]],
                                    dtype=torch.int64, device="cpu").to(device, non_blocking=True)
                metadata.pic_hit_new_pos = torch.repeat_interleave(
                    runs[0], runs[1], output_size=metadata.pic_hit_priv.numel())
            else:
                metadata.pic_hit_new_pos = torch.cat([
                    torch.full((v.numel(),), delta, dtype=torch.int64, device=device)
                    for v, delta in zip(copy_private, copy_delta)])
        expanded = sum(length for _, _, _, length in groups)
        if (direct_layout and not scoring and settings.correction_kind == "token"
                and getattr(forward_batch, "pic_token_selection", None) is not None
                and expanded > 4 * sum(slots.numel() for slots in contexts.values())
                and (not local_contexts or (
                    stable_local and global_contexts and self.kv_cache_dtype == torch.bfloat16
                    and not getattr(self, "has_swa", True)
                ))):
            from .selected_prefix import build_selected_prefix

            can_cutoff = (isinstance(forward_batch.pic_algorithm, (A3Algorithm, CacheBlendAlgorithm))
                          and getattr(self, "_pic_row_cutoff", None) is not None and not local_contexts and len(reqs) == 1)
            metadata.pic_selected_prefix = build_selected_prefix(
                groups, contexts, enable_row_cutoff=can_cutoff,
                enable_bf16_cutoff=can_cutoff and isinstance(forward_batch.pic_algorithm, CacheBlendAlgorithm),
                split_row_cutoff=isinstance(forward_batch.pic_algorithm, A3Algorithm),
            )
            if (not complete and not local_contexts and forward_batch.seq_lens.is_cuda
                    and self.kv_cache_dtype == torch.bfloat16
                    and getattr(getattr(self, "_model_runner", None), "dtype", None) == torch.bfloat16
                    and not getattr(self, "has_swa", True)
                    and getattr(self.req_to_token_pool, "mamba_allocator", None) is None):
                assert sum(end-start for start, end, _, _ in groups) == plan.input_ids.numel()
                return
        paged = (not direct_paged and expanded > 4*sum(slots.numel() for slots in contexts.values())
                 and settings.correction_kind != "head")
        # Fragmented queries waste a query tile per run; dense zero rows avoid rereading every prefix.
        dense = paged and sum((end-start+63)//64 for start,end,_,_ in groups) > sum(
            (slots.numel()+63)//64 for slots in contexts.values())
        paged = paged and not dense
        offsets, compact, cursor = {}, {}, 0
        for key, slots in contexts.items():
            offsets[key] = cursor
            compact[key] = torch.nn.functional.pad(slots, (0, (-slots.numel()) % _PIC_SCRATCH_PAGE_SIZE)) if paged else slots
            cursor += compact[key].numel()
        empty = forward_batch.out_cache_loc[:0].long()
        # For independent rows without links, the plan already is the ordered
        # concatenation of every local write, including the fallback KV view.
        local_only = bool(local_contexts) and not global_contexts and not paged
        if local_only:
            metadata.pic_local_kv_slots = plan.out_cache_loc.long()
        elif local_contexts:
            metadata.pic_local_kv_slots = torch.cat([compact[key] for key in local_contexts])
        metadata.pic_kv_gather_slots = torch.cat([compact[key] for key in global_contexts]) if global_contexts else empty
        q_lengths = [end-start for start, end, _, _ in groups]
        k_lengths = [length for _, _, _, length in groups]
        assert sum(q_lengths) == plan.input_ids.numel(), 'segment attention must cover every physical row'
        metadata.pic_cu_seqlens_q = torch.tensor([0, *q_lengths], dtype=torch.int32, device='cpu').to(device, non_blocking=True).cumsum(0, dtype=torch.int32)
        metadata.pic_cu_seqlens_k = metadata.pic_cu_seqlens_q if local_only else torch.tensor(
            [0, *k_lengths], dtype=torch.int32, device="cpu").to(device, non_blocking=True).cumsum(0, dtype=torch.int32)
        if settings.correction_kind == "head":
            metadata.pic_redknot_cu_seqlens = (
                torch.tensor([0, *q_lengths], dtype=torch.int32, device="cpu").cumsum(0, dtype=torch.int32).tolist(),
                torch.tensor([0, *k_lengths], dtype=torch.int32, device="cpu").cumsum(0, dtype=torch.int32).tolist(),
            )
        metadata.pic_max_seqlen_q = max(q_lengths)
        metadata.pic_max_seqlen_k = max(k_lengths)
        if pack_pages:
            # Use the same compact snapshot and order for paged FA3 and its
            # varlen fallback. Never reread live request slots after this step.
            width = metadata.pic_max_seqlen_k
            bases = [offsets[key] for _, _, key, _ in groups]
            starts, lengths = torch.tensor([bases, k_lengths], dtype=torch.int64,
                                           device="cpu").to(device, non_blocking=True)
            metadata.pic_cache_seqlens = lengths.int()
            rows = torch.repeat_interleave(lengths, output_size=expanded)
            cols = torch.arange(expanded, device=device) - metadata.pic_cu_seqlens_k.index_select(0, rows)
            table = torch.zeros((len(groups), width), dtype=torch.int32, device=device)
            slots = metadata.pic_local_kv_slots if local_only else torch.cat(
                [contexts[key][:length] for _, _, key, length in groups])
            table.view(-1).index_copy_(0, rows * width + cols, slots.int())
            metadata.pic_gqa_page_table = table
        elif direct_paged:
            metadata.pic_gqa_page_table = torch.nn.utils.rnn.pad_sequence(
                [contexts[key][:length].int() for _, _, key, length in groups],
                batch_first=True, padding_value=0,
            )
            metadata.pic_cache_seqlens = torch.tensor(k_lengths, dtype=torch.int32, device='cpu').to(device, non_blocking=True)
            if (isinstance(settings, EPICSetting) and stable_local and not local_contexts
                    and len(global_contexts) == 1 and not scoring
                    and plan.input_ids.numel() >= 1024 and cursor >= 8192
                    and forward_batch.seq_lens.is_cuda and self.kv_cache_dtype == torch.bfloat16
                    and getattr(getattr(self, "_model_runner", None), "dtype", None) == torch.bfloat16
                    and not getattr(self, "has_swa", True)):
                # The first two layers keep their paged BF16 read. Later layers
                # can share one dense context, bounded independently per Q run.
                metadata.pic_cu_seqlens_k = torch.tensor([0] * len(groups) + [cursor], dtype=torch.int32, device='cpu').to(device, non_blocking=True)
                return  # Keep pic_k_gather_index=None for the shared KV layout.
        if dense:
            metadata.pic_dense_q_index = torch.cat([
                torch.arange(offsets[key]+length-(end-start), offsets[key]+length, device=device)
                for start,end,key,length in groups
            ]).long()
            lengths = [slots.numel() for slots in contexts.values()]
            cu = torch.tensor([0, *lengths], dtype=torch.int32, device='cpu').to(device, non_blocking=True).cumsum(0,dtype=torch.int32)
            metadata.pic_cu_seqlens_q = metadata.pic_cu_seqlens_k = cu
            metadata.pic_max_seqlen_q = metadata.pic_max_seqlen_k = max(lengths)
        elif paged:
            bases = [offsets[key] // _PIC_SCRATCH_PAGE_SIZE for _, _, key, _ in groups]
            _set_pic_page_table(metadata, k_lengths, bases, metadata.pic_max_seqlen_k, device)
        elif (not getattr(self, "use_mla", True) and settings.correction_kind != "head"
              and expanded == cursor == plan.input_ids.numel() and all(
                  start == offsets[key] and end-start == length == contexts[key].numel()
                  for start, end, key, length in groups)):
            pass  # Canonical groups already cover compact KV in physical-row order.
        elif pack_pages:
            metadata.pic_k_gather_index = starts.index_select(0, rows) + cols
        elif (getattr(self, "use_mla", False) and getattr(self, "fa_impl_ver", None) == 3
              and settings.correction_kind not in ("head", "token")
              and (bases := [offsets[key] for _, _, key, _ in groups]) == sorted(bases)):
            # Independent varlen groups can share their compact KV prefix.
            metadata.pic_cu_seqlens_k = torch.tensor([*bases, cursor], dtype=torch.int32, device='cpu').to(device, non_blocking=True)
            metadata.pic_cache_seqlens = torch.tensor(k_lengths, dtype=torch.int32, device='cpu').to(device, non_blocking=True)
        else:
            metadata.pic_k_gather_index = torch.cat([
                torch.arange(offsets[key], offsets[key]+length, dtype=torch.int64, device=device)
                for _, _, key, length in groups
            ])
        if settings.correction_kind == "head":
            from nebula.integrations.sglang.execution.segment_plan import independent_hit_segments

            hit_entries = [
                {(start, end): req.pic_segment_entries[hash_key]
                 for start, end, hash_key in independent_hit_segments(req)}
                for req in reqs
            ]
            local_pub, local_delta, local_rows, zoff, zoff_rows = [], [], [], [], []
            cursor = 0
            for _, _, key, length in groups:
                if key[0] == "global":
                    for (start, end), entry in hit_entries[key[1]].items():
                        end = min(end,length)
                        if start < end:
                            local_pub.append(entry.full_kv_slots[:end-start].to(device))
                            local_delta.append(torch.full((end-start,),start,dtype=torch.int64,device=device))
                            local_rows.append(torch.arange(cursor+start,cursor+end,device=device))
                cursor += length
            for work in plan.works:
                entry = hit_entries[work.request].get(work.span)
                if work.kind == "compile" or entry is None:
                    continue
                if not entry.z_off:
                    metadata.pic_redknot_partial_zoff = True
                    continue
                take = torch.tensor([p-work.span[0] for p in work.real_positions])
                zoff.append({layer: value[take] for layer, value in entry.z_off.items()})
                zoff_rows.append(torch.arange(work.real_row_start, work.row_end, device=device))
            if local_pub:
                metadata.pic_redknot_local_pub = torch.cat(local_pub).long()
                metadata.pic_redknot_local_new_pos = torch.cat(local_delta)
                metadata.pic_redknot_local_row_idx = torch.cat(local_rows).long()
            if zoff:
                layers = set.intersection(*(set(values) for values in zoff))
                metadata.pic_redknot_zoff = {layer:torch.cat([values[layer] for values in zoff]) for layer in layers}
                metadata.pic_redknot_zoff_row_idx = torch.cat(zoff_rows).long()
            categories = torch.zeros(plan.input_ids.numel(), dtype=torch.uint8, device="cpu")
            for work in plan.works:
                if work.kind == "compile":
                    categories[work.row_start:work.row_end] = 1
            variants = []
            cu_q, _ = metadata.pic_redknot_cu_seqlens
            for has_zoff in (False, True):
                if has_zoff:
                    for work in plan.works:
                        entry = hit_entries[work.request].get(work.span)
                        if work.kind != "compile" and entry is not None and entry.z_off:
                            categories[work.real_row_start:work.row_end] = 2
                groups_runs = []
                for lo, hi in zip(cu_q, cu_q[1:]):
                    group = categories[lo:hi]
                    boundaries = [0] + ((group[1:] != group[:-1]).nonzero(as_tuple=True)[0] + 1).tolist() + [hi-lo]
                    groups_runs.append(tuple((a, b, int(group[a])) for a, b in zip(boundaries, boundaries[1:]) if a < b))
                variants.append(tuple(groups_runs))
            metadata.pic_redknot_runs = tuple(variants)

    def _can_attend_checkpoint_selected(self, q, keys, values, layer, batch):
        meta = self.pic_forward_metadata
        if not (getattr(self, "_pic_row_cutoff", None) is not None and isinstance(batch.pic_algorithm, A3Algorithm)
                and layer.layer_id == 1 and q.is_cuda and q.shape[0] >= 8192
                and self.num_splits in (0, 1) and self.page_size == 1 and not self.has_swa
                and q.dtype == keys.dtype == values.dtype == torch.bfloat16
                and keys.shape == values.shape and keys.shape[1:] == (4, 128)
                and keys.stride()[1:] == values.stride()[1:] == (128, 1)
                and layer.tp_q_head_num == 32 and layer.tp_k_head_num == 4
                and layer.head_dim == layer.v_head_dim == 128 and layer.logit_cap == 0
                and layer.sliding_window_size <= 0 and batch.batch_size == 1
                and getattr(self.req_to_token_pool, "mamba_allocator", None) is None
                and meta.pic_gqa_page_table is not None and meta.pic_gqa_page_table.shape[0] == 1
                and meta.pic_gqa_page_table.shape[1] >= q.shape[0] == meta.pic_max_seqlen_q
                and meta.pic_local_kv_slots is None
                and all(work.kind == "score" for work in batch.pic_segment_forward.works)
                and not torch._dynamo.is_compiling()):
            return False
        from nebula.integrations.sglang.execution.token_selection import _can_graph_select_before_ffn

        runner = self._model_runner
        decoder = runner.model.model.layers[layer.layer_id]
        # Dropped Q rows must not affect retained rows through activation quantization.
        return (_can_graph_select_before_ffn(decoder, batch.pic_algorithm, runner.server_args)
                and decoder.self_attn.o_proj.quant_config is decoder.mlp.experts.quant_config)

    def _forward_extend_pic_gqa(self, q, k, v, layer, forward_batch, save_kv_cache):
        """Reuse the PIC RoPE plan with ordinary MHA/GQA K/V buffers."""
        selection = getattr(forward_batch, "pic_token_selection", None)
        checkpoint = selection is not None and layer.layer_id == selection.layer_id
        if checkpoint:
            from nebula.integrations.sglang.execution.token_selection import score_token_selection

            selection.compact = None
            score_token_selection(layer, q.view(-1, layer.tp_q_head_num, layer.head_dim), forward_batch,
                                  k.view(-1, layer.tp_k_head_num, layer.head_dim))
        meta = self.pic_forward_metadata
        out = getattr(forward_batch, "_attn_output", None)
        if out is not None:
            out = out.view(-1, layer.tp_q_head_num, layer.v_head_dim)[:q.shape[0]]
        pool = self.token_to_kv_pool
        if save_kv_cache:
            pool.set_kv_buffer(
                layer, forward_batch.out_cache_loc, k, v, layer.k_scale, layer.v_scale,
            )
        kbuf, vbuf = pool.get_kv_buffer(layer.layer_id)
        while True:
            split = (meta.pic_selected_prefix is not None and layer.sliding_window_size <= 0 and q.is_cuda
                     and (meta.pic_gqa_page_table is not None or q.dtype == torch.bfloat16))
            direct_paged = ((meta.pic_gqa_page_table is not None or split)
                    and kbuf.ndim == vbuf.ndim == 3
                    and kbuf.stride(-1) == vbuf.stride(-1) == 1
                    and kbuf.dtype == vbuf.dtype == q.dtype
                    and q.dtype in (torch.float16, torch.bfloat16))
            if ((direct_paged and split) or meta.pic_selected_prefix is None
                    or meta.pic_cu_seqlens_q is not None):
                break
            self._init_segment_metadata(forward_batch, meta, q.device, complete=True)
        local_k = kbuf[meta.pic_local_kv_slots] if meta.pic_local_kv_slots is not None and not direct_paged else None
        local_v = vbuf[meta.pic_local_kv_slots] if meta.pic_local_kv_slots is not None and not direct_paged else None
        fused_rotary = (
            kbuf.is_cuda and kbuf.ndim == vbuf.ndim == 3
            and kbuf.is_contiguous() and vbuf.is_contiguous()
            and kbuf.dtype == vbuf.dtype
            and kbuf.dtype in (torch.bfloat16, torch.float16, torch.float32)
        )
        rotary_cache = meta.pic_rotary_cache if fused_rotary else None
        # Publish misses in segment-local RoPE coordinates; private slots keep
        # real positions so the normal decode path can consume them unchanged.
        if meta.pic_pub_source_slot is not None:
            slots = meta.pic_pub_source_slot
            public_k = _pic_rotate(
                kbuf[slots], layer.rotary_emb, meta.pic_pub_seg_start_pos,
                inverse=True, fused=fused_rotary, rotary_cache=rotary_cache,
            )
            pool.set_kv_buffer(layer, meta.pic_pub_target_slot, public_k, vbuf[slots])
        if meta.pic_hit_priv is not None:
            restored = False
            # Published cold sources and warm sources are disjoint from private destinations.
            if (fused_rotary and not meta.pic_hit_may_alias
                    and forward_batch.pic_algorithm.settings.position_correction):
                from nebula.integrations.sglang.attention.rotary import copy_rope_kv

                cos, sin = _pic_cos_sin(layer.rotary_emb, meta.pic_hit_new_pos, False, rotary_cache)
                restored = copy_rope_kv(kbuf, vbuf, meta.pic_hit_pub, meta.pic_hit_priv,
                                        cos, sin, layer.rotary_emb.is_neox_style)
            if not restored:
                hit_k = _pic_rotate(
                    kbuf[meta.pic_hit_pub], layer.rotary_emb, meta.pic_hit_new_pos,
                    fused=fused_rotary, rotary_cache=rotary_cache,
                ) if forward_batch.pic_algorithm.settings.position_correction else kbuf[meta.pic_hit_pub]
                pool.set_kv_buffer(layer, meta.pic_hit_priv, hit_k, vbuf[meta.pic_hit_pub])
        if checkpoint and self._can_attend_checkpoint_selected(q, kbuf, vbuf, layer, forward_batch):
            from .selected_prefix import _row_cutoff_layout, attend_checkpoint_selected
            from nebula.integrations.sglang.execution.segment_forward import select_segment_forward

            plan, rows = select_segment_forward(forward_batch.pic_segment_forward, selection.selected)
            selection.compact = plan, rows
            if 1024 <= rows.numel() < q.shape[0]:
                slots = meta.pic_gqa_page_table[0]
                ends = [p + 1 for work in plan.works for p in work.real_positions]
                layout = _row_cutoff_layout(ends, slots.numel(), q.device)
                if layout is not None:
                    output = attend_checkpoint_selected(self._pic_row_cutoff, q.view(-1, 32, 128),
                                                        kbuf, vbuf, slots, rows, layout, layer.scaling, out)
                    return output.reshape(q.shape[0], -1)
        if direct_paged and split:
            from .selected_prefix import attend_selected_prefix

            plan = meta.pic_selected_prefix
            width = plan.prefix_table.shape[1]
            long_context = q.shape[0] >= 1024 and width >= 8192
            mid_or_long = q.shape[0] >= 320 and width >= 2048
            short_row_cutoff = q.shape[0] < 320 and width < 2048 and plan.row_cutoff is not None
            warm_mha = (
                (mid_or_long or short_row_cutoff)
                and plan.prefix_table.shape[0] == 1
                and q.dtype == kbuf.dtype == vbuf.dtype == torch.bfloat16
                and layer.head_dim == layer.v_head_dim == 128 and layer.logit_cap == 0
                and layer.tp_q_head_num == 32 and layer.tp_k_head_num == 4
                and torch.cuda.get_device_capability(q.device)[0] == 9
                and getattr(self.req_to_token_pool, "mamba_allocator", None) is None
                and meta.pic_local_kv_slots is None
                and not any(work.kind in ("compile", "score") for work in forward_batch.pic_segment_forward.works)
            )
            output = attend_selected_prefix(
                self.flash_attn_with_kvcache, plan,
                q.view(-1, layer.tp_q_head_num, layer.head_dim), kbuf, vbuf, layer,
                self.num_splits, out,
                varlen_flash=self.flash_attn_varlen_func if (
                    warm_mha and long_context and (
                        isinstance(forward_batch.pic_algorithm, A3Algorithm)
                        or (isinstance(forward_batch.pic_algorithm, CacheBlendAlgorithm)
                            and getattr(self, "_pic_tail_fine_supported", False) and self.num_splits in (0, 1))
                    )
                ) else None,
                tail_fine=warm_mha and mid_or_long and getattr(self, "_pic_tail_fine_supported", False),
                row_cutoff=getattr(self, "_pic_row_cutoff", None) if (
                    warm_mha and selection is not None and layer.layer_id > selection.layer_id
                ) else None,
                row_cutoff_fp8=long_context,
                bitmap_tail=getattr(self, "_pic_bitmap_tail", None) if (
                    warm_mha and mid_or_long and not long_context
                    and isinstance(forward_batch.pic_algorithm, A3Algorithm)
                ) else None,
            )
            return output.reshape(-1, layer.tp_q_head_num * layer.v_head_dim)
        if direct_paged:
            settings = forward_batch.pic_algorithm.settings
            if (isinstance(settings, EPICSetting) and settings.dummy_tokens == 0
                    and settings.dummy_content is None and layer.layer_id >= 2
                    and forward_batch.batch_size == 1 and meta.pic_local_kv_slots is None
                    and meta.pic_k_gather_index is None and q.is_cuda
                    and q.shape[0] >= 1024 and meta.pic_kv_gather_slots.numel() >= 8192
                    and q.dtype == kbuf.dtype == vbuf.dtype == torch.bfloat16
                    and layer.head_dim == layer.v_head_dim == 128 and layer.logit_cap == 0
                    and layer.tp_q_head_num == 32 and layer.tp_k_head_num == 4
                    and layer.sliding_window_size <= 0 and not getattr(self, "has_swa", True)
                    and getattr(self.req_to_token_pool, "mamba_allocator", None) is None
                    and torch.cuda.get_device_capability(q.device)[0] == 9):
                from .indexed_fp8 import prepare_fp8_qkv

                (fp8_q, fp8_k, fp8_v), scales = prepare_fp8_qkv(q.view(-1, 32, 128), kbuf, vbuf, meta.pic_kv_gather_slots)
                batch = meta.pic_cu_seqlens_q.numel() - 1
                descales = [s.expand(batch, 4) for s in scales]
                output = self.flash_attn_varlen_func(
                    q=fp8_q, k=fp8_k, v=fp8_v,
                    cu_seqlens_q=meta.pic_cu_seqlens_q, cu_seqlens_k=meta.pic_cu_seqlens_k,
                    seqused_k=meta.pic_cache_seqlens, max_seqlen_q=meta.pic_max_seqlen_q,
                    max_seqlen_k=meta.pic_kv_gather_slots.numel(),
                    q_descale=descales[0], k_descale=descales[1], v_descale=descales[2],
                    softmax_scale=layer.scaling, causal=True, softcap=0.0,
                    num_splits=self.num_splits, out=out,
                )
                return output.reshape(-1, layer.tp_q_head_num * layer.v_head_dim)
            # Eligible local pages remain unchanged; global groups read restored private KV.
            output = self.flash_attn_with_kvcache(
                q=q.view(-1, layer.tp_q_head_num, layer.head_dim),
                k_cache=kbuf.unsqueeze(1), v_cache=vbuf.unsqueeze(1),
                page_table=meta.pic_gqa_page_table, cache_seqlens=meta.pic_cache_seqlens,
                cu_seqlens_q=meta.pic_cu_seqlens_q, max_seqlen_q=meta.pic_max_seqlen_q,
                softmax_scale=layer.scaling, causal=True, softcap=layer.logit_cap,
                window_size=(layer.sliding_window_size, 0) if layer.sliding_window_size > 0 else (-1, -1),
                num_splits=self.num_splits,
                out=out,
            )
            return output.reshape(-1, layer.tp_q_head_num * layer.v_head_dim)
        keys, values = kbuf[meta.pic_kv_gather_slots], vbuf[meta.pic_kv_gather_slots]
        if local_k is not None:
            keys = torch.cat([local_k, keys]) if keys.numel() else local_k
            values = torch.cat([local_v, values]) if values.numel() else local_v
        output = self._pic_attention(q.view(-1, layer.tp_q_head_num, layer.head_dim), keys, values, layer, meta, out=out)
        return output.reshape(-1, layer.tp_q_head_num * layer.v_head_dim)

    def _pic_attention(self, q, k, v, layer, metadata, out=None):
        window = getattr(layer, "sliding_window_size", -1)
        options = dict(softmax_scale=layer.scaling, causal=True,
                       softcap=layer.logit_cap, num_splits=self.num_splits,
                       window_size=(window, 0) if window > 0 else (-1, -1))
        if metadata.pic_dense_q_index is not None:
            dense_q = q.new_zeros((k.shape[0], *q.shape[1:]))
            dense_q.index_copy_(0, metadata.pic_dense_q_index, q)
            output = self.flash_attn_varlen_func(
                q=dense_q,k=k,v=v,
                cu_seqlens_q=metadata.pic_cu_seqlens_q,cu_seqlens_k=metadata.pic_cu_seqlens_k,
                max_seqlen_q=metadata.pic_max_seqlen_q,max_seqlen_k=metadata.pic_max_seqlen_k,
                **options,
            )
            return output[metadata.pic_dense_q_index]
        if metadata.pic_page_table is not None:
            # SM90 paged attention uses equal physical QK/V dimensions.
            width = next((dim for dim in (64, 128, 256) if dim >= max(q.shape[-1], v.shape[-1])), None)
            if width is None:
                raise ValueError("PIC paged attention requires head dimensions <= 256")
            q_pad = torch.nn.functional.pad(q, (0, width-q.shape[-1]))
            k_pad = torch.nn.functional.pad(k, (0, width-k.shape[-1]))
            v_pad = torch.nn.functional.pad(v, (0, width-v.shape[-1]))
            output = self.flash_attn_with_kvcache(
                q=q_pad.contiguous(),
                k_cache=k_pad.contiguous().view(-1, _PIC_SCRATCH_PAGE_SIZE, *k_pad.shape[1:]),
                v_cache=v_pad.contiguous().view(-1, _PIC_SCRATCH_PAGE_SIZE, *v_pad.shape[1:]),
                page_table=metadata.pic_page_table,
                cache_seqlens=metadata.pic_cache_seqlens,
                cu_seqlens_q=metadata.pic_cu_seqlens_q,
                max_seqlen_q=metadata.pic_max_seqlen_q, **options,
            )
            return output[..., :v.shape[-1]]
        index = metadata.pic_k_gather_index
        if index is None:
            options["seqused_k"] = metadata.pic_cache_seqlens
        return self.flash_attn_varlen_func(
            q=q, k=k if index is None else k[index], v=v if index is None else v[index],
            cu_seqlens_q=metadata.pic_cu_seqlens_q, cu_seqlens_k=metadata.pic_cu_seqlens_k,
            max_seqlen_q=metadata.pic_max_seqlen_q, max_seqlen_k=metadata.pic_max_seqlen_k,
            out=out,
            **options,
        )

    def _prepare_pic_mla_kv(self, q, layer, forward_batch):
        metadata = self.pic_forward_metadata
        fused_rotary = q.is_cuda and layer.rotary_emb is not None and q.dtype in (
            torch.bfloat16, torch.float16, torch.float32
        )
        rotary_cache = metadata.pic_rotary_cache if fused_rotary else None

        # Phase A: segment-anchored public write for cacheable local-miss segments.
        if metadata.pic_pub_source_slot is not None:
            kv_a_pub, k_pe_fresh = self.token_to_kv_pool.get_mla_kv_buffer(
                layer, metadata.pic_pub_source_slot, q.dtype
            )
            k_pe_pub = _pic_rotate(
                k_pe_fresh, layer.rotary_emb, metadata.pic_pub_seg_start_pos,
                inverse=True, fused=fused_rotary, rotary_cache=rotary_cache,
            )
            self.token_to_kv_pool.set_mla_kv_buffer(
                layer, metadata.pic_pub_target_slot, kv_a_pub, k_pe_pub
            )

        # Phase B: rerotate cached segment-anchored hit K to real position.
        if metadata.pic_hit_priv is not None:
            pool = self.token_to_kv_pool
            if (fused_rotary and not metadata.pic_hit_may_alias
                    and get_parallel().attn_dcp_size == 1
                    and not getattr(pool, "requires_physical_write_loc", False)
                    and forward_batch.pic_algorithm.settings.position_correction
                    and getattr(pool, "store_dtype", None) == q.dtype
                    and getattr(pool, "kv_lora_rank", None) == 512
                    and getattr(pool, "qk_rope_head_dim", None) == 64):
                raw = pool.get_key_buffer(layer.layer_id)
                if type(raw) is torch.Tensor and raw.dtype == q.dtype and raw.shape[1:] == (1, 576):
                    from nebula.integrations.sglang.attention.rotary import copy_rope_kv

                    cos, sin = _pic_cos_sin(layer.rotary_emb, metadata.pic_hit_new_pos, False, rotary_cache)
                    if copy_rope_kv(raw[..., 512:], raw[..., :512], metadata.pic_hit_pub,
                                    metadata.pic_hit_priv, cos, sin, layer.rotary_emb.is_neox_style):
                        return
            kv_a_hit, k_pe_hit_pub = self.token_to_kv_pool.get_mla_kv_buffer(
                layer, metadata.pic_hit_pub, q.dtype
            )
            k_pe_hit_real = _pic_rotate(
                k_pe_hit_pub, layer.rotary_emb, metadata.pic_hit_new_pos,
                fused=fused_rotary, rotary_cache=rotary_cache,
            ) if forward_batch.pic_algorithm.settings.position_correction else k_pe_hit_pub
            self.token_to_kv_pool.set_mla_kv_buffer(
                layer, metadata.pic_hit_priv, kv_a_hit, k_pe_hit_real
            )

    def _forward_extend_pic_mla(
        self,
        q: torch.Tensor,
        layer: RadixAttention,
        forward_batch: ForwardBatch,
    ) -> torch.Tensor:
        """Run expanded MLA attention for the active SegmentForward rows."""
        metadata = self.pic_forward_metadata
        local_k = local_v = None
        if metadata.pic_local_kv_slots is not None:
            kv_a,k_pe = self.token_to_kv_pool.get_mla_kv_buffer(layer,metadata.pic_local_kv_slots,q.dtype)
            local_k,local_v = self._pic_decompress_mla(layer,kv_a,k_pe,forward_batch)
        self._prepare_pic_mla_kv(q, layer, forward_batch)

        # Phase C: global cross-segment causal attention at real position.
        if metadata.pic_kv_gather_slots.numel():
            kv_a_all, k_pe_all = self.token_to_kv_pool.get_mla_kv_buffer(
                layer, metadata.pic_kv_gather_slots, q.dtype
            )
            k_all, v_all = self._pic_decompress_mla(layer, kv_a_all, k_pe_all, forward_batch)
            if local_k is not None:
                k_all, v_all = torch.cat([local_k, k_all]), torch.cat([local_v, v_all])
        else:
            k_all, v_all = local_k, local_v

        if forward_batch.pic_algorithm.settings.correction_kind == "head":
            k_flat = k_all.index_select(0, metadata.pic_k_gather_index)
            v_flat = v_all.index_select(0, metadata.pic_k_gather_index)
            return self._forward_extend_pic_redknot_head_split(
                q, k_flat, v_flat, layer, metadata, forward_batch
            )

        return self._pic_attention(q, k_all, v_all, layer, metadata)

    def _pic_decompress_mla(self, layer, kv_a, k_pe, forward_batch):
        return _decompress_mla_kv(
            layer, kv_a.squeeze(1), k_pe, forward_batch,
            num_heads=layer.tp_q_head_num, concat_k=layer.concat_and_cast_mha_k,
        )

    def _forward_extend_pic_redknot_head_split(
        self,
        q: torch.Tensor,
        k_flat: torch.Tensor,
        v_flat: torch.Tensor,
        layer: RadixAttention,
        metadata: FlashAttentionPICMetadata,
        forward_batch: ForwardBatch,
    ) -> torch.Tensor:
        """RedKnot head-aware attention (see docs/algorithms.md#redknot).

        Uses the same
        `q`/`k_flat`/`v_flat` the dense path above would feed to
        `flash_attn_varlen_func`, but split per (varlen row-group, head) —
        global/dense heads get this layer's normal dense causal attention
        over `k_flat`/`v_flat` (this forward's real recompute — every hit
        segment is a fresh row-group now, see `_init_segment_metadata`);
        local heads either fill straight from z_off (skipping the attention
        op entirely for those rows — see the skip-hit-rows block below) or,
        when z_off isn't available for this forward, fall back to the
        window+sink kernel over `k_flat_local`/`v_flat_local` (the offline
        KV spliced back in for hit rows).

        `k_flat`/`v_flat` are NOT a single dense `[total_len, ...]` view: each
        varlen row-group (a `pic_cu_seqlens_q`/`pic_cu_seqlens_k` row — see
        `_init_segment_metadata`, which already
        merges every touching fresh sub-range for a request into one group) has
        its own `[0, group_end)` key slice concatenated in. So this loops per
        group (there is usually only one per request under RedKnot, since
        every segment is fresh and hence touching) and, within each group,
        slices `q`'s own `n` fresh rows against that group's own
        `[0, group_end)` keys. The RedKnot kernels right-align queries to their
        causal KV context when there are fewer queries than keys."""
        from nebula.integrations.sglang.attention.redknot import (
            windowed_attention_with_sink,
            causal_attention,
        )

        head_correction = forward_batch.pic_algorithm
        parallel = get_parallel()
        local_idx, other_idx = head_correction.head_indices(
            layer.layer_id, tp_rank=parallel.attn_tp_rank, tp_size=parallel.attn_tp_size,
        )

        # Cacheable misses need dense attention for the published local-head output.
        # Hits with z_off reuse it. Other rows compute window-and-sink attention.
        dense_row_idx = metadata.pic_redknot_dense_row_idx
        zoff_row_idx = metadata.pic_redknot_zoff_row_idx
        zoff_layer = None
        if zoff_row_idx is not None:
            zoff_all = getattr(metadata, "pic_redknot_zoff", None)
            zoff_layer = zoff_all.get(layer.layer_id) if zoff_all else None
        has_zoff = zoff_layer is not None
        li_t = None
        if local_idx:
            li_t = torch.as_tensor(local_idx, dtype=torch.long, device=q.device)

        # The offline-KV splice only feeds the window+sink fallback for hit
        # rows WITHOUT z_off — skip it whenever z_off covers every hit row.
        k_flat_local, v_flat_local = k_flat, v_flat
        row_idx = metadata.pic_redknot_local_row_idx
        need_splice = local_idx and row_idx is not None and (not has_zoff or metadata.pic_redknot_partial_zoff)
        if need_splice:
            kv_a_local, k_pe_local_pub = self.token_to_kv_pool.get_mla_kv_buffer(
                layer, metadata.pic_redknot_local_pub, q.dtype
            )
            k_pe_local_real = _pic_rotate(
                k_pe_local_pub, layer.rotary_emb, metadata.pic_redknot_local_new_pos
            )
            k_local, v_local = self._pic_decompress_mla(
                layer, kv_a_local, k_pe_local_real, forward_batch
            )
            k_flat_local = k_flat.clone()
            v_flat_local = v_flat.clone()
            k_flat_local[row_idx] = k_local
            v_flat_local[row_idx] = v_local

        cu_q, cu_k = metadata.pic_redknot_cu_seqlens
        assert len(cu_q) == len(cu_k), (
            "pic_cu_seqlens_q/k must have one boundary per varlen row-group "
            f"plus one, got {len(cu_q)} vs {len(cu_k)}"
        )

        out = q.new_empty(q.shape[0], q.shape[1], layer.v_head_dim)
        if local_idx:
            window, sink = head_correction.local_window_and_sink(layer.layer_id)
        for g in range(len(cu_q) - 1):
            q_lo, q_hi = cu_q[g], cu_q[g + 1]
            k_lo, k_hi = cu_k[g], cu_k[g + 1]
            if q_lo == q_hi:
                continue
            q_g = q[q_lo:q_hi]
            if other_idx:
                k_g = k_flat[k_lo:k_hi]
                v_g = v_flat[k_lo:k_hi]
                out[q_lo:q_hi, other_idx, :] = causal_attention(
                    q_g[:, other_idx, :], k_g[:, other_idx, :], v_g[:, other_idx, :],
                    layer.scaling,
                )
            if not local_idx:
                continue

            n = q_hi - q_lo
            # This group's own absolute start position — needed to derive
            # each row's TRUE causal position (a row NOT at the group's own
            # tail must NOT see the group's later rows, or it'd violate
            # causality).
            g_start = (k_hi - k_lo) - n

            # NOTE: an earlier version of this loop tried to fuse the dense
            # + window+sink runs into ONE `custom_mask` call spanning the
            # group's whole `[0, k_hi-k_lo)` key range, to cut kernel launches
            # further. Measured regression:
            # TTFT got WORSE (1.09s -> 1.37s), because `custom_mask` has no
            # way to know the mask is a sliding window — it forces a DENSE
            # QK^T over the full key range then masks afterward, whereas
            # flashinfer's native `window_left` (inside
            # `windowed_attention_with_sink`) skips the out-of-window blocks
            # entirely. Trading kernel-launch count for ~18x more actual
            # attention FLOPs (window=512 vs. ~9k-token context) is a bad
            # trade, so this stays run-by-run, dispatching to
            # `causal_attention`/`windowed_attention_with_sink` per category
            # run — the only kept optimization from that attempt is z_off
            # rows still being skipped entirely (never computed then
            # discarded), which this run-splitting already gave for free.
            for run_start, run_end, c in metadata.pic_redknot_runs[has_zoff][g]:
                if c == 2:
                    continue  # z_off-covered — filled after the loop
                k_end = k_lo + g_start + run_end  # right-aligned k range
                q_run = q[q_lo + run_start : q_lo + run_end]
                if c == 1:
                    # dense (cacheable-miss) — always over fresh k_flat/v_flat,
                    # never the splice (nothing cached yet for this segment).
                    out[q_lo + run_start : q_lo + run_end, local_idx, :] = causal_attention(
                        q_run[:, local_idx, :],
                        k_flat[k_lo:k_end][:, local_idx, :],
                        v_flat[k_lo:k_end][:, local_idx, :],
                        layer.scaling,
                    )
                else:  # c == 0, window+sink default
                    out[q_lo + run_start : q_lo + run_end, local_idx, :] = windowed_attention_with_sink(
                        q_run[:, local_idx, :],
                        k_flat_local[k_lo:k_end][:, local_idx, :],
                        v_flat_local[k_lo:k_end][:, local_idx, :],
                        layer.scaling, window, sink,
                    )

        # ── z_off fill: local-head output for every z_off-covered row
        # (docs/algorithms.md#redknot).
        # Unconditional on `has_zoff` alone — covers rows the loop above
        # skipped computing (the whole point). ──
        if has_zoff:
            zoff_gpu = zoff_layer.to(out.device, non_blocking=True)
            out[zoff_row_idx[:, None], li_t[None, :], :] = zoff_gpu

        # Publication slices these CPU captures in the request's logical coordinates.
        if local_idx and dense_row_idx is not None:
            logical_outputs = {}
            for work in forward_batch.pic_segment_forward.works:
                if work.kind != "compile":
                    continue
                logical = logical_outputs.get(work.request)
                if logical is None:
                    req = forward_batch.pic_reqs[work.request]
                    if getattr(req, "pic_zoff_cap", None) is None:
                        req.pic_zoff_cap = {}
                    logical = torch.empty(
                        (len(req.get_fill_ids()), len(local_idx), out.shape[-1]),
                        dtype=out.dtype, device="cpu",
                    )
                    logical_outputs[work.request] = logical
                    req.pic_zoff_cap[layer.layer_id] = logical
                start, end = work.span
                logical[start:end] = out[work.real_row_start:work.row_end][:, local_idx, :].detach().cpu()
        return out


class FlashAttentionPICBackend(FlashAttentionPICMixin, NativeFlashAttentionBackend):
    def __init__(self, model_runner, *args, **kwargs):
        super().__init__(model_runner, *args, **kwargs)
        self._model_runner = model_runner
        capability = getattr(torch.ops.sgl_kernel, "supports_fa3_sparse_mask", None)
        self._pic_tail_fine_supported = self.fa_impl_ver == 3 and capability is not None and capability.default()
        self._pic_row_cutoff = None
        self._pic_bitmap_tail = None
        if (self.fa_impl_ver == 3 and getattr(getattr(model_runner, "server_args", None), "tp_size", None) == 1
                and torch.cuda.get_device_capability(model_runner.gpu_id) == (9, 0)):
            from .selected_prefix import load_bitmap_tail, load_rowcut

            self._pic_row_cutoff = load_rowcut()
            self._pic_bitmap_tail = load_bitmap_tail()
        self._pic_shared_read_ready = False
        self._pic_shared_read_batch = None

    def prepare_prefill_shared_read_snapshot(self, forward_batch, *, num_qo_tokens):
        self._pic_shared_read_ready = False
        from sglang.srt.environ import envs

        if (not envs.SGLANG_ENABLE_PREFILL_WAR_READ_DONE.get()
                or envs.SGLANG_FORCE_COARSE_WAR_BARRIER.get()):
            return
        from sglang.srt.disaggregation.utils import DisaggregationMode
        from sglang.srt.mem_cache.memory_pool import MHATokenToKVPool
        from sglang.srt.runtime_context import get_disagg, get_exec, get_schedule

        runner = self._model_runner
        parallel = get_parallel()
        pool = self.token_to_kv_pool
        if not (
            forward_batch.forward_mode == ForwardMode.EXTEND
            and getattr(self, "_pic_shared_read_batch", None) is forward_batch
            and type(self.pic_forward_metadata) is FlashAttentionPICMetadata
            and getattr(forward_batch, "pic_segment_forward", None) is not None
            and getattr(forward_batch, "pic_algorithm", None) is not None
            and forward_batch.pic_algorithm.settings.correction_kind == "range"
            and getattr(forward_batch, "pic_token_selection", None) is None
            and num_qo_tokens >= forward_batch.input_ids.numel()
            and forward_batch.input_ids.is_cuda
            and runner.attn_backend is self and not runner.is_draft_worker
            and not get_schedule().disable_overlap_schedule
            and runner.spec_algorithm.is_none()
            and get_exec().dllm.dllm_algorithm is None
            and not runner.model_config.is_encoder_decoder
            and parallel.pp_size == parallel.attn_cp_size == parallel.attn_dcp_size == 1
            and DisaggregationMode(get_disagg().disaggregation_mode) == DisaggregationMode.PREFILL
            and type(pool) is MHATokenToKVPool
            and pool.dtype in (torch.float16, torch.bfloat16)
            and not pool.post_capture_active and not pool.use_hnd
            and pool.layer_transfer_counter is None
            and getattr(self.req_to_token_pool, "mamba_allocator", None) is None
            and not self.kv_index_translator.is_translating
            and self.kv_cache_dtype in (torch.float16, torch.bfloat16)
            and self.fa_impl_ver == 3 and not self.use_mla and not self.use_sliding_window_kv_pool
            and self.can_run_prefill_cuda_graph(forward_batch)
            and not getattr(forward_batch, "can_run_tbo", False)
            and not getattr(forward_batch, "full_prefill_cuda_graph_capture", False)
            and not torch.cuda.is_current_stream_capturing()
        ):
            return
        # Metadata construction has copied req->KV rows into private gather/page
        # tables on this stream. Late raw-KV reads retain their request/cache holds.
        self._pic_shared_read_ready = True

    def shared_read_ends(self, fm):
        if fm == ForwardMode.EXTEND and getattr(self, "_pic_shared_read_ready", False):
            return SharedReadEnds.PRE_REPLAY
        return super().shared_read_ends(fm)

    def can_run_prefill_cuda_graph(self, forward_batch):
        if getattr(forward_batch, "pic_segment_forward", None) is None:
            return True
        # Body graphs keep PIC attention eager; token selection joins two token buckets.
        return not (
            self.use_captured_forward_metadata_for_breakable_cuda_graph
            or check_cuda_graph_backend(Phase.PREFILL, Backend.FULL)
            or forward_batch.pic_algorithm.settings.correction_kind == "head"
            or (forward_batch.pic_algorithm.settings.correction_kind == "token" and (
                self.use_mla or not check_cuda_graph_backend(Phase.PREFILL, Backend.BREAKABLE)
            ))
            or self.use_mla and (
                check_cuda_graph_backend(Phase.PREFILL, Backend.TC_PIECEWISE)
                or getattr(forward_batch, "can_run_tbo", False)
            )
        )

    def init_forward_metadata_out_graph(self, forward_batch: ForwardBatch, in_capture=False):
        self._pic_shared_read_ready = False
        self._pic_shared_read_batch = None
        if getattr(forward_batch, "pic_segment_forward", None) is not None:
            return self.init_forward_metadata(forward_batch)
        self.pic_forward_metadata = None
        return super().init_forward_metadata_out_graph(forward_batch, in_capture=in_capture)

    def init_forward_metadata(self, forward_batch: ForwardBatch):
        self._pic_shared_read_ready = False
        self._pic_shared_read_batch = None
        if getattr(forward_batch, "pic_segment_forward", None) is not None:
            self.pic_forward_metadata = FlashAttentionPICMetadata()
            self._init_segment_metadata(forward_batch, self.pic_forward_metadata,
                                        forward_batch.seq_lens.device)
            self._pic_shared_read_batch = forward_batch
            return
        self.pic_forward_metadata = None
        return super().init_forward_metadata(forward_batch)

    def forward_extend(
        self,
        q: torch.Tensor,
        k: torch.Tensor,
        v: torch.Tensor,
        layer: RadixAttention,
        forward_batch: ForwardBatch,
        save_kv_cache=True,
        q_rope: Optional[torch.Tensor] = None,
        k_rope: Optional[torch.Tensor] = None,
        sinks: Optional[torch.Tensor] = None,
        **kwargs,
    ):
        if (getattr(forward_batch, "pic_algorithm", None) is not None
                and getattr(forward_batch, "pic_segment_forward", None) is not None):
            if not self.use_mla:
                return self._forward_extend_pic_gqa(q, k, v, layer, forward_batch, save_kv_cache)
            # DeepSeek's expanded MHA route has already stored compressed KV.
            if not save_kv_cache:
                return self._forward_extend_pic_mla(q, layer, forward_batch)

        # Native hot MLA already has the restored KV from storage allocation.
        return super().forward_extend(
            q, k, v, layer, forward_batch, save_kv_cache,
            q_rope=q_rope, k_rope=k_rope, sinks=sinks, **kwargs,
        )


def get_native_pic_backend(model_runner):
    current = getattr(model_runner,"attn_backend",None)
    prefill = getattr(current, "prefill_backend", current)
    if isinstance(prefill, FlashAttentionPICMixin):
        return prefill
    backend = getattr(model_runner, "_nebula_pic_backend", None)
    if backend is None:
        from sglang.srt.layers.attention.attention_registry import (
            ATTENTION_BACKENDS, get_device_capability,
        )

        # Other native backends still own dense checks/decode; PIC owns sparse KV reuse.
        name = "fa4" if get_device_capability()[0] >= 10 else "fa3"
        backend = model_runner._nebula_pic_backend = ATTENTION_BACKENDS[name](
            model_runner, backend_cls=FlashAttentionPICBackend,
        )
    return backend
