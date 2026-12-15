"""Physical forward rows for independent compilation and causal PIC linking.

Request coordinates stay logical. Dummy rows exist only in this execution view
and use separately owned temporary slots, never request-level or published KV.
"""
from __future__ import annotations

from array import array
from dataclasses import dataclass, replace

import torch

from nebula.integrations.sglang.serving.segments import segment_dummy_ids

from nebula.integrations.sglang.execution.segment_plan import (
    cache_only_compile_spans, cold_recompute_tokens, cold_seam_length, independent_hit_segments, scoring_suffix_start, segment_forward_rows,
)


@dataclass
class SegmentWork:
    request: int
    span: tuple[int, int]
    role: str
    local: bool
    kind: str
    row_start: int
    real_row_start: int
    row_end: int
    real_positions: tuple[int, ...]
    cache_only: bool = False


@dataclass
class SegmentForward:
    input_ids: torch.Tensor
    positions: torch.Tensor
    out_cache_loc: torch.Tensor
    extend_lengths: list[int]
    works: list[SegmentWork]


@dataclass(kw_only=True)
class PICForwardBatch:
    # PIC: None when PIC is disabled for this batch.
    pic_algorithm: object | None = None
    pic_segment_forward: SegmentForward | None = None
    pic_token_selection: object | None = None
    pic_reqs: list | None = None

    def init_pic_metadata(self, batch):
        from nebula.integrations.sglang.cache.picache import PICache

        cache = getattr(batch.tree_cache, "pic", batch.tree_cache)
        self.pic_algorithm = cache.algorithm if isinstance(cache, PICache) else None
        self.pic_reqs = batch.reqs if self.pic_algorithm is not None else None

    def init_pic_positions(self, batch, device):
        if self.pic_algorithm is not None and batch.reqs is not None:
            pic_pos_chunks = []
            for r in batch.reqs:
                pos = getattr(r, "pic_miss_token_positions", None)
                if pos is None:
                    pic_pos_chunks = None
                    break
                pic_pos_chunks.append(pos)
            if pic_pos_chunks:
                self.positions = torch.cat(pic_pos_chunks).to(
                    device, non_blocking=True
                )


def pic_rope_positions(positions, q, forward_batch):
    """Use PIC row positions when Qwen3.5 passes its mRoPE view to the layer."""
    fbp = getattr(forward_batch, "positions", None)
    if (
        getattr(forward_batch, "pic_algorithm", None) is not None
        and fbp is not None
        and fbp.shape[0] == q.shape[0]
    ):
        return fbp
    return positions


def linear_compute_rows(work, algorithm):
    """Physical ranges for the dummy, recomputed prefix, and remaining tokens."""
    assert work.kind != "score", "linear models do not use content selection"
    seam = 0
    if work.kind == "compile" and work.role == "chunk":
        start, end = work.span
        seam = cold_seam_length(algorithm, end - start, has_state=True)
    splits = (work.row_start, work.real_row_start, work.real_row_start + seam, work.row_end)
    return [(begin, end) for begin, end in zip(splits, splits[1:]) if begin < end]


def linear_segment_slots(req):
    """Logical spans in order with a physical state slot for each hit."""
    spans = [(start, end, req.pic_segment_entries[key].mamba_state_slot)
             for start, end, key in req.pic_hit_segments]
    spans.extend((start, end, None) for start, end in req.pic_miss_segments)
    return sorted(spans, key=lambda span: span[:2])


def _dense_score_forward(batch, forward_batch, logical_lengths, dummy_ids):
    """Build a warm scoring suffix from the request's native ID and slot buffers."""
    device = forward_batch.input_ids.device
    pool = batch.req_to_token_pool
    works, ranges, ids = [], [], []
    row = 0
    for index, (req, length) in enumerate(zip(batch.reqs, logical_lengths)):
        if not independent_hit_segments(req) or cache_only_compile_spans(req):
            return None
        start = scoring_suffix_start(req)
        if not 0 <= start < length <= pool.req_to_token.shape[1]:
            return None
        cursor = start
        seams = cold_recompute_tokens(req, getattr(forward_batch, "pic_algorithm", None),
            has_state=getattr(pool, "mamba_allocator", None) is not None)
        for span, role, local, kind, real, _ in segment_forward_rows(
            req, set(req.pic_miss_segments), seams, score_start=start, dummy_ids=dummy_ids,
        ):
            if kind != "score" or span[0] != cursor or span[1] <= cursor or real != range(*span):
                return None
            end = row + len(real)
            works.append(SegmentWork(index, span, role, local, kind, row, row, end, tuple(real)))
            row, cursor = end, span[1]
        if cursor != length:
            return None
        fill = req.get_fill_ids()
        if not isinstance(fill, array) or fill.typecode != "q" or len(fill) < length:
            return None
        # SGLang owns a fresh int64 array for this request's fill IDs.
        ids.append(torch.frombuffer(fill, dtype=torch.int64, count=length - start,
                                    offset=start * fill.itemsize))
        ranges.append((req.kv.req_pool_idx, start, length))
    if not ranges or len(ranges) != len(batch.reqs):
        return None
    positions = [torch.arange(start, end, device=device, dtype=torch.int64) for _, start, end in ranges]
    locations = [pool.req_to_token[slot, start:end] for slot, start, end in ranges]
    lengths = [end - start for _, start, end in ranges]
    for req in batch.reqs:
        req._pic_independent_compile_spans = set()
    if len(ranges) == 1:
        input_ids, pos = ids[0], positions[0]
        out = locations[0].to(dtype=forward_batch.out_cache_loc.dtype, copy=True)
    else:
        input_ids, pos = torch.cat(ids), torch.cat(positions)
        out = torch.cat(locations).to(forward_batch.out_cache_loc.dtype)
    return SegmentForward(input_ids.to(device=device, dtype=forward_batch.input_ids.dtype,
                                       non_blocking=True), pos, out, lengths, works)


def _standalone_scatter(batch, forward, lengths):
    # Each request is one isolated cold span. The scheduler already packed
    # the real tokens and their local positions. Only the publish slots differ.
    if (not batch.reqs or not getattr(batch.reqs[0], "pic_scatter_single_seg", False)
            or forward.extend_seq_lens_cpu != lengths or not forward.extend_prefix_lens_cpu
            or any(forward.extend_prefix_lens_cpu) or forward.positions is None
            or forward.input_ids.numel() != sum(lengths) or forward.positions.shape != forward.input_ids.shape
            or getattr(forward, "mrope_positions", None) is not None):
        return
    from nebula.integrations.sglang.serving.segments import resolve_segment_roles, seg_is_cacheable

    works, destinations = [], []
    at = 0
    for i, (req, n) in enumerate(zip(batch.reqs, lengths, strict=True)):
        span = (0, n)
        if (not getattr(req, "pic_scatter_single_seg", False) or not n
                or req.pic_segments != [span] or req.pic_miss_segments != [span]
                or req.pic_hit_segments or req.pic_hit_seam_positions
                or getattr(req, "_pic_home_fused_spans", None) or not seg_is_cacheable(req, 0)
                or req.pic_miss_token_positions is None or req.pic_miss_token_positions.numel() != n):
            return
        _, public, _ = req.pic_miss_segment_slots[span]
        if public is None or public.numel() != n:
            return
        destinations.append(public)
        works.append(SegmentWork(i, span, resolve_segment_roles(req)[0], True,
                                 "compile", at, at, at + n, tuple(range(n))))
        at += n
    for req, work in zip(batch.reqs, works):
        req._pic_independent_compile_spans = {work.span}
    slots = destinations[0] if len(destinations) == 1 else torch.cat(destinations)
    return SegmentForward(forward.input_ids, forward.positions, slots.to(forward.out_cache_loc.dtype),
                          lengths, works)


def build_segment_forward(batch, forward_batch, *, score_hits=False):
    """Compile misses locally; optionally score a dense link view before selection."""
    device = forward_batch.input_ids.device
    cache = getattr(batch.tree_cache, "pic", batch.tree_cache)
    dummy_ids = cache.dummy_token_ids
    tokens, positions, locations, works, lengths = [], [], [], [], []
    logical_lengths = forward_batch.seq_lens_cpu.tolist()
    if (not score_hits and not dummy_ids and getattr(getattr(cache, "algorithm", None), "name", None) == "epic"
            and not cache.algorithm.settings.has_recompute_budget):
        packed = _standalone_scatter(batch, forward_batch, logical_lengths)
        if packed is not None:
            return packed
    if score_hits:
        plan = _dense_score_forward(batch, forward_batch, logical_lengths, dummy_ids)
        if plan is not None:
            return plan
    for request_index, (req, logical_length) in enumerate(zip(batch.reqs, logical_lengths)):
        base = len(tokens)
        req._pic_independent_compile_spans = set()
        fill = req.get_fill_ids()
        misses = set(req.pic_miss_segments)
        seams = getattr(req, 'pic_hit_seam_positions', {})
        algorithm = getattr(forward_batch, "pic_algorithm", None)
        cold_seams = cold_recompute_tokens(req, algorithm,
            has_state=getattr(batch.req_to_token_pool, "mamba_allocator", None) is not None)
        row_slots = batch.req_to_token_pool.req_to_token[req.kv.req_pool_idx, :logical_length]
        covered = set()

        def add(span, role, kind, real_positions, dummy_ids=(), *, local, cache_only=False):
            if kind == 'compile':
                private, public, _ = req.pic_miss_segment_slots[span]
                workspace = req.pic_segment_workspace.get(span, private[:0])
                scratch = workspace[len(dummy_ids):]
                # Keep public KV separate from the link lane's private KV.
                write_real = public if public is not None else (scratch if scratch.numel() else private)
            else:
                selected = torch.tensor(real_positions, dtype=torch.int64, device='cpu').to(device, non_blocking=True)
                write_real = row_slots[selected].long()
            if dummy_ids:
                dummy_slots = workspace[:len(dummy_ids)]
                assert dummy_slots.numel() == len(dummy_ids), 'dummy allocation disagrees with execution'
                write_slots = torch.cat([dummy_slots, write_real])
            else:
                write_slots = write_real
            row_start = len(tokens)
            tokens.extend(dummy_ids)
            tokens.extend(fill[p] for p in real_positions)
            if kind == 'compile':
                req._pic_independent_compile_spans.add(span)
                positions.extend(range(len(dummy_ids) + len(real_positions)))
            else:
                positions.extend(real_positions)
            real_start = row_start + len(dummy_ids)
            covered.update(real_positions)
            works.append(SegmentWork(request_index, span, role, local, kind, row_start, real_start,
                                     len(tokens), real_positions, cache_only))
            locations.append(write_slots)

        for span, role in cache_only_compile_spans(req):
            add(span, role, "compile", tuple(range(*span)),
                segment_dummy_ids(dummy_ids, role, local=True),
                local=True, cache_only=True)

        score_start = scoring_suffix_start(req) if score_hits and independent_hit_segments(req) else None
        for span, role, local, kind, real_positions, dummy in segment_forward_rows(
            req, misses, cold_seams, score_start=score_start, dummy_ids=dummy_ids
        ):
            add(span, role, kind, tuple(real_positions), dummy, local=local)

        if score_start is not None:
            original_positions = range(score_start, logical_length)
        else:
            original_positions = {p for span in misses for p in range(*span)}
            original_positions.update(p for selected in seams.values() for p in selected)
        expected = (logical_length - score_start if score_start is not None
                    else forward_batch.extend_seq_lens_cpu[request_index])
        assert len(original_positions) == expected and covered.issuperset(original_positions), (
            'PIC real rows disagree with scheduler'
        )
        lengths.append(len(tokens)-base)
    return SegmentForward(
        torch.tensor(tokens, dtype=forward_batch.input_ids.dtype, device='cpu').to(device, non_blocking=True),
        torch.tensor(positions, dtype=torch.int64, device='cpu').to(device, non_blocking=True),
        torch.cat(locations).to(forward_batch.out_cache_loc.dtype),
        lengths, works,
    )


def segment_batch_view(model_runner, original, plan):
    """Change physical rows while retaining logical request/sequence ownership."""
    view = replace(original)
    bind_segment_forward(view, plan, model_runner.kv_index_translator)
    return view


def bind_segment_forward(batch, plan, translator):
    """Install a physical row layout, retaining request-level metadata."""
    unchanged = batch.input_ids is plan.input_ids and batch.positions is plan.positions
    batch.pic_segment_forward = plan
    batch.input_ids = plan.input_ids
    batch.positions = plan.positions
    batch.out_cache_loc = plan.out_cache_loc
    if unchanged and not batch.return_logprob:
        translator.bind_own_plan(batch)
        return
    batch.extend_seq_lens = torch.tensor(plan.extend_lengths, dtype=torch.int32, device='cpu').to(plan.input_ids.device, non_blocking=True)
    batch.extend_seq_lens_cpu = plan.extend_lengths
    batch.extend_prefix_lens = torch.zeros_like(batch.extend_prefix_lens)
    batch.extend_prefix_lens_cpu = [0] * len(plan.extend_lengths)
    mrope = getattr(batch, "mrope_positions", None)
    # Graph replay consumes mRoPE directly; equal row counts can still rebase positions.
    if mrope is not None:
        batch.mrope_positions = plan.positions.expand(mrope.shape[0], -1).contiguous()
    if batch.return_logprob:
        batch.extend_logprob_start_lens_cpu = plan.extend_lengths
    num_tokens = plan.positions.shape[0]
    batch.extend_num_tokens = num_tokens
    batch.extend_start_loc = torch.nn.functional.pad(
        batch.extend_seq_lens.cumsum(0, dtype=torch.int32)[:-1], (1, 0)
    )
    batch.global_num_token_non_padded_cpu = num_tokens
    if batch.global_num_token_non_padded is not None:
        batch.global_num_token_non_padded = torch.full_like(
            batch.global_num_token_non_padded, num_tokens
        )
    if batch.num_token_non_padded is not None:
        batch.num_token_non_padded = torch.full_like(batch.num_token_non_padded, num_tokens)
    # Native MHA dispatch selects these flags again for the new layout.
    batch.mha_one_shot = None
    batch.mha_return_lse = False
    batch.mha_one_shot_kv_indices = None
    batch.attn_attend_prefix_cache = None
    translator.bind_own_plan(batch)


def select_segment_forward(plan, selected_by_request):
    """Keep compilation lanes intact; trim the scoring lane to query/corrections."""
    tokens, works, lengths = [], [], [0]*len(plan.extend_lengths)
    for work in plan.works:
        if work.kind == "compile":
            rows = list(range(work.row_start,work.row_end))
            positions = work.real_positions
        else:
            selected = set(selected_by_request[work.request])
            keep = [i for i,p in enumerate(work.real_positions) if not work.local or p in selected]
            if not keep:
                continue
            rows = [work.real_row_start+i for i in keep]
            positions = tuple(work.real_positions[i] for i in keep)
        begin = len(tokens)
        tokens.extend(rows)
        dummy = work.real_row_start-work.row_start if work.kind == "compile" else 0
        works.append(replace(work,kind="compile" if work.kind == "compile" else "link",
                             row_start=begin,real_row_start=begin+dummy,row_end=len(tokens),
                             real_positions=positions))
        lengths[work.request] += len(rows)
    rows = torch.tensor(tokens, dtype=torch.int64, device="cpu").to(
        plan.input_ids.device, non_blocking=True,
    )
    return SegmentForward(plan.input_ids[rows],plan.positions[rows],plan.out_cache_loc[rows],
                          lengths,works), rows
