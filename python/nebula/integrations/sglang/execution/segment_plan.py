"""Prepare PIC execution reuse from borrowed, segment-aligned cache data."""
from __future__ import annotations

from typing import List, Optional, Sequence

import torch

from nebula.algorithms.interface import FullAttentionPIC, PICSetting
from nebula.integrations.sglang.cache.prefix_keys import RADIX_PREFIX_SEG0_HASH
from nebula.integrations.sglang.serving.segments import (
    resolve_segment_roles, seg_is_cacheable, segment_dummy_ids,
)


def independent_hit_segments(req):
    """A radix prefix is already contextual and is not an independent PIC hit."""
    return [hit for hit in (getattr(req,"pic_hit_segments",None) or ())
            if hit[2] != RADIX_PREFIX_SEG0_HASH]


def cold_seam_length(algorithm, length, *, has_state):
    # Recurrent composition requires one compiled interior token.
    return min(algorithm.cold_recompute_prefix_tokens(length), max(length - int(has_state), 0))


def cold_recompute_tokens(req, algorithm, *, has_state):
    """Choose cold seams on reusable segments that precede the final span."""
    if algorithm is None or not algorithm.settings.recompute_positions:
        return {}
    roles = resolve_segment_roles(req)
    misses = set(req.pic_miss_segments)
    # The final segment is always fresh for logits, so only reusable spans link.
    return {span: cold_seam_length(algorithm, span[1] - span[0], has_state=has_state)
            for i,(span,role) in enumerate(zip(req.pic_segments[:-1],roles[:-1]))
            if span in misses and seg_is_cacheable(req,i) and role == "chunk"}


def cache_only_compile_spans(req):
    """Preserve PC reuse while compiling transferred cold snapshots separately."""
    spans = getattr(req, "_pic_home_fused_spans", {})
    if not spans:
        return []
    # Cache-only compilations use a separate public allocation under the radix prefix.
    allocated = {span for span, (private, _, _) in
                 (getattr(req, "pic_miss_segment_slots", None) or {}).items()
                 if span in spans and private.numel() == 0}
    prefix = getattr(req, "uni_radix_prefix_len", 0)
    selected = allocated or {span for span in spans if span[1] <= prefix}
    if not selected:
        return []
    original = getattr(req, "pic_prebase_segments", None) or req.pic_segments
    roles = getattr(req, "pic_prebase_roles", None) or resolve_segment_roles(req)
    indices = {tuple(span): index for index, span in enumerate(original)}
    return [(span, roles[indices[span]]) for span in sorted(selected)]


def scoring_suffix_start(req):
    """Radix hits supply contextual KV to scoring without producing Q or writing KV."""
    return next((end for _, end, key in req.pic_hit_segments if key == RADIX_PREFIX_SEG0_HASH), 0)


def segment_forward_rows(req, misses, cold_seams, *, score_start, dummy_ids):
    """Describe physical rows without allocating a token or KV tensor."""
    hit_seams = getattr(req, "pic_hit_seam_positions", {})
    roles = getattr(req, "pic_segment_roles", None) or resolve_segment_roles(req)
    # Logical order keeps the last real token last for native logits.
    for index, (start, end) in enumerate(req.pic_segments):
        if start == end or (score_start is not None and end <= score_start):
            continue
        span = (start, end)
        role = roles[index]
        local = seg_is_cacheable(req, index)
        if local and span in misses:
            yield span, role, local, "compile", range(start, end), segment_dummy_ids(dummy_ids, role, local=local)
        if score_start is not None:
            yield span, role, local, "score", range(start, end), ()
        elif not local and span in misses:
            yield span, role, local, "link", range(start, end), ()
        elif cold_seams.get(span):
            yield span, role, local, "link", range(start, start + cold_seams[span]), ()
        elif hit_seams.get(span):
            yield span, role, local, "link", hit_seams[span], ()


def scores_independent_hits(req, settings):
    return (settings is not None and settings.correction_kind == "token"
            and settings.has_recompute_budget and bool(independent_hit_segments(req)))


def reset_reuse_plan(req, settings: PICSetting) -> None:
    """Clear recompute metadata before cache lookup, including failed lookups."""
    if settings.recompute_positions:
        req.pic_hit_seam_positions = {}


def prepare_reuse_plan(
    req,
    policy: FullAttentionPIC,
    cached_slots: Sequence[Optional[torch.Tensor]],
    *,
    has_state: bool = False,
    roles: Optional[Sequence[str]] = None,
) -> List[torch.Tensor]:
    """Set seam positions and return the slots reused without recompute.

    Inputs are borrowed from pinned entries, in ``req.pic_segments`` order;
    ``None`` marks a miss. This function neither allocates nor releases slots.
    """
    segments = req.pic_segments
    if roles is None:
        roles = resolve_segment_roles(req)

    is_redknot = policy.settings.correction_kind == "head"

    hit_slot_tensors: List[torch.Tensor] = []
    for i, slots in enumerate(cached_slots):
        if slots is None:
            continue
        start, end = segments[i]
        recompute_tokens = policy.recompute_prefix_tokens(
            0 if roles[i] == "system" else 1, end - start,
        )
        if has_state and not is_redknot:
            # Recurrent composition needs one cached interior token, unlike full attention.
            recompute_tokens = min(recompute_tokens, max(end - start - 1, 0))
        if recompute_tokens > 0 or is_redknot:
            req.pic_hit_seam_positions[(start, end)] = list(
                range(start, start + recompute_tokens)
            )
        if not is_redknot:
            hit_slot_tensors.append(slots[recompute_tokens:] if recompute_tokens > 0 else slots)
    return hit_slot_tensors
