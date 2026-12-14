"""Attach PIC request metadata and assemble logical extend inputs."""
from __future__ import annotations

from array import array
from typing import TYPE_CHECKING, Dict, List, Optional, Tuple

import torch

from nebula.integrations.sglang.server_args import is_pic_enabled

if TYPE_CHECKING:
    from nebula.integrations.sglang.cache.picache import SegmentEntry


def uses_only_pic_cache(req) -> bool:
    """Scatter workers and decode-side combine carriers own no radix sequence."""
    return (
        getattr(req, "pic_scatter_single_seg", False)
        or (
            getattr(req, "pic_combine", None) is not None
            and not getattr(req, "is_pic_combine", False)
        )
    )


def init_request_state(req):
    # PIC fields — populated only when tree_cache is PICache.
    req.pic_segments: Optional[List[Tuple[int, int]]] = None
    req.pic_segment_cacheable: Optional[List[bool]] = None
    req.pic_segment_roles: Optional[List[str]] = None
    req.pic_segment_workspace = {}
    req.pic_hit_segments: List[Tuple[int, int, bytes]] = []
    req.pic_miss_segments: List[Tuple[int, int]] = []
    req.pic_segment_entries: Dict[bytes, "SegmentEntry"] = {}
    req.pic_entry_locks = {}
    req._pic_locks_released = False
    req.pic_owned_hit_slots = {}
    req.pic_borrowed_hit_slots = {}
    req.pic_inflight_tokens = 0
    req.pic_inflight_mamba = 0
    req.pic_pin_published = False
    req.pic_miss_token_positions: Optional[torch.Tensor] = None
    # Per-hit seam positions in fill_ids. Recompute writes their KV into the
    # corresponding positions of the private hit slots.
    req.pic_hit_seam_positions: Dict[Tuple[int, int], List[int]] = {}
    # UniCache marks when the request borrows a native radix prefix.
    req.uni_used_radix: bool = False


def apply_cache_match(req, match_result):
    if match_result.pic_segment_entries is not None:
        assert (
            req.pic_segments is not None
        ), "PICache returned pic_segment_entries but req has no pic_segments"
        req.pic_segment_entries = {
            e.seg_hash: e
            for e in match_result.pic_segment_entries
            if e is not None
        }
        req.pic_hit_segments = [
            (start, end, e.seg_hash)
            for (start, end), e in zip(
                req.pic_segments, match_result.pic_segment_entries
            )
            if e is not None
        ]
        req.pic_miss_segments = [
            (start, end)
            for (start, end), e in zip(
                req.pic_segments, match_result.pic_segment_entries
            )
            if e is None
        ]
        positions: list = []
        for (start, end) in req.pic_miss_segments:
            positions.extend(range(start, end))
        hit_seams = getattr(req, "pic_hit_seam_positions", None)
        if hit_seams:
            for seam_positions in hit_seams.values():
                positions.extend(seam_positions)
            # Match the scheduler's input_ids order after merging miss and seam rows.
            positions.sort()
        if positions:
            req.pic_miss_token_positions = torch.tensor(
                positions, dtype=torch.int64
            )


def extend_input_ids(batch):
    reqs = batch.reqs
    from nebula.integrations.sglang.cache.picache import PICache

    # UniCache (radix+PIC) drives the same PIC forward path; unwrap to its
    # inner PICache (getattr keeps plain PICache as-is).
    if isinstance(getattr(batch.tree_cache, "pic", batch.tree_cache), PICache):
        input_ids = []
        for r in batch.reqs:
            if r.pic_miss_token_positions is not None:
                pos = r.pic_miss_token_positions
                fill = r.get_fill_ids()
                input_ids.append(array("q", (fill[i] for i in pos.tolist())))
            else:
                input_ids.append(r.get_fill_ids()[r.prefix_len :])
    else:
        input_ids = [r.get_fill_ids()[r.prefix_len :] for r in reqs]
    return input_ids


def attach_request(req, recv_req, server_args):
    # PIC: propagate per-request segment ranges from io_struct to Req.
    if getattr(recv_req, "pic_segments", None) is not None:
        req.pic_segments = [tuple(span) for span in recv_req.pic_segments]
        req.pic_segment_cacheable = getattr(
            recv_req, "pic_segment_cacheable", None
        )
        # Application tags define aligned cacheability flags in the Python
        # tokenizer or Rust preprocessor; those flags are forwarded on
        # every leg (combine included), so it is always present +
        # index-aligned here. A missing/mismatched flag means an upstream
        # leg dropped it — fail fast rather than guess from position.
        assert (
            req.pic_segment_cacheable is not None
            and len(req.pic_segment_cacheable) == len(req.pic_segments)
        ), (
            "pic_segment_cacheable missing/mismatched: "
            f"segs={len(req.pic_segments)} "
            f"flag={req.pic_segment_cacheable}"
        )
    elif is_pic_enabled(server_args) and req.origin_input_ids:
        # Requests that bypass PIC tokenization (input_ids-only paths,
        # warmup, multimodal, scatter fan-out legs) still flow through a
        # PIC-mode batch and must carry pic_segments — otherwise
        # pic_alloc_for_extend allocates zero KV slots and the full-attn
        # forward set_kv_buffer fails with a shape mismatch (k.shape[0]=N
        # vs cache_loc.shape[0]=0). Default to one full-prompt segment.
        # Cacheable iff it is a scatter single-seg leg (a <pic> chunk the
        # router scattered); anything else is home-only, never stored —
        # identical to the old positional "single last seg is skipped".
        req.pic_segments = [(0, len(req.origin_input_ids))]
        req.pic_segment_cacheable = [
            bool(getattr(recv_req, "pic_scatter_single_seg", False))
        ]

    # PIC distributed-scatter: propagate scatter/combine routing fields.
    req.pic_scatter_single_seg = getattr(
        recv_req, "pic_scatter_single_seg", False
    )
    req.pic_scatter_meta = getattr(recv_req, "pic_scatter_meta", None)
    req.pic_combine = getattr(recv_req, "pic_combine", None)
    req.pic_load_meta = getattr(recv_req, "pic_load_meta", None)
    req.pic_retire_only = getattr(recv_req, "pic_retire_only", False)

    req.pic_segment_roles = getattr(recv_req, "pic_segment_roles", None)
    if getattr(req, "pic_segments", None) is not None:
        from nebula.integrations.sglang.serving.segments import resolve_segment_roles

        req.pic_segment_roles = resolve_segment_roles(req)
