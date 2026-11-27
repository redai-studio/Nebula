# Copyright 2024-2026 SGLang RedKnot Integration.
# SPDX-License-Identifier: Apache-2.0
"""Real attention-locality head profiling for RedKnot on DeepSeek-V2-Lite (see
docs/algorithms.md#redknot).

RedKnot actually has two distinct classification methodologies. Phase 3
faithfully reproduced the MLA/V4-specific one (`measure_deepseek_v4_head_locality`
in RedKnot's own `profile_attention_concentration.py`): a head is `local` iff
an absolute near-window mass fraction clears a fixed threshold. That rule
leans on V4's learned per-head `attn_sink`/native `sliding_window`, neither of
which DeepSeek-V2-Lite has, and profiling it for real produced a near-useless
result (38/432 heads local, -1.04% FLOPs). The first cut at Phase 4's
"generic" rewrite then turned out to still be mixing in three more V4-only
pieces (per-head coverage-distance window sizing, multi-config majority
voting, query-row sampling) plus one outright omission (edge_mass missing the
sink term) — profiling that produced 330/432 local but a *worse* net FLOPs
result (-31.46%), because per-head windows landed well past the local-vs-dense
breakeven point. This module now reproduces RedKnot's real generic-path
`head_profiler.py`
line-for-line in intent:

- `edge_mass`: fraction of a head's softmax mass falling outside `[0, sink) ∪
  (i-window, i]` for query row `i`, window FIXED at `DEFAULT_LOCAL_WINDOW`
  (512, RedKnot's own generic-path default — not measured per head), averaged
  over every query row (no sampling) of one calibration text's causal
  self-attention, then averaged again across calibration texts.
- `prefix_shift`: `1 - cosine_similarity` between the SAME calibration text's
  whole causal self-attention matrix (flattened, no row sampling, no
  renormalization) when run alone vs. behind an unrelated filler prefix
  (chunk-internal square dropped out of the prefixed run), averaged across
  (text, filler prefix) pairs.

All `(layer, head)` pairs — not just "observed" ones, there is no such
distinction in RedKnot's own design since every layer's `q`/`k` is always
observed during a real prefill — are ranked by `combined = max(edge_mass,
prefix_shift)` descending; the top `target_global_ratio` (default `0.15`, a
tunable hyperparameter — not fixed by RedKnot) become `global`, with a floor
of at least one global head (`max(1, round(...))`, matching
`classify_from_stats`); the rest are `local`, ALL sized at the same fixed
`local_window` (no per-head measurement — RedKnot's generic path has none).
Because every local head gets the same window, the per-layer window-sharing
`windowed_attention_with_sink` and `local_window_and_sink` require is automatic, so
there is no more separate "collapse to one shared window" step, and no more
reason to run several (dataset, length) calibration configs and majority-vote
between them (that vote was itself V4-exclusive machinery, not part of the
generic path at all — `classify_heads` below IS the one-shot equivalent of
`majority_vote_head_config` + `classify_single_config` combined).
"""
from __future__ import annotations

from typing import Dict, List, Optional, Tuple

import torch

from nebula.algorithms.redknot.head_config import (
    DEFAULT_LOCAL_WINDOW,
    DEFAULT_SINK_SIZE,
    HEAD_GLOBAL,
    HEAD_LOCAL,
    HeadClassConfig,
)

# Fraction of ranked (layer, head) pairs classified `global`, by `combined`
# descending. Hyperparameter, not fixed by RedKnot — tune per model.
DEFAULT_TARGET_GLOBAL_RATIO = 0.15


@torch.no_grad()
def _attention_edge_mass(
    attn_weights: torch.Tensor, *, window: int, sink: int
) -> torch.Tensor:
    """Fraction of attention mass outside `[sink) ∪ (i-window, i]`.

    `attn_weights`: `(num_heads, seq_len, seq_len)` causal softmax
    probabilities for one calibration text at one layer. Returns `(num_heads,)`
    edge-mass, averaged over every query row. Matches RedKnot's own
    `_attention_edge_mass` exactly (including the sink term this module used
    to omit).
    """
    _, seq_len, _ = attn_weights.shape
    device = attn_weights.device
    qi = torch.arange(seq_len, device=device).unsqueeze(1)  # (L, 1)
    kj = torch.arange(seq_len, device=device).unsqueeze(0)  # (1, L)
    in_sink = kj < sink
    in_window = (kj <= qi) & (kj > (qi - window))
    visible = (in_sink | in_window).unsqueeze(0)  # (1, L, L)
    edge = (attn_weights * (~visible)).sum(dim=-1)  # (H, L)
    total = attn_weights.sum(dim=-1).clamp_min(1e-9)
    return (edge / total).mean(dim=-1)  # (H,)


def _causal_attention_weights(
    q: torch.Tensor, k: torch.Tensor, positions: torch.Tensor, scaling: float
) -> torch.Tensor:
    """Full causal self-attention probabilities, every query row, no
    sampling. `q`/`k`: `(seq_len, num_heads, head_dim)`. Returns `(num_heads,
    seq_len, seq_len)`. Recomputes weights from the profile layer's Q and K."""
    scores = torch.einsum("qhd,khd->hqk", q.float(), k.float()) * scaling
    causal = positions[None, :] <= positions[:, None]  # (Lq, Lk)
    scores = scores.masked_fill(~causal.unsqueeze(0), float("-inf"))
    return torch.softmax(scores, dim=-1)


class HeadStatsCollector:
    """Per-`(layer, head)` running means of RedKnot's two generic-path
    signals, accumulated across every calibration text (and, for
    `prefix_shift`, every filler prefix) fed through
    `stash_alone_attention`/`observe_prefix_shift`. `reset()` clears
    everything so the same collector can be reused for a fresh calibration
    run.
    """

    def __init__(self) -> None:
        self._edge_sum: Dict[Tuple[int, int], float] = {}
        self._edge_count: Dict[Tuple[int, int], int] = {}
        self._shift_sum: Dict[Tuple[int, int], float] = {}
        self._shift_count: Dict[Tuple[int, int], int] = {}
        # layer_idx -> (num_heads, chunk_len, chunk_len) CPU fp16 causal
        # self-attention of the calibration text most recently run alone —
        # overwritten by the next `stash_alone_attention` call, consumed by
        # the `observe_prefix_shift` calls that follow it for that same text.
        self._stash: Dict[int, torch.Tensor] = {}
        self.max_seq_len = 0

    def reset(self) -> None:
        self._edge_sum.clear()
        self._edge_count.clear()
        self._shift_sum.clear()
        self._shift_count.clear()
        self._stash.clear()
        self.max_seq_len = 0

    def stash_alone_attention(
        self,
        layer_idx: int,
        q: torch.Tensor,
        k: torch.Tensor,
        positions: torch.Tensor,
        scaling: float,
        sink_size: int = DEFAULT_SINK_SIZE,
        window: int = DEFAULT_LOCAL_WINDOW,
    ) -> None:
        """Call once per layer while a calibration text is run *alone* (no
        prefix). Computes this text's full causal self-attention (`q`/`k`:
        `(seq_len, num_heads, head_dim)`), immediately folds it into
        `edge_mass`'s running mean, and stashes it (CPU, fp16) for the
        `observe_prefix_shift` calls that compare the same text run behind
        each filler prefix."""
        seq_len, num_heads, _ = q.shape
        self.max_seq_len = max(self.max_seq_len, seq_len)
        if seq_len == 0:
            return

        weights = _causal_attention_weights(q, k, positions, scaling)  # (H, L, L)
        edge = _attention_edge_mass(weights, window=window, sink=sink_size)  # (H,)
        for h in range(num_heads):
            key = (layer_idx, h)
            self._edge_sum[key] = self._edge_sum.get(key, 0.0) + float(edge[h])
            self._edge_count[key] = self._edge_count.get(key, 0) + 1

        self._stash[layer_idx] = weights.to(dtype=torch.float16, device="cpu")

    def observe_prefix_shift(
        self,
        layer_idx: int,
        q_prefixed: torch.Tensor,
        k_prefixed: torch.Tensor,
        positions: torch.Tensor,
        scaling: float,
        prefix_len: int,
    ) -> None:
        """Compare this layer's whole causal self-attention matrix restricted
        to the chunk part of `q_prefixed`/`k_prefixed` (a filler prefix
        followed by the SAME calibration text previously passed to
        `stash_alone_attention`) against the stashed alone-run matrix,
        accumulating `1 - cosine_similarity` per head over the WHOLE
        flattened matrix (no row sampling, no renormalization — matches
        RedKnot's own `profile_model_heads` inner loop). No-op if this layer
        was never stashed."""
        stashed = self._stash.get(layer_idx)
        if stashed is None:
            return

        full_len, num_heads, _ = q_prefixed.shape
        chunk_len = full_len - prefix_len
        if chunk_len <= 0:
            return

        weights_full = _causal_attention_weights(q_prefixed, k_prefixed, positions, scaling)
        chunk = weights_full[:, prefix_len:, prefix_len:]  # (H, chunk_len, chunk_len)

        # Align to the shorter of the two chunks (RedKnot takes the min, not
        # an exact-match guard) so a tokenizer boundary off-by-a-few-tokens
        # doesn't drop the comparison entirely.
        Lq = min(chunk.shape[1], stashed.shape[1])
        v0 = stashed[:, :Lq, :Lq].reshape(num_heads, -1).to(device=chunk.device, dtype=torch.float32)
        v1 = chunk[:, :Lq, :Lq].reshape(num_heads, -1).float()
        cos = torch.nn.functional.cosine_similarity(v0, v1, dim=-1)  # (H,)
        shift = (1.0 - cos).clamp(0, 1)

        for h in range(num_heads):
            key = (layer_idx, h)
            self._shift_sum[key] = self._shift_sum.get(key, 0.0) + float(shift[h])
            self._shift_count[key] = self._shift_count.get(key, 0) + 1

    def mean_edge_mass(self, layer_idx: int, head: int) -> Optional[float]:
        key = (layer_idx, head)
        count = self._edge_count.get(key, 0)
        if count == 0:
            return None
        return self._edge_sum[key] / count

    def mean_prefix_shift(self, layer_idx: int, head: int) -> Optional[float]:
        key = (layer_idx, head)
        count = self._shift_count.get(key, 0)
        if count == 0:
            return None
        return self._shift_sum[key] / count


def classify_heads(
    collector: HeadStatsCollector,
    num_layers: int,
    num_heads: int,
    target_global_ratio: float = DEFAULT_TARGET_GLOBAL_RATIO,
    local_window: int = DEFAULT_LOCAL_WINDOW,
    sink_size: int = DEFAULT_SINK_SIZE,
    dense_prefix_layers: int = 0,
) -> HeadClassConfig:
    """One-shot classification from a single collector's fully-accumulated
    stats — the direct equivalent of RedKnot's `classify_from_stats`, plus
    packaging into a `HeadClassConfig` (`build_head_config` in the
    reference). Ranks EVERY `(layer, head)` pair (missing signals default to
    `0.0`, same as RedKnot effectively assumes — its calibration harness
    never leaves a head unobserved) by `combined = max(edge_mass,
    prefix_shift)` descending; the top `max(1, round(target_global_ratio *
    num_layers * num_heads))` become `global`, the rest `local` with a single
    fixed `local_window` for every one of them. `dense_prefix_layers` is not
    applied here — same as the reference, it is stored on `HeadClassConfig`
    and only overrides at `get_strategy` lookup time.
    """
    combined = torch.zeros(num_layers, num_heads)
    for layer in range(num_layers):
        for head in range(num_heads):
            edge_mass = collector.mean_edge_mass(layer, head) or 0.0
            prefix_shift = collector.mean_prefix_shift(layer, head) or 0.0
            combined[layer, head] = max(edge_mass, prefix_shift)

    n_total = num_layers * num_heads
    n_global = max(1, round(target_global_ratio * n_total))
    flat = combined.flatten()
    topk = torch.topk(flat, k=min(n_global, n_total)).indices
    is_global = torch.zeros(n_total, dtype=torch.bool)
    is_global[topk] = True
    is_global = is_global.reshape(num_layers, num_heads)

    head_class: List[List[str]] = []
    head_window: List[List[int]] = []
    for layer in range(num_layers):
        class_row = []
        window_row = []
        for head in range(num_heads):
            if bool(is_global[layer, head]):
                class_row.append(HEAD_GLOBAL)
                window_row.append(-1)
            else:
                class_row.append(HEAD_LOCAL)
                window_row.append(local_window)
        head_class.append(class_row)
        head_window.append(window_row)

    return HeadClassConfig(
        head_class=head_class,
        head_window=head_window,
        num_layers=num_layers,
        num_heads=num_heads,
        sink_size=sink_size,
        dense_prefix_layers=dense_prefix_layers,
    )


__all__ = [
    "HeadStatsCollector",
    "classify_heads",
    "DEFAULT_TARGET_GLOBAL_RATIO",
]
