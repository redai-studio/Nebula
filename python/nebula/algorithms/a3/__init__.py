"""A3 full-attention token correction.

Ported from ragkv's `get_topindices` `'debug'` branch
(`reuse_utils.py::get_topindices`/`compute_attention_sum_wo_head`) — the
paper's own source has no literal "a3"/"A^3" string, `'debug'` is its internal
reuse-method name. Unlike CacheBlend (K-vs-K L2 deviation), A3's signal is how
much the trailing query attends to each HIT-chunk token using fresh check-layer keys: heads
are concatenated into one flat vector before the dot product (hence ragkv's
`_wo_head` naming — a single head-agnostic importance score, not a real
attention output), so both the dot product and its softmax scale
(`1/sqrt(H*D)`) operate on the full `H*D` width, not the per-head width
`self_attn.scaling` uses. The per-historical-token score is then smoothed with
a length-5 average pool (softens isolated spikes so a token surrounded by
important neighbors is more likely to survive) before selecting the top-ranked
tokens within the recompute budget.

ragkv's own `prefix_len` skip (excluding a fixed leading system-prompt region
from the candidate pool) has no analogue here: `select()` only ever ranks
HIT-chunk tokens, so the candidate pool is already
exactly the historical region A3 wants to rank, with nothing extra to skip.
"""
from __future__ import annotations

import math
from typing import ClassVar

import torch
import torch.nn.functional as F

from nebula.algorithms.cacheblend.selection import (
    CheckpointSelector,
    validate_checkpoint_settings,
)
from nebula.algorithms.interface import PICAlgorithm, PICSetting, TokenSelectionInput


class A3Setting(PICSetting, frozen=True, kw_only=True):
    correction_kind: str = "token"
    position_correction: bool = True
    keep_published_kv: bool = True
    needs_fresh_k: bool = True
    needs_query_q: bool = True
    check_layers: tuple[int, ...] = (1,)

    def __post_init__(self):
        super().__post_init__(recompute_ratio=0.15)
        validate_checkpoint_settings(self)


class A3Algorithm(PICAlgorithm, CheckpointSelector):
    name: ClassVar[str] = "a3"
    selection_returns_candidate_positions = True
    supported_model_archs: ClassVar[tuple[str, ...]] = (
        "DeepseekV2ForCausalLM", "MistralForCausalLM", "Qwen3MoeForCausalLM",
    )
    settings: A3Setting = A3Setting()

    def __post_init__(self):
        if not isinstance(self.settings, A3Setting):
            raise TypeError("a3 requires a3.A3Setting")

    def select(self, state: TokenSelectionInput) -> torch.Tensor:
        hit_chunks = state.hit_chunks
        assert len(hit_chunks) == len(state.fresh_k_by_chunk), (
            "fresh_k_by_chunk must align 1:1 with hit_chunks"
        )

        if not hit_chunks:
            return torch.empty((0,), dtype=torch.int64, device=state.query_q.device)

        fresh_k = torch.cat(list(state.fresh_k_by_chunk), dim=0)  # (n_hist, H, D)
        abs_pos = torch.cat(
            [
                torch.arange(
                    start, end, device=fresh_k.device, dtype=torch.int64
                )
                for start, end in hit_chunks
            ]
        )
        n_hist = fresh_k.shape[0]
        assert abs_pos.shape[0] == n_hist

        q = state.query_q  # (n_query, H, D)
        assert q.shape[1:] == fresh_k.shape[1:], (
            f"query_q heads/head_dim {q.shape[1:]} must match fresh_k "
            f"{fresh_k.shape[1:]}"
        )

        h, d = q.shape[1], q.shape[2]
        q_flat = q.reshape(q.shape[0], h * d).to(torch.float32)
        k_flat = fresh_k.reshape(n_hist, h * d).to(torch.float32)

        # Heads concatenated before the dot product (ragkv's "_wo_head" — a
        # single head-agnostic score), so the softmax scale is 1/sqrt(H*D),
        # NOT self_attn.scaling (that's a per-head scale for real attention).
        scale = 1.0 / math.sqrt(h * d * state.head_partition_count)
        scores = q_flat @ k_flat.T  # (n_query, n_hist)
        if state.reduce_head_scores is not None:
            scores = state.reduce_head_scores(scores)
        scores = scores * scale
        weights = torch.softmax(scores, dim=-1)
        importance = weights.sum(dim=0)  # (n_hist,) summed over query rows

        smoothed = F.avg_pool1d(
            importance.view(1, 1, -1), kernel_size=5, padding=2, stride=1
        ).view(-1)
        assert smoothed.shape[0] == n_hist

        return self._select_topk(smoothed, abs_pos)
