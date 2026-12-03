"""Shared token-selection operations for A³ and CacheBlend."""
from __future__ import annotations

from typing import Tuple

import torch

from nebula.algorithms.interface import FullAttentionPIC, PICSetting, valid_checkpoint_layer


def validate_checkpoint_settings(settings: PICSetting) -> None:
    if settings.correction_kind != "token":
        raise ValueError("checkpoint selection requires correction_kind='token'")
    if not settings.position_correction:
        raise ValueError("checkpoint selection requires positional correction")
    if settings.recompute_positions:
        raise ValueError("checkpoint selection does not support prefix recomputation")
    if not valid_checkpoint_layer(settings.check_layers):
        raise ValueError("checkpoint selection requires exactly one valid decoder layer")
    if settings.min_tokens < 0:
        raise ValueError("checkpoint min_tokens must be >= 0")


class CheckpointSelector(FullAttentionPIC):
    """Shared candidate and ranking rules for content-based selection."""

    __slots__ = ()
    # Radix must publish only native causal KV or the completed selector result.
    requires_global_scoring_prefix = True

    def cold_recompute_prefix_tokens(self, segment_length: int) -> int:
        return 0

    def candidate_chunks(
        self, chunks: Tuple[Tuple[int, int], ...],
    ) -> Tuple[Tuple[int, int], ...]:
        minimum = self.settings.min_tokens
        if minimum <= 0:
            return chunks
        return tuple(span for span in chunks if span[1] - span[0] >= minimum)

    def _select_topk(self, scores: torch.Tensor, positions: torch.Tensor) -> torch.Tensor:
        count = self.settings.recompute_count(scores.shape[0])
        selected = positions[torch.topk(scores, k=count).indices]
        return torch.sort(selected).values
