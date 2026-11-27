# SPDX-License-Identifier: Apache-2.0
"""CacheBlend full-attention token correction.

Ported from LMCache's `LMCBlender.process_qkv`
(`lmcache/v1/compute/blend/blender.py`): at the check layer, L2-diff each
HIT-chunk token's fresh K against its cached K (summed over all non-token
dims — heads and head_dim together, matching LMCache's `dim=[1]` reduction
over its already-flattened K), then keep the tokens with the largest deviations
within the recompute budget. Unlike LMCache (whose cached K is already at the right real
position), our cached K comes from a pos=0-anchored `SegmentEntry` and must
be rerotated by the caller before being passed in here.
"""
from __future__ import annotations

from typing import ClassVar

import torch

from nebula.algorithms.cacheblend.selection import (
    CheckpointSelector,
    validate_checkpoint_settings,
)
from nebula.algorithms.interface import PICAlgorithm, PICSetting, TokenSelectionInput


class CacheBlendSetting(PICSetting, frozen=True, kw_only=True):
    correction_kind: str = "token"
    position_correction: bool = True
    keep_published_kv: bool = True
    needs_fresh_k: bool = True
    needs_old_k: bool = True
    check_layers: tuple[int, ...] = (1,)

    def __post_init__(self):
        super().__post_init__(recompute_ratio=0.15)
        validate_checkpoint_settings(self)


class CacheBlendAlgorithm(PICAlgorithm, CheckpointSelector):
    name: ClassVar[str] = "cacheblend"
    selection_returns_candidate_positions = True
    supported_model_archs: ClassVar[tuple[str, ...]] = (
        "DeepseekV2ForCausalLM", "MistralForCausalLM", "Qwen3MoeForCausalLM",
    )
    settings: CacheBlendSetting = CacheBlendSetting()

    def __post_init__(self):
        if not isinstance(self.settings, CacheBlendSetting):
            raise TypeError("cacheblend requires cacheblend.CacheBlendSetting")

    def select(self, state: TokenSelectionInput) -> torch.Tensor:
        hit_chunks = state.hit_chunks
        assert len(hit_chunks) == len(state.fresh_k_by_chunk) == len(
            state.old_k_by_chunk
        ), "fresh_k_by_chunk/old_k_by_chunk must align 1:1 with hit_chunks"

        if not hit_chunks:
            return torch.empty((0,), dtype=torch.int64, device=state.query_q.device)

        diffs = []
        abs_positions = []
        for (start, end), fresh_k, old_k in zip(
            hit_chunks, state.fresh_k_by_chunk, state.old_k_by_chunk
        ):
            n = end - start
            assert fresh_k.shape[0] == n and old_k.shape == fresh_k.shape, (
                f"chunk [{start}, {end}) expects {n} rows, "
                f"got fresh_k={fresh_k.shape} old_k={old_k.shape}"
            )
            reduce_dims = tuple(range(1, fresh_k.dim()))
            diff = torch.sum(
                (fresh_k.to(torch.float32) - old_k.to(torch.float32)) ** 2,
                dim=reduce_dims,
            )
            diffs.append(diff)
            abs_positions.append(
                torch.arange(
                    start, end, device=diff.device, dtype=torch.int64
                )
            )

        all_diff = torch.cat(diffs)
        if state.reduce_head_scores is not None:
            all_diff = state.reduce_head_scores(all_diff)
        return self._select_topk(all_diff, torch.cat(abs_positions))
