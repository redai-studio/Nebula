"""HYPIC transition composition with explicit position and seam parameters."""
from __future__ import annotations

from typing import ClassVar, Literal

import msgspec

from nebula.algorithms.interface import FullAttentionPIC, LinearAttentionPIC, PICAlgorithm, PICSetting


class HYPICSetting(PICSetting, frozen=True, kw_only=True):
    """Paper defaults: positional correction and an eight-token seam."""

    correction_kind: str = "range"
    compose: Literal["transition"] = "transition"
    position_correction: bool = True
    dummy_tokens: int = 0
    dummy_content: str | None = None

    def __post_init__(self):
        super().__post_init__(recompute_tokens=8)
        if self.correction_kind != "range":
            raise ValueError("HYPIC requires correction_kind='range'")
        if self.compose != "transition" or (self.has_recompute_budget and not self.position_correction):
            raise ValueError("unsupported HYPIC parameter combination")
        if self.check_layers or self.min_tokens:
            raise ValueError("HYPIC does not use checkpoint selection parameters")
        msgspec.structs.force_setattr(self, "recompute_positions", self.has_recompute_budget)
        msgspec.structs.force_setattr(self, "keep_published_kv", True)
        msgspec.structs.force_setattr(self, "cross_segment_attention", self.position_correction)
        msgspec.structs.force_setattr(self, "needs_transition_state", True)
        msgspec.structs.force_setattr(self, "needs_conv_tails", True)
        msgspec.structs.force_setattr(self, "needs_prefix_correction", self.recompute_positions)


class HYPICAlgorithm(PICAlgorithm, FullAttentionPIC, LinearAttentionPIC):
    name: ClassVar[str] = "hypic"
    supported_model_archs: ClassVar[tuple[str, ...]] = (
        "Qwen3_5MoeForCausalLM", "Qwen3_5MoeForConditionalGeneration",
        "KimiLinearForCausalLM", "BailingMoeLinearV2ForCausalLM",
        "BailingMoELinearForCausalLM",
    )
    settings: HYPICSetting = HYPICSetting()

    def __post_init__(self):
        if not isinstance(self.settings, HYPICSetting):
            raise TypeError("hypic requires hypic.HYPICSetting")

    def compose_recurrent_states(self, orders, sources, initial_states, final_states):
        """Compose borrowed (state, transition) tensors in request order."""
        import torch

        if final_states.is_cuda:
            from nebula.algorithms.hypic.state_compose import compose_matrix_states

            if compose_matrix_states(orders, sources, initial_states, final_states):
                return

        for request, order in enumerate(orders):
            state = final_states[request]
            for source, row, forward_row in order:
                if forward_row is not None:
                    initial_states[forward_row] = state.to(initial_states.dtype)
                states, transitions = sources[source]
                state = torch.bmm(state, transitions[row].float()).add_(states[row].float())
            final_states[request] = state

    def compose_decayed_state(self, state, contribution, decay, *, contextual=False):
        return state * decay + contribution

    @staticmethod
    def compose_cached_states(accum, states, starts, decays, rope_cache, *, initial_states, seed_rows):
        from nebula.algorithms.hypic.state_compose import compose_cached_states

        return compose_cached_states(
            accum, states, starts, decays, rope_cache, False,
            initial_states=initial_states, seed_rows=seed_rows,
        )
