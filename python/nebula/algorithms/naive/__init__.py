"""Direct KV reuse and addition of cached recurrent states."""
from __future__ import annotations

from typing import ClassVar, Literal

from nebula.algorithms.interface import FullAttentionPIC, LinearAttentionPIC, PICAlgorithm, PICSetting


class NaiveSetting(PICSetting, frozen=True, kw_only=True):
    compose: Literal["addition"] = "addition"
    dummy_tokens: int = 0
    dummy_content: str | None = None

    def __post_init__(self):
        super().__post_init__()
        if self.correction_kind is not None:
            raise ValueError("naive requires correction_kind=None")
        if self.compose != "addition" or any((
            self.position_correction, self.recompute_positions, self.has_recompute_budget, self.dummy_tokens,
            self.dummy_content,
            self.keep_published_kv, self.cross_segment_attention,
            self.needs_transition_state, self.needs_conv_tails, self.needs_prefix_correction,
            self.check_layers, self.min_tokens,
        )):
            raise ValueError("naive only supports uncorrected cache reuse and state addition")


class NaiveAlgorithm(PICAlgorithm, FullAttentionPIC, LinearAttentionPIC):
    name: ClassVar[str] = "naive"
    supported_model_archs: ClassVar[tuple[str, ...]] = (
        "Qwen3_5MoeForCausalLM", "Qwen3_5MoeForConditionalGeneration",
        "KimiLinearForCausalLM", "BailingMoeLinearV2ForCausalLM",
        "BailingMoELinearForCausalLM", "DeepseekV2ForCausalLM",
        "MistralForCausalLM", "Qwen3MoeForCausalLM",
    )
    settings: NaiveSetting = NaiveSetting()

    def __post_init__(self):
        if not isinstance(self.settings, NaiveSetting):
            raise TypeError("naive requires naive.NaiveSetting")

    def compose_recurrent_states(self, orders, sources, initial_states, final_states):
        import torch

        for request, order in enumerate(orders):
            state = final_states[request]
            for source, row, forward_row in order:
                if forward_row is not None:
                    initial_states[forward_row] = state.to(initial_states.dtype)
                states, transitions = sources[source]
                # Addition applies to local reuse; global forward rows remain causal.
                if forward_row is not None and transitions is not None:
                    state = torch.bmm(state, transitions[row].float()) + states[row].float()
                else:
                    state = state + states[row].float()
            final_states[request] = state

    def compose_decayed_state(self, state, contribution, decay, *, contextual=False):
        if contextual:
            return state * decay + contribution
        return state + contribution
