"""EPIC LegoLink: fixed chunk-prefix recomputation from the first layer."""
from __future__ import annotations

from typing import ClassVar

import msgspec

from nebula.algorithms.interface import FullAttentionPIC, PICAlgorithm, PICSetting


class EPICSetting(PICSetting, frozen=True, kw_only=True):
    """LegoLink-16 by default; (recompute_tokens=0, dummy_tokens=4) is LegoLink-0."""

    correction_kind: str = "range"
    position_correction: bool = True
    keep_published_kv: bool = True
    dummy_tokens: int = 0
    dummy_content: str | None = None

    def __post_init__(self):
        super().__post_init__(recompute_tokens=16)
        if self.correction_kind != "range":
            raise ValueError("EPIC requires correction_kind='range'")
        if not self.position_correction:
            raise ValueError("EPIC requires positional correction")
        if self.check_layers or self.min_tokens:
            raise ValueError("EPIC does not use checkpoint selection parameters")
        msgspec.structs.force_setattr(self, "recompute_positions", self.has_recompute_budget)


class EPICAlgorithm(PICAlgorithm, FullAttentionPIC):
    name: ClassVar[str] = "epic"
    supported_model_archs: ClassVar[tuple[str, ...]] = (
        "DeepseekV2ForCausalLM", "MistralForCausalLM", "Qwen3MoeForCausalLM",
    )
    settings: EPICSetting = EPICSetting()

    def __post_init__(self):
        if not isinstance(self.settings, EPICSetting):
            raise TypeError("epic requires epic.EPICSetting")
