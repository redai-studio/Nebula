"""RedKnot head-aware attention for MLA models (parallel to pic/algorithms/).

See docs/algorithms.md#redknot for the execution paths.
RedKnot implements head operations on FullAttentionPIC; its token-selection
operations are unimplemented because recomputation is chosen per (layer, head).
"""

from __future__ import annotations

from typing import ClassVar

import msgspec

from nebula.algorithms.interface import FullAttentionPIC, PICAlgorithm, PICSetting


def build_head_config(*, path, num_layers, num_heads, dense_prefix_layers,
                      global_head_stride, local_window, sink_size):
    from nebula.algorithms.redknot.head_config import HeadClassConfig

    if path is not None:
        return HeadClassConfig.from_json(path)
    return HeadClassConfig.from_heuristic(
        num_layers=num_layers, num_heads=num_heads,
        dense_prefix_layers=dense_prefix_layers, global_head_stride=global_head_stride,
        local_window=local_window, sink_size=sink_size,
    )


class RedKnotSetting(PICSetting, frozen=True, kw_only=True):
    correction_kind: str = "head"
    position_correction: bool = True
    recompute_positions: bool = True
    keep_published_kv: bool = True
    dummy_tokens: int = 0
    dummy_content: str | None = None
    dense_prefix_layers: int = 2
    global_head_stride: int = 4
    local_window: int = 512
    sink_size: int = 4
    dense_until: int = 4
    mass_thresh: float = 0.3
    deep_layer_start: int = 24
    mass_thresh_deep: float = 0.1
    recent_n: int = 256
    min_keep: int = 1

    def __post_init__(self):
        super().__post_init__()
        if self.correction_kind != "head":
            raise ValueError("RedKnot requires correction_kind='head'")
        if self.recompute_tokens is not None or self.recompute_ratio is not None:
            raise ValueError("RedKnot uses head parameters, not a configurable token recompute budget")

    def get_mass_thresh(self, layer_idx: int) -> float:
        if layer_idx >= self.deep_layer_start:
            return self.mass_thresh_deep
        return self.mass_thresh

    def is_dense_layer(self, layer_idx: int) -> bool:
        return (not self.sparse_ffn_enabled or layer_idx < self.dense_until
                or self.get_mass_thresh(layer_idx) >= 1.0)


class RedKnotAlgorithm(PICAlgorithm, FullAttentionPIC):
    name: ClassVar[str] = "redknot"
    supported_model_archs: ClassVar[tuple[str, ...]] = ("DeepseekV2ForCausalLM",)
    settings: RedKnotSetting = RedKnotSetting()

    def __post_init__(self):
        settings = self.settings
        if not isinstance(settings, RedKnotSetting):
            raise TypeError("redknot requires redknot.RedKnotSetting")
        head_config = settings.head_config
        if head_config is None and (settings.path is not None or settings.num_layers is not None):
            head_config = build_head_config(
                path=settings.path, num_layers=settings.num_layers, num_heads=settings.num_heads,
                dense_prefix_layers=settings.dense_prefix_layers,
                global_head_stride=settings.global_head_stride,
                local_window=settings.local_window, sink_size=settings.sink_size,
            )
        if (settings.num_layers is not None
                and (head_config.num_layers != settings.num_layers
                     or head_config.num_heads != settings.num_heads)):
            raise ValueError("RedKnot head config dimensions must match the model")
        msgspec.structs.force_setattr(self, "settings", msgspec.structs.replace(settings, head_config=head_config))

    def head_indices(self, layer_id, *, tp_rank=0, tp_size=1):
        return self.settings.head_config.head_index_groups(
            layer_id, tp_rank=tp_rank, tp_size=tp_size,
        )

    def local_window_and_sink(self, layer_id):
        return self.settings.head_config.local_window_and_sink(layer_id)

    def recompute_prefix_tokens(self, segment_index, segment_length):
        # Global heads need every token; local heads splice cached z_off.
        return segment_length
