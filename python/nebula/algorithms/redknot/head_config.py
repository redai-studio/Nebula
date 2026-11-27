# Copyright 2024-2026 SGLang RedKnot Integration.
# SPDX-License-Identifier: Apache-2.0
"""Per-(layer, head) classification for RedKnot head-aware MLA attention.

Simplified port of the RedKnot reference `head_config.py`
for DeepSeek-V2-Lite. v1 only distinguishes three head types — `local`,
`global`, `dense` — and drops `retrieval` (RedKnot's top-p dynamic reselection
is a separate complexity class, deferred alongside Sparse FFN).

Unlike the reference implementation, this config is classified over
*logical* attention heads (`num_attention_heads`), not physical KV heads —
DeepSeek-V2-Lite's MLA has a single shared compressed latent per token, so
there is no per-(layer, kv_head) physical storage to classify over in the
first place (see docs/algorithms.md#redknot).

This config is model-level and static: it is built once (from JSON or the
heuristic default below) and shared by every request. There is no runtime
mutation, so unlike the reference implementation this module has no
`as_tensors()` caching, `set_local_window()`, or `merge_retrieval_to_global()`.
"""

from __future__ import annotations

import json
from typing import List

import msgspec

HEAD_LOCAL = "local"
HEAD_GLOBAL = "global"
HEAD_DENSE = "dense"
_ALLOWED_TYPES = {HEAD_LOCAL, HEAD_GLOBAL, HEAD_DENSE}

DEFAULT_SINK_SIZE = 4
DEFAULT_LOCAL_WINDOW = 512


class HeadStrategy(msgspec.Struct, frozen=True):
    """One `(layer, head)`'s resolved classification."""

    layer: int
    head: int
    head_type: str
    window: int  # -1 for global/dense
    sink_size: int  # -1 for global/dense

    def is_local(self) -> bool:
        return self.head_type == HEAD_LOCAL

class HeadClassConfig:
    """`(layer, head) -> HeadStrategy` lookup, built once and shared by all requests."""

    def __init__(
        self,
        head_class: List[List[str]],
        head_window: List[List[int]],
        num_layers: int,
        num_heads: int,
        sink_size: int = DEFAULT_SINK_SIZE,
        dense_prefix_layers: int = 0,
    ) -> None:
        if len(head_class) != num_layers:
            raise ValueError(
                f"head_class has {len(head_class)} rows, expected num_layers={num_layers}"
            )
        if len(head_window) != num_layers:
            raise ValueError(
                f"head_window has {len(head_window)} rows, expected num_layers={num_layers}"
            )
        for layer, (class_row, window_row) in enumerate(zip(head_class, head_window)):
            if len(class_row) != num_heads:
                raise ValueError(
                    f"head_class[{layer}] has {len(class_row)} entries, "
                    f"expected num_heads={num_heads}"
                )
            if len(window_row) != num_heads:
                raise ValueError(
                    f"head_window[{layer}] has {len(window_row)} entries, "
                    f"expected num_heads={num_heads}"
                )
            for head, head_type in enumerate(class_row):
                if head_type not in _ALLOWED_TYPES:
                    raise ValueError(
                        f"head_class[{layer}][{head}]={head_type!r} not in {sorted(_ALLOWED_TYPES)}"
                    )

        self.head_class = head_class
        self.head_window = head_window
        self.num_layers = num_layers
        self.num_heads = num_heads
        self.sink_size = sink_size
        self.dense_prefix_layers = dense_prefix_layers

    @classmethod
    def from_heuristic(
        cls,
        num_layers: int,
        num_heads: int,
        dense_prefix_layers: int = 2,
        global_head_stride: int = 4,
        local_window: int = DEFAULT_LOCAL_WINDOW,
        sink_size: int = DEFAULT_SINK_SIZE,
    ) -> "HeadClassConfig":
        """Heuristic default config — NOT an offline profiling result.

        Layers `< dense_prefix_layers` are fully dense. In the remaining
        layers, every `global_head_stride`-th head (head index 0, stride,
        2*stride, ...) is `global`; the rest are `local` with a fixed
        `local_window`. This exists only to exercise the Phase 1/2 compute
        path and get a savings-magnitude estimate — it is not a precision
        tuning result and must not be read as one.
        """
        if global_head_stride <= 0:
            raise ValueError(f"global_head_stride must be positive, got {global_head_stride}")

        head_class: List[List[str]] = []
        head_window: List[List[int]] = []
        for layer in range(num_layers):
            if layer < dense_prefix_layers:
                head_class.append([HEAD_DENSE] * num_heads)
                head_window.append([-1] * num_heads)
                continue
            class_row = []
            window_row = []
            for head in range(num_heads):
                if head % global_head_stride == 0:
                    class_row.append(HEAD_GLOBAL)
                    window_row.append(-1)
                else:
                    class_row.append(HEAD_LOCAL)
                    window_row.append(local_window)
            head_class.append(class_row)
            head_window.append(window_row)

        return cls(
            head_class=head_class,
            head_window=head_window,
            num_layers=num_layers,
            num_heads=num_heads,
            sink_size=sink_size,
            dense_prefix_layers=dense_prefix_layers,
        )

    @classmethod
    def from_json(cls, json_path: str, sink_size: int = DEFAULT_SINK_SIZE) -> "HeadClassConfig":
        """Load a real (e.g. profiled) config. Field names match the RedKnot
        reference JSON format (`kv_head_classification`/`kv_head_max_distance`)
        so a future real profiler's export can be consumed without changing
        callers — even though here they classify logical heads, not kv_heads.
        """
        with open(json_path) as f:
            data = json.load(f)
        return cls(
            head_class=data["kv_head_classification"],
            head_window=data["kv_head_max_distance"],
            num_layers=data["num_layers"],
            num_heads=data["num_kv_heads"],
            sink_size=int(data.get("sink_size", sink_size)),
            dense_prefix_layers=int(data.get("dense_prefix_layers", 0)),
        )

    def to_json(self, json_path: str) -> None:
        """Write this config out in the same schema `from_json` reads —
        e.g. a `head_profiler.py` result can be loaded straight back via
        `pic_redknot_head_config` without an adapter."""
        data = {
            "kv_head_classification": self.head_class,
            "kv_head_max_distance": self.head_window,
            "num_layers": self.num_layers,
            "num_kv_heads": self.num_heads,
            "sink_size": self.sink_size,
            "dense_prefix_layers": self.dense_prefix_layers,
        }
        with open(json_path, "w") as f:
            json.dump(data, f)

    def get_strategy(self, layer: int, head: int) -> HeadStrategy:
        if layer < self.dense_prefix_layers:
            return HeadStrategy(
                layer=layer, head=head, head_type=HEAD_DENSE, window=-1, sink_size=-1
            )
        head_type = self.head_class[layer][head]
        window = self.head_window[layer][head]
        sink = self.sink_size if head_type == HEAD_LOCAL else -1
        return HeadStrategy(
            layer=layer, head=head, head_type=head_type, window=window, sink_size=sink
        )

    def head_index_groups(
        self, layer: int, *, tp_rank: int = 0, tp_size: int = 1,
    ) -> tuple[List[int], List[int]]:
        """Split the rank's contiguous head shard into rank-local indices."""
        if tp_size <= 0 or not 0 <= tp_rank < tp_size or self.num_heads % tp_size:
            raise ValueError("invalid attention TP head shard")
        shard_size = self.num_heads // tp_size
        head_start = tp_rank * shard_size
        local_idxs: List[int] = []
        other_idxs: List[int] = []
        for head in range(shard_size):
            if self.get_strategy(layer, head_start + head).is_local():
                local_idxs.append(head)
            else:
                other_idxs.append(head)
        return local_idxs, other_idxs

    def local_window_and_sink(self, layer: int) -> tuple[int, int]:
        """v1 simplification: assert every local head on this layer shares the
        same `(window, sink_size)` (true of the heuristic default config) and
        return that shared pair.
        """
        strategies = [
            self.get_strategy(layer, head)
            for head in range(self.num_heads)
            if self.get_strategy(layer, head).is_local()
        ]
        if not strategies:
            raise ValueError(f"layer {layer} has no local heads")
        window, sink = strategies[0].window, strategies[0].sink_size
        for s in strategies[1:]:
            if s.window != window or s.sink_size != sink:
                raise ValueError(
                    f"layer {layer} has local heads with differing (window, sink_size): "
                    f"{(s.window, s.sink_size)} vs {(window, sink)} — v1 requires uniformity"
                )
        return window, sink

    def summary(self) -> dict:
        """Per-layer local/global/dense counts, for logging/debugging."""
        per_layer = []
        totals = {HEAD_LOCAL: 0, HEAD_GLOBAL: 0, HEAD_DENSE: 0}
        for layer in range(self.num_layers):
            counts = {HEAD_LOCAL: 0, HEAD_GLOBAL: 0, HEAD_DENSE: 0}
            for head in range(self.num_heads):
                head_type = self.get_strategy(layer, head).head_type
                counts[head_type] += 1
                totals[head_type] += 1
            per_layer.append({"layer": layer, **counts})
        return {
            "num_layers": self.num_layers,
            "num_heads": self.num_heads,
            "dense_prefix_layers": self.dense_prefix_layers,
            "totals": {**totals, "total": self.num_layers * self.num_heads},
            "per_layer": per_layer,
        }


__all__ = [
    "HEAD_LOCAL",
    "HEAD_GLOBAL",
    "HEAD_DENSE",
    "DEFAULT_SINK_SIZE",
    "DEFAULT_LOCAL_WINDOW",
    "HeadStrategy",
    "HeadClassConfig",
]
