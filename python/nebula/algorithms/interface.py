"""PIC algorithm settings, attention capabilities, and borrowed input types."""
from __future__ import annotations

from typing import TYPE_CHECKING, Callable, ClassVar, Literal, Tuple

import msgspec

if TYPE_CHECKING:
    import torch


class PICSetting(msgspec.Struct, frozen=True, kw_only=True):
    """Shared execution settings; unrequested PIC operations stay disabled.

    All algorithm settings are declared here. Algorithm subclasses override
    defaults and validate or resolve their own recipes; engines consume the
    algorithm's settings and attention operations.
    """

    # Shared execution and storage requirements.
    correction_kind: Literal["range", "token", "head"] | None = None
    position_correction: bool = False
    recompute_positions: bool = False
    dummy_tokens: int = 0
    dummy_content: str | None = None
    keep_published_kv: bool = False
    cross_segment_attention: bool = False
    needs_fresh_k: bool = False
    needs_old_k: bool = False
    needs_query_q: bool = False
    needs_transition_state: bool = False
    needs_conv_tails: bool = False
    # Recipe-level state reconstruction, even if this batch has no seam rows.
    needs_prefix_correction: bool = False

    # One optional token budget, resolved to the algorithm default when absent.
    recompute_tokens: int | None = None
    recompute_ratio: float | None = None

    compose: Literal["addition", "transition"] | None = None
    check_layers: Tuple[int, ...] = ()
    min_tokens: int = 0

    # RedKnot head classification and optional profiling.
    path: str | None = None
    num_layers: int | None = None
    num_heads: int | None = None
    dense_prefix_layers: int = 0
    global_head_stride: int = 0
    local_window: int = 0
    sink_size: int = 0
    profile: bool = False
    head_config: object = None  # Bound head plan, not a second settings record.

    # RedKnot sparse FFN: disabled/dense unless the algorithm enables it.
    sparse_ffn_enabled: bool = False
    dense_until: int = 0
    mass_thresh: float = 1.0
    deep_layer_start: int = 0
    mass_thresh_deep: float = 1.0
    recent_n: int = 0
    min_keep: int = 0

    def __post_init__(
        self, *, recompute_tokens: int | None = None, recompute_ratio: float | None = None
    ):
        if self.recompute_tokens is None and self.recompute_ratio is None:
            msgspec.structs.force_setattr(self, "recompute_tokens", recompute_tokens)
            msgspec.structs.force_setattr(self, "recompute_ratio", recompute_ratio)
        tokens, ratio = self.recompute_tokens, self.recompute_ratio
        if tokens is not None and ratio is not None:
            raise ValueError("recompute_tokens and recompute_ratio are mutually exclusive")
        if (type(self.dummy_tokens) is not int or self.dummy_tokens < 0
                or (tokens is not None and (type(tokens) is not int or tokens < 0))):
            raise ValueError("PIC token counts must be nonnegative integers")
        if ratio is not None and (type(ratio) not in (int, float) or not 0 <= ratio <= 1):
            raise ValueError("recompute_ratio must be in [0, 1]")
        if self.dummy_content is not None and (
            not isinstance(self.dummy_content, str) or not self.dummy_content
        ):
            raise ValueError("dummy_content must be nonempty text")
        if any(type(value) is not bool for value in (
            self.position_correction, self.recompute_positions,
            self.keep_published_kv, self.cross_segment_attention,
            self.needs_fresh_k, self.needs_old_k, self.needs_query_q,
            self.needs_transition_state, self.needs_conv_tails, self.needs_prefix_correction,
        )):
            raise ValueError("PIC execution settings must be boolean")

    @property
    def has_recompute_budget(self) -> bool:
        return bool(self.recompute_tokens or self.recompute_ratio)

    def recompute_count(self, candidate_count: int) -> int:
        """Resolve the budget for a segment or a request's candidate pool."""
        count = self.recompute_tokens or 0
        if self.recompute_ratio:
            count = max(int(candidate_count * self.recompute_ratio), 1)
        return min(count, max(candidate_count, 0))


class TokenSelectionInput(msgspec.Struct, frozen=True):
    """Borrowed correction inputs in reassembled sequence coordinates.

    K tensors have one MHA-style [token, head, dim] row per HIT token,
    in hit_chunks order. Each hit chunk is a (start, end) span in logical
    positions. Old K has already been rerotated to request positions.
    Q contains only the trailing query at its request positions. Undeclared
    K inputs are empty tuples and undeclared Q is an empty device-carrying view.
    With partitioned heads, K/Q contain one equal-width head partition and
    reduce_head_scores sums scores across those partitions before ranking.
    Settings and physical cache entries never travel with this snapshot.
    """

    fresh_k_by_chunk: Tuple[torch.Tensor, ...]
    old_k_by_chunk: Tuple[torch.Tensor, ...]
    query_q: torch.Tensor
    hit_chunks: Tuple[Tuple[int, int], ...]
    # SUM scores over equal head partitions; return the reduced tensor.
    reduce_head_scores: Callable[[torch.Tensor], torch.Tensor] | None = None
    head_partition_count: int = 1


def valid_checkpoint_layer(layers) -> bool:
    return (
        isinstance(layers, tuple) and len(layers) == 1
        and type(layers[0]) is int and layers[0] >= 0
    )


class FullAttentionPIC:
    """Full-attention operations implemented by concrete PIC algorithms."""

    __slots__ = ()
    selection_returns_candidate_positions: ClassVar[bool] = False
    requires_global_scoring_prefix: ClassVar[bool] = False

    def recompute_prefix_tokens(self, segment_index: int, segment_length: int) -> int:
        """Return how many cached prefix tokens to recompute in a hit."""
        if segment_index == 0:
            return 0
        return min(self.cold_recompute_prefix_tokens(segment_length), max(segment_length, 0))

    def cold_recompute_prefix_tokens(self, segment_length: int) -> int:
        """Return the requested cold-prefix width before layout-specific bounds."""
        if self.settings.recompute_tokens is not None:
            return self.settings.recompute_tokens
        return self.settings.recompute_count(segment_length)

    def candidate_chunks(self, chunks: tuple[tuple[int, int], ...]) -> tuple[tuple[int, int], ...]:
        raise NotImplementedError

    def select(self, state: TokenSelectionInput) -> torch.Tensor:
        raise NotImplementedError

    def head_indices(self, layer_id: int) -> tuple:
        raise NotImplementedError

    def local_window_and_sink(self, layer_id: int) -> tuple[int, int]:
        raise NotImplementedError


class LinearAttentionPIC:
    """Recurrent-state operations implemented by concrete PIC algorithms."""

    __slots__ = ()

    def compose_recurrent_states(self, orders, sources, initial_states, final_states):
        raise NotImplementedError

    def compose_decayed_state(self, state, contribution, decay, *, contextual=False):
        raise NotImplementedError

    # Optional fused operation for batched scalar-decay composition with RoPE.
    compose_cached_states: ClassVar[Callable | None] = None


class PICAlgorithm(msgspec.Struct, frozen=True):
    """Engine-independent identity, settings and supported attention operations."""

    name: ClassVar[str] = ""
    supported_model_archs: ClassVar[tuple[str, ...]] = ()
    settings: PICSetting
