"""Eager head profiling for PIC-enabled RedKnot on DeepSeek MLA models.

Only one request with no cacheable segments or hits enters this executor;
ordinary RedKnot priming and reuse stay in the engine's integrated PIC path.
The manual layer path exposes decompressed Q/K to HeadStatsCollector while
retaining the selected head-attention and sparse-FFN operations. The profiling
tool accumulates calibration texts and their prefixed variants before exporting
one head classification. See docs/algorithms.md#redknot.
"""
from __future__ import annotations

from typing import TYPE_CHECKING, Optional

import torch

from sglang.srt.arg_groups.overrides import model_config_of
from sglang.srt.layers.logits_processor import LogitsMetadata, LogitsProcessorOutput
from sglang.srt.managers.utils import GenerationBatchResult
from sglang.srt.model_executor.forward_context import (
    ForwardContext,
    forward_context,
    get_req_to_token_pool,
    get_token_to_kv_pool,
)
from nebula.integrations.sglang.attention.deepseek import compute_fresh_qk_compressed
from nebula.integrations.sglang.attention.redknot import causal_attention, windowed_attention_with_sink
from nebula.integrations.sglang.execution.native_layer import (
    decompress_kv, finish_attention_and_ffn, prepare_attention,
)
from nebula.algorithms.redknot import RedKnotSetting
from nebula.algorithms.redknot.head_config import DEFAULT_LOCAL_WINDOW, HeadClassConfig
from nebula.algorithms.redknot.head_profiler import HeadStatsCollector
from nebula.algorithms.redknot.sparse_ffn import (
    apply_sparse_ffn,
    select_important_tokens,
    token_importance,
)
from sglang.srt.runtime_context import get_parallel, get_server_args

if TYPE_CHECKING:
    from sglang.srt.managers.schedule_batch import ScheduleBatch
    from sglang.srt.model_executor.forward_batch_info import ForwardBatch
    from sglang.srt.model_executor.model_runner import ModelRunner

_profile_collector_cache: Optional[HeadStatsCollector] = None
# "stash_alone": the profiling hook calls `observe_layer` + `stash_alone_attention`
# (calibration chunk run with no prefix). "pair_with_stash": it calls
# `observe_prefix_shift(..., prefix_len=_profile_prefix_len)` instead (same
# chunk run behind a filler prefix) — see `set_profile_mode`.
_profile_mode: str = "stash_alone"
_profile_prefix_len: int = 0


def should_run(batch: "ScheduleBatch", forward_batch: "ForwardBatch") -> bool:
    """Use eager profiling for one uncached request with PIC enabled.

    Cache priming and head reuse retain native PIC execution and z_off capture.
    """
    if not forward_batch.forward_mode.is_extend():
        return False
    if batch is None or len(batch.reqs) != 1:
        return False
    req = batch.reqs[0]
    if getattr(req, "pic_hit_segments", ()) or any(getattr(req, "pic_segment_cacheable", ()) or ()):
        return False
    return True


def _get_or_build_profile_collector() -> HeadStatsCollector:
    """Keep profiling observations for the scheduler's calibration run."""
    global _profile_collector_cache
    if _profile_collector_cache is None:
        _profile_collector_cache = HeadStatsCollector()
    return _profile_collector_cache


def reset_profile_collector() -> None:
    """Clear whatever this process's profile collector has accumulated so
    far. Meant to be invoked exactly ONCE per calibration run, before the
    driver's first `engine.generate(...)` call — every calibration text after
    that accumulates into the same collector (see
    `tools/redknot/profile_heads.py`); there is no more per-config
    reset since there is no more per-config classification to isolate.

    At that point the collector may not be built yet (it's only lazily built
    inside `run_prefill()`). Build-or-get it here via the same cache
    `run_prefill` uses, so this reset doesn't race the very first prefill.
    """
    from nebula.integrations.sglang.server_args import resolve_algorithm

    algorithm = resolve_algorithm(get_server_args())
    if algorithm is None or algorithm.name != "redknot" or not algorithm.settings.profile:
        raise RuntimeError(
            "head profiling requires pic_enable=True, RedKnot, and pic_redknot_profile_enable=True"
        )
    _get_or_build_profile_collector().reset()
    global _profile_mode, _profile_prefix_len
    _profile_mode = "stash_alone"
    _profile_prefix_len = 0


def set_profile_mode(mode: str, prefix_len: int = 0) -> None:
    """Switch what the profiling hook in `_run_manual_layer` does on the next
    `engine.generate(...)` calls, for the `prefix_shift` signal's two-pass
    collection (see `head_profiler.py`'s module docstring):

    - `"stash_alone"`: the calibration text is being run with no prefix —
      accumulate `edge_mass` and stash this run's whole attention matrix
      (`HeadStatsCollector.stash_alone_attention`) for later comparison.
    - `"pair_with_stash"`: the SAME text is now running behind a filler
      prefix of `prefix_len` tokens — compare against the stashed matrix
      (`HeadStatsCollector.observe_prefix_shift`) instead of accumulating
      `edge_mass` (that text is prefix-contaminated for that purpose).

    Meant to be invoked via `Engine.collective_rpc("redknot_profile_set_mode",
    mode=..., prefix_len=...)` — same subprocess-isolation reason as
    `reset_profile_collector`'s docstring.
    """
    if mode not in ("stash_alone", "pair_with_stash"):
        raise ValueError(f"unknown profile mode: {mode!r}")
    global _profile_mode, _profile_prefix_len
    _profile_mode = mode
    _profile_prefix_len = prefix_len


def export_profile_result(
    output_path: str,
    num_layers: Optional[int] = None,
    num_heads: Optional[int] = None,
    target_global_ratio: Optional[float] = None,
    local_window: Optional[int] = None,
    sink_size: Optional[int] = None,
    dense_prefix_layers: Optional[int] = None,
) -> None:
    """Classify the CURRENT profile collector's fully-accumulated stats (every
    calibration text the driver has run through it so far) via
    `head_profiler.classify_heads` and write the resulting `HeadClassConfig`
    straight to `output_path` (`HeadClassConfig.to_json`'s schema — the driver
    reads it back with `HeadClassConfig.from_json`, no further aggregation
    needed, since there is exactly one classification pass now — see
    `head_profiler.py`'s module docstring). Meant to be invoked once, at the
    very end of the calibration run, via
    `Engine.collective_rpc("redknot_profile_export", ...)` (see
    `Scheduler.redknot_profile_export`), because the collector lives in the
    scheduler subprocess, not in the driver process.
    """
    from nebula.algorithms.redknot.head_profiler import (
        DEFAULT_TARGET_GLOBAL_RATIO,
        classify_heads,
    )

    if _profile_collector_cache is None:
        raise RuntimeError(
            "no profiling data collected — was pic_redknot_profile_enable=True "
            "for the request run before this export?"
        )
    server_args = get_server_args()
    hf_config = model_config_of(server_args).hf_config
    cfg = classify_heads(
        _profile_collector_cache,
        num_layers=num_layers if num_layers is not None else hf_config.num_hidden_layers,
        num_heads=num_heads if num_heads is not None else hf_config.num_attention_heads,
        target_global_ratio=(
            target_global_ratio if target_global_ratio is not None else DEFAULT_TARGET_GLOBAL_RATIO
        ),
        local_window=local_window if local_window is not None else DEFAULT_LOCAL_WINDOW,
        sink_size=sink_size if sink_size is not None else server_args.pic_redknot_sink_size,
        dense_prefix_layers=(
            dense_prefix_layers
            if dense_prefix_layers is not None
            else server_args.pic_redknot_dense_prefix_layers
        ),
    )
    cfg.to_json(output_path)


def _run_manual_layer(
    layer,
    layer_idx: int,
    head_config: HeadClassConfig,
    settings: RedKnotSetting,
    profile_collector: HeadStatsCollector,
    forward_batch: "ForwardBatch",
    hidden_states: torch.Tensor,
    residual: Optional[torch.Tensor],
):
    hidden_states, residual = prepare_attention(
        layer, hidden_states, residual, forward_batch
    )
    self_attn = layer.self_attn
    assert (
        self_attn.q_lora_rank is None
    ), "RedKnot profiling requires MLA without Q-LoRA"

    # MLA shares one compressed latent across heads. Head selection applies
    # after decompression, in the attention computation.
    q, kv_a, k_pe = compute_fresh_qk_compressed(
        self_attn, hidden_states, forward_batch.positions
    )
    get_token_to_kv_pool().set_mla_kv_buffer(
        self_attn.attn_mha, forward_batch.out_cache_loc, kv_a.unsqueeze(1), k_pe
    )
    k, v = decompress_kv(self_attn, kv_a, k_pe)

    if _profile_mode == "pair_with_stash":
        profile_collector.observe_prefix_shift(
            layer_idx,
            q,
            k,
            forward_batch.positions,
            self_attn.scaling,
            prefix_len=_profile_prefix_len,
        )
    else:
        profile_collector.stash_alone_attention(
            layer_idx,
            q,
            k,
            forward_batch.positions,
            self_attn.scaling,
            sink_size=head_config.sink_size,
            window=DEFAULT_LOCAL_WINDOW,
        )

    prefix_len = forward_batch.extend_prefix_lens_cpu[0]
    if prefix_len:
        # Radix hits and earlier prefill chunks share the request's full KV map.
        slots = get_req_to_token_pool().req_to_token[
            forward_batch.req_pool_indices[0], :prefix_len + q.shape[0]
        ]
        kv_a_all, k_pe_all = get_token_to_kv_pool().get_mla_kv_buffer(
            self_attn.attn_mha, slots, q.dtype
        )
        k, v = decompress_kv(self_attn, kv_a_all.squeeze(1), k_pe_all)

    parallel = get_parallel()
    local_idx, other_idx = head_config.head_index_groups(
        layer_idx, tp_rank=parallel.attn_tp_rank, tp_size=parallel.attn_tp_size,
    )
    seq_len, num_heads, _ = q.shape
    attn_out = q.new_empty(seq_len, num_heads, self_attn.v_head_dim)
    if other_idx:
        attn_out[:, other_idx, :] = causal_attention(
            q[:, other_idx, :], k[:, other_idx, :], v[:, other_idx, :], self_attn.scaling
        )
    if local_idx:
        window, sink = head_config.local_window_and_sink(layer_idx)
        attn_out[:, local_idx, :] = windowed_attention_with_sink(
            q[:, local_idx, :],
            k[:, local_idx, :],
            v[:, local_idx, :],
            self_attn.scaling,
            window,
            sink,
        )

    attn_out, _ = self_attn.o_proj(attn_out.reshape(seq_len, -1))
    def _mlp(x: torch.Tensor) -> torch.Tensor:
        return layer.mlp(x, forward_batch, None)

    def _scheduled_mlp(x):
        if settings.is_dense_layer(layer_idx):
            return _mlp(x)
        importance = token_importance(x)
        keep_mask = select_important_tokens(importance, settings, layer_idx)
        return apply_sparse_ffn(x, _mlp, keep_mask)

    return finish_attention_and_ffn(layer, attn_out, forward_batch, _scheduled_mlp)


def run_prefill(
    model_runner: "ModelRunner",
    batch: "ScheduleBatch",
    forward_batch: "ForwardBatch",
    pic_algorithm,
) -> GenerationBatchResult:
    settings = pic_algorithm.settings
    head_config = settings.head_config
    profile_collector = _get_or_build_profile_collector()

    model = model_runner.model

    with forward_context(ForwardContext(attn_backend=model_runner.attn_backend)):
        model_runner.attn_backend.init_forward_metadata(forward_batch)

        hidden_states = model.model.embed_tokens(forward_batch.input_ids)
        residual = None
        for layer_idx, layer in enumerate(model.model.layers):
            hidden_states, residual = _run_manual_layer(
                layer,
                layer_idx,
                head_config,
                settings,
                profile_collector,
                forward_batch,
                hidden_states,
                residual,
            )

        final_hidden, _ = model.model.norm(hidden_states, residual)
        last_row = final_hidden[-1:]
        logits_metadata = LogitsMetadata.from_forward_batch(forward_batch)
        logits = model.logits_processor._get_logits(
            last_row, model.lm_head, logits_metadata
        )
        logits_output = LogitsProcessorOutput(next_token_logits=logits)

    next_token_ids = model_runner.sample(logits_output, forward_batch)
    batch_result = GenerationBatchResult(
        logits_output=logits_output,
        can_run_cuda_graph=False,
        expert_distribution_metrics=None,
        routed_experts_output=None,
        indexer_topk_output=None,
    )
    batch_result.next_token_ids = next_token_ids
    return batch_result
