"""Score independent hits and compact rows at native decoder boundaries."""
from __future__ import annotations

from copy import copy
from dataclasses import dataclass
from itertools import accumulate

import torch

from nebula.algorithms.interface import TokenSelectionInput, valid_checkpoint_layer
from nebula.integrations.sglang.attention.flashattention import _pic_rotate
from nebula.integrations.sglang.execution.native_layer import decompress_kv
from nebula.integrations.sglang.execution.segment_plan import independent_hit_segments
from nebula.integrations.sglang.execution.segment_forward import (
    SegmentForward, bind_segment_forward, build_segment_forward, segment_batch_view, select_segment_forward,
)
from sglang.srt.layers.layer_boundary.residual.stream import ResidualStream
from sglang.srt.model_executor.forward_context import get_attn_backend, get_token_to_kv_pool
from sglang.srt.runtime_context import get_parallel
from sglang.srt.state_capturer.routed_experts import get_global_experts_capturer


@dataclass
class TokenSelection:
    layer_id: int
    translator: object
    selected: list[list[int]] | None = None
    compact: tuple[SegmentForward, torch.Tensor] | None = None


def enable_token_selection(result, model, *args, **kwargs):
    model.supports_pic_token_selection = True
    from sglang.srt.runtime_context import get_server_args
    from nebula.integrations.sglang.server_args import resolve_algorithm

    args = get_server_args()
    algorithm = resolve_algorithm(args)
    if algorithm is not None and algorithm.settings.correction_kind == "token":
        layer = model.layers[algorithm.settings.check_layers[0]]
        if _can_graph_select_before_ffn(layer, algorithm, args):
            # Only this layer's startup capture moves the existing named range.
            finish = layer.attn_boundary.finish

            def finish_attention(hidden_states, forward_batch):
                return _mark_selection_boundary(finish(hidden_states, forward_batch), forward_batch)

            layer.attn_boundary.finish = finish_attention
        else:
            layer.pic_selection_boundary = True
    return result


def _can_graph_select_before_ffn(layer, algorithm, args):
    from nebula.algorithms.a3 import A3Algorithm
    from nebula.algorithms.cacheblend import CacheBlendAlgorithm

    if type(algorithm) not in (A3Algorithm, CacheBlendAlgorithm) or not (
        algorithm.settings.has_recompute_budget and algorithm.settings.check_layers == (1,)
        and args.tp_size == args.pp_size == 1 and args.moe_a2a_backend == "none"
        and not args.enable_lora and not args.enable_eplb and not args.speculative_algorithm
        and args.expert_distribution_recorder_mode is None
    ):
        return False
    from sglang.srt.models.qwen3_moe import Qwen3MoeDecoderLayer, Qwen3MoeSparseMoeBlock

    if (type(layer) is not Qwen3MoeDecoderLayer or type(layer.mlp) is not Qwen3MoeSparseMoeBlock
            or layer.mlp.ep_size != 1):
        return False
    # Batch-wide activation quantization would depend on dropped rows.
    quant = layer.mlp.experts.quant_config
    return quant is None or (quant.get_name() == "fp8" and quant.weight_block_size == [128, 128])


def _mark_selection_boundary(hidden_states, forward_batch):
    from sglang.srt.model_executor.runner_backend_utils.breakable_cuda_graph import (
        is_in_breakable_cuda_graph, mark_graph_boundary,
    )

    if is_in_breakable_cuda_graph():
        stream = forward_batch.residual_stream
        output, residual = stream.export(hidden_states)
        update = stream.pending.update if stream.pending is not None else None
        output, residual, update = mark_graph_boundary("pic_selection", output, residual, update)
        hidden_states, forward_batch.residual_stream = ResidualStream.from_handoff(output, residual, update)
    return hidden_states


def forward_token_selection_layer(original, layer, positions, hidden_states, forward_batch, *args, **kwargs):
    selection = getattr(forward_batch, "pic_token_selection", None)
    if selection is None:
        hidden_states = original(layer, positions, hidden_states, forward_batch, *args, **kwargs)
        if getattr(layer, "pic_selection_boundary", False):
            return _mark_selection_boundary(hidden_states, forward_batch)
        return hidden_states
    hidden_states = original(layer, forward_batch.positions, hidden_states, forward_batch, *args, **kwargs)
    if layer.self_attn.attn.layer_id == selection.layer_id:
        hidden_states = finish_token_selection(forward_batch, hidden_states)
    return hidden_states


def _prefill_output_rows(model, batch):
    """Only a terminal, internal scatter can discard its sampled token."""
    reqs = getattr(batch, "pic_reqs", None)
    if not reqs or not any(getattr(r, "pic_retire_only", False) for r in reqs):
        return None
    from sglang.srt.layers.sampler import Sampler
    from sglang.srt.model_executor.forward_batch_info import ForwardMode

    args = model.server_args
    info = batch.sampling_info
    if not (
        args.disaggregation_mode == "prefill" and args.tp_size == args.pp_size == 1
        and not args.enable_lora and not args.speculative_algorithm
        and batch.forward_mode == ForwardMode.EXTEND and batch.batch_size == len(reqs)
        and batch.extend_seq_lens_cpu is not None and len(batch.extend_seq_lens_cpu) == len(reqs)
        and batch.global_num_tokens_cpu is None and batch.ngram_embedding_info is None
        and not batch.capture_hidden_mode and not batch.return_logprob and not batch.is_prefill_only
        and type(model.sampler) is Sampler and model.sampling_observer is None
        and info is not None and info.is_all_greedy and info.grammars is None
        and not info.has_custom_logit_processor and not info.has_watermark_candidates
        and info.logit_bias is None and info.acc_additive_penalties is None
        and info.acc_scaling_penalties is None and not (
            info.penalizer_orchestrator and info.penalizer_orchestrator.is_required
        )
        and info.sampling_mask_batch_indices is None and info.sampling_support_logprobs_capture_indices is None
    ):
        return None
    rows = []
    for i, req in enumerate(reqs):
        if req.beam_group is not None or req.grammar is not None:
            return None
        if (getattr(req, "pic_retire_only", False) and req.pic_scatter_single_seg
                and req.pic_combine is None and not req.inflight_middle_chunks
                and not req.pending_bootstrap and req.extend_end == len(req.origin_input_ids)
                and not req.return_sampling_mask and not req.return_hidden_states
                and not req.return_routed_experts and not req.return_indexer_topk
                and not req.return_pooled_hidden_states):
            continue
        rows.append(i)
    return rows if len(rows) < len(reqs) else None


def sample_prefill_rows(original, runner, logits_output, forward_batch):
    """Greedy sampling reads only logits. Restore native placeholder IDs for scatter."""
    rows = forward_batch.__dict__.pop("_pic_sample_rows", None)
    ids = original(runner, logits_output, forward_batch)
    if rows is None:
        return ids
    return ids.new_zeros((forward_batch.batch_size,)).index_copy_(0, rows, ids)


def forward_token_selection_logits(original, processor, input_ids, hidden_states, lm_head, logits_metadata, *args, **kwargs):
    trim = getattr(logits_metadata, "_pic_head_rows", None)
    if trim is not None:
        live, rows = trim
        if not rows:
            from sglang.srt.layers.logits_processor import LogitsProcessorOutput

            live.is_prefill_only = True
            return LogitsProcessorOutput(next_token_logits=None)
        # Only the eager head needs a compact view. Its cumulative ends must
        # still point into the original, unmodified transformer output.
        from sglang.srt.layers.logits_processor import should_apply_lm_head_quant_method

        if (hidden_states.dtype != torch.bfloat16 or hasattr(lm_head, "set_lora")
                or processor.use_fp32_lm_head or processor.rl_on_policy_target is not None
                or getattr(getattr(lm_head, "weight", None), "dtype", None) != hidden_states.dtype
                or should_apply_lm_head_quant_method(lm_head, getattr(lm_head, "quant_method", None))):
            return original(processor, input_ids, hidden_states, lm_head, logits_metadata, *args, **kwargs)
        ends = list(accumulate(logits_metadata.extend_seq_lens_cpu))
        lengths = [ends[i] - (ends[rows[j - 1]] if j else 0) for j, i in enumerate(rows)]
        indices, sizes = torch.tensor([rows, lengths], device="cpu").to(hidden_states.device, non_blocking=True)
        logits_metadata = copy(logits_metadata)
        logits_metadata.extend_seq_lens = sizes
        logits_metadata.extend_seq_lens_cpu = lengths
        if logits_metadata.next_token_logits_buffer is not None:
            logits_metadata.next_token_logits_buffer = logits_metadata.next_token_logits_buffer[:len(rows)]
        live._pic_sample_rows = indices
    if getattr(logits_metadata, "pic_token_selection", None) is not None:
        input_ids = logits_metadata.input_ids
    return original(processor, input_ids, hidden_states, lm_head, logits_metadata, *args, **kwargs)


def validate_selection(positions, hit_chunks, device):
    """Check external correction output before positions index any tensor."""
    if (not isinstance(positions, torch.Tensor) or positions.ndim != 1
            or positions.dtype not in (torch.int32, torch.int64)):
        raise ValueError("selected_positions must be a one-dimensional integer tensor")
    positions = positions.to(device=device, dtype=torch.int64)
    member = torch.zeros_like(positions, dtype=torch.bool)
    for start, end in hit_chunks:
        member |= (positions >= start) & (positions < end)
    # CUDA asserts stay on stream; CPU fails synchronously before tensor indexing.
    torch._assert_async(member.all(), "selected_positions must belong to candidate HIT chunks")
    return positions


def _cached_key(attn, pool, slots, start):
    # Cached keys already include their within-segment positions.
    offset = torch.full((slots.shape[0],), start, dtype=torch.int64, device=slots.device)
    if not hasattr(attn, "attn_mha"):
        return _pic_rotate(pool.get_key_buffer(attn.layer_id)[slots], attn.rotary_emb, offset)
    kv_a, k_pe = pool.get_mla_kv_buffer(attn.attn_mha, slots)
    k_pe = _pic_rotate(k_pe, attn.rotary_emb, offset)
    return decompress_kv(attn, kv_a.squeeze(1), k_pe)[0]


def prepare_token_selection(model_runner, batch, forward_batch, pic_algorithm):
    model = model_runner.model
    layers = pic_algorithm.settings.check_layers
    if not valid_checkpoint_layer(layers) or layers[0] >= len(model.model.layers):
        raise ValueError("PIC checkpoint selector requires exactly one valid decoder layer")

    if not getattr(model.model, "supports_pic_token_selection", False):
        raise RuntimeError("PIC token selection requires SGLang's check-layer handoff")
    args = model_runner.server_args
    if (args.pp_size != 1 or args.attn_cp_size != 1 or args.dcp_size != 1
            or forward_batch.global_num_tokens_cpu is not None):
        raise ValueError("PIC token selection requires unpadded prefill with PP=1 and CP=1")

    attn = model.model.layers[layers[0]].self_attn
    if hasattr(attn, "attn_mha") and (attn.q_lora_rank is not None or attn.use_dsa):
        raise ValueError("PIC content selection requires non-DSA MHA without Q-LoRA")
    if forward_batch.input_embeds is not None or forward_batch.replace_embeds is not None:
        raise ValueError("PIC token selection requires token IDs without embedding overrides")
    if forward_batch.is_prefill_only and (
        forward_batch.token_indices_to_pool is not None
        or forward_batch.multi_item_delimiter_indices is not None
    ):
        raise ValueError("PIC token selection cannot score untrimmed prompt positions")
    capture = forward_batch.capture_hidden_mode
    if model.capture_aux_hidden_states or (capture is not None and capture.is_full()):
        raise ValueError("PIC token selection cannot return hidden states for all prompt rows")
    if get_global_experts_capturer() is not None:
        raise ValueError("PIC token selection cannot capture routed experts with compacted rows")

    plan = build_segment_forward(batch, forward_batch, score_hits=True)
    if model_runner.attn_tp_sequence_sharded(plan.input_ids.numel()):
        raise ValueError("PIC token selection requires replicated token rows across attention TP ranks")
    view = segment_batch_view(model_runner, forward_batch, plan)
    # The selector changes the batch inside the ordinary layer loop.
    view.tbo_split_seq_index = None
    view.pic_token_selection = TokenSelection(layers[0], model_runner.kv_index_translator)
    return view


def score_token_selection(attn, q, batch, k=None):
    """Read check-layer projections before the attention layer writes hit KV."""
    algorithm = batch.pic_algorithm
    settings = algorithm.settings
    plan = batch.pic_segment_forward
    pool = get_token_to_kv_pool()
    if settings.needs_fresh_k and k is None:
        kv_a, k_pe = pool.get_mla_kv_buffer(attn.attn_mha, batch.out_cache_loc)
        k, _ = decompress_kv(attn, kv_a.squeeze(1), k_pe)
    if settings.needs_fresh_k and settings.needs_query_q and k.shape[1] != q.shape[1]:
        # A3 concatenates query heads; GQA shares each key across its query group.
        if q.shape[1] % k.shape[1]:
            raise ValueError("Query heads must be divisible by KV heads")
        k = k.repeat_interleave(q.shape[1] // k.shape[1], dim=1)
    group = get_parallel().attn_tp_group
    selected = []
    # A subclass can replace selection, so each concrete class opts in separately.
    validate_positions = not vars(type(algorithm)).get("selection_returns_candidate_positions", False)
    for idx, req in enumerate(batch.pic_reqs):
        hits = sorted(independent_hit_segments(req), key=lambda hit: hit[0])
        hit_keys = {(start, end): key for start, end, key in hits}
        candidates = algorithm.candidate_chunks(tuple(hit_keys))
        if not candidates:
            selected.append([])
            continue
        score_rows = {work.span: slice(work.real_row_start, work.row_end) for work in plan.works
                      if work.request == idx and work.kind == "score"}
        # External selectors may restrict an independent hit to a subrange.
        for start, end in candidates:
            if (start, end) not in score_rows:
                hit_start, hit_end = next(span for span in hit_keys if span[0] <= start <= end <= span[1])
                row = score_rows[hit_start, hit_end].start
                score_rows[start, end] = slice(row + start - hit_start, row + end - hit_start)
        query = tuple(req.pic_segments[-1])
        state = TokenSelectionInput(
            fresh_k_by_chunk=tuple(
                k[score_rows[span]] for span in candidates
            ) if settings.needs_fresh_k else (),
            old_k_by_chunk=tuple(
                _cached_key(attn, pool, req.pic_segment_entries[hit_keys[span]].full_kv_slots, span[0])
                for span in candidates
            ) if settings.needs_old_k else (),
            query_q=q[score_rows[query]] if settings.needs_query_q and query[0] < query[1] else q[:0],
            hit_chunks=candidates,
            reduce_head_scores=group.all_reduce if group.world_size > 1 else None,
            head_partition_count=group.world_size,
        )
        positions = algorithm.select(state)
        if validate_positions:
            positions = validate_selection(positions, candidates, q.device)
        selected.append(positions.tolist())
    batch.pic_token_selection.selected = selected


def finish_token_selection(batch, hidden_states, *, prepare_metadata=True):
    """Install compact rows after all checkpoint scores and KV are available."""
    selection = batch.pic_token_selection
    if selection.selected is None:
        raise RuntimeError("PIC checkpoint layer did not score its projected rows")

    scoring_plan = batch.pic_segment_forward
    plan, rows = selection.compact or select_segment_forward(scoring_plan, selection.selected)
    selection.compact = None
    selection.selected = None

    stream = batch.residual_stream
    output, residual = stream.export(hidden_states)
    update = stream.pending.update if stream.pending is not None else None
    output, batch.residual_stream = ResidualStream.from_handoff(
        output[rows], residual[rows] if residual is not None else None, update,
    )
    bind_segment_forward(batch, plan, selection.translator)
    if prepare_metadata:
        get_attn_backend().init_forward_metadata(batch)
    if batch.pic_algorithm.requires_global_scoring_prefix:
        for work in scoring_plan.works:
            if work.kind == "score":
                batch.pic_reqs[work.request].pic_global_scoring_len = work.span[1]
    return output


def forward_token_selection_graph(original, runner, batch, static_batch, static_tokens,
                                  raw_tokens, shape_key, **kwargs):
    """Join startup-captured token buckets without capturing a request layout.

    Replay the full bucket to the checkpoint boundary, use the ordinary selector
    handoff, then resume the compact bucket at the same boundary. Attention
    keeps its native eager breaks in both ranges. Existing captured activation
    addresses carry the handoff; capture-pool lifetime still governs memory.
    """
    if getattr(batch, "pic_token_selection", None) is None:
        if not runner._is_full_backend:
            rows = _prefill_output_rows(runner.model_runner, batch)
            if rows is not None:
                static_batch._pic_head_rows = batch, rows
                try:
                    return original(runner, batch, static_batch, static_tokens, raw_tokens, shape_key, **kwargs)
                finally:
                    del static_batch._pic_head_rows
        return original(runner, batch, static_batch, static_tokens, raw_tokens, shape_key, **kwargs)

    backend = runner.backend
    original_replay = backend.replay

    def replay_selected(key, replay_batch, **replay_kwargs):
        graph = backend.captured_graph(key)
        original_replay(key, replay_batch, end="pic_selection")
        output, residual, update = graph.boundary("pic_selection")
        output, batch.residual_stream = ResidualStream.from_handoff(output, residual, update)
        # load_batch prepares compact metadata immediately after this handoff.
        output = finish_token_selection(batch, output, prepare_metadata=False)
        residual = batch.residual_stream.residual
        compact = runner.load_batch(batch, **kwargs)
        compact.pic_token_selection = batch.pic_token_selection
        capacity = len(compact.input_ids)
        compact_key = runner._shape_key(capacity, batch)
        suffix = backend.captured_graph(compact_key)
        targets = suffix.boundary("pic_selection")
        for target, value in zip(targets[:2], (output, residual)):
            if target is None or value is None:
                if target is not value:
                    raise RuntimeError("PIC graph residual handoff changed structure")
                continue
            if target.shape[0] > value.shape[0]:
                target[value.shape[0]:].zero_()
            target[:value.shape[0]].copy_(value)
        # The outer eager logits tail still owns this batch object. Give it the
        # compact token IDs/lengths while preserving the original model wrapper.
        static_batch.__dict__.update(compact.__dict__)
        with runner._prefill_forward_context(batch, num_tokens=capacity,
                                             raw_num_tokens=runner.raw_num_tokens):
            return original_replay(compact_key, compact, begin="pic_selection")

    backend.replay = replay_selected
    try:
        return original(runner, batch, static_batch, static_tokens, raw_tokens, shape_key, **kwargs)
    finally:
        backend.replay = original_replay
