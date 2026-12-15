"""PIC graph replay keeps live attention metadata in both replay paths."""

from contextlib import contextmanager
from functools import partial
from types import SimpleNamespace

import pytest


def test_default_replay_context_uses_static_batch():
    import sglang.srt.model_executor.runner.prefill_cuda_graph_runner as graphs

    live, static = object(), object()
    assert graphs.get_replay_forward_context_batch(live, static) is static


@pytest.mark.parametrize("pic_algorithm", [None, "transition"])
@pytest.mark.parametrize("path", ["body", "piecewise"])
def test_replay_keeps_live_pic_attention_context(monkeypatch, pic_algorithm, path):
    import sglang.srt.model_executor.runner.prefill_cuda_graph_runner as graphs
    from nebula.integrations.sglang.plugin import _get_replay_forward_context_batch

    monkeypatch.setattr(
        graphs, "get_replay_forward_context_batch",
        partial(_get_replay_forward_context_batch, graphs.get_replay_forward_context_batch),
    )
    live = SimpleNamespace(pic_algorithm=pic_algorithm, mm_input_embeds=None)
    static = SimpleNamespace(input_ids=None, positions=None)
    contexts = []

    @contextmanager
    def context(batch, **kwargs):
        contexts.append(batch)
        yield

    original = lambda: None
    layer = SimpleNamespace(forward=original)
    runner = SimpleNamespace(
        _is_full_backend=False, _use_draft_input_embeds=False, max_context_size=None,
        layer_model=layer, _prefill_forward_context=context,
        model_runner=SimpleNamespace(
            pp_group=SimpleNamespace(is_first_rank=False),
            model=SimpleNamespace(forward=lambda *args, **kwargs: layer.forward())),
        backend=SimpleNamespace(replay=lambda *args, **kwargs: "output"),
        _restore_qwen_bcg_hc_output=lambda value: value,
    )
    if path == "body":
        result = graphs.PrefillCudaGraphRunner._execute_body_capture(runner, live, static, 4, 3, None)
    else:
        result = graphs.PrefillCudaGraphRunner._execute_tc_piecewise(runner, live, static, 4, 3)
    assert result == "output"
    assert contexts == [live if pic_algorithm else static]
    assert layer.forward is original


def test_breakable_range_preserves_intervening_eager_calls(monkeypatch):
    import importlib

    graphs = importlib.import_module(
        "sglang.srt.model_executor.runner_backend_utils.breakable_cuda_graph.breakable_cuda_graph"
    )
    monkeypatch.setattr(graphs, "get_device_module", lambda: SimpleNamespace(current_stream=lambda: None))
    calls = []
    graph = graphs.BreakableCUDAGraph()
    graph._segments = [SimpleNamespace(replay=lambda i=i: calls.append(i)) for i in range(3)]
    graph._break_fns = [lambda: calls.append("attention"), lambda: calls.append("handoff")]
    graph._boundaries["selected"] = (2, ("state",))
    graph.replay(end="selected")
    assert calls == [0, "attention", 1, "handoff"]
    calls.clear()
    graph.replay(begin="selected")
    assert calls == [2]
    assert graph.boundary("selected") == ("state",)


def test_selection_graph_hands_compact_rows_to_existing_suffix(monkeypatch):
    import torch
    import nebula.integrations.sglang.execution.token_selection as selection

    calls = []
    full = torch.arange(6).reshape(3, 2)
    target = torch.zeros(2, 2, dtype=full.dtype)
    prefix = SimpleNamespace(replay=lambda **kw: calls.append(kw), boundary=lambda name: (full, None, None))
    suffix = SimpleNamespace(boundary=lambda name: (target, None, None))
    token_selection = object()
    batch = SimpleNamespace(pic_token_selection=token_selection)
    static = SimpleNamespace(input_ids=[0, 1, 2])

    def finish(batch, hidden, *, prepare_metadata=True):
        assert prepare_metadata is False
        batch.residual_stream.residual = None
        return hidden[[0, 2]]

    monkeypatch.setattr(selection, "finish_token_selection", finish)

    def replay(key, replay_batch, **kwargs):
        calls.append((key, kwargs))
        return target

    backend = SimpleNamespace(replay=replay, captured_graph=lambda key: prefix if key == 3 else suffix)

    @contextmanager
    def context(*args, **kwargs):
        yield

    runner = SimpleNamespace(
        backend=backend, raw_num_tokens=2,
        load_batch=lambda *args, **kwargs: SimpleNamespace(input_ids=[0, 2]),
        _shape_key=lambda capacity, batch: capacity,
        _prefill_forward_context=context,
    )
    original = lambda runner, batch, static, *args, **kwargs: runner.backend.replay(3, static)
    result = selection.forward_token_selection_graph(original, runner, batch, static, 3, 3, 3)
    assert torch.equal(result, full[[0, 2]])
    assert static.input_ids == [0, 2]
    assert static.pic_token_selection is token_selection
    assert calls == [(3, {"end": "pic_selection"}), (2, {"begin": "pic_selection"})]
    assert backend.replay is replay


def test_selection_marks_only_configured_layer(monkeypatch):
    import nebula.integrations.sglang.server_args as args
    import sglang.srt.runtime_context as runtime
    from nebula.integrations.sglang.execution.token_selection import enable_token_selection

    settings = SimpleNamespace(correction_kind="token", check_layers=(1,))
    monkeypatch.setattr(runtime, "get_server_args", lambda: object())
    monkeypatch.setattr(args, "resolve_algorithm", lambda args: SimpleNamespace(settings=settings))
    model = SimpleNamespace(layers=[SimpleNamespace() for _ in range(3)])
    enable_token_selection(None, model)
    assert model.layers[1].pic_selection_boundary
    assert not hasattr(model.layers[0], "pic_selection_boundary")
    assert not hasattr(model.layers[2], "pic_selection_boundary")


def test_qwen_checkpoint_graph_handoff_precedes_ffn(monkeypatch):
    import torch
    import nebula.integrations.sglang.execution.token_selection as selection
    import nebula.integrations.sglang.server_args as flags
    import sglang.srt.model_executor.runner_backend_utils.breakable_cuda_graph as graphs
    import sglang.srt.runtime_context as runtime
    from nebula.algorithms.a3 import A3Algorithm
    from sglang.srt.layers.layer_boundary import PLAIN_ADD
    from sglang.srt.models.qwen3_moe import Qwen3MoeDecoderLayer, Qwen3MoeSparseMoeBlock

    layer = Qwen3MoeDecoderLayer.__new__(Qwen3MoeDecoderLayer)
    torch.nn.Module.__init__(layer)
    layer.mlp = Qwen3MoeSparseMoeBlock.__new__(Qwen3MoeSparseMoeBlock)
    torch.nn.Module.__init__(layer.mlp)
    layer.mlp.ep_size = 1
    layer.mlp.experts = SimpleNamespace(quant_config=SimpleNamespace(
        get_name=lambda: "fp8", weight_block_size=[128, 128]))
    args = SimpleNamespace(tp_size=1, pp_size=1, moe_a2a_backend="none", enable_lora=False, enable_eplb=False,
                           speculative_algorithm=None, expert_distribution_recorder_mode=None)
    monkeypatch.setattr(runtime, "get_server_args", lambda: args)
    monkeypatch.setattr(flags, "resolve_algorithm", lambda _: A3Algorithm())
    monkeypatch.setattr(graphs, "is_in_breakable_cuda_graph", lambda: True)

    hidden, residual = torch.arange(3), torch.arange(3) + 5
    batch = SimpleNamespace(residual_stream=selection.ResidualStream(residual))
    calls = []
    def finish(h, b):
        calls.append("attention-finish")
        return b.residual_stream.record(h, PLAIN_ADD)
    layer.attn_boundary = SimpleNamespace(finish=finish)
    selection.enable_token_selection(None, SimpleNamespace(layers=[None, layer]))

    def mark(name, h, r, update):
        calls.append(name)
        assert h is hidden and r is residual and update is PLAIN_ADD
        return h, r, update
    monkeypatch.setattr(graphs, "mark_graph_boundary", mark)
    def original(layer, positions, h, b):
        calls.append("score-and-write-kv")
        h = layer.attn_boundary.finish(h, b)
        saved_hidden, saved_residual = b.residual_stream.export(h)
        assert saved_hidden is hidden and saved_residual is residual
        calls.append("ffn-prepare")
        return h

    result = selection.forward_token_selection_layer(original, layer, None, hidden, batch)
    assert result is hidden
    assert calls == ["score-and-write-kv", "attention-finish", "pic_selection", "ffn-prepare"]


def test_internal_scatter_head_rows():
    import torch
    from sglang.srt.layers.sampler import Sampler
    from sglang.srt.model_executor.forward_batch_info import ForwardMode
    from nebula.integrations.sglang.execution.token_selection import (
        forward_token_selection_graph, forward_token_selection_logits, sample_prefill_rows,
    )

    args = SimpleNamespace(disaggregation_mode="prefill", tp_size=1, pp_size=1,
                           enable_lora=False, speculative_algorithm=None)
    model = SimpleNamespace(server_args=args, sampler=Sampler.__new__(Sampler), sampling_observer=None)
    runner = SimpleNamespace(model_runner=model, _is_full_backend=False)
    source = SimpleNamespace(
        pic_retire_only=True, pic_scatter_single_seg=True, pic_combine=None,
        beam_group=None, grammar=None, inflight_middle_chunks=0, pending_bootstrap=False,
        extend_end=2, origin_input_ids=[2, 3], return_sampling_mask=False,
        return_hidden_states=False, return_routed_experts=False,
        return_indexer_topk=False, return_pooled_hidden_states=False,
    )
    user = SimpleNamespace(beam_group=None, grammar=None, pic_scatter_single_seg=True)
    sampling = SimpleNamespace(
        is_all_greedy=True, grammars=None, has_custom_logit_processor=False,
        has_watermark_candidates=False, logit_bias=None, acc_additive_penalties=None,
        acc_scaling_penalties=None, penalizer_orchestrator=None,
        sampling_mask_batch_indices=None, sampling_support_logprobs_capture_indices=None,
    )
    lengths = [2, 3, 2, 1]
    live = SimpleNamespace(
        pic_reqs=[source, user, source, user], batch_size=4, sampling_info=sampling,
        global_num_tokens_cpu=None, ngram_embedding_info=None, capture_hidden_mode=0,
        forward_mode=ForwardMode.EXTEND, extend_seq_lens_cpu=lengths, return_logprob=False,
        is_prefill_only=False,
    )
    static = SimpleNamespace(extend_seq_lens_cpu=lengths, extend_seq_lens=torch.tensor(lengths),
                             next_token_logits_buffer=torch.empty(4, 8))
    head = SimpleNamespace(weight=torch.eye(8, dtype=torch.bfloat16))
    processor = SimpleNamespace(use_fp32_lm_head=False, rl_on_policy_target=None)
    seen = []

    def project(_, ids, hidden, lm_head, metadata):
        seen.append(metadata.next_token_logits_buffer.shape[0])
        return hidden[metadata.extend_seq_lens.cumsum(0) - 1]

    def replay(*args):
        return forward_token_selection_logits(project, processor, None, head.weight, head, static)

    def run():
        output = forward_token_selection_graph(replay, runner, live, static, 8, 8, None)
        assert not hasattr(static, "_pic_head_rows")
        assert static.extend_seq_lens.tolist() == lengths
        if live.is_prefill_only:
            assert output.next_token_logits is None
            return
        ids = sample_prefill_rows(lambda _, logits, batch: logits.argmax(-1), model, output, live)
        assert not hasattr(live, "_pic_sample_rows")
        return ids.tolist()

    assert run() == [0, 4, 0, 7]
    live.pic_reqs = [user, source, user, source]
    assert run() == [1, 0, 6, 0]
    sampling.is_all_greedy = False
    assert run() == [1, 4, 6, 7]
    sampling.is_all_greedy = True
    sampling.logit_bias = object()
    assert run() == [1, 4, 6, 7]
    sampling.logit_bias = None
    live.pic_reqs = [source] * 4
    assert run() is None and live.is_prefill_only
    assert seen == [2, 2, 4, 4]


def test_breakable_short_attention_replays_live_rows(monkeypatch):
    import torch

    if not torch.cuda.is_available() or torch.version.hip:
        pytest.skip("CUDA graph replay")
    import sglang.srt.layers.radix_attention as attention
    from sglang.srt.model_executor.runner_backend_utils.breakable_cuda_graph import (
        BreakableCUDAGraph, BreakableCUDAGraphCapture, enable_breakable_cuda_graph,
    )

    layer = attention.RadixAttention(2, 4, 0.5, 2, 0)
    batch = SimpleNamespace(
        forward_mode=SimpleNamespace(is_extend=lambda: True), mha_return_lse=False,
        global_num_token_non_padded_cpu=12, positions=None, out_cache_loc=None,
    )
    ctx = SimpleNamespace(forward_batch=batch, attention_layers=[layer],
                          mha_companion_layers=None, num_tokens=12, raw_num_tokens=12)
    monkeypatch.setattr(attention, "get_tc_piecewise_forward_context", lambda: ctx)
    q = torch.randn(12, 8, device="cuda")
    slots = torch.zeros(24, 8, device="cuda")
    seen = []

    def write(query, key, value, current_layer, live, save):
        assert current_layer is layer and live is ctx.forward_batch
        seen.append(query.size(0))
        out = query + live.positions[:, None]
        slots.index_copy_(0, live.out_cache_loc, out)
        return out

    monkeypatch.setattr(attention, "get_attn_backend", lambda: SimpleNamespace(forward=write))
    batch.positions = torch.arange(12, device="cuda")
    batch.out_cache_loc = batch.positions
    side = torch.cuda.Stream()
    side.wait_stream(torch.cuda.current_stream())
    with torch.no_grad(), torch.cuda.stream(side), enable_breakable_cuda_graph():
        layer(q, q, q, batch)
        graph = BreakableCUDAGraph()
        with BreakableCUDAGraphCapture(graph, stream=side):
            output = layer(q, q, q, batch)
            check = output.clone()
        seen.clear()
        for count in (9, 12, 10):
            slots.zero_()
            batch.global_num_token_non_padded_cpu = ctx.raw_num_tokens = count
            batch.positions = torch.arange(count, device="cuda") + count
            batch.out_cache_loc = torch.arange(count, device="cuda") * 2 + 1
            q.normal_()
            graph.replay()
            expected = q[:count] + batch.positions[:, None]
            torch.testing.assert_close(check[:count], expected)
            assert not check[count:].count_nonzero()
            torch.testing.assert_close(slots[1:count * 2:2], expected)
            assert not slots[::2].count_nonzero()
            assert not slots[count * 2:].count_nonzero()
        assert seen == [9, 12, 10]
    side.synchronize()
