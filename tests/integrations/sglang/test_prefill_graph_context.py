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
