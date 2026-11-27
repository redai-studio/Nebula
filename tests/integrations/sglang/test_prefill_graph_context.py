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
