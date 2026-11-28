"""CPU lifecycle coverage; SGLANG_SOURCE_ROOT may point to a native source repo."""
import ast
import importlib.util
import os
import sys
from collections import deque
from pathlib import Path
from types import ModuleType, SimpleNamespace as NS
from unittest.mock import Mock

import pytest


def _method(path, class_name, name, namespace):
    tree = ast.parse(path.read_text())
    cls = next(node for node in tree.body if getattr(node, "name", None) == class_name)
    method = next(node for node in cls.body if getattr(node, "name", None) == name)
    method.decorator_list = []
    module = ast.Module(
        body=[*ast.parse("from __future__ import annotations").body, method],
        type_ignores=[],
    )
    exec(compile(module, str(path), "exec"), namespace)
    return namespace[name]


@pytest.fixture
def methods(monkeypatch):
    root = Path(__file__).resolve().parents[3]
    if os.environ.get("SGLANG_SOURCE_ROOT"):
        native = Path(os.environ["SGLANG_SOURCE_ROOT"]) / "python/sglang"
    else:
        spec = importlib.util.find_spec("sglang")
        if spec is None:
            pytest.skip("Install SGLang or set SGLANG_SOURCE_ROOT")
        native = Path(spec.origin).parent
    mode = object()
    parallel = NS(tp_size=1, dp_size=1, pp_size=1, attn_cp_size=1)
    module = ModuleType("sglang.srt.model_executor.forward_batch_info")
    module.ForwardMode = NS(EXTEND=mode)
    monkeypatch.setitem(sys.modules, module.__name__, module)
    helper = _method(
        root / "python/nebula/integrations/sglang/serving/scheduler.py",
        "NebulaSchedulerMixin", "_pic_process_ready_final_result",
        {"get_parallel": lambda: parallel},
    )
    loop = _method(
        native / "srt/disaggregation/prefill.py",
        "SchedulerDisaggregationPrefillMixin", "event_loop_overlap_disagg_prefill",
        {"deque": deque, "torch": NS(empty=lambda *args, **kw: None, int32=None)},
    )
    return helper, loop, mode, parallel


class _Event:
    def __init__(self, ready=True):
        self.ready = ready

    def query(self):
        return self.ready

    def synchronize(self):
        raise AssertionError("Readiness checking must not synchronize")


def _req(rid):
    return NS(rid=rid, is_pic_combine=True, pic_scatter_single_seg=False,
              inflight_middle_chunks=0, grammar=None, origin_input_ids=[1, 2], extend_end=2)


def _batch(req, mode):
    batch = NS(reqs=[req], forward_mode=mode, sampling_info=object())
    batch.copy = lambda: batch
    return batch


def _scheduler():
    return NS(server_args=NS(pic_algorithm="hypic"), is_generation=True, enable_lora=False,
              spec_algorithm=NS(is_none=lambda: True), chunked_req=None,
              result_queue=deque(), process_batch_result=Mock())


def test_ready_final_combine_retires_fifo_once(methods):
    helper, _, mode, _ = methods
    old, selected, tail = [_batch(_req(rid), mode) for rid in ("old", "selected", "tail")]
    result, later = NS(copy_done=_Event(), delay_sample_func=None), object()
    scheduler = _scheduler()
    scheduler.result_queue.extend([(old, result), (tail, later)])
    sampling = selected.sampling_info

    assert helper(scheduler, selected)

    scheduler.process_batch_result.assert_called_once_with(old, result)
    assert list(scheduler.result_queue) == [(tail, later)]
    assert selected.sampling_info is sampling
    assert selected.reqs[0].rid == "selected"


@pytest.mark.parametrize("case", ["shared", "unready", "delayed", "oldchunk", "newchunk",
                                  "owner", "grammar", "lora", "native", "nocopy", "tp"])
def test_ineligible_result_keeps_original_fifo(methods, case):
    helper, _, mode, parallel = methods
    old, selected = [_batch(_req(rid), mode) for rid in ("old", "selected")]
    result = NS(copy_done=_Event(), delay_sample_func=None)
    scheduler = _scheduler()
    scheduler.result_queue.append((old, result))
    if case == "shared": selected.reqs = old.reqs
    elif case == "unready": result.copy_done.ready = False
    elif case == "delayed": result.delay_sample_func = lambda: result
    elif case == "oldchunk": old.reqs[0].inflight_middle_chunks = 1
    elif case == "newchunk": selected.reqs[0].extend_end = 1
    elif case == "owner": scheduler.chunked_req = old.reqs[0]
    elif case == "grammar": selected.reqs[0].grammar = object()
    elif case == "lora": scheduler.enable_lora = True
    elif case == "native": old.reqs[0].is_pic_combine = False
    elif case == "nocopy": result.copy_done = None
    elif case == "tp": parallel.tp_size = 2

    assert not helper(scheduler, selected)
    assert list(scheduler.result_queue) == [(old, result)]
    scheduler.process_batch_result.assert_not_called()


@pytest.mark.parametrize("ready", [True, False])
def test_overlap_keeps_selection_sampling_and_forward_lifetimes(methods, ready):
    helper, loop, mode, _ = methods
    scheduler = _scheduler()
    batches = [_batch(_req(rid), mode) for rid in ("first", "second")]
    actions, depths, selected = [], [], []

    class Finished(Exception):
        pass

    def select(**kwargs):
        batch = batches[len(selected)]
        selected.append(batch)
        actions.append(("select", batch.reqs[0].rid))
        return NS(running_batch=scheduler.running_batch, batch_to_run=batch)

    def launch(batch):
        assert batch is selected[-1]
        depths.append(len(scheduler.result_queue) + 1)
        actions.append(("launch", batch.reqs[0].rid))
        return NS(copy_done=_Event(ready), delay_sample_func=None)

    def process(batch, result):
        actions.append(("retire", batch.reqs[0].rid))

    def sample(result, batch):
        actions.append(("sample", batch.reqs[0].rid))
        if batch is batches[1]:
            raise Finished

    scheduler.process_batch_result = process
    scheduler._pic_process_ready_final_result = lambda batch: helper(scheduler, batch)
    scheduler._is_continuous_input_polling_enabled = lambda: False
    scheduler.ingest_requests = lambda **kwargs: []
    scheduler._pic_drain = lambda: None
    scheduler.gracefully_exit = scheduler._engine_paused = scheduler.enable_staging = False
    scheduler.last_batch, scheduler.running_batch = None, object()
    scheduler._deferred_input_requests = []
    scheduler.disagg_prefill_bootstrap_queue = NS(pop_bootstrapped=lambda: [])
    scheduler.waiting_queue = []
    scheduler.ngram_embedding_manager = NS(prepare_for_forward=lambda batch, **kw: batch)
    scheduler.get_next_disagg_prefill_batch_to_run = select
    scheduler.run_batch = launch
    scheduler._apply_war_barrier = lambda: None
    scheduler.process_disagg_prefill_inflight_queue = lambda: None
    scheduler.launch_batch_sample_if_needed = sample

    with pytest.raises(Finished):
        loop(scheduler)

    assert selected == batches
    assert [item for item in actions if item[0] == "launch"] == [
        ("launch", "first"), ("launch", "second")]
    assert [item for item in actions if item[0] == "retire"] == [("retire", "first")]
    assert actions.index(("select", "second")) < actions.index(("retire", "first"))
    assert (actions.index(("retire", "first")) < actions.index(("launch", "second"))) is ready
    assert actions.index(("retire", "first")) < actions.index(("sample", "second"))
    assert actions.index(("launch", "second")) < actions.index(("sample", "second"))
    assert scheduler.result_queue[0][0] is batches[1]
    assert len(scheduler.result_queue) == 1 and max(depths) <= 2
