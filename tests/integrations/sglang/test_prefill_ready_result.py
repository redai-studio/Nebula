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
        {"deque": deque, "torch": NS(empty=lambda *args, **kw: None, int32=None),
         "get_parallel": lambda: parallel},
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
              result_queue=deque(), disagg_prefill_inflight_queue=[], process_batch_result=Mock())


@pytest.mark.parametrize("case", ["ok", "tp", "abort", "delayed", "retry", "postcopy",
                                  "missing", "other_rank", "partial", "host", "unrecorded"])
def test_scatter_publication_fence_is_local_to_completed_result(methods, case):
    _, _, mode, parallel = methods
    parallel.tp_size = 2 if case == "tp" else 1
    parallel.dcp_size = 1
    event = NS(cuda_event=0 if case == "unrecorded" else 7, device="cuda:0")
    result = NS(copy_done=event, delay_sample_func=object() if case == "delayed" else None)
    indices = NS(device=NS(type="cpu"), numel=lambda: 2)
    slots = NS(device="cuda:1" if case == "other_rank" else "cuda:0", is_cuda=True,
               numel=lambda: 2, _pic_xfer_indices_cpu=None if case == "missing" else indices)
    req = _req("cold")
    req.is_pic_combine = False
    req.pic_scatter_single_seg = True
    req.extend_batch_idx = 2 if case == "retry" else 1
    req.pending_bootstrap = False
    req._pic_independent_compile_spans = set() if case == "partial" else {(0, 2)}
    req.pic_miss_segment_slots = {(0, 2): (None, slots, None)}
    scheduler = _scheduler()
    scheduler._pic_hit_progress = object()
    scheduler.enable_overlap = True
    scheduler.tree_cache = NS(_hicache_controller=object() if case == "host" else None,
        mamba_allocator=None, algorithm=NS(name="epic", settings=NS(position_correction=case != "postcopy")))

    def retire(batch, result):
        assert getattr(slots, "_pic_scatter_ready", None) is (
            event if case in ("ok", "tp", "abort") else None)
        if case == "abort":
            raise RuntimeError("failed retirement")
        return True

    path = Path(__file__).resolve().parents[3] / "python/nebula/integrations/sglang/serving/scheduler.py"
    process = _method(path, "NebulaSchedulerMixin", "process_batch_result_disagg_prefill",
                      {"get_parallel": lambda: parallel,
                       "super": lambda: NS(process_batch_result_disagg_prefill=retire)})
    batch = _batch(req, mode)
    batch.reqs.append(_req("combine"))
    if case == "abort":
        with pytest.raises(RuntimeError, match="failed retirement"):
            process(scheduler, batch, result)
    else:
        assert process(scheduler, batch, result)
    assert not hasattr(slots, "_pic_scatter_ready")


def test_ready_final_combine_retires_fifo_once(methods):
    helper, _, mode, _ = methods
    old = _batch(_req("old"), mode)
    result = NS(copy_done=_Event(), delay_sample_func=None)
    scheduler = _scheduler()
    scheduler.result_queue.append((old, result))

    assert helper(scheduler)
    assert not helper(scheduler)

    scheduler.process_batch_result.assert_called_once_with(old, result)
    assert not scheduler.result_queue


@pytest.mark.parametrize("case", ["shared", "partial", "native", "mode"])
def test_late_ready_fallback_keeps_prepared_batch_guards(methods, case):
    helper, _, mode, _ = methods
    old, selected = [_batch(_req(rid), mode) for rid in ("old", "selected")]
    result = NS(copy_done=_Event(), delay_sample_func=None)
    scheduler = _scheduler()
    scheduler.result_queue.append((old, result))
    if case == "shared": selected.reqs = old.reqs
    elif case == "partial": selected.reqs[0].extend_end = 1
    elif case == "native": selected.reqs[0].is_pic_combine = False
    elif case == "mode": selected.forward_mode = object()
    assert not helper(scheduler, selected)
    assert list(scheduler.result_queue) == [(old, result)]
    scheduler.process_batch_result.assert_not_called()


@pytest.mark.parametrize("case", ["tail", "unready", "delayed", "oldchunk", "partial",
                                  "owner", "grammar", "lora", "native", "nocopy", "tp"])
def test_ineligible_result_keeps_original_fifo(methods, case):
    helper, _, mode, parallel = methods
    old, selected = [_batch(_req(rid), mode) for rid in ("old", "selected")]
    result = NS(copy_done=_Event(), delay_sample_func=None)
    scheduler = _scheduler()
    scheduler.result_queue.append((old, result))
    if case == "tail": scheduler.result_queue.append((selected, result))
    elif case == "unready": result.copy_done.ready = False
    elif case == "delayed": result.delay_sample_func = lambda: result
    elif case == "oldchunk": old.reqs[0].inflight_middle_chunks = 1
    elif case == "partial": old.reqs[0].extend_end = 1
    elif case == "owner": scheduler.chunked_req = old.reqs[0]
    elif case == "grammar": old.reqs[0].grammar = object()
    elif case == "lora": scheduler.enable_lora = True
    elif case == "native": old.reqs[0].is_pic_combine = False
    elif case == "nocopy": result.copy_done = None
    elif case == "tp": parallel.tp_size = 2

    expected = list(scheduler.result_queue)
    assert not helper(scheduler)
    assert list(scheduler.result_queue) == expected
    scheduler.process_batch_result.assert_not_called()


@pytest.mark.parametrize("ready,native_completion", [
    (True, None), (False, None), ("during_prepare", None),
    (True, "before_prepare"), (True, "during_prepare"),
    (False, "active_req"), (True, "pending_bootstrap"),
])
def test_overlap_keeps_selection_sampling_and_forward_lifetimes(methods, ready, native_completion):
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
        return NS(copy_done=_Event(ready is True), delay_sample_func=None)

    def process(batch, result):
        actions.append(("retire", batch.reqs[0].rid))

    def sample(result, batch):
        actions.append(("sample", batch.reqs[0].rid))
        if batch is batches[1]:
            raise Finished

    scheduler.process_batch_result = process
    scheduler._pic_process_ready_final_result = lambda *args: helper(scheduler, *args)
    scheduler._is_continuous_input_polling_enabled = lambda: False
    def ingest(**kwargs):
        actions.append(("ingest", len(selected)))
        if len(selected) == 1 and native_completion is not None:
            req = batches[0].reqs[0] if native_completion == "active_req" else _req("native")
            req.pending_bootstrap = native_completion == "pending_bootstrap"
            req.native_ready = native_completion != "during_prepare"
            scheduler.disagg_prefill_inflight_queue.append(req)
        return []
    scheduler.ingest_requests = ingest
    scheduler._pic_drain = lambda: actions.append(("drain", len(selected)))
    scheduler.gracefully_exit = scheduler._engine_paused = scheduler.enable_staging = False
    scheduler.last_batch, scheduler.running_batch = None, object()
    scheduler._deferred_input_requests = []
    scheduler.disagg_prefill_bootstrap_queue = NS(pop_bootstrapped=lambda: [])
    scheduler.waiting_queue = []
    def prepare(batch, **kwargs):
        actions.append(("prepare", batch.reqs[0].rid))
        if batch is batches[1]:
            if ready == "during_prepare":
                scheduler.result_queue[0][1].copy_done.ready = True
            if native_completion == "during_prepare":
                scheduler.disagg_prefill_inflight_queue[0].native_ready = True
        return batch
    scheduler.ngram_embedding_manager = NS(prepare_for_forward=prepare)
    scheduler.get_next_disagg_prefill_batch_to_run = select
    scheduler.run_batch = launch
    scheduler._apply_war_barrier = lambda: None
    def native_progress():
        queue = scheduler.disagg_prefill_inflight_queue
        if queue and queue[0].native_ready:
            actions.append(("native_done", queue.pop(0).rid))
    scheduler.process_disagg_prefill_inflight_queue = native_progress
    scheduler.launch_batch_sample_if_needed = sample

    with pytest.raises(Finished):
        loop(scheduler)

    assert selected == batches
    assert [item for item in actions if item[0] == "launch"] == [
        ("launch", "first"), ("launch", "second")]
    assert [item for item in actions if item[0] == "retire"] == [("retire", "first")]
    if ready is True:
        assert actions.index(("ingest", 1)) < actions.index(("retire", "first"))
        assert actions.index(("retire", "first")) < actions.index(("drain", 1))
        assert actions.index(("drain", 1)) < actions.index(("select", "second"))
    elif ready == "during_prepare":
        assert actions.index(("prepare", "second")) < actions.index(("retire", "first"))
    else:
        assert actions.index(("select", "second")) < actions.index(("retire", "first"))
    assert (actions.index(("retire", "first")) < actions.index(("launch", "second"))) is (ready is not False)
    assert actions.index(("retire", "first")) < actions.index(("sample", "second"))
    assert actions.index(("launch", "second")) < actions.index(("sample", "second"))
    assert scheduler.result_queue[0][0] is batches[1]
    assert len(scheduler.result_queue) == 1 and max(depths) <= 2
    if native_completion is not None:
        done = ("native_done", "first" if native_completion == "active_req" else "native")
        assert actions.count(done) == 1
        if native_completion == "before_prepare":
            assert actions.index(done) < actions.index(("drain", 1))
        else:
            assert actions.index(("launch", "second")) < actions.index(done)


@pytest.mark.parametrize("coalescing", [True, False])
def test_cached_hit_retirement_escapes_same_tick_without_reordering_other_paths(monkeypatch, coalescing):
    root = Path(__file__).resolve().parents[3]
    path = root / "python/nebula/integrations/sglang/serving/scheduler.py"
    actions, sent, arrived = [], [], []
    cached, waiting = NS(rid="cached"), NS(rid="waiting")
    def install(name, **values):
        module = ModuleType(name)
        module.__dict__.update(values)
        monkeypatch.setitem(sys.modules, name, module)
        return module
    distributed = install("torch.distributed")
    install("torch", distributed=distributed)
    mode = object()
    install("sglang.srt.disaggregation.utils", DisaggregationMode=NS(PREFILL=mode))
    install("nebula.integrations.sglang.serving.messages",
            PicControlBatchOut=lambda items: NS(items=items), PicScatterEnvelopeOut=type("Envelope", (), {}))
    def retire(scheduler, req, key, *, recomputed):
        assert recomputed is False
        actions.append(("retire", req.rid))
        scheduler._pic_out_queue.append("done:" + req.rid)
    install("nebula.integrations.sglang.transfer.scatter_xfer",
            try_push_pending=lambda s: actions.append("push"),
            drain_transfers=lambda s: (actions.append("notify"), arrived.append(True)),
            pic_scatter_retire=retire, _attn_tp_gt1=lambda s: False)
    ns = dict(get_parallel=lambda: NS(attn_tp_rank=0),
              pic_perf=NS(PIC_PERF_ENABLED=False))
    scheduler = NS(disaggregation_mode=mode, tree_cache=NS(),
                   _pic_hit_retire=[(cached, b"cached")], _pic_out_queue=["existing"],
                   waiting_queue=[waiting], _pic_scatter_coalescing_enabled=lambda: coalescing)
    scheduler._pic_retire_cached_hits = lambda: _method(
        path, "NebulaSchedulerMixin", "_pic_retire_cached_hits", ns)(scheduler)
    def hit(req):
        assert arrived
        scheduler._pic_hit_retire.append((req, b"waiting"))
        return True
    scheduler._pic_scatter_hit = hit
    def send(message):
        actions.append("send")
        sent.append(message.items)
    scheduler.ipc_channels = NS(send_to_tokenizer=NS(send_output=send))
    drain = _method(path, "NebulaSchedulerMixin", "_pic_drain", ns)

    drain(scheduler)

    if coalescing:
        assert sent == [["existing", "done:cached", "done:waiting"]]
        assert actions == [("retire", "cached"), "push", "notify", ("retire", "waiting"), "send"]
        assert not scheduler.waiting_queue and not scheduler._pic_hit_retire
        drain(scheduler)
        assert len(sent) == 1  # Neither request is retired/sent twice.
    else:
        assert sent == [["existing"]]
        assert actions == ["push", "notify", "send", ("retire", "cached")]
        assert scheduler._pic_out_queue == ["done:cached"]


def test_continuous_poll_keeps_younger_delayed_sampling_before_another_prepare(methods):
    helper, loop, mode, _ = methods
    scheduler = _scheduler()
    batches = [_batch(_req(rid), mode) for rid in ("first", "younger", "third")]
    chosen, actions, results = [], [], []
    calls = 0
    class Finished(Exception):
        pass
    def ingest(**kwargs):
        nonlocal calls
        calls += 1
        if calls == 3:
            results[0].copy_done.ready = True
        return []
    def choose(**kwargs):
        batch = batches[len(chosen)]
        chosen.append(batch)
        return NS(running_batch=scheduler.running_batch, batch_to_run=batch)
    def launch(batch):
        result = NS(copy_done=_Event(False),
                    delay_sample_func=None if batch is batches[0] else object())
        results.append(result)
        actions.append(("forward", batch.reqs[0].rid))
        return result
    def sample(result, batch):
        actions.append(("sample", batch.reqs[0].rid))
        if batch is not batches[0]:
            result.delay_sample_func = None
            raise Finished
    scheduler._pic_process_ready_final_result = lambda *args: helper(scheduler, *args)
    scheduler._is_continuous_input_polling_enabled = lambda: True
    scheduler.is_disagg_prefill_batch_result_ready = lambda result, status: result.copy_done.query()
    scheduler.ingest_requests, scheduler.run_batch = ingest, launch
    scheduler._pic_drain = scheduler._apply_war_barrier = scheduler._yield_gil_if_needed = lambda: None
    scheduler.gracefully_exit = scheduler._engine_paused = scheduler.enable_staging = False
    scheduler.last_batch, scheduler.running_batch = None, object()
    scheduler._deferred_input_requests = []
    scheduler.disagg_prefill_bootstrap_queue = NS(pop_bootstrapped=lambda: [])
    scheduler.waiting_queue = []
    scheduler.ngram_embedding_manager = NS(prepare_for_forward=lambda batch, **kw: batch)
    scheduler.get_next_disagg_prefill_batch_to_run = choose
    scheduler.process_batch_result = lambda batch, result: actions.append(("retire", batch.reqs[0].rid))
    scheduler.process_disagg_prefill_inflight_queue = lambda: None
    scheduler.launch_batch_sample_if_needed = sample
    with pytest.raises(Finished):
        loop(scheduler)
    assert chosen == batches[:2]
    assert actions.count(("retire", "first")) == 1
    assert actions[-1] == ("sample", "younger")
    assert results[1].delay_sample_func is None
    assert list(scheduler.result_queue) == [(batches[1], results[1])]


@pytest.mark.parametrize("blocked", ["pause", "deferred", "exit"])
def test_preprepare_retirement_respects_input_policy_barriers(methods, blocked):
    helper, loop, mode, _ = methods
    scheduler = _scheduler()
    batch, actions = _batch(_req("old"), mode), []
    calls = 0
    class Finished(Exception):
        pass
    def ingest(**kwargs):
        nonlocal calls
        calls += 1
        if calls == 2:
            if blocked == "pause": scheduler._engine_paused = True
            elif blocked == "deferred": scheduler._deferred_input_requests = [object()]
            else: scheduler.gracefully_exit = True
        return []
    def process(old, result):
        actions.append("retire")
        raise Finished
    scheduler._pic_process_ready_final_result = lambda *args: helper(scheduler, *args)
    scheduler._is_continuous_input_polling_enabled = lambda: False
    scheduler.ingest_requests = ingest
    scheduler._pic_drain = lambda: actions.append("drain")
    scheduler._record_scheduler_state_for_paused_engine = lambda: (_ for _ in ()).throw(Finished())
    scheduler.gracefully_exit = scheduler._engine_paused = scheduler.enable_staging = False
    scheduler.last_batch, scheduler.running_batch = None, object()
    scheduler._deferred_input_requests = []
    scheduler.disagg_prefill_bootstrap_queue = NS(pop_bootstrapped=lambda: [])
    scheduler.waiting_queue = []
    scheduler.ngram_embedding_manager = NS(prepare_for_forward=lambda b, **kw: b)
    scheduler.get_next_disagg_prefill_batch_to_run = lambda **kw: NS(
        running_batch=scheduler.running_batch, batch_to_run=batch)
    scheduler.run_batch = lambda b: NS(copy_done=_Event(), delay_sample_func=None)
    scheduler._apply_war_barrier = scheduler.process_disagg_prefill_inflight_queue = lambda: None
    scheduler.launch_batch_sample_if_needed = lambda *args: None
    scheduler.process_batch_result = process
    with pytest.raises(Finished):
        loop(scheduler)
    assert actions == (["drain", "drain"] if blocked == "pause" else ["drain", "drain", "retire"])
    assert len(scheduler.result_queue) == int(blocked == "pause")
