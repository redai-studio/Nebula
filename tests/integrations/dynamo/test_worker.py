"""Nebula admission, completion, peer transport and native request tests."""

import asyncio
import json
import logging
import threading
from types import SimpleNamespace

import nebula.integrations.dynamo.worker as pic_worker
import pytest
from dynamo.sglang.request_handlers.handler_base import BaseWorkerHandler
from dynamo.sglang.request_handlers.llm.prefill_handler import PrefillWorkerHandler
from sglang.srt.managers.io_struct import PicLoadEventOut

pytestmark = [
    pytest.mark.pre_merge,
    pytest.mark.unit,
    pytest.mark.sglang,
    pytest.mark.gpu_0,
]


class _PicTestHandler(BaseWorkerHandler):
    async def generate(self, request, context):
        if False:
            yield None


@pytest.mark.asyncio
async def test_scatter_batch_preserves_individual_admission_and_failures():
    handler = _pic_handler(None)
    handler._pic_prefill_endpoints = True
    started = []

    async def generate(request, context):
        index = request["token_ids"][0]
        started.append(index)
        await asyncio.sleep(0)
        assert len(started) == 3
        if index == 2:
            raise RuntimeError("handoff outcome unknown")
        yield {"disaggregated_params": {"pic_scatter_admitted": index == 0}}

    handler.generate = generate
    items = [
        {"token_ids": [i], "extra_args": {"pic_scatter_single_seg": True}}
        for i in range(3)
    ]
    result = [item async for item in handler.pic_scatter_handle(
        {"op": "scatter_batch", "requests": items}, None
    )]
    assert sorted(result, key=lambda item: item["slot"]) == [
        {"slot": 0, "admitted": True},
        {"slot": 1, "admitted": False},
        {"slot": 2, "admitted": None},
    ]

    started.clear()
    items[1]["extra_args"] = {}
    result = [item async for item in handler.pic_scatter_handle(
        {"op": "scatter_batch", "requests": items}, None
    )]
    assert result[0]["success"] is False
    assert started == []


def test_pd_discovery_requires_live_matching_prefill_and_valid_endpoint():
    def card(role="prefill", model="m", source="s", port=1234):
        return json.dumps(dict(worker_type=role, display_name=model, source_path=source,
                               runtime_config=dict(disaggregated_endpoint=dict(
                                   bootstrap_host="2001:db8::1", bootstrap_port=port))))

    cards = {"1": card(), "2": card(role="decode"), "3": card(model="other"),
             "4": card(source="other"), "5": card(port=False), "6": "{}", "7": card(port=4321)}
    assert list(pic_worker._prefill_addresses(cards, set(range(1, 7)), "m", "s")) == ["[2001:db8::1]:1234"]


def test_namespace_qualified_pic_route_is_distinct_and_consistent():
    assert (
        pic_worker._pic_scatter_route("tenant-a_1")
        == "tenant-a_1.backend.pic_scatter_handle_tenant-a_1"
    )
    assert pic_worker._pic_scatter_route(
        "tenant-a_1"
    ) != pic_worker._pic_scatter_route("tenant-b")


def _pic_handler(tokenizer_manager):
    handler = _PicTestHandler.__new__(_PicTestHandler)
    handler.engine = SimpleNamespace(tokenizer_manager=tokenizer_manager)
    handler.config = SimpleNamespace(
        dynamo_args=SimpleNamespace(namespace="test"),
        server_args=SimpleNamespace(
            model_path="model",
            served_model_name="model",
            pic_scatter_timeout_s=0.2,
        ),
    )
    handler.generate_endpoint = SimpleNamespace(connection_id=lambda: 9)
    handler._pic_peer_client = None
    handler._pic_pub = None
    handler._own_instance_id = 9
    handler._abort_tasks = set()
    handler._pic_bg_tasks = set()
    handler._pic_load_lock = threading.Lock()
    handler._pic_load_work = {}
    handler._pic_load_scopes = {}
    handler._pic_load_origins_observed = set()
    return handler


def _pic_load_meta(
    reservation_id, *, router_connection_id=1, generation=2, closed_frontier=0
):
    return {
        "router_connection_id": router_connection_id,
        "generation": generation,
        "reservation_id": reservation_id,
        "closed_frontier": closed_frontier,
    }


def _pic_work_close(reservation_id, **meta_overrides):
    payload = {
        "version": 1,
        "op": "work_close",
        "model": "model",
        "namespace": "test",
        "worker_instance_id": 9,
        **_pic_load_meta(reservation_id),
    }
    payload.update(meta_overrides)
    return payload


async def _pic_done_bridge(client, monkeypatch):
    callbacks = []
    handle_calls = []

    class TokenizerManager:
        def register_pic_out_callback(self, callback):
            callbacks.append(callback)

        async def pic_scatter_handle(self, request):
            handle_calls.append(request)
            return SimpleNamespace(ok=True)

    class Endpoint:
        async def client(self):
            return client

    handler = _pic_handler(TokenizerManager())
    runtime = SimpleNamespace(endpoint=lambda name: Endpoint())
    monkeypatch.setattr(pic_worker, "EventPublisher", lambda endpoint, topic: object())
    monkeypatch.setattr(pic_worker, "_PIC_BRIDGE_RETRY_DELAY_S", 0.001)
    handler._register_pic_scatter_routes(runtime)
    await asyncio.sleep(0)
    return handler, callbacks[0], handle_calls


class _PicPrefillEngine:
    def __init__(self, *, startup_error=None, startup_gate=None, results_factory=None):
        self.calls = 0
        self.last_kwargs = None
        self.entered = asyncio.Event()
        self.startup_error = startup_error
        self.startup_gate = startup_gate
        self.results_factory = results_factory
        self.before_return = None
        self.tokenizer_manager = SimpleNamespace(_pic_out_cb=None)

    async def async_generate(self, **kwargs):
        self.last_kwargs = kwargs
        self.calls += 1
        self.entered.set()
        if self.startup_gate is not None:
            await self.startup_gate.wait()
        if self.startup_error is not None:
            raise self.startup_error
        if self.before_return is not None:
            self.before_return()
        if kwargs.get("dispatch_only"):
            return None

        async def empty_results():
            if False:
                yield None

        return self.results_factory() if self.results_factory else empty_results()


class _PicPrefillContext:
    trace_id = "trace"

    def id(self):
        return "context"


def _pic_prefill_handler(engine):
    handler = PrefillWorkerHandler.__new__(PrefillWorkerHandler)
    handler.engine = engine
    handler.config = SimpleNamespace(server_args=SimpleNamespace())
    handler.bootstrap_host = "host"
    handler.bootstrap_port = 123
    handler.enable_trace = False
    handler._consume_tasks = set()
    handler._generate_bootstrap_room = lambda: 456
    handler._get_input_param = lambda request: {"input_ids": request["token_ids"]}
    handler._resolve_lora = lambda request: None
    handler._get_guided_decoding_params = lambda params: {}
    handler._session_kwargs = lambda request: {}
    handler._priority_kwargs = lambda priority: {}
    handler._pic_load_lock = threading.Lock()
    handler._pic_load_work = {}
    handler._pic_load_scopes = {}
    return handler


def _pic_prefill_request(meta, *, scatter=False):
    extra_args = {"pic_load_meta": meta}
    if scatter:
        extra_args.update(
            pic_scatter_single_seg=True,
            pic_scatter_meta={"scatter_room": 1, "seg_index": 0},
        )
    else:
        extra_args["pic_combine"] = []
    return {
        "token_ids": [1, 2],
        "sampling_options": {},
        "stop_conditions": {},
        "extra_args": extra_args,
    }


async def _pic_collect(handler, request):
    return [item async for item in handler.generate(request, _PicPrefillContext())]


@pytest.mark.asyncio
async def test_pic_work_close_fences_absent_before_late_dispatch():
    class TokenizerManager:
        async def pic_scatter_handle(self, request):
            raise AssertionError("WORK_CLOSE must bypass handle parsing")

    handler = _pic_handler(TokenizerManager())
    payload = _pic_work_close(3)

    outputs = [item async for item in handler.pic_scatter_handle(payload)]

    assert outputs == [{"success": True, "status": "no_work_fenced"}]
    handler._pic_load_reconcile_origins(set())
    assert not handler._pic_load_origin_fenced(1)
    key = (1, 2, 3)
    fence = handler._pic_load_work[key]
    registered_key, registered = handler._pic_load_register(_pic_load_meta(3))
    assert registered_key == key
    assert registered is fence
    assert registered.state == "FENCED"

    invalid = dict(payload, reservation_id=True)
    outputs = [item async for item in handler.pic_scatter_handle(invalid)]
    assert outputs[0]["success"] is False


def test_pic_work_close_registering_is_running_and_completed_is_authoritative():
    handler = _pic_handler(SimpleNamespace())
    key, work = handler._pic_load_register(_pic_load_meta(3))
    assert work.state == "REGISTERING"
    assert handler._pic_load_work_close(_pic_work_close(3)) == {
        "success": True,
        "status": "running",
    }

    first = {"reservation_id": 3, "result": "first"}
    second = {"reservation_id": 3, "result": "second"}
    handler._pic_load_complete(key, first)
    handler._pic_load_complete(key, second)

    assert handler._pic_load_work_close(_pic_work_close(3)) == {
        "success": True,
        "status": "completed",
        "completion": first,
    }
    assert handler._pic_load_work[key].payload is first


def test_pic_frontier_rejects_late_dispatch_and_compacts_tombstones():
    handler = _pic_handler(SimpleNamespace())
    key1, _ = handler._pic_load_register(_pic_load_meta(1))
    key2, _ = handler._pic_load_register(_pic_load_meta(2))
    key3, _ = handler._pic_load_register(_pic_load_meta(3))
    handler._pic_load_mark_fenced(key1)
    handler._pic_load_complete(key2, {"reservation_id": 2})
    handler._pic_load_mark_owned(key3)

    assert handler._pic_load_apply_frontier(1, 2, 2) is True
    assert handler._pic_load_scopes[1] == (2, 2)
    assert key1 not in handler._pic_load_work
    assert key2 not in handler._pic_load_work
    assert key3 in handler._pic_load_work

    class ScanCountingTable(dict):
        scans = 0

        def items(self):
            self.scans += 1
            return super().items()

    handler._pic_load_work = ScanCountingTable(handler._pic_load_work)
    assert handler._pic_load_apply_frontier(1, 2, 2) is True
    assert handler._pic_load_apply_frontier(1, 2, 1) is True
    assert handler._pic_load_work.scans == 0
    assert handler._pic_load_apply_frontier(1, 2, 3) is True
    assert handler._pic_load_work.scans == 1
    assert handler._pic_load_scopes[1] == (2, 3)
    assert key3 in handler._pic_load_work, "frontier must not compact live work"

    late_key, late = handler._pic_load_register(_pic_load_meta(2))
    assert late_key == key2
    assert late.state == "FENCED"
    assert key2 not in handler._pic_load_work

    handler._pic_load_mark_fenced(key3)
    assert key3 not in handler._pic_load_work


def test_pic_stale_generation_is_fenced():
    handler = _pic_handler(SimpleNamespace())
    old_key, _ = handler._pic_load_register(
        _pic_load_meta(1, router_connection_id=1, generation=5)
    )
    other_key, _ = handler._pic_load_register(
        _pic_load_meta(1, router_connection_id=2, generation=5)
    )
    handler._pic_load_mark_owned(old_key)
    handler._pic_load_mark_owned(other_key)

    new_key, new_work = handler._pic_load_register(
        _pic_load_meta(1, router_connection_id=1, generation=6)
    )
    assert new_work.state == "REGISTERING"
    assert old_key not in handler._pic_load_work
    assert new_key in handler._pic_load_work
    assert other_key in handler._pic_load_work

    stale_key, stale = handler._pic_load_register(
        _pic_load_meta(2, router_connection_id=1, generation=5)
    )
    assert stale.state == "FENCED"
    assert stale_key not in handler._pic_load_work
    assert handler._pic_load_work_close(
        _pic_work_close(2, router_connection_id=1, generation=5)
    ) == {"success": True, "status": "no_work_fenced"}
    assert stale_key not in handler._pic_load_work


@pytest.mark.asyncio
async def test_pic_scatter_pre_handoff_failure_returns_negative_and_fences():
    error = RuntimeError("pre-handoff")
    engine = _PicPrefillEngine(startup_error=error)
    handler = _pic_prefill_handler(engine)
    meta = _pic_load_meta(11)

    outputs = await _pic_collect(handler, _pic_prefill_request(meta, scatter=True))

    assert outputs == [
        {
            "token_ids": [],
            "text": None,
            "finish_reason": None,
            "disaggregated_params": {"pic_scatter_admitted": False},
        }
    ]
    work = handler._pic_load_work[(1, 2, 11)]
    assert work.state == "FENCED"
    assert work.startup.result() is False


@pytest.mark.asyncio
async def test_pic_scatter_terminal_before_admission_returns_positive():
    engine = _PicPrefillEngine()
    handler = _pic_prefill_handler(engine)
    meta = _pic_load_meta(12)
    key = (1, 2, 12)
    completion = {"reservation_id": 12}
    engine.before_return = lambda: handler._pic_load_complete(key, completion)

    outputs = await _pic_collect(handler, _pic_prefill_request(meta, scatter=True))

    assert outputs[0]["disaggregated_params"] == {"pic_scatter_admitted": True}
    work = handler._pic_load_mark_owned(key)
    assert work.state == "COMPLETED"
    assert work.payload is completion
    assert work.startup.result() is True


@pytest.mark.asyncio
async def test_pic_duplicate_scatter_calls_engine_once():
    startup_gate = asyncio.Event()
    engine = _PicPrefillEngine(startup_gate=startup_gate)
    handler = _pic_prefill_handler(engine)
    request = _pic_prefill_request(_pic_load_meta(13), scatter=True)

    leader = asyncio.create_task(_pic_collect(handler, request))
    await engine.entered.wait()
    duplicate = asyncio.create_task(_pic_collect(handler, request))
    await asyncio.sleep(0)
    duplicate.cancel()
    with pytest.raises(asyncio.CancelledError):
        await duplicate

    work = handler._pic_load_work[(1, 2, 13)]
    assert engine.calls == 1
    assert not work.startup.cancelled()

    startup_gate.set()
    first = await leader
    assert first[0]["disaggregated_params"] == {"pic_scatter_admitted": True}
    assert work.startup.result() is True


@pytest.mark.asyncio
async def test_pic_combine_starts_tracked_consumer_before_bootstrap_and_survives_stream_close():
    consume_started = asyncio.Event()
    consume_release = asyncio.Event()

    async def results():
        consume_started.set()
        await consume_release.wait()
        yield {"meta_info": {"id": "request"}}

    engine = _PicPrefillEngine(results_factory=results)
    handler = _pic_prefill_handler(engine)
    stream = handler.generate(
        _pic_prefill_request(_pic_load_meta(14)), _PicPrefillContext()
    )

    bootstrap = await stream.__anext__()
    assert bootstrap["disaggregated_params"]["bootstrap_room"] == 456
    assert len(handler._consume_tasks) == 1
    task = next(iter(handler._consume_tasks))
    await consume_started.wait()

    response_waiter = asyncio.create_task(stream.__anext__())
    await asyncio.sleep(0)
    response_waiter.cancel()
    with pytest.raises(asyncio.CancelledError):
        await response_waiter
    assert not task.cancelled()
    consume_release.set()
    await task


@pytest.mark.asyncio
async def test_pic_duplicate_combine_reuses_bootstrap_and_task():
    startup_gate = asyncio.Event()
    consume_release = asyncio.Event()

    async def results():
        await consume_release.wait()
        if False:
            yield None

    engine = _PicPrefillEngine(
        startup_gate=startup_gate,
        results_factory=results,
    )
    handler = _pic_prefill_handler(engine)
    request = _pic_prefill_request(_pic_load_meta(15))
    leader_stream = handler.generate(request, _PicPrefillContext())
    duplicate_stream = handler.generate(request, _PicPrefillContext())

    leader = asyncio.create_task(leader_stream.__anext__())
    await engine.entered.wait()
    duplicate = asyncio.create_task(duplicate_stream.__anext__())
    await asyncio.sleep(0)
    duplicate.cancel()
    with pytest.raises(asyncio.CancelledError):
        await duplicate

    work = handler._pic_load_work[(1, 2, 15)]
    assert engine.calls == 1
    assert not work.startup.cancelled()

    startup_gate.set()
    first = await leader
    retry_stream = handler.generate(request, _PicPrefillContext())
    second = await retry_stream.__anext__()
    assert first["disaggregated_params"] is second["disaggregated_params"]
    assert len(handler._consume_tasks) == 1
    assert work.startup.result()[1] is next(iter(handler._consume_tasks))

    await leader_stream.aclose()
    await duplicate_stream.aclose()
    await retry_stream.aclose()
    consume_release.set()
    await work.startup.result()[1]


@pytest.mark.asyncio
@pytest.mark.parametrize("feedback", [None, {
    "prefixes": [[11, 7]], "segments": [[0, 7]],
    "hashes": [23], "resident": [True], "pc_end": 0,
}])
async def test_pic_combine_pre_handoff_failure_sends_no_work_completion(feedback):
    error = RuntimeError("pre-handoff")
    engine = _PicPrefillEngine(startup_error=error)
    events = []
    engine.tokenizer_manager._pic_out_cb = events.append
    handler = _pic_prefill_handler(engine)
    meta = _pic_load_meta(16)
    if feedback is not None:
        meta["cache_feedback"] = feedback
    request = _pic_prefill_request(meta)

    for _ in range(2):
        with pytest.raises(RuntimeError, match="pre-handoff"):
            await _pic_collect(handler, request)

    work = handler._pic_load_work[(1, 2, 16)]
    assert engine.calls == 1
    assert work.state == "FENCED"
    assert isinstance(events[0], PicLoadEventOut)
    assert events[0].pic_load_meta == _pic_load_meta(16)
    assert len(events) == 1
    if feedback is not None:
        assert meta["cache_feedback"] == feedback


@pytest.mark.asyncio
async def test_pic_combine_post_handoff_stream_error_stays_owned_until_terminal():
    async def results():
        raise RuntimeError("post-handoff")
        yield

    engine = _PicPrefillEngine(results_factory=results)
    handler = _pic_prefill_handler(engine)
    meta = _pic_load_meta(17)
    key = (1, 2, 17)
    stream = handler.generate(_pic_prefill_request(meta), _PicPrefillContext())

    await stream.__anext__()
    with pytest.raises(RuntimeError, match="post-handoff"):
        await stream.__anext__()

    assert handler._pic_load_work[key].state == "OWNED"
    completion = {"reservation_id": 17}
    handler._pic_load_complete(key, completion)
    assert handler._pic_load_work[key].state == "COMPLETED"
    assert handler._pic_load_work[key].payload is completion


@pytest.mark.asyncio
@pytest.mark.parametrize("feedback", [None, {
    "prefixes": [[11, 7]], "segments": [[0, 7]],
    "hashes": [23], "resident": [True], "pc_end": 7,
}])
async def test_pic_compute_done_retries_same_payload_after_lost_ack_and_stops_on_duplicate(
    monkeypatch, feedback,
):
    sent = []

    class Client:
        def instance_ids(self):
            return [1]

        async def direct(self, payload, target):
            sent.append((payload, target))
            assert handler._pic_load_work_close(_pic_work_close(21))["completion"] is payload
            attempt = len(sent)

            async def responses():
                if attempt == 2:
                    yield {
                        "success": True,
                        "status": "duplicate",
                        "closed_frontier": 21,
                    }

            return responses()

    handler, callback, handle_calls = await _pic_done_bridge(Client(), monkeypatch)
    meta = _pic_load_meta(21)
    if feedback is not None:
        meta["cache_feedback"] = feedback
    key, _ = handler._pic_load_register(meta)
    handler._pic_load_mark_owned(key)

    callback(PicLoadEventOut(pic_load_meta=meta))
    while handler._pic_bg_tasks:
        await asyncio.gather(*list(handler._pic_bg_tasks))

    assert len(sent) == 2
    assert sent[0][0] is sent[1][0], "retry must reuse one immutable DONE"
    assert sent[0] == (
        {
            "version": 1,
            "op": "compute_done",
            "model": "model",
            "namespace": "test",
            "router_connection_id": 1,
            "generation": 2,
            "reservation_id": 21,
            "worker_instance_id": 9,
            **({"cache_feedback": feedback} if feedback is not None else {}),
        },
        1,
    )
    assert key not in handler._pic_load_work
    assert handler._pic_load_scopes[1] == (2, 21)
    assert handle_calls == [], "DONE must bypass HandleEnvelope DMA terminalization"
    if feedback is not None:
        assert meta["cache_feedback"] == feedback


@pytest.mark.asyncio
async def test_pic_mixed_tick_groups_control_messages_and_validates_ack_batch_first(
    monkeypatch,
):
    from sglang.srt.managers.io_struct import (
        PicControlBatchOut,
        PicResidencyDeltaOut,
        PicScatterEnvelopeOut,
    )

    direct_calls = []
    published = []
    handler = None

    class Client:
        def instance_ids(self):
            return [1, 2]

        async def direct(self, payload, target):
            direct_calls.append((payload, target))
            call_payload = payload

            async def responses():
                if (
                    isinstance(call_payload, list)
                    and call_payload[0].get("op") == "compute_done"
                ):
                    attempts = [
                        item
                        for item, item_target in direct_calls
                        if item_target == target and item is call_payload
                    ]
                    if len(attempts) == 1:
                        yield {
                            "success": True,
                            "status": "applied",
                            "closed_frontier": 21,
                        }
                        return
                    assert all(
                        handler._pic_load_work[(1, 2, reservation)].state == "COMPLETED"
                        for reservation in (21, 22)
                    ), "an invalid ACK batch must not partially mutate local state"
                    yield {
                        "success": True,
                        "status": "applied",
                        "closed_frontier": 21,
                    }
                    if len(attempts) == 2:
                        yield {"success": False, "status": "applied"}
                        return
                    yield {
                        "success": True,
                        "status": "applied",
                        "closed_frontier": 22,
                    }
                elif (
                    isinstance(call_payload, dict)
                    and call_payload.get("op") == "compute_done"
                ):
                    yield {
                        "success": True,
                        "status": "applied",
                        "closed_frontier": 23,
                    }
                else:
                    yield {"success": True}

            return responses()

    class TokenizerManager:
        def register_pic_out_callback(self, callback):
            self.callback = callback

    class Endpoint:
        async def client(self):
            return Client()

    class Publisher:
        def __init__(self, endpoint, topic):
            assert endpoint is handler.generate_endpoint
            assert topic == "pic-residency"

        async def publish(self, payload):
            published.append(payload)

    tokenizer_manager = TokenizerManager()
    handler = _pic_handler(tokenizer_manager)
    runtime = SimpleNamespace(endpoint=lambda name: Endpoint())
    monkeypatch.setattr(pic_worker, "EventPublisher", Publisher)
    monkeypatch.setattr(pic_worker, "_PIC_BRIDGE_RETRY_DELAY_S", 0.001)
    handler._register_pic_scatter_routes(runtime)
    await asyncio.sleep(0)

    metas = [
        _pic_load_meta(21),
        _pic_load_meta(22),
        _pic_load_meta(23, router_connection_id=2),
    ]
    for meta in metas:
        key, _ = handler._pic_load_register(meta)
        handler._pic_load_mark_owned(key)

    tokenizer_manager.callback(
        PicControlBatchOut(
            items=[
                PicScatterEnvelopeOut(
                    7, [{"room": 1, "seg_index": 0, "home_tp_rank": 0}]
                ),
                PicResidencyDeltaOut(31, "store", tier="host"),
                PicLoadEventOut(pic_load_meta=metas[0]),
                PicScatterEnvelopeOut(
                    7, [{"room": 1, "seg_index": 0, "home_tp_rank": 1}]
                ),
                PicLoadEventOut(pic_load_meta=metas[1]),
                PicScatterEnvelopeOut(8, [{"room": 3}]),
                PicResidencyDeltaOut(32, "remove"),
                PicLoadEventOut(pic_load_meta=metas[2]),
            ]
        )
    )
    while handler._pic_bg_tasks:
        await asyncio.gather(*list(handler._pic_bg_tasks))

    handle_calls = [
        (payload, target)
        for payload, target in direct_calls
        if not (isinstance(payload, dict) and payload.get("op") == "compute_done")
        and not (
            isinstance(payload, list)
            and payload
            and payload[0].get("op") == "compute_done"
        )
    ]
    assert handle_calls == [
        (
            [
                {"room": 1, "seg_index": 0, "home_tp_rank": 0},
                {"room": 1, "seg_index": 0, "home_tp_rank": 1},
            ],
            7,
        ),
        ([{"room": 3}], 8),
    ]
    compute_calls = [
        (payload, target)
        for payload, target in direct_calls
        if (isinstance(payload, dict) and payload.get("op") == "compute_done")
        or (
            isinstance(payload, list)
            and payload
            and payload[0].get("op") == "compute_done"
        )
    ]
    router1_calls = [payload for payload, target in compute_calls if target == 1]
    router2_calls = [payload for payload, target in compute_calls if target == 2]
    assert len(router1_calls) == 3
    assert router1_calls[0] is router1_calls[1] is router1_calls[2]
    assert [item["reservation_id"] for item in router1_calls[0]] == [21, 22]
    assert [payload["reservation_id"] for payload in router2_calls] == [23]
    assert [json.loads(payload) for payload in published] == [
        [
            {
                "seg_token_hash": 31,
                "instance_id": 9,
                "op": "store",
                "is_replica": False,
                "tier": "host",
            },
            {
                "seg_token_hash": 32,
                "instance_id": 9,
                "op": "remove",
                "is_replica": False,
                "tier": "device",
            },
        ]
    ]
    handler._pic_origin_gc_task.cancel()


@pytest.mark.asyncio
async def test_pic_compute_done_invalid_ack_stops_retry(monkeypatch, caplog):
    calls = 0

    class Client:
        def instance_ids(self):
            return [1]

        async def direct(self, payload, target):
            nonlocal calls
            calls += 1

            async def responses():
                yield {
                    "success": True,
                    "status": "invalid",
                    "closed_frontier": 999,
                }

            return responses()

    handler, callback, _ = await _pic_done_bridge(Client(), monkeypatch)
    meta = _pic_load_meta(22)
    startup = asyncio.get_running_loop().create_future()
    key, work = handler._pic_load_register(meta, candidate_future=startup)
    handler._pic_load_mark_owned(key)

    with caplog.at_level(logging.ERROR):
        callback(PicLoadEventOut(pic_load_meta=meta))
        while handler._pic_bg_tasks:
            await asyncio.gather(*list(handler._pic_bg_tasks))

    assert calls == 1
    assert handler._pic_load_scopes[1] == (2, 0)
    assert handler._pic_load_work[key].state == "FENCED"
    assert work.startup is startup, "invalid ACK must not break an admission leader"
    _, isolated = handler._pic_load_register(
        meta, candidate_future=asyncio.get_running_loop().create_future()
    )
    assert isolated.state == "FENCED" and isolated.startup is None
    assert "invalid PIC compute DONE" in caplog.text


@pytest.mark.parametrize("stop_path", ["invalid_ack", "no_work_close"])
@pytest.mark.asyncio
async def test_pic_origin_gc_outlives_stopped_path(monkeypatch, stop_path):
    class Client:
        def __init__(self):
            self.raw = set() if stop_path == "invalid_ack" else {1}
            self.direct_calls = 0
            self.initial_observed = asyncio.Event()
            self.removal_observed = asyncio.Event()
            self.ready_for_removal = False

        def instance_ids(self):
            self.initial_observed.set()
            if self.ready_for_removal and not self.raw:
                self.removal_observed.set()
            return list(self.raw)

        async def direct(self, payload, target):
            self.direct_calls += 1
            # Keep ACK observation before the explicit discovery-removal step.
            self.raw.add(target)

            async def responses():
                yield {
                    "success": True,
                    "status": "invalid",
                    "closed_frontier": 0,
                }

            return responses()

    client = Client()
    monkeypatch.setattr(pic_worker, "_PIC_ORIGIN_GC_INTERVAL_S", 0.001, raising=False)
    handler, callback, _ = await _pic_done_bridge(client, monkeypatch)
    await asyncio.wait_for(client.initial_observed.wait(), timeout=0.1)
    reservation_id = 23 if stop_path == "invalid_ack" else 24
    meta = _pic_load_meta(reservation_id)
    key = (1, 2, reservation_id)

    if stop_path == "invalid_ack":
        handler._pic_load_register(meta)
        assert not handler._pic_load_origin_fenced(1), "initial absence is not removal"
        handler._pic_load_mark_owned(key)
        callback(PicLoadEventOut(pic_load_meta=meta))
        while handler._pic_bg_tasks:
            await asyncio.gather(*list(handler._pic_bg_tasks))
        assert client.direct_calls == 1, "valid invalid-status ACK stops retries"
    else:
        assert handler._pic_load_work_close(_pic_work_close(reservation_id)) == {
            "success": True,
            "status": "no_work_fenced",
        }
    assert handler._pic_load_work[key].state == "FENCED"

    client.ready_for_removal = True
    client.raw.clear()
    await asyncio.wait_for(client.removal_observed.wait(), timeout=0.1)
    assert key not in handler._pic_load_work
    assert handler._pic_load_scopes[1] == (2**64 - 1, 2**64 - 1)
    _, late = handler._pic_load_register(meta)
    assert late.state == "FENCED"
    assert key not in handler._pic_load_work

    task = handler._pic_origin_gc_task
    handler.publisher = None
    handler.cleanup()
    with pytest.raises(asyncio.CancelledError):
        await task


@pytest.mark.asyncio
async def test_pic_origin_gc_remembers_raw_origin_before_scope(monkeypatch):
    class Client:
        def __init__(self):
            self.raw = {1}
            self.initial_observed = asyncio.Event()
            self.removal_observed = asyncio.Event()

        def instance_ids(self):
            if self.raw:
                self.initial_observed.set()
            else:
                self.removal_observed.set()
            return list(self.raw)

    client = Client()
    monkeypatch.setattr(pic_worker, "_PIC_ORIGIN_GC_INTERVAL_S", 0.001)
    handler, _, _ = await _pic_done_bridge(client, monkeypatch)
    await asyncio.wait_for(client.initial_observed.wait(), timeout=0.1)

    assert 1 not in handler._pic_load_scopes
    client.raw.clear()
    await asyncio.wait_for(client.removal_observed.wait(), timeout=0.1)

    task = handler._pic_origin_gc_task
    handler.publisher = None
    handler.cleanup()
    with pytest.raises(asyncio.CancelledError):
        await task
    assert handler._pic_load_scopes[1] == (2**64 - 1, 2**64 - 1)
    late_key, late = handler._pic_load_register(_pic_load_meta(26))
    assert late.state == "FENCED" and late_key not in handler._pic_load_work


@pytest.mark.asyncio
async def test_pic_compute_done_origin_removal_stops_retry(monkeypatch):
    snapshots = [[], [], [1]]
    calls = 0

    class Client:
        def instance_ids(self):
            return snapshots.pop(0) if snapshots else []

        async def direct(self, payload, target):
            nonlocal calls
            calls += 1

            async def responses():
                if False:
                    yield None

            return responses()

    handler, callback, _ = await _pic_done_bridge(Client(), monkeypatch)
    meta = _pic_load_meta(23)
    key, _ = handler._pic_load_register(meta)
    handler._pic_load_mark_owned(key)

    callback(PicLoadEventOut(pic_load_meta=meta))
    while handler._pic_bg_tasks:
        await asyncio.gather(*list(handler._pic_bg_tasks))

    assert calls == 2, "initial absence is not removal; later absence is"
    assert key not in handler._pic_load_work
    _, late = handler._pic_load_register(meta)
    assert late.state == "FENCED"
    assert key not in handler._pic_load_work

    callback(PicLoadEventOut(pic_load_meta=meta))
    await asyncio.wait_for(asyncio.gather(*list(handler._pic_bg_tasks)), timeout=0.1)
    assert calls == 2, "a fenced origin must not start a new retry loop"


@pytest.mark.asyncio
async def test_pic_compute_done_stale_generation_ack_fences_old_scope(monkeypatch):
    class Client:
        def instance_ids(self):
            return [1]

        async def direct(self, payload, target):
            async def responses():
                yield {
                    "success": True,
                    "status": "stale_generation",
                    "closed_frontier": 999,
                }

            return responses()

    handler, callback, _ = await _pic_done_bridge(Client(), monkeypatch)
    meta = _pic_load_meta(24)
    key, _ = handler._pic_load_register(meta)
    sibling, _ = handler._pic_load_register(_pic_load_meta(25))
    other, _ = handler._pic_load_register(_pic_load_meta(1, router_connection_id=2))
    handler._pic_load_mark_owned(key)

    callback(PicLoadEventOut(pic_load_meta=meta))
    while handler._pic_bg_tasks:
        await asyncio.gather(*list(handler._pic_bg_tasks))

    assert key not in handler._pic_load_work
    assert sibling not in handler._pic_load_work
    assert other in handler._pic_load_work
    _, late = handler._pic_load_register(_pic_load_meta(26))
    assert late.state == "FENCED"


@pytest.mark.asyncio
async def test_pic_scatter_handle_rejects_whole_invalid_envelope():
    calls = []

    class TokenizerManager:
        async def pic_scatter_handle(self, request):
            calls.append(request)
            return SimpleNamespace(ok=True)

    handler = _pic_handler(TokenizerManager())
    valid = {
        "room": 1,
        "seg_index": 0,
        "combine_instance_id": 9,
        "dst_kv_ptrs": [],
        "dst_gpu_id": 3,
        "dst_kv_item_len": [],
        "dst_state_data_ptrs": [],
        "dst_state_item_lens": [],
        "dst_state_dim_per_tensor": None,
        "dst_kv_indices": [],
        "dst_state_indices": [],
        "agent_meta_b64": "",
        "notif_kv": "",
        "notif_mamba": "",
    }
    missing_dma = dict(valid)
    del missing_dma["dst_state_indices"]
    outputs = [item async for item in handler.pic_scatter_handle([valid, missing_dma])]

    assert calls == [], "validation must finish before the first scheduler handoff"
    assert outputs[0]["success"] is False
    assert "dst_state_indices" in outputs[0]["error"]

    missing_gpu = dict(valid)
    del missing_gpu["dst_gpu_id"]
    outputs = [item async for item in handler.pic_scatter_handle(missing_gpu)]
    assert outputs[0]["success"] is False
    assert "dst_gpu_id" in outputs[0]["error"]
    for gpu in (-1, True, "3"):
        outputs = [item async for item in handler.pic_scatter_handle(dict(valid, dst_gpu_id=gpu))]
        assert outputs[0]["success"] is False

    skip_transfer = {
        "room": 1,
        "seg_index": 0,
        "combine_instance_id": 9,
        "skip_transfer": True,
    }
    outputs = [item async for item in handler.pic_scatter_handle(skip_transfer)]
    assert outputs == [{"success": True}]
    assert calls[-1].skip_transfer is True

    terminal = {
        "room": 1,
        "seg_index": 0,
        "combine_instance_id": 9,
        "terminal_error": "source failed",
    }
    outputs = [item async for item in handler.pic_scatter_handle(terminal)]
    assert outputs == [{"success": True}]
    assert calls[-1].terminal_error == "source failed"


@pytest.mark.asyncio
@pytest.mark.parametrize("peer_first,reject_first", [(False, False), (True, False), (False, True)])
async def test_prefill_peer_bootstrap_requires_scoped_one_time_proof(
    monkeypatch, peer_first, reject_first
):
    sent, shards = asyncio.Queue(), []
    rejected = False

    class Manager:
        def register_pic_out_callback(self, cb):
            self.callback = cb

        def auto_create_handle_loop(self):
            pass

        async def get_internal_state(self):
            return []

        async def _async_dispatch_to_scheduler(self, req):
            if req.agent_meta_b64:
                shards.append((req.home_tp_rank, req.agent_meta_b64, req.dst_gpu_id, req.probe_guards))
            else:
                self.callback(pic_worker.PicScatterEnvelopeOut(-1, [
                    dict(home_tp_rank=i, agent_meta_b64=f"local{i}", dst_gpu_id=i,
                         guards=[4096 * (1 + i)]) for i in (1, 0)
                ]))

    active = [7, 9]

    class Peer:
        def instance_ids(self):
            return active

        async def client(self):
            return self

        async def direct(self, payload, target):
            sent.put_nowait((target, payload))

            async def reply():
                nonlocal rejected
                if reject_first and not rejected:
                    rejected = True
                    yield {"success": False}
                else:
                    yield {"success": True}

            return reply()

    handler = _pic_handler(Manager())
    handler._pic_prefill_endpoints = True
    handler.config.dynamo_args.component = "prefill"
    vars(handler.config.server_args).update(
        pic_enable=True, disaggregation_transfer_backend="nixl",
        tp_size=2, pp_size=1, dp_size=1, attn_cp_size=1,
    )
    monkeypatch.setattr(pic_worker, "EventPublisher", lambda *args: object())
    monkeypatch.setattr(pic_worker, "_PIC_ORIGIN_GC_INTERVAL_S", 0.01)
    handler._register_pic_scatter_routes(SimpleNamespace(endpoint=lambda _: Peer()))
    try:
        assert not hasattr(handler, "_pic_bootstrap_task")
        if peer_first:
            challenge = dict(op="peer_setup", src=7, dst=9, nonce="a" * 32,
                             scope=["test", "prefill", "model", 2])
            for override in (dict(src=8), dict(nonce=""), dict(dst=0), dict(scope=[])):
                assert not (await anext(handler.pic_scatter_handle({**challenge, **override})))["success"]
            assert not hasattr(handler, "_pic_bootstrap_task")
            assert (await anext(handler.pic_scatter_handle(challenge)))["success"]
        else:
            snapshot = await anext(handler.pic_resident_segments(None))
            assert "agents" not in snapshot
        target, hello = await asyncio.wait_for(sent.get(), 2)
        assert target == 7 and "agents" not in hello
        reply = dict(hello, src=7, dst=9, agents=["cmVtb3RlMA==", "cmVtb3RlMQ=="],
                     guards=[[5, [16384]], [6, [32768]]])
        for override in (
            dict(src=8), dict(dst=7), dict(nonce="a" * 32),
            dict(scope=["test", "prefill", "other", 2]), dict(agents=["cmVtb3RlMA=="]),
            dict(agents=["!", "aGVsbG8="]), dict(guards=[[0, [16384]]]), dict(guards=[[0, [0]], [1, [4096]]]),
            dict(guards=[[0, [8192, 8192]], [1, [4096]]]),
            dict(guards=[[True, [8192]], [1, [4096]]]),
            dict(guards=[[0, [4097]], [1, [4096]]]),
        ):
            assert not await handler._pic_peer_setup({**reply, **override})
        assert not shards
        if not peer_first:
            assert await handler._pic_peer_setup(dict(hello, src=7, dst=9, nonce="a" * 32))
        task = handler._pic_bootstrap_task
        await anext(handler.pic_resident_segments(None))
        assert handler._pic_bootstrap_task is task
        if reject_first:
            assert await asyncio.wait_for(sent.get(), 2) == (7, hello)
        target, metadata = await asyncio.wait_for(sent.get(), 2)
        assert target == 7 and metadata["agents"] == ["local0", "local1"]
        assert metadata["guards"] == [[0, [4096]], [1, [8192]]]
        assert await handler._pic_peer_setup(reply)
        assert not await handler._pic_peer_setup(reply)
        assert shards == [(0, "cmVtb3RlMA==", 5, [16384]), (1, "cmVtb3RlMQ==", 6, [32768])]
        # A peer discovered after the initial round still registers without guards.
        active.append(8)
        target, late = await asyncio.wait_for(sent.get(), 2)
        assert target == 8 and "agents" not in late
        assert await handler._pic_peer_setup(dict(late, src=8, dst=9, nonce="b" * 32))
        assert await handler._pic_peer_setup(dict(late, src=8, dst=9, agents=reply["agents"]))
        assert shards[-2:] == [(0, "cmVtb3RlMA==", 0, []), (1, "cmVtb3RlMQ==", 0, [])]
    finally:
        handler._cleanup_pic_worker()


@pytest.mark.asyncio
async def test_pic_bridge_retries_past_three_and_consumes_final_ack(monkeypatch):
    callbacks = []
    consumed = []
    endpoint_calls = 0

    class TokenizerManager:
        def register_pic_out_callback(self, callback):
            callbacks.append(callback)

    class Client:
        calls = 0

        def instance_ids(self):
            return [1]

        async def direct(self, handles, target):
            self.calls += 1

            class AnnotatedAck:
                def data(self):
                    return {"success": True}

            async def responses():
                try:
                    if self.calls < 4:
                        raise RuntimeError("transient RPC failure")
                    yield AnnotatedAck()
                finally:
                    consumed.append(self.calls)

            return responses()

    client = Client()

    class Endpoint:
        async def client(self):
            nonlocal endpoint_calls
            endpoint_calls += 1
            return client

    runtime = SimpleNamespace(endpoint=lambda name: Endpoint())
    handler = _pic_handler(TokenizerManager())
    monkeypatch.setattr(pic_worker, "EventPublisher", lambda endpoint, topic: object())
    monkeypatch.setattr(pic_worker, "_PIC_BRIDGE_RETRY_DELAY_S", 0.001)

    handler._register_pic_scatter_routes(runtime)
    await asyncio.sleep(0)

    from sglang.srt.managers.io_struct import PicScatterEnvelopeOut

    callbacks[0](
        PicScatterEnvelopeOut(
            target_instance_id=7,
            handles=[{"room": 1, "seg_index": 0, "combine_instance_id": 9}],
        )
    )
    while handler._pic_bg_tasks:
        await asyncio.gather(*list(handler._pic_bg_tasks))

    assert client.calls == 4, "terminal/control delivery must not stop after 3 tries"
    assert consumed[-1] == 4, "success counts only after the ACK stream is exhausted"
    assert endpoint_calls == 1, "delivery errors must preserve the discovery client"


@pytest.mark.asyncio
async def test_pic_bridge_deadline_terminalizes_when_never_dispatched(monkeypatch):
    callbacks = []
    local = []

    class TokenizerManager:
        def register_pic_out_callback(self, callback):
            callbacks.append(callback)

        async def pic_scatter_handle(self, request):
            local.append(request)
            return SimpleNamespace(ok=True)

    class Endpoint:
        async def client(self):
            raise RuntimeError("peer unavailable")

    runtime = SimpleNamespace(endpoint=lambda name: Endpoint())
    handler = _pic_handler(TokenizerManager())
    handler.config.server_args.pic_scatter_timeout_s = 0.01
    monkeypatch.setattr(pic_worker, "EventPublisher", lambda endpoint, topic: object())
    monkeypatch.setattr(pic_worker, "_PIC_BRIDGE_RETRY_DELAY_S", 0.001)

    handler._register_pic_scatter_routes(runtime)
    await asyncio.sleep(0)

    from sglang.srt.managers.io_struct import PicScatterEnvelopeOut

    callbacks[0](
        PicScatterEnvelopeOut(
            target_instance_id=7,
            handles=[{"room": 3, "seg_index": 2, "combine_instance_id": 9, "home_tp_rank": 1}],
        )
    )
    while handler._pic_bg_tasks:
        await asyncio.gather(*list(handler._pic_bg_tasks))

    assert len(local) == 1
    assert local[0].room == 3 and local[0].seg_index == 2
    assert "peer unavailable" in local[0].terminal_error
    assert local[0].home_tp_rank == 1


@pytest.mark.asyncio
async def test_pic_bridge_direct_error_keeps_dma_pending(monkeypatch):
    class Client:
        async def direct(self, handles, target):
            raise RuntimeError("response lost after possible delivery")

    handler, callback, local = await _pic_done_bridge(Client(), monkeypatch)
    handler.config.server_args.pic_scatter_timeout_s = 0.01

    from sglang.srt.managers.io_struct import PicScatterEnvelopeOut

    callback(
        PicScatterEnvelopeOut(
            target_instance_id=7,
            handles=[{"room": 4, "seg_index": 0, "combine_instance_id": 9}],
        )
    )
    while handler._pic_bg_tasks:
        await asyncio.gather(*list(handler._pic_bg_tasks))

    assert local == []


@pytest.mark.asyncio
async def test_pic_bridge_lost_ack_keeps_dma_pending_but_terminalizes_skip_transfer(
    monkeypatch,
):
    class Client:
        async def direct(self, handles, target):
            async def responses():
                if False:
                    yield None

            return responses()

    handler, callback, local = await _pic_done_bridge(Client(), monkeypatch)
    handler.config.server_args.pic_scatter_timeout_s = 0.01

    from sglang.srt.managers.io_struct import PicScatterEnvelopeOut

    callback(
        PicScatterEnvelopeOut(
            target_instance_id=7,
            handles=[
                {"room": 4, "seg_index": 0, "combine_instance_id": 9},
                {
                    "room": 4,
                    "seg_index": 1,
                    "combine_instance_id": 9,
                    "skip_transfer": True,
                },
            ],
        )
    )
    while handler._pic_bg_tasks:
        await asyncio.gather(*list(handler._pic_bg_tasks))

    assert len(local) == 1
    assert local[0].room == 4 and local[0].seg_index == 1


@pytest.mark.asyncio
@pytest.mark.parametrize("handler_type", [_PicTestHandler, PrefillWorkerHandler])
@pytest.mark.parametrize("algorithm", [None, "epic"])
async def test_pic_plugin_endpoint_registration_preserves_routes(handler_type, algorithm):
    from unittest.mock import AsyncMock

    handler = object.__new__(handler_type)
    handler.config = SimpleNamespace(
        dynamo_args=SimpleNamespace(namespace="tenant-a", component="prefill"),
        server_args=SimpleNamespace(pic_algorithm=algorithm),
    )
    freeze = AsyncMock()
    handler.engine = SimpleNamespace(tokenizer_manager=SimpleNamespace(freeze_gc=freeze))
    served = []

    class Endpoint:
        def __init__(self, route):
            self.route = route

        async def serve_endpoint(self, callback, *, graceful_shutdown):
            served.append((self.route, callback, graceful_shutdown))

    tasks = handler.extension_tasks(SimpleNamespace(endpoint=Endpoint))
    assert served == []  # Creation does not start a detached service.
    freeze.assert_not_awaited()
    await asyncio.gather(*tasks)
    assert freeze.await_count == int(handler_type is PrefillWorkerHandler and bool(algorithm))
    expected = [
        ("tenant-a.backend.pic_scatter_handle_tenant-a", handler.pic_scatter_handle, True)
    ]
    if handler_type is PrefillWorkerHandler:
        expected.append(
            ("tenant-a.prefill.pic_resident_segments", handler.pic_resident_segments, True)
        )
    assert served == expected


@pytest.mark.parametrize("scatter", [False, True])
def test_native_prefill_inputs_preserve_payload_and_scope_bootstrap(scatter):
    from dynamo.sglang.engine_generate import build_native_generate_request

    handler = _pic_prefill_handler(None)
    payload = {"bootstrap_host": "stale", "bootstrap_room": 999, "sampling_params": {}}
    bootstrap = {"bootstrap_host": "worker", "bootstrap_port": 123, "bootstrap_room": 456}
    controls = {"pic_scatter_single_seg": True} if scatter else {"pic_combine": []}
    prepared, native_bootstrap = handler._pic_native_inputs(payload, controls, bootstrap)
    request = build_native_generate_request(
        prepared, input_ids=[1, 2], request_id="owned", priority=None,
        **native_bootstrap,
    )
    assert request.bootstrap_host == (None if scatter else "worker")
    assert request.bootstrap_room == (None if scatter else 456)
    assert request.pic_scatter_single_seg == scatter
    assert payload["bootstrap_host"] == "stale"
    assert bootstrap["bootstrap_room"] == 456


@pytest.mark.asyncio
async def test_pic_native_scatter_waits_for_admission_without_bootstrap():
    requests = []

    class Manager:
        async def generate_request(self, request, context, **kwargs):
            requests.append((request, context, kwargs))
            if False:
                yield None

    handler = _pic_handler(Manager())
    request = SimpleNamespace(pic_load_meta=None, pic_combine=None)
    assert await handler._pic_native_generate(request, dispatch_only=True) is None
    assert requests == [(request, None, {"dispatch_only": True})]


@pytest.mark.asyncio
async def test_pic_native_combine_consumes_handoff_and_preserves_response():
    response = {"output_ids": [3], "meta_info": {"finish_reason": "stop"}}

    class Manager:
        async def generate_request(self, request, context):
            assert request._pic_load_handoff_requested is True
            from nebula.integrations.sglang.serving.tokenizer_manager import PIC_LOAD_HANDOFF

            yield PIC_LOAD_HANDOFF
            yield response

    handler = _pic_handler(Manager())
    request = SimpleNamespace(pic_load_meta=_pic_load_meta(1), pic_combine=[])
    stream = await handler._pic_native_generate(request, dispatch_only=False)
    assert [result async for result in stream] == [
        {"token_ids": [], "engine_data": {"sglang_response": response}}
    ]


@pytest.mark.asyncio
async def test_pic_scatter_forwards_control_fields_without_pd_bootstrap():
    engine = _PicPrefillEngine()
    handler = _pic_prefill_handler(engine)
    request = _pic_prefill_request(_pic_load_meta(7), scatter=True)
    request["bootstrap_info"] = {
        "bootstrap_host": "ignored",
        "bootstrap_port": 99,
        "bootstrap_room": 100,
    }
    outputs = await _pic_collect(handler, request)
    assert outputs[0]["disaggregated_params"] == {"pic_scatter_admitted": True}
    assert engine.last_kwargs["dispatch_only"] is True
    assert (
        engine.last_kwargs["pic_scatter_meta"]
        == request["extra_args"]["pic_scatter_meta"]
    )
    assert engine.last_kwargs["pic_load_meta"] == request["extra_args"]["pic_load_meta"]
    assert (
        not {"bootstrap_host", "bootstrap_port", "bootstrap_room"}
        & engine.last_kwargs.keys()
    )


@pytest.mark.asyncio
async def test_scatter_batch_slow_item_does_not_delay_sibling_ack():
    handler = _pic_handler(None)
    handler._pic_prefill_endpoints = True
    finished = asyncio.Event()

    async def generate(request, context):
        if request["token_ids"] == [1]:
            try:
                await asyncio.Event().wait()
            finally:
                finished.set()
        yield {"disaggregated_params": {"pic_scatter_admitted": True}}

    handler.generate = generate
    stream = handler.pic_scatter_handle({"op": "scatter_batch", "requests": [
        {"token_ids": [i], "extra_args": {"pic_scatter_single_seg": True}}
        for i in range(2)
    ]}, None)
    assert await asyncio.wait_for(anext(stream), 1) == {"slot": 0, "admitted": True}
    await stream.aclose()
    assert finished.is_set()


def test_pic_unknown_source_completion_fences_late_registration_until_frontier():
    handler = _pic_handler(SimpleNamespace())
    handler._pic_load_register(_pic_load_meta(9))
    source_key = (1, 2, 7)
    first = {"reservation_id": 7, "result": "owner finished"}
    completed = handler._pic_load_complete(source_key, first, home_takeover_source=True)
    assert completed.state == "COMPLETED" and completed.startup is None
    assert completed.payload is first
    _, late = handler._pic_load_register(_pic_load_meta(7))
    assert late is completed and late.startup is None
    duplicate = handler._pic_load_complete(source_key, {"reservation_id":7})
    assert duplicate.payload is first
    handler._pic_load_apply_frontier(1, 2, 7)
    assert source_key not in handler._pic_load_work
    _, late = handler._pic_load_register(_pic_load_meta(7))
    assert late.state == "FENCED" and source_key not in handler._pic_load_work


@pytest.mark.parametrize("key,certified", [((1,2,7),False),((8,2,7),True),((1,1,7),True),((1,3,7),True)])
def test_pic_unknown_completion_keeps_scope_and_certification_fences(key, certified):
    handler = _pic_handler(SimpleNamespace())
    handler._pic_load_register(_pic_load_meta(9))
    scopes = dict(handler._pic_load_scopes)
    completed = handler._pic_load_complete(key, {"reservation_id":7}, home_takeover_source=certified)
    assert completed.state == "FENCED"
    assert key not in handler._pic_load_work
    assert handler._pic_load_scopes == scopes


@pytest.mark.asyncio
async def test_pic_unknown_source_done_duplicate_callback_is_not_resent(monkeypatch):
    sent = []
    class Client:
        def instance_ids(self):
            return [1]
        async def direct(self, payload, target):
            sent.append(payload)
            async def responses():
                yield {"success":True, "status":"applied", "closed_frontier":0}
            return responses()
    handler, callback, _ = await _pic_done_bridge(Client(), monkeypatch)
    handler._pic_load_register(_pic_load_meta(9))
    meta = {**_pic_load_meta(7), "home_takeover_source":True}
    callback(PicLoadEventOut(pic_load_meta=meta))
    while handler._pic_bg_tasks:
        await asyncio.gather(*list(handler._pic_bg_tasks))
    callback(PicLoadEventOut(pic_load_meta=meta))
    assert handler._pic_bg_tasks == set()
    assert len(sent) == 1
    assert handler._pic_load_work[(1,2,7)].state == "COMPLETED"
    handler._pic_origin_gc_task.cancel()


def test_pic_home_takeover_placeholder_keeps_close_running_and_source_claims_once():
    handler = _pic_handler(SimpleNamespace())
    _, owner = handler._pic_load_register(_pic_load_meta(9))
    key, placeholder = handler._pic_load_register(_pic_load_meta(7), home_takeover_owner=owner)
    assert placeholder.startup is None
    assert handler._pic_load_work_close(_pic_work_close(7))["status"] == "running"
    candidate = object()
    _, source = handler._pic_load_register(_pic_load_meta(7), candidate)
    assert source is placeholder and source.startup is candidate
    assert source.home_takeover_owner is None
    _, duplicate = handler._pic_load_register(_pic_load_meta(7), object())
    assert duplicate.startup is candidate
    handler._pic_load_complete((1,2,9), {"reservation_id":9})
    assert handler._pic_load_work_close(_pic_work_close(7))["status"] == "running"
    assert source.state == "REGISTERING"


@pytest.mark.parametrize("terminal", ["COMPLETED", "FENCED"])
def test_pic_unclaimed_home_placeholder_fences_after_parent_terminal(terminal):
    handler = _pic_handler(SimpleNamespace())
    _, owner = handler._pic_load_register(_pic_load_meta(9))
    key, placeholder = handler._pic_load_register(_pic_load_meta(7), home_takeover_owner=owner)
    owner.state = terminal
    assert handler._pic_load_work_close(_pic_work_close(7))["status"] == "no_work_fenced"
    _, late = handler._pic_load_register(_pic_load_meta(7), object())
    assert late.state == "FENCED" and late.startup is None
    handler._pic_load_apply_frontier(1,2,9)
    assert key not in handler._pic_load_work


@pytest.mark.asyncio
async def test_pic_combine_placeholder_allows_source_early_scatter_before_combine_handoff():
    handler = _pic_handler(SimpleNamespace())
    handler._consume_tasks = set()
    handler._consume_pic_results = lambda results: pic_worker.PicPrefillMixin._consume_pic_results(handler, results)
    combine_started, release_combine = asyncio.Event(), asyncio.Event()
    async def results():
        if False:
            yield None
    async def submit_combine():
        combine_started.set()
        await release_combine.wait()
        return results(), "combine"
    kwargs = dict(pic_load_meta=_pic_load_meta(9), pic_combine=[dict(is_local=True, source_load_meta=_pic_load_meta(7))])
    combine = pic_worker.PicPrefillMixin._generate_pic(handler, kwargs, submit_combine, {}, None, kv_cache_hit_engine_data=lambda _:None)
    admission = asyncio.create_task(combine.__anext__())
    await combine_started.wait()
    assert handler._pic_load_work_close(_pic_work_close(7))["status"] == "running"
    submitted = []
    async def submit_source():
        submitted.append("source")
    scatter = pic_worker.PicPrefillMixin._generate_pic(handler,
        dict(pic_scatter_single_seg=True, pic_load_meta=_pic_load_meta(7)), submit_source, {}, None,
        kv_cache_hit_engine_data=lambda _:None)
    ack = await scatter.__anext__()
    assert ack["disaggregated_params"]["pic_scatter_admitted"] is True
    assert submitted == ["source"] and not admission.done()
    release_combine.set()
    await admission
    await combine.aclose()
    await scatter.aclose()
    await asyncio.gather(*list(handler._consume_tasks))


def test_pic_early_work_close_fence_is_not_resurrected_by_combine():
    handler = _pic_handler(SimpleNamespace())
    assert handler._pic_load_work_close(_pic_work_close(7))["status"] == "no_work_fenced"
    _, owner = handler._pic_load_register(_pic_load_meta(9))
    _, source = handler._pic_load_register(_pic_load_meta(7), home_takeover_owner=owner)
    assert source.state == "FENCED" and source.home_takeover_owner is None
    _, late = handler._pic_load_register(_pic_load_meta(7), object())
    assert late is source and late.startup is None


@pytest.mark.asyncio
async def test_pic_early_fenced_source_delivers_terminal_fallback_before_combine():
    calls = []
    async def terminal(request):
        calls.append(("terminal", request.room, request.seg_index))
        return SimpleNamespace(ok=True)
    handler = _pic_handler(SimpleNamespace(pic_scatter_handle=terminal))
    handler._consume_tasks = set()
    handler._consume_pic_results = lambda results: pic_worker.PicPrefillMixin._consume_pic_results(handler, results)
    handler._pic_load_work_close(_pic_work_close(7))
    async def results():
        if False:
            yield None
    async def submit():
        calls.append(("combine",))
        return results(), "combine"
    kwargs = dict(pic_load_meta=_pic_load_meta(9), pic_combine=[dict(is_local=True,
        source_load_meta=_pic_load_meta(7), room=42, seg_index=0, combine_instance_id=9)])
    combine = pic_worker.PicPrefillMixin._generate_pic(handler, kwargs, submit, {}, None, kv_cache_hit_engine_data=lambda _:None)
    await combine.__anext__()
    assert calls == [("terminal",42,0),("combine",)]
    assert handler._pic_load_work[(1,2,7)].state == "FENCED"
    await combine.aclose()
    await asyncio.gather(*list(handler._consume_tasks))


@pytest.mark.parametrize("meta", [_pic_load_meta(7,router_connection_id=8),
    _pic_load_meta(7,generation=1), _pic_load_meta(7,generation=3), _pic_load_meta(9)])
def test_pic_home_placeholder_keeps_original_owner_scope(meta):
    handler = _pic_handler(SimpleNamespace())
    _, owner = handler._pic_load_register(_pic_load_meta(9))
    scopes = dict(handler._pic_load_scopes)
    key, source = handler._pic_load_register(meta, home_takeover_owner=owner)
    assert source.state == "FENCED" and source.startup is None
    assert handler._pic_load_scopes == scopes
    assert key not in handler._pic_load_work or handler._pic_load_work[key] is owner
