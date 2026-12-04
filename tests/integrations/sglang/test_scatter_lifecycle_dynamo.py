import asyncio
import ast
import inspect
import threading
import textwrap
import types

import pytest

import nebula.integrations.sglang.transfer.scatter_xfer as sx
from nebula.integrations.sglang.serving.scheduler import NebulaSchedulerMixin
from nebula.integrations.sglang.cache.picache import PICache
from nebula.integrations.sglang.serving.segments import segment_hash


def _tree_cache(**fields):
    cache = types.SimpleNamespace(segment_key=lambda req,span,**_:segment_hash(req.origin_input_ids[span[0]:span[1]]),**fields)
    cache._account_locked_entry = types.MethodType(PICache._account_locked_entry, cache)
    entries = getattr(cache, "_entries", {})
    for key, entry in entries.items():
        entry.seg_hash = key
    cache._locked_full_tokens = sum(int(e.full_kv_slots.numel()) for e in entries.values()
                                    if e.lock_ref > 0 and e.full_kv_slots is not None)
    cache._locked_mamba_slots = sum(e.mamba_state_slot is not None for e in entries.values()
                                    if e.lock_ref > 0 and e.full_kv_slots is not None)
    return cache


@pytest.fixture
def scheduler_rank():
    with sx.get_parallel().override(attn_tp_rank=0):
        yield


def _tokenizer_runtime(monkeypatch):
    from sglang.srt.managers import tokenizer_manager as tm

    monkeypatch.setattr(tm, "get_exec", lambda: types.SimpleNamespace(
        features=types.SimpleNamespace(
            enable_watermark=False, watermark_key=None, watermark_context_window=4,
            watermark_default_enabled=False, watermark_enforce_all=False,
        ),
    ))
    monkeypatch.setattr(tm, "get_disagg", lambda: types.SimpleNamespace(
        language_only=False, disaggregation_transfer_backend="nixl",
    ))


class _SchedulerStub(types.SimpleNamespace, NebulaSchedulerMixin):
    def _release_aborted_request(self, req, message="Request aborted before forward."):
        from sglang.srt.managers.scheduler import Scheduler

        Scheduler._release_aborted_request(self, req, message)

    def collect_inflight_reqs(self):
        return set()




def _abort_runtime(monkeypatch, scheduler, req):
    from sglang.srt.managers import scheduler as sm
    from sglang.srt.managers.schedule_batch import ReqKvInfo

    req.kv = ReqKvInfo()
    req.output_ids = []
    req.weight_version_events = []
    req.session = None
    req.cache_request_handle = None
    req.release_mm_inputs_on_abort = lambda: None
    req.beam_group = None
    scheduler.tree_cache = getattr(scheduler, "tree_cache", types.SimpleNamespace())
    scheduler.tree_cache.finish = lambda *_args: None
    scheduler.mm_receiver = None
    scheduler.beam_coordinator = types.SimpleNamespace(retire_group=lambda _req: None)
    scheduler.dllm_config = None
    monkeypatch.setattr(sm, "get_serving", lambda: types.SimpleNamespace(weight_version="default"))


class _Entry:
    def __init__(self, lock_ref=0):
        self.lock_ref = lock_ref
        self.full_kv_slots = sx.torch.tensor([1, 2])
        self.mamba_state_slot = 3


def test_terminal_frame_needs_no_dma_fields(monkeypatch):
    from sglang.srt.managers.io_struct import PicScatterHandleReq
    from sglang.srt.managers.scheduler import Scheduler

    terminal = []
    monkeypatch.setattr(
        sx,
        "handle_scatter_terminal",
        lambda scheduler, room, seg_index, error, *, dma_terminal: terminal.append(
            (scheduler, room, seg_index, error, dma_terminal)
        ),
        raising=False,
    )
    scheduler = types.SimpleNamespace()
    request = PicScatterHandleReq(
        room=7,
        seg_index=2,
        combine_instance_id=99,
        terminal_error="source stopped",
    )

    Scheduler.handle_pic_scatter_handle(scheduler, request)

    assert terminal == [(scheduler, 7, 2, "source stopped", False)]
    assert not hasattr(scheduler, "_pic_scatter_handles")


def test_terminal_frame_carries_combine_instance_id(monkeypatch, scheduler_rank):
    scheduler = types.SimpleNamespace(
        server_args=types.SimpleNamespace(pic_scatter_timeout_s=30.0)
    )
    dispatched = []
    monkeypatch.setattr(
        sx,
        "_dispatch_envelope",
        lambda _scheduler, target, handles: dispatched.append((target, handles)),
    )

    sx._queue_terminal_failure(scheduler, 7, 2, 99, "source stopped")

    assert dispatched == [
        (
            99,
            [
                {
                    "room": 7,
                    "seg_index": 2,
                    "combine_instance_id": 99,
                    "terminal_error": "source stopped",
                    "home_tp_rank": 0,
                }
            ],
        )
    ]


def test_partial_submit_stays_pinned_until_handle_terminal(monkeypatch):
    entry = _Entry()
    state = ["PROC"]
    scheduler = types.SimpleNamespace(
        tree_cache=_tree_cache(_entries={b"seg": entry}),
    )
    manager = types.SimpleNamespace(
        agent=types.SimpleNamespace(check_xfer_state=lambda _handle: state[0])
    )

    def partial_submit(_scheduler, _handle, _entry, _room, _seg_index, handles, *, from_host):
        handles.append("kv-handle")
        error = RuntimeError("state submit failed")
        raise error

    terminal = []
    monkeypatch.setattr(sx, "_fire_write", partial_submit)
    monkeypatch.setattr(sx, "_get_manager", lambda _scheduler: manager)
    monkeypatch.setattr(
        sx, "_queue_terminal_failure", lambda *args: terminal.append(args), raising=False
    )

    sx._start_write(
        scheduler,
        types.SimpleNamespace(segment_cache_key=b"seg".hex()),
        entry,
        7,
        2,
        b"seg",
        combine_instance_id=99,
    )
    assert entry.lock_ref == 1
    assert scheduler._pic_write_inflight[0]["handles"] == ["kv-handle"]

    sx.drain_transfers(scheduler)
    assert entry.lock_ref == 1
    assert terminal == []

    state[0] = "DONE"
    sx.drain_transfers(scheduler)
    assert entry.lock_ref == 0
    assert scheduler._pic_write_inflight == []
    assert terminal[0][1:4] == (7, 2, 99)


def test_partial_state_submit_retains_every_posted_handle(monkeypatch):
    class Manager:
        def __init__(self):
            self._worker_handles = threading.local()
            self.attn_tp_size = 1
            self.agent = types.SimpleNamespace(
                add_remote_agent=lambda _meta: "peer",
                check_xfer_state=lambda _handle: "PROC",
            )

        def post(self, handle):
            self._worker_handles.value.append(handle)
            return handle

        def send_kvcache(self, *_args):
            return self.post("kv")

        def maybe_send_extra(self, *_args, **_kwargs):
            self.post("state-0")
            self.post("state-1")
            raise RuntimeError("state-1 submit failed")

    entry = _Entry()
    manager = Manager()
    scheduler = types.SimpleNamespace(
        tree_cache=_tree_cache(_entries={b"seg": entry}),
        _pic_push_recomputed={},
    )
    handle = types.SimpleNamespace(
        segment_cache_key=b"seg".hex(),
        agent_meta_b64="",
        dst_kv_ptrs=[1],
        dst_gpu_id=1,
        dst_kv_indices=[1, 2],
        notif_kv="7|2|kv",
        notif_mamba="7|2|mamba",
        dst_state_dim_per_tensor=None,
        dst_state_data_ptrs=[2],
        dst_state_indices=[3],
        dst_state_item_lens=[4],
    )
    monkeypatch.setattr(sx, "_get_manager", lambda _scheduler: manager)

    sx._start_write(
        scheduler,
        handle,
        entry,
        7,
        2,
        b"seg",
        combine_instance_id=99,
    )

    assert entry.lock_ref == 1
    assert scheduler._pic_write_inflight[0]["handles"] == [
        "kv",
        "state-0",
        "state-1",
    ]
    assert not hasattr(manager._worker_handles, "value")

    sx.drain_transfers(scheduler)

    assert entry.lock_ref == 1
    assert len(scheduler._pic_write_inflight) == 1


def test_combine_abort_quarantines_live_destination():
    key = (9, 0)
    info = {"aborted": False}
    req = types.SimpleNamespace(
        rid="combine-live-dma",
        pic_combine=[{"room": 9, "seg_index": 0}],
        pic_load_meta={
            "router_connection_id": 11,
            "generation": 12,
            "reservation_id": 13,
            "closed_frontier": 10,
        },
        _pic_combine_hold_hashes=[],
    )
    sent = []
    scheduler = types.SimpleNamespace(
        tree_cache=_tree_cache(_entries={}),
        _pic_scatter_pending={key: info},
        _pic_out_queue=[],
        _pic_combine_parked=[
            {"req": req, "hashes": [b"seg"], "deadline": float("inf")}
        ],
        ipc_channels=types.SimpleNamespace(
            send_to_tokenizer=types.SimpleNamespace(
                send_output=lambda message, output_req: sent.append(
                    (message, output_req)
                )
            )
        ),
    )

    sx.abort_parked_combines(
        scheduler,
        types.SimpleNamespace(
            rid=req.rid,
            abort_all=False,
            finished_reason=None,
            abort_message="client left",
        ),
    )

    assert len(sent) == 1
    assert info["aborted"] is True
    assert scheduler._pic_scatter_pending == {key: info}
    assert "kv_freed" not in info
    assert "mamba_freed" not in info
    assert [item.pic_load_meta for item in scheduler._pic_out_queue] == [
        req.pic_load_meta
    ]


def test_ready_combine_bootstrap_failure_is_logged_and_rethrown(monkeypatch):
    from sglang.srt.disaggregation.utils import DisaggregationMode

    req = types.SimpleNamespace(
        rid="combine-release",
        bootstrap_room=7,
        pic_combine=[],
        _pic_combine_hold_hashes=[],
    )
    parked_entry = {"req": req, "hashes": [], "deadline": float("inf")}
    scheduler = types.SimpleNamespace(
        disaggregation_mode=DisaggregationMode.PREFILL,
        _pic_combine_parked=[parked_entry],
        tree_cache=_tree_cache(_entries={}),
        _prefetch_kvcache=lambda _req: (_ for _ in ()).throw(
            RuntimeError("bootstrap enqueue failed")
        ),
    )
    logged = []
    monkeypatch.setattr(
        sx,
        "_get_manager",
        lambda _scheduler: types.SimpleNamespace(is_room_aborted=lambda _room: False),
    )
    monkeypatch.setattr(sx.logger, "error", lambda *args: logged.append(args))

    try:
        sx._try_release_combines(scheduler)
    except RuntimeError as error:
        assert str(error) == "bootstrap enqueue failed"
    else:
        raise AssertionError("combine release error must fail closed")

    assert scheduler._pic_combine_parked == [parked_entry]
    assert logged[0][0] == "PIC combine release FAILED: rid=%s err=%r"
    assert logged[0][1] == req.rid


def test_active_chunked_abort_waits_for_transfer_terminal(monkeypatch):
    from sglang.srt.disaggregation.utils import DisaggregationMode
    from sglang.srt.managers import scheduler as scheduler_module
    from sglang.srt.managers.scheduler import Scheduler

    calls = []
    sender = types.SimpleNamespace(
        abort=lambda: calls.append("abort"),
        is_transfer_active=lambda: calls.append("active") or True,
    )
    req = types.SimpleNamespace(
        rid="active-transfer",
        is_pic_combine=False,
        disagg_kv_sender=sender,
        time_stats=types.SimpleNamespace(
            trace_ctx=types.SimpleNamespace(abort=lambda **_kwargs: None)
        ),
        to_finish=object(),
    )
    scheduler = _SchedulerStub(
        _pending_chunked_abort_req=req,
        chunked_req=req,
        disaggregation_mode=DisaggregationMode.PREFILL,
        disagg_prefill_inflight_queue=[],
        _chunked_req_scheduled_last_iter=True,
    )
    monkeypatch.setattr(
        scheduler_module,
        "prepare_abort",
        lambda got_req, message: calls.append((got_req, message)),
    )
    monkeypatch.setattr(
        "sglang.srt.disaggregation.utils.prepare_abort", scheduler_module.prepare_abort
    )

    Scheduler.process_pending_chunked_abort(scheduler)

    assert calls[:2] == ["abort", "active"]
    assert calls[2] == (req, "Aborted")
    assert scheduler.disagg_prefill_inflight_queue == [req]
    assert scheduler.chunked_req is None
    assert scheduler._pending_chunked_abort_req is None


@pytest.mark.parametrize("sender_state", ["inactive", "legacy", "scatter"])
def test_chunked_abort_keeps_native_cleanup_when_dma_does_not_block(monkeypatch, sender_state):
    from sglang.srt.disaggregation.utils import DisaggregationMode
    from sglang.srt.managers import scheduler as scheduler_module
    from sglang.srt.managers.scheduler import Scheduler

    calls = []
    sender = types.SimpleNamespace(abort=lambda: calls.append("sender_abort"))
    if sender_state != "legacy":
        sender.is_transfer_active = lambda: calls.append("active") or False
    req = types.SimpleNamespace(
        rid="chunk", disagg_kv_sender=sender, discard_output_reason=None,
        to_finish=object(),
        pic_scatter_single_seg=sender_state == "scatter",
        time_stats=types.SimpleNamespace(
            trace_ctx=types.SimpleNamespace(abort=lambda **_: calls.append("trace"))
        ),
    )
    scheduler = _SchedulerStub(
        _pending_chunked_abort_req=req, chunked_req=req,
        disaggregation_mode=DisaggregationMode.PREFILL,
        _chunked_req_scheduled_last_iter=True, enable_hicache_storage=False,
        req_to_metadata_buffer_idx_allocator=object(),
        tree_cache=_tree_cache(supports_mamba=lambda: False),
        ipc_channels=types.SimpleNamespace(
            send_to_tokenizer=types.SimpleNamespace(
                send_output=lambda *args: calls.append("output")
            )
        ),
    )
    monkeypatch.setattr(sx, "terminalize_pic_before_forward", lambda *_: calls.append("terminal"))
    prepare = lambda *_: calls.append("prepare")
    monkeypatch.setattr(scheduler_module, "prepare_abort", prepare)
    monkeypatch.setattr("sglang.srt.disaggregation.utils.prepare_abort", prepare)
    monkeypatch.setattr(scheduler_module, "maybe_release_metadata_buffer", lambda *_: calls.append("metadata"))

    _abort_runtime(monkeypatch, scheduler, req)
    scheduler.clear_pending_chunk_send = lambda _req: calls.append("clear_send")
    monkeypatch.setattr(scheduler_module, "release_kv_cache", lambda *_args, **_kwargs: calls.append("kv_release"))
    Scheduler.process_pending_chunked_abort(scheduler)

    transport = [] if sender_state == "scatter" else ["sender_abort"]
    if sender_state == "inactive":
        transport.append("active")
    assert calls == [
        "terminal", *transport, "prepare", "trace", "clear_send",
        "sender_abort", "metadata", "terminal", "kv_release", "output",
    ]
    assert req.to_finish is None and req.pending_bootstrap is False
    assert scheduler.chunked_req is scheduler._pending_chunked_abort_req is None


def test_pic_chunked_abort_waits_for_all_inflight_results():
    from nebula.integrations.sglang.serving.control_plane import emit_deferred_pic_compute_done_once, emit_pic_compute_done_once

    req = types.SimpleNamespace(
        pic_combine=[],
        pic_load_meta={"reservation_id": 13},
        inflight_middle_chunks=2,
    )
    scheduler = types.SimpleNamespace(_pic_out_queue=[], tree_cache=_tree_cache(_entries={}))

    sx.terminalize_pic_before_forward(scheduler, req, "Aborted")
    assert scheduler._pic_out_queue == []

    for remaining in (1, 0):
        req.inflight_middle_chunks = remaining
        assert emit_deferred_pic_compute_done_once(scheduler, req) == (
            remaining == 0
        )
        assert len(scheduler._pic_out_queue) == (remaining == 0)

    assert scheduler._pic_out_queue[0].pic_load_meta == req.pic_load_meta
    assert not emit_deferred_pic_compute_done_once(scheduler, req)
    assert not emit_pic_compute_done_once(scheduler, req)


def test_prefill_terminal_paths_cleanup_combine_holds(monkeypatch):
    from sglang.srt.disaggregation import prefill

    cleaned = []
    prepared = []
    streamed = []
    monkeypatch.setattr(
        sx,
        "terminalize_pic_combine",
        lambda scheduler, req: cleaned.append((scheduler, req)),
    )
    monkeypatch.setattr(
        prefill,
        "prepare_abort",
        lambda *args, **kwargs: prepared.append((args, kwargs)),
    )
    monkeypatch.setattr(
        prefill, "maybe_release_metadata_buffer", lambda *_args: None
    )

    trace = types.SimpleNamespace(abort=lambda **_kwargs: None)
    oversized = types.SimpleNamespace(
        rid="oversized-combine",
        origin_input_ids=[1, 2, 3],
        time_stats=types.SimpleNamespace(trace_ctx=trace),
        return_logprob=False,
    )
    bootstrap_scheduler = types.SimpleNamespace(
        tree_cache=_tree_cache(),
        output_streamer=types.SimpleNamespace(
            stream_output=lambda reqs, return_logprob: streamed.append(
                (reqs, return_logprob)
            )
        ),
    )
    queue = types.SimpleNamespace(
        max_total_num_tokens=2,
        scheduler=bootstrap_scheduler,
    )

    assert prefill.PrefillBootstrapQueue._check_if_req_exceed_kv_capacity(
        queue, oversized
    )

    bootstrap_failed = types.SimpleNamespace(
        rid="bootstrap-failed-combine",
        bootstrap_room=9,
        req_pool_idx=None,
        pending_bootstrap=True,
        return_logprob=False,
        disagg_kv_sender=types.SimpleNamespace(failure_exception=lambda: None),
        time_stats=types.SimpleNamespace(trace_ctx=trace),
    )
    scheduler = types.SimpleNamespace(
        ps=types.SimpleNamespace(tp_rank=0),
        tree_cache=_tree_cache(supports_mamba=lambda: False),
        req_to_metadata_buffer_idx_allocator=object(),
        output_streamer=bootstrap_scheduler.output_streamer,
        metrics_reporter=types.SimpleNamespace(enable_metrics=False),
        enable_hicache_storage=False,
    )

    _abort_runtime(monkeypatch, scheduler, bootstrap_failed)
    scheduler.clear_pending_chunk_send = lambda _req: None
    monkeypatch.setattr(prefill, "get_parallel", lambda: types.SimpleNamespace(tp_rank=0))
    prefill.SchedulerDisaggregationPrefillMixin.handle_bootstrap_failure(
        scheduler, bootstrap_failed
    )

    assert cleaned == [
        (bootstrap_scheduler, oversized),
        (scheduler, bootstrap_failed),
    ]
    assert bootstrap_failed.pending_bootstrap is False
    assert len(prepared) == 2


@pytest.mark.parametrize("copy_ready", [False, True])
def test_full_prefill_combine_emits_load_done_before_release(monkeypatch, copy_ready):
    from sglang.srt.disaggregation import prefill
    from nebula.integrations.sglang.serving.scheduler import NebulaSchedulerMixin

    released = []
    calls = []
    prefetched = (sx.torch.tensor([13, 5], dtype=sx.torch.int32),
                  sx.torch.tensor(7, dtype=sx.torch.int32))
    req = types.SimpleNamespace(
        rid="combine-final",
        _pic_pd_transfer_indices=prefetched,
        inflight_middle_chunks=0,
        pending_bootstrap=False,
        output_ids=[],
        return_logprob=False,
        pic_scatter_single_seg=False,
        is_pic_combine=True,
        pic_load_meta={"reservation_id": 13},
        grammar=None,
        discard_output_reason=None,
        to_finish=None,
        finished_reason=None,
        return_sampling_mask=False,
        time_stats=types.SimpleNamespace(
            set_prefill_finished_time=lambda: None,
            set_prefill_transfer_queue_entry_time=lambda: None,
        ),
    )
    scheduler = types.SimpleNamespace(
        _pic_out_queue=[],
        tree_cache=object(),
        checkpoint_disagg_prefill=lambda _req: None,
        maybe_send_health_check_signal=lambda: None,
        disagg_prefill_inflight_queue=[],
        batch_result_processor=types.SimpleNamespace(
            move_logprobs_to_cpu=lambda **_kwargs: None,
            snapshot_auxiliary_output_starts=lambda *_args: None,
        ),
        spec_algorithm=types.SimpleNamespace(is_eagle=lambda: False),
        send_kv_chunk=lambda _req, **kwargs: calls.append(("send", kwargs)),
        metrics_reporter=types.SimpleNamespace(
            report_prefill_stats=lambda **_kwargs: None
        ),
    )
    scheduler._pic_finish_disagg_prefill = types.MethodType(
        NebulaSchedulerMixin._pic_finish_disagg_prefill, scheduler
    )
    batch = types.SimpleNamespace(
        reqs=[req],
        spec_info=None,
        prefill_stats=None,
        dp_cooperation_info=None,
    )
    result = types.SimpleNamespace(
        logits_output=None,
        auxiliary_host_output=None,
        next_draft_input=None,
        next_token_ids=types.SimpleNamespace(tolist=lambda: [7]),
        extend_input_len_per_req=None,
        extend_logprob_start_len_per_req=None,
        copy_done=(types.SimpleNamespace(synchronize=lambda: calls.append(("join", None)))
                   if copy_ready else None),
        routed_experts_output=None,
        indexer_topk_output=None,
        fpm_start_event=None,
        can_run_cuda_graph=False,
    )
    monkeypatch.setattr(prefill, "get_disagg", lambda: types.SimpleNamespace(
        disaggregation_decode_allocation_policy="preallocate",
    ))
    monkeypatch.setattr(
        sx,
        "release_combine_holds",
        lambda *_args: released.append(len(scheduler._pic_out_queue)),
    )
    monkeypatch.setattr(sx, "pic_combine_cached_tokens", lambda *_args: 2)

    prefill.SchedulerDisaggregationPrefillMixin.process_batch_result_disagg_prefill(
        scheduler, batch, result
    )

    if copy_ready:
        assert [name for name, _ in calls] == ["join", "send"]
        assert calls[-1][1]["last_chunk"] is True
        assert calls[-1][1]["transfer_indices"] is prefetched
        assert req._pic_pd_transfer_indices is None
    else:
        assert calls == [("send", {"last_chunk": True})]
        assert req._pic_pd_transfer_indices is prefetched
    assert released == [1]
    assert [item.pic_load_meta for item in scheduler._pic_out_queue] == [
        req.pic_load_meta
    ]


@pytest.mark.parametrize("is_local", [False, True])
def test_terminal_before_prealloc_recomputes_locally(monkeypatch, is_local):
    monkeypatch.setattr(sx, "get_parallel", lambda: types.SimpleNamespace(attn_tp_rank=0))
    scheduler = types.SimpleNamespace(
        server_args=types.SimpleNamespace(pic_scatter_timeout_s=30.0),
        tree_cache=_tree_cache(_entries={}),
    )
    sx.handle_scatter_terminal(scheduler, 42, 0, "source stopped")
    req = types.SimpleNamespace(
        pic_combine=[
            {
                "room": 42,
                "seg_index": 0,
                "worker_instance_id": 8,
                "combine_instance_id": 9,
                "is_local": is_local,
            }
        ],
        pic_segments=[(0, 2), (2, 3)], pic_segment_cacheable=[True, False],
        origin_input_ids=[1, 2, 3],
    )
    monkeypatch.setattr(
        sx,
        "_alloc_dst",
        lambda *_args, **_kwargs: (_ for _ in ()).throw(
            AssertionError("must not allocate")
        ),
    )

    sx.prealloc_and_push_handles(scheduler, req)

    assert req.pic_combine == []
    assert sx.combine_gate_hashes(req) == []
    assert scheduler._pic_scatter_terminal_errors == {}


def test_local_arrivals_claim_only_their_request_key():
    scheduler = types.SimpleNamespace(
        server_args=types.SimpleNamespace(pic_scatter_timeout_s=30.0),
        tree_cache=_tree_cache(_entries={}),
    )

    def combine_req(room):
        return types.SimpleNamespace(
            pic_combine=[
                {
                    "room": room,
                    "seg_index": 0,
                    "combine_instance_id": 9,
                    "is_local": True,
                }
            ],
            pic_segments=[(0, 2), (2, 3)], pic_segment_cacheable=[True, False],
            origin_input_ids=[1, 2, 3],
        )

    first = combine_req(41)
    second = combine_req(42)
    sx.prealloc_and_push_handles(scheduler, first)
    sx.prealloc_and_push_handles(scheduler, second)
    seg_hash = segment_hash([1, 2])

    assert set(scheduler._pic_local_hold_claims) == {(41, 0), (42, 0)}
    assert not sx.combine_ready(scheduler, first, [seg_hash])
    assert not sx.combine_ready(scheduler, second, [seg_hash])

    entry = _Entry()
    entry.seg_hash = seg_hash
    scheduler.tree_cache._entries[seg_hash] = entry
    sx.maybe_push_after_prefill(
        types.SimpleNamespace(
            origin_input_ids=[1, 2],
            pic_scatter_meta={
                "scatter_room": 41,
                "seg_index": 0,
                "combine_instance_id": 9,
                "is_local": True,
            },
        ),
        scheduler,
    )

    assert sx.combine_ready(scheduler, first, [seg_hash])
    assert not sx.combine_ready(scheduler, second, [seg_hash])
    assert set(scheduler._pic_local_hold_claims) == {(42, 0)}

    sx.maybe_push_after_prefill(
        types.SimpleNamespace(
            origin_input_ids=[1, 2],
            pic_scatter_meta={
                "scatter_room": 42,
                "seg_index": 0,
                "combine_instance_id": 9,
                "is_local": True,
            },
        ),
        scheduler,
    )

    assert sx.combine_ready(scheduler, second, [seg_hash])
    assert scheduler._pic_local_hold_claims == {}
    assert entry.lock_ref == 2

    sx.release_combine_holds(scheduler, first)
    sx.release_combine_holds(scheduler, second)
    assert entry.lock_ref == 0


def test_pic_scatter_ack_waits_for_scheduler_ipc():
    from sglang.srt.managers.tokenizer_control_mixin import TokenizerControlMixin

    async def run():
        accepted = asyncio.Event()

        class Sender:
            async def send_pyobj(self, _obj):
                await accepted.wait()

        manager = types.SimpleNamespace(
            auto_create_handle_loop=lambda: None,
            _async_dispatch_to_scheduler=Sender().send_pyobj,
        )
        task = asyncio.create_task(
            TokenizerControlMixin.pic_scatter_handle(manager, object())
        )
        await asyncio.sleep(0)
        assert not task.done()
        accepted.set()
        result = await task
        assert result.ok is True

    asyncio.run(run())


def test_engine_dispatch_only_waits_for_tokenizer_handoff():
    from sglang.srt.entrypoints.engine import Engine

    sync_tree = ast.parse(textwrap.dedent(inspect.getsource(Engine.generate)))
    assert not any(
        isinstance(node, ast.Name) and node.id == "dispatch_only"
        for node in ast.walk(sync_tree)
    )

    async def run():
        calls = []

        class TokenizerManager:
            async def generate_request(self, obj, request, dispatch_only=False):
                calls.append((obj, request, dispatch_only))
                if False:
                    yield None

        engine = Engine.__new__(Engine)
        engine.tokenizer_manager = TokenizerManager()
        engine._resolve_routed_dp_rank = lambda routed, deprecated: routed

        result = await Engine.async_generate(
            engine,
            prompt="segment",
            stream=True,
            pic_scatter_single_seg=True,
            pic_scatter_meta={"scatter_room": 7, "seg_index": 2},
            dispatch_only=True,
        )

        assert result is None
        assert len(calls) == 1
        assert calls[0][1:] == (None, True)
        assert calls[0][0].pic_scatter_single_seg is True

    asyncio.run(run())


def test_pic_combine_async_generate_waits_for_scheduler_handoff(monkeypatch):
    _tokenizer_runtime(monkeypatch)
    from sglang.srt.disaggregation.utils import DisaggregationMode
    from sglang.srt.entrypoints.engine import Engine
    from sglang.srt.managers import scheduler as scheduler_module
    from sglang.srt.managers.scheduler import Scheduler
    from sglang.srt.managers.tokenizer_manager import TokenizerManager

    meta = {
        "router_connection_id": 11,
        "generation": 12,
        "reservation_id": 13,
        "closed_frontier": 10,
    }

    class AsyncContext:
        async def __aenter__(self):
            return self

        async def __aexit__(self, *_args):
            return None

        async def wait_for(self, predicate):
            assert predicate()

    class Stats:
        trace_ctx = types.SimpleNamespace(abort=lambda **_kwargs: None)

        def set_tokenize_finish_time(self):
            pass

        def set_api_server_dispatch_time(self):
            pass

        def set_api_server_dispatch_finish_time(self):
            pass

    class SamplingParams:
        def __init__(self, **kwargs):
            self.max_new_tokens = kwargs.get("max_new_tokens", 1)
            self.watermark = None

        def normalize(self, _tokenizer):
            pass

        def verify(self, _vocab_size):
            pass

    class Req:
        def __init__(
            self,
            rid,
            _input_text,
            input_ids,
            sampling_params,
            **kwargs,
        ):
            self.rid = rid
            self.origin_input_ids = input_ids
            self.sampling_params = sampling_params
            self.return_logprob = kwargs["return_logprob"]
            self.return_routed_experts = kwargs["return_routed_experts"]
            self.routed_experts_start_len = kwargs["routed_experts_start_len"]
            self.is_prefill_only = True
            self.return_sampling_mask = False
            self.finished_reason = None
            self.to_finish = None

    async def run():
        send_future = asyncio.get_running_loop().create_future()
        sent = []
        manager = TokenizerManager.__new__(TokenizerManager)
        manager.server_args = types.SimpleNamespace(
            tokenizer_worker_num=1,
            language_only=False,
            dp_size=1,
            disaggregation_transfer_backend="nixl",
        )
        manager.preferred_sampling_params = None
        manager.sampling_params_class = SamplingParams
        manager.model_config = types.SimpleNamespace(vocab_size=100)
        manager.tokenizer = None
        manager.rid_to_state = {}
        manager.auto_create_handle_loop = lambda: None
        manager._set_default_priority = lambda _obj: None
        manager._init_req_state = lambda obj, _request: manager.rid_to_state.update(
            {obj.rid: types.SimpleNamespace(prompt_token_ids=None, time_stats=Stats())}
        )
        manager.request_logger = types.SimpleNamespace(
            log_received_request=lambda *_args: None
        )
        manager.is_pause = False
        manager.is_pause_cond = AsyncContext()
        manager.model_update_lock = types.SimpleNamespace(reader_lock=AsyncContext())
        manager._validate_and_resolve_lora = lambda _obj: asyncio.sleep(0)
        manager._tokenize_one_request = lambda obj: asyncio.sleep(
            0,
            result=TokenizerManager._create_tokenized_object(
                manager, obj, "", list(obj.input_ids)
            ),
        )
        async def send_one(obj):
            sent.append(obj)
            await send_future

        manager._send_one_request = send_one
        manager._release_req_states_on_failure = lambda _states: None

        async def wait_one_response(_obj, _request):
            if False:
                yield None

        manager._wait_one_response = wait_one_response

        engine = Engine.__new__(Engine)
        engine.tokenizer_manager = manager
        engine._resolve_routed_dp_rank = lambda routed, _deprecated: routed
        task = asyncio.create_task(
            Engine.async_generate(
                engine,
                input_ids=[1, 2],
                sampling_params={},
                stream=True,
                pic_combine=[],
                pic_load_meta=meta,
            )
        )

        while not sent:
            if task.done():
                await task
            await asyncio.sleep(0)
        assert sent[0].pic_load_meta == meta
        assert not task.done()

        send_future.set_result(None)
        results = await task
        assert results is not None

        captured = []
        scheduler = types.SimpleNamespace(
            session_controller={},
            tokenizer=None,
            model_config=types.SimpleNamespace(vocab_size=100, hf_eos_token_id={2}),
            server_args=types.SimpleNamespace(
                disaggregation_bootstrap_port=8999,
                pic_enable=False,
                pic_algorithm=None,
                pic_checkpoint_algo=None,
                pic_redknot_enable=False,
                allow_auto_truncate=False,
            ),
            disaggregation_mode=DisaggregationMode.NULL,
            metrics_reporter=types.SimpleNamespace(enable_metrics=False),
            metrics_collector=None,
            dllm_config=None,
            transfer_backend=None,
            spec_algorithm=types.SimpleNamespace(
                is_dflash_family=lambda: False, is_uno=lambda: False,
            ),
            enable_session_radix_cache=False,
            tree_cache=_tree_cache(cache_controller=None),
            _maybe_namespace_elastic_radix_cache=lambda _req: None,
            validate_dllm_request=lambda _req: None,
            max_req_input_len=100,
            grammar_manager=types.SimpleNamespace(
                process_req_with_grammar=lambda _req: False
            ),
            init_req_max_new_tokens=lambda _req: None,
            _add_request_to_queue=lambda req: captured.append(req),
        )
        monkeypatch.setattr(scheduler_module, "Req", Req)
        monkeypatch.setattr(
            scheduler_module, "validate_input_length", lambda *_args: None
        )

        scheduler._handle_generate_request = lambda obj, cleanup, **kwargs: (
            Scheduler._handle_generate_request(scheduler, obj, cleanup, **kwargs)
        )
        monkeypatch.setattr(scheduler_module, "get_disagg", lambda: types.SimpleNamespace(
            disaggregation_bootstrap_port=8999,
        ))
        monkeypatch.setattr(scheduler_module, "get_serving", lambda: types.SimpleNamespace(
            allow_auto_truncate=False,
        ))
        monkeypatch.setattr(scheduler_module, "get_device", lambda: types.SimpleNamespace(
            mlx_enable_sampling=False,
        ))
        monkeypatch.setattr(scheduler_module, "get_parallel", lambda: types.SimpleNamespace(
            pp_rank=1,
        ))
        Scheduler.handle_generate_request(scheduler, sent[0])

        assert captured[0].pic_load_meta == meta
        await results.aclose()

    asyncio.run(run())


def test_direct_pic_combine_caller_receives_response_without_handoff_marker(monkeypatch):
    _tokenizer_runtime(monkeypatch)
    from sglang.srt.managers.io_struct import GenerateReqInput
    from sglang.srt.managers.tokenizer_manager import TokenizerManager

    class AsyncContext:
        async def __aenter__(self):
            return self

        async def __aexit__(self, *_args):
            return None

        async def wait_for(self, predicate):
            assert predicate()

    async def run():
        manager = TokenizerManager.__new__(TokenizerManager)
        manager.server_args = types.SimpleNamespace(
            tokenizer_worker_num=1, language_only=False
        )
        manager.rid_to_state = {}
        manager.auto_create_handle_loop = lambda: None
        manager._set_default_priority = lambda _obj: None
        manager._init_req_state = lambda obj, _request: manager.rid_to_state.update(
            {obj.rid: types.SimpleNamespace(prompt_token_ids=None)}
        )
        manager.request_logger = types.SimpleNamespace(
            log_received_request=lambda *_args: None
        )
        manager.tokenizer = None
        manager.is_pause = False
        manager.is_pause_cond = AsyncContext()
        manager.model_update_lock = types.SimpleNamespace(reader_lock=AsyncContext())
        manager._validate_and_resolve_lora = lambda _obj: asyncio.sleep(0)
        manager._tokenize_one_request = lambda _obj: asyncio.sleep(
            0,
            result=types.SimpleNamespace(
                input_ids=[1, 2],
                time_stats=types.SimpleNamespace(
                    set_api_server_dispatch_time=lambda: None,
                    set_api_server_dispatch_finish_time=lambda: None,
                ),
            ),
        )
        sent = []

        def send(obj):
            sent.append(obj)
            future = asyncio.get_running_loop().create_future()
            future.set_result(None)
            return future

        manager._send_one_request = send

        async def wait_one_response(_obj, _request):
            yield {"response": "normal"}

        manager._wait_one_response = wait_one_response
        manager._release_req_states_on_failure = lambda _states: None
        obj = GenerateReqInput(
            input_ids=[1, 2],
            sampling_params={},
            pic_combine=[],
            pic_load_meta={"reservation_id": 13},
        )

        responses = [item async for item in manager.generate_request(obj)]

        assert responses == [{"response": "normal"}]
        assert len(sent) == 1

    asyncio.run(run())


def test_unsupported_pic_load_metadata_is_rejected_before_state_or_send():
    from sglang.srt.managers.io_struct import GenerateReqInput
    from sglang.srt.managers.tokenizer_manager import TokenizerManager

    async def run():
        cases = [
            ({"input_ids": [[1], [2]]}, "pic_load_meta"),
            (
                {
                    "input_ids": [1],
                    "session_params": {"id": "session"},
                    "pic_combine": [],
                },
                "session",
            ),
        ]
        for kwargs, error_text in cases:
            manager = TokenizerManager.__new__(TokenizerManager)
            manager.auto_create_handle_loop = lambda: None
            manager._set_default_priority = lambda _obj: None
            manager._init_req_state = lambda *_args: (_ for _ in ()).throw(
                AssertionError("metadata must fail before request state")
            )
            obj = GenerateReqInput(
                **kwargs,
                sampling_params={},
                pic_load_meta={"reservation_id": 1},
            )
            generator = manager.generate_request(obj)
            try:
                await generator.__anext__()
            except ValueError as error:
                assert error_text in str(error)
            else:
                raise AssertionError(f"{error_text} rejection expected")

    asyncio.run(run())


@pytest.mark.parametrize("batched", [False, True])
def test_pic_load_event_reaches_registered_callback_once(batched, monkeypatch):
    from sglang.srt.managers.io_struct import (
        PicControlBatchOut,
        PicLoadEventOut,
        PicResidencyDeltaOut,
    )
    from sglang.srt.managers.tokenizer_manager import TokenizerManager

    meta = {"reservation_id": 13}
    event = PicLoadEventOut(pic_load_meta=meta)
    if batched:
        event = PicControlBatchOut(
            [event, PicResidencyDeltaOut(seg_token_hash=17, op="store")]
        )

    class Receiver:
        def __init__(self):
            self.sent = False

        async def recv_pyobj(self):
            if not self.sent:
                self.sent = True
                return event
            raise asyncio.CancelledError

    class Disabled:
        def __enter__(self):
            pass

        def __exit__(self, *_args):
            pass

    manager = TokenizerManager.__new__(TokenizerManager)
    manager.recv_from_detokenizer = Receiver()
    monkeypatch.setattr(
        "sglang.srt.managers.tokenizer_manager.async_sock_recv",
        lambda receiver: receiver.recv_pyobj(),
    )
    manager.soft_watchdog = types.SimpleNamespace(
        disable=lambda: Disabled(), feed=lambda: None
    )
    seen = []
    TokenizerManager.register_pic_out_callback(manager, seen.append)

    try:
        asyncio.run(TokenizerManager.handle_loop(manager))
    except asyncio.CancelledError:
        pass

    assert seen == [event]


def test_post_handoff_context_error_does_not_report_admission_failure(monkeypatch):
    _tokenizer_runtime(monkeypatch)
    from sglang.srt.managers import tokenizer_manager as tokenizer_manager_module
    from sglang.srt.managers.tokenizer_manager import TokenizerManager

    class AsyncContext:
        async def __aenter__(self):
            return self

        async def __aexit__(self, *_args):
            raise RuntimeError("reader lock exit failed")

    class PauseContext:
        async def __aenter__(self):
            return self

        async def __aexit__(self, *_args):
            return None

        async def wait_for(self, predicate):
            assert predicate()

    class Obj:
        rid = "scatter-rid"
        routed_dp_rank = None
        is_single = True
        pic_scatter_single_seg = True
        return_prompt_token_ids = False

        def normalize_batch_and_arguments(self):
            pass

    class Stats:
        def set_api_server_dispatch_time(self):
            pass

        def set_api_server_dispatch_finish_time(self):
            pass

    async def run():
        sent = []
        discarded = []
        logged = []
        manager = TokenizerManager.__new__(TokenizerManager)
        manager.server_args = types.SimpleNamespace(
            tokenizer_worker_num=1,
            language_only=False,
        )
        manager.rid_to_state = {}
        manager.auto_create_handle_loop = lambda: None
        manager._set_default_priority = lambda _obj: None
        manager._init_req_state = lambda obj, _request: manager.rid_to_state.update(
            {obj.rid: types.SimpleNamespace(prompt_token_ids=None)}
        )
        manager.request_logger = types.SimpleNamespace(
            log_received_request=lambda *_args: None
        )
        manager.tokenizer = None
        manager.is_pause = False
        manager.is_pause_cond = PauseContext()
        manager.model_update_lock = types.SimpleNamespace(reader_lock=AsyncContext())
        manager._validate_and_resolve_lora = lambda _obj: asyncio.sleep(0)
        manager._tokenize_one_request = lambda _obj: asyncio.sleep(
            0, result=types.SimpleNamespace(time_stats=Stats())
        )
        manager._send_one_request = lambda obj: asyncio.sleep(0, result=sent.append(obj))
        manager._release_req_states_on_failure = lambda states: discarded.extend(states)
        monkeypatch.setattr(
            tokenizer_manager_module.logger,
            "exception",
            lambda message: logged.append(message),
        )

        obj = Obj()
        async for _ in manager.generate_request(
            obj, request=None, dispatch_only=True
        ):
            raise AssertionError("dispatch-only request produced a response")

        assert len(sent) == 1
        assert discarded == []
        assert obj.rid in manager.rid_to_state
        assert logged == [
            "PIC scatter admission failed after scheduler IPC handoff; "
            "treating the request as admitted"
        ]

    asyncio.run(run())


def test_cancelled_admission_resolves_ipc_handoff_before_return(monkeypatch):
    _tokenizer_runtime(monkeypatch)
    from sglang.srt.managers.tokenizer_manager import TokenizerManager

    class AsyncContext:
        async def __aenter__(self):
            return self

        async def __aexit__(self, *_args):
            return None

        async def wait_for(self, predicate):
            assert predicate()

    class Obj:
        rid = "cancelled-scatter"
        routed_dp_rank = None
        is_single = True
        pic_scatter_single_seg = True
        return_prompt_token_ids = False

        def normalize_batch_and_arguments(self):
            pass

    class Stats:
        def set_api_server_dispatch_time(self):
            pass

        def set_api_server_dispatch_finish_time(self):
            pass

    async def run():
        send_future = asyncio.get_running_loop().create_future()
        sent = []
        discarded = []
        manager = TokenizerManager.__new__(TokenizerManager)
        manager.server_args = types.SimpleNamespace(
            tokenizer_worker_num=1,
            language_only=False,
        )
        manager.rid_to_state = {}
        manager.auto_create_handle_loop = lambda: None
        manager._set_default_priority = lambda _obj: None
        manager._init_req_state = lambda obj, _request: manager.rid_to_state.update(
            {obj.rid: types.SimpleNamespace(prompt_token_ids=None)}
        )
        manager.request_logger = types.SimpleNamespace(
            log_received_request=lambda *_args: None
        )
        manager.tokenizer = None
        manager.is_pause = False
        manager.is_pause_cond = AsyncContext()
        manager.model_update_lock = types.SimpleNamespace(
            reader_lock=AsyncContext()
        )
        manager._validate_and_resolve_lora = lambda _obj: asyncio.sleep(0)
        manager._tokenize_one_request = lambda _obj: asyncio.sleep(
            0, result=types.SimpleNamespace(time_stats=Stats())
        )
        async def send_one(obj):
            sent.append(obj)
            await send_future

        manager._send_one_request = send_one
        manager._release_req_states_on_failure = lambda states: discarded.extend(states)

        obj = Obj()

        async def admit():
            async for _ in manager.generate_request(
                obj, request=None, dispatch_only=True
            ):
                raise AssertionError("dispatch-only request produced a response")

        task = asyncio.create_task(admit())
        while not sent:
            if task.done():
                await task
            await asyncio.sleep(0)
        task.cancel()
        await asyncio.sleep(0)

        assert not task.done()
        assert not send_future.cancelled()

        task.cancel()
        await asyncio.sleep(0)

        assert not task.done()
        assert not send_future.cancelled()

        send_future.set_result(None)
        await task

        assert len(sent) == 1
        assert discarded == []
        assert obj.rid in manager.rid_to_state

    asyncio.run(run())


def test_admitted_waiting_scatter_abort_sends_one_terminal(monkeypatch, scheduler_rank):
    from sglang.srt.disaggregation.utils import DisaggregationMode
    from sglang.srt.managers.io_struct import AbortReq
    from sglang.srt.managers.scheduler import Scheduler

    req = types.SimpleNamespace(
        rid="admitted-scatter",
        pic_scatter_meta={
            "scatter_room": 7,
            "seg_index": 2,
            "combine_instance_id": 99,
        },
        is_pic_combine=False,
        mamba_pool_idx=None,
    )
    scheduler_outputs = []
    scheduler = _SchedulerStub(
        server_args=types.SimpleNamespace(pic_scatter_timeout_s=30.0),
        waiting_queue=[req],
        chunked_req=None,
        enable_hicache_storage=False,
        disaggregation_mode=DisaggregationMode.NULL,
        ipc_channels=types.SimpleNamespace(
            send_to_tokenizer=types.SimpleNamespace(
                send_output=lambda *args: scheduler_outputs.append(args)
            )
        ),
        grammar_manager=types.SimpleNamespace(abort_requests=lambda _req: None),
        running_batch=types.SimpleNamespace(reqs=[]),
        cur_batch=None,
    )
    _abort_runtime(monkeypatch, scheduler, req)
    abort = AbortReq(rid=req.rid, abort_message="client cancelled")

    Scheduler.abort_request(scheduler, abort)
    Scheduler.abort_request(scheduler, abort)

    assert scheduler.waiting_queue == []
    assert len(scheduler_outputs) == 1
    assert len(scheduler._pic_out_queue) == 1
    terminal = scheduler._pic_out_queue[0]
    assert terminal.target_instance_id == 99
    assert terminal.handles == [
        {
            "room": 7,
            "seg_index": 2,
            "combine_instance_id": 99,
            "terminal_error": "client cancelled",
            "home_tp_rank": 0,
        }
    ]


def test_validation_reject_terminalizes_without_waiting_or_forward(scheduler_rank):
    from sglang.srt.managers.schedule_batch import FINISH_ABORT
    from sglang.srt.managers.scheduler import Scheduler

    traced = []
    queued = []
    wait_stats = types.SimpleNamespace(
        wait_queue_entry_time=0.0,
        trace_ctx=types.SimpleNamespace(
            abort=lambda **kwargs: traced.append(kwargs)
        ),
    )
    wait_stats.set_wait_queue_entry_time = lambda: queued.append("timestamp")
    req = types.SimpleNamespace(
        rid="invalid-scatter",
        priority=None,
        to_finish=FINISH_ABORT("invalid scatter input"),
        finished_reason=None,
        pic_scatter_single_seg=True,
        pic_scatter_meta={
            "scatter_room": 8,
            "seg_index": 3,
            "combine_instance_id": 100,
        },
        origin_input_ids=[0],
        time_stats=wait_stats,
    )
    scheduler_outputs = []
    scheduler = _SchedulerStub(
        server_args=types.SimpleNamespace(pic_scatter_timeout_s=30.0),
        enable_priority_scheduling=False,
        abort_on_priority_when_disabled=False,
        tree_cache=_tree_cache(_entries={}),
        waiting_queue=[],
        enable_hicache_storage=False,
        ipc_channels=types.SimpleNamespace(
            send_to_tokenizer=types.SimpleNamespace(
                send_output=lambda *args: scheduler_outputs.append(args)
            )
        ),
    )
    scheduler._set_or_validate_priority = lambda queued_req: (
        Scheduler._set_or_validate_priority(scheduler, queued_req)
    )
    scheduler._pic_enqueue_request = types.MethodType(
        Scheduler._pic_enqueue_request, scheduler
    )

    Scheduler._add_request_to_queue(scheduler, req)

    assert scheduler.waiting_queue == []
    assert queued == []
    assert len(scheduler_outputs) == 1
    assert scheduler_outputs[0][0].finished_reason == req.to_finish.to_json()
    assert traced == [{"abort_info": req.to_finish.to_json()}]
    assert len(scheduler._pic_out_queue) == 1
    terminal = scheduler._pic_out_queue[0]
    assert terminal.target_instance_id == 100
    assert terminal.handles[0]["terminal_error"] == "invalid scatter input"
    assert terminal.handles[0]["home_tp_rank"] == 0


def test_priority_reject_sends_scatter_terminal(monkeypatch, scheduler_rank):
    from sglang.srt.managers.scheduler import Scheduler

    traced = []
    req = types.SimpleNamespace(
        rid="priority-scatter",
        priority=1,
        pic_scatter_meta={
            "scatter_room": 9,
            "seg_index": 4,
            "combine_instance_id": 101,
        },
        time_stats=types.SimpleNamespace(
            trace_ctx=types.SimpleNamespace(
                abort=lambda **kwargs: traced.append(kwargs)
            )
        ),
    )
    scheduler_outputs = []
    scheduler = _SchedulerStub(
        server_args=types.SimpleNamespace(pic_scatter_timeout_s=30.0),
        enable_priority_scheduling=False,
        abort_on_priority_when_disabled=True,
        ipc_channels=types.SimpleNamespace(
            send_to_tokenizer=types.SimpleNamespace(
                send_output=lambda *args: scheduler_outputs.append(args)
            )
        ),
    )

    _abort_runtime(monkeypatch, scheduler, req)
    assert Scheduler._set_or_validate_priority(scheduler, req) is False

    assert len(scheduler_outputs) == 1
    assert len(traced) == 1
    assert len(scheduler._pic_out_queue) == 1
    terminal = scheduler._pic_out_queue[0]
    assert terminal.target_instance_id == 101
    assert terminal.handles[0]["terminal_error"].startswith(
        "Using priority is disabled"
    )
    assert terminal.handles[0]["home_tp_rank"] == 0


def test_priority_reject_terminalizes_empty_combine_before_gate_derivation(monkeypatch):
    from sglang.srt.managers.scheduler import Scheduler

    req = types.SimpleNamespace(
        rid="priority-combine",
        priority=1,
        pic_combine=[],
        pic_load_meta={"reservation_id": 13},
        time_stats=types.SimpleNamespace(
            trace_ctx=types.SimpleNamespace(abort=lambda **_kwargs: None)
        ),
    )
    scheduler = _SchedulerStub(
        enable_priority_scheduling=False,
        abort_on_priority_when_disabled=True,
        _pic_out_queue=[],
        ipc_channels=types.SimpleNamespace(
            send_to_tokenizer=types.SimpleNamespace(send_output=lambda *_args: None)
        ),
    )

    _abort_runtime(monkeypatch, scheduler, req)
    assert Scheduler._set_or_validate_priority(scheduler, req) is False

    assert [item.pic_load_meta for item in scheduler._pic_out_queue] == [
        req.pic_load_meta
    ]


def test_scatter_pre_forward_abort_emits_load_done_once_before_dma(monkeypatch):
    req = types.SimpleNamespace(
        rid="scatter-abort",
        pic_load_meta={"reservation_id": 13},
        pic_scatter_meta={
            "scatter_room": 9,
            "seg_index": 4,
            "combine_instance_id": 101,
        },
    )
    scheduler = types.SimpleNamespace(_pic_out_queue=[])
    terminals = []
    monkeypatch.setattr(
        sx,
        "_terminal_without_dma",
        lambda *_args: terminals.append(len(scheduler._pic_out_queue)),
    )

    assert sx.terminalize_pic_scatter_before_dma(scheduler, req, "invalid")
    assert not sx.terminalize_pic_scatter_before_dma(scheduler, req, "duplicate")

    assert terminals == [1]
    assert [item.pic_load_meta for item in scheduler._pic_out_queue] == [
        req.pic_load_meta
    ]


def test_normal_scatter_records_wait_time_then_timeout_terminalizes_once(monkeypatch, scheduler_rank):
    from sglang.srt.managers import scheduler as scheduler_module
    from sglang.srt.managers.scheduler import Scheduler

    class HashableReq(types.SimpleNamespace):
        __hash__ = object.__hash__

    events = []

    class WaitingQueue(list):
        def append(self, req):
            events.append("append")
            super().append(req)

    wait_stats = types.SimpleNamespace(wait_queue_entry_time=0.0)

    def set_wait_queue_entry_time():
        events.append("timestamp")
        wait_stats.wait_queue_entry_time = 1.0

    wait_stats.set_wait_queue_entry_time = set_wait_queue_entry_time
    req = HashableReq(
        rid="waiting-scatter",
        priority=None,
        to_finish=None,
        finished_reason=None,
        pic_scatter_single_seg=True,
        pic_scatter_meta={
            "scatter_room": 8,
            "seg_index": 3,
            "combine_instance_id": 100,
        },
        origin_input_ids=[1],
        time_stats=wait_stats,
        is_pic_combine=False,
    )
    scheduler_outputs = []
    scheduler = _SchedulerStub(
        disaggregation_mode=None,
        server_args=types.SimpleNamespace(pic_scatter_timeout_s=30.0),
        enable_priority_scheduling=False,
        abort_on_priority_when_disabled=False,
        tree_cache=_tree_cache(_entries={}),
        waiting_queue=WaitingQueue(),
        enable_hicache_storage=False,
        ipc_channels=types.SimpleNamespace(
            send_to_tokenizer=types.SimpleNamespace(
                send_output=lambda *args: scheduler_outputs.append(args)
            )
        ),
    )
    scheduler._set_or_validate_priority = lambda queued_req: (
        Scheduler._set_or_validate_priority(scheduler, queued_req)
    )
    scheduler._pic_enqueue_request = types.MethodType(
        Scheduler._pic_enqueue_request, scheduler
    )
    # New in dfcff1095 (retain backed caches and coalesce scatter computation):
    # _add_request_to_queue now checks _pic_scatter_hit(req) before queueing a
    # scatter single-seg request. This test's req has no cached segment (it's
    # exercising the wait-then-timeout path, not a hit), so False preserves the
    # original test intent.
    scheduler._pic_scatter_hit = lambda req, *, agree_tp=False: False
    monkeypatch.setattr(
        scheduler_module.envs.SGLANG_REQ_WAITING_TIMEOUT,
        "get",
        lambda: 1.0,
    )

    Scheduler._add_request_to_queue(scheduler, req)
    assert events == ["timestamp", "append"]
    assert scheduler.waiting_queue == [req]

    _abort_runtime(monkeypatch, scheduler, req)
    scheduler.grammar_manager = types.SimpleNamespace(abort_requests=lambda _req: None)
    scheduler.chunked_req = None
    from sglang.srt.disaggregation.utils import DisaggregationMode
    scheduler.disaggregation_mode = DisaggregationMode.NULL
    monkeypatch.setattr(scheduler_module.envs.SGLANG_REQ_RUNNING_TIMEOUT, "get", lambda: 0)
    for _ in range(2):
        for abort in Scheduler._poll_timeout_aborts(scheduler):
            Scheduler.abort_request(scheduler, abort)

    assert scheduler.waiting_queue == []
    assert len(scheduler_outputs) == 1
    assert len(scheduler._pic_out_queue) == 1
    terminal = scheduler._pic_out_queue[0]
    assert terminal.target_instance_id == 100
    assert terminal.handles[0]["terminal_error"] == (
        "Request waiting timeout reached."
    )
    assert terminal.handles[0]["home_tp_rank"] == 0


@pytest.mark.parametrize("remote_failure", [False, True])
def test_transactional_prealloc_dispatches_no_partial_handles(monkeypatch, remote_failure):
    import torch.distributed as dist
    from sglang.srt.disaggregation.utils import DisaggregationMode

    monkeypatch.setattr(sx, "get_parallel", lambda: types.SimpleNamespace(attn_tp_rank=0))
    scheduler = types.SimpleNamespace(
        server_args=types.SimpleNamespace(pic_scatter_timeout_s=30.0),
        tree_cache=_tree_cache(_entries={}),
        token_to_kv_pool_allocator=types.SimpleNamespace(),
        req_to_token_pool=types.SimpleNamespace(),
        _pic_out_queue=[],
        disaggregation_mode=DisaggregationMode.PREFILL,
        attn_tp_cpu_group="tp",
    )
    monkeypatch.setattr(sx, "_attn_tp_gt1", lambda _: remote_failure)
    monkeypatch.setattr(dist, "all_reduce", lambda tensor, **_: tensor.fill_(1))
    req = types.SimpleNamespace(
        pic_load_meta={"reservation_id": 13},
        pic_combine=[
            {
                "room": 1,
                "seg_index": 0,
                "worker_instance_id": 8,
                "combine_instance_id": 9,
                "is_local": False,
            },
            {
                "room": 2,
                "seg_index": 1,
                "worker_instance_id": 8,
                "combine_instance_id": 9,
                "is_local": False,
            },
        ],
        pic_segments=[(0, 2), (2, 4), (4, 5)], pic_segment_cacheable=[True, True, False],
        origin_input_ids=[1, 2, 3, 4, 5],
    )
    allocated = []
    dropped = []
    dispatched = []

    def alloc(_scheduler, room, seg_index, *_args, **_kwargs):
        if seg_index == 1 and not remote_failure:
            raise RuntimeError("pool exhausted")
        key = (room, seg_index)
        info = {"combine_hold_hashes": req._pic_combine_hold_hashes}
        scheduler.__dict__.setdefault("_pic_scatter_pending", {})[key] = info
        allocated.append(key)
        return {"room": room, "seg_index": seg_index}

    def drop(_scheduler, key, _info):
        dropped.append(key)
        scheduler._pic_scatter_pending.pop(key)

    monkeypatch.setattr(sx, "_get_manager", lambda _scheduler: types.SimpleNamespace(
        agent=types.SimpleNamespace(get_agent_metadata=lambda: b"meta"),
        kv_args=types.SimpleNamespace(gpu_id=0, kv_data_ptrs=[], kv_item_lens=[],
            num_draft_entries=0, state_types=[]),
    ))
    monkeypatch.setattr(sx, "_alloc_dst", alloc)
    monkeypatch.setattr(sx, "_drop_pending_segment", drop, raising=False)
    monkeypatch.setattr(
        sx,
        "_dispatch_envelope",
        lambda *_args: dispatched.append(_args),
    )
    monkeypatch.setattr(
        scheduler.token_to_kv_pool_allocator,
        "get_kvcache",
        lambda: types.SimpleNamespace(
            get_contiguous_buf_infos=lambda: ([], 0, []),
            get_state_buf_infos=lambda: ([], 0, []),
        ),
        raising=False,
    )

    sx.prealloc_and_push_handles(scheduler, req)

    expected = [(1, 0), (2, 1)] if remote_failure else [(1, 0)]
    assert allocated == expected
    assert dropped == expected
    assert len(dispatched) == 1
    assert dispatched[0][1] == 8
    assert [h["seg_index"] for h in dispatched[0][2]] == [0, 1]
    assert all(h["skip_transfer"] and "dst_kv_indices" not in h for h in dispatched[0][2])
    assert req.pic_combine == []
    assert scheduler._pic_scatter_pending == {}
    assert scheduler._pic_out_queue == []


def test_batch_result_pic_callbacks_use_scheduler(monkeypatch):
    from sglang.srt.managers.scheduler_components.batch_result_processor import (
        SchedulerBatchResultProcessor,
    )

    calls = []
    scheduler = types.SimpleNamespace(_pic_out_queue=[])
    pic = types.SimpleNamespace(
        release_req_segment_locks=lambda req: calls.append(("unlock", req))
    )
    processor = object.__new__(SchedulerBatchResultProcessor)
    object.__setattr__(
        processor, "metrics_reporter", types.SimpleNamespace(scheduler=scheduler)
    )
    object.__setattr__(processor, "tree_cache", types.SimpleNamespace(pic=pic))
    req = types.SimpleNamespace(
        pic_scatter_meta={"scatter_room": 7, "seg_index": 0},
        pic_load_meta={"reservation_id": 13},
        inflight_middle_chunks=2,
        _pic_compute_done_deferred=True,
    )
    monkeypatch.setattr(
        sx, "maybe_push_after_prefill",
        lambda got_req, owner: calls.append(("push", got_req, owner)),
    )

    processor._pic_process_prefill_result(req)
    assert calls == [("push", req, scheduler), ("unlock", req)]
    processor._pic_chunked_compute_done(req)
    assert scheduler._pic_out_queue == []
    req.inflight_middle_chunks = 0
    processor._pic_chunked_compute_done(req)
    processor._pic_chunked_compute_done(req)
    assert len(scheduler._pic_out_queue) == 1
    assert scheduler._pic_out_queue[0].pic_load_meta == req.pic_load_meta


@pytest.mark.parametrize("home_tp_rank", [0, 1])
def test_remote_prealloc_tags_handles_from_native_parallel_context(monkeypatch, home_tp_rank):
    from sglang.srt.runtime_context import get_parallel

    scheduler = types.SimpleNamespace(
        server_args=types.SimpleNamespace(pic_scatter_timeout_s=30.0),
        tree_cache=_tree_cache(_entries={}),
        token_to_kv_pool_allocator=types.SimpleNamespace(
            get_kvcache=lambda: types.SimpleNamespace(
                get_contiguous_buf_infos=lambda: ([0x1000], [64], [8])
            )
        ),
        _pic_skip_transfer=False,
    )
    req = types.SimpleNamespace(
        pic_combine=[dict(
            room=42, seg_index=0, worker_instance_id=8,
            combine_instance_id=9, is_local=False,
        )],
        pic_segments=[(0, 2), (2, 3)], pic_segment_cacheable=[True, False],
        origin_input_ids=[1, 2, 3],
    )
    monkeypatch.setattr(sx, "_get_manager", lambda _: types.SimpleNamespace(
        agent=types.SimpleNamespace(get_agent_metadata=lambda: b"metadata"),
        kv_args=types.SimpleNamespace(gpu_id=home_tp_rank, kv_data_ptrs=[0x1000],
            kv_item_lens=[8], num_draft_entries=0, state_types=[]),
    ))
    monkeypatch.setattr(
        sx, "_alloc_dst", lambda _scheduler, room, seg_index, *_args: dict(
            room=room, seg_index=seg_index
        )
    )

    assert not hasattr(scheduler, "ps")
    with get_parallel().override(attn_tp_rank=home_tp_rank, attn_tp_size=2):
        sx.prealloc_and_push_handles(scheduler, req)

    (envelope,) = scheduler._pic_out_queue
    assert envelope.target_instance_id == 8
    assert envelope.handles == [dict(room=42, seg_index=0, home_tp_rank=home_tp_rank)]


@pytest.mark.parametrize("expected",[None,"wrong"])
@pytest.mark.parametrize("skip_transfer", [False, True])
def test_transfer_rejects_missing_or_incompatible_recipe_before_dma(monkeypatch,expected,skip_transfer):
    scheduler,entry = object(),_Entry()
    terminal = []
    monkeypatch.setattr(sx,"_terminal_without_dma",lambda *args:terminal.append(args))
    monkeypatch.setattr(sx,"_fire_write",lambda *args:pytest.fail("incompatible KV cannot be transferred"))
    sx._start_write(scheduler,types.SimpleNamespace(segment_cache_key=expected,skip_transfer=skip_transfer),entry,7,2,b"seg",99)
    assert entry.lock_ref == 0
    assert len(terminal) == 1 and terminal[0][:4] == (scheduler,7,2,99)


def test_home_takeover_preserves_submitted_segment_and_fuses_queued(monkeypatch):
    """Remote completion transfers queued work, never submitted KV ownership."""
    queued = types.SimpleNamespace(
        pic_scatter_meta={"scatter_room": 10, "seg_index": 0, "is_local": True, "seg_token_hash":123},
        pic_scatter_single_seg=True,
        kv=types.SimpleNamespace(req_pool_idx=None, mamba_pool_idx=None),
        finished_reason=None,
    )
    active = types.SimpleNamespace(
        pic_scatter_meta={"scatter_room": 11, "seg_index": 1, "is_local": True},
        finished_reason=None,
    )
    items = [dict(room=10, seg_index=0, is_local=True),
             dict(room=11, seg_index=1, is_local=True),
             dict(room=12, seg_index=2, is_local=False)]
    req = types.SimpleNamespace(pic_segments=[(0,3),(3,6),(6,9)],pic_combine=items, _pic_combine_seg_hashes={0:b"q",1:b"a",2:b"r"})
    scheduler = types.SimpleNamespace(
        tree_cache=types.SimpleNamespace(_entries={b"r":_Entry()}),
        waiting_queue=[queued],
        result_queue=[(types.SimpleNamespace(reqs=[active]), None)],
        _pic_scatter_fresh=lambda source: source is queued,
        _pic_local_hold_claims={(10,0):dict(held=False), (11,1):dict(held=False)},
    )
    retired=[]
    monkeypatch.setattr(sx, "_finish_taken_home_scatter", lambda s,r,owner:retired.append(r))
    monkeypatch.setattr(sx, "_attn_tp_gt1", lambda s:False)
    sx.take_over_home_cold(scheduler, {"req":req, "hashes":[b"q",b"a",b"r"]})
    assert scheduler.waiting_queue == []
    assert retired == [queued]
    assert req._pic_home_taken_segments == {0}
    assert not getattr(req, "_pic_recompute_segments", ())
    assert req._pic_home_native_dependencies == {(11,1):active}
    assert req.pic_combine == items[1:]
    assert sx.combine_ready(scheduler,req,sx.combine_gate_hashes(req))
    assert not getattr(active,"_pic_home_retired",False)


def test_home_takeover_waits_for_remote_writes(monkeypatch):
    req=types.SimpleNamespace(pic_combine=[dict(room=1,seg_index=0,is_local=True),dict(room=2,seg_index=1,is_local=False)],
        _pic_combine_seg_hashes={0:b"local",1:b"remote"})
    scheduler=types.SimpleNamespace(tree_cache=types.SimpleNamespace(_entries={}),waiting_queue=[],result_queue=[])
    monkeypatch.setattr(sx,"_attn_tp_gt1",lambda s:False)
    sx.take_over_home_cold(scheduler,{"req":req,"hashes":[b"local",b"remote"]})
    assert len(req.pic_combine)==2
    assert not hasattr(req,"_pic_recompute_segments")


@pytest.mark.parametrize("owned", [False, True])
def test_home_takeover_matches_prepared_queue_ownership(monkeypatch, owned):
    source = types.SimpleNamespace(
        pic_scatter_single_seg=True,
        pic_scatter_meta={"scatter_room":10,"seg_index":0,"is_local":True,"seg_token_hash":123},
        kv=types.SimpleNamespace(req_pool_idx=None,mamba_pool_idx=None),
        full_untruncated_fill_ids=[1,2,3], last_node=object(),
        pic_segment_entries={b"borrowed":object()},
        lock=object() if owned else None,
    )
    req=types.SimpleNamespace(pic_segments=[(0,3)],pic_combine=[dict(room=10,seg_index=0,is_local=True)],
        _pic_combine_seg_hashes={0:b"cold"})
    scheduler=types.SimpleNamespace(tree_cache=types.SimpleNamespace(_entries={}),
        waiting_queue=[source],result_queue=[])
    monkeypatch.setattr(sx,"_attn_tp_gt1",lambda s:False)
    retired=[]
    monkeypatch.setattr(sx,"_finish_taken_home_scatter",lambda s,r,owner:retired.append(r))
    sx.take_over_home_cold(scheduler,{"req":req})
    assert retired == ([] if owned else [source])
    assert scheduler.waiting_queue == ([source] if owned else [])
    assert bool(req.pic_combine) == owned


def test_home_takeover_keeps_unknown_late_source_gate(monkeypatch):
    req=types.SimpleNamespace(pic_segments=[(0,3)],pic_combine=[dict(room=10,seg_index=0,is_local=True)],
        _pic_combine_seg_hashes={0:b"cold"})
    scheduler=types.SimpleNamespace(tree_cache=types.SimpleNamespace(_entries={}),
        waiting_queue=[],result_queue=[])
    monkeypatch.setattr(sx,"_attn_tp_gt1",lambda s:False)
    sx.take_over_home_cold(scheduler,{"req":req})
    assert len(req.pic_combine)==1
    assert not hasattr(req,"_pic_recompute_segments")


@pytest.mark.parametrize("owner_done", [False, True])
@pytest.mark.parametrize("abort_owner", [False, True])
def test_home_takeover_fences_unknown_rpc_and_closes_after_owner(monkeypatch, owner_done, abort_owner):
    monkeypatch.setattr(sx.time, "time", lambda: 100)
    item = dict(room=10, seg_index=0, is_local=True,
                seg_token_hash=123, home_takeover_issued_unix_ms=99000)
    owner = types.SimpleNamespace(pic_segments=[(0,3)], pic_combine=[item],
        _pic_combine_seg_hashes={0:b"cold"}, _pic_combine_hold_hashes=[])
    events, streamed = [], []
    scheduler = types.SimpleNamespace(
        server_args=types.SimpleNamespace(pic_scatter_timeout_s=30),
        tree_cache=types.SimpleNamespace(_entries={}, finish=lambda *args: events.append("finish")),
        waiting_queue=[], result_queue=[],
        output_streamer=types.SimpleNamespace(stream_output=lambda *args: streamed.append(args)))
    sx.take_over_home_cold(scheduler, {"req":owner})
    assert owner.pic_combine == []
    assert owner._pic_home_fused_spans == {(0,3):123}
    assert scheduler._pic_home_takeover_fences[(10,0)]["owner"] is owner
    finish_owner = sx.terminalize_pic_combine if abort_owner else sx.finish_home_takeovers
    if owner_done:
        finish_owner(scheduler, owner)
    source = types.SimpleNamespace(pic_scatter_meta={**item, "scatter_room":10},
        cache_request_handle=None, return_logprob=False,
        pic_load_meta={"reservation_id":7})
    assert sx.take_over_late_home_scatter(scheduler, source)
    assert sx.take_over_late_home_scatter(scheduler, source)
    assert events == ["finish"] and len(streamed) == 1
    assert len(scheduler.__dict__.get("_pic_out_queue", [])) == int(owner_done)
    finish_owner(scheduler, owner)
    finish_owner(scheduler, owner)
    assert len(scheduler._pic_out_queue) == 1
    assert scheduler._pic_home_takeover_fences[(10,0)]["owner"] is None


@pytest.mark.parametrize("fence_retained", [False, True])
def test_home_takeover_expiry_survives_fence_gc(monkeypatch, fence_retained):
    monkeypatch.setattr(sx.time, "time", lambda: 100)
    monkeypatch.setattr(sx.time, "monotonic", lambda: 500)
    monkeypatch.setattr(sx, "_attn_tp_gt1", lambda _: False)
    scheduler = types.SimpleNamespace(
        server_args=types.SimpleNamespace(pic_scatter_timeout_s=30),
        _pic_home_takeover_fences={(10,0):dict(owner=None,deadline=99000)},
        _pic_scatter_next_gc=501 if fence_retained else 0,
        tree_cache=types.SimpleNamespace(finish=lambda *args:None),
        output_streamer=types.SimpleNamespace(stream_output=lambda *args:None))
    sx._expire_scatter_state(scheduler)
    assert bool(scheduler._pic_home_takeover_fences) == fence_retained
    source = types.SimpleNamespace(pic_scatter_meta=dict(is_local=True,
        scatter_room=10, seg_index=0, combine_instance_id=5,
        home_takeover_issued_unix_ms=60000), cache_request_handle=None,
        return_logprob=False, pic_load_meta={"reservation_id":7})
    terminal = []
    monkeypatch.setattr(sx, "_terminal_without_dma", lambda *args:terminal.append(args))
    assert sx.take_over_late_home_scatter(scheduler, source)
    assert sx.take_over_late_home_scatter(scheduler, source)
    assert len(terminal) == len(scheduler._pic_out_queue) == 1


def test_home_takeover_ingress_preserves_legacy_requests():
    source = types.SimpleNamespace(pic_scatter_meta=dict(is_local=True,
        home_takeover_issued_unix_ms=None))
    assert not sx.take_over_late_home_scatter(types.SimpleNamespace(), source)


def test_home_takeover_fence_is_exact_and_keeps_live_owner_past_gc(monkeypatch):
    monkeypatch.setattr(sx.time, "time", lambda: 100)
    monkeypatch.setattr(sx.time, "monotonic", lambda: 500)
    monkeypatch.setattr(sx, "_attn_tp_gt1", lambda _: False)
    owner = object()
    scheduler = types.SimpleNamespace(
        server_args=types.SimpleNamespace(pic_scatter_timeout_s=30),
        _pic_home_takeover_fences={(10,0):dict(owner=owner,deadline=99000)})
    sx._expire_scatter_state(scheduler)
    assert scheduler._pic_home_takeover_fences[(10,0)]["owner"] is owner
    for room, seg in [(11,0), (10,1)]:
        source = types.SimpleNamespace(pic_scatter_meta=dict(is_local=True,
            scatter_room=room, seg_index=seg, home_takeover_issued_unix_ms=99000))
        assert not sx.take_over_late_home_scatter(scheduler, source)


def test_home_takeover_time_vote_includes_tp_and_cp(monkeypatch):
    import torch.distributed as dist

    groups = []
    monkeypatch.setattr(dist, "is_initialized", lambda: True)
    monkeypatch.setattr(dist, "get_world_size", lambda group: 2)
    def reduce(votes, op, group):
        groups.append(group)
        if group == "cp":
            votes[0] = 1
    monkeypatch.setattr(dist, "all_reduce", reduce)
    scheduler = types.SimpleNamespace(attn_tp_cpu_group="tp", attn_cp_cpu_group="cp")
    assert sx._home_takeover_max(scheduler, [0]) == [1]
    assert groups == ["tp", "cp"]


def test_home_takeover_agrees_when_sibling_rank_rpc_is_already_queued(monkeypatch):
    owner = types.SimpleNamespace(pic_segments=[(0,3)],
        pic_combine=[dict(room=10, seg_index=0, is_local=True,
            seg_token_hash=123, home_takeover_issued_unix_ms=99000)],
        _pic_combine_seg_hashes={0:b"cold"})
    scheduler = types.SimpleNamespace(
        server_args=types.SimpleNamespace(pic_scatter_timeout_s=30),
        tree_cache=types.SimpleNamespace(_entries={}), waiting_queue=[], result_queue=[])
    # The sibling already has a resource-free queued source (state 1).
    monkeypatch.setattr(sx, "_home_takeover_max", lambda _s, values:
        [values[0], max(values[1], 1), max(values[2], -1)])
    sx.take_over_home_cold(scheduler, {"req":owner})
    assert owner.pic_combine == []
    assert scheduler._pic_home_takeover_fences[(10,0)]["owner"] is owner


def test_home_takeover_cache_hold_release_keeps_reservation_owned():
    source = types.SimpleNamespace(pic_load_meta={"reservation_id":7})
    owner = types.SimpleNamespace(pic_combine=[], _pic_combine_hold_hashes=[],
        _pic_home_taken_sources=[source], _pic_home_takeover_keys=[(10,0)])
    scheduler = types.SimpleNamespace(tree_cache=types.SimpleNamespace(_entries={}),
        _pic_home_takeover_fences={(10,0):dict(owner=owner,deadline=100000)})
    sx.release_combine_holds(scheduler, owner)
    assert not getattr(owner, "_pic_home_takeover_done", False)
    assert scheduler._pic_home_takeover_fences[(10,0)]["owner"] is owner
    assert not scheduler.__dict__.get("_pic_out_queue")




def test_release_cache_holds_keeps_transferred_work_until_owner_finishes():
    source=types.SimpleNamespace(pic_load_meta={"reservation_id":7})
    req=types.SimpleNamespace(pic_combine=[],_pic_combine_hold_hashes=[],
        _pic_home_taken_sources=[source])
    scheduler=types.SimpleNamespace(tree_cache=types.SimpleNamespace(_entries={}))
    sx.release_combine_holds(scheduler,req)
    sx.release_combine_holds(scheduler,req)
    assert not getattr(req,"_pic_home_takeover_done",False)
    assert not getattr(source,"_pic_compute_done_emitted",False)
    sx.finish_home_takeovers(scheduler,req)
    sx.finish_home_takeovers(scheduler,req)
    assert req._pic_home_takeover_done
    assert len(scheduler._pic_out_queue)==1


@pytest.mark.parametrize("dma_active",[False,True])
def test_native_abort_owner_closes_transferred_work_only_after_safe_result(dma_active):
    class Native:
        def _retire_aborted_prefill_result(self,req):
            return not dma_active
    class Scheduler(NebulaSchedulerMixin,Native):
        pass
    scheduler=Scheduler()
    scheduler.tree_cache=types.SimpleNamespace(_entries={})
    source=types.SimpleNamespace(pic_load_meta={"reservation_id":7})
    owner=types.SimpleNamespace(is_pic_combine=True,pic_combine=[],
        _pic_home_taken_sources=[source],_pic_combine_hold_hashes=[],
        kv=types.SimpleNamespace(holds_kv=False,holds_mamba=False),
        disagg_kv_sender=types.SimpleNamespace(is_transfer_active=lambda:dma_active),
        metadata_buffer_index=-1)
    scheduler._retire_aborted_prefill_result(owner)
    scheduler._retire_aborted_prefill_result(owner)
    assert getattr(owner,"_pic_home_takeover_done",False) == (not dma_active)
    assert len(scheduler.__dict__.get("_pic_out_queue",[])) == int(not dma_active)


@pytest.mark.parametrize("late_before_owner", [False, True])
@pytest.mark.parametrize("abort_owner", [False, True])
def test_home_takeover_closes_unknown_wire_reservation_at_owner_finish(monkeypatch, late_before_owner, abort_owner):
    monkeypatch.setattr(sx.time, "time", lambda: 100)
    load_meta = dict(router_connection_id=1, generation=2, reservation_id=7, closed_frontier=0)
    item = dict(room=10, seg_index=0, is_local=True, seg_token_hash=123,
        home_takeover_issued_unix_ms=99000, source_load_meta=load_meta)
    owner = types.SimpleNamespace(pic_segments=[(0,3)], pic_combine=[item],
        _pic_combine_seg_hashes={0:b"cold"}, _pic_combine_hold_hashes=[])
    scheduler = types.SimpleNamespace(
        server_args=types.SimpleNamespace(pic_scatter_timeout_s=30),
        tree_cache=types.SimpleNamespace(_entries={}, finish=lambda *args:None),
        waiting_queue=[], result_queue=[],
        output_streamer=types.SimpleNamespace(stream_output=lambda *args:None))
    sx.take_over_home_cold(scheduler, {"req":owner})
    source = types.SimpleNamespace(pic_scatter_meta={**item, "scatter_room":10},
        cache_request_handle=None, return_logprob=False, pic_load_meta=load_meta)
    if late_before_owner:
        assert sx.take_over_late_home_scatter(scheduler, source)
    assert scheduler.__dict__.get("_pic_out_queue", []) == []
    finish = sx.terminalize_pic_combine if abort_owner else sx.finish_home_takeovers
    finish(scheduler, owner)
    assert len(scheduler._pic_out_queue) == 1
    assert scheduler._pic_out_queue[0].pic_load_meta == {**load_meta, "home_takeover_source":True}
    assert sx.take_over_late_home_scatter(scheduler, source)
    finish(scheduler, owner)
    assert len(scheduler._pic_out_queue) == 1


def test_home_takeover_wire_meta_does_not_close_active_native_source(monkeypatch):
    load_meta = dict(router_connection_id=1, generation=2, reservation_id=7, closed_frontier=0)
    item = dict(room=10, seg_index=0, is_local=True, seg_token_hash=123,
        home_takeover_issued_unix_ms=99000, source_load_meta=load_meta)
    source = types.SimpleNamespace(pic_scatter_meta={**item,"scatter_room":10}, pic_load_meta=load_meta)
    owner = types.SimpleNamespace(pic_segments=[(0,3)], pic_combine=[item], _pic_combine_seg_hashes={0:b"cold"})
    scheduler = types.SimpleNamespace(tree_cache=types.SimpleNamespace(_entries={}), waiting_queue=[],
        result_queue=[(types.SimpleNamespace(reqs=[source]),None)])
    sx.take_over_home_cold(scheduler, {"req":owner})
    assert owner._pic_home_native_dependencies == {(10,0):source}
    sx.finish_home_takeovers(scheduler, owner)
    assert not scheduler.__dict__.get("_pic_home_takeover_fences")
    assert not scheduler.__dict__.get("_pic_out_queue")
    assert not getattr(source, "_pic_compute_done_emitted", False)


def test_pc_covered_remote_uses_skip_protocol_without_changing_fixed_leg(monkeypatch, scheduler_rank):
    scheduler = types.SimpleNamespace(
        server_args=types.SimpleNamespace(pic_scatter_timeout_s=30.0),
        tree_cache=_tree_cache(_entries={}), _pic_skip_transfer=True)
    item = dict(room=42,seg_index=0,worker_instance_id=8,combine_instance_id=9,is_local=False)
    req = types.SimpleNamespace(pic_combine=[item],pic_segments=[(0,2),(2,3)],
        pic_segment_cacheable=[True,False],origin_input_ids=[1,2,3],
        _pic_early_pc_keys={(42,0)})
    monkeypatch.setattr(sx,'_alloc_dst',lambda *args:pytest.fail('PC-covered leg allocated DMA target'))
    monkeypatch.setattr(sx,'_get_manager',lambda *args:pytest.fail('PC-covered leg requested NIXL buffers'))
    sx.prealloc_and_push_handles(scheduler,req)
    assert req.pic_combine == [item]
    (envelope,) = scheduler._pic_out_queue
    assert envelope.target_instance_id == 8
    assert envelope.handles[0]['skip_transfer']
    assert envelope.handles[0]['segment_cache_key'] == scheduler.tree_cache.segment_key(req,(0,2)).hex()
    assert sx.combine_gate_hashes(req) == []
    assert sx.combine_ready(scheduler,req,[])
    sx.release_combine_holds(scheduler,req)
    assert req._pic_early_pc_keys == {(42,0)}
