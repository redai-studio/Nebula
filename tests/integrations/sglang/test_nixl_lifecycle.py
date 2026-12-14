"""Submitted DMA ownership on the native v0.5.22 NIXL lifecycle."""

import threading
from collections import defaultdict
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import numpy as np
import pytest

from sglang.srt.disaggregation.base.conn import KVPoll
from sglang.srt.disaggregation.nixl.conn import GUARD, NixlKVSender
from nebula.integrations.sglang.transfer.nixl import NebulaNixlKVManager
from sglang.srt.disaggregation.utils import DisaggregationMode


def _manager(manager_class=NebulaNixlKVManager):
    manager = object.__new__(manager_class)
    manager.kv_args = SimpleNamespace(engine_rank=0)
    manager._worker_handles = threading.local()
    manager.request_status = {}
    manager.transfer_infos = {}
    manager.req_to_decode_prefix_len = {}
    manager.aborted_rooms = {}
    manager._staging_outstanding = defaultdict(int)
    manager._deferred_ack_targets = {}
    manager._deferred_ack_poisoned_rooms = set()
    manager.deferred_bootstrap = None
    manager.enable_deferred_decode_kv_release = False
    manager.disaggregation_mode = DisaggregationMode.PREFILL
    return manager


@pytest.mark.parametrize(("mla", "src_mem", "dst_mem", "empty"), [
    (False, "VRAM", "VRAM", False),
    (True, "DRAM", "VRAM", False),
    (False, "VRAM", "DRAM", False),
    (True, "VRAM", "VRAM", True),
])
def test_generic_kv_write_descriptors(mla, src_mem, dst_mem, empty):
    manager = _manager()
    # Odd low bits above 2**63 expose accidental conversion through float64.
    src, dst = 0xFFFF81AB54E01007, 0xFFFF91AB54E0100B
    manager.kv_args = SimpleNamespace(
        engine_rank=0, gpu_id=2, prefill_start_layer=0,
        kv_data_ptrs=[src, src + 4096],
    )
    manager.is_mla_backend = mla
    manager.pp_size = 1
    manager.prep_handles = {}
    manager._worker_handles.value = []
    source_descs, target_descs, handle = object(), object(), object()
    manager.agent = MagicMock()
    manager.agent.get_xfer_descs.side_effect = [source_descs, target_descs]
    manager.agent.initialize_xfer.return_value = handle
    source_indices = np.array([] if empty else [1, 2, 7], dtype=np.int32)
    target_indices = np.array([] if empty else [3, 4, 11], dtype=np.int32)

    result = manager._send_kvcache_generic(
        peer_name="peer", src_data_ptrs=manager.kv_args.kv_data_ptrs,
        dst_data_ptrs=[dst, dst + 4096], item_lens=[16, 16],
        prefill_data_indices=source_indices, dst_data_indices=target_indices,
        dst_gpu_id=4, notif="42|0|kv|r0", src_mem_kind=src_mem,
        dst_mem_kind=dst_mem,
    )

    source_device = 0 if src_mem == "DRAM" else 2
    target_device = 0 if dst_mem == "DRAM" else 4
    expected_source = [] if empty else [
        [src + 16, 32, source_device], [src + 112, 16, source_device],
        [src + 4112, 32, source_device], [src + 4208, 16, source_device],
    ]
    expected_target = [] if empty else [
        [dst + 48, 32, target_device], [dst + 176, 16, target_device],
        [dst + 4144, 32, target_device], [dst + 4272, 16, target_device],
    ]
    source_call, target_call = manager.agent.get_xfer_descs.call_args_list
    for call, expected, mem_kind in (
        (source_call, expected_source, src_mem),
        (target_call, expected_target, dst_mem),
    ):
        actual, actual_kind = call.args
        assert actual_kind == mem_kind and actual.dtype == np.uint64
        np.testing.assert_array_equal(
            actual, np.array(expected, dtype=np.uint64).reshape(-1, 3),
        )
    assert manager.agent.initialize_xfer.call_args.args == (
        "WRITE", source_descs, target_descs, "peer", b"42|0|kv|r0",
    )
    assert result is handle
    assert manager.agent.transfer.call_args.args == (handle,)
    assert manager._worker_handles.value == [handle]


def test_generic_kv_write_preserves_prepared_path():
    manager = _manager()
    pointers = [0xFFFF81AB54E01007, 0xFFFF81AB54E02007]
    manager.kv_args = SimpleNamespace(engine_rank=0, gpu_id=2, kv_data_ptrs=pointers)
    manager.prep_handles = {"": "source-prepared", "peer": "target-prepared"}
    manager.decode_kv_args_table = {"peer": SimpleNamespace(dst_num_slots=32)}
    manager._num_slots_src = 16
    manager._worker_handles.value = []
    handle = object()
    manager.agent = MagicMock()
    manager.agent.make_prepped_xfer.return_value = handle

    result = manager._send_kvcache_generic(
        peer_name="peer", src_data_ptrs=pointers,
        dst_data_ptrs=[0xFFFF91AB54E0100B, 0xFFFF91AB54E0200B],
        item_lens=[16, 32], prefill_data_indices=np.array([1, 2, 7], dtype=np.int32),
        dst_data_indices=np.array([3, 4, 11], dtype=np.int32),
        dst_gpu_id=4, notif="42_kv_0",
    )

    op, source, source_indices, target, target_indices, notif = (
        manager.agent.make_prepped_xfer.call_args.args
    )
    assert (op, source, target, notif) == (
        "WRITE", "source-prepared", "target-prepared", b"42_kv_0",
    )
    np.testing.assert_array_equal(source_indices, [1, 2, 7, 17, 18, 23])
    np.testing.assert_array_equal(target_indices, [3, 4, 11, 35, 36, 43])
    manager.agent.get_xfer_descs.assert_not_called()
    manager.agent.initialize_xfer.assert_not_called()
    assert result is handle
    assert manager.agent.transfer.call_args.args == (handle,)
    assert manager._worker_handles.value == [handle]


def test_post_registers_handle_before_failed_submission():
    manager = _manager()
    handle = object()
    handles = []
    manager._worker_handles.value = handles

    error = RuntimeError("post failed")

    def fail_after_registration(posted):
        assert posted is handle
        assert handles == [handle]
        raise error

    manager.agent = SimpleNamespace(transfer=fail_after_registration)
    with pytest.raises(RuntimeError, match="post failed") as caught:
        manager._post_xfer(handle, "unused")
    assert caught.value is error
    handles.clear()
    manager.agent = SimpleNamespace(transfer=lambda _: "ERR")
    with pytest.raises(RuntimeError, match="returned ERR"):
        manager._post_xfer(handle, "returned ERR")
    assert handles == [handle]


def test_err_handle_does_not_skip_other_active_handle():
    manager = _manager()
    slow_states = iter(["PROC", "DONE"])
    manager.agent = SimpleNamespace(
        check_xfer_state=lambda h: "ERR" if h == "failed" else next(slow_states)
    )
    with patch("sglang.srt.disaggregation.nixl.conn.time.sleep") as sleep:
        assert manager._await_handles(["failed", "slow"], failure_seen=False) == (
            True, True
        )
    sleep.assert_called_once_with(0)


def test_status_query_exception_is_retried_until_done():
    manager = _manager()
    outcomes = iter([RuntimeError("temporary"), "PROC", "DONE"])

    def check(_):
        outcome = next(outcomes)
        if isinstance(outcome, Exception):
            raise outcome
        return outcome

    manager.agent = SimpleNamespace(check_xfer_state=check)
    with patch("sglang.srt.disaggregation.nixl.conn.time.sleep") as sleep:
        assert manager._await_handles(["handle"], failure_seen=True) == (True, True)
    assert sleep.call_count == 2


def test_failed_sender_waits_for_native_dma_count_to_drain():
    manager = _manager()
    manager.request_status[21] = KVPoll.Failed
    manager._staging_outstanding[21] = 1
    sender = object.__new__(NixlKVSender)
    sender.kv_mgr = manager
    sender.bootstrap_room = 21
    sender._send_failed = True
    assert sender.is_transfer_active()
    assert sender.poll() == KVPoll.Transferring
    manager._staging_outstanding[21] = 0
    assert not sender.is_transfer_active()
    assert sender.poll() == KVPoll.Failed


def _run_bootstrap(manager, messages):
    class StopBootstrapLoop(Exception):
        pass

    manager.enable_staging = False
    manager.server_socket = SimpleNamespace(
        recv_multipart=MagicMock(side_effect=[*messages, StopBootstrapLoop])
    )
    manager.resolve_kv_replica_factor = lambda _: None
    with patch("sglang.srt.disaggregation.nixl.conn.threading.Thread") as thread:
        manager._start_bootstrap_thread()
    with pytest.raises(StopBootstrapLoop):
        thread.call_args.kwargs["target"]()


def _guard(room):
    return [
        GUARD, str(room).encode(), b"decode", b"1234", b"peer",
        np.array([1], dtype=np.int32).tobytes(), b"0", b"1", b"", b"",
    ]


def test_abort_tombstone_drops_late_guard():
    manager = _manager()
    _run_bootstrap(manager, [[b"ABORT", b"17"], _guard(17)])
    assert manager.check_status(17) == KVPoll.Failed
    assert 17 not in manager.transfer_infos
    assert 17 not in manager.req_to_decode_prefix_len


@pytest.mark.parametrize(("pending_staging", "status"), [
    (0, KVPoll.Success),
    (1, KVPoll.Failed),
])
def test_late_abort_checks_pending_staging_and_deferred_ack(pending_staging, status):
    manager = _manager()
    manager.request_status[17] = KVPoll.Success
    manager._staging_outstanding[17] = pending_staging
    manager._handle_deferred_abort_ack = MagicMock()
    manager.record_failure = MagicMock()

    assert manager._handle_abort_notification([b"ABORT", b"17"])
    assert manager.check_status(17) == status
    assert manager.is_room_aborted(17) == bool(pending_staging)
    assert manager.record_failure.call_count == pending_staging
    manager._handle_deferred_abort_ack.assert_called_once()


def test_unknown_frame_does_not_stop_bootstrap():
    manager = _manager()
    _run_bootstrap(manager, [[b"UNKNOWN", b"junk"], _guard(18)])
    assert manager.check_status(18) == KVPoll.WaitingForInput
    assert "peer" in manager.transfer_infos[18]


def test_failed_room_cannot_be_revived_after_clear():
    manager = _manager()
    manager.request_status[23] = KVPoll.Bootstrapping
    manager.update_status(23, KVPoll.Failed)
    manager.request_status.pop(23)
    manager.update_status(23, KVPoll.WaitingForInput)
    assert 23 not in manager.request_status
    assert manager.check_status(23) == KVPoll.Failed


def test_cross_rank_failure_keeps_local_dma_source_owned(monkeypatch):
    import inspect
    from sglang.srt.disaggregation import prefill

    sender = SimpleNamespace(is_transfer_active=lambda: True, abort=MagicMock())
    req = SimpleNamespace(pending_bootstrap=False, disagg_kv_sender=sender)
    scheduler = SimpleNamespace(
        disagg_prefill_inflight_queue=[req],
        attn_cp_cpu_group=None,
        attn_tp_cpu_group=None,
        handle_inflight_transfer_failure=MagicMock(),
        output_streamer=SimpleNamespace(stream_output=MagicMock()),
    )
    monkeypatch.setattr(
        prefill, "poll_and_all_reduce_attn_cp_tp_group", lambda *_: [KVPoll.Failed]
    )
    process = inspect.unwrap(
        prefill.SchedulerDisaggregationPrefillMixin.process_disagg_prefill_inflight_queue
    )
    assert process(scheduler) == []
    assert scheduler.disagg_prefill_inflight_queue == [req]
    sender.abort.assert_called_once()
    scheduler.handle_inflight_transfer_failure.assert_not_called()


def test_scatter_abort_query_preserves_tombstone_and_active_dma_lifetime():
    manager = _manager(NebulaNixlKVManager)
    room = 31
    assert not manager.is_room_aborted(room)
    manager.request_status[room] = KVPoll.Transferring
    manager._staging_outstanding[room] = 1
    manager.update_status(room, KVPoll.Failed)
    assert manager.is_room_aborted(room)

    sender = object.__new__(NixlKVSender)
    sender.kv_mgr = manager
    sender.bootstrap_room = room
    sender._send_failed = True
    assert sender.is_transfer_active()
    assert sender.poll() == KVPoll.Transferring

    # Status cleanup cannot erase the abort seen by parked scatter requests.
    manager.request_status.pop(room)
    assert manager.is_room_aborted(room)
    manager.update_status(room, KVPoll.WaitingForInput)
    assert room not in manager.request_status
    manager._staging_outstanding[room] = 0
    assert not sender.is_transfer_active()
    assert sender.poll() == KVPoll.Failed
    assert manager.is_room_aborted(room)


@pytest.mark.parametrize("guarded", [False, True])
def test_private_guard_keeps_logical_slot_count(monkeypatch, guarded):
    from nebula.integrations.sglang.transfer import nixl

    manager = _manager()
    lengths = manager.kv_args.kv_data_lens = [4096, 4096]
    seen = []
    monkeypatch.setattr(nixl, "_guard_views", lambda _: [object()] if guarded else [])
    monkeypatch.setattr(nixl.NixlKVManager, "register_buffer_to_engine",
                        lambda self: seen.append(self.kv_args.kv_data_lens))
    def stop_before_scratch(_):
        assert manager.kv_args.kv_data_lens is lengths
        raise RuntimeError("stop before scratch")

    monkeypatch.setattr(nixl, "register_host_buffers", stop_before_scratch)
    with pytest.raises(RuntimeError, match="stop before scratch"):
        manager.register_buffer_to_engine()
    assert seen == ([[4352, 4352]] if guarded else [lengths])
    assert manager.kv_args.kv_data_lens is lengths


def test_decode_preconnect_stops_before_normal_notification_progress():
    manager = _manager()
    manager.disaggregation_mode = DisaggregationMode.DECODE
    manager._pd_stop = threading.Event()
    manager._pd_until = float("inf")
    manager._pd_next = 0
    manager.update_transfer_status = MagicMock()
    assert manager.progress_connect()
    manager.update_status(123, KVPoll.Bootstrapping)
    assert not manager.progress_connect()
    assert not manager.connect_prefills(["unreachable"])
    manager.update_transfer_status.assert_called_once_with()
    assert manager.request_status == {123: KVPoll.Bootstrapping}


@pytest.mark.parametrize("tail", [0, 255, 256, 257])
def test_pd_read_uses_decoder_geometry_and_only_private_destinations(tail):
    manager = _manager()
    manager._pd_lock = threading.Lock()
    manager._pd_lock.acquire()
    manager._pd_stop = threading.Event()
    manager._pd_read = None
    manager._pic_guard_ready = SimpleNamespace(query=lambda: True)
    manager._pic_guard_scratch = ([None, SimpleNamespace(data_ptr=lambda: 40960)], object())
    manager.kv_args = SimpleNamespace(gpu_id=0, kv_data_lens=[16384, 16384])
    agent = manager.agent = MagicMock()
    agent.get_xfer_descs.side_effect = lambda rows, kind: rows
    agent.check_remote_metadata.side_effect = lambda peer, rows: all(
        any(base <= p and p + n <= base + 4096 + tail for base in (8192, 16384))
        for p, n, gpu in rows)
    agent.check_xfer_state.return_value = "DONE"
    info = SimpleNamespace(agent_name="decoder", gpu_id=3, dst_num_slots=8,
                           dst_kv_item_lens=[512, 512], dst_kv_ptrs=[8192, 16384])
    manager._read_decoder(info)
    assert not manager._pd_lock.locked()
    if tail != 256:
        agent.initialize_xfer.assert_not_called()
        agent.transfer.assert_not_called()
        return
    agent.initialize_xfer.assert_called_once_with(
        "READ", [(40960, 256, 0), (41216, 256, 0)], [(12288, 256, 3), (20480, 256, 3)],
        "decoder", b"")
    agent.release_xfer_handle.assert_called_once_with(agent.initialize_xfer.return_value)


def test_pd_registration_socket_never_enters_the_request_pool():
    import zmq
    from nebula.integrations.sglang.transfer.nixl import _Registration

    with _Registration._ctx.socket(zmq.PULL) as target:
        endpoint = "inproc://pd-registration"
        target.bind(endpoint)
        sock, scope = _Registration._connect(endpoint)
        with scope:
            assert endpoint not in _Registration._socket_cache
            sock.send(b"registration")
        assert sock.closed and target.poll(500) and target.recv() == b"registration"
