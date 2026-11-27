import pickle
from types import MethodType, SimpleNamespace

import msgspec
import pytest

from nebula.integrations.sglang.serving import control_plane, messages
from sglang.srt.managers import io_struct


def test_control_message_reexports_preserve_ipc_and_wire_defaults():
    samples = (
        messages.PicScatterEnvelopeOut(17, [{"room": 1}]),
        messages.PicControlBatchOut([]),
        messages.PicResidencyDeltaOut(23, "store"),
        messages.PicLoadEventOut({"rid": "r1"}),
    )
    for message in samples:
        cls = type(message)
        assert getattr(io_struct, cls.__name__) is cls
        assert pickle.loads(pickle.dumps(message)) == message
        assert msgspec.json.decode(msgspec.json.encode(message), type=cls) == message
    residency = msgspec.json.decode(
        b'["PicResidencyDeltaOut",23,"store"]',
        type=messages.PicResidencyDeltaOut,
    )
    assert residency.is_replica is False
    assert residency.tier == "device"


@pytest.mark.parametrize("first", ["empty", "done", "envelope", "checkpoint"])
def test_control_queue_first_tick_orders(monkeypatch, first):
    import nebula.integrations.sglang.transfer.scatter_xfer as transfer
    from nebula.integrations.sglang.serving.scheduler import NebulaSchedulerMixin

    scheduler = NebulaSchedulerMixin()
    scheduler.disaggregation_mode = None
    scheduler.tree_cache = SimpleNamespace()
    outputs = []
    scheduler.ipc_channels = SimpleNamespace(
        send_to_tokenizer=SimpleNamespace(send_output=outputs.append)
    )
    for name in ("try_push_pending", "drain_transfers"):
        monkeypatch.setattr(transfer, name, lambda scheduler: None)
    if first == "done":
        req = SimpleNamespace(pic_load_meta={"rid": "r1"})
        assert control_plane.emit_pic_compute_done_once(scheduler, req)
        assert not control_plane.emit_pic_compute_done_once(scheduler, req)
        expected = [messages.PicLoadEventOut(req.pic_load_meta)]
    elif first == "envelope":
        handles = [{"room": 1}]
        control_plane.dispatch_handle_envelope(scheduler, 17, handles)
        expected = [messages.PicScatterEnvelopeOut(17, handles)]
    elif first == "checkpoint":
        store = messages.PicResidencyDeltaOut(23, "pc_checkpoint_store")
        remove = messages.PicResidencyDeltaOut(23, "remove")
        scheduler.tree_cache._pc_checkpoint_stores = [store]
        scheduler.tree_cache._pic_residency_deltas = {23: remove}
        expected = [store, remove]
    else:
        expected = []
    scheduler._pic_drain()
    scheduler._pic_drain()
    assert scheduler._pic_out_queue == []
    assert outputs == ([messages.PicControlBatchOut(expected)] if expected else [])


@pytest.mark.parametrize("used,pc_end", [(False, 0), (True, 7)])
def test_completed_combine_reports_actual_prefix_without_mutating_request(monkeypatch, used, pc_end):
    import nebula.integrations.sglang.transfer.scatter_xfer as transfer
    from nebula.integrations.sglang.serving.scheduler import NebulaSchedulerMixin

    feedback = {"prefixes": [[11, 7]], "segments": [[0, 7]],
                "hashes": [23], "resident": [True]}
    meta = {"reservation_id": 1, "cache_feedback": feedback}
    req = SimpleNamespace(is_pic_combine=True, pic_load_meta=meta,
                          uni_used_radix=used, uni_radix_prefix_len=7,
                          origin_input_ids=list(range(8)), dllm_config=None,
                          return_logprob=False)
    from sglang.srt.managers.schedule_batch import Req
    req._compute_max_prefix_len = MethodType(Req._compute_max_prefix_len, req)
    monkeypatch.setattr(transfer, "release_combine_holds", lambda *args: None)
    monkeypatch.setattr(transfer, "pic_combine_cached_tokens", lambda *args: 0)
    scheduler = NebulaSchedulerMixin()
    assert scheduler._pic_finish_disagg_prefill(req) is False
    assert not control_plane.emit_pic_compute_done_once(scheduler, req)
    [event] = scheduler._pic_out_queue
    assert event.pic_load_meta["cache_feedback"] == {**feedback, "pc_end": pc_end}
    assert meta == {"reservation_id": 1, "cache_feedback": feedback}
    assert "pc_end" not in feedback
    assert event.pic_load_meta is not meta
    assert event.pic_load_meta["cache_feedback"] is not feedback


@pytest.mark.parametrize("logprob_start,expected", [(-1, [[11, 7]]), (5, [])])
def test_ghost_feedback_only_probes_reusable_native_checkpoints(logprob_start, expected):
    from sglang.srt.managers.schedule_batch import Req

    feedback = {"prefixes": [[11, 7], [12, 8]], "segments": [[0, 7]],
                "hashes": [23], "resident": [True]}
    req = SimpleNamespace(pic_load_meta={"cache_feedback": feedback},
                          _pic_cache_feedback_ready=True, uni_used_radix=False,
                          origin_input_ids=list(range(8)), dllm_config=None,
                          return_logprob=True, logprob_start_len=logprob_start)
    req._compute_max_prefix_len = MethodType(Req._compute_max_prefix_len, req)
    scheduler = SimpleNamespace()
    assert control_plane.emit_pic_compute_done_once(scheduler, req)
    [event] = scheduler._pic_out_queue
    assert event.pic_load_meta["cache_feedback"]["prefixes"] == expected
    # Insertion still records the full checkpoint for future, longer requests.
    assert feedback["prefixes"] == [[11, 7], [12, 8]]


@pytest.mark.parametrize("path", ["noncombine", "abort", "discard", "nonfinal"])
def test_incomplete_or_failed_compute_never_reports_cache_feedback(monkeypatch, path):
    import nebula.integrations.sglang.transfer.scatter_xfer as transfer
    from nebula.integrations.sglang.serving.scheduler import NebulaSchedulerMixin
    from sglang.srt.managers.schedule_batch import FINISH_ABORT

    feedback = {"prefixes": [[11, 7]], "segments": [[0, 7]],
                "hashes": [23], "resident": [True]}
    req = SimpleNamespace(is_pic_combine=path != "noncombine",
                          pic_load_meta={"reservation_id": 1, "cache_feedback": feedback},
                          uni_used_radix=True, uni_radix_prefix_len=7,
                          inflight_middle_chunks=1 if path == "nonfinal" else 0)
    if path == "abort":
        req.finished_reason = FINISH_ABORT("test abort")
    elif path == "discard":
        req.discard_output_reason = object()
    monkeypatch.setattr(transfer, "release_combine_holds", lambda *args: None)
    monkeypatch.setattr(transfer, "pic_combine_cached_tokens", lambda *args: 0)
    scheduler = NebulaSchedulerMixin()
    scheduler._pic_finish_disagg_prefill(req)
    if path == "noncombine":
        control_plane.emit_pic_compute_done_once(scheduler, req)
    elif path == "nonfinal":
        assert getattr(scheduler, "_pic_out_queue", []) == []
        assert not getattr(req, "_pic_home_takeover_done", False)
        req.inflight_middle_chunks = 0
        control_plane.emit_deferred_pic_compute_done_once(scheduler, req)
    [event] = scheduler._pic_out_queue
    assert event.pic_load_meta == {"reservation_id": 1}
    assert req.pic_load_meta["cache_feedback"] is feedback
