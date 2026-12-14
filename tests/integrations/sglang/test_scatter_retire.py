import types
from nebula.integrations.sglang.cache.picache import PICache
from nebula.integrations.sglang.serving.segments import segment_hash
import nebula.integrations.sglang.transfer.scatter_xfer as sx
from sglang.srt.managers.io_struct import PicLoadEventOut


class _Entry:
    def __init__(self):
        self.lock_ref = 1  # protect/hit hold present per contract
        self.full_kv_slots = None


class _TC:
    _account_locked_entry = PICache._account_locked_entry

    def __init__(self, entry, seg_hash):
        entry.seg_hash = seg_hash
        self._entries = {seg_hash: entry}



class _Req:
    def __init__(self, *, with_load_meta=True):
        self.rid = "r1"
        self.return_logprob = False
        self.finished_reason = None
        self.origin_input_ids = [1, 2, 3]
        self.pic_scatter_meta = {"combine_addr": "http://127.0.0.1:1", "scatter_room": 7, "seg_index": 0}
        self.pic_load_meta = (
            {
                "router_connection_id": 11,
                "generation": 12,
                "reservation_id": 13,
                "closed_frontier": 10,
            }
            if with_load_meta
            else None
        )


class _Sched:
    def __init__(self, entry, seg_hash):
        self.tree_cache = _TC(entry, seg_hash)
        self.server_args = types.SimpleNamespace(port=30001, pic_scatter_timeout_s=30.0)
        self.streamed = []
        self._pic_out_queue = []
        # v0.5.14 moved stream_output onto the SchedulerOutputStreamer.
        self.output_streamer = types.SimpleNamespace(
            stream_output=lambda reqs, logprob: self.streamed.append(reqs[0])
        )


def test_retire_hit_releases_hold_pushes_and_finishes(monkeypatch):
    seg_hash = segment_hash([1, 2, 3])
    entry = _Entry()
    sched = _Sched(entry, seg_hash)
    req = _Req()
    called = {}
    monkeypatch.setattr(
        sx,
        "maybe_push_after_prefill",
        lambda r, s, *, seg_hash: called.setdefault("push", (r, s, seg_hash, len(s._pic_out_queue))),
    )

    sx.pic_scatter_retire(sched, req, seg_hash, recomputed=False)

    assert called["push"] == (req, sched, seg_hash, 1)       # DONE precedes DMA
    assert entry.lock_ref == 0                       # +1 released, net 0
    assert req.finished_reason is not None           # finished
    assert sched.streamed == [req]                   # client notified
    assert sched._pic_out_queue == [PicLoadEventOut(req.pic_load_meta)]


def test_retire_recomputed_releases_through_native_cache(monkeypatch):
    from sglang.srt.mem_cache import common

    seg_hash = segment_hash([1, 2, 3])
    entry = _Entry()
    sched = _Sched(entry, seg_hash)
    req = _Req()
    calls = []
    monkeypatch.setattr(sx, "maybe_push_after_prefill", lambda r, s, **_: calls.append("push"))
    monkeypatch.setattr(
        common, "release_kv_cache",
        lambda r, cache, *, checkpoint: calls.append((r, cache, checkpoint)),
    )

    sx.pic_scatter_retire(sched, req, seg_hash, recomputed=True)

    assert calls == ["push", (req, sched.tree_cache, False)]
    assert req.finished_reason is not None
    assert sched._pic_out_queue == [PicLoadEventOut(req.pic_load_meta)]


def test_retire_without_load_metadata_emits_no_load_event(monkeypatch):
    seg_hash = segment_hash([1, 2, 3])
    sched = _Sched(_Entry(), seg_hash)
    req = _Req(with_load_meta=False)
    monkeypatch.setattr(sx, "maybe_push_after_prefill", lambda _r, _s, **_: None)

    sx.pic_scatter_retire(sched, req, seg_hash, recomputed=False)

    assert sched._pic_out_queue == []


def test_dispatch_only_completion_preserves_metrics_and_owner(monkeypatch):
    import msgspec
    from unittest.mock import Mock
    from nebula.integrations.sglang.serving.messages import PicControlBatchOut
    from nebula.integrations.sglang.serving.tokenizer_manager import PicTokenizerMixin

    key = segment_hash([1, 2, 3])
    sched, req = _Sched(_Entry(), key), _Req()
    vars(req).update(pic_retire_only=True, return_sampling_mask=False, beam_group=None,
                     return_hidden_states=False, return_routed_experts=False,
                     return_indexer_topk=False, return_pooled_hidden_states=False,
                     finished_output=False, finished_len=None, output_ids=[2],
                     output_ids_through_stop=[2], cached_tokens=1, log_metrics=True)
    vars(sched.output_streamer).update(
        has_additional_customized_info=False, rust_server=None,
        spec_algorithm=types.SimpleNamespace(is_none=lambda: True),
        get_cached_tokens_details=lambda r: {"device": 1}, _maybe_log_time_stats=Mock(),
    )
    monkeypatch.setattr(sx, "maybe_push_after_prefill", lambda *args, **kw: None)
    sx.pic_scatter_retire(sched, req, key, recomputed=False)
    assert req.finished_output and not sched.streamed
    payload = msgspec.msgpack.encode(PicControlBatchOut(sched._pic_out_queue))
    batch = msgspec.msgpack.decode(payload, type=PicControlBatchOut)
    manager = PicTokenizerMixin()
    manager.enable_metrics = True
    manager.collect_metrics = Mock()
    manager._release_lora_once = Mock()
    state = types.SimpleNamespace(obj=req, time_stats=Mock())
    manager.rid_to_state = {req.rid: state}
    manager._pic_handle_control(batch)
    assert state.finished and not manager.rid_to_state
    manager._release_lora_once.assert_called_once_with(state)
    _, out, i = manager.collect_metrics.call_args.args
    assert (out.prompt_tokens[i], out.completion_tokens[i], out.cached_tokens[i]) == (3, 1, 1)
    assert out.cached_tokens_details[i] == {"device": 1}
    manager.rid_to_state[req.rid] = types.SimpleNamespace(obj=types.SimpleNamespace(pic_load_meta={}))
    manager._pic_handle_control(batch)
    assert req.rid in manager.rid_to_state
    manager.collect_metrics.assert_called_once()
