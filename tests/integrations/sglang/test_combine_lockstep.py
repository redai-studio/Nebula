from types import SimpleNamespace

import pytest
import torch
import torch.distributed as dist

from nebula.integrations.sglang.transfer import scatter_xfer as sx
from nebula.integrations.sglang.transfer.scatter_xfer import _agree_dispositions

from .test_scatter_lifecycle_dynamo import _tree_cache


def _reduce(rank_a, rank_b):
    """Mimic all_reduce: MIN on ready, MAX on abort + per-key fail."""
    ready_all = [min(a, b) for a, b in zip(rank_a["ready"], rank_b["ready"])]
    abort_any = [max(a, b) for a, b in zip(rank_a["abort"], rank_b["abort"])]
    kfail_any = [
        [max(x, y) for x, y in zip(ka, kb)]
        for ka, kb in zip(rank_a["kfail"], rank_b["kfail"])
    ]
    return ready_all, abort_any, kfail_any


def test_divergent_readiness_releases_only_intersection():
    # entry0: rank A ready, rank B not → must NOT release (wait).
    # entry1: both ready → release.
    a = {"ready": [1, 1], "abort": [0, 0], "kfail": [[0], [0]]}
    b = {"ready": [0, 1], "abort": [0, 0], "kfail": [[0], [0]]}
    disp_a = _agree_dispositions(*_reduce(a, b))
    disp_b = _agree_dispositions(*_reduce(b, a))
    assert disp_a == disp_b  # identical on both ranks
    assert disp_a[0]["action"] == "wait"
    assert disp_a[1]["action"] == "release"


def test_abort_dominates_and_is_agreed():
    # entry0: only rank B saw abort → both must abort.
    a = {"ready": [1], "abort": [0], "kfail": [[0]]}
    b = {"ready": [1], "abort": [1], "kfail": [[0]]}
    assert _agree_dispositions(*_reduce(a, b)) == _agree_dispositions(*_reduce(b, a))
    assert _agree_dispositions(*_reduce(a, b))[0]["action"] == "abort"


def test_fallback_beats_abort_and_carries_failed_key():
    # entry0 has 2 keys; key1 terminal on rank A only; rank B past deadline.
    a = {"ready": [0], "abort": [0], "kfail": [[0, 1]]}
    b = {"ready": [0], "abort": [1], "kfail": [[0, 0]]}
    d = _agree_dispositions(*_reduce(a, b))
    assert d == _agree_dispositions(*_reduce(b, a))
    assert d[0]["action"] == "fallback"  # fallback > abort
    assert d[0]["fail_idx"] == [1]


@pytest.mark.parametrize("remote_missing", [False, True])
@pytest.mark.parametrize("now", [299, 300, 301, 601])
def test_lockstep_data_deadline_recomputes_missing_shard(monkeypatch, remote_missing, now):
    key, seg_hash = (5, 0), b"segment"
    req = SimpleNamespace(
        rid="queued-producer", bootstrap_room=5,
        pic_combine=[{"room": 5, "seg_index": 0, "is_local": False}],
        _pic_combine_seg_hashes={0: seg_hash},
    )
    entry = dict(req=req, hashes=[seg_hash], combine_keys=[key],
                 data_deadline=300.0, deadline=600.0)
    scheduler = SimpleNamespace(
        tree_cache=SimpleNamespace(_entries={seg_hash: object()} if remote_missing else {}),
        _pic_scatter_pending={} if remote_missing else {key: {}},
        _pic_combine_parked=[entry], attn_tp_cpu_group="tp", attn_cp_cpu_group="cp",
    )
    actions = []
    monkeypatch.setattr(sx.time, "monotonic", lambda: now)
    monkeypatch.setattr(sx, "_get_manager", lambda _: SimpleNamespace(is_room_aborted=lambda _: False))
    monkeypatch.setattr(sx, "_release_parked_entry", lambda *args: actions.append("release"))
    monkeypatch.setattr(sx, "_abort_parked_entry", lambda *args: actions.append("abort"))
    monkeypatch.setattr(dist, "get_world_size", lambda _: 2)
    monkeypatch.setattr(dist, "all_gather_object", lambda out, value, **_: out.__setitem__(slice(None), [value, value]))

    def reduce(tensor, op, group):
        if group == "tp" and remote_missing and req.pic_combine:
            assert op == dist.ReduceOp.MAX
            tensor[0] = 1
            if now > 300:
                tensor[2] = 1  # The other rank's missing leg; local data is ready.

    monkeypatch.setattr(dist, "all_reduce", reduce)
    sx._release_combines_lockstep(scheduler, [5])
    assert bool(req.pic_combine) is (now <= 300)
    assert actions == []
    assert (key in getattr(scheduler, "_pic_scatter_quarantine", {})) is (
        now > 300 and not remote_missing
    )
    if now > 300:
        # The immutable key snapshot must not trigger fallback again after removal.
        sx._release_combines_lockstep(scheduler, [5])
        assert actions == ["abort" if now > 600 else "release"]


def test_prealloc_removed_leg_is_recomputed_before_release(monkeypatch):
    req = SimpleNamespace(bootstrap_room=5, pic_combine=[], _pic_combine_seg_hashes={0: b"segment"})
    entry = dict(req=req, hashes=[], combine_keys=[(5, 0)], deadline=float("inf"))
    scheduler = SimpleNamespace(
        tree_cache=SimpleNamespace(_entries={}), _pic_combine_parked=[entry],
        attn_tp_cpu_group="tp", attn_cp_cpu_group="cp",
    )
    released = []
    monkeypatch.setattr(sx, "_get_manager", lambda _: SimpleNamespace(is_room_aborted=lambda _: False))
    monkeypatch.setattr(sx, "_release_parked_entry", lambda *args: released.append(True))
    monkeypatch.setattr(dist, "get_world_size", lambda _: 2)
    monkeypatch.setattr(dist, "all_gather_object", lambda out, value, **_: out.__setitem__(slice(None), [value, value]))
    monkeypatch.setattr(dist, "all_reduce", lambda *args, **kwargs: None)
    sx._release_combines_lockstep(scheduler, [5])
    assert not released
    assert req._pic_recompute_segments == {0}
    sx._release_combines_lockstep(scheduler, [5])
    assert released == [True]


def test_write_pin_waits_for_all_tp_shards(monkeypatch):
    from sglang.srt.disaggregation.utils import DisaggregationMode

    entry = SimpleNamespace(lock_ref=1, full_kv_slots=torch.tensor([0]), mamba_state_slot=None)
    item = dict(room=5, seg_index=0, handles=["write"], seg_hash=b"segment")
    scheduler = SimpleNamespace(
        disaggregation_mode=DisaggregationMode.PREFILL, attn_tp_cpu_group="tp",
        tree_cache=_tree_cache(_entries={b"segment": entry}),
        _pic_write_inflight=[item],
    )
    peer_ready = {}
    monkeypatch.setattr(sx, "_get_manager", lambda _: SimpleNamespace(agent=SimpleNamespace(check_xfer_state=lambda _: "DONE")))
    monkeypatch.setattr(dist, "all_reduce", lambda *args, **kwargs: None)
    monkeypatch.setattr(sx, "_attn_tp_gt1", lambda _: True)
    monkeypatch.setattr(dist, "get_world_size", lambda _: 2)
    monkeypatch.setattr(dist, "all_gather_object", lambda out, value, **_: out.__setitem__(slice(None), [value, peer_ready]))
    sx.drain_transfers(scheduler)
    assert entry.lock_ref == 1
    assert scheduler._pic_write_inflight == [item]
    peer_ready[(2, 5, 0)] = True
    sx.drain_transfers(scheduler)
    assert entry.lock_ref == 0
    assert scheduler.tree_cache._locked_full_tokens == 0
    assert scheduler._pic_write_inflight == []


@pytest.mark.parametrize("remote_cleanup_failure", [False, True])
def test_received_segment_waits_for_all_tp_shards(monkeypatch, remote_cleanup_failure):
    from sglang.srt.disaggregation.utils import DisaggregationMode

    injected = []
    info = dict(seg_hash=b"segment", token_ids=[1, 2], kv_slots=torch.tensor([1, 2]),
                mamba_slot=None, n_tokens=2, combine_hold_hashes=[])
    scheduler = SimpleNamespace(
        disaggregation_mode=DisaggregationMode.PREFILL, attn_tp_cpu_group="tp",
        tree_cache=SimpleNamespace(_entries={}, inject_received_segment=lambda *args: injected.append(args)),
        _pic_scatter_pending={(5, 0): info}, _pic_scatter_seen_notifs={b"5|0|kv"},
    )
    peer_ready = {}
    monkeypatch.setattr(sx, "_get_manager", lambda _: SimpleNamespace(agent=SimpleNamespace(get_new_notifs=lambda: {})))
    monkeypatch.setattr(dist, "all_reduce", lambda tensor, **_: tensor.fill_(1) if remote_cleanup_failure and peer_ready else None)
    monkeypatch.setattr(sx, "_finish_pending_cleanup", lambda *args, **kwargs: None)
    monkeypatch.setattr(sx, "_attn_tp_gt1", lambda _: True)
    monkeypatch.setattr(dist, "get_world_size", lambda _: 2)
    monkeypatch.setattr(dist, "all_gather_object", lambda out, value, **_: out.__setitem__(slice(None), [value, peer_ready]))
    sx.drain_transfers(scheduler)
    assert injected == []
    assert (5, 0) in scheduler._pic_scatter_pending
    peer_ready[(0, 5, 0)] = True
    if remote_cleanup_failure:
        with pytest.raises(RuntimeError, match="transfer cleanup failed"):
            sx.drain_transfers(scheduler)
    else:
        sx.drain_transfers(scheduler)
    assert len(injected) == 1
    assert scheduler._pic_scatter_pending == {}


def test_empty_transfer_poll_agrees_before_skipping_object_gather(monkeypatch):
    from sglang.srt.disaggregation.utils import DisaggregationMode

    scheduler = SimpleNamespace(disaggregation_mode=DisaggregationMode.PREFILL,
                                attn_tp_cpu_group="tp")
    monkeypatch.setattr(sx, "_attn_tp_gt1", lambda _: True)
    monkeypatch.setattr(dist, "all_reduce", lambda *args, **kwargs: None)
    monkeypatch.setattr(dist, "all_gather_object", lambda *args, **kwargs: pytest.fail("empty gather"))
    assert sx._completed_on_all_ranks(scheduler, {}) == {}

    monkeypatch.setattr(dist, "all_reduce", lambda tensor, **_: tensor.fill_(1))
    monkeypatch.setattr(dist, "get_world_size", lambda _: 2)
    monkeypatch.setattr(dist, "all_gather_object", lambda out, value, **_: out.__setitem__(slice(None), [value, {(5, 0): True}]))
    assert sx._completed_on_all_ranks(scheduler, {}) == {}


def test_source_and_destination_completion_share_one_vote(monkeypatch):
    entry = SimpleNamespace(lock_ref=1, full_kv_slots=torch.tensor([0]), mamba_state_slot=None)
    injected = []
    info = dict(seg_hash=b"received", token_ids=[1], kv_slots=torch.tensor([3]),
                mamba_slot=None, n_tokens=1, combine_hold_hashes=[])
    scheduler = SimpleNamespace(
        tree_cache=_tree_cache(_entries={b"source": entry},
                               inject_received_segment=lambda *args: injected.append(args)),
        _pic_write_inflight=[dict(room=5, seg_index=0, handles=["write"], seg_hash=b"source")],
        _pic_scatter_pending={(6, 0): info}, _pic_scatter_seen_notifs={b"6|0|kv"},
    )
    agent = SimpleNamespace(check_xfer_state=lambda _: "DONE", get_new_notifs=lambda: {})
    monkeypatch.setattr(sx, "_get_manager", lambda _: SimpleNamespace(agent=agent))
    monkeypatch.setattr(sx, "_finish_pending_cleanup", lambda *args, **kwargs: None)
    votes = []
    monkeypatch.setattr(sx, "_completed_on_all_ranks",
                        lambda _, ready: votes.append(ready) or ready)
    sx.drain_transfers(scheduler)
    assert votes == [{(0, 6, 0): True, (2, 5, 0): True}]
    assert entry.lock_ref == 0
    assert scheduler.tree_cache._locked_full_tokens == 0
    assert scheduler._pic_write_inflight == []
    assert scheduler._pic_scatter_pending == {}
    assert len(injected) == 1
