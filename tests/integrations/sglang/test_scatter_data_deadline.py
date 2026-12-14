"""Queueing under load must not trigger an early duplicate prefill."""

from types import SimpleNamespace

import pytest
import torch

from nebula.integrations.sglang.transfer import scatter_xfer as sx
from sglang.srt.disaggregation.utils import DisaggregationMode


@pytest.mark.parametrize(
    "now,wait,abort",
    [(299, True, False), (300, True, False), (301, False, False), (601, False, True)],
)
@pytest.mark.parametrize("periodic", [False, True])
def test_data_deadline_retains_fallback_and_hard_abort(monkeypatch, now, wait, abort, periodic):
    key = (5, 0)
    req = SimpleNamespace(
        rid="queued-producer",
        bootstrap_room=None,
        return_logprob=False,
        pic_combine=[{"room": 5, "seg_index": 0, "is_local": False}],
        _pic_combine_seg_hashes={0: b"segment"},
        _pic_combine_hold_hashes=[],
        time_stats=SimpleNamespace(set_prefill_bootstrap_queue_entry_time=lambda: None),
    )
    entry = {
        "req": req,
        "write_keys": [key],
        "hashes": [b"segment"],
        "data_deadline": 300.0,
        "deadline": 600.0,
    }
    scheduler = SimpleNamespace(
        tree_cache=SimpleNamespace(_entries={}),
        _pic_scatter_pending={key: {"kv_slots": torch.tensor([1]), "mamba_slot": None}},
        _pic_combine_parked=[entry],
        disagg_prefill_bootstrap_queue=SimpleNamespace(
            kv_manager=SimpleNamespace(), add=lambda *_: None
        ),
        disaggregation_mode=DisaggregationMode.PREFILL,
        model_config=SimpleNamespace(num_key_value_heads=1),
        _prefetch_kvcache=lambda _: None,
    )
    aborted = []
    monkeypatch.setattr(sx.time, "monotonic", lambda: now)
    monkeypatch.setattr(sx, "_abort_parked_entry", lambda *args: aborted.append(args))

    sx._try_release_combines(scheduler, periodic=periodic)

    assert bool(req.pic_combine) is wait
    assert bool(aborted) is abort
    assert (key in getattr(scheduler, "_pic_scatter_quarantine", {})) is not wait
    if not abort:
        assert (entry in scheduler._pic_combine_parked) is wait


@pytest.mark.parametrize("cp_size", [1, 2])
def test_local_publish_rechecks_other_rooms_without_skipping_writes(monkeypatch, cp_size):
    req = SimpleNamespace(
        pic_combine=[dict(room=1, seg_index=0, is_local=True), dict(room=1, seg_index=1)],
        _pic_combine_seg_hashes={0: b"home", 1: b"shared"},
    )
    entry = dict(req=req, hashes=sx.combine_gate_hashes(req), deadline=float("inf"))
    scheduler = SimpleNamespace(
        attn_cp_cpu_group="cp",
        waiting_queue=None, result_queue=None,  # Neither queue may be scanned here.
        tree_cache=SimpleNamespace(_entries={b"home": object()}),
        _pic_combine_parked=[entry],
        _pic_scatter_pending={(1, 1): object()},
    )
    votes = []
    monkeypatch.setattr(torch.distributed, "is_initialized", lambda: True)
    monkeypatch.setattr(torch.distributed, "get_world_size", lambda _: cp_size)
    monkeypatch.setattr(sx, "_get_manager", lambda _: None)
    monkeypatch.setattr(sx, "_home_takeover_max", lambda _, v: votes.append(v) or v)
    monkeypatch.setattr(sx, "_release_parked_entry", lambda _, parked, e: parked.remove(e))
    source = SimpleNamespace(pic_scatter_meta=dict(scatter_room=2, seg_index=0, is_local=True))
    sx.maybe_push_after_prefill(source, scheduler, seg_hash=b"home")
    sx._try_release_combines(scheduler, periodic=True)
    assert votes == ([] if cp_size == 1 else [[1, 0, 0, 0, 0]] * 2)
    scheduler.tree_cache._entries[b"shared"] = object()
    sx.maybe_push_after_prefill(source, scheduler, seg_hash=b"shared")
    assert votes[-1] == [1, 0, 0, 0, 0] and scheduler._pic_combine_parked == [entry]
    scheduler._pic_scatter_pending.clear()
    sx.maybe_push_after_prefill(source, scheduler, seg_hash=b"shared")
    assert votes[-1] == [0, 0, 0, 0, 0] and not scheduler._pic_combine_parked


@pytest.mark.parametrize("cp_size", [1, 2])
def test_parked_writes_keep_ordered_release_and_cp_votes(monkeypatch, cp_size):
    keys = [(7, 0), (8, 1)]
    req = SimpleNamespace(pic_combine=[dict(room=k[0], seg_index=k[1]) for k in keys],
                          _pic_combine_seg_hashes={0: b"x", 1: b"y"})
    entry = dict(req=req, hashes=[b"x", b"y"], deadline=float("inf"), write_keys=keys.copy())
    scheduler = SimpleNamespace(
        attn_cp_cpu_group="cp", tree_cache=SimpleNamespace(_entries={b"x": 1, b"y": 2}),
        _pic_combine_parked=[entry], _pic_scatter_pending=dict.fromkeys(keys),
    )
    checks = []
    monkeypatch.setattr(torch.distributed, "is_initialized", lambda: True)
    monkeypatch.setattr(torch.distributed, "get_world_size", lambda _: cp_size)
    monkeypatch.setattr(sx, "_get_manager", lambda _: None)
    monkeypatch.setattr(sx, "take_over_home_cold", lambda *_: checks.append(True))
    monkeypatch.setattr(sx, "_release_parked_entry", lambda _, parked, e: parked.remove(e))
    # Another request already supplied the same hashes. Both writes still matter.
    for key in reversed(keys):
        sx._try_release_combines(scheduler)
        assert scheduler._pic_combine_parked
        del scheduler._pic_scatter_pending[key]
    assert len(checks) == (0 if cp_size == 1 else 2)
    del scheduler.tree_cache._entries[b"x"]
    sx._try_release_combines(scheduler)
    assert scheduler._pic_combine_parked
    scheduler.tree_cache._entries[b"x"] = 1
    sx._try_release_combines(scheduler)
    assert not scheduler._pic_combine_parked
