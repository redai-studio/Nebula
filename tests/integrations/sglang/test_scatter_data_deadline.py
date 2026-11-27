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
def test_data_deadline_retains_fallback_and_hard_abort(monkeypatch, now, wait, abort):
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

    sx._try_release_combines(scheduler)

    assert bool(req.pic_combine) is wait
    assert bool(aborted) is abort
    assert (key in getattr(scheduler, "_pic_scatter_quarantine", {})) is not wait
    if not abort:
        assert (entry in scheduler._pic_combine_parked) is wait
