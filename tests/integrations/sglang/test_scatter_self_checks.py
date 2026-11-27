"""Terminal notification, deduplication and late-DMA quarantine regressions."""

import time

import torch

from nebula.integrations.sglang.transfer import scatter_xfer as sx


def test_terminal_and_quarantine_lifecycle(monkeypatch):
    import types

    scheduler = types.SimpleNamespace(
        server_args=types.SimpleNamespace(pic_scatter_timeout_s=30.0)
    )
    captured = []
    monkeypatch.setattr(
        sx, "_dispatch_envelope",
        lambda s, target, handles: captured.append((target, handles)),
    )
    with sx.get_parallel().override(attn_tp_rank=0):
        sx._queue_terminal_failure(scheduler, 7, 2, 99, "source stopped")
    assert captured == [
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
    monkeypatch.undo()

    assert sx.remember_handle_key(scheduler, (7, 2))
    assert not sx.remember_handle_key(scheduler, (7, 2))

    # --- barrier-less scatter data-deadline backstop self-check ---
    # A parked combine with one leg whose segment never arrives: past the short
    # data_deadline the leg is terminalized into a LOCAL RECOMPUTE (dropped from
    # pic_combine) and the combine RELEASES — the whole request is NOT aborted.
    from sglang.srt.disaggregation.utils import DisaggregationMode

    class _FakeQueue:
        kv_manager = types.SimpleNamespace()

        def add(self, req, n):
            self.added = (req, n)

    dd_req = types.SimpleNamespace(
        rid="rid-dd",
        bootstrap_room=None,  # skip decode-abort probe (no manager.is_room_aborted)
        return_logprob=False,
        pic_combine=[
            {
                "room": 5,
                "seg_index": 0,
                "worker_instance_id": 9,
                "combine_instance_id": 1,
                "is_local": False,
            }
        ],
        _pic_combine_seg_hashes={0: b"missinghash"},
        _pic_combine_hold_hashes=[],
        time_stats=types.SimpleNamespace(
            set_prefill_bootstrap_queue_entry_time=lambda: None
        ),
    )
    class _RecAlloc:
        def __init__(self):
            self.calls = []

        def free(self, x):
            self.calls.append(x)

    kv_alloc = _RecAlloc()
    mamba_alloc = _RecAlloc()
    removed_inflight = []
    kv_slots = torch.tensor([0, 1], dtype=torch.int64)

    dd_scheduler = types.SimpleNamespace(
        server_args=types.SimpleNamespace(
            pic_scatter_timeout_s=600.0, pic_scatter_data_deadline_s=2.0
        ),
        # seg hash absent from the cache -> the leg is "missing".
        tree_cache=types.SimpleNamespace(
            _entries={},
            remove_inflight=lambda n, c: removed_inflight.append((n, c)),
        ),
        token_to_kv_pool_allocator=kv_alloc,
        req_to_token_pool=types.SimpleNamespace(mamba_allocator=mamba_alloc),
        disagg_prefill_bootstrap_queue=_FakeQueue(),
        disaggregation_mode=DisaggregationMode.PREFILL,
        model_config=types.SimpleNamespace(num_key_value_heads=1),
        _prefetch_kvcache=lambda r: None,
    )
    # The missing leg HAS an allocated dst (prealloc ran) -> quarantine, not free.
    dd_scheduler._pic_scatter_pending = {
        (5, 0): {
            "kv_slots": kv_slots,
            "mamba_slot": 0,
            "n_tokens": 2,
            "seg_hash": b"missinghash",
            "token_ids": [10, 11],
            "combine_hold_hashes": dd_req._pic_combine_hold_hashes,
        }
    }
    dd_entry = {
        "req": dd_req,
        "hashes": [b"missinghash"],
        "data_deadline": time.monotonic() - 1.0,  # already past -> fall back
        "deadline": time.monotonic() + 600.0,  # Whole-request abort deadline.
    }
    dd_scheduler._pic_combine_parked = [dd_entry]

    sx._try_release_combines(dd_scheduler)

    # (a) logical fallback: leg dropped, combine RELEASED, request NOT aborted.
    assert dd_entry not in dd_scheduler._pic_combine_parked, "combine must release"
    assert not dd_entry.get("aborted"), "combine must NOT be aborted"
    assert dd_req.pic_combine == [], "missing leg dropped -> local recompute"
    assert (
        getattr(dd_scheduler.disagg_prefill_bootstrap_queue, "added", None) is not None
    ), "released combine reached the bootstrap queue"
    # (b) physical slot QUARANTINED, not freed (a late WRITE may still land).
    assert (5, 0) in dd_scheduler._pic_scatter_quarantine, "dst slot quarantined"
    assert (5, 0) not in dd_scheduler._pic_scatter_pending
    assert kv_alloc.calls == [] and mamba_alloc.calls == [], "slot NOT freed yet"
    assert removed_inflight == [], "inflight NOT removed yet"

    # (c) reclaim-on-notif: both WRITEs land -> quarantined slot freed + dropped.
    dd_scheduler.disagg_prefill_bootstrap_queue.kv_manager = types.SimpleNamespace(
        agent=types.SimpleNamespace(get_new_notifs=lambda: {})
    )
    dd_scheduler._pic_scatter_seen_notifs = {b"5|0|kv", b"5|0|mamba"}
    sx.drain_transfers(dd_scheduler)
    assert (5, 0) not in dd_scheduler._pic_scatter_quarantine, "reclaimed after WRITE"
    assert len(kv_alloc.calls) == 1 and len(mamba_alloc.calls) == 1, "freed once"
    assert removed_inflight == [(2, 1)], "inflight removed on reclaim"

    # (d) Time alone cannot fence DMA; a terminal ACK eventually releases it.
    dd_scheduler._pic_scatter_quarantine[(6, 0)] = {
        "kv_slots": torch.tensor([2, 3], dtype=torch.int64),
        "mamba_slot": 1,
        "n_tokens": 2,
        "fence_time": time.monotonic() - 1.0,  # fence already passed
    }
    dd_scheduler._pic_scatter_next_gc = 0.0  # force the throttled sweep to run
    sx._expire_scatter_state(dd_scheduler)
    assert (6, 0) in dd_scheduler._pic_scatter_quarantine
    assert len(kv_alloc.calls) == 1, "elapsed time cannot free a live DMA target"
    sx.handle_scatter_terminal(dd_scheduler, 6, 0, "source DMA reached ERR")
    sx.drain_transfers(dd_scheduler)
    assert (6, 0) not in dd_scheduler._pic_scatter_quarantine
    assert len(kv_alloc.calls) == 2, "terminal ACK frees the quarantined slot"
