"""Pending-hold eviction bug: a DEFERRED scatter push (combine dst handle not
yet arrived) must pin the cache entry across the _pic_push_pending window so it
can't be evicted before try_push_pending fires the WRITE. Net lock_ref per
segment stays 0: +1 at register, -1 at fire or timeout-drop."""

import types

import pytest

import nebula.integrations.sglang.transfer.scatter_xfer as sx
from nebula.integrations.sglang.serving.segments import segment_hash


@pytest.fixture
def home_rank():
    with sx.get_parallel().override(attn_tp_rank=0):
        yield


class _Entry:
    def __init__(self, lock_ref=0):
        self.lock_ref = lock_ref
        self.full_kv_slots = list(range(4))
        self.mamba_state_slot = 5


class _Sched:
    def __init__(self, entry, seg_hash):
        self.tree_cache = types.SimpleNamespace(_entries={seg_hash: entry}, segment_key=lambda req, span, **_: segment_hash(req.origin_input_ids[slice(*span)]))
        # combine on a DIFFERENT port than the meta below → REMOTE branch
        self.server_args = types.SimpleNamespace(port=30001, pic_scatter_timeout_s=30.0)
        self._pic_scatter_handles = {}  # empty → deferred


def _make_req():
    return types.SimpleNamespace(
        pic_scatter_meta={
            "scatter_room": 42,
            "seg_index": 0,
            "combine_instance_id": 99,
            "is_local": False,
        },
        origin_input_ids=[1, 2, 3, 4],
    )


def test_deferred_push_takes_pending_hold(monkeypatch):
    """RED→GREEN #1: deferred push pins the entry (+1) and registers pending."""
    req = _make_req()
    seg_hash = segment_hash(list(req.origin_input_ids))
    entry = _Entry(lock_ref=0)
    sched = _Sched(entry, seg_hash)

    sx.maybe_push_after_prefill(req, sched)

    assert entry.lock_ref == 1, "pending-hold not taken on deferred push"
    assert len(sched._pic_push_pending) == 1
    assert sched._pic_push_pending[0]["seg_hash"] == seg_hash


def test_fire_releases_pending_hold(monkeypatch):
    """#2: handle arrives → _start_write fires, pending-hold released, item removed."""
    req = _make_req()
    seg_hash = segment_hash(list(req.origin_input_ids))
    entry = _Entry(lock_ref=0)
    sched = _Sched(entry, seg_hash)

    sx.maybe_push_after_prefill(req, sched)  # register + take hold
    assert entry.lock_ref == 1

    fired = {"n": 0}
    monkeypatch.setattr(
        sx, "_start_write",
        lambda *args: fired.__setitem__("n", fired["n"] + 1),
    )
    sched._pic_scatter_handles = {(42, 0): object()}
    sx.try_push_pending(sched)

    assert fired["n"] == 1, "_start_write not invoked"
    assert entry.lock_ref == 0, "pending-hold not released on fire (net != 0)"
    assert sched._pic_push_pending == []
    assert (42, 0) not in sched._pic_scatter_handles


def test_fire_start_write_raises_does_not_leak_hold(monkeypatch):
    """#4: _start_write raises (PIC_SYNC_WRITE / transfer error) → pending-hold
    still released (net 0), not leaked into the pool → OOM path this fix guards."""
    req = _make_req()
    seg_hash = segment_hash(list(req.origin_input_ids))
    entry = _Entry(lock_ref=0)
    sched = _Sched(entry, seg_hash)

    sx.maybe_push_after_prefill(req, sched)  # register + take hold
    assert entry.lock_ref == 1

    def _boom(*a, **k):
        raise RuntimeError("write failed")

    monkeypatch.setattr(sx, "_start_write", _boom)
    sched._pic_scatter_handles = {(42, 0): object()}
    sx.try_push_pending(sched)  # must swallow the exception, not leak the +1

    assert entry.lock_ref == 0, "pending-hold leaked when _start_write raised"
    assert sched._pic_push_pending == []


def test_timeout_drop_releases_pending_hold(monkeypatch):
    """#3: past deadline, handle absent → pending-hold released, item removed."""
    req = _make_req()
    seg_hash = segment_hash(list(req.origin_input_ids))
    entry = _Entry(lock_ref=0)
    sched = _Sched(entry, seg_hash)

    sx.maybe_push_after_prefill(req, sched)
    assert entry.lock_ref == 1

    # force the deadline into the past; handle still absent
    sched._pic_push_pending[0]["deadline"] = 0.0
    sched._pic_scatter_handles = {}
    sx.try_push_pending(sched)

    assert entry.lock_ref == 0, "pending-hold not released on timeout-drop (net != 0)"
    assert sched._pic_push_pending == []


def test_prealloc_reuses_registered_dma_info(monkeypatch, home_rank):
    monkeypatch.delenv("PIC_SKIP_TRANSFER", raising=False)
    calls = {"meta": 0, "kv": 0, "state": 0, "dim": 0}

    def counted(name, value):
        def get():
            calls[name] += 1
            return value

        return get

    kv_pool = types.SimpleNamespace(
        get_contiguous_buf_infos=counted("kv", ([11], 0, [12])),
        get_state_buf_infos=counted("state", ([13], 0, [14])),
        get_state_dim_per_tensor=counted("dim", [15]),
    )
    scheduler = types.SimpleNamespace(
        tree_cache=types.SimpleNamespace(
            _entries={segment_hash([1, 2]): types.SimpleNamespace(lock_ref=0)},
            segment_key=lambda req, span, **_: segment_hash(req.origin_input_ids[slice(*span)]),
            add_inflight=lambda *_: None,
        ),
        token_to_kv_pool_allocator=types.SimpleNamespace(
            get_kvcache=lambda: kv_pool,
            free=lambda *_: None,
        ),
        req_to_token_pool=types.SimpleNamespace(
            mamba_allocator=types.SimpleNamespace(free=lambda *_: None)
        ),
    )
    agent = types.SimpleNamespace(get_agent_metadata=counted("meta", b"metadata"))
    kv_args = types.SimpleNamespace(
        gpu_id=3, kv_data_ptrs=[11], kv_item_lens=[12], num_draft_entries=0,
        state_types=[sx.StateType.MAMBA], state_data_ptrs=[[13]],
        state_item_lens=[[14]], state_dim_per_tensor=[[15]],
    )
    monkeypatch.setattr(
        sx, "_get_manager", lambda _: types.SimpleNamespace(agent=agent, kv_args=kv_args)
    )
    kv_slots = iter([sx.torch.tensor([31, 32]), sx.torch.tensor([33, 34])])
    monkeypatch.setattr(sx, "alloc_token_slots", lambda *_: next(kv_slots))
    mamba_slots = iter([21, 22])
    monkeypatch.setattr(sx, "_alloc_one_mamba", lambda *_: next(mamba_slots))
    dispatched = []
    monkeypatch.setattr(
        sx,
        "_dispatch_envelope",
        lambda _scheduler, worker, handles: dispatched.append((worker, handles)),
    )

    req = types.SimpleNamespace(
        pic_combine=[
            {
                "room": 7,
                "seg_index": i,
                "worker_instance_id": 1,
                "combine_instance_id": 9,
                "is_local": False,
            }
            for i in range(3)
        ],
        pic_segments=[(0, 2), (2, 4), (4, 6)], pic_segment_cacheable=[True, True, True],
        origin_input_ids=[1, 2, 3, 4, 5, 6],
    )
    sx.prealloc_and_push_handles(scheduler, req)

    assert calls == {"meta": 1, "kv": 0, "state": 0, "dim": 0}
    assert all(h["dst_gpu_id"] == 3 for h in dispatched[0][1] if not h.get("skip_transfer"))
    handles = dispatched[0][1]
    assert len(handles) == 3
    assert [h.get("agent_meta_b64", "") for h in handles] == [
        "",
        "bWV0YWRhdGE=",
        "bWV0YWRhdGE=",
    ]
    assert [h.get("skip_transfer", False) for h in handles] == [True, False, False]
    assert [h.get("dst_kv_ptrs", []) for h in handles] == [[], [11], [11]]
    assert [
        (
            h["dst_kv_item_len"],
            h["dst_state_data_ptrs"],
            h["dst_state_item_lens"],
            h["dst_state_dim_per_tensor"],
        )
        for h in handles[1:]
    ] == [([12], [13], [14], [15])] * 2
    assert [h.get("dst_kv_indices", []) for h in handles] == [
        [],
        [31, 32],
        [33, 34],
    ]
    assert [h.get("dst_state_indices", []) for h in handles] == [
        [],
        [21],
        [22],
    ]

    calls.update(meta=0, kv=0, state=0, dim=0)
    skip_hash = segment_hash([7, 8])
    scheduler.tree_cache._entries = {skip_hash: types.SimpleNamespace(lock_ref=0)}
    skip_req = types.SimpleNamespace(
        pic_combine=[
            {
                "room": 8,
                "seg_index": 0,
                "worker_instance_id": 1,
                "combine_instance_id": 9,
                "is_local": False,
            }
        ],
        pic_segments=[(0, 2)], pic_segment_cacheable=[True],
        origin_input_ids=[7, 8],
    )
    sx.prealloc_and_push_handles(scheduler, skip_req)

    assert calls == {"meta": 0, "kv": 0, "state": 0, "dim": 0}
    assert dispatched[-1][1][0].get("agent_meta_b64", "") == ""

    def fail_metadata():
        raise RuntimeError("metadata unavailable")

    fail_req = types.SimpleNamespace(
        pic_combine=[
            {
                "room": 9,
                "seg_index": 0,
                "worker_instance_id": 1,
                "combine_instance_id": 9,
                "is_local": False,
            }
        ],
        pic_segments=[(0, 2)], pic_segment_cacheable=[True],
        origin_input_ids=[9, 10],
    )
    monkeypatch.setattr(
        sx,
        "_get_manager",
        lambda _: types.SimpleNamespace(
            agent=types.SimpleNamespace(get_agent_metadata=fail_metadata)
        ),
    )
    dispatched_before = len(dispatched)
    sx.prealloc_and_push_handles(scheduler, fail_req)

    assert len(dispatched) == dispatched_before + 1
    assert dispatched[-1][1][0]["skip_transfer"] is True
    assert (9, 0) not in scheduler._pic_scatter_seg_recomputed

    slot_calls = 0

    def count_slots(*_):
        nonlocal slot_calls
        slot_calls += 1
        return sx.torch.tensor([0])

    monkeypatch.setattr(sx, "alloc_token_slots", count_slots)
    monkeypatch.setattr(
        sx, "_get_manager", lambda _: types.SimpleNamespace(agent=agent, kv_args=kv_args)
    )
    kv_args.kv_data_ptrs = [object()]
    scheduler.tree_cache._entries = {}
    pending_before = set(getattr(scheduler, "_pic_scatter_pending", {}))
    descriptor_fail_req = types.SimpleNamespace(
        pic_combine=[
            {
                "room": 10,
                "seg_index": 0,
                "worker_instance_id": 1,
                "combine_instance_id": 9,
                "is_local": False,
            }
        ],
        pic_segments=[(0, 2)], pic_segment_cacheable=[True],
        origin_input_ids=[11, 12],
    )
    sx.prealloc_and_push_handles(scheduler, descriptor_fail_req)

    assert slot_calls == 0
    assert len(dispatched) == dispatched_before + 2
    assert dispatched[-1][1][0]["skip_transfer"] is True
    assert set(scheduler._pic_scatter_pending) == pending_before


def test_prealloc_failure_releases_source_waiting_for_handle(monkeypatch):
    req = _make_req()
    seg_hash = segment_hash(req.origin_input_ids)
    source_entry = _Entry()
    source = _Sched(source_entry, seg_hash)
    sx.maybe_push_after_prefill(req, source)
    assert source_entry.lock_ref == 1
    home = types.SimpleNamespace(
        tree_cache=types.SimpleNamespace(_entries={}, segment_key=lambda req, span, **_: segment_hash(req.origin_input_ids[slice(*span)])),
        token_to_kv_pool_allocator=types.SimpleNamespace(
            get_kvcache=lambda: types.SimpleNamespace(
                get_contiguous_buf_infos=lambda: ([1], 0, [1])
            )
        ),
    )
    combine = types.SimpleNamespace(
        origin_input_ids=req.origin_input_ids, pic_segments=[(0, 4)], pic_segment_cacheable=[True],
        pic_combine=[dict(room=42, seg_index=0, worker_instance_id=7,
                          combine_instance_id=99, is_local=False)],
    )
    monkeypatch.setattr(sx, "_get_manager", lambda _: types.SimpleNamespace(
        agent=types.SimpleNamespace(get_agent_metadata=lambda: b"metadata"),
        kv_args=types.SimpleNamespace(gpu_id=0, kv_data_ptrs=[1], kv_item_lens=[1],
            num_draft_entries=0, state_types=[])))
    monkeypatch.setattr(sx, "get_parallel", lambda: types.SimpleNamespace(attn_tp_rank=0))

    def oom(*args):
        raise RuntimeError("insufficient destination KV")

    def deliver(_, worker, handles):
        assert worker == 7
        for handle in handles:
            assert handle["skip_transfer"] and "dst_kv_indices" not in handle
            source._pic_scatter_handles[(handle["room"], handle["seg_index"])] = types.SimpleNamespace(**handle)

    monkeypatch.setattr(sx, "_alloc_dst", oom)
    monkeypatch.setattr(sx, "_dispatch_envelope", deliver)
    sx.prealloc_and_push_handles(home, combine)
    sx.try_push_pending(source)
    assert combine.pic_combine == []
    assert source_entry.lock_ref == 0
    assert source._pic_push_pending == []



@pytest.mark.parametrize("setting,skip", [(None, True), ("1", True), ("0", False)])
def test_prealloc_existing_remote_entry_respects_skip_transfer(
    monkeypatch, caplog, setting, skip, home_rank
):
    caplog.set_level("INFO", logger=sx.__name__)
    if setting is None:
        monkeypatch.delenv("PIC_SKIP_TRANSFER", raising=False)
    else:
        monkeypatch.setenv("PIC_SKIP_TRANSFER", setting)
    remote_hash = segment_hash([1, 2])
    local_hash = segment_hash([3, 4])
    remote_entry, local_entry = _Entry(), _Entry()
    inflight = []
    kv_pool = types.SimpleNamespace(
        get_contiguous_buf_infos=lambda: ([11], 0, [12]),
        get_state_buf_infos=lambda: ([13], 0, [14]),
        get_state_dim_per_tensor=lambda: [15],
    )
    scheduler = types.SimpleNamespace(
        tree_cache=types.SimpleNamespace(
            _entries={remote_hash: remote_entry, local_hash: local_entry},
            segment_key=lambda req, span, **_: segment_hash(req.origin_input_ids[slice(*span)]),
            add_inflight=lambda *counts: inflight.append(counts),
        ),
        token_to_kv_pool_allocator=types.SimpleNamespace(get_kvcache=lambda: kv_pool),
        req_to_token_pool=types.SimpleNamespace(mamba_allocator=object()),
    )
    monkeypatch.setattr(
        sx, "_get_manager", lambda _: types.SimpleNamespace(
            agent=types.SimpleNamespace(get_agent_metadata=lambda: b"metadata"),
            kv_args=types.SimpleNamespace(gpu_id=0, kv_data_ptrs=[11], kv_item_lens=[12],
                num_draft_entries=0, state_types=[sx.StateType.MAMBA],
                state_data_ptrs=[[13]], state_item_lens=[[14]], state_dim_per_tensor=[[15]]),
        )
    )
    kv_slots = iter([sx.torch.tensor([31, 32]), sx.torch.tensor([33, 34])])
    mamba_slots = iter([21, 22])
    monkeypatch.setattr(sx, "alloc_token_slots", lambda *_: next(kv_slots))
    monkeypatch.setattr(sx, "_alloc_one_mamba", lambda *_: next(mamba_slots))
    req = types.SimpleNamespace(
        pic_combine=[
            {
                "room": 42,
                "seg_index": 0,
                "worker_instance_id": 1,
                "combine_instance_id": 9,
                "is_local": False,
            },
            {"room": 42, "seg_index": 1, "is_local": True},
        ],
        pic_segments=[(0, 2), (2, 4)], pic_segment_cacheable=[True, True],
        origin_input_ids=[1, 2, 3, 4],
    )

    sx.prealloc_and_push_handles(scheduler, req)

    assert len(scheduler._pic_out_queue) == 1
    envelope = scheduler._pic_out_queue[0]
    assert envelope.target_instance_id == 1
    assert len(envelope.handles) == 1
    handle = envelope.handles[0]
    assert handle.get("skip_transfer", False) is skip
    assert handle["segment_cache_key"] == remote_hash.hex()
    assert handle["home_tp_rank"] == 0
    assert local_entry.lock_ref == 1
    assert sx.combine_ready(scheduler, req, [remote_hash, local_hash]) is skip
    if skip:
        assert remote_entry.lock_ref == 1
        assert req._pic_combine_hold_hashes == [remote_hash, local_hash]
        assert not getattr(scheduler, "_pic_scatter_pending", {})
        assert inflight == []
        assert "dst_kv_indices" not in handle
        source_entry = _Entry()
        source = types.SimpleNamespace(
            tree_cache=types.SimpleNamespace(_entries={remote_hash: source_entry}),
            _pic_push_recomputed={(42, 0): False},
        )
        monkeypatch.setattr(sx, "_attn_tp_gt1", lambda _: False)
        monkeypatch.setattr(sx, "_fire_write", lambda *_: pytest.fail("skip must not submit DMA"))
        monkeypatch.setattr(sx, "_terminal_without_dma", lambda *_: pytest.fail("compatible skip rejected"))
        sx._start_write(source, types.SimpleNamespace(**handle), source_entry, 42, 0, remote_hash, 9)
        assert source_entry.lock_ref == 0
        assert source._pic_push_recomputed == {}
        assert not getattr(source, "_pic_write_inflight", [])
    else:
        assert remote_entry.lock_ref == 0
        assert req._pic_combine_hold_hashes == [local_hash]
        assert inflight == [(2, 1)]
        pending = scheduler._pic_scatter_pending[(42, 0)]
        assert pending["kv_slots"].tolist() == [31, 32]
        assert pending["mamba_slot"] == 21
        assert pending["combine_hold_hashes"] is req._pic_combine_hold_hashes
        assert handle["agent_meta_b64"] == "bWV0YWRhdGE="
        assert handle["dst_kv_indices"] == [31, 32]
        assert handle["dst_state_indices"] == [21]
        assert handle["notif_kv"] == "42|0|kv"
        assert handle["notif_mamba"] == "42|0|mamba"

    sx.release_combine_holds(scheduler, req)
    assert remote_entry.lock_ref == local_entry.lock_ref == 0

    # A live worker keeps its resolved flag, including across later requests.
    monkeypatch.setenv("PIC_SKIP_TRANSFER", "0" if skip else "1")
    later_req = types.SimpleNamespace(
        pic_combine=[dict(req.pic_combine[0], room=43)],
        pic_segments=req.pic_segments, pic_segment_cacheable=req.pic_segment_cacheable,
        origin_input_ids=req.origin_input_ids,
    )
    sx.prealloc_and_push_handles(scheduler, later_req)
    assert len(scheduler._pic_out_queue) == 2
    assert scheduler._pic_out_queue[-1].handles[0].get("skip_transfer", False) is skip
    assert [message for message in caplog.messages if "PIC_SKIP_TRANSFER=" in message] == [
        f"PIC scatter config: PIC_SKIP_TRANSFER={int(skip)}"
    ]


@pytest.mark.parametrize("missing", [False, True])
@pytest.mark.parametrize("peer_missing", [False, True])
def test_inline_home_hit_pins_on_arrival_or_recomputes_all_shards(monkeypatch, missing, peer_missing):
    from sglang.srt.disaggregation.utils import DisaggregationMode
    import torch.distributed as dist

    seg_hash = segment_hash([1, 2])
    entry = types.SimpleNamespace(lock_ref=0, last_access_time=-1, hit_count=0)
    item = dict(room=70, seg_index=0, worker_instance_id=9,
                combine_instance_id=9, is_local=True, inline_local=True)
    req = types.SimpleNamespace(pic_combine=[item], pic_segments=[(0, 2)],
                                pic_segment_cacheable=[True], origin_input_ids=[1, 2])
    scheduler = types.SimpleNamespace(
        tree_cache=types.SimpleNamespace(_entries={} if missing else {seg_hash: entry},
            segment_key=lambda *_args, **_kwargs: seg_hash),
        disaggregation_mode=DisaggregationMode.PREFILL, attn_tp_cpu_group="tp",
    )
    from nebula.integrations.sglang.cache.picache import PICache
    scheduler.tree_cache._hicache_controller = None
    scheduler.tree_cache._pic_inc_hit_count = types.MethodType(
        PICache._pic_inc_hit_count, scheduler.tree_cache)
    monkeypatch.setattr(sx, "_attn_tp_gt1", lambda _: True)
    monkeypatch.setattr(sx, "_dispatch_envelope", lambda *_: pytest.fail("inline hit sends no RPC"))
    reductions = []

    def reduce(tensor, op, group):
        reductions.append(tensor.tolist())
        # The hit must already be held when TP agreement takes place.
        assert entry.lock_ref == (0 if missing else 1)
        if peer_missing:
            tensor[1] = 1

    monkeypatch.setattr(dist, "all_reduce", reduce)
    sx.prealloc_and_push_handles(scheduler, req)
    assert reductions == [[0, int(missing)]], "reuse the existing allocation collective"
    recompute = missing or peer_missing
    assert req.pic_combine == ([] if recompute else [item])
    assert getattr(req, "_pic_recompute_segments", set()) == ({0} if recompute else set())
    assert entry.lock_ref == (0 if recompute else 1)
    assert req._pic_combine_hold_hashes == ([] if recompute else [seg_hash])
    assert getattr(req, "_pic_inline_recompute_spans", set()) == ({(0, 2)} if recompute else set())
    assert not getattr(scheduler, "_pic_local_hold_claims", {})
    if not recompute:
        assert sx.combine_ready(scheduler, req, [seg_hash])
        # Re-entering admission does not acquire a second hold.
        sx.prealloc_and_push_handles(scheduler, req)
        assert entry.lock_ref == 1
    sx.cleanup_aborted_combine(scheduler, req)
    sx.cleanup_aborted_combine(scheduler, req)
    assert entry.lock_ref == 0


@pytest.mark.parametrize("missing", [False, True])
@pytest.mark.parametrize("allocation_fails", [False, True])
def test_inline_hit_keeps_remote_leg_and_allocation_failure_notifies_source(monkeypatch, missing, allocation_fails):
    seg_hash = segment_hash([1, 2])
    entry = types.SimpleNamespace(lock_ref=0, last_access_time=-1, hit_count=0)
    local = dict(room=70, seg_index=0, worker_instance_id=9,
                 combine_instance_id=9, is_local=True, inline_local=True)
    remote = dict(room=71, seg_index=1, worker_instance_id=2,
                  combine_instance_id=9, is_local=False)
    req = types.SimpleNamespace(pic_combine=[local, remote], pic_segments=[(0, 2), (2, 4)],
                                pic_segment_cacheable=[True, True], origin_input_ids=[1, 2, 3, 4])
    kv_pool = types.SimpleNamespace(get_contiguous_buf_infos=lambda: ([11], 0, [12]))
    scheduler = types.SimpleNamespace(
        tree_cache=types.SimpleNamespace(_entries={} if missing else {seg_hash: entry},
            segment_key=lambda req, span, **_: segment_hash(req.origin_input_ids[slice(*span)])),
        token_to_kv_pool_allocator=types.SimpleNamespace(get_kvcache=lambda: kv_pool),
    )
    from nebula.integrations.sglang.cache.picache import PICache
    scheduler.tree_cache._hicache_controller = None
    scheduler.tree_cache._pic_inc_hit_count = types.MethodType(
        PICache._pic_inc_hit_count, scheduler.tree_cache)
    monkeypatch.setattr(sx, "_attn_tp_gt1", lambda _: False)
    monkeypatch.setattr(sx, "get_parallel", lambda: types.SimpleNamespace(attn_tp_rank=0))
    monkeypatch.setattr(sx, "_get_manager", lambda _: types.SimpleNamespace(
        agent=types.SimpleNamespace(get_agent_metadata=lambda: b"metadata"),
        kv_args=types.SimpleNamespace(gpu_id=0, kv_data_ptrs=[11], kv_item_lens=[12],
            num_draft_entries=0, state_types=[])))
    dispatched = []
    monkeypatch.setattr(sx, "_dispatch_envelope", lambda _, worker, handles: dispatched.append((worker, handles)))

    def allocate(*args):
        assert entry.lock_ref == (0 if missing else 1), "home entry was not pinned before allocation"
        if allocation_fails:
            raise RuntimeError("out of slots")
        return dict(room=71, seg_index=1, combine_instance_id=9)

    monkeypatch.setattr(sx, "_alloc_dst", allocate)
    sx.prealloc_and_push_handles(scheduler, req)
    assert len(dispatched) == 1 and dispatched[0][0] == 2
    assert bool(dispatched[0][1][0].get("skip_transfer")) is allocation_fails
    assert req.pic_combine == ([] if allocation_fails else [remote] if missing else [local, remote])
    assert getattr(req, "_pic_recompute_segments", set()) == (
        {0, 1} if allocation_fails else {0} if missing else set())
    assert entry.lock_ref == (0 if missing or allocation_fails else 1)
    sx.cleanup_aborted_combine(scheduler, req)
    assert entry.lock_ref == 0


def test_inline_home_hit_replays_original_access_once(monkeypatch):
    from nebula.integrations.sglang.cache.picache import PICache
    import sglang.srt.mem_cache.unified_cache.components.base as clock

    seg_hash = segment_hash([1, 2])
    entry = types.SimpleNamespace(lock_ref=0, last_access_time=-1, hit_count=0)
    cache = types.SimpleNamespace(_entries={seg_hash: entry},
        segment_key=lambda *_args, **_kwargs: seg_hash, _hicache_controller=None)
    cache._pic_inc_hit_count = types.MethodType(PICache._pic_inc_hit_count, cache)
    req = types.SimpleNamespace(pic_combine=[dict(room=70, seg_index=0,
        worker_instance_id=9, combine_instance_id=9, is_local=True, inline_local=True)],
        pic_segments=[(0, 2)], pic_segment_cacheable=[True], origin_input_ids=[1, 2])
    scheduler = types.SimpleNamespace(tree_cache=cache)
    ticks = []
    def tick():
        ticks.append(101)
        return 101
    monkeypatch.setattr(clock, "get_and_increase_time_counter", tick)
    monkeypatch.setattr(sx, "_attn_tp_gt1", lambda _: False)
    monkeypatch.setattr(sx, "_dispatch_envelope", lambda *_: pytest.fail("inline hit sends no RPC"))

    sx.prealloc_and_push_handles(scheduler, req)
    sx.prealloc_and_push_handles(scheduler, req)

    assert entry.lock_ref == 1
    assert entry.last_access_time == 101
    assert entry.hit_count == 1
    assert ticks == [101]
    sx.cleanup_aborted_combine(scheduler, req)
    assert entry.lock_ref == 0
