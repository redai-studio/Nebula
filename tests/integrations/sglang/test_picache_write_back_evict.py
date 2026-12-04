"""Write-back eviction reports slots after the demotion acknowledgment frees them."""

from types import SimpleNamespace
from unittest.mock import Mock

import pytest
import torch

from sglang.srt.mem_cache.base_prefix_cache import EvictParams
from nebula.integrations.sglang.cache.picache import PICache, SegmentEntry, acquire_segment_lock


class _FakeEvent:
    def __init__(self):
        self.synced = False

    def synchronize(self):
        self.synced = True


class _FakeAck:
    # mirrors HiCacheAck's finish_event field used by _pic_writing_check_sync.
    def __init__(self, event, node_id):
        self.finish_event = event
        self.node_ids = [node_id]


class _FakeController:
    """Minimal HybridCacheController stub: write() flushes inline (records a
    finish_event on the queue) and backfills mamba host indices, like the real
    controller.write(flush=True) path."""

    write_policy = "write_back"

    def __init__(self):
        self.ack_write_queue = []
        self._host = 0

    def write(self, device_indices, node_id=-1, extra_pools=None, flush=True):
        # allocate a fake host slot for the mamba PoolTransfer (backfill in place).
        for tr in extra_pools or []:
            self._host += 1
            tr.host_indices = torch.tensor([self._host], dtype=torch.int64)
        # flush=True -> record the write on the ack queue (finish_event to sync on).
        self.ack_write_queue.append(_FakeAck(_FakeEvent(), node_id))
        return torch.arange(len(device_indices), dtype=torch.int64) + 1000


class _FakeAllocator:
    device = "cpu"

    def __init__(self):
        self.freed = []

    def free(self, indices):
        self.freed.append(indices)


class _LRU:
    @staticmethod
    def get_priority(e):
        return e.last_access_time


def _make_picache():
    pic = object.__new__(PICache)
    pic._hicache_controller = _FakeController()
    pic.token_to_kv_pool_allocator = _FakeAllocator()
    pic.mamba_allocator = _FakeAllocator()
    pic.eviction_strategy = _LRU()
    pic._entries = {}
    pic._resident_full_tokens = pic._resident_mamba_slots = 0
    pic._locked_full_tokens = pic._locked_mamba_slots = 0
    pic._pic_pending = {}
    pic._early_loads = {}
    pic._pic_sentinel = -1000
    pic._replica_evict_first = False
    pic._host_lru = []
    pic.metrics_collector = None
    return pic


def _add_entry(pic, seg_hash, ntokens=4):
    e = SegmentEntry(
        seg_hash=seg_hash,
        full_kv_slots=torch.arange(ntokens, dtype=torch.int64),
        mamba_state_slot=42,
        token_ids=torch.arange(ntokens, dtype=torch.int64),
    )
    pic._store_entry(e)
    return e


def test_write_back_evict_reports_and_frees():
    pic = _make_picache()
    e = _add_entry(pic, b"seg0", ntokens=4)

    res = pic.evict(EvictParams(num_tokens=0, mamba_num=1))

    # Contract: evict() must report the mamba as actually reclaimed this round.
    assert res.mamba_num_evicted == 1, res.mamba_num_evicted
    assert res.num_tokens_evicted == 4, res.num_tokens_evicted
    # Device slots actually freed (KV + mamba), not just pinned in-flight.
    assert len(pic.mamba_allocator.freed) == 1, "device mamba slot not freed"
    assert len(pic.token_to_kv_pool_allocator.freed) == 1, "device KV slots not freed"
    # Entry survives host-only and its write pending is cleared (ack processed).
    assert e.full_kv_slots is None and e.mamba_state_slot is None
    assert e.host_value is not None and e.mamba_host_value is not None
    assert all(k != "write" for (_, k, _) in pic._pic_pending.values())
    assert any(x is e for x in pic._host_lru), "entry not on host-LRU"
    # The finish_event was synchronized before the device free (ordering safety).
    assert pic._hicache_controller.ack_write_queue[0].finish_event.synced


def test_write_back_evict_host_full_leaves_resident():
    # host full -> write returns None -> demote can't back up -> device stays
    # resident, evict reports 0 (no false reclaim). No _host_evict_one victim here.
    pic = _make_picache()
    pic._hicache_controller.write = lambda *a, **k: None
    pic._host_evict_one = lambda: False
    e = _add_entry(pic, b"seg1", ntokens=4)

    res = pic.evict(EvictParams(num_tokens=0, mamba_num=1))

    assert res.mamba_num_evicted == 0
    assert e.full_kv_slots is not None  # still device-resident
    assert len(pic.mamba_allocator.freed) == 0


def _evictable(e):
    # device-resident + a host copy present so, IF wrongly selected, _demote_or_drop
    # would take the host_value branch and free the device slots (what we guard).
    e.host_value = torch.arange(int(e.full_kv_slots.numel()), dtype=torch.int64) + 1000
    e.mamba_host_value = 7
    return e


def test_evict_skips_inflight_load_back():
    # Bug #2: an entry mid load-back has full_kv_slots rebound at submit but the
    # load DMA hasn't landed; evict() must NOT free those device slots (another req
    # would reuse a slot the load then overwrites). The "load" sentinel in
    # _pic_pending must exclude it from eviction.
    pic = _make_picache()
    e = _evictable(_add_entry(pic, b"segL", ntokens=4))
    pic._pic_pending[-501] = (e, "load", None)

    res = pic.evict(EvictParams(num_tokens=0, mamba_num=1))

    assert res.mamba_num_evicted == 0, "in-flight load-back entry was evicted"
    assert e.full_kv_slots is not None, "device slots freed under in-flight load"
    assert len(pic.mamba_allocator.freed) == 0
    assert len(pic.token_to_kv_pool_allocator.freed) == 0


def test_evict_skips_inflight_wt_backup():
    # Bug #3: a write-through backup sets host_value at submit but its DMA is
    # deferred to pic_drain_writes; evict() must NOT free the device source before
    # the backup reads it (dirty host copy). The "wt_backup" sentinel excludes it.
    pic = _make_picache()
    e = _evictable(_add_entry(pic, b"segW", ntokens=4))
    pic._pic_pending[-502] = (e, "wt_backup", None)

    res = pic.evict(EvictParams(num_tokens=0, mamba_num=1))

    assert res.mamba_num_evicted == 0, "entry with un-acked write-through was evicted"
    assert e.full_kv_slots is not None, "device source freed before backup drained"
    assert len(pic.mamba_allocator.freed) == 0
    assert len(pic.token_to_kv_pool_allocator.freed) == 0


def test_evict_selects_drained_entry():
    # Positive control: an entry with NO in-flight pending op IS evictable (so the
    # exclusion above isn't just disabling eviction wholesale).
    pic = _make_picache()
    e = _evictable(_add_entry(pic, b"segOK", ntokens=4))

    res = pic.evict(EvictParams(num_tokens=0, mamba_num=1))

    assert res.mamba_num_evicted == 1, "drained entry should be evictable"
    assert e.full_kv_slots is None, "device slots not freed for drained entry"


def _wire_load_back(pic, kv_base=500, mamba_slot=55):
    """Give the mock the two hooks _pic_host_load_back needs: a mamba device
    alloc (evict-retry short-circuits when alloc returns non-None) and a
    controller.load that returns fresh device KV slots (mamba alloc skipped —
    load-back passes both host+device on the MAMBA PoolTransfer)."""
    pic.mamba_allocator.alloc = lambda n: torch.tensor(
        [mamba_slot] * n, dtype=torch.int64
    )
    pic.mamba_allocator.available_size = lambda: 1
    pic.mamba_allocator.size = 1

    def _load(host_indices, node_id=-1, extra_pools=None):
        return torch.arange(len(host_indices), dtype=torch.int64) + kv_base

    pic._hicache_controller.load = _load


def test_demote_then_load_back_restores_device():
    # The demote->load-back loop at the picache wiring layer (complements the pool
    # bit-exact mover test): evict() demotes the segment to host (device freed,
    # entry host-only), then _pic_host_load_back rebinds fresh device KV + mamba
    # slots from the host copy and registers a "load" ack. Compose then reads the
    # rebound device slots, whose bit-exact restore is proven by the mamba host
    # round-trip test.
    pic = _make_picache()
    _wire_load_back(pic, mamba_slot=55)
    e = _add_entry(pic, b"seg0", ntokens=4)

    pic.evict(EvictParams(num_tokens=0, mamba_num=1))
    assert e.full_kv_slots is None and e.mamba_state_slot is None, "not demoted"
    assert e.host_value is not None and e.mamba_host_value is not None

    assert pic._pic_host_load_back(e) is True, "load-back should succeed"
    assert e.full_kv_slots is not None and int(e.full_kv_slots.numel()) == 4
    assert e.mamba_state_slot == 55, "mamba device slot not rebound"
    assert any(k == "load" for (_, k, _) in pic._pic_pending.values())


def test_load_back_device_full_stays_host():
    # Device KV pool full -> controller.load returns None -> load-back must free
    # the mamba device slot it reserved and leave the entry host-only (caller
    # treats it as a non-hit this round; never falls back to b=0).
    pic = _make_picache()
    _wire_load_back(pic, mamba_slot=55)
    pic._hicache_controller.load = lambda **k: None
    e = _add_entry(pic, b"seg0", ntokens=4)
    pic.evict(EvictParams(num_tokens=0, mamba_num=1))

    assert pic._pic_host_load_back(e) is False
    assert e.full_kv_slots is None, "entry should stay host-only when device full"
    assert any(
        f.tolist() == [55] for f in pic.mamba_allocator.freed
    ), "reserved mamba slot not freed on load-back abort"


@pytest.mark.parametrize("busy", [None, "admitted", "last_batch", "result", "transfer", "load_ack",
                                  "native_load"])
def test_rejected_last_batch_submits_queued_loads_without_waiting(monkeypatch, busy):
    from sglang.srt.disaggregation.utils import DisaggregationMode
    from sglang.srt.mem_cache.unified_radix_cache import UnifiedRadixCache
    from nebula.integrations.sglang.cache.uni_cache import UniCache
    from nebula.integrations.sglang.serving.admission import NebulaPrefillAdder, _reap_idle_host_load

    pic = _make_picache()
    entry = _evictable(_add_entry(pic, b"pending"))
    sentinel = pic._next_sentinel()
    pic._pic_pending[sentinel] = (entry, "load", None)
    slots = entry.full_kv_slots
    cc = pic._hicache_controller
    cc.load_queue = [SimpleNamespace(node_ids=[sentinel])]
    if busy == "native_load":
        cc.load_queue.append(SimpleNamespace(node_ids=[7]))
    cc.ack_load_queue = [object()] if busy == "load_ack" else []
    event = _FakeEvent()
    original_layers = Mock()
    cc.layer_done_counter = SimpleNamespace(events=[original_layers])
    cc.transfer_layer_id_max = 2
    monkeypatch.setattr("sglang.srt.managers.cache_controller.LayerLoadingEvent", lambda _: Mock())

    def submit():
        cc.load_queue.clear()
        cc.ack_load_queue.append(_FakeAck(event, sentinel))
        return 0

    cc.start_loading = Mock(side_effect=submit)
    cache = object.__new__(UniCache)
    cache.pic = pic
    cache.radix = object.__new__(UnifiedRadixCache)
    cache.radix.cache_controller = cc
    cache.radix.foreign_ack_handler = pic.try_hicache_ack
    cache.radix.metrics_collector = None
    req = SimpleNamespace()
    scheduler = SimpleNamespace(
        disaggregation_mode=DisaggregationMode.PREFILL,
        waiting_queue=[req], running_batch=SimpleNamespace(is_empty=lambda: True),
        last_batch=object() if busy == "last_batch" else None,
        result_queue=[object()] if busy == "result" else [],
        disagg_prefill_inflight_queue=[object()] if busy == "transfer" else [],
    )
    monkeypatch.setattr("sglang.srt.runtime_context.get_parallel", lambda: SimpleNamespace(pp_size=1))
    pic._pic_scheduler = lambda: scheduler
    adder = object.__new__(NebulaPrefillAdder)
    adder.tree_cache = cache
    adder.can_run_list = [object()] if busy == "admitted" else []
    assert pic.evictable_size() == 0
    adder._release_waiting_combine_holds(req)
    assert scheduler.waiting_queue == [req] and entry.full_kv_slots is slots
    assert not event.synced
    assert pic.evictable_size() == 0  # asynchronous destination remains pinned
    assert cc.start_loading.call_count == int(busy is None)
    if busy is None:
        assert cc.layer_done_counter.events[0] is not original_layers
        assert pic._early_loads[sentinel] is original_layers
        assert not cc.ack_load_queue
        _reap_idle_host_load(pic, peers_ready=False)
        assert sentinel in pic._pic_pending and pic.evictable_size() == 0
        _reap_idle_host_load(pic, peers_ready=True)
        assert not event.synced and sentinel not in pic._early_loads
        assert pic.evictable_size() == slots.numel()



@pytest.mark.parametrize("remains_parked,final_scatter", [(False, False), (True, False), (True, True)])
def test_parked_host_reload_requires_its_remote_handle(monkeypatch, remains_parked, final_scatter):
    from nebula.integrations.sglang.serving.control_plane import mark_remote_handles
    from nebula.integrations.sglang.serving.messages import PicScatterEnvelopeOut
    from nebula.integrations.sglang.transfer import scatter_xfer
    from sglang.srt.disaggregation.utils import DisaggregationMode
    from .test_scatter_hit_enqueue import _make_scheduler

    pic = _make_picache()
    entry = _evictable(_add_entry(pic, b"local"))
    pic._set_device_slots(entry, None, None)
    acquire_segment_lock(pic, entry)
    holds = [entry.seg_hash]
    remote = {"room": 8, "seg_index": 1}
    req = SimpleNamespace(bootstrap_room=8, pic_combine=[remote], _pic_combine_hold_hashes=holds)
    info = {"combine_hold_hashes": holds}
    scheduler = _make_scheduler()
    scheduler.device = "cuda"
    scheduler.disaggregation_mode = DisaggregationMode.PREFILL
    scheduler.tree_cache.pic = pic
    scheduler._pic_combine_parked = [{"req": req}]
    scheduler._pic_scatter_pending = {(8, 1): info}

    def drain(s):
        # The remote notification may have arrived since the ready batch was built.
        if not remains_parked and result.copy_done is not None:
            s._pic_combine_parked.clear()

    monkeypatch.setattr(scatter_xfer, "try_push_pending", lambda _: None)
    monkeypatch.setattr(scatter_xfer, "drain_transfers", drain)
    adder = SimpleNamespace(can_run_list=[object()], is_hybrid_swa=False, _mamba_slot_cost=2,
                            memory_budget=SimpleNamespace(total_offset=5, current_offset=2))
    pic._pic_scheduler, pic._pic_prefill_adder = lambda: scheduler, lambda: adder
    monkeypatch.setattr("sglang.srt.runtime_context.get_parallel", lambda: SimpleNamespace(
        tp_size=1, pp_size=1, dp_size=1, attn_cp_size=1, dcp_size=1))
    reserve = Mock(return_value=None)
    monkeypatch.setattr(pic, "_reserve_host_hit", reserve)
    budget = Mock(return_value=(12, 1))
    monkeypatch.setattr(pic, "_host_reload_budget", budget)

    pic.stage_home_hits()
    budget.assert_not_called()
    mark_remote_handles(scheduler, [PicScatterEnvelopeOut(
        target_instance_id=2, handles=[dict(remote, dst_kv_indices=[7])])])
    info["combine_hold_hashes"] = holds.copy()  # recycled room, different owner
    pic.stage_home_hits()
    budget.assert_not_called()
    info["combine_hold_hashes"] = holds
    adder.is_hybrid_swa = True
    pic.stage_home_hits()
    budget.assert_not_called()
    adder.is_hybrid_swa = False
    pic.stage_home_hits()
    budget.assert_called_once()
    reserve.assert_not_called()  # a ready batch still has to launch
    result = SimpleNamespace(copy_done=None, delay_sample_func=None)
    earlier = SimpleNamespace(inflight_middle_chunks=0, pending_bootstrap=False)
    scheduler.result_queue = [(SimpleNamespace(reqs=[earlier]), result)]
    scheduler._pic_drain()
    reserve.assert_not_called()  # don't delay the ready batch's result copy
    result.copy_done = object()
    scheduler._pic_drain()
    reserve.assert_not_called()  # an ordinary result still needs its PD indices
    if final_scatter:
        earlier.pic_scatter_single_seg = True
        earlier.pending_bootstrap = True  # final scatter has no PD send
        earlier.inflight_middle_chunks = 1
        scheduler._pic_drain()
        reserve.assert_not_called()
        earlier.inflight_middle_chunks = 0
    else:
        earlier._pic_pd_transfer_indices = (object(), None)
    transfer = SimpleNamespace(pending_bootstrap=True)
    scheduler.disagg_prefill_inflight_queue = [transfer]
    scheduler._pic_drain()
    reserve.assert_not_called()  # a previous request has not sent its pages yet
    transfer.pending_bootstrap = False
    scheduler._pic_drain()
    assert reserve.call_count == int(remains_parked)


@pytest.mark.parametrize("case", ["completed", "copy_error", "reserved"])
def test_parked_host_reload_async_ownership(monkeypatch, case):
    from nebula.integrations.sglang.transfer import scatter_xfer
    from .test_fire_write_host_branch import _RecordingManager, _handle, _make_scheduler
    pic = _make_picache()
    _wire_load_back(pic)
    entry = _evictable(_add_entry(pic, b"parked"))
    pic._set_device_slots(entry, None, None)
    kv = pic.token_to_kv_pool_allocator
    state = pic.mamba_allocator
    kv.page_size = 1
    kv.available_size = lambda: 12
    kv.alloc = Mock(return_value=torch.arange(4))
    kv.set_hicache_transfer_done_event = Mock()
    cc = pic._hicache_controller
    cc.mem_pool_device_allocator = kv
    cc.load_fence_stream = None
    cc.transfer_layer_id_max = 2
    cc._move_op_indices = lambda op: (op,)
    cc._l2_load_transfers = lambda op: op.pool_transfers
    budget = SimpleNamespace(current_offset=0, total_offset=8 if case == "reserved" else 0,
                             remaining_current=12, remaining_total=12)
    adder = SimpleNamespace(memory_budget=budget, _mamba_slot_cost=2, can_run_list=[object()],
                            _pic_request_mamba_slots=lambda req: 0)

    pic._pic_prefill_adder = lambda: adder

    def attempt(_scheduler):
        tokens, slots = pic._host_reload_budget(adder, True)
        reload = pic._reserve_host_hit(entry, tokens, slots, adder._mamba_slot_cost,
                                       budget.total_offset)
        return {(9, entry.seg_hash): reload} if reload is not None else {}

    monkeypatch.setattr(pic, "reserve_home_hits", attempt)

    def before_completion():
        assert entry.full_kv_slots is None and entry.mamba_state_slot is None
        assert not kv.freed and not state.freed

    cc.ack_load_queue = []
    stream = SimpleNamespace(synchronize=Mock(side_effect=before_completion))
    finish_event = Mock()
    finish_event.query.return_value = False
    finish_event.synchronize.side_effect = AssertionError("scheduler blocked on early H2D")
    layers = Mock()
    layers.finish_event = finish_event
    monkeypatch.setattr("sglang.srt.managers.cache_controller.LayerLoadingEvent", lambda _: layers)

    def submit_copy(transfers, *, on_layer_done, transfer_layer_id_max, **kwargs):
        before_completion()
        if case == "copy_error":
            raise RuntimeError("copy failed")
        for layer in range(transfer_layer_id_max):
            on_layer_done(layer)
        return SimpleNamespace(start_event=layers.start_event, finish_event=finish_event,
                               timing_enabled=False)

    submit = Mock(side_effect=submit_copy)
    cc.l2_transfer_engine = SimpleNamespace(host_to_device_stream=stream, submit_host_to_device=submit)
    if case == "copy_error":
        with pytest.raises(RuntimeError, match="copy failed"):
            pic.submit_parked_home_hits(SimpleNamespace())
        stream.synchronize.assert_called_once()
        assert [slots.tolist() for slots in kv.freed] == [[0, 1, 2, 3]]
        assert [slots.tolist() for slots in state.freed] == [[55]]
        assert entry.full_kv_slots is None and entry.mamba_state_slot is None
    elif case == "reserved":
        pic.submit_parked_home_hits(SimpleNamespace())
        kv.alloc.assert_not_called()
        submit.assert_not_called()
    else:
        pic.submit_parked_home_hits(SimpleNamespace())
        assert entry.full_kv_slots.tolist() == [0, 1, 2, 3]
        assert entry.mamba_state_slot == 55
        assert not kv.freed and not state.freed
        stream.synchronize.assert_not_called()
        assert [c.args for c in layers.complete.call_args_list] == [(0,), (1,)]
        (ack,) = cc.ack_load_queue
        (load_id,) = ack.node_ids
        assert entry.full_kv_slots._pic_load_ack == load_id
        assert pic.early_load_consumer(-1) == -1  # unrelated batch
        adder.can_run_list = [SimpleNamespace(pic_segment_entries={entry.seg_hash: entry})]
        assert pic.early_load_consumer(-1) is layers
        assert pic.early_load_consumer(0) == 0  # newer native load on the same stream

        # A pending H2D must affect neither combine readiness nor Host sends.
        mgr = _RecordingManager()
        sched = _make_scheduler(mgr)
        sched.tree_cache = pic
        remote = (3, 1)
        req = SimpleNamespace(pic_combine=[{"room": remote[0], "seg_index": remote[1]}])
        sched._pic_scatter_pending = {remote: {}}
        assert not scatter_xfer.combine_ready(sched, req, [entry.seg_hash])
        sched._pic_scatter_pending.clear()
        assert scatter_xfer.combine_ready(sched, req, [entry.seg_hash])
        handle = _handle()
        handle.segment_cache_key = entry.seg_hash.hex()
        scatter_xfer._start_write(sched, handle, entry, 9, 0, entry.seg_hash)
        assert [c[1] for c in mgr.calls] == ["DRAM", "DRAM"]
        assert mgr.calls[0][3]["prefill_data_indices"].tolist() == entry.host_value.tolist()
        assert mgr.calls[1][2][1] == [entry.mamba_host_value]

        (write,) = sched._pic_write_inflight
        host_pin = write["host_xfer_sentinel"]
        assert host_pin in pic._pic_pending and load_id in pic._pic_pending
        pic.on_hicache_ack(load_id)
        assert host_pin in pic._pic_pending
        scatter_xfer._reap_inflight(sched, sched._pic_write_inflight, write)
        assert not pic._pic_pending


@pytest.mark.parametrize("peer", ["ready", "no_capacity", "copy_error",
                                  "local_demand_load", "peer_demand_load"])
def test_tp_reload_publishes_only_after_all_shards_submit(monkeypatch, peer):
    pic = _make_picache()
    entry = _evictable(_add_entry(pic, b"local"))
    pic._set_device_slots(entry, None, None)
    acquire_segment_lock(pic, entry)
    holds = [entry.seg_hash]
    req = SimpleNamespace(bootstrap_room=5, pic_combine=[{"room": 8, "seg_index": 1}],
                          _pic_combine_hold_hashes=holds)
    sched = SimpleNamespace(device="cuda", _pic_combine_parked=[{"req": req}],
                            _pic_scatter_pending={(8, 1): dict(
                                combine_hold_hashes=holds, _pic_sent_to_rpc=True)})
    _wire_load_back(pic)
    kv = pic.token_to_kv_pool_allocator
    kv.page_size = 1
    kv.alloc = Mock(return_value=torch.arange(4))
    kv.available_size = lambda: 12
    pic._hicache_controller.mem_pool_device_allocator = kv
    budget = SimpleNamespace(current_offset=0, total_offset=1, remaining_current=12, remaining_total=11)
    adder = SimpleNamespace(can_run_list=[object()], is_hybrid_swa=False, memory_budget=budget,
                            _mamba_slot_cost=2, _pic_request_mamba_slots=lambda _: 0)
    pic._pic_scheduler, pic._pic_prefill_adder = lambda: sched, lambda: adder
    monkeypatch.setattr("sglang.srt.runtime_context.get_parallel", lambda: SimpleNamespace(
        tp_size=2, pp_size=1, dp_size=1, attn_cp_size=1, dcp_size=1))

    pic.stage_home_hits()
    kv.alloc.assert_not_called()
    reserved = pic.reserve_home_hits(sched)
    key = (5, b"local")
    assert set(reserved) == {key}
    assert not pic.reserve_home_hits(sched)  # admission intent is consumed once
    event = Mock()
    cc = pic._hicache_controller
    cc.ack_load_queue = []

    def record_submission(reload):
        reload.layers = Mock()
        reload.completion = SimpleNamespace(
            start_event=Mock(), finish_event=event, timing_enabled=False)
        reload.safe_to_free = False

    copy = Mock(side_effect=record_submission)
    monkeypatch.setattr(pic, "_copy_host_hit", copy)
    demand_kv = None
    if peer == "local_demand_load":
        # Another room was released in this tick. Its storage prefetch matched
        # this shared segment and the ordinary controller load now owns it.
        adder._can_load_pic_host = lambda *args: True
        pic.mamba_allocator.alloc = lambda n: torch.tensor([66])
        assert pic._pic_host_load_back(entry)
        demand_kv = entry.full_kv_slots

    def vote(status, **kwargs):
        if not copy.called:
            assert status.tolist() == [int(peer == "local_demand_load")]
            if peer == "peer_demand_load":
                status[0] = 1
        else:
            assert entry.full_kv_slots is None and entry.mamba_state_slot is None
            assert not kv.freed and not pic.mamba_allocator.freed
            assert not cc.ack_load_queue  # publication follows the submission vote
            copy.assert_called_once_with(reserved[key])
            if peer == "copy_error":
                status[0] = 1

    reduce = Mock(side_effect=vote)
    monkeypatch.setattr(torch.distributed, "all_reduce", reduce)
    if peer == "copy_error":
        with pytest.raises(RuntimeError, match="failed on a TP shard"):
            pic.finish_tp_home_hits(reserved, [key], "tp")
    else:
        pic.finish_tp_home_hits(reserved, [] if peer == "no_capacity" else [key], "tp")
    if peer == "no_capacity":
        copy.assert_not_called()
        reduce.assert_not_called()
    if peer in ("local_demand_load", "peer_demand_load"):
        copy.assert_not_called()
    assert event.synchronize.call_count == int(peer == "copy_error")
    if peer == "ready":
        assert entry.full_kv_slots is reserved[key].kv and entry.mamba_state_slot == 55
        assert not kv.freed and not pic.mamba_allocator.freed
        assert entry.full_kv_slots._pic_load_ack in pic._pic_pending
    else:
        assert not cc.ack_load_queue
        assert entry.full_kv_slots is demand_kv
        if peer == "local_demand_load":
            assert entry.mamba_state_slot == 66 and demand_kv._pic_load_ack in pic._pic_pending
        else:
            assert entry.mamba_state_slot is None
        assert [slots.tolist() for slots in kv.freed] == [[0, 1, 2, 3]]
        assert [slots.tolist() for slots in pic.mamba_allocator.freed] == [[55]]


if __name__ == "__main__":
    test_write_back_evict_reports_and_frees()
    test_write_back_evict_host_full_leaves_resident()
    test_evict_skips_inflight_load_back()
    test_evict_skips_inflight_wt_backup()
    test_evict_selects_drained_entry()
    test_demote_then_load_back_restores_device()
    test_load_back_device_full_stays_host()
    print("OK: write_back evict reports truthful reclaim + frees device")
    print("OK: evict skips in-flight load-back / wt_backup, evicts drained")
    print("OK: demote->load-back restores device; device-full stays host")
