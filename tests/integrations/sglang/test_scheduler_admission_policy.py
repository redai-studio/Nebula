"""Scatter single-flight checks must not defer requests that already own state."""
from types import SimpleNamespace

import pytest

from nebula.integrations.sglang.serving.scheduler import NebulaSchedulerMixin
from nebula.integrations.sglang.cache.prefix_keys import segment_cache_key
from nebula.integrations.sglang.serving.segments import segment_hash


def test_scatter_admission_preserves_owner_and_dummy_boundaries():
    scheduler = NebulaSchedulerMixin()
    req = SimpleNamespace(
        pic_scatter_single_seg=True, origin_input_ids=[1,2],
        pic_segments=[(0,2)],pic_segment_cacheable=[True],
        pic_segment_roles=['chunk'],
        kv=SimpleNamespace(req_pool_idx=None, mamba_pool_idx=None), prefix_len=0,
    )
    scheduler.tree_cache = SimpleNamespace(segment_key=lambda req,span:segment_cache_key(req,span,dummy_ids=(99,)))
    key = segment_cache_key(req,(0,2),dummy_ids=(99,))
    assert scheduler._pic_check_scatter_admission(req, None) == (None, False)
    assert scheduler._pic_check_scatter_admission(req, set()) == (key, False)
    assert scheduler._pic_check_scatter_admission(req, {key}) == (key, True)
    req.kv.req_pool_idx = 0
    assert scheduler._pic_check_scatter_admission(req, {key}) == (key, False)
    req.pic_scatter_single_seg = False
    assert scheduler._pic_check_scatter_admission(req, {key}) == (None, False)


def test_prefill_admission_reserves_pic_snapshots_and_releases_unused_group(monkeypatch):
    from contextlib import nullcontext

    import nebula.integrations.sglang.serving.admission as admission
    from nebula.integrations.sglang.plugin import _get_prefill_adder_class
    from sglang.srt.managers.schedule_policy import AddReqResult, PrefillAdder
    from sglang.srt.mem_cache.allocator.mamba import MambaSlotAllocator

    def admit(adder, req, has_chunked_req, truncation_align_size):
        adder.can_run_list.append(req)
        return AddReqResult.CONTINUE

    monkeypatch.setattr(PrefillAdder, "add_one_req", admit)
    monkeypatch.setattr(admission, "get_server_args",
                        lambda: SimpleNamespace(pic_segment_min_tokens=-1))
    allocator = MambaSlotAllocator(5, "cpu")
    allocator.alloc_group_begin(4)
    scheduler = SimpleNamespace(server_args=SimpleNamespace(pic_enable=True))
    cls = _get_prefill_adder_class(lambda _: PrefillAdder, scheduler)
    adder = cls.__new__(cls)
    adder.can_run_list = []
    adder.rem_input_tokens = 100000
    adder.tree_cache = SimpleNamespace(
        dummy_token_ids=(),
        req_to_token_pool=SimpleNamespace(mamba_allocator=allocator, mamba_initial_tracking_slots=0),
        mamba_evictable_size=lambda: 0,
        algorithm=SimpleNamespace(settings=SimpleNamespace(position_correction=False,recompute_positions=False,dummy_tokens=0,correction_kind=None)),
    )
    adder._lock_node = lambda *args, **kwargs: nullcontext()

    def request():
        return SimpleNamespace(
            last_node=None, pic_segments=[(0, 2), (2, 4), (4, 5)],
            pic_miss_segments=[(0, 2), (2, 4), (4, 5)], pic_segment_cacheable=[True, True, False],
            kv=SimpleNamespace(holds_mamba=False, mamba_ping_pong_track_buffer=None),
        )

    args = dict(has_chunked_req=False, truncation_align_size=None)
    adder._mamba_slot_cost = 10
    assert adder._mamba_gap_budget_for_req(request()) == 30
    assert adder.add_one_req(request(), **args) == AddReqResult.CONTINUE
    assert adder.add_one_req(request(), **args) == AddReqResult.NO_TOKEN
    assert len(adder.can_run_list) == 1
    assert allocator.available_size() == 5


def test_prefill_retirement_preserves_transfer_and_rebilling_order():
    from unittest.mock import Mock, patch

    scheduler = NebulaSchedulerMixin()
    scatter = SimpleNamespace(
        pic_scatter_single_seg=True, origin_input_ids=[1,2],
    )
    scheduler.tree_cache = SimpleNamespace(segment_key=lambda req,span:segment_hash(req.origin_input_ids[span[0]:span[1]]))
    with patch("nebula.integrations.sglang.transfer.scatter_xfer.pic_scatter_retire") as retire:
        assert scheduler._pic_finish_disagg_prefill(scatter) is True
    retire.assert_called_once_with(scheduler, scatter, segment_hash([1, 2]), recomputed=True)
    combine = SimpleNamespace(is_pic_combine=True, cached_tokens=-1)
    order = Mock()
    with (
        patch("nebula.integrations.sglang.serving.control_plane.emit_pic_compute_done_once", order.done),
        patch.multiple(
            "nebula.integrations.sglang.transfer.scatter_xfer",
            release_combine_holds=order.release, pic_combine_cached_tokens=order.count,
        ),
    ):
        order.count.return_value = 13
        assert scheduler._pic_finish_disagg_prefill(combine) is False
    assert [call[0] for call in order.mock_calls] == ["done", "release", "count"]
    assert combine.cached_tokens == 13
    assert scheduler._pic_finish_disagg_prefill(SimpleNamespace()) is False


def test_forward_marker_queue_keeps_original_cuda_events():
    scheduler = NebulaSchedulerMixin()
    result = SimpleNamespace(fpm_start_event=object(), fpm_end_event=object())
    req = SimpleNamespace(
        pic_scatter_meta={"scatter_room": 7, "seg_index": 2},
        origin_input_ids=[99, 1, 2], rid="segment",
    )
    batch = SimpleNamespace(reqs=[req], forward_iter=5)
    metadata = []
    from nebula.integrations.sglang.diagnostics.pic_perf import queue_forward_events, record_forward_metadata

    record_forward_metadata(req, metadata)
    assert metadata == [dict(type="scatter", room=7, seg=2,
                             segh=segment_hash([99, 1, 2]).hex(), rid="segment")]
    queue_forward_events(scheduler, batch, result, metadata)
    assert scheduler._pic_fwd_pending.popleft() == (
        result.fpm_start_event, result.fpm_end_event, 5, 1, metadata,
    )
    queue_forward_events(scheduler, batch, result, [])
    assert not scheduler._pic_fwd_pending


@pytest.mark.parametrize("unified", [False, True])
def test_temporary_node_locks_preserve_request_segment_locks(unified):
    from unittest.mock import Mock, call

    from nebula.integrations.sglang.cache.picache import PICache
    from nebula.integrations.sglang.cache.uni_cache import UniCache
    from sglang.srt.managers.schedule_policy import PrefillAdder

    from nebula.integrations.sglang.serving.request import init_request_state

    entry = SimpleNamespace(seg_hash=b"seg", lock_ref=0)
    pic = PICache.__new__(PICache)
    pic._entries = {}
    node = 7 if unified else None
    req = SimpleNamespace(last_node=node)
    init_request_state(req)
    req.pic_segment_entries = {entry.seg_hash: entry}
    native_locks = []
    if unified:
        cache = UniCache.__new__(UniCache)
        cache.pic = pic
        cache.radix = SimpleNamespace(
            lock=lambda node: native_locks.append(node) or len(native_locks),
            unlock=Mock(),
            inc_lock_ref=Mock(return_value=SimpleNamespace(to_dec_params=lambda: object())),
            dec_lock_ref=Mock(),
        )
    else:
        cache = pic
    adder = PrefillAdder.__new__(PrefillAdder)
    adder.tree_cache = cache
    with adder._lock_node(node, req=req):
        assert entry.lock_ref == 1
        final_lock = cache.lock_request(req)
        assert entry.lock_ref == 2
    assert entry.lock_ref == 1
    cache.unlock(final_lock)
    assert entry.lock_ref == 0
    if unified:
        assert native_locks == [node]
        # Releasing an absent early prefix is a no-op; only handle 1 owns a lock.
        assert cache.radix.unlock.call_args_list == [call(None), call(None), call(1)]
        cache.radix.inc_lock_ref.assert_called_once_with(node)
        cache.radix.dec_lock_ref.assert_called_once()


def test_forward_timing_keeps_event_order_and_disabled_paths(monkeypatch):
    import torch
    import nebula.integrations.sglang.diagnostics.pic_perf as timing

    order = []
    events = []

    def make_event(*, enable_timing):
        assert enable_timing is True
        event = SimpleNamespace(record=lambda: order.append(len(events)))
        events.append(event)
        return event

    monkeypatch.setattr(torch.cuda, "Event", make_event)
    monkeypatch.setattr(timing, "PIC_PERF_ENABLED", True)
    forward = SimpleNamespace(forward_mode=SimpleNamespace(is_extend=lambda: True))
    result = SimpleNamespace(fpm_start_event=None, fpm_end_event=None)
    start = timing.start_forward_timing(forward)
    order.append("forward")
    timing.finish_forward_timing(result, start)
    assert order == [1, "forward", 2]
    assert result.fpm_start_event is events[0]
    assert result.fpm_end_event is events[1]
    forward.forward_mode.is_extend = lambda: False
    assert timing.start_forward_timing(forward) is None
    monkeypatch.setattr(timing, "PIC_PERF_ENABLED", False)
    forward.forward_mode.is_extend = lambda: True
    assert timing.start_forward_timing(forward) is None
    timing.finish_forward_timing(result, None)
    assert order == [1, "forward", 2]


@pytest.fixture
def pic_kv_admission(monkeypatch):
    """Real native admission/budget with a fixed CPU KV pool and locked hits."""
    from array import array
    from unittest.mock import Mock

    import torch
    import nebula.integrations.sglang.serving.admission as admission
    from nebula.integrations.sglang.serving.admission import NebulaPrefillAdder
    from sglang.srt.managers.schedule_batch import Req
    from sglang.srt.mem_cache.allocator.token import TokenToKVPoolAllocator
    from sglang.srt.sampling.sampling_params import SamplingParams
    from sglang.test.test_utils import published_topology
    from nebula.integrations.sglang.cache.picache import PICache
    from types import MethodType

    def make(*, capacity, rope=False, public=30, hit=30, query=0, scatter=False, hierarchical=False):
        allocator = TokenToKVPoolAllocator(capacity, torch.float32, "cpu", None, False)
        cache = SimpleNamespace(
            _hicache_controller=object() if hierarchical else None,
            dummy_token_ids=(),
            algorithm=SimpleNamespace(settings=SimpleNamespace(
                position_correction=rope,recompute_positions=False,dummy_tokens=0,correction_kind=None)), req_to_token_pool=SimpleNamespace(),
            supports_mamba=lambda: False, supports_prefix_sharing=lambda: True,
            evictable_size=lambda: 0, disable=False,
            temporary_match_lock=Mock(), unlock=Mock(), lock_request=Mock(),
            finish_storage_prefetch_admission=Mock(),
        )
        cache._entries = {}
        cache._locked_full_tokens = cache._locked_mamba_slots = 0
        cache._account_locked_entry = MethodType(PICache._account_locked_entry, cache)
        adder = NebulaPrefillAdder(
            page_size=1, tree_cache=cache, token_to_kv_pool_allocator=allocator,
            running_batch=None, new_token_ratio=1., rem_input_tokens=100000,
            rem_chunk_tokens=None,
        )
        req = Req(rid="kv-budget", origin_input_text=None,
                  origin_input_ids=array("q", [1] * (hit + public + query)),
                  sampling_params=SamplingParams(max_new_tokens=1))
        req.refresh_fill_ids()
        req.prefix_len = hit
        req.pic_segments = [(0, hit), (hit, hit + public),
                            (hit + public, hit + public + query)]
        req.pic_segment_cacheable = [True, True, False]
        req.pic_hit_segments = [(0, hit, b"hit")] if hit else []
        req.pic_segment_entries = {b"hit": SimpleNamespace(full_kv_slots=torch.arange(hit))}
        req.pic_miss_segments = [(hit, hit + public)] if public else []
        if query:
            req.pic_miss_segments.append((hit + public, hit + public + query))
        req.pic_scatter_single_seg = scatter
        return adder, req, allocator

    with published_topology(device="cpu"):
        monkeypatch.setattr(admission, "get_server_args",
                            lambda: SimpleNamespace(pic_segment_min_tokens=-1))
        yield make


def test_pic_kv_admission_rejects_copies_before_physical_oom(pic_kv_admission):
    from sglang.srt.managers.schedule_policy import AddReqResult

    # Native sees only 6380 uncached tokens. PIC allocates 2*6380 + 5201.
    adder, req, allocator = pic_kv_admission(capacity=16415, public=6380, hit=5201)
    assert adder.add_one_req(req, False, None) == AddReqResult.NO_TOKEN
    assert not adder.can_run_list
    assert allocator.available_size() == 16415
    adder.tree_cache.lock_request.assert_not_called()
    adder.tree_cache.unlock.assert_called_once()


def test_pic_kv_admission_reserves_prior_batch_copies(pic_kv_admission):
    from sglang.srt.managers.schedule_policy import AddReqResult

    adder, first, allocator = pic_kv_admission(capacity=150)
    _, second, _ = pic_kv_admission(capacity=150)
    assert adder.add_one_req(first, False, None) == AddReqResult.CONTINUE
    assert adder.memory_budget.current_offset == 91  # 90 physical + alignment
    assert adder.rem_input_tokens == 100000 - 30  # only misses are computed
    assert adder.add_one_req(second, False, None) == AddReqResult.NO_TOKEN
    assert adder.can_run_list == [first]
    assert allocator.available_size() == 150  # admission allocates nothing


@pytest.mark.parametrize("bootstrap", [False, True])
def test_waiting_combines_release_transfer_pins_when_copies_cannot_fit(pic_kv_admission, bootstrap):
    from sglang.srt.managers.schedule_policy import AddReqResult

    adder, first, allocator = pic_kv_admission(capacity=200, public=0, hit=80)
    _, second, _ = pic_kv_admission(capacity=200, public=0, hit=80)
    slots = allocator.alloc(160)
    cache = adder.tree_cache
    cache._entries = {
        key: SimpleNamespace(seg_hash=key, lock_ref=0, transient=False, full_kv_slots=part, mamba_state_slot=None)
        for key, part in zip((b"first", b"second"), slots.split(80))
    }
    from nebula.integrations.sglang.cache.picache import acquire_segment_lock
    for entry in cache._entries.values():
        acquire_segment_lock(cache, entry)
    cache.evictable_size = lambda: sum(
        entry.full_kv_slots.numel() for entry in cache._entries.values() if entry.lock_ref == 0
    )
    scheduler = SimpleNamespace(
        tree_cache=cache, waiting_queue=[first] if bootstrap else [first, second], forward_ct=0,
        disagg_prefill_bootstrap_queue=SimpleNamespace(queue=[second] if bootstrap else []),
    )
    cache._pic_scheduler = lambda: scheduler
    for req, key in zip((first, second), cache._entries):
        req.is_pic_combine = True
        req.pic_combine = []
        req._pic_combine_hold_hashes = [key]

    # Two completed transfers pin 160/200 slots, so neither 80-slot copy fits.
    assert adder.add_one_req(first, False, None) == AddReqResult.NO_TOKEN
    assert not adder.can_run_list
    assert [entry.lock_ref for entry in cache._entries.values()] == [0, 0]
    # On the next native admission pass, pin this request's actual hits only.
    acquire_segment_lock(cache, cache._entries[b"first"])
    assert adder.add_one_req(first, False, None) == AddReqResult.CONTINUE
    assert adder.can_run_list == [first]
    assert allocator.available_size() == 40  # no allocation or speculative freeing


def test_bootstrap_hold_release_preserves_dma_and_admitted_requests(pic_kv_admission):
    from unittest.mock import Mock
    from sglang.srt.mem_cache.base_prefix_cache import MatchResult

    adder, ready, _ = pic_kv_admission(capacity=200)
    cache = adder.tree_cache
    ready.is_pic_combine = True
    ready.pic_combine = []
    ready._pic_combine_hold_hashes = [b"shared"]
    admitted = SimpleNamespace(is_pic_combine=True, pic_combine=[], _pic_combine_hold_hashes=[b"admitted"])
    cache._entries = {
        b"shared": SimpleNamespace(seg_hash=b"shared", lock_ref=2, transient=False, full_kv_slots=None),  # combine + source DMA
        b"admitted": SimpleNamespace(seg_hash=b"admitted", lock_ref=1, transient=False, full_kv_slots=None),
    }
    slots = object()
    pending = {(7, 0): {"slots": slots}}
    scheduler = SimpleNamespace(
        tree_cache=cache, waiting_queue=[], forward_ct=0, _pic_scatter_pending=pending,
        disagg_prefill_bootstrap_queue=SimpleNamespace(queue=[ready, admitted]),
    )
    cache._pic_scheduler = lambda: scheduler
    adder.can_run_list = [admitted]
    adder._release_waiting_combine_holds(ready)
    adder._release_waiting_combine_holds(ready)
    assert cache._entries[b"shared"].lock_ref == 1
    assert cache._entries[b"admitted"].lock_ref == 1
    assert ready._pic_combine_hold_hashes == []
    assert admitted._pic_combine_hold_hashes == [b"admitted"]
    assert scheduler._pic_scatter_pending is pending
    assert pending == {(7, 0): {"slots": slots}}
    # Native retry must replace old hit metadata if the released entry is gone.
    cache.swa_reprefill_tail_tokens = lambda: 0
    cache.match_prefix = Mock(return_value=MatchResult(
        device_prefix_len=0, last_device_node=None, last_host_node=None, best_match_node=None,
        pic_segment_entries=[None] * len(ready.pic_segments),
    ))
    ready.init_next_round_input(cache)
    cache.match_prefix.assert_called_once()
    assert cache.match_prefix.call_args.args[0].req is ready
    assert ready.prefix_len == 0
    assert ready.pic_segment_entries == {}
    assert ready.pic_hit_segments == []
    assert ready.pic_miss_segments == ready.pic_segments



def test_blocked_combines_yield_until_a_batch_runs(pic_kv_admission):
    from nebula.integrations.sglang.transfer.scatter_xfer import partition_combine_first
    from sglang.srt.managers.schedule_policy import AddReqResult

    adder, first, allocator = pic_kv_admission(capacity=200, public=0, hit=80)
    _, second, _ = pic_kv_admission(capacity=200, public=0, hit=80)
    _, scatter, _ = pic_kv_admission(capacity=200, public=10, hit=0, scatter=True)
    first.is_pic_combine = second.is_pic_combine = True
    queue = [first, second, scatter]
    scheduler = SimpleNamespace(waiting_queue=queue, forward_ct=0, tree_cache=adder.tree_cache)
    adder.tree_cache._entries = {}
    adder.tree_cache._pic_scheduler = lambda: scheduler
    allocator.alloc(150)  # Parked transfers pin the combine's copy space.
    for blocked in (first, second):
        assert queue[0] is blocked
        assert adder.add_one_req(blocked, False, None) == AddReqResult.NO_TOKEN
        assert not adder.can_run_list
        partition_combine_first(queue, scheduler.forward_ct)
    assert queue[0] is scatter  # Rejected combines must not alternate forever.
    assert adder.add_one_req(scatter, False, None) == AddReqResult.CONTINUE
    assert adder.can_run_list == [scatter]
    scheduler.forward_ct += 1
    partition_combine_first(queue, scheduler.forward_ct)
    assert queue[-1] is scatter  # Completed work restores combine priority.


def test_admitted_combine_keeps_transfer_pins_when_batch_becomes_full(pic_kv_admission, monkeypatch):
    from sglang.srt.managers.schedule_policy import AddReqResult, PrefillAdder

    adder, req, _ = pic_kv_admission(capacity=200)
    req.is_pic_combine = True
    req._pic_combine_hold_hashes = [b"held"]
    waiting = SimpleNamespace(
        is_pic_combine=True, pic_combine=[], _pic_combine_hold_hashes=[b"waiting"],
    )
    scheduler = SimpleNamespace(tree_cache=adder.tree_cache, waiting_queue=[req, waiting])
    adder.tree_cache._pic_scheduler = lambda: scheduler
    adder.tree_cache._entries = {
        key: SimpleNamespace(lock_ref=1, transient=False) for key in (b"held", b"waiting")
    }

    def admit(*args):
        adder.can_run_list.append(req)
        return AddReqResult.NO_TOKEN

    monkeypatch.setattr(PrefillAdder, "add_one_req", admit)
    assert adder.add_one_req(req, False, None) == AddReqResult.NO_TOKEN
    assert req._pic_combine_hold_hashes == [b"held"]
    assert waiting._pic_combine_hold_hashes == [b"waiting"]


@pytest.mark.parametrize("rope,scatter,expected", [
    (False, False, 60), (False, True, 30), (True, False, 60), (True, True, 60),
])
def test_pic_kv_reserve_matches_owned_hit_copy_policy(pic_kv_admission, rope, scatter, expected):
    adder, req, _ = pic_kv_admission(capacity=150, rope=rope, scatter=scatter)
    assert adder._request_slot_reserve_for_req(req) == expected
    # A truncated forward still allocates every metadata-described PIC segment.
    assert adder._request_slot_reserve_for_req(req, extend_input_len=10) == expected + 20


def test_pic_kv_reserve_excludes_radix_prefix_and_submin_public(pic_kv_admission, monkeypatch):
    import nebula.integrations.sglang.serving.admission as admission
    from nebula.integrations.sglang.cache.prefix_keys import RADIX_PREFIX_SEG0_HASH

    adder, req, _ = pic_kv_admission(capacity=150, query=5)
    req.pic_hit_segments = [(0, 30, RADIX_PREFIX_SEG0_HASH)]
    req.pic_segment_entries[RADIX_PREFIX_SEG0_HASH] = req.pic_segment_entries[b"hit"]
    monkeypatch.setattr(admission, "get_server_args",
                        lambda: SimpleNamespace(pic_segment_min_tokens=31))
    assert adder._request_slot_reserve_for_req(req) == 0
    adder.tree_cache.algorithm.settings.position_correction = True
    assert adder._request_slot_reserve_for_req(req) == 30  # rope caches submin


@pytest.mark.parametrize("host_hit,host_loaded", [(0, 0), (10, 0), (10, 10)])
def test_pic_kv_reserve_does_not_discount_copies_by_pending_host_prefix(
    pic_kv_admission, host_hit, host_loaded,
):
    from nebula.integrations.sglang.cache.prefix_keys import RADIX_PREFIX_SEG0_HASH

    adder, req, _ = pic_kv_admission(capacity=150)
    req.pic_hit_segments = [(0, 30, RADIX_PREFIX_SEG0_HASH)]
    req.pic_segment_entries[RADIX_PREFIX_SEG0_HASH] = req.pic_segment_entries[b"hit"]
    req.host_hit_length, req.host_loaded_length = host_hit, host_loaded
    req.prefix_len = 30 - (host_hit - host_loaded)

    # Physical PIC storage is 60; only the 30-token extension offsets its charge.
    assert adder._request_slot_reserve_for_req(req) == 30
    assert adder._request_slot_reserve_for_req(req, extend_input_len=30) == 30
    assert adder._request_slot_reserve_for_req(req, extend_input_len=10) == 50


def test_pic_kv_admission_reserves_host_prefix_and_pic_copies(pic_kv_admission):
    from unittest.mock import Mock
    from sglang.srt.managers.schedule_policy import AddReqResult
    from nebula.integrations.sglang.cache.prefix_keys import RADIX_PREFIX_SEG0_HASH

    adder, req, allocator = pic_kv_admission(capacity=65)
    req.pic_hit_segments = [(0, 30, RADIX_PREFIX_SEG0_HASH)]
    req.pic_segment_entries[RADIX_PREFIX_SEG0_HASH] = req.pic_segment_entries[b"hit"]
    req.prefix_len, req.host_hit_length = 20, 10
    adder.tree_cache.init_load_back = Mock(side_effect=AssertionError("rejected request queued H2D"))

    # H2D consumes 10 slots and PIC consumes 60; the native check must reject 65.
    assert adder.add_one_req(req, False, None) == AddReqResult.NO_TOKEN
    adder.tree_cache.init_load_back.assert_not_called()
    assert not adder.can_run_list and allocator.available_size() == 65


def test_pic_kv_reserve_does_not_charge_recomputed_seams_twice(pic_kv_admission):
    adder, req, _ = pic_kv_admission(capacity=150, rope=True)
    # Five hit seam positions are already billed as native forward tokens.
    req.prefix_len -= 5
    assert adder._request_slot_reserve_for_req(req) == 55


def test_pic_kv_admission_fitting_request_can_allocate_and_free(pic_kv_admission):
    from sglang.srt.managers.schedule_policy import AddReqResult

    adder, req, allocator = pic_kv_admission(capacity=93)
    assert adder.add_one_req(req, False, None) == AddReqResult.CONTINUE
    storage = adder._pic_storage(req)
    demand = sum((miss.end - miss.start) * (1 + miss.public) for miss in storage.misses)
    demand += sum(hit.end - hit.start for hit in storage.hits if hit.private)
    slots = allocator.alloc(demand)
    assert slots is not None and len(slots) == 90
    allocator.free(slots)
    assert allocator.available_size() == 93


def test_later_host_match_preserves_admitted_pic_slots(pic_kv_admission):
    import torch
    from unittest.mock import Mock
    from sglang.srt.managers.schedule_policy import AddReqResult
    from sglang.srt.mem_cache.base_prefix_cache import MatchPrefixParams
    from nebula.algorithms.hypic import HYPICAlgorithm, HYPICSetting
    from nebula.integrations.sglang.cache.picache import PICache, SegmentEntry
    from nebula.integrations.sglang.serving.request import apply_cache_match

    adder, first, allocator = pic_kv_admission(capacity=100, hit=0, hierarchical=True)
    assert adder.add_one_req(first, False, None) == AddReqResult.CONTINUE
    _, later, _ = pic_kv_admission(capacity=100, hit=0, public=50, query=1)
    pic = object.__new__(PICache)
    pic._resident_full_tokens = pic._resident_mamba_slots = 0
    pic._locked_full_tokens = pic._locked_mamba_slots = 0
    pic.disable, pic.mamba_pool, pic.mamba_allocator = False, None, None
    pic.algorithm = HYPICAlgorithm(HYPICSetting(position_correction=False, recompute_tokens=0))
    pic.dummy_token_ids = ()
    pic.token_to_kv_pool_allocator = allocator
    pic._pic_pending, pic._pic_sentinel = {}, -1000
    pic._pic_prefill_adder = adder.tree_cache._pic_prefill_adder
    pic._hicache_controller = SimpleNamespace(
        write_policy="write_through_selective",
        load=Mock(side_effect=lambda host_indices, **_: allocator.alloc(len(host_indices))),
    )
    key = pic.segment_key(later, (0, 50))
    entry = SegmentEntry(seg_hash=key, token_ids=torch.ones(50, dtype=torch.int64),
                         full_kv_slots=None, host_value=torch.arange(50))
    pic._entries = {}
    pic._store_entry(entry)

    apply_cache_match(later, pic.match_prefix(MatchPrefixParams(key=None, req=later)))
    assert entry.lock_ref == 0 and entry.full_kv_slots is None
    pic._hicache_controller.load.assert_not_called()
    assert adder.add_one_req(later, False, None) == AddReqResult.NO_TOKEN
    assert adder.can_run_list == [first] and allocator.available_size() == 100
    slots = allocator.alloc(60)  # The first request still owns its approved budget.
    assert slots is not None and len(slots) == 60
    allocator.free(slots)

    adder_ref = pic._pic_prefill_adder
    del adder
    assert adder_ref() is None  # Scope ends immediately, without gc.collect().
    assert pic._pic_host_load_back(entry) is True
    assert allocator.available_size() == 50


@pytest.mark.parametrize("tracking", [0, 1])
def test_host_match_preserves_admitted_mamba_snapshots_and_tracking(pic_kv_admission, tracking):
    from sglang.srt.managers.schedule_policy import AddReqResult
    from sglang.srt.mem_cache.allocator.mamba import MambaSlotAllocator

    adder, req, _ = pic_kv_admission(capacity=100, hit=0, hierarchical=True)
    pool = adder.tree_cache.req_to_token_pool
    pool.mamba_allocator = MambaSlotAllocator(2 + tracking, "cpu")
    pool.mamba_initial_tracking_slots = tracking
    adder.tree_cache.mamba_evictable_size = lambda: 0
    assert adder.add_one_req(req, False, None) == AddReqResult.CONTINUE
    assert adder._pic_request_mamba_slots(req) == 2 + tracking
    assert adder._can_load_pic_host(1, has_state=False) is True
    assert adder._can_load_pic_host(1, has_state=True) is False
    assert pool.mamba_allocator.available_size() == 2 + tracking


def test_first_host_match_keeps_native_group_reservation(pic_kv_admission):
    from unittest.mock import Mock
    from sglang.srt.mem_cache.allocator.mamba import MambaSlotAllocator

    adder, _, _ = pic_kv_admission(capacity=100, hierarchical=True)
    allocator = MambaSlotAllocator(3, "cpu")
    adder.tree_cache.req_to_token_pool.mamba_allocator = allocator
    allocator.alloc_group_begin(3)
    allocator.alloc_group_end = Mock(wraps=allocator.alloc_group_end)
    adder.memory_budget.current_offset = 100
    assert not adder.can_run_list and adder.memory_budget.remaining_current == 0
    assert allocator.available_size() == 0 and allocator._alloc_iter is not None

    assert adder._can_load_pic_host(1, has_state=True) is True
    allocator.alloc_group_end.assert_not_called()
    assert allocator._alloc_iter is not None


def test_pic_kv_reserve_preserves_native_request_workspace(pic_kv_admission, monkeypatch):
    adder, req, allocator = pic_kv_admission(capacity=150)
    monkeypatch.setattr(allocator, "request_slot_reserve", lambda **_: 7)
    assert adder._request_slot_reserve_for_req(req) == 67


@pytest.mark.parametrize("rope,scatter,min_tokens,has_state,expected_kv,expected_snapshots", [
    (False, False, -1, True, 12, 1),
    (False, True, -1, True, 10, 1),
    (False, False, 5, True, 8, 0),
    (True, True, 5, True, 12, 1),
    (True, False, -1, False, 12, 0),
])
def test_storage_requirements_share_admission_and_allocation_semantics(
    rope, scatter, min_tokens, has_state, expected_kv, expected_snapshots,
):
    from nebula.integrations.sglang.cache.allocation import resolve_request_storage
    from nebula.integrations.sglang.cache.prefix_keys import RADIX_PREFIX_SEG0_HASH
    from nebula.algorithms.hypic import HYPICAlgorithm, HYPICSetting

    req = SimpleNamespace(
        pic_segments=[(0, 2), (2, 4), (4, 8), (8, 10)],
        pic_segment_cacheable=[True, True, True, False],
        pic_miss_segments=[(4, 8), (8, 10)],
        pic_hit_segments=[(0, 2, RADIX_PREFIX_SEG0_HASH), (2, 4, b"hit")],
        pic_segment_entries={key: SimpleNamespace(full_kv_slots=object())
                             for key in (RADIX_PREFIX_SEG0_HASH, b"hit")},
        pic_scatter_single_seg=scatter,
    )
    algorithm = HYPICAlgorithm(HYPICSetting(position_correction=rope, recompute_tokens=0))
    storage = resolve_request_storage(req, algorithm, has_state=has_state, min_tokens=min_tokens)
    physical = sum((miss.end - miss.start) * (1 + miss.public) for miss in storage.misses)
    physical += sum(hit.end - hit.start for hit in storage.hits if hit.private)
    assert physical == expected_kv
    # The global query owns request state, outside the published PIC snapshots.
    assert not storage.misses[-1].state
    assert sum(miss.state for miss in storage.misses) == expected_snapshots
    assert storage.hits[0].private is False


@pytest.mark.parametrize('name,dummy,has_hit,extra',[
    ('hypic',0,True,0),('hypic',4,True,4),('hypic',4,False,8),
    ('cacheblend',0,True,8),('cacheblend',4,True,12),('cacheblend',4,False,8),
])
def test_prefill_compute_budget_includes_dummy_and_full_scoring(name,dummy,has_hit,extra):
    from nebula.algorithms.hypic import HYPICAlgorithm,HYPICSetting
    from nebula.algorithms.cacheblend import CacheBlendAlgorithm,CacheBlendSetting
    from nebula.integrations.sglang.serving.admission import NebulaPrefillAdder

    algorithm = (HYPICAlgorithm(HYPICSetting(recompute_tokens=0,dummy_tokens=dummy)) if name == 'hypic'
                 else CacheBlendAlgorithm(CacheBlendSetting(dummy_tokens=dummy)))
    adder = NebulaPrefillAdder.__new__(NebulaPrefillAdder)
    adder.tree_cache = SimpleNamespace(algorithm=algorithm, dummy_token_ids=(99,)*dummy)
    spans = [(0,2),(2,6),(6,8),(8,9)]
    req = SimpleNamespace(pic_segments=spans,pic_segment_cacheable=[True,True,True,False],
        pic_segment_roles=['system','chunk','chunk','query'],
        pic_hit_segments=[(2,6,b'hit')] if has_hit else [],
        pic_miss_segments=[s for s in spans if s != (2,6) or not has_hit])
    assert adder._pic_extra_forward_tokens(req) == extra


def test_dummy_content_length_drives_forward_and_storage_reservations():
    from nebula.algorithms.hypic import HYPICAlgorithm, HYPICSetting
    from nebula.integrations.sglang.serving.admission import NebulaPrefillAdder
    from nebula.integrations.sglang.cache.allocation import resolve_request_storage

    settings = HYPICSetting(recompute_tokens=0,dummy_tokens=0, dummy_content='anchor')
    adder = NebulaPrefillAdder.__new__(NebulaPrefillAdder)
    adder.tree_cache = SimpleNamespace(algorithm=HYPICAlgorithm(settings), dummy_token_ids=(11,12,13))
    spans = [(0,2),(2,6),(6,8),(8,9)]
    req = SimpleNamespace(pic_segments=spans, pic_segment_cacheable=[False,True,False,False],
        pic_segment_roles=['system','chunk','chunk','query'],
        pic_hit_segments=[], pic_miss_segments=spans)
    assert adder._pic_extra_forward_tokens(req) == 3
    storage = resolve_request_storage(req, adder.tree_cache.algorithm, has_state=False, min_tokens=-1,
                                      dummy_ids=adder.tree_cache.dummy_token_ids)
    assert [miss.temporary_tokens for miss in storage.misses] == [0,3,0,0]


def test_cold_seam_rows_are_charged_without_overwriting_private_compile_kv():
    from nebula.algorithms.hypic import HYPICAlgorithm, HYPICSetting
    from nebula.integrations.sglang.serving.admission import NebulaPrefillAdder
    from nebula.integrations.sglang.cache.allocation import resolve_request_storage

    settings = HYPICSetting(recompute_tokens=1)
    adder = NebulaPrefillAdder.__new__(NebulaPrefillAdder)
    adder.tree_cache = SimpleNamespace(algorithm=HYPICAlgorithm(settings),
        req_to_token_pool=SimpleNamespace(mamba_allocator=object()), dummy_token_ids=())
    spans = [(0,2),(2,6),(6,8),(8,9)]
    req = SimpleNamespace(pic_segments=spans,pic_segment_cacheable=[True,True,False,False],
        pic_segment_roles=['system','chunk','chunk','query'],
        pic_hit_segments=[],pic_miss_segments=spans)
    assert adder._pic_extra_forward_tokens(req) == 1
    storage = resolve_request_storage(req, adder.tree_cache.algorithm, has_state=True, min_tokens=-1)
    assert [miss.temporary_tokens for miss in storage.misses] == [0,0,0,0]


@pytest.mark.parametrize("pool_kind", ["kv", "mamba"])
def test_native_hit_lease_between_capacity_scan_and_reclaim(pic_kv_admission, pool_kind):
    from unittest.mock import Mock

    from sglang.srt.managers.schedule_policy import AddReqResult
    from sglang.srt.mem_cache.allocator.mamba import MambaSlotAllocator

    adder, req, kv = pic_kv_admission(capacity=100, public=30, hit=0)
    cache = adder.tree_cache
    cache._pic_hit_progress = object()
    state = MambaSlotAllocator(2, "cpu")
    pool = cache.req_to_token_pool
    pool.mamba_allocator = state
    pool.mamba_initial_tracking_slots = 0
    allocator, need = (kv, 60) if pool_kind == "kv" else (state, 2)
    victim = allocator.alloc(allocator.available_size() - need + 1)
    cache.evictable_size = lambda: len(victim) if pool_kind == "kv" else 0
    cache.mamba_evictable_size = lambda: 1 if pool_kind == "mamba" else 0
    # The capacity snapshot advertised a victim, but the native hit thread
    # claimed it before eviction could retire its generation.
    cache.evict = Mock()
    assert adder.add_one_req(req, False, None) == AddReqResult.NO_TOKEN
    assert not adder.can_run_list
    params = cache.evict.call_args.args[0]
    assert (params.num_tokens, params.mamba_num) == ((1, 0) if pool_kind == "kv" else (0, 1))
    cache.evict.side_effect = lambda _: allocator.free(victim)
    assert adder.add_one_req(req, False, None) == AddReqResult.CONTINUE
    assert len(kv.alloc(60)) == 60 and len(state.alloc(2)) == 2


def test_remote_rank_blocks_native_hit_admission(pic_kv_admission, monkeypatch):
    from unittest.mock import Mock
    from sglang.srt.managers.schedule_policy import AddReqResult
    from nebula.integrations.sglang.serving import admission
    from nebula.integrations.sglang.transfer import scatter_xfer

    adder, req, _ = pic_kv_admission(capacity=128, public=10, hit=0)
    scheduler = object()
    adder.tree_cache._pic_hit_progress = SimpleNamespace(scheduler=scheduler)
    monkeypatch.setattr(admission, "get_parallel", lambda: SimpleNamespace(attn_tp_size=2))
    vote = Mock(return_value=[1])
    monkeypatch.setattr(scatter_xfer, "_home_takeover_max", vote)
    assert adder.add_one_req(req, False, None) == AddReqResult.NO_TOKEN
    vote.assert_called_once_with(scheduler, [0])
    assert not adder.can_run_list


def test_unfulfillable_batch_keeps_victims_for_retry(pic_kv_admission):
    from unittest.mock import Mock
    from sglang.srt.managers.schedule_policy import AddReqResult

    adder, req, kv = pic_kv_admission(capacity=100, public=30, hit=0)
    cache = adder.tree_cache
    cache._pic_hit_progress = object()
    victim = kv.alloc(10)
    protected = kv.alloc(50)
    cache.evictable_size = lambda: len(victim)
    cache._pic_drain_hit_touches = Mock()
    cache.evict = Mock(side_effect=lambda _: kv.free(victim))

    # Need 60, with 40 free and at most 10 reclaimable.
    assert adder.add_one_req(req, False, None) == AddReqResult.NO_TOKEN
    cache.evict.assert_not_called()
    cache._pic_drain_hit_touches.assert_called_once_with()
    assert kv.available_size() == 40 and not adder.can_run_list

    kv.free(protected[:16])
    assert adder.add_one_req(req, False, None) == AddReqResult.CONTINUE
    assert cache.evict.call_count == 1 and cache.evict.call_args.args[0].num_tokens == 4
