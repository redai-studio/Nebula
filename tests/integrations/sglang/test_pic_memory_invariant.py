"""Memory checks reconcile live owners, including queued and native Req state."""

import gc
from types import SimpleNamespace

import pytest
import torch

from nebula.integrations.sglang.cache.picache import PICache
from nebula.algorithms.hypic import HYPICAlgorithm, HYPICSetting
from nebula.algorithms import get_algorithm
from nebula.integrations.sglang.cache.ownership import NebulaInvariantCheckerMixin
from nebula.integrations.sglang.serving.scheduler import NebulaSchedulerMixin
from nebula.integrations.sglang.cache.prefix_keys import RADIX_PREFIX_SEG0_HASH
from nebula.integrations.sglang.cache.uni_cache import UniCache
from sglang.srt.mem_cache.unified_cache.component_type import BASE_COMPONENT_TYPE
from sglang.srt.managers.schedule_batch import ReqKvInfo
from sglang.srt.managers.scheduler_components.invariant_checker import (
    SchedulerInvariantChecker,
)


class Request(SimpleNamespace):
    __hash__ = None

    def __init__(self, **kwargs):
        kv = {name: kwargs.pop(name) for name in tuple(kwargs)
              if name in ReqKvInfo.__dataclass_fields__}
        prefix = kwargs.pop("prefix_indices", torch.tensor([], dtype=torch.int64))
        super().__init__(kv=ReqKvInfo(**kv), _pic_prefix_indices=prefix,
                         prefix_len=len(prefix), **kwargs)


def _set_prefix(req, prefix):
    req._pic_prefix_indices = prefix
    req.prefix_len = len(prefix)


def _enqueue(scheduler, **kwargs):
    defaults = dict(
        req_pool_idx=None, mamba_pool_idx=None, mamba_ping_pong_track_buffer=None,
        pic_scatter_single_seg=False, pic_combine=None, finished_reason=None,
        cache_protected_len=0, prefix_indices=torch.tensor([], dtype=torch.int64),
        pic_borrowed_hit_slots={},
    )
    defaults.update(kwargs)
    req = Request(**defaults)
    assert scheduler._pic_enqueue_request(req) is False
    return req


def _state():
    pic = PICache.__new__(PICache)
    pic._entries = {
        b"device": SimpleNamespace(full_kv_slots=torch.tensor([1, 2]), mamba_state_slot=1),
        b"host": SimpleNamespace(full_kv_slots=None, mamba_state_slot=None),
    }
    # Addition keeps settled public snapshots in its inflight counters until finish.
    pic._inflight_full_tokens, pic._inflight_mamba_slots = 7, 4
    radix = SimpleNamespace(
        total_size=lambda: (1, 1), all_values_flatten=lambda: torch.tensor([3]),
        all_mamba_values_flatten=lambda: torch.tensor([2]),
        session=SimpleNamespace(slots={}),
        path_device_indices=lambda node: node.component_data[BASE_COMPONENT_TYPE].value,
    )
    cache = UniCache.__new__(UniCache)
    cache.pic, cache.radix = pic, radix
    scheduler = NebulaSchedulerMixin()
    scheduler.tree_cache, scheduler.disaggregation_mode = cache, None
    scheduler._pic_scatter_pending = {1: {"kv_slots": torch.tensor([7]), "mamba_slot": 6}}
    scheduler._pic_scatter_quarantine = {2: {"kv_slots": torch.tensor([8]), "mamba_slot": 7}}
    req = _enqueue(
        scheduler, req_pool_idx=1, kv_allocated_len=5,
        cache_protected_len=3, prefix_indices=torch.tensor([1, 2, 3]),
        mamba_pool_idx=torch.tensor(4), mamba_ping_pong_track_buffer=torch.tensor([5, -1]),
        pic_miss_segment_slots={
            (0, 2): (torch.tensor([4]), torch.tensor([1, 2]), 1),
            (3, 4): (torch.tensor([5]), torch.tensor([6]), 3),
        },
        pic_settled_miss_segments={(0, 2)},
    )
    checker = SchedulerInvariantChecker.__new__(SchedulerInvariantChecker)
    checker.tree_cache = cache
    checker.scheduler_stage_metrics = None
    checker.token_to_kv_pool_allocator = SimpleNamespace(
        size=10, free_pages=torch.tensor([9, 10]), release_pages=torch.tensor([], dtype=torch.int64),
        available_size=lambda: len(checker.token_to_kv_pool_allocator.free_pages),
    )
    checker.req_to_token_pool = SimpleNamespace(
        req_to_token=torch.tensor([[0] * 5, [1, 2, 3, 4, 5], [4, 5, 0, 0, 0]]),
        mamba_pool=SimpleNamespace(size=10),
        mamba_allocator=SimpleNamespace(free_slots=torch.tensor([8, 9, 10])),
    )
    checker.req_to_token_pool.mamba_allocator.available_size = (
        lambda: len(checker.req_to_token_pool.mamba_allocator.free_slots)
    )
    checker.get_last_batch = lambda: SimpleNamespace(reqs=[req])
    checker.get_running_batch = checker.get_last_batch
    return checker, scheduler, req


def test_busy_and_idle_count_host_tier_inflight_and_native_request_slots():
    checker, scheduler, req = _state()
    assert checker._check_pic_memory()[0] is False
    checker.self_check_during_busy()
    assert checker._check_all_pools(None)[0] is False
    # Decode-growth slots need no PIC inflight counter update to remain owned.
    checker.req_to_token_pool.req_to_token = torch.tensor([[0] * 6, [1, 2, 3, 4, 5, 9]])
    req.kv.kv_allocated_len = 6
    checker.token_to_kv_pool_allocator.free_pages = torch.tensor([10])
    assert checker._check_pic_memory()[0] is False


@pytest.mark.parametrize("corruption", ["missing_mamba", "free_owned", "duplicate_free", "private_alias"])
def test_no_tolerance_for_missing_or_multiply_owned_slots(corruption):
    checker, scheduler, req = _state()
    if corruption == "missing_mamba":
        checker.req_to_token_pool.mamba_allocator.free_slots = torch.tensor([9, 10])
    elif corruption == "free_owned":
        checker.token_to_kv_pool_allocator.free_pages = torch.tensor([4, 9, 10])
    elif corruption == "duplicate_free":
        checker.token_to_kv_pool_allocator.free_pages = torch.tensor([9, 9, 10])
    else:
        # The production registry intentionally owns only weak references.
        _alias_owner = _enqueue(scheduler, req_pool_idx=2, kv_allocated_len=2)
    assert checker._check_pic_memory()[0] is True
    with pytest.raises(AssertionError, match="PIC Pool Mem Leak"):
        checker.self_check_during_busy()
    assert checker._check_all_pools(None)[0] is True


def test_unadmitted_cow_session_and_cache_isolation():
    checker, scheduler, req = _state()
    cow = _enqueue(scheduler, mamba_pool_idx=torch.tensor(8))
    checker.req_to_token_pool.mamba_allocator.free_slots = torch.tensor([9, 10])
    assert checker._check_pic_memory()[0] is False
    # Session owns native main/pingpong after the Req relinquishes them.
    checker.tree_cache.pic._entries[b"settled"] = SimpleNamespace(
        full_kv_slots=torch.tensor([6]), mamba_state_slot=3,
    )
    checker.tree_cache.radix.session.slots["session"] = SimpleNamespace(
        kv=ReqKvInfo(
            req_pool_idx=1, kv_allocated_len=5, mamba_pool_idx=req.kv.mamba_pool_idx,
            mamba_ping_pong_track_buffer=req.kv.mamba_ping_pong_track_buffer,
            cache_protected_len=3,
        ),
        last_node=SimpleNamespace(
            component_data={BASE_COMPONENT_TYPE: SimpleNamespace(value=torch.tensor([1, 2, 3]))},
        ),
    )
    req.kv.req_pool_idx = req.kv.mamba_pool_idx = req.kv.mamba_ping_pong_track_buffer = None
    req.finished_reason = "finished"
    assert checker._check_pic_memory()[0] is False
    other_checker, other_scheduler, other_req = _state()
    assert other_checker._check_pic_memory()[0] is False
    owners = checker.tree_cache.pic._pic_requests
    cow_id = id(cow)
    del cow
    gc.collect()
    assert cow_id not in owners
    assert checker._check_pic_memory()[0] is True


def test_nonhybrid_cache_and_nonpic_dispatch():
    checker, scheduler, req = _state()
    req.kv.req_pool_idx = None
    req.finished_reason = "finished"
    checker.req_to_token_pool = SimpleNamespace()
    checker.tree_cache = checker.tree_cache.pic
    checker.tree_cache._entries[b"device"].mamba_state_slot = None
    checker.tree_cache._pic_scheduler = lambda: None
    checker.token_to_kv_pool_allocator.size = 4
    checker.token_to_kv_pool_allocator.free_pages = torch.tensor([3, 4])
    assert checker._check_pic_memory()[0] is False
    checker.token_to_kv_pool_allocator.free_pages = torch.tensor([2, 3, 4])
    assert checker._check_pic_memory()[0] is True
    checker.tree_cache = SimpleNamespace()
    assert checker._check_pic_memory() is None


@pytest.mark.parametrize("borrowing", ["none", "prefix", "direct", "rope", "synthetic"])
def test_cache_alias_requires_positional_borrowing_evidence(borrowing):
    checker, scheduler, req = _state()
    checker.req_to_token_pool.req_to_token[2, 0] = 1
    extra = _enqueue(scheduler, req_pool_idx=2, kv_allocated_len=1)
    if borrowing == "prefix":
        extra.kv.cache_protected_len = 1
        _set_prefix(extra, torch.tensor([1]))
    elif borrowing in ("direct", "rope"):
        checker.tree_cache.pic.algorithm = (
            get_algorithm("naive") if borrowing == "direct" else HYPICAlgorithm(HYPICSetting(recompute_tokens=0))
        )
        checker.req_to_token_pool.req_to_token[2, :3] = torch.tensor([9, 1, 2])
        checker.token_to_kv_pool_allocator.free_pages = torch.tensor([10])
        extra.kv.kv_allocated_len = 3
        extra.pic_scatter_single_seg = True
        extra.pic_hit_segments = [(1, 3, b"device")]
        extra.pic_segment_entries = {b"device": checker.tree_cache.pic._entries[b"device"]}
        if borrowing == "direct":
            extra.pic_borrowed_hit_slots = {(1, 3): torch.tensor([1, 2])}
        extra.kv.cache_protected_len = 2
        _set_prefix(extra, torch.tensor([1, 2]))
    elif borrowing == "synthetic":
        checker.tree_cache.pic.algorithm = HYPICAlgorithm(HYPICSetting(recompute_tokens=0))
        checker.req_to_token_pool.req_to_token[2, 0] = 3
        extra.pic_hit_segments = [(0, 1, RADIX_PREFIX_SEG0_HASH)]
        extra.pic_borrowed_hit_slots = {(0, 1): torch.tensor([3])}
        extra.pic_segment_entries = {
            RADIX_PREFIX_SEG0_HASH: SimpleNamespace(full_kv_slots=torch.tensor([3])),
        }
    assert checker._check_pic_memory()[0] is (borrowing in ("none", "rope"))


@pytest.mark.parametrize("state", ["pending", "injected", "duplicate", "wrong_entry", "wrong_mamba"])
def test_destination_cache_alias_requires_matching_injected_entry(state):
    checker, scheduler, req = _state()
    scheduler._pic_scatter_pending[3] = {
        "kv_slots": torch.tensor([1, 2]), "mamba_slot": 2 if state == "wrong_mamba" else 1,
        "seg_hash": b"host" if state == "wrong_entry" else b"device",
        "injected": state != "pending", "was_present": state == "duplicate",
    }
    assert checker._check_pic_memory()[0] is (state != "injected")


def test_unified_radix_float_states_do_not_move_to_an_available_int8_pool():
    checker, scheduler, req = _state()
    checkpoint = SimpleNamespace(
        num_slots=2, allocator=SimpleNamespace(free_slots=torch.tensor([1, 2])),
    )
    checker.req_to_token_pool.mamba_ckpt_pool = checkpoint
    assert checker._check_pic_memory()[0] is False
    checkpoint.allocator.free_slots = torch.tensor([1])
    assert checker._check_pic_memory()[0] is True


def test_repeated_direct_hits_can_borrow_the_same_public_slots():
    checker, scheduler, req = _state()
    checker.tree_cache.pic.algorithm = get_algorithm("naive")
    checker.req_to_token_pool.req_to_token[2, :4] = torch.tensor([1, 2, 1, 2])
    repeated = _enqueue(scheduler, req_pool_idx=2, kv_allocated_len=4)
    repeated.pic_scatter_single_seg = True
    repeated.pic_hit_segments = [(0, 2, b"device"), (2, 4, b"device")]
    repeated.pic_segment_entries = {b"device": checker.tree_cache.pic._entries[b"device"]}
    repeated.pic_borrowed_hit_slots = {(0, 2): torch.tensor([1, 2]), (2, 4): torch.tensor([1, 2])}
    assert checker._check_pic_memory()[0] is False
    repeated.pic_borrowed_hit_slots = {}
    assert checker._check_pic_memory()[0] is True


def test_slot_check_never_materializes_full_pool_as_python_values(monkeypatch):
    tolist = torch.Tensor.tolist

    def bounded_tolist(tensor):
        assert tensor.numel() <= 20
        return tolist(tensor)

    monkeypatch.setattr(torch.Tensor, "tolist", bounded_tolist)
    free = torch.arange(1, 1024)
    empty = free.new_empty((0,))
    check = NebulaInvariantCheckerMixin._check_pic_slots
    assert check("full", 1024, free, torch.tensor([1024]), empty, empty)[0] is False
    # Same aggregate count: one missing slot and one duplicate must still fail.
    free[0] = 2
    leak, msg = check("full", 1024, free, torch.tensor([1024]), empty, empty)
    assert leak and "missing=[1]" in msg and "duplicate_free=True" in msg


def test_slot_check_uses_the_known_pool_range(monkeypatch):
    def dynamic_histogram(*args, **kwargs):
        raise AssertionError("bincount queries GPU extrema despite the known slot range")

    monkeypatch.setattr(torch, "bincount", dynamic_histogram)
    check = NebulaInvariantCheckerMixin._check_pic_slots
    free, cached, private = torch.tensor([1, 2]), torch.tensor([3]), torch.tensor([4])
    assert check("full", 4, free, cached, private, cached)[0] is False


@pytest.mark.parametrize("active", [False, True])
def test_large_cached_owners_stay_tensors_at_idle_and_busy(monkeypatch, active):
    checker, scheduler, req = _state()
    checker.tree_cache = checker.tree_cache.pic
    checker.tree_cache._entries = {
        b"large": SimpleNamespace(full_kv_slots=torch.arange(1, 1025), mamba_state_slot=None),
    }
    scheduler._pic_scatter_pending = scheduler._pic_scatter_quarantine = {}
    checker.req_to_token_pool = SimpleNamespace(
        req_to_token=torch.tensor([[0, 0], [1, 1025]]),
    )
    req.kv.mamba_pool_idx = req.kv.mamba_ping_pong_track_buffer = None
    req.pic_miss_segment_slots = {}
    if active:
        req.kv.kv_allocated_len = 2
        req.kv.cache_protected_len = 1
        _set_prefix(req, torch.tensor([1]))
        free = [1026]
    else:
        req.kv.req_pool_idx = None
        req.finished_reason = "finished"
        free = [1025, 1026]
    checker.token_to_kv_pool_allocator.size = 1026
    checker.token_to_kv_pool_allocator.free_pages = torch.tensor(free)
    tolist = torch.Tensor.tolist

    def bounded_tolist(tensor):
        assert tensor.numel() <= 20
        return tolist(tensor)

    monkeypatch.setattr(torch.Tensor, "tolist", bounded_tolist)
    assert checker._check_pic_memory()[0] is False
    checker.tree_cache._entries[b"alias"] = SimpleNamespace(
        full_kv_slots=torch.tensor([1024]), mamba_state_slot=None,
    )
    assert checker._check_pic_memory()[0] is True
    del checker.tree_cache._entries[b"alias"]
    if active:
        _set_prefix(req, torch.tensor([1026]))
        checker.req_to_token_pool.req_to_token[1, 0] = 1026
        leak, msg = checker._check_pic_memory()
        assert leak and "unbacked_borrow=[1026]" in msg


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
def test_device_slot_cover_preserves_ownership_errors():
    check = NebulaInvariantCheckerMixin._check_pic_slots
    for owner in ([3, 4], [2, 3], [3, 3], [0, 4], [4, 5], [-2, 4], [3], [3, 4, 4]):
        args = [torch.tensor(x, dtype=torch.int64) for x in ([1, 2], owner, [], [])]
        assert check("full", 4, *(v.cuda() for v in args)) == check("full", 4, *args)
