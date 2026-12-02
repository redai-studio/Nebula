"""Per-segment Mamba allocation retries through the shared cache."""

import torch
import pytest

from sglang.srt.mem_cache.base_prefix_cache import EvictParams, EvictResult
from nebula.integrations.sglang.cache.allocation import _alloc_one_mamba


class FakeAllocator:
    """alloc(n) -> tensor of n ids, or None when the pool has < n free."""

    def __init__(self, free):
        self.free = free
        self.size = 100
        self.alloc_calls = 0

    def alloc(self, n):
        self.alloc_calls += 1
        if self.free < n:
            return None
        self.free -= n
        return torch.arange(n, dtype=torch.int64)

    def available_size(self):
        return self.free


class FakeTreeCache:
    """evict(mamba_num=n) frees min(n, budget) back into the allocator."""

    def __init__(self, allocator, budget):
        self.allocator = allocator
        self.budget = budget
        self.evict_calls = 0

    def evict(self, params: EvictParams) -> EvictResult:
        self.evict_calls += 1
        freed = min(params.mamba_num, self.budget)
        self.budget -= freed
        self.allocator.free += freed
        return EvictResult(mamba_num_evicted=freed)


@pytest.mark.parametrize("required", [True, False])
def test_room_available_no_evict(required):
    alloc = FakeAllocator(free=8)
    tc = FakeTreeCache(alloc, budget=100)
    res = _alloc_one_mamba(alloc, tc, required=required)
    assert res == 0
    assert tc.evict_calls == 0  # never evicted


@pytest.mark.parametrize("required", [True, False])
def test_full_then_evict_succeeds(required):
    alloc = FakeAllocator(free=0)
    tc = FakeTreeCache(alloc, budget=10)
    res = _alloc_one_mamba(alloc, tc, required=required)
    assert res == 0
    assert tc.evict_calls >= 1  # had to evict


def test_full_evict_partial_then_loops():
    # Dropping a shared reference can leave the slot occupied until another eviction.
    alloc = FakeAllocator(free=0)

    class DripTreeCache(FakeTreeCache):
        def evict(self, params):
            self.evict_calls += 1
            if self.evict_calls == 2:
                self.allocator.free += 1
            return EvictResult(mamba_num_evicted=1)

    tc = DripTreeCache(alloc, budget=10)
    res = _alloc_one_mamba(alloc, tc)
    assert res == 0
    assert tc.evict_calls >= 2  # looped until enough


def test_full_no_tree_cache_raises():
    alloc = FakeAllocator(free=0)
    try:
        _alloc_one_mamba(alloc, None)
    except RuntimeError:
        return
    raise AssertionError("expected RuntimeError when full and tree_cache is None")


def test_full_evict_no_progress_raises():
    alloc = FakeAllocator(free=0)
    tc = FakeTreeCache(alloc, budget=0)  # nothing to evict
    try:
        _alloc_one_mamba(alloc, tc)
    except RuntimeError:
        return
    raise AssertionError("expected RuntimeError when eviction makes no progress")


@pytest.mark.parametrize("has_cache", [True, False])
def test_optional_full_returns_none(has_cache):
    alloc = FakeAllocator(free=0)
    tc = FakeTreeCache(alloc, budget=0) if has_cache else None
    assert _alloc_one_mamba(alloc, tc, required=False) is None
    assert alloc.available_size() == 0
