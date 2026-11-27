"""Self-check for the symmetric host evict/peek primitives (P0.2).

Both the unified radix cache and PICache expose a matching pair:
  - evict_host_budget(EvictParams) -> EvictResult on the radix adapter   (up to the per-dim budget)
  - peek_oldest_evictable_host(EvictParams) -> age | None

so a later cross-cache arbiter (P0.3) can drive host eviction on either cache
identically. These tests build the caches via object.__new__ + only the attrs the
primitives touch (no CUDA, no full construction), mirroring
test_picache_write_back_evict.py.

Run: python tests/integrations/sglang/test_host_evict_primitives.py
"""
import torch
from types import SimpleNamespace

from sglang.srt.mem_cache.base_prefix_cache import EvictParams, EvictResult
from sglang.srt.mem_cache.hicache_storage import PoolName
from sglang.srt.mem_cache.unified_cache.components.base import (
    BASE_COMPONENT_TYPE,
    ComponentType,
)
from nebula.integrations.sglang.cache.radix import NebulaRadixCache as UnifiedRadixCache
from nebula.integrations.sglang.cache.picache import PICache, SegmentEntry


# --- radix mocks -------------------------------------------------------------
class _FakeComp:
    """Stands in for a TreeComponent: drive_host_eviction evicts host leaves
    (per_leaf tokens each) up to the token budget, accumulating into the shared
    tracker exactly like the real Full/SWA/Mamba components."""

    def __init__(self, component_type, n_leaves, per_leaf=4):
        self.component_type = component_type
        self.remaining = n_leaves
        self.per_leaf = per_leaf

    def drive_host_eviction(self, num_tokens, tracker):
        while tracker[self.component_type] < num_tokens and self.remaining > 0:
            self.remaining -= 1
            tracker[self.component_type] += self.per_leaf


class _Leaf:
    def __init__(self, t):
        self.last_access_time = t


def _make_radix(components):
    r = object.__new__(UnifiedRadixCache)
    r.disable = False
    r._host_device_evict_first = False
    r.tree_components = tuple(components.keys())
    r.components = components

    def evict(component_type, budget):
        tracker = {ct: 0 for ct in components}
        components[component_type].drive_host_eviction(budget, tracker)
        return SimpleNamespace(tracker=tracker, device_frees={}, host_frees={})

    r.tree_core = SimpleNamespace(drive_host_eviction=evict, evictable_host_leaves=set(), host_lru_lists={})
    return r


def test_radix_evict_host_frees_leaves_to_budget():
    comp = _FakeComp(BASE_COMPONENT_TYPE, n_leaves=10, per_leaf=4)
    r = _make_radix({BASE_COMPONENT_TYPE: comp})

    res = r.evict_host_budget(EvictParams(num_tokens=8))

    assert isinstance(res, EvictResult)
    assert res.num_tokens_evicted == 8, res.num_tokens_evicted
    assert comp.remaining == 8, "evicted more/fewer leaves than the budget"

    # zero budget -> no dispatch, no eviction.
    res0 = r.evict_host_budget(EvictParams(num_tokens=0))
    assert res0.num_tokens_evicted == 0
    assert comp.remaining == 8


def test_radix_peek_oldest_evictable_host():
    r = _make_radix({BASE_COMPONENT_TYPE: _FakeComp(BASE_COMPONENT_TYPE, 0)})

    # empty host tier -> None.
    assert r.peek_oldest_evictable_host(EvictParams(num_tokens=1)) is None

    r.tree_core.evictable_host_leaves = {_Leaf(30.0), _Leaf(10.0), _Leaf(50.0)}
    assert r.peek_oldest_evictable_host(EvictParams(num_tokens=1)) == 10.0

    # dimension gating: mamba-only budget with an empty host mamba LRU -> None
    # (full/swa leaves are NOT consulted when num_tokens/swa_num_tokens are 0).
    assert r.peek_oldest_evictable_host(EvictParams(mamba_num=1)) is None

    # disabled cache never reports an evictable age.
    r.disable = True
    assert r.peek_oldest_evictable_host(EvictParams(num_tokens=1)) is None


def test_radix_host_peek_does_not_rank_device_backed_candidates():
    r = _make_radix({BASE_COMPONENT_TYPE: _FakeComp(BASE_COMPONENT_TYPE, 0)})
    oldest, newer, blocked = _Leaf(10.0), _Leaf(20.0), _Leaf(1.0)
    r.tree_core.evictable_device_leaves = {oldest, newer, blocked}
    r._host_component_is_device_backed = lambda node, _: node is not blocked

    def unexpected_priority(_):
        raise AssertionError("host peek must not rank eviction candidates")

    r.tree_core.eviction_strategy = SimpleNamespace(get_priority=unexpected_priority)
    assert r.peek_oldest_evictable_host(EvictParams(num_tokens=1, device_backed_only=True)) == 10.0


# --- PIC mocks ---------------------------------------------------------------
class _FakeMambaHostPool:
    def __init__(self):
        self.freed = []

    def free(self, idx):
        self.freed.append(idx)


class _HostEntry:
    def __init__(self, host_pool):
        self.host_pool = host_pool


class _MemPoolHost:
    def __init__(self, mamba_pool):
        self.entry_map = {PoolName.MAMBA: _HostEntry(mamba_pool)}


class _FakeCtrl:
    """Minimal controller for _pic_host_free: evict_host records KV host frees,
    mem_pool_host.entry_map[MAMBA].host_pool.free records mamba host frees."""

    def __init__(self):
        self.kv_freed = []
        self.mamba_pool = _FakeMambaHostPool()
        self.mem_pool_host = _MemPoolHost(self.mamba_pool)

    def evict_host(self, host_indices, backup_only=True):
        self.kv_freed.append(host_indices)


def _make_picache():
    pic = object.__new__(PICache)
    pic._hicache_controller = _FakeCtrl()
    pic._entries = {}
    pic._host_lru = []
    pic._pic_pending = {}
    return pic


def _host_entry(pic, seg_hash, ntokens, last_access):
    # host-only: host copy present, device absent (full_kv_slots None).
    e = SegmentEntry(
        seg_hash=seg_hash,
        full_kv_slots=None,
        mamba_state_slot=-1,
        token_ids=torch.arange(ntokens, dtype=torch.int64),
        last_access_time=last_access,
        host_value=torch.arange(ntokens, dtype=torch.int64),
        mamba_host_value=1,
    )
    pic._entries[seg_hash] = e
    pic._host_lru.append(e)  # append = newest at end, oldest at front.
    return e


def test_pic_evict_host_pops_lru_to_budget():
    pic = _make_picache()
    _host_entry(pic, b"h0", 4, 10.0)  # oldest -> evicted first
    _host_entry(pic, b"h1", 4, 20.0)
    _host_entry(pic, b"h2", 4, 30.0)

    res = pic.evict_host(EvictParams(num_tokens=6))

    assert isinstance(res, EvictResult)
    # 4 < 6 -> pop a second victim; 8 >= 6 -> stop. Two host-only victims freed.
    assert res.num_tokens_evicted == 8, res.num_tokens_evicted
    assert res.mamba_num_evicted == 2, res.mamba_num_evicted
    assert len(pic._host_lru) == 1, "one host entry should remain"
    assert b"h0" not in pic._entries and b"h1" not in pic._entries
    assert b"h2" in pic._entries, "youngest entry wrongly evicted"
    # host slots actually freed via the shared free primitives.
    assert len(pic._hicache_controller.kv_freed) == 2
    assert len(pic._hicache_controller.mamba_pool.freed) == 2


def test_pic_evict_host_mamba_budget():
    pic = _make_picache()
    _host_entry(pic, b"m0", 4, 10.0)
    _host_entry(pic, b"m1", 4, 20.0)

    res = pic.evict_host(EvictParams(num_tokens=0, mamba_num=1))

    assert res.mamba_num_evicted == 1, res.mamba_num_evicted
    assert res.num_tokens_evicted == 4  # one victim frees KV + mamba together
    assert len(pic._host_lru) == 1


def test_pic_evict_host_empty_returns_zero():
    pic = _make_picache()
    res = pic.evict_host(EvictParams(num_tokens=100, mamba_num=5))
    assert res.num_tokens_evicted == 0 and res.mamba_num_evicted == 0


def test_pic_peek_oldest_evictable_host():
    pic = _make_picache()
    # empty host tier -> None.
    assert pic.peek_oldest_evictable_host(EvictParams(num_tokens=1)) is None

    _host_entry(pic, b"h0", 4, 30.0)
    _host_entry(pic, b"h1", 4, 10.0)
    _host_entry(pic, b"h2", 4, 50.0)
    assert pic.peek_oldest_evictable_host(EvictParams(num_tokens=1)) == 10.0

    # a stale device-resident entry on the list (rebound by load-back) is NOT
    # host-only, so _host_only excludes it despite its very old age.
    stale = _host_entry(pic, b"stale", 4, 1.0)
    stale.full_kv_slots = torch.arange(4, dtype=torch.int64)
    assert pic.peek_oldest_evictable_host(EvictParams(num_tokens=1)) == 10.0


def test_pic_host_evict_uses_refreshed_access_time():
    pic = _make_picache()
    a = _host_entry(pic, b"a", 4, 1.0)
    _host_entry(pic, b"b", 4, 2.0)
    a.last_access_time = 3.0

    res = pic.evict_host(EvictParams(mamba_num=1))

    assert res.mamba_num_evicted == 1
    assert b"a" in pic._entries
    assert b"b" not in pic._entries


if __name__ == "__main__":
    test_radix_evict_host_frees_leaves_to_budget()
    test_radix_peek_oldest_evictable_host()
    test_pic_evict_host_pops_lru_to_budget()
    test_pic_evict_host_mamba_budget()
    test_pic_evict_host_empty_returns_zero()
    test_pic_peek_oldest_evictable_host()
    test_pic_host_evict_uses_refreshed_access_time()
    print("OK: radix evict_host budgets + peek_oldest_evictable_host")
    print("OK: PIC evict_host LRU-to-budget + mamba budget + peek host age")


def test_nebula_components_use_native_insert_locks_and_eviction():
    from sglang.srt.mem_cache.base_prefix_cache import InsertParams, MatchPrefixParams
    from sglang.srt.mem_cache.cache_init_params import CacheInitParams
    from sglang.srt.mem_cache.radix_cache import RadixKey

    freed = []
    allocator = SimpleNamespace(
        device="cpu", page_size=1,
        free_segments=lambda segments: freed.extend(indices.clone() for indices, _ in segments),
        free_segment=lambda indices, **_: freed.append(indices.clone()),
    )
    cache = UnifiedRadixCache(CacheInitParams(
        disable=False, req_to_token_pool=None, token_to_kv_pool_allocator=allocator,
        page_size=1, tree_components=(ComponentType.FULL,),
    ))
    key = RadixKey([1, 2, 3, 4])
    cache.insert(InsertParams(key=key, value=torch.arange(10, 14)))
    result = cache.match_prefix(MatchPrefixParams(key=key))
    assert result.device_prefix_len == 4
    assert cache.path_device_indices(result.last_device_node).tolist() == [10, 11, 12, 13]
    lock = cache.lock(result.last_device_node)
    assert cache.evict_local(EvictParams(num_tokens=4)).num_tokens_evicted == 0
    cache.unlock(lock)
    assert cache.evict_local(EvictParams(num_tokens=4)).num_tokens_evicted == 4
    assert len(freed) == 1 and freed[0].tolist() == [10, 11, 12, 13]
