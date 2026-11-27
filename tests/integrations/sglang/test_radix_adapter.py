"""Nebula eviction policy uses the native radix ownership and eviction loops."""

from types import SimpleNamespace

import pytest
import torch

from nebula.integrations.sglang.cache.radix import NebulaRadixCache
from sglang.srt.mem_cache.base_prefix_cache import EvictParams, InsertParams
from sglang.srt.mem_cache.cache_init_params import CacheInitParams
from sglang.srt.mem_cache.radix_cache import RadixKey
from sglang.srt.mem_cache.unified_cache.components import ComponentType
from sglang.srt.mem_cache.unified_radix_cache import UnifiedRadixCache


FULL = ComponentType.FULL


@pytest.mark.parametrize("case,expected", [
    ("stored", [101, 202]), ("partial", [101]), ("unaligned", [202]),
    ("failed", []), ("declined", []), ("unfinished", []),
    ("not_ready", []), ("scatter", []), ("hybrid", []),
    ("malformed", []), ("no_meta", []),
])
def test_full_prefix_store_records_reusable_boundaries(case, expected):
    cache, _, _ = cache_and_leaves(NebulaRadixCache)
    cache._uni_cache = SimpleNamespace(_pc_checkpoint_stores=[])
    params = InsertParams(key=RadixKey(list(range(10, 18))), value=torch.arange(8))
    result = cache.insert(params)
    req = SimpleNamespace(
        is_pic_combine=True, _pic_cache_feedback_ready=True,
        kv=SimpleNamespace(cache_protected_len=8),
        pic_load_meta={"cache_feedback": {"prefixes": [[101, 4], [202, 8], [303, 12]]}},
    )
    if case == "partial":
        req.kv.cache_protected_len = 6
    elif case == "unaligned":
        cache.page_size = 8
    elif case == "failed":
        result = None
    elif case == "declined":
        result.rotation_tail_declined = True
    elif case == "not_ready":
        req._pic_cache_feedback_ready = False
    elif case == "scatter":
        req.is_pic_combine = False
    elif case == "hybrid":
        cache.tree_components = (FULL, ComponentType.MAMBA)
    elif case == "malformed":
        req.pic_load_meta["cache_feedback"]["prefixes"] = [[-1, 4], [True, 4], [2**64, 4], [1, 0], [1, True], [1], None]
    elif case == "no_meta":
        req.pic_load_meta = None
    cache.components[FULL].cleanup_after_caching_req(req, case != "unfinished", result, params)
    assert [(e.op, e.seg_token_hash) for e in cache._uni_cache._pc_checkpoint_stores] == [
        ("pc_checkpoint_store", value) for value in expected
    ]


def cache_and_leaves(cache_cls):
    freed = []
    cache = cache_cls(
        CacheInitParams(
            disable=False,
            req_to_token_pool=None,
            token_to_kv_pool_allocator=SimpleNamespace(device="cpu", page_size=1, free=freed.append, free_segments=lambda segments: freed.extend(indices for indices, _ in segments), free_segment=lambda indices, **_: freed.append(indices)),
            page_size=1,
            tree_components=(FULL,),
            tree_core_backend="python",
        )
    )
    nodes = []
    for age in (1, 2):
        node = cache.tree_core._new_node()
        node.parent = cache.root_node
        node.key = RadixKey([age])
        node.component_data[FULL].value = torch.tensor([age])
        node.last_access_time = age
        cache.root_node.children[node.key.child_key(1)] = node
        cache.tree_core.component_evictable_size_[FULL] += 1
        cache.tree_core._update_evictable_leaf_sets(node)
        nodes.append(node)
    nodes[1].component_data[FULL].host_value = torch.tensor([20])
    return cache, nodes, freed


@pytest.mark.parametrize(
    "cache_cls,first", [(UnifiedRadixCache, 1), (NebulaRadixCache, 2)]
)
def test_backed_preference_is_confined_to_plugin_policy(monkeypatch, cache_cls, first):
    monkeypatch.setenv("PIC_BACKED_EVICT_FIRST", "1")
    cache, nodes, freed = cache_and_leaves(cache_cls)
    result = cache.evict(EvictParams(num_tokens=1))
    assert result.num_tokens_evicted == 1
    assert freed[0].tolist() == [first]
    assert nodes[2 - first].component_data[FULL].value is not None


@pytest.mark.parametrize("blocked", ["pending", "load", "device_lock", "host_lock"])
def test_host_backed_only_eviction_preserves_inflight_and_locked_nodes(monkeypatch, blocked):
    monkeypatch.setenv("PIC_HOST_DEVICE_EVICT_FIRST", "1")
    cache, nodes, _ = cache_and_leaves(NebulaRadixCache)
    node = nodes[1]
    if blocked == "pending":
        node.write_through_pending_id = node.id
    elif blocked == "load":
        cache.ongoing_load_back[node.id] = object()
    else:
        field = "lock_ref" if blocked == "device_lock" else "host_lock_ref"
        setattr(node.component_data[FULL], field, 1)
    result = cache.evict_host_budget(EvictParams(num_tokens=1, device_backed_only=True))
    assert result.num_tokens_evicted == 0
    assert node.component_data[FULL].host_value.tolist() == [20]


@pytest.mark.parametrize("externally_owned", [False, True])
def test_native_insertion_preserves_other_cache_slots(externally_owned):
    cache, _, freed = cache_and_leaves(NebulaRadixCache)
    slots = torch.tensor([41])
    external_live = slots if externally_owned else torch.empty(0, dtype=torch.int64)
    cache._uni_cache = SimpleNamespace(
        pic=SimpleNamespace(all_values_flatten=lambda: external_live)
    )
    cache.insert(InsertParams(key=RadixKey([1]), value=slots, prev_prefix_len=1))
    assert [value.tolist() for value in freed] == ([] if externally_owned else [[41]])


@pytest.mark.parametrize("cache_cls", [UnifiedRadixCache, NebulaRadixCache])
def test_native_host_api_selects_component_and_returns_int(cache_cls):
    cache = object.__new__(cache_cls)
    cache.tree_components = (FULL, ComponentType.MAMBA)
    cache._host_device_evict_first = False
    cache.host_memory_mode = "cache"
    seen = []

    def reclaim(budget, tracker):
        seen.append(budget)
        tracker[ComponentType.MAMBA] += budget

    cache.components = {ComponentType.MAMBA: SimpleNamespace(drive_host_eviction=reclaim)}
    def drive(component_type, budget):
        tracker = {FULL: 0, ComponentType.MAMBA: 0}
        reclaim(budget, tracker)
        return SimpleNamespace(tracker=tracker, device_frees={}, host_frees={})

    cache.tree_core = SimpleNamespace(drive_host_eviction=drive)
    result = cache.evict_host(2, ComponentType.MAMBA)
    assert type(result) is int and result == 2
    assert seen == [2]


def test_host_budget_accounts_for_cross_component_cascade():
    cache = object.__new__(NebulaRadixCache)
    cache.tree_components = (FULL, ComponentType.MAMBA)
    cache._host_device_evict_first = False
    cache.host_memory_mode = "cache"
    calls = []

    def reclaim_full(budget, tracker):
        calls.append((FULL, budget))
        tracker[FULL] += 4
        tracker[ComponentType.MAMBA] += 1

    def reclaim_mamba(budget, tracker):
        # Full eviction already satisfied the Mamba budget.
        assert tracker[ComponentType.MAMBA] == budget

    cache.components = {
        FULL: SimpleNamespace(drive_host_eviction=reclaim_full),
        ComponentType.MAMBA: SimpleNamespace(drive_host_eviction=reclaim_mamba),
    }
    def drive(component_type, budget):
        tracker = {FULL: 0, ComponentType.MAMBA: 0}
        cache.components[component_type].drive_host_eviction(budget, tracker)
        return SimpleNamespace(tracker=tracker, device_frees={}, host_frees={})

    cache.tree_core = SimpleNamespace(drive_host_eviction=drive)
    result = cache.evict_host_budget(EvictParams(num_tokens=4, mamba_num=1))
    assert (result.num_tokens_evicted, result.mamba_num_evicted) == (4, 1)
    assert calls == [(FULL, 4)]


def test_native_device_trigger_uses_shared_owner_without_recursion():
    from nebula.integrations.sglang.cache.uni_cache import UniCache

    cache, _, freed = cache_and_leaves(NebulaRadixCache)
    owner = object.__new__(UniCache)
    owner.radix = cache
    owner.pic = SimpleNamespace()
    owner._evict_policy = "prefix_first"
    cache._uni_cache = owner
    result = cache.evict(EvictParams(num_tokens=1))
    assert result.num_tokens_evicted == 1 and len(freed) == 1


def test_native_host_trigger_uses_shared_owner_without_recursion():
    from nebula.integrations.sglang.cache.uni_cache import UniCache

    cache = object.__new__(NebulaRadixCache)
    cache.tree_components = (FULL,)
    cache._host_device_evict_first = False
    cache.host_memory_mode = "cache"
    cache.components = {
        FULL: SimpleNamespace(
            drive_host_eviction=lambda budget, tracker: tracker.update({FULL: budget})
        )
    }
    owner = object.__new__(UniCache)
    owner.radix = cache
    owner.pic = SimpleNamespace()
    owner._evict_policy = "prefix_first"
    cache._uni_cache = owner
    cache.tree_core = SimpleNamespace(drive_host_eviction=lambda ct, n: SimpleNamespace(
        tracker={ct: n}, device_frees={}, host_frees={},
    ))
    assert cache.evict_host(3) == 3


@pytest.mark.parametrize("cache_cls,expected_trigger", [(UnifiedRadixCache, True), (NebulaRadixCache, False)])
def test_cold_window_uses_native_backup_threshold(monkeypatch, cache_cls, expected_trigger):
    cache, nodes, _ = cache_and_leaves(cache_cls)
    cache.write_through_threshold = 1
    monkeypatch.setattr(UnifiedRadixCache, "init_hicache", lambda cache, *_: setattr(
        cache, "cache_controller", SimpleNamespace(write_policy="write_through_lru")
    ))
    cache.init_hicache(SimpleNamespace(hicache_write_lru_size=8), None)
    cache.tree_core.enable_hicache = True
    assert cache.tree_core._inc_hit_count_and_check(nodes[0]) is expected_trigger


@pytest.mark.parametrize("cache_cls", [UnifiedRadixCache, NebulaRadixCache])
def test_non_pic_insertion_keeps_native_reconciliation(cache_cls):
    cache, _, freed = cache_and_leaves(cache_cls)
    cache.insert(
        InsertParams(key=RadixKey([1]), value=torch.tensor([41]), prev_prefix_len=1)
    )
    assert freed == []


@pytest.mark.parametrize(
    "cache_cls,first", [(UnifiedRadixCache, 1), (NebulaRadixCache, 2)]
)
def test_backed_flag_is_interpreted_only_by_plugin(cache_cls, first):
    cache, _, freed = cache_and_leaves(cache_cls)
    result = cache.evict(EvictParams(num_tokens=1, host_backed_only=True))
    assert result.num_tokens_evicted == 1
    assert freed[0].tolist() == [first]
