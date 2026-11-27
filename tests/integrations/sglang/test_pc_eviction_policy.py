"""PC victim selection uses the same frequency for Full and hybrid state pools."""

from types import SimpleNamespace

import pytest
import torch

from nebula.integrations.sglang.cache.radix import NebulaRadixCache
from sglang.srt.mem_cache.base_prefix_cache import EvictParams, InsertParams, MatchPrefixParams
from sglang.srt.mem_cache.cache_init_params import CacheInitParams
from sglang.srt.mem_cache.memory_pool import HybridReqToTokenPool
from sglang.srt.mem_cache.radix_cache import RadixKey
from sglang.srt.mem_cache.unified_cache.components import ComponentType
from sglang.test.test_utils import published_topology

FULL, MAMBA = ComponentType.FULL, ComponentType.MAMBA


@pytest.fixture(autouse=True)
def native_runtime(monkeypatch):
    monkeypatch.setenv("PIC_BACKED_EVICT_FIRST", "0")
    monkeypatch.setenv("PIC_HOST_DEVICE_EVICT_FIRST", "0")
    with published_topology(device="cpu") as args:
        args._mamba_cache_chunk_size = 1
        yield


def cache_with_nodes(policy, hybrid=False, session=False):
    freed = []
    pool = object.__new__(HybridReqToTokenPool)
    pool.mamba_allocator = SimpleNamespace(free=freed.append)
    allocator = SimpleNamespace(device="cpu", page_size=1, free=freed.append,
        free_segment=lambda indices, **_: freed.append(indices),
        free_segments=lambda segments: freed.extend(indices for indices, _ in segments))
    cache = NebulaRadixCache(CacheInitParams(
        disable=False, req_to_token_pool=pool, token_to_kv_pool_allocator=allocator,
        page_size=1, tree_components=(FULL, MAMBA) if hybrid else (FULL,),
        eviction_policy=policy, enable_session_radix_cache=session, tree_core_backend="python"))
    nodes = []
    for age, frequency in ((1, 10), (2, 1), (3, 20)):
        node = cache.tree_core._new_node()
        node.parent = cache.root_node
        node.key = RadixKey([age])
        node.last_access_time, node.hit_count = age, frequency
        node.component_data[FULL].value = torch.tensor([age])
        cache.tree_core.component_evictable_size_[FULL] += 1
        if hybrid:
            node.component_data[MAMBA].value = torch.tensor([100 + age])
            cache.tree_core.component_evictable_size_[MAMBA] += 1
            cache.tree_core.lru_lists[MAMBA].insert_mru(node)
        cache.root_node.children[node.key.child_key(1)] = node
        cache.tree_core._update_evictable_leaf_sets(node)
        nodes.append(node)
    return cache, nodes


@pytest.mark.parametrize("policy,victim", [("lru", 0), ("lfu", 1)])
@pytest.mark.parametrize("hybrid", [False, True])
@pytest.mark.parametrize("session", [False, True])
def test_pc_eviction_selects_real_victim(policy, victim, hybrid, session):
    cache, nodes = cache_with_nodes(policy, hybrid, session)
    result = cache.evict_local(EvictParams(mamba_num=1) if hybrid else EvictParams(num_tokens=1))
    assert result.mamba_num_evicted == 1 if hybrid else result.num_tokens_evicted == 1
    assert nodes[victim].key.child_key(1) not in cache.root_node.children
    assert all(node.key.child_key(1) in cache.root_node.children for i, node in enumerate(nodes) if i != victim)


@pytest.mark.parametrize("write_back", [False, True])
def test_lfu_counts_insert_and_match_and_preserves_frequency_on_split(write_back):
    cache, _ = cache_with_nodes("lfu")
    cache.is_write_back = write_back
    cache.insert(InsertParams(key=RadixKey([7, 8]), value=torch.tensor([7, 8])))
    leaf = cache.tree_core.node_by_id(cache.match_prefix(MatchPrefixParams(key=RadixKey([7, 8]))).last_device_node)
    assert leaf.hit_count == 2
    cache.match_prefix(MatchPrefixParams(key=RadixKey([7, 8])))
    assert leaf.hit_count == 3
    result = cache.match_prefix(MatchPrefixParams(key=RadixKey([7])))
    prefix = cache.tree_core.node_by_id(result.last_device_node)
    assert prefix is leaf.parent and prefix.hit_count == 4 and leaf.hit_count == 3


@pytest.mark.parametrize("blocked", ["lock", "pending", "unbacked"])
def test_lfu_mamba_eviction_preserves_backed_filter_and_lock(blocked):
    cache, nodes = cache_with_nodes("lfu", hybrid=True)
    for node in nodes:
        for ct in (FULL, MAMBA):
            node.component_data[ct].host_value = torch.tensor([node.id])
    cold = nodes[1]
    if blocked == "lock":
        cold.component_data[MAMBA].lock_ref = 1
        cache.tree_core._update_evictable_leaf_sets(cold)
    elif blocked == "pending":
        cold.write_through_pending_id = cold.id
    else:
        cold.component_data[MAMBA].host_value = None
    result = cache.evict_local(EvictParams(mamba_num=1, host_backed_only=True))
    assert result.mamba_num_evicted == 1
    assert nodes[0].component_data[MAMBA].value is None
    assert cold.component_data[MAMBA].value is not None


@pytest.mark.parametrize("policy,victim", [("lru", 0), ("lfu", 1)])
@pytest.mark.parametrize("device_backed", [False, True])
def test_pc_host_mamba_eviction_selects_real_victim(policy, victim, device_backed):
    cache, nodes = cache_with_nodes(policy, hybrid=True)
    cache.host_pool_group = SimpleNamespace(free=lambda *args, **kwargs: None)
    cache.components[FULL].free_host_values = lambda values: None
    for node in nodes:
        for ct in (FULL, MAMBA):
            node.component_data[ct].host_value = torch.tensor([node.id])
        if not device_backed:
            cache.tree_core.lru_lists[MAMBA].remove_node(node)
            node.component_data[FULL].value = None
            node.component_data[MAMBA].value = None
            cache.tree_core.host_lru_lists[MAMBA].insert_mru(node)
        cache.tree_core._update_evictable_leaf_sets(node)
    cache.evict_host_budget(EvictParams(mamba_num=1, device_backed_only=device_backed))
    assert nodes[victim].component_data[MAMBA].host_value is None
    assert all(node.component_data[MAMBA].host_value is not None for i, node in enumerate(nodes) if i != victim)


@pytest.mark.parametrize("policy,victim", [("lru", 0), ("lfu", 1)])
@pytest.mark.parametrize("session", [False, True])
def test_mamba_internal_state_uses_policy_without_evicting_full(policy, victim, session):
    cache, nodes = cache_with_nodes(policy, hybrid=True, session=session)
    for node in nodes:
        child = cache.tree_core._new_node()
        child.parent, child.key = node, RadixKey([10])
        child.component_data[FULL].value = torch.tensor([10])
        node.children[10] = child
        cache.tree_core.component_evictable_size_[FULL] += 1
        cache.tree_core._update_evictable_leaf_sets(child)
        cache.tree_core._update_evictable_leaf_sets(node)
    result = cache.evict_local(EvictParams(mamba_num=1))
    assert result.mamba_num_evicted == 1 and result.num_tokens_evicted == 0
    assert nodes[victim].component_data[MAMBA].value is None
    assert all(node.component_data[FULL].value is not None for node in nodes)
    assert all(node.component_data[MAMBA].value is not None for i, node in enumerate(nodes) if i != victim)
