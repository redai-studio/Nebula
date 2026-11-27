"""Cold positions, native backup/ACK safety, and policy plumbing (CPU pools)."""

import argparse
from types import SimpleNamespace
from unittest.mock import patch

import pytest
import torch

from sglang.srt.mem_cache.base_prefix_cache import EvictParams
from sglang.srt.mem_cache.cache_init_params import CacheInitParams
from sglang.srt.mem_cache.memory_pool import HybridReqToTokenPool
from sglang.srt.mem_cache.radix_cache import RadixKey
from nebula.integrations.sglang.cache.uni_cache import UniCache
from sglang.srt.mem_cache.unified_cache.components import ComponentType
from nebula.integrations.sglang.cache.radix import NebulaRadixCache as UnifiedRadixCache
from nebula.integrations.sglang.cache.picache import SegmentEntry
from sglang.srt.server_args import ServerArgs
from nebula.integrations.sglang.server_args import PICServerArgs
from .cache_fixtures import (
    _mk_write_picache,
    _StubWriteController,
)


@pytest.fixture(autouse=True)
def native_runtime():
    from sglang.test.test_utils import published_topology

    with published_topology(device="cpu") as args:
        args._mamba_cache_chunk_size = 1
        yield


FULL, MAMBA = ComponentType.FULL, ComponentType.MAMBA


class Controller(_StubWriteController):
    def __init__(self, policy="write_through_lru"):
        super().__init__(policy)
        self.mem_pool_host = SimpleNamespace(available_size=lambda: 10000, anchor_entry=SimpleNamespace(host_pool=SimpleNamespace(shared_allocation_domain=None), host_evict_fn=None))
        self.ack_write_queue = []
        self.ack_load_queue = []
        self.batches = []
        self.fail = False
        self.attempted = []

    def write(self, *args, **kwargs):
        self.attempted.append(kwargs["node_id"])
        if self.fail:
            return None
        return super().write(*args, **kwargs)

    def start_writing(self):
        if self.write_queue:
            self.batches.append(list(self.write_queue))
        super().start_writing()


def pic_cache(ctrl, size=3):
    pic = _mk_write_picache(ctrl)
    pic.write_lru_size = size
    pic._host_lru = []
    pic.disable = False
    pic._replica_evict_first = False
    pic.token_to_kv_pool_allocator = SimpleNamespace(free=lambda x: None)
    pic.mamba_allocator = SimpleNamespace(free=lambda x: None)
    return pic


def entry(pic, name, age, **kwargs):
    e = SegmentEntry(
        seg_hash=name.encode(),
        token_ids=None,
        full_kv_slots=torch.tensor([age, age + 1]),
        mamba_state_slot=age,
        last_access_time=age,
        **kwargs
    )
    pic._entries[e.seg_hash] = e
    return e


def radix_cache(ctrl, size=3, mamba=True):
    pool = object.__new__(HybridReqToTokenPool)
    pool.mamba_allocator = SimpleNamespace(free=lambda x: None)
    allocator = SimpleNamespace(device="cpu", page_size=1, free=lambda x: None, free_segments=lambda segments: None, free_segment=lambda indices, **_: None)
    cache = UnifiedRadixCache(
        CacheInitParams(
            disable=False,
            req_to_token_pool=pool,
            token_to_kv_pool_allocator=allocator,
            page_size=1,
            tree_components=(FULL, MAMBA) if mamba else (FULL,),
        )
    )
    cache.cache_controller = ctrl
    cache.write_lru_size = size
    cache.write_through_threshold = (float("inf") if ctrl.write_policy == "write_through_lru" else 1 if ctrl.write_policy == "write_through" else 2)
    cache.tree_core.enable_hicache = True
    cache.is_write_back = ctrl.write_policy == "write_back"
    return cache


def node(cache, age, parent=None):
    n = cache.tree_core._new_node()
    n.parent = parent or cache.root_node
    n.key = RadixKey([age, age + 1000])
    n.component_data[FULL].value = torch.tensor([age, age + 1000])
    cache.tree_core.component_evictable_size_[FULL] += 2
    if MAMBA in cache.tree_components:
        n.component_data[MAMBA].value = torch.tensor([age])
        cache.tree_core.component_evictable_size_[MAMBA] += 1
        cache.tree_core.lru_lists[MAMBA].insert_mru(n)
    n.last_access_time = age
    n.parent.children[n.key.child_key(1)] = n
    cache.tree_core._update_evictable_leaf_sets(n.parent)
    cache.tree_core._update_evictable_leaf_sets(n)
    return n


def _write_backup(cache, node):
    return cache._execute_and_commit_kv_backup(cache.tree_core.build_backup_kv_action(node.id))


def prepare(cache):
    assert hasattr(cache, "prepare_lru_writes"), "missing cold-window selector"
    cache.prepare_lru_writes()


@pytest.mark.parametrize("replica_first", [False, True])
def test_pic_window_counts_backed_pending_excludes_non_sources(replica_first):
    ctrl = Controller()
    pic = pic_cache(ctrl)
    pic._replica_evict_first = replica_first
    entry(pic, "replica", -4, is_replica=True)
    entry(pic, "active", -3, lock_ref=1)
    host = entry(pic, "host", -2, host_value=torch.tensor([1]))
    host.full_kv_slots = None
    loading = entry(pic, "loading", -1)
    pic._pic_pending[-999] = (loading, "load", None)
    a = entry(pic, "a", 1, host_value=torch.tensor([1]))
    b, c, d = [entry(pic, name, i) for i, name in enumerate("bcd", 2)]
    pic._pic_host_write(b)
    ctrl.calls.clear()
    before = [(e.last_access_time, e.hit_count) for e in (a, b, c, d)]
    prepare(pic)
    prepare(pic)
    assert [call[0].tolist() for call in ctrl.calls] == [[3, 4]]
    assert [(e.last_access_time, e.hit_count) for e in (a, b, c, d)] == before
    assert d.host_value is None


def test_pic_failed_alloc_does_not_advance_window_and_ack_keeps_source():
    ctrl = Controller()
    pic = pic_cache(ctrl, 1)
    a, b = entry(pic, "a", 1), entry(pic, "b", 2)
    ctrl.fail = True
    prepare(pic)
    assert a.host_value is None and b.host_value is None and not pic._pic_pending
    assert len(ctrl.attempted) == 1
    ctrl.fail = False
    prepare(pic)
    assert pic.evict(EvictParams(num_tokens=2)).num_tokens_evicted == 2
    assert a.full_kv_slots is not None and b.seg_hash not in pic._entries
    ack = next(iter(pic._pic_pending))
    pic.on_hicache_ack(ack)
    assert a.full_kv_slots is not None and not pic._pic_pending
    assert len(ctrl.calls) == 1  # unbacked eviction drops; never synchronous save


@pytest.mark.parametrize(
    "policy,writes",
    [
        ("write_through_lru", 0),
        ("write_back", 0),
        ("write_through", 1),
        ("write_through_selective", 1),
    ],
)
def test_hits_only_trigger_old_through_policies(policy, writes):
    ctrl = Controller(policy)
    pic = pic_cache(ctrl)
    e = entry(pic, "a", 1)
    pic._pic_inc_hit_count(e)
    pic._pic_inc_hit_count(e)
    assert len(ctrl.calls) == writes
    ctrl = Controller(policy)
    radix = radix_cache(ctrl)
    n = node(radix, 1)
    for _ in range(2):
        if radix.tree_core._inc_hit_count_and_check(n):
            _write_backup(radix, n)
    assert len(ctrl.calls) == writes


def test_radix_pending_leaf_counts_until_ack_and_unchanged_after_ack():
    ctrl = Controller()
    cache = radix_cache(ctrl)
    a, b, c, d = [node(cache, i) for i in range(1, 5)]
    _write_backup(cache, a)
    cache._finish_write_through_ack(a.id)
    _write_backup(cache, b)
    assert b not in cache.tree_core.evictable_device_leaves
    ctrl.calls.clear()
    before = [(n.last_access_time, n.hit_count) for n in (a, b, c, d)]
    prepare(cache)
    prepare(cache)
    assert [call[1] for call in ctrl.calls] == [c.id]
    assert [(n.last_access_time, n.hit_count) for n in (a, b, c, d)] == before
    assert c not in cache.tree_core.evictable_device_leaves and not d.backuped
    cache._finish_write_through_ack(b.id)
    cache._finish_write_through_ack(c.id)
    prepare(cache)
    assert len(ctrl.calls) == 1 and not c.evicted


def test_radix_internal_mamba_and_required_ancestors_share_deferred_batch():
    ctrl = Controller()
    cache = radix_cache(ctrl, 1)
    parent = node(cache, 10)
    internal = node(cache, 1, parent)
    child = node(cache, 20, internal)
    prepare(cache)
    assert [call[1] for call in ctrl.calls] == [parent.id, internal.id]
    assert ctrl.start_writing_calls == 0
    assert not child.backuped
    prepare(cache)
    assert len(ctrl.calls) == 2
    assert internal.component_data[MAMBA].host_value is not None


def test_radix_split_pending_stays_in_window_and_ack_releases_fragments():
    ctrl = Controller()
    cache = radix_cache(ctrl, 1)
    cold, hot = node(cache, 1), node(cache, 2)
    prepare(cache)
    prefix, action = cache.tree_core._split_node(cold.key, cold, 1)
    if action is not None:
        cache._apply_cache_action(action)
    # Splitting is an access; make fragments cold again to exercise pending counting.
    prefix.last_access_time = cold.last_access_time = 0
    prepare(cache)
    assert len(ctrl.calls) == 1 and not hot.backuped
    cache._finish_write_through_ack(cold.id)
    for n in (prefix, cold):
        assert n.write_through_pending_id is None
        assert n.component_data[FULL].lock_ref == 0
        assert not n.evicted


def test_radix_excludes_active_host_only_loads_and_drops_unbacked():
    ctrl = Controller()
    cache = radix_cache(ctrl, 1, mamba=False)
    active, loading, host, fresh = [node(cache, i) for i in range(1, 5)]
    cache.inc_lock_ref(active.id)
    cache.inc_lock_ref(loading.id)
    cache.ongoing_load_back[loading.id] = object()
    _write_backup(cache, host)
    cache._finish_write_through_ack(host.id)
    cache._demote(host.id, {ct: 0 for ct in cache.tree_components})
    ctrl.calls.clear()
    ctrl.attempted.clear()
    node(cache, 5)
    ctrl.fail = True
    prepare(cache)
    assert ctrl.attempted == [fresh.id]
    assert not fresh.backuped and not ctrl.calls
    assert cache.evict(EvictParams(num_tokens=2)).num_tokens_evicted == 2
    assert fresh.key.child_key(1) not in cache.root_node.children
    assert not ctrl.calls


@pytest.mark.parametrize("shared", [False, True])
def test_tick_submits_once_for_standalone_or_shared_cache(shared):
    ctrl = Controller()
    radix = radix_cache(ctrl, 1)
    n = node(radix, 1)
    tick = radix
    if shared:
        pic = pic_cache(ctrl, 1)
        entry(pic, "a", 1)
        tick = object.__new__(UniCache)
        tick.pic, tick.radix = pic, radix
        radix.foreign_ack_handler = pic.try_hicache_ack
    tick.check_hicache_events()
    assert len(ctrl.batches) == 1
    assert ctrl.batches[0][-1] == n.id
    assert len(ctrl.batches[0]) == (2 if shared else 1)
    tick.check_hicache_events()
    assert len(ctrl.batches) == 1


def test_cli_policy_size_and_validation():
    parser = argparse.ArgumentParser()
    ServerArgs.add_cli_args(parser)
    args = parser.parse_args(
        [
            "--model-path",
            "unused",
            "--hicache-write-policy",
            "write_through_lru",
            "--hicache-write-lru-size",
            "3",
        ]
    )
    assert args.hicache_write_lru_size == 3
    default = parser.parse_args(["--model-path", "unused"])
    assert default.hicache_write_policy is None
    assert default.hicache_write_lru_size == 8
    for size in (0, -1):
        sa = SimpleNamespace()
        sa.pic_enable = True
        sa.hicache_write_policy = "write_through_lru"
        sa.hicache_write_lru_size = size
        sa.enable_hierarchical_cache = False
        sa.disaggregation_decode_enable_offload_kvcache = False
        with pytest.raises(ValueError):
            PICServerArgs.configure_pic_hicache(sa)


@pytest.mark.parametrize(
    "pic,hierarchical,radix,bypass,expected",
    [
        (True, True, True, False, "write_through_lru"),
        (False, True, True, False, "write_through"),
        (True, False, True, False, "write_through"),
        (True, True, False, False, "write_through"),
        (True, True, True, True, "write_through"),
    ],
)
def test_omitted_policy_resolves_for_supported_pic_unicache_only(
    pic, hierarchical, radix, bypass, expected
):
    sa = SimpleNamespace()
    sa.hicache_write_policy = None
    sa.hicache_write_lru_size = 8
    sa.pic_enable = pic
    sa.enable_hierarchical_cache = hierarchical
    sa.disable_radix_cache = not radix
    sa.disaggregation_decode_enable_offload_kvcache = False
    sa._resolve_layout_io_compatibility = lambda: None
    sa._resolve_storage_layout_compatibility = lambda: None
    sa._resolve_unified_kv_hicache_compatibility = lambda: None
    with patch.dict("os.environ", {"PIC_DISABLE_UNICACHE": "1" if bypass else ""}):
        result = PICServerArgs.configure_pic_hicache(sa)
    assert result["hicache_write_policy"] == expected


def test_explicit_policy_precedes_pic_unicache_default():
    sa = SimpleNamespace()
    sa.hicache_write_policy = "write_through_selective"
    sa.hicache_write_lru_size = 8
    sa.pic_enable = True
    sa.enable_hierarchical_cache = True
    sa.disable_radix_cache = False
    sa.disaggregation_decode_enable_offload_kvcache = False
    sa._resolve_layout_io_compatibility = lambda: None
    sa._resolve_storage_layout_compatibility = lambda: None
    sa._resolve_unified_kv_hicache_compatibility = lambda: None
    with patch.dict("os.environ", {"PIC_DISABLE_UNICACHE": ""}):
        result = PICServerArgs.configure_pic_hicache(sa)
    assert result["hicache_write_policy"] == "write_through_selective"


@pytest.mark.parametrize("backend", [None, "custom"])
def test_disabled_pic_rejects_explicit_lru_policy_before_construction(backend):
    from nebula.integrations.sglang.cache.factory import validate_cache_configuration

    ctx = SimpleNamespace(
        server_args=SimpleNamespace(
            pic_enable=False, hicache_write_policy="write_through_lru",
            radix_cache_backend=backend, enable_lmcache=False, enable_flexkv=False,
        ),
        enable_hierarchical_cache=True, disable_radix_cache=False,
    )
    with pytest.raises(ValueError, match="requires pic_enable=True"):
        PICServerArgs.configure_pic_hicache(ctx.server_args)
    with pytest.raises(ValueError, match="requires pic_enable=True"):
        validate_cache_configuration(ctx)


@pytest.mark.parametrize("shared", [False, True])
def test_init_wiring_uses_nondefault_window_on_qwen_cache_path(shared):
    from sglang.srt.mem_cache.registry import create_unified_radix_cache
    from nebula.integrations.sglang.cache.factory import build_cache

    ctrl = Controller()
    ctrl.layer_done_counter = object()
    seed = radix_cache(ctrl)
    params = CacheInitParams(
        disable=False, req_to_token_pool=seed.req_to_token_pool,
        token_to_kv_pool_allocator=seed.token_to_kv_pool_allocator,
        page_size=1, tree_components=(FULL, MAMBA),
    )
    seed.req_to_token_pool.mamba_pool = object()
    sa = SimpleNamespace(
        pic_enable=shared, hicache_write_policy="write_through_lru",
        hicache_write_lru_size=1, page_size=1, pic_rope=False, pic_recompute_tokens=0,
        disaggregation_mode="null", pic_segment_min_tokens=-1,
        pic_checkpoint_algo=None, pic_redknot_enable=False,
    )
    ctx = SimpleNamespace(
        server_args=sa, params=params, is_hybrid_ssm=True, is_hybrid_swa=False,
        model_config=SimpleNamespace(hf_config=SimpleNamespace(architectures=["Qwen3_5MoeForConditionalGeneration"])),
        enable_hierarchical_cache=True, disable_radix_cache=False,
        full_tokens_per_layer=None,
        tp_worker=SimpleNamespace(register_hicache_layer_transfer_counter=lambda _: None),
    )

    def attach(cache, *_args, **_kwargs):
        cache.cache_controller = ctrl

    with patch(
        "sglang.srt.mem_cache.hybrid_cache.hybrid_pool_assembler.attach_hybrid_pool_to_unified_cache",
        side_effect=attach,
    ):
        cache = build_cache(ctx) if shared else create_unified_radix_cache(ctx, cache_class=UnifiedRadixCache)
    radix = cache.radix if shared else cache
    a, b = node(radix, 1), node(radix, 2)
    if shared:
        pa, pb = entry(cache.pic, "a", 1), entry(cache.pic, "b", 2)
    cache.check_hicache_events()
    assert a.backuped and not b.backuped
    if shared:
        assert pa.host_value is not None and pb.host_value is None
    assert len(ctrl.batches) == 1


def test_shared_ack_waits_for_completion_then_keeps_device_copies():
    ctrl = Controller()
    radix, pic = radix_cache(ctrl, 1), pic_cache(ctrl, 1)
    e, n = entry(pic, "a", 1), node(radix, 1)
    cache = object.__new__(UniCache)
    cache.pic, cache.radix = pic, radix
    radix.foreign_ack_handler = pic.try_hicache_ack
    cache.check_hicache_events()
    event = SimpleNamespace(ready=False)
    event.query = lambda: event.ready
    event.synchronize = lambda: None
    ctrl.ack_write_queue.append(SimpleNamespace(finish_event=event, node_ids=list(ctrl.batches[0])))
    cache.check_hicache_events()
    assert pic._pic_pending and radix.ongoing_write_through
    assert pic.evict(EvictParams(num_tokens=2)).num_tokens_evicted == 0
    assert radix.evict(EvictParams(num_tokens=2, mamba_num=1)).num_tokens_evicted == 0
    event.ready = True
    cache.check_hicache_events()
    assert not pic._pic_pending and not radix.ongoing_write_through
    assert e.full_kv_slots is not None and not n.evicted


@pytest.mark.parametrize(
    "policy", ["write_through", "write_through_selective", "write_back"]
)
def test_old_tick_pumps_pic_before_radix_ack(policy):
    ctrl = Controller(policy)
    pic, radix = pic_cache(ctrl), radix_cache(ctrl)
    e = entry(pic, "a", 1)
    pic._pic_host_write(e)
    cache = object.__new__(UniCache)
    cache.pic, cache.radix = pic, radix
    radix.foreign_ack_handler = pic.try_hicache_ack
    event = SimpleNamespace(query=lambda: bool(ctrl.batches), synchronize=lambda: None)
    ctrl.ack_write_queue.append(SimpleNamespace(finish_event=event, node_ids=list(pic._pic_pending)))
    cache.check_hicache_events()
    assert len(ctrl.batches) == 1 and not pic._pic_pending


@pytest.mark.parametrize(
    "policy", ["write_through", "write_through_selective", "write_back"]
)
def test_unused_window_size_does_not_reject_old_configuration(policy):
    sa = SimpleNamespace()
    sa.hicache_write_policy = policy
    sa.hicache_write_lru_size = 0
    PICServerArgs.configure_pic_hicache(sa)


def test_backed_mamba_ancestor_keeps_position_during_child_backup():
    ctrl = Controller()
    cache = radix_cache(ctrl, 2)
    parent = node(cache, 1)
    child = node(cache, 2, parent)
    hot = node(cache, 3)
    _write_backup(cache, parent)
    cache._finish_write_through_ack(parent.id)
    ctrl.calls.clear()
    prepare(cache)
    assert parent.component_data[FULL].lock_ref == 1
    assert parent.component_data[MAMBA].lock_ref == 0
    prepare(cache)
    assert [call[1] for call in ctrl.calls] == [child.id]
    assert not hot.backuped


def test_fresh_mamba_ancestor_of_active_request_is_not_a_write_source():
    ctrl = Controller()
    cache = radix_cache(ctrl, 1)
    parent = node(cache, 1)
    child = node(cache, 2, parent)
    hot = node(cache, 3)
    cache.inc_lock_ref(child.id)
    prepare(cache)
    assert [call[1] for call in ctrl.calls] == [hot.id]
    assert not parent.backuped and not child.backuped


@pytest.mark.parametrize("dimension", ["num_tokens", "mamba_num"])
@pytest.mark.parametrize(
    "blocked", [None, "missing_full", "missing_aux", "pending", "full_lock", "aux_lock"]
)
def test_backed_eviction_preserves_entire_full_aux_cascade(dimension, blocked):
    cache = radix_cache(Controller())
    victim = node(cache, 1)
    full, aux = victim.component_data[FULL], victim.component_data[MAMBA]
    full.host_value = torch.tensor([101, 102])
    aux.host_value = torch.tensor([103])
    if blocked == "missing_full":
        full.host_value = None
    elif blocked == "missing_aux":
        aux.host_value = None
    elif blocked == "pending":
        victim.write_through_pending_id = victim.id
    elif blocked == "full_lock":
        full.lock_ref = 1
    elif blocked == "aux_lock":
        aux.lock_ref = 1
    params = EvictParams(**{dimension: 1}, host_backed_only=True)
    assert (cache.peek_oldest_evictable(params) is None) == (blocked is not None)
    result = cache.evict(params)
    if blocked is None:
        assert (result.num_tokens_evicted, result.mamba_num_evicted) == (2, 1)
        assert full.value is None and aux.value is None
        assert full.host_value is not None and aux.host_value is not None
    else:
        assert (result.num_tokens_evicted, result.mamba_num_evicted) == (0, 0)
        assert full.value is not None and aux.value is not None
