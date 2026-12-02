from types import SimpleNamespace
from unittest.mock import Mock, patch

import torch

from sglang.srt.disaggregation.utils import DisaggregationMode
from sglang.srt.managers.scheduler import Scheduler
from sglang.srt.mem_cache.base_prefix_cache import EvictResult
from sglang.srt.mem_cache.hicache_storage import PoolName, PoolTransfer
from sglang.srt.mem_cache.pool_host.group import HostPoolGroup
from sglang.srt.mem_cache.unified_cache.components import ComponentType
from sglang.srt.mem_cache.hybrid_cache.hybrid_pool_assembler import _MambaStrategy
from nebula.integrations.sglang.cache.radix import NebulaRadixCache
from nebula.integrations.sglang.cache.picache import PICache, SegmentEntry
from nebula.algorithms.hypic import HYPICAlgorithm, HYPICSetting


class Request(SimpleNamespace):
    def __init__(self, **kwargs):
        super().__init__(
            kv=SimpleNamespace(req_pool_idx=None), prefix_len=0,
            pic_segments=[(0, len(kwargs["origin_input_ids"]))],
            pic_segment_cacheable=[True], pic_segment_roles=["chunk"], **kwargs,
        )


def _mamba_evict_callback(cache):
    kvcache = SimpleNamespace(
        full_attention_layer_id_mapping={0: 0},
        start_layer=0,
        host_pool_decls=lambda: (),
        full_kv_pool=object(),
        use_mla=False,
    )
    params = SimpleNamespace(
        req_to_token_pool=SimpleNamespace(mamba_map={1: 0}, mamba_pool=object()),
        tp_cache_group=None,
        pp_cache_group=None,
    )
    captured = {}
    pools = SimpleNamespace(get_pool=lambda _name: object())

    def build_stack(**kwargs):
        captured.update(kwargs)
        return pools, object(), SimpleNamespace(pools=[])

    with patch(
        "sglang.srt.mem_cache.hybrid_cache.hybrid_pool_assembler.build_hybrid_mamba_stack",
        side_effect=build_stack,
    ):
        _MambaStrategy().build(
            cache=cache,
            kvcache=kvcache,
            params=params,
            server_args=object(),
            load_cache_event=None,
        )

    return captured["host_mamba_evict_fn"]


def _allocate_mamba_host(evict_fn, size):
    attempts = []

    def alloc(n):
        attempts.append(n)
        return None if len(attempts) == 1 else torch.arange(n, dtype=torch.int64)

    group = object.__new__(HostPoolGroup)
    group.entry_map = dict(
        {
            PoolName.MAMBA: SimpleNamespace(
                host_pool=SimpleNamespace(alloc=alloc, free=lambda _indices: None),
                host_evict_fn=evict_fn,
            )
        }
    )
    transfer = PoolTransfer(
        name=PoolName.MAMBA,
        device_indices=torch.arange(size, dtype=torch.int64),
    )
    result = group.resolve_host_transfers([transfer])
    return result, transfer, attempts


def test_mamba_host_allocator_uses_shared_owner_attached_after_stack_build():
    cache = object.__new__(NebulaRadixCache)
    cache.tree_core = SimpleNamespace(page_size=1)
    evict_fn = _mamba_evict_callback(cache)
    calls = []
    cache._uni_cache = SimpleNamespace(
        evict_host=lambda params: (
            calls.append(params) or EvictResult(mamba_num_evicted=params.mamba_num)
        )
    )
    result, transfer, attempts = _allocate_mamba_host(evict_fn, 3)
    assert result == [transfer]
    assert transfer.host_indices.tolist() == [0, 1, 2]
    assert attempts == [3, 3]
    assert len(calls) == 1 and calls[0].mamba_num == 3


def test_mamba_host_allocator_uses_native_component_api_without_owner():
    calls = []
    cache = SimpleNamespace(
        page_size=1,
        evict_host=lambda n, ct: (calls.append((n, ct)) or n),
        evict=lambda _params: EvictResult(),
    )
    result, transfer, attempts = _allocate_mamba_host(
        _mamba_evict_callback(cache), 2
    )
    assert result == [transfer]
    assert transfer.host_indices.tolist() == [0, 1]
    assert attempts == [2, 2]
    assert calls == [(2, ComponentType.MAMBA)]


def test_scatter_hit_runs_selective_backup_without_load_back():
    token_ids = [11, 12, 13]
    req = Request(
        rid="scatter-hit",
        origin_input_ids=token_ids,
        pic_dummy_prefix_len=0,
        pic_scatter_single_seg=True,
        pic_scatter_meta=None,
        pic_combine=None,
        to_finish=None,
        finished_reason=None,
    )
    pic = object.__new__(PICache)
    pic.algorithm = HYPICAlgorithm(HYPICSetting(recompute_tokens=0, position_correction=False))
    pic.mamba_pool = object()
    pic.dummy_token_ids = ()
    seg_hash = pic.segment_key(req, (0, len(token_ids)))
    entry = SegmentEntry(
        seg_hash=seg_hash,
        full_kv_slots=torch.arange(3, dtype=torch.int64),
        mamba_state_slot=0,
        token_ids=torch.tensor(token_ids, dtype=torch.int64),
        hit_count=1,
        is_replica=False,
    )
    pic._entries = {seg_hash: entry}
    pic._hicache_controller = SimpleNamespace(write_policy="write_through_selective")
    writes = []
    pic._pic_host_write = writes.append
    pic._pic_host_load_back = lambda _entry: (_ for _ in ()).throw(
        AssertionError("scatter service must not load host state back to GPU")
    )
    scheduler = Scheduler.__new__(Scheduler)
    scheduler.tree_cache = pic
    scheduler._set_or_validate_priority = lambda _req: True
    scheduler.disaggregation_mode = DisaggregationMode.NULL
    scheduler.waiting_queue = []

    scheduler._add_request_to_queue(req)

    assert entry.hit_count == 2
    assert writes == [entry]
    assert entry.lock_ref == 1
    assert scheduler._pic_hit_retire == [(req, seg_hash)]
    assert scheduler.waiting_queue == []


def test_nonhierarchical_scatter_hit_keeps_raw_counter_behavior():
    token_ids = [21, 22]
    req = Request(
        rid="scatter-hit-off",
        origin_input_ids=token_ids,
        pic_dummy_prefix_len=0,
        pic_scatter_single_seg=True,
        pic_scatter_meta=None,
        pic_combine=None,
        to_finish=None,
        finished_reason=None,
    )
    pic = object.__new__(PICache)
    pic.algorithm = HYPICAlgorithm(HYPICSetting(recompute_tokens=0, position_correction=False))
    pic.mamba_pool = object()
    pic.dummy_token_ids = ()
    seg_hash = pic.segment_key(req, (0, len(token_ids)))
    entry = SegmentEntry(
        seg_hash=seg_hash,
        full_kv_slots=torch.arange(2, dtype=torch.int64),
        mamba_state_slot=0,
        token_ids=torch.tensor(token_ids, dtype=torch.int64),
        hit_count=4,
    )
    pic._entries = {seg_hash: entry}
    pic._hicache_controller = None
    pic._should_back_to_host = Mock()
    pic._pic_host_write = Mock()
    scheduler = Scheduler.__new__(Scheduler)
    scheduler.tree_cache = pic
    scheduler._set_or_validate_priority = lambda _req: True
    scheduler.disaggregation_mode = DisaggregationMode.NULL
    scheduler.waiting_queue = []

    scheduler._add_request_to_queue(req)

    assert entry.hit_count == 5
    pic._should_back_to_host.assert_not_called()
    pic._pic_host_write.assert_not_called()
    assert entry.lock_ref == 1
    assert scheduler._pic_hit_retire == [(req, seg_hash)]
