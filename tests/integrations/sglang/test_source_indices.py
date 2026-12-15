import threading
from types import SimpleNamespace as NS

import numpy as np
import pytest
import torch

from nebula.integrations.sglang.transfer import scatter_xfer as sx

from .test_picache_lifecycle import _pc


def test_transfer_indices_follow_slot_remapping_and_reuse_stable_metadata(monkeypatch):
    submitted = []
    copies = []
    original_cpu = torch.Tensor.cpu

    def copy(self, *args, **kwargs):
        copies.append(self)
        return original_cpu(self, *args, **kwargs)

    def send(_peer, source, *_args):
        submitted.append(source)
        handle = object()
        manager._worker_handles.value.append(handle)
        return handle

    manager = NS(agent=NS(add_remote_agent=lambda _: 'peer'), send_kvcache=send,
                 _worker_handles=threading.local())
    monkeypatch.setattr(sx, '_get_manager', lambda _: manager)
    monkeypatch.setattr(torch.Tensor, 'cpu', copy)
    scheduler = NS()
    handle = NS(agent_meta_b64='YQ==', dst_kv_ptrs=[1], dst_kv_indices=[2, 3], dst_gpu_id=0, notif_kv='kv')
    entry = NS(full_kv_slots=torch.tensor([17, 4]), mamba_state_slot=None)
    sx._fire_write(scheduler, handle, entry, 1, 0, [], from_host=False)
    sx._fire_write(scheduler, handle, entry, 2, 0, [], from_host=False)
    assert len(copies) == 1
    assert submitted[0] is submitted[1]
    np.testing.assert_array_equal(submitted[0], np.array([17, 4], dtype=np.int32))
    entry.full_kv_slots = torch.tensor([5, 9])
    sx._fire_write(scheduler, handle, entry, 3, 0, [], from_host=False)
    assert len(copies) == 2
    assert submitted[2] is not submitted[0]
    np.testing.assert_array_equal(submitted[2], np.array([5, 9], dtype=np.int32))


def test_destination_reuses_handle_cpu_indices(monkeypatch):
    pc, _, _ = _pc()
    scheduler = NS(tree_cache=pc, req_to_token_pool=NS(mamba_allocator=None),
                   token_to_kv_pool_allocator=NS(free=lambda _: None))
    monkeypatch.setattr(sx, 'alloc_token_slots',
                        lambda *_: torch.tensor([13, 5, 29], dtype=torch.int64))
    handle = sx._alloc_dst(scheduler, 7, 0, 3, b'abc', [1, 2, 3], [], 99, {}, '')
    slots = scheduler._pic_scatter_pending[(7, 0)]['kv_slots']
    known = getattr(slots, '_pic_xfer_indices', None)
    assert known is not None
    assert known.dtype == np.int32
    assert known.tolist() == handle['dst_kv_indices'] == [13, 5, 29]


def test_replica_clone_preserves_known_indices_without_d2h(monkeypatch):
    pc, _, _ = _pc()
    slots = torch.tensor([13, 5, 29])
    known = np.asarray([13, 5, 29], dtype=np.int32)
    slots._pic_xfer_indices = known
    entry = pc._insert_segment(b'abc', torch.tensor([1, 2, 3]), slots, None,
                               is_replica=True)
    assert entry.full_kv_slots.data_ptr() != slots.data_ptr()
    assert getattr(entry.full_kv_slots, '_pic_xfer_indices', None) is known

    submitted = []
    manager = NS(agent=NS(add_remote_agent=lambda _: 'peer'),
                 _worker_handles=threading.local(),
                 send_kvcache=lambda *args: submitted.append(args))
    monkeypatch.setattr(sx, '_get_manager', lambda _: manager)
    handle = NS(agent_meta_b64='', dst_kv_ptrs=[], dst_kv_indices=[4, 8, 9],
                dst_gpu_id=0, notif_kv='7|0|kv')
    with monkeypatch.context() as patch:
        patch.setattr(torch.Tensor, 'cpu',
                      lambda _: pytest.fail('known replica repeated slot D2H'))
        sx._fire_write(NS(), handle, entry, 7, 0, [], from_host=False)
    assert submitted[0][1] is known

    fresh = pc._insert_segment(b'fresh', torch.tensor([4, 5, 6]),
                              torch.tensor([100, 101, 102]), None, is_replica=True)
    assert not hasattr(fresh.full_kv_slots, '_pic_xfer_indices')
    incoming = torch.tensor([200, 201, 202])
    incoming._pic_xfer_indices = np.asarray([200, 201, 202], dtype=np.int32)
    existing = pc._insert_segment(b'abc', torch.tensor([1, 2, 3]), incoming, None,
                                 is_replica=True)
    assert existing is entry
    assert existing.full_kv_slots._pic_xfer_indices is known


def test_cold_public_indices_preserve_completed_host_copy(monkeypatch):
    pc, _, _ = _pc()
    slots = torch.tensor([13, 5, 29], dtype=torch.int64)
    prepared = slots.clone()  # The original forward/copy_done join completed this D2H.
    slots._pic_xfer_indices_cpu = prepared
    entry = pc._insert_segment(b'cold', torch.tensor([1, 2, 3]), slots, None)
    submitted = []
    manager = NS(agent=NS(add_remote_agent=lambda _: 'peer'),
                 _worker_handles=threading.local(),
                 send_kvcache=lambda *args: submitted.append(args))
    monkeypatch.setattr(sx, '_get_manager', lambda _: manager)
    handle = NS(agent_meta_b64='', dst_kv_ptrs=[], dst_kv_indices=[4, 8, 9],
                dst_gpu_id=0, notif_kv='7|0|kv')
    with monkeypatch.context() as patch:
        patch.setattr(torch.Tensor, 'cpu',
                      lambda _: pytest.fail('cold public indices repeated late D2H'))
        sx._fire_write(NS(), handle, entry, 7, 0, [], from_host=False)
        sx._fire_write(NS(), handle, entry, 8, 0, [], from_host=False)
    np.testing.assert_array_equal(submitted[0][1], np.array([13, 5, 29], dtype=np.int32))
    assert submitted[0][1] is submitted[1][1]
    assert not hasattr(entry.full_kv_slots, '_pic_xfer_indices_cpu')
    incoming = torch.tensor([200, 201, 202], dtype=torch.int64)
    incoming._pic_xfer_indices_cpu = incoming.clone()
    assert pc._insert_segment(b'cold', torch.tensor([1, 2, 3]), incoming, None) is entry
    assert entry.full_kv_slots._pic_xfer_indices is submitted[0][1]


def test_prealloc_batches_d2h_and_caches_dst_metadata(monkeypatch):
    pc, _, _ = _pc()
    meta_calls = []
    dispatched = []
    cpu_calls = []
    original_cpu = torch.Tensor.cpu

    def counted_cpu(self, *args, **kwargs):
        cpu_calls.append(self.shape)
        return original_cpu(self, *args, **kwargs)

    class _Mgr:
        def __init__(self, tag):
            self.tag = tag
            self.kv_args = NS(
                kv_data_ptrs=[10, 20],
                kv_item_lens=[4, 4],
                num_draft_entries=0,
                state_types=[],
                state_item_lens=[],
                state_dim_per_tensor=[],
                gpu_id=0,
            )
            self.agent = NS(get_agent_metadata=lambda: (meta_calls.append(self.tag) or f'meta-{self.tag}'.encode()))

    mgr1, mgr2 = _Mgr('a'), _Mgr('b')
    current_mgr = [mgr1]
    next_slot = [100]

    def fake_alloc(_tc, n):
        start = next_slot[0]
        next_slot[0] += n
        return torch.arange(start, start + n, dtype=torch.int64)

    monkeypatch.setattr(sx, '_get_manager', lambda _s: current_mgr[0])
    monkeypatch.setattr(sx, 'get_parallel', lambda: NS(attn_tp_rank=0))
    monkeypatch.setattr(sx, 'alloc_token_slots', fake_alloc)
    monkeypatch.setattr(sx, '_dispatch_envelope', lambda _s, target, handles: dispatched.append((target, handles)))
    monkeypatch.setattr(torch.Tensor, 'cpu', counted_cpu)
    monkeypatch.setattr(pc, 'segment_key', lambda _req, span, original=True, role_index=None: f'{span}'.encode())

    scheduler = NS(
        tree_cache=pc,
        req_to_token_pool=NS(mamba_allocator=None),
        token_to_kv_pool_allocator=NS(free=lambda _s: None),
        disaggregation_mode=None,
    )

    def make_req(room):
        return NS(
            origin_input_ids=list(range(9)),
            pic_segments=[(0, 2), (2, 5), (5, 9)],
            pic_segment_cacheable=[True, True, True],
            pic_combine=[
                {'seg_index': i, 'room': room, 'worker_instance_id': 77, 'combine_instance_id': 99}
                for i in range(3)
            ],
        )

    sx.prealloc_and_push_handles(scheduler, make_req(1))
    assert len(cpu_calls) == 1  # All 3 remote segments copied in one batched D2H.
    assert meta_calls == ['a']
    assert len(dispatched) == 1
    handles1 = dispatched[0][1]
    assert [h['dst_kv_indices'] for h in handles1] == [
        [100, 101],
        [102, 103, 104],
        [105, 106, 107, 108],
    ]
    for seg_index, expected in enumerate([[100, 101], [102, 103, 104], [105, 106, 107, 108]]):
        slots = scheduler._pic_scatter_pending[(1, seg_index)]['kv_slots']
        np.testing.assert_array_equal(slots._pic_xfer_indices, np.asarray(expected, dtype=np.int32))

    # Second request reuses cached agent_meta_b64 and dst_buf_info without re-querying manager.
    sx.prealloc_and_push_handles(scheduler, make_req(2))
    assert meta_calls == ['a']
    assert len(cpu_calls) == 2

    # Changing manager invalidates cached destination metadata.
    current_mgr[0] = mgr2
    sx.prealloc_and_push_handles(scheduler, make_req(3))
    assert meta_calls == ['a', 'b']
    assert dispatched[-1][1][0]['agent_meta_b64'] == 'bWV0YS1i'


def test_fire_write_caches_remote_agent_and_evicts_on_error(monkeypatch):
    reg_calls = []
    fail_next = [False]

    def add_remote(meta):
        reg_calls.append(meta)
        return f'peer-{len(reg_calls)}'

    def send_kvcache(*_args):
        if fail_next[0]:
            raise RuntimeError('transient send error')

    manager = NS(
        agent=NS(add_remote_agent=add_remote),
        send_kvcache=send_kvcache,
        _worker_handles=threading.local(),
    )
    monkeypatch.setattr(sx, '_get_manager', lambda _s: manager)
    scheduler = NS()
    h = NS(agent_meta_b64='YQ==', dst_kv_ptrs=[1], dst_kv_indices=[2, 3], dst_gpu_id=0, notif_kv='kv')
    entry = NS(full_kv_slots=torch.tensor([17, 4], dtype=torch.int64), mamba_state_slot=None)

    sx._fire_write(scheduler, h, entry, 1, 0, [], from_host=False)
    sx._fire_write(scheduler, h, entry, 2, 0, [], from_host=False)
    assert reg_calls == [b'a']

    fail_next[0] = True
    with pytest.raises(RuntimeError, match='transient send error'):
        sx._fire_write(scheduler, h, entry, 3, 0, [], from_host=False)

    fail_next[0] = False
    sx._fire_write(scheduler, h, entry, 4, 0, [], from_host=False)
    assert reg_calls == [b'a', b'a']


def test_pic_alloc_for_extend_batches_async_d2h_without_mamba(monkeypatch):
    import nebula.integrations.sglang.cache.allocation as allocation

    class _CudaTensor(torch.Tensor):
        @property
        def is_cuda(self):
            return True

    d2h_inputs = []

    def fake_async_d2h(t):
        d2h_inputs.append(t.tolist())
        return torch.Tensor.clone(t)

    req1 = NS(origin_input_ids=[1, 2, 3, 4])
    req2 = NS(origin_input_ids=[5, 6, 7])
    requirements = [
        allocation.RequestStorage(
            [
                allocation.MissStorage(0, 2, public=True, state=False),
                allocation.MissStorage(2, 4, public=True, state=False),
            ],
            [],
        ),
        allocation.RequestStorage(
            [allocation.MissStorage(0, 3, public=True, state=False)],
            [],
        ),
    ]
    pool = NS(
        mamba_allocator=None,
        write=lambda *_args, **_kwargs: None,
    )
    batch = NS(
        reqs=[req1, req2],
        req_to_token_pool=pool,
        device='cpu',
        enable_overlap=True,
        tree_cache=NS(add_inflight=lambda *_args: None),
    )

    monkeypatch.setattr(allocation, 'alloc_req_slots', lambda *_args: [0, 1])
    monkeypatch.setattr(
        allocation,
        'alloc_token_slots',
        lambda _cache, n: torch.arange(500, 500 + n, dtype=torch.int64).as_subclass(_CudaTensor),
    )
    monkeypatch.setattr(allocation, 'async_d2h', fake_async_d2h)
    monkeypatch.setattr(allocation, 'get_parallel', lambda: NS(pp_size=1))

    allocation.pic_alloc_for_extend(batch, requirements)

    # All 7 private + 7 public tokens allocated together; 1 batched async_d2h on all 7 public slots.
    assert d2h_inputs == [[507, 508, 509, 510, 511, 512, 513]]
    assert req1.pic_miss_segment_slots[(0, 2)][1]._pic_xfer_indices_cpu.tolist() == [507, 508]
    assert req1.pic_miss_segment_slots[(2, 4)][1]._pic_xfer_indices_cpu.tolist() == [509, 510]
    assert req2.pic_miss_segment_slots[(0, 3)][1]._pic_xfer_indices_cpu.tolist() == [511, 512, 513]


@pytest.mark.parametrize("fail", [False, True])
def test_prealloc_groups_only_the_unsorted_free_prefix(monkeypatch, fail):
    # The released low IDs cannot displace any slot before the original sort.
    alloc = sx.TokenToKVPoolAllocator(9, torch.int64, "cpu", None, True)
    alloc.free_pages = torch.arange(5, 10)
    alloc.release_pages = torch.arange(1, 5)
    calls = []
    original = alloc.alloc

    def counted(n):
        calls.append(n)
        return original(n)

    monkeypatch.setattr(alloc, "alloc", counted)
    pc, _, _ = _pc()
    pc.token_to_kv_pool_allocator = alloc
    monkeypatch.setattr(pc, "segment_key", lambda req, span, **kw: bytes(span))
    monkeypatch.setattr(sx, "_get_dst_meta", lambda _: ("meta", {}))
    monkeypatch.setattr(sx, "get_parallel", lambda: NS(attn_tp_rank=0))
    handles = []
    monkeypatch.setattr(sx, "_dispatch_envelope", lambda s, target, h: handles.extend(h))
    scheduler = NS(tree_cache=pc, req_to_token_pool=NS(mamba_allocator=None),
                   token_to_kv_pool_allocator=alloc, disaggregation_mode=None)
    req = NS(origin_input_ids=sx.ScopedTokens(range(9), [(0, 9, b"a"*16)]),
             pic_segments=[(0, 1), (1, 3), (3, 5), (5, 9)],
             pic_segment_cacheable=[True]*4,
             pic_combine=[dict(room=10+i, seg_index=i, worker_instance_id=2,
                               combine_instance_id=3) for i in range(4)])
    if fail:
        add = pc.add_inflight

        def fail_second(n, m):
            if pc._inflight_full_tokens:
                raise RuntimeError("registration failure")
            add(n, m)

        monkeypatch.setattr(pc, "add_inflight", fail_second)
    sx.prealloc_and_push_handles(scheduler, req)
    if fail:
        assert calls == [5]
        assert len(handles) == 4 and all(h["skip_transfer"] for h in handles)
        assert not scheduler._pic_scatter_pending and not pc._inflight_full_tokens
        assert sorted(alloc.release_pages.tolist()) == list(range(1, 10))
    else:
        assert calls == [5, 4]
        assert [h["dst_kv_indices"] for h in handles] == [[5], [6, 7], [8, 9], [1, 2, 3, 4]]
        assert [i["token_ids"] for i in scheduler._pic_scatter_pending.values()] == [
            [0], [1, 2], [3, 4], [5, 6, 7, 8]
        ]


def test_packed_destination_owns_only_its_segment():
    packed = np.arange(128, dtype=np.int32)
    slots = torch.arange(40, 80)
    handle = sx._build_dst_handle(7, 1, b"key", 8, {}, "meta", slots, None, packed[40:80])
    packed[:] = 0
    ids = handle["dst_kv_indices"]
    assert type(ids) is list and all(type(i) is int for i in ids)
    assert slots._pic_xfer_indices.dtype == np.int32
    assert slots._pic_xfer_indices.flags.owndata
    assert slots._pic_xfer_indices.tolist() == ids == slots.tolist()
