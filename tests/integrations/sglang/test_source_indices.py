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
