"""Test PICache lifecycle for non-Mamba models (e.g., DeepSeek).

Verifies that HYPIC public/private slot lifecycle works correctly
when mamba_pool and mamba_allocator are None.
"""
from types import SimpleNamespace

import torch
import nebula.integrations.sglang.cache.picache as picache
from nebula.integrations.sglang.cache.picache import PICache, acquire_segment_lock, release_segment_lock
from nebula.algorithms import get_algorithm
from nebula.algorithms.hypic import HYPICSetting
from nebula.integrations.sglang.serving.segments import segment_hash
from .test_picache_lifecycle import _allocate_state


class _Args:
    pic_segment_min_tokens = -1


def _pc_no_mamba():
    """Create a PICache without mamba_pool (for non-Mamba models like DeepSeek)."""
    picache.get_server_args = lambda: _Args()

    class A:
        page_size = 1
        device = "cpu"
        def __init__(self): self.copies = []
        def available_size(self): return 4096
        def alloc(self, n): return torch.arange(n, dtype=torch.int64)
        def free(self, idx): self.last_free = idx
        def translate_kv_indices_for_transfer(self, indices): return indices
        def get_kvcache(self):
            return SimpleNamespace(move_kv_cache=lambda dst, src:
                                   self.copies.append((dst.tolist(), src.tolist())))

    allocator = A()

    class R:
        # No mamba_allocator attribute - simulates non-Mamba models
        def write(self, indices, values):
            self.last_write = (indices, values)

    # Pass mamba_pool=None explicitly
    return PICache(R(), allocator, mamba_pool=None, page_size=1, disable=False, algorithm=get_algorithm("naive")), A


def test_no_mamba_cache_unfinished_req_inserts_miss_segments():
    """Test that cache_unfinished_req works without mamba slots."""
    pc, _ = _pc_no_mamba()
    seg_ids = [1, 2, 3]
    h = segment_hash(seg_ids)

    class Req:
        pass
    req = Req()
    req.origin_input_ids = seg_ids + [4, 5]
    req.pic_segments = [(0, 3), (3, 5)]
    req.pic_segment_cacheable = [True, False]
    req.pic_miss_segments = [(0, 3)]
    req.pic_segment_entries = {}
    req.pic_settled_miss_segments = set()
    # No mamba slot (None) for non-Mamba models
    req.pic_miss_segment_slots = {
        (0, 3): (
            torch.tensor([877, 878, 879], dtype=torch.int64),
            torch.tensor([777, 778, 779], dtype=torch.int64),
            None,
        )
    }

    _allocate_state(pc, req)
    pc.cache_unfinished_req(req)
    assert h in pc._entries
    e = pc._entries[h]
    assert e.full_kv_slots.tolist() == [777, 778, 779]
    assert e.mamba_state_slot is None  # No mamba slot for non-Mamba models
    assert h in req.pic_segment_entries
    assert pc.token_to_kv_pool_allocator.copies == [([777, 778, 779], [877, 878, 879])]


def test_no_mamba_cache_unfinished_req_hypic():
    """Test HYPIC cache publication without Mamba slots."""
    picache.get_server_args = lambda: _Args()

    class Allocator:
        page_size = 1
        device = "cpu"

        def __init__(self):
            self.free_calls = []

        def available_size(self):
            return 4096

        def free(self, slots):
            self.free_calls.append(slots)

    class ReqPool:
        def __init__(self):
            self.writes = []

        def write(self, indices, values):
            self.writes.append((indices, values.clone()))

    allocator = Allocator()
    req_pool = ReqPool()
    # No mamba_pool for non-Mamba models
    pc = PICache(
        req_pool,
        allocator,
        mamba_pool=None,
        page_size=1,
        disable=False,
        algorithm=get_algorithm("hypic", HYPICSetting(recompute_tokens=0)),
    )

    seg_ids = [1, 2, 3]
    seg_hash = segment_hash(seg_ids)

    req = SimpleNamespace(
        origin_input_ids=seg_ids + [4],
        pic_segments=[(0, 3), (3, 4)],
        pic_segment_cacheable=[True, False],
        pic_miss_segments=[(0, 3)],
        pic_segment_entries={},
        pic_miss_segment_slots={
            # (private, public, mamba) - mamba is None for non-Mamba models
            (0, 3): (torch.tensor([100, 101, 102]), torch.tensor([200, 201, 202]), None),
        },
        pic_settled_miss_segments=set(),
        kv=SimpleNamespace(req_pool_idx=0, mamba_pool_idx=None),
    )

    _allocate_state(pc, req, pin_published=True)
    pc.add_inflight(0, 7)  # Other requests can still own hybrid state.
    pc.cache_unfinished_req(req)

    # Public slots should be registered (entry.full_kv_slots = public)
    assert seg_hash in pc._entries
    entry = pc._entries[seg_hash]
    assert entry.full_kv_slots.tolist() == [200, 201, 202]
    assert entry.mamba_state_slot is None  # No mamba slot
    assert req.pic_inflight_tokens == pc._inflight_full_tokens == 3
    assert req.pic_inflight_mamba == 0 and pc._inflight_mamba_slots == 7


def test_no_mamba_evict():
    """Test eviction without mamba slots."""
    pc, _ = _pc_no_mamba()
    seg_ids = [1, 2, 3]
    h = segment_hash(seg_ids)
    # Insert segment with mamba_state_slot=None
    e = pc._insert_segment(h, torch.tensor(seg_ids), torch.tensor([10, 11, 12]), None)

    from sglang.srt.mem_cache.base_prefix_cache import EvictParams
    result = pc.evict(EvictParams(num_tokens=3, mamba_num=0))

    assert result.num_tokens_evicted == 3
    assert result.mamba_num_evicted == 0  # No mamba slots evicted
    assert h not in pc._entries


def test_no_mamba_mamba_sizes():
    """Test that mamba size methods return 0 for non-Mamba models."""
    pc, _ = _pc_no_mamba()

    assert pc.mamba_evictable_size() == 0
    assert pc.mamba_protected_size() == 0

    # Insert a segment
    seg_ids = [1, 2, 3]
    h = segment_hash(seg_ids)
    pc._insert_segment(h, torch.tensor(seg_ids), torch.tensor([10, 11, 12]), None)

    # Still 0 for mamba sizes
    assert pc.mamba_evictable_size() == 0
    assert pc.mamba_protected_size() == 0

    entry = pc._entries[h]
    acquire_segment_lock(pc, entry)
    assert pc.mamba_evictable_size() == 0
    assert pc.mamba_protected_size() == 0

    # Slot zero is allocated state, unlike None.
    pc._set_device_slots(entry, entry.full_kv_slots, 0)
    assert pc.mamba_protected_size() == 1
    release_segment_lock(pc, entry)
    assert pc.mamba_evictable_size() == 1
    assert pc.mamba_protected_size() == 0


def test_no_mamba_all_mamba_values_flatten():
    """Test that all_mamba_values_flatten returns empty tensor for non-Mamba models."""
    pc, _ = _pc_no_mamba()

    result = pc.all_mamba_values_flatten()
    assert result.numel() == 0

    # Insert a segment with None mamba slot
    seg_ids = [1, 2, 3]
    h = segment_hash(seg_ids)
    pc._insert_segment(h, torch.tensor(seg_ids), torch.tensor([10, 11, 12]), None)

    result = pc.all_mamba_values_flatten()
    assert result.numel() == 0


def test_no_mamba_release():
    """Release the PIC hold without a mamba slot."""
    pc, _ = _pc_no_mamba()
    h = segment_hash([1, 2, 3])
    # Insert with None mamba slot
    e = pc._insert_segment(h, torch.tensor([1, 2, 3]), torch.tensor([10, 11, 12]), None)

    class Req:
        pass
    req = Req()
    req.kv = SimpleNamespace(req_pool_idx=None, mamba_pool_idx=None)
    req.pic_segment_entries = {h: e}
    req.pic_miss_segment_slots = None

    _allocate_state(pc, req)
    pc.inc_lock_ref(req)
    pc.on_release(req, checkpointed=False)
    assert e.lock_ref == 0  # Should be decremented


if __name__ == "__main__":
    test_no_mamba_cache_unfinished_req_inserts_miss_segments()
    test_no_mamba_cache_unfinished_req_hypic()
    test_no_mamba_evict()
    test_no_mamba_mamba_sizes()
    test_no_mamba_all_mamba_values_flatten()
    test_no_mamba_release()
    print("All non-Mamba PICache lifecycle tests passed!")
