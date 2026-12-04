import torch, time
import pytest
from nebula.integrations.sglang.cache.picache import PICache, acquire_segment_lock
from nebula.algorithms import get_algorithm
from nebula.integrations.sglang.serving.segments import segment_hash
from sglang.srt.mem_cache.base_prefix_cache import EvictParams


def _pc():
    class A:
        page_size = 1
        device = "cpu"
        freed = []
        def available_size(self): return 4096
        def alloc(self, n): return torch.arange(n, dtype=torch.int64)
        def free(self, idx): self.freed.append(idx)
    class M:
        freed = []
        def free(self, idx): self.freed.append(idx)
        def available_size(self): return 64
    class R: pass
    return PICache(R(), A(), M(), page_size=1, disable=False, algorithm=get_algorithm("naive"))


def test_evict_lru_skips_locked():
    pc = _pc()
    h1 = segment_hash([1,2,3])
    h2 = segment_hash([4,5,6])
    e1 = pc._insert_segment(h1, torch.tensor([1,2,3]), torch.tensor([10,11,12]), 100)
    time.sleep(0.001)
    pc._insert_segment(h2, torch.tensor([4,5,6]), torch.tensor([20,21,22]), 200)
    acquire_segment_lock(pc, e1)
    r = pc.evict(EvictParams(num_tokens=3))
    assert r.num_tokens_evicted == 3
    assert h2 not in pc._entries
    assert h1 in pc._entries


def test_evict_picks_lru_among_unlocked():
    pc = _pc()
    h1 = segment_hash([1,2,3])
    h2 = segment_hash([4,5,6])
    pc._insert_segment(h1, torch.tensor([1,2,3]), torch.tensor([10,11,12]), 100)
    time.sleep(0.001)
    pc._insert_segment(h2, torch.tensor([4,5,6]), torch.tensor([20,21,22]), 200)
    r = pc.evict(EvictParams(num_tokens=3))
    assert r.num_tokens_evicted == 3
    assert h1 not in pc._entries
    assert h2 in pc._entries


@pytest.mark.parametrize("policy", ["lru", "lfu"])
def test_device_eviction_counts_reuse_without_host_cache(monkeypatch, policy):
    monkeypatch.setenv("PIC_SEGMENT_EVICT_POLICY", policy)
    monkeypatch.setenv("PIC_REPLICA_EVICT_FIRST", "0")
    pc = _pc()
    hot, cold = segment_hash([1, 2, 3]), segment_hash([4, 5, 6])
    entry = pc._insert_segment(hot, torch.tensor([1, 2, 3]), torch.tensor([10, 11, 12]), 100)
    pc._match_segment(hot, torch.tensor([1, 2, 3]))
    pc._insert_segment(cold, torch.tensor([4, 5, 6]), torch.tensor([20, 21, 22]), 200)
    assert entry.hit_count == 2
    pc.evict(EvictParams(num_tokens=3))
    assert (hot in pc._entries) == (policy != "lru")
    assert pc._pic_pending == {}


@pytest.mark.parametrize("policy", ["unknown", ""])
def test_device_eviction_rejects_unknown_policy(monkeypatch, policy):
    monkeypatch.setenv("PIC_SEGMENT_EVICT_POLICY", policy)
    with pytest.raises(ValueError, match="PIC_SEGMENT_EVICT_POLICY"):
        _pc()
