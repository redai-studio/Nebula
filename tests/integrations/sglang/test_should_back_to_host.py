"""Self-check for the host-tier placement policy (picache.py, P1.6).

Policy it guards (spec §9): the host tier holds UNIQUE segments only. A replica
(is_replica=True — a transfer-injected copy whose owner lives on another worker)
already exists elsewhere, so backing it to host and demoting it there wastes host
capacity. `_should_back_to_host(e)` is the single predicate at both forks:

  (a) hierarchical + unique  -> True  -> write funnel backs up + evict demotes to host
  (b) hierarchical + replica -> False -> write funnel skips backup + evict DROPS
  (c) non-hierarchical        -> False regardless (inv-5: OFF path bit-identical)

Run: python tests/integrations/sglang/test_should_back_to_host.py
"""
import torch

from sglang.srt.mem_cache.base_prefix_cache import EvictParams
from nebula.integrations.sglang.cache.picache import PICache, SegmentEntry


class _FakeController:
    write_policy = "write_through"


class _FakeAllocator:
    device = "cpu"

    def __init__(self):
        self.freed = []

    def free(self, indices):
        self.freed.append(indices)


class _LRU:
    @staticmethod
    def get_priority(e):
        return e.last_access_time


def _make_pic(hierarchical=True):
    pic = object.__new__(PICache)
    pic._hicache_controller = _FakeController() if hierarchical else None
    pic.token_to_kv_pool_allocator = _FakeAllocator()
    pic.mamba_allocator = _FakeAllocator()
    pic.eviction_strategy = _LRU()
    pic._entries = {}
    pic._pic_pending = {}
    pic._host_lru = []
    pic._replica_evict_first = False
    pic.metrics_collector = None
    # Record host backups without exercising the full controller.write plumbing:
    # P1.6 only adds the GATE in front of _pic_host_write, so recording the call is
    # the exact thing under test.
    pic._host_writes = []
    pic._pic_host_write = lambda e: pic._host_writes.append(e)
    return pic


def _add_entry(pic, seg_hash, is_replica=False, host_value=False, ntokens=4):
    e = SegmentEntry(
        seg_hash=seg_hash,
        full_kv_slots=torch.arange(ntokens, dtype=torch.int64),
        mamba_state_slot=42,
        token_ids=torch.arange(ntokens, dtype=torch.int64),
        is_replica=is_replica,
    )
    if host_value:  # simulate a prior write-through backup (unique-entry demote input)
        e.host_value = torch.arange(ntokens, dtype=torch.int64) + 1000
        e.mamba_host_value = 7
    pic._entries[seg_hash] = e
    return e


def test_predicate_truth_table():
    pic = _make_pic(hierarchical=True)
    assert pic._should_back_to_host(_add_entry(pic, b"u", is_replica=False)) is True
    assert pic._should_back_to_host(_add_entry(pic, b"r", is_replica=True)) is False
    off = _make_pic(hierarchical=False)
    # inv-5: OFF path -> False regardless of is_replica.
    assert off._should_back_to_host(_add_entry(off, b"u2", is_replica=False)) is False
    assert off._should_back_to_host(_add_entry(off, b"r2", is_replica=True)) is False


def test_write_funnel_backs_up_unique_skips_replica():
    pic = _make_pic(hierarchical=True)
    uniq = _add_entry(pic, b"u", is_replica=False)
    repl = _add_entry(pic, b"r", is_replica=True)
    pic._pic_inc_hit_count(uniq)  # write_through threshold 1 -> back up on first access
    pic._pic_inc_hit_count(repl)
    assert any(x is uniq for x in pic._host_writes), "unique segment not backed to host"
    assert not any(x is repl for x in pic._host_writes), "replica wrongly backed to host"

    # OFF path (inv-5): controller None -> funnel never backs up.
    off = _make_pic(hierarchical=False)
    off._pic_inc_hit_count(_add_entry(off, b"u2", is_replica=False))
    assert off._host_writes == [], "OFF path backed up (inv-5 violation)"


def test_evict_demotes_unique_drops_replica():
    pic = _make_pic(hierarchical=True)
    uniq = _add_entry(pic, b"u", is_replica=False, host_value=True)

    res = pic.evict(EvictParams(num_tokens=0, mamba_num=1))
    assert res.mamba_num_evicted == 1
    # Demoted: device freed, entry survives host-only + on host-LRU.
    assert uniq.full_kv_slots is None and uniq.mamba_state_slot is None
    assert uniq.host_value is not None
    assert any(x is uniq for x in pic._host_lru), "demoted entry not on host-LRU"
    assert pic._entries.get(b"u") is uniq, "unique entry wrongly removed"

    # Replica: no host copy -> DROP (device freed, removed, never on host-LRU).
    pic2 = _make_pic(hierarchical=True)
    repl = _add_entry(pic2, b"r", is_replica=True, host_value=False)
    res2 = pic2.evict(EvictParams(num_tokens=0, mamba_num=1))
    assert res2.mamba_num_evicted == 1
    assert repl.host_value is None, "replica wrongly backed to host on evict"
    assert not any(x is repl for x in pic2._host_lru), "replica wrongly on host-LRU"
    assert b"r" not in pic2._entries, "dropped replica not removed from _entries"
    assert len(pic2.token_to_kv_pool_allocator.freed) == 1, "replica device KV not freed"


def test_evict_off_path_drops():
    # inv-5: non-hierarchical evict drops (bit-identical to pre-tier), even a unique
    # entry that happens to carry a host_value never demotes.
    off = _make_pic(hierarchical=False)
    _add_entry(off, b"u", is_replica=False, host_value=True)
    res = off.evict(EvictParams(num_tokens=0, mamba_num=1))
    assert res.mamba_num_evicted == 1
    assert b"u" not in off._entries, "OFF-path entry not dropped"
    assert off._host_lru == [], "OFF-path entry wrongly demoted to host-LRU"


if __name__ == "__main__":
    test_predicate_truth_table()
    print("OK test_predicate_truth_table")
    test_write_funnel_backs_up_unique_skips_replica()
    print("OK test_write_funnel_backs_up_unique_skips_replica")
    test_evict_demotes_unique_drops_replica()
    print("OK test_evict_demotes_unique_drops_replica")
    test_evict_off_path_drops()
    print("OK test_evict_off_path_drops")
    print("ALL OK")
