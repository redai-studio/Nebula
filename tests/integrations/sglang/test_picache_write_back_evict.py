"""Write-back eviction reports slots after the demotion acknowledgment frees them."""

import torch

from sglang.srt.mem_cache.base_prefix_cache import EvictParams
from nebula.integrations.sglang.cache.picache import PICache, SegmentEntry


class _FakeEvent:
    def __init__(self):
        self.synced = False

    def synchronize(self):
        self.synced = True


class _FakeAck:
    # mirrors HiCacheAck's finish_event field used by _pic_writing_check_sync.
    def __init__(self, event, node_id):
        self.finish_event = event
        self.node_ids = [node_id]


class _FakeController:
    """Minimal HybridCacheController stub: write() flushes inline (records a
    finish_event on the queue) and backfills mamba host indices, like the real
    controller.write(flush=True) path."""

    write_policy = "write_back"

    def __init__(self):
        self.ack_write_queue = []
        self._host = 0

    def write(self, device_indices, node_id=-1, extra_pools=None, flush=True):
        # allocate a fake host slot for the mamba PoolTransfer (backfill in place).
        for tr in extra_pools or []:
            self._host += 1
            tr.host_indices = torch.tensor([self._host], dtype=torch.int64)
        # flush=True -> record the write on the ack queue (finish_event to sync on).
        self.ack_write_queue.append(_FakeAck(_FakeEvent(), node_id))
        return torch.arange(len(device_indices), dtype=torch.int64) + 1000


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


def _make_picache():
    pic = object.__new__(PICache)
    pic._hicache_controller = _FakeController()
    pic.token_to_kv_pool_allocator = _FakeAllocator()
    pic.mamba_allocator = _FakeAllocator()
    pic.eviction_strategy = _LRU()
    pic._entries = {}
    pic._pic_pending = {}
    pic._pic_sentinel = -1000
    pic._replica_evict_first = False
    pic._host_lru = []
    pic.metrics_collector = None
    return pic


def _add_entry(pic, seg_hash, ntokens=4):
    e = SegmentEntry(
        seg_hash=seg_hash,
        full_kv_slots=torch.arange(ntokens, dtype=torch.int64),
        mamba_state_slot=42,
        token_ids=torch.arange(ntokens, dtype=torch.int64),
    )
    pic._entries[seg_hash] = e
    return e


def test_write_back_evict_reports_and_frees():
    pic = _make_picache()
    e = _add_entry(pic, b"seg0", ntokens=4)

    res = pic.evict(EvictParams(num_tokens=0, mamba_num=1))

    # Contract: evict() must report the mamba as actually reclaimed this round.
    assert res.mamba_num_evicted == 1, res.mamba_num_evicted
    assert res.num_tokens_evicted == 4, res.num_tokens_evicted
    # Device slots actually freed (KV + mamba), not just pinned in-flight.
    assert len(pic.mamba_allocator.freed) == 1, "device mamba slot not freed"
    assert len(pic.token_to_kv_pool_allocator.freed) == 1, "device KV slots not freed"
    # Entry survives host-only and its write pending is cleared (ack processed).
    assert e.full_kv_slots is None and e.mamba_state_slot is None
    assert e.host_value is not None and e.mamba_host_value is not None
    assert all(k != "write" for (_, k, _) in pic._pic_pending.values())
    assert any(x is e for x in pic._host_lru), "entry not on host-LRU"
    # The finish_event was synchronized before the device free (ordering safety).
    assert pic._hicache_controller.ack_write_queue[0].finish_event.synced


def test_write_back_evict_host_full_leaves_resident():
    # host full -> write returns None -> demote can't back up -> device stays
    # resident, evict reports 0 (no false reclaim). No _host_evict_one victim here.
    pic = _make_picache()
    pic._hicache_controller.write = lambda *a, **k: None
    pic._host_evict_one = lambda: False
    e = _add_entry(pic, b"seg1", ntokens=4)

    res = pic.evict(EvictParams(num_tokens=0, mamba_num=1))

    assert res.mamba_num_evicted == 0
    assert e.full_kv_slots is not None  # still device-resident
    assert len(pic.mamba_allocator.freed) == 0


def _evictable(e):
    # device-resident + a host copy present so, IF wrongly selected, _demote_or_drop
    # would take the host_value branch and free the device slots (what we guard).
    e.host_value = torch.arange(int(e.full_kv_slots.numel()), dtype=torch.int64) + 1000
    e.mamba_host_value = 7
    return e


def test_evict_skips_inflight_load_back():
    # Bug #2: an entry mid load-back has full_kv_slots rebound at submit but the
    # load DMA hasn't landed; evict() must NOT free those device slots (another req
    # would reuse a slot the load then overwrites). The "load" sentinel in
    # _pic_pending must exclude it from eviction.
    pic = _make_picache()
    e = _evictable(_add_entry(pic, b"segL", ntokens=4))
    pic._pic_pending[-501] = (e, "load", None)

    res = pic.evict(EvictParams(num_tokens=0, mamba_num=1))

    assert res.mamba_num_evicted == 0, "in-flight load-back entry was evicted"
    assert e.full_kv_slots is not None, "device slots freed under in-flight load"
    assert len(pic.mamba_allocator.freed) == 0
    assert len(pic.token_to_kv_pool_allocator.freed) == 0


def test_evict_skips_inflight_wt_backup():
    # Bug #3: a write-through backup sets host_value at submit but its DMA is
    # deferred to pic_drain_writes; evict() must NOT free the device source before
    # the backup reads it (dirty host copy). The "wt_backup" sentinel excludes it.
    pic = _make_picache()
    e = _evictable(_add_entry(pic, b"segW", ntokens=4))
    pic._pic_pending[-502] = (e, "wt_backup", None)

    res = pic.evict(EvictParams(num_tokens=0, mamba_num=1))

    assert res.mamba_num_evicted == 0, "entry with un-acked write-through was evicted"
    assert e.full_kv_slots is not None, "device source freed before backup drained"
    assert len(pic.mamba_allocator.freed) == 0
    assert len(pic.token_to_kv_pool_allocator.freed) == 0


def test_evict_selects_drained_entry():
    # Positive control: an entry with NO in-flight pending op IS evictable (so the
    # exclusion above isn't just disabling eviction wholesale).
    pic = _make_picache()
    e = _evictable(_add_entry(pic, b"segOK", ntokens=4))

    res = pic.evict(EvictParams(num_tokens=0, mamba_num=1))

    assert res.mamba_num_evicted == 1, "drained entry should be evictable"
    assert e.full_kv_slots is None, "device slots not freed for drained entry"


def _wire_load_back(pic, kv_base=500, mamba_slot=55):
    """Give the mock the two hooks _pic_host_load_back needs: a mamba device
    alloc (evict-retry short-circuits when alloc returns non-None) and a
    controller.load that returns fresh device KV slots (mamba alloc skipped —
    load-back passes both host+device on the MAMBA PoolTransfer)."""
    pic.mamba_allocator.alloc = lambda n: torch.tensor(
        [mamba_slot] * n, dtype=torch.int64
    )
    pic.mamba_allocator.available_size = lambda: 1
    pic.mamba_allocator.size = 1

    def _load(host_indices, node_id=-1, extra_pools=None):
        return torch.arange(len(host_indices), dtype=torch.int64) + kv_base

    pic._hicache_controller.load = _load


def test_demote_then_load_back_restores_device():
    # The demote->load-back loop at the picache wiring layer (complements the pool
    # bit-exact mover test): evict() demotes the segment to host (device freed,
    # entry host-only), then _pic_host_load_back rebinds fresh device KV + mamba
    # slots from the host copy and registers a "load" ack. Compose then reads the
    # rebound device slots, whose bit-exact restore is proven by the mamba host
    # round-trip test.
    pic = _make_picache()
    _wire_load_back(pic, mamba_slot=55)
    e = _add_entry(pic, b"seg0", ntokens=4)

    pic.evict(EvictParams(num_tokens=0, mamba_num=1))
    assert e.full_kv_slots is None and e.mamba_state_slot is None, "not demoted"
    assert e.host_value is not None and e.mamba_host_value is not None

    assert pic._pic_host_load_back(e) is True, "load-back should succeed"
    assert e.full_kv_slots is not None and int(e.full_kv_slots.numel()) == 4
    assert e.mamba_state_slot == 55, "mamba device slot not rebound"
    assert any(k == "load" for (_, k, _) in pic._pic_pending.values())


def test_load_back_device_full_stays_host():
    # Device KV pool full -> controller.load returns None -> load-back must free
    # the mamba device slot it reserved and leave the entry host-only (caller
    # treats it as a non-hit this round; never falls back to b=0).
    pic = _make_picache()
    _wire_load_back(pic, mamba_slot=55)
    pic._hicache_controller.load = lambda **k: None
    e = _add_entry(pic, b"seg0", ntokens=4)
    pic.evict(EvictParams(num_tokens=0, mamba_num=1))

    assert pic._pic_host_load_back(e) is False
    assert e.full_kv_slots is None, "entry should stay host-only when device full"
    assert any(
        f.tolist() == [55] for f in pic.mamba_allocator.freed
    ), "reserved mamba slot not freed on load-back abort"


if __name__ == "__main__":
    test_write_back_evict_reports_and_frees()
    test_write_back_evict_host_full_leaves_resident()
    test_evict_skips_inflight_load_back()
    test_evict_skips_inflight_wt_backup()
    test_evict_selects_drained_entry()
    test_demote_then_load_back_restores_device()
    test_load_back_device_full_stays_host()
    print("OK: write_back evict reports truthful reclaim + frees device")
    print("OK: evict skips in-flight load-back / wt_backup, evicts drained")
    print("OK: demote->load-back restores device; device-full stays host")
