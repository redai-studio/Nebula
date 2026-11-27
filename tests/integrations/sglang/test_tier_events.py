"""Self-check for tier-aware residency events (picache.py, io_struct.py).

Contract (spec §3.2, inv-3):
  * demote device->host (unique seg) emits a residency STORE carrying tier="host"
    (reuse the store op — router apply(Store) idempotently updates the holder tier;
    no new demote/promote op).
  * load-back host->device emits a STORE tier="device".
  * host-evict of a host-only entry (gone from both tiers) emits a REMOVE.
  * tier-flip coalescing: a device->host->device burst in ONE undrained tick
    collapses to a SINGLE store whose surviving tier is the LATEST ("device").
    Only remove-after-store cancels; store-after-store overwrites (latest wins).
  * OFF path (inv-5): tier defaults to "device" everywhere; a device-only insert
    advertises tier="device" and PicResidencyDeltaOut omits tier -> "device".

Run: python tests/integrations/sglang/test_tier_events.py
"""
import torch

from sglang.srt.mem_cache.base_prefix_cache import EvictParams
from sglang.srt.managers.io_struct import PicResidencyDeltaOut
from nebula.integrations.sglang.cache.picache import PICache, SegmentEntry


class _FakeEvent:
    def synchronize(self):
        pass


class _FakeAck:
    def __init__(self, event, node_id):
        self.finish_event = event
        self.node_ids = [node_id]


class _FakeController:
    """Minimal write_back HybridCacheController stub (mirrors the one in
    test_picache_write_back_evict): write() flushes inline, backfilling the mamba
    PoolTransfer host indices and recording a finish_event ack to sync on."""

    write_policy = "write_back"

    def __init__(self):
        self.ack_write_queue = []
        self._host = 0

    def write(self, device_indices, node_id=-1, extra_pools=None, flush=True):
        for tr in extra_pools or []:
            self._host += 1
            tr.host_indices = torch.tensor([self._host], dtype=torch.int64)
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
    # sidecar residency channel this task advertises onto.
    pic._pic_residency_deltas = {}
    return pic


def _add_entry(pic, seg_hash, seg_token_hash=None, ntokens=4, host_copy=False):
    e = SegmentEntry(
        seg_hash=seg_hash,
        full_kv_slots=torch.arange(ntokens, dtype=torch.int64),
        mamba_state_slot=42,
        token_ids=torch.arange(ntokens, dtype=torch.int64),
        seg_token_hash=seg_token_hash,
    )
    if host_copy:
        # device-resident AND a host copy present -> demote takes the host branch
        # (free device sync, keep entry host-only), the device->host store path.
        e.host_value = torch.arange(ntokens, dtype=torch.int64) + 1000
        e.mamba_host_value = 7
    pic._entries[seg_hash] = e
    return e


def _wire_load_back(pic, kv_base=500, mamba_slot=55):
    pic.mamba_allocator.alloc = lambda n: torch.tensor(
        [mamba_slot] * n, dtype=torch.int64
    )
    pic.mamba_allocator.available_size = lambda: 1
    pic.mamba_allocator.size = 1

    def _load(host_indices, node_id=-1, extra_pools=None):
        return torch.arange(len(host_indices), dtype=torch.int64) + kv_base

    pic._hicache_controller.load = _load


def _delta(pic, h):
    return pic._pic_residency_deltas.get(int(h))


# --- P2.1: emit points ------------------------------------------------------

def test_demote_host_copy_emits_store_host():
    # device->host demote, host copy already present (write_through/selective):
    # device freed sync, entry survives host-only -> store tier="host".
    pic = _make_picache()
    e = _add_entry(pic, b"seg0", seg_token_hash=111, host_copy=True)
    pic._pic_residency_deltas.clear()

    pic.evict(EvictParams(num_tokens=0, mamba_num=1))

    assert e.full_kv_slots is None, "entry not demoted to host-only"
    d = _delta(pic, 111)
    assert d is not None and d.op == "store" and d.tier == "host", d


def test_demote_write_back_ack_emits_store_host():
    # write_back demote with NO host copy: async backup, sync-drain the ack; the
    # entry becomes host-only in on_hicache_ack("write") -> store tier="host".
    pic = _make_picache()
    e = _add_entry(pic, b"segWB", seg_token_hash=222, host_copy=False)
    pic._pic_residency_deltas.clear()

    pic.evict(EvictParams(num_tokens=0, mamba_num=1))

    assert e.full_kv_slots is None and e.host_value is not None, "not demoted to host"
    d = _delta(pic, 222)
    assert d is not None and d.op == "store" and d.tier == "host", d


def test_load_back_emits_store_device():
    # host-only entry loaded back to device -> store tier="device".
    pic = _make_picache()
    _wire_load_back(pic)
    e = _add_entry(pic, b"segLB", seg_token_hash=333, host_copy=True)
    # make it host-only directly (skip the demote store so we isolate load-back).
    e.full_kv_slots = None
    e.mamba_state_slot = None
    pic._pic_residency_deltas.clear()

    assert pic._pic_host_load_back(e) is True
    d = _delta(pic, 333)
    assert d is not None and d.op == "store" and d.tier == "device", d


def test_host_evict_both_tiers_empty_emits_remove():
    # host-only victim evicted from host -> gone from both tiers -> remove.
    pic = _make_picache()
    pic._pic_host_free = lambda kv, mamba: None  # skip real host-pool primitives
    e = _add_entry(pic, b"segHE", seg_token_hash=444, host_copy=True)
    e.full_kv_slots = None  # host-only
    e.mamba_state_slot = None
    pic._host_lru.append(e)
    pic._pic_residency_deltas.clear()

    freed = pic._host_evict_one()

    assert freed is not None, "host victim not evicted"
    assert b"segHE" not in pic._entries, "entry not removed from index"
    d = _delta(pic, 444)
    assert d is not None and d.op == "remove", d


# --- P2.1: inv-3 tier-flip coalescing --------------------------------------

def test_tier_flip_coalesces_to_latest_device():
    # device -> demote(host) -> load-back(device) in ONE undrained tick: three
    # stores for the same hash. Surviving delta must be a single store tier=device.
    pic = _make_picache()
    pic._emit_residency(999, "store", tier="device")
    pic._emit_residency(999, "store", tier="host")
    pic._emit_residency(999, "store", tier="device")

    keys = [k for k in pic._pic_residency_deltas if k == 999]
    assert len(keys) == 1, "tier-flip should collapse to a single delta"
    d = _delta(pic, 999)
    assert d.op == "store" and d.tier == "device", d


def test_store_then_remove_still_cancels():
    # Existing coalescing invariant must survive the tier change: a store followed
    # by a remove in the same tick nets absent (both dropped).
    pic = _make_picache()
    pic._emit_residency(1001, "store", tier="host")
    pic._emit_residency(1001, "remove")
    assert _delta(pic, 1001) is None, "store+remove should cancel"


# --- inv-5: OFF path defaults to device -------------------------------------

def test_default_tier_is_device():
    # _emit_residency defaults tier="device"; struct default omits tier -> device.
    pic = _make_picache()
    pic._emit_residency(1234, "store")
    assert _delta(pic, 1234).tier == "device"
    assert PicResidencyDeltaOut(seg_token_hash=1, op="store").tier == "device"


# --- P2.2: resident_seg_tiers resync map ------------------------------------

def test_resident_seg_tiers_reports_per_hash_tier():
    pic = _make_picache()
    # device-tier entry (full_kv_slots set).
    _add_entry(pic, b"segD", seg_token_hash=10)
    # host-only entry (device-absent).
    eh = _add_entry(pic, b"segH", seg_token_hash=20, host_copy=True)
    eh.full_kv_slots = None
    eh.mamba_state_slot = None
    # unadvertised entry (seg_token_hash=None, e.g. injected replica) -> excluded.
    _add_entry(pic, b"segN", seg_token_hash=None)

    tiers = pic.resident_seg_tiers()

    assert tiers == {10: "device", 20: "host"}, tiers


def test_resident_seg_tiers_drops_evicted():
    pic = _make_picache()
    _add_entry(pic, b"segX", seg_token_hash=30)
    assert pic.resident_seg_tiers() == {30: "device"}
    pic._entries.clear()  # evicted
    assert pic.resident_seg_tiers() == {}, "evicted hash must drop out"


def test_resident_seg_tiers_device_only_all_device():
    # inv-5 OFF path: a device-only deployment reports every hash as "device".
    pic = _make_picache()
    _add_entry(pic, b"s0", seg_token_hash=1)
    _add_entry(pic, b"s1", seg_token_hash=2)
    assert pic.resident_seg_tiers() == {1: "device", 2: "device"}


if __name__ == "__main__":
    test_demote_host_copy_emits_store_host()
    test_demote_write_back_ack_emits_store_host()
    test_load_back_emits_store_device()
    test_host_evict_both_tiers_empty_emits_remove()
    test_tier_flip_coalesces_to_latest_device()
    test_store_then_remove_still_cancels()
    test_default_tier_is_device()
    test_resident_seg_tiers_reports_per_hash_tier()
    test_resident_seg_tiers_drops_evicted()
    test_resident_seg_tiers_device_only_all_device()
    print("OK: demote->store(host), write_back-ack->store(host), load-back->store(device)")
    print("OK: host-evict->remove; tier-flip collapses to latest device; store+remove cancels")
    print("OK: tier defaults to device (inv-5 OFF path)")
    print("OK: resident_seg_tiers per-hash tier; drops evicted; device-only all device")
