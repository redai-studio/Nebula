"""Cache ownership remains authoritative while ready hits hold native DMA leases."""

from types import SimpleNamespace

import pytest
import torch

from sglang.srt.mem_cache.base_prefix_cache import EvictParams
from nebula.integrations.sglang.cache.picache import (
    PICache, SegmentEntry, acquire_segment_lock, release_segment_lock,
)
from .test_picache_write_back_evict import _make_picache


class _Progress:
    """Test double for native hit leases and access notifications.

    Stores owned entry identities, pins and ordered native clock values; cache
    tests exercise real allocator reclamation and the existing policy functions.
    """

    def __init__(self):
        self.entries = {}
        self.records = {}
        self.pins = {}
        self.touches = []
        self.dirty = {}
        self.released = []
        self.gate_busy = False
        self.snapshot_calls = 0

    def publish(self, entry, ready_event=None, *, received=False):
        self.entries[entry.seg_hash] = entry
        self.records[id(entry)] = dict(entry=entry)
        return True

    def pin_count(self, entry):
        return self.pins.get(id(entry), 0)

    def pin_snapshot(self):
        self.snapshot_calls += 1
        return frozenset(identity for identity, count in self.pins.items() if count)

    def retire(self, entry):
        if self.pin_count(entry) or id(entry) in self.dirty or self.gate_busy:
            return False
        if self.entries.get(entry.seg_hash) is entry:
            del self.entries[entry.seg_hash]
        return True

    def has_events(self):
        return bool(self.touches or self.released)

    def drain_touches(self):
        touches, self.touches = self.touches, []
        return touches

    def ack_touches(self, last_seq):
        self.dirty = {key: seq for key, seq in self.dirty.items() if seq > last_seq}

    def released_entries(self):
        released, self.released = self.released, []
        return released

    def clear(self):
        if any(self.pins.values()):
            raise RuntimeError("active DMA lease")
        self.entries.clear()
        self.records.clear()
        self.dirty.clear()

    def acquire(self, key, sequence):
        entry = self.entries[key]
        self.pins[id(entry)] = self.pin_count(entry) + 1
        self.touches.append((entry, sequence))
        self.dirty[id(entry)] = sequence
        return entry

    def release(self, entry):
        assert self.pin_count(entry) > 0
        self.pins[id(entry)] -= 1
        self.released.append(entry)


def _cache():
    cache = _make_picache()
    cache._hicache_controller = None
    cache._pic_hit_progress = _Progress()
    cache._inflight_mamba_slots = cache._inflight_full_tokens = 0
    return cache


def _entry(cache, key, age=1, *, host=False, transient=False):
    entry = SegmentEntry(
        seg_hash=key,
        full_kv_slots=None if host else torch.tensor([10, 11]),
        token_ids=torch.tensor([1, 2]),
        last_access_time=age,
        hit_count=1,
        host_value=torch.tensor([100, 101]) if host else None,
        transient=transient,
    )
    cache._store_entry(entry)
    if host:
        cache._host_lru_add(entry)
    cache._pic_publish_ready(entry)
    return entry


def test_same_native_view_rechecks_python_locks_device_slots_and_pending():
    cache = _cache()
    a = _entry(cache, b"a")
    b = _entry(cache, b"b")
    pins = frozenset([id(a)])
    cache._pic_hit_progress.pin_snapshot = lambda: pins
    assert cache._extra_device_protected() == (2, 0)
    assert cache._extra_device_protected() == (2, 0)
    acquire_segment_lock(cache, a)
    assert cache._extra_device_protected() == (0, 0)
    release_segment_lock(cache, a)
    assert cache._extra_device_protected() == (2, 0)
    cache._pic_pending["b"] = (b, "load", None)
    assert cache._extra_device_protected() == (4, 0)
    cache._pic_pending.clear()
    cache._set_device_slots(a, a.full_kv_slots, 1)
    assert cache._extra_device_protected() == (2, 1)
    cache._set_device_slots(a, None, None)
    assert cache._extra_device_protected() == (0, 0)


def test_ready_device_pin_prevents_reclamation_and_counts_protection():
    cache = _cache()
    source = _entry(cache, b"source", age=1)
    _entry(cache, b"other", age=2)
    lease = cache._pic_hit_progress.acquire(b"source", 3)
    result = cache.evict(EvictParams(num_tokens=2))
    assert result.num_tokens_evicted == 2
    assert list(cache._entries) == [b"source"]
    assert cache.protected_size() == 2
    assert cache.evictable_size() == 0
    cache._pic_hit_progress.release(lease)
    assert cache.evict(EvictParams(num_tokens=2)).num_tokens_evicted == 2
    assert source.seg_hash not in cache._entries


@pytest.mark.parametrize('method,first,second', [
    ('evictable_size', 3, 2), ('protected_size', 2, 3),
    ('mamba_evictable_size', 0, 1), ('mamba_protected_size', 1, 0),
])
def test_size_scan_reads_one_fresh_snapshot_without_per_entry_queries(monkeypatch, method, first, second):
    cache = _cache()
    source = _entry(cache, b'source')
    cache._set_device_slots(source, source.full_kv_slots, 1)
    other = _entry(cache, b'other')
    cache._set_device_slots(other, torch.tensor([20, 21, 22]), other.mamba_state_slot)
    progress = cache._pic_hit_progress
    progress.pins[id(source)] = 1

    def unexpected_query(entry):
        raise AssertionError('entry scan must use the bulk pin snapshot')

    monkeypatch.setattr(progress, 'pin_count', unexpected_query)
    assert getattr(cache, method)() == first
    assert progress.snapshot_calls == 1
    progress.pins = {id(other): 1}
    assert getattr(cache, method)() == second
    assert progress.snapshot_calls == 2


@pytest.mark.parametrize('native_progress', [False, True])
def test_device_entry_scan_preserves_order_live_locks_and_identity_holds(native_progress):
    cache = _cache()
    progress = cache._pic_hit_progress
    if not native_progress:
        cache._pic_hit_progress = None
    first = _entry(cache, b'first')
    other = _entry(cache, b'other')
    host = _entry(cache, b'host', host=True)
    stale = _entry(cache, b'replaced')
    replacement = _entry(cache, b'replaced')

    candidates = cache._device_entries()
    acquire_segment_lock(cache, first)
    assert list(candidates) == [other, replacement]
    protected = cache._device_entries(protected=True)
    release_segment_lock(cache, first)
    assert list(protected) == []

    cache._pic_pending.update({-1: (first, 'load', None),
                               -2: (first, 'wt_backup', None),
                               -3: (host, 'early_load', None),
                               -4: (stale, 'write', None)})
    progress.pins = {id(first): 1, id(host): 1, id(stale): 1}
    protected = cache._device_entries(protected=True)
    acquire_segment_lock(cache, other)
    assert list(protected) == [first, other]
    assert list(cache._device_entries()) == [replacement]
    cache._pic_pending.clear()
    release_segment_lock(cache, other)
    assert list(cache._device_entries()) == ([other, replacement] if native_progress
                                             else [first, other, replacement])
    progress.pins.clear()
    assert list(cache._device_entries()) == [first, other, replacement]


@pytest.mark.parametrize('native_progress', [False, True])
def test_size_scan_tracks_live_locks_residency_replacement_and_reset(native_progress):
    cache = _cache()
    progress = cache._pic_hit_progress
    if not native_progress:
        cache._pic_hit_progress = None
    source = _entry(cache, b'source')
    cache._set_device_slots(source, source.full_kv_slots, 1)
    _entry(cache, b'other')
    host = _entry(cache, b'host', host=True)

    def sizes():
        return (cache.evictable_size(), cache.protected_size(),
                cache.mamba_evictable_size(), cache.mamba_protected_size())

    assert sizes() == (4, 0, 1, 0)
    acquire_segment_lock(cache, source)
    assert sizes() == (2, 2, 0, 1)
    release_segment_lock(cache, source)
    assert sizes() == (4, 0, 1, 0)
    if native_progress:
        progress.pins[id(source)] = 1
        assert sizes() == (2, 2, 0, 1)
        progress.pins.clear()

    cache._pic_pending[-1000] = (source, 'load', None)
    assert sizes() == (2, 2, 0, 1)
    acquire_segment_lock(cache, source, 2)
    # A stale hold belongs to the old identity, not a replacement with its key.
    replacement = _entry(cache, b'source')
    cache._set_device_slots(replacement, torch.arange(3), replacement.mamba_state_slot)
    release_segment_lock(cache, source, 2)
    assert sizes() == (5, 0, 0, 0)
    cache._pic_pending.clear()
    cache._set_device_slots(host, torch.arange(4), 2)
    assert sizes() == (9, 0, 1, 0)
    cache._pic_pending[-1001] = (host, 'early_load', None)
    if native_progress:
        progress.pins[id(host)] = 1
    assert sizes() == (5, 4, 0, 1)
    cache._pic_pending.clear()
    progress.pins.clear()
    cache._set_device_slots(host, None, host.mamba_state_slot)
    assert sizes() == (5, 0, 0, 0)
    cache._pic_residency_deltas = {}
    cache.reset()
    assert sizes() == (0, 0, 0, 0)


def test_incremental_sizes_deduplicate_holds_without_scanning_resident_entries():
    cache = _cache()
    source = _entry(cache, b'source')
    cache._set_device_slots(source, source.full_kv_slots, 0)
    other = _entry(cache, b'other')
    host = _entry(cache, b'host', host=True)
    acquire_segment_lock(cache, source, 2)
    cache._pic_pending.update({-1: (source, 'load', None),
                               -2: (other, 'write', None),
                               -3: (other, 'wt_backup', None)})
    progress = cache._pic_hit_progress
    progress.pins = {id(source): 1, id(other): 2, id(host): 1}

    class NoScan(dict):
        def values(self):
            raise AssertionError('capacity queries must not scan resident entries')

    cache._entries = NoScan(cache._entries)
    assert cache.total_size() == 4
    assert cache.evictable_size() == cache.mamba_evictable_size() == 0
    assert cache.protected_size() == 4 and cache.mamba_protected_size() == 1
    release_segment_lock(cache, source)
    assert cache.protected_size() == 4
    release_segment_lock(cache, source)
    assert cache.protected_size() == 4  # Native/pending holds remain authoritative.
    progress.pins.clear()
    cache._pic_pending.clear()
    assert cache.evictable_size() == 4 and cache.mamba_evictable_size() == 1
    assert cache.protected_size() == cache.mamba_protected_size() == 0


def test_incremental_sizes_exclude_borrowed_radix_entries():
    cache = _cache()
    borrowed = SegmentEntry(b'radix', torch.arange(7), None, mamba_state_slot=0)
    acquire_segment_lock(cache, borrowed)
    cache._set_device_slots(borrowed, torch.arange(9), 1)
    cache._pic_pending[-1] = (borrowed, 'load', None)
    cache._pic_hit_progress.publish(borrowed)
    cache._pic_hit_progress.pins[id(borrowed)] = 1
    release_segment_lock(cache, borrowed)
    assert cache.total_size() == cache.evictable_size() == cache.protected_size() == 0
    assert cache.mamba_evictable_size() == cache.mamba_protected_size() == 0


@pytest.mark.parametrize("newer_python_touch", [False, True])
def test_native_touch_preserves_sequence_and_runs_access_side_effects(newer_python_touch):
    cache = _cache()
    source = _entry(cache, b"source", age=1)
    other = _entry(cache, b"other", age=10)
    lease = cache._pic_hit_progress.acquire(b"source", 11)
    cache._pic_hit_progress.release(lease)
    if newer_python_touch:
        source.last_access_time = 20
    result = cache.evict(EvictParams(num_tokens=2))
    assert result.num_tokens_evicted == 2
    assert source.seg_hash in cache._entries
    assert other.seg_hash not in cache._entries
    assert source.hit_count == 2
    assert source.last_access_time == (20 if newer_python_touch else 11)


def test_host_pin_prevents_host_eviction_until_dma_finishes():
    cache = _cache()
    host = _entry(cache, b"host", host=True)
    cache._hicache_controller = SimpleNamespace(
        write_policy="write_back",
        evict_host=lambda slots, backup_only: None)
    lease = cache._pic_hit_progress.acquire(b"host", 2)
    assert cache.evict_host(EvictParams(num_tokens=2)).num_tokens_evicted == 0
    assert host.host_value.tolist() == [100, 101]
    cache._pic_hit_progress.release(lease)
    assert cache.evict_host(EvictParams(num_tokens=2)).num_tokens_evicted == 2
    assert not cache._entries


def test_transient_last_python_unlock_waits_for_native_dma_then_drops():
    cache = _cache()
    source = _entry(cache, b"active", transient=True)
    acquire_segment_lock(cache, source)
    lease = cache._pic_hit_progress.acquire(b"active", 2)
    release_segment_lock(cache, source)
    assert source.seg_hash in cache._entries
    assert not cache.token_to_kv_pool_allocator.freed
    cache._pic_hit_progress.release(lease)
    cache._pic_drain_hit_touches()
    assert not cache._entries
    assert len(cache.token_to_kv_pool_allocator.freed) == 1


def test_host_only_transient_is_reclaimed_after_native_dma_finishes():
    cache = _cache()
    source = _entry(cache, b"active-host", host=True, transient=True)
    acquire_segment_lock(cache, source)
    freed_host = []
    cache._hicache_controller = SimpleNamespace(
        write_policy="write_back",
        evict_host=lambda slots, backup_only: freed_host.append(slots.tolist()))
    lease = cache._pic_hit_progress.acquire(b"active-host", 2)
    release_segment_lock(cache, source)
    assert source.seg_hash in cache._entries
    cache._pic_hit_progress.release(lease)
    cache._pic_drain_hit_touches()
    assert not cache._entries
    assert not cache.token_to_kv_pool_allocator.freed
    assert freed_host == [[100, 101]]


def test_loading_device_is_published_only_after_load_ack():
    cache = _cache()
    source = SegmentEntry(b"loading", torch.tensor([10, 11]), torch.tensor([1, 2]))
    cache._store_entry(source)
    cache._pic_pending[-1000] = (source, "load", None)
    cache._pic_publish_ready(source)
    assert not cache._pic_hit_progress.entries
    cache.on_hicache_ack(-1000)
    assert cache._pic_hit_progress.acquire(b"loading", 2) is source


def test_early_reload_keeps_published_host_source_until_ack(monkeypatch):
    cache = _cache()
    entry = _entry(cache, b"host-reload", host=True)
    progress = cache._pic_hit_progress
    published = []
    monkeypatch.setattr(progress, "publish", lambda e, **_: published.append(e.full_kv_slots))
    cache._set_device_slots(entry, torch.tensor([10, 11]), entry.mamba_state_slot)
    acquire_segment_lock(cache, entry)
    cache._pic_pending[-1000] = (entry, "early_load", None)
    assert not cache._pic_publish_ready(entry)
    lease = progress.acquire(entry.seg_hash, 2)
    assert not published
    progress.release(lease)
    cache.on_hicache_ack(-1000)
    assert len(published) == 1 and published[0] is entry.full_kv_slots


def test_demote_ack_preserves_device_source_borrowed_by_native_dma():
    cache = _cache()
    source = _entry(cache, b"source")
    source.host_value = torch.tensor([100, 101])
    cache._hicache_controller = SimpleNamespace(write_policy="write_back")
    cache._pic_pending[-1000] = (source, "write", (source.full_kv_slots, None))
    lease = cache._pic_hit_progress.acquire(b"source", 2)
    cache.on_hicache_ack(-1000)
    assert source.full_kv_slots.tolist() == [10, 11]
    assert not cache.token_to_kv_pool_allocator.freed
    cache._pic_hit_progress.release(lease)
    assert cache.evict(EvictParams(num_tokens=2)).num_tokens_evicted == 2
    assert source.full_kv_slots is None
    assert source.host_value.tolist() == [100, 101]
    assert len(cache.token_to_kv_pool_allocator.freed) == 1


def test_transient_waits_for_backup_ack_after_native_dma_finishes():
    cache = _cache()
    source = _entry(cache, b"active", transient=True)
    acquire_segment_lock(cache, source)
    lease = cache._pic_hit_progress.acquire(b"active", 2)
    cache._pic_hit_progress.release(lease)
    cache._pic_pending[-1000] = (source, "wt_backup", None)
    source.host_value = torch.tensor([100, 101])
    freed_host = []
    cache._hicache_controller = SimpleNamespace(
        write_policy="write_back",
        evict_host=lambda slots, backup_only: freed_host.append(slots.tolist()))
    cache._pic_drain_hit_touches()
    release_segment_lock(cache, source)
    assert source.seg_hash in cache._entries
    assert not cache.token_to_kv_pool_allocator.freed
    cache.on_hicache_ack(-1000)
    assert not cache._entries
    assert len(cache.token_to_kv_pool_allocator.freed) == 1
    assert freed_host == [[100, 101]]


def test_reset_rejects_active_native_dma_before_clearing_cache():
    cache = _cache()
    source = _entry(cache, b"source")
    cache._pic_hit_progress.acquire(b"source", 2)
    with pytest.raises(RuntimeError, match="active DMA"):
        cache.reset()
    assert cache._entries[source.seg_hash] is source


def test_late_pin_after_candidate_selection_blocks_actual_free():
    cache = _cache()
    source = _entry(cache, b"source", age=1)
    lease = []

    class Policy:
        @staticmethod
        def get_priority(entry):
            if entry is source and not lease:
                lease.append(cache._pic_hit_progress.acquire(b"source", 3))
            return entry.last_access_time

    cache.eviction_strategy = Policy()
    assert cache.evict(EvictParams(num_tokens=2)).num_tokens_evicted == 0
    assert source.seg_hash in cache._entries
    assert not cache.token_to_kv_pool_allocator.freed


def test_unapplied_touch_after_candidate_selection_blocks_stale_eviction():
    cache = _cache()
    source = _entry(cache, b"source", age=1)

    class Policy:
        @staticmethod
        def get_priority(entry):
            lease = cache._pic_hit_progress.acquire(b"source", 3)
            cache._pic_hit_progress.release(lease)
            return entry.last_access_time

    cache.eviction_strategy = Policy()
    assert cache.evict(EvictParams(num_tokens=2)).num_tokens_evicted == 0
    assert source.seg_hash in cache._entries
    assert not cache.token_to_kv_pool_allocator.freed
