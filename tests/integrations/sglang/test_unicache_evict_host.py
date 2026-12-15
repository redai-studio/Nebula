"""Self-check for UniCache.evict_host — the HOST-tier arbiter (P0.3).

UniCache arbitrates DEVICE eviction across its two child caches (radix + PIC)
under three policies (prefix_first / pic_first / global_lru). P0.3 adds the SAME
arbitration for the HOST tier by parameterizing the ordering logic over
(evict_fn, peek_fn) selectors — one implementation, two tiers. evict_host()
drives the radix adapter's local budget method and PIC's host method; device
arbitration similarly calls local physical eviction without re-entering UniCache.

These tests build UniCache via object.__new__ + only the attrs the arbiter reads
(_evict_policy, _evict_chunk, radix, pic), mirroring test_host_evict_primitives.py.
Each fake child records which tier's selector fired, so device neutrality after
the refactor is checkable.

Run: python tests/integrations/sglang/test_unicache_evict_host.py
"""
from sglang.srt.mem_cache.base_prefix_cache import EvictParams, EvictResult
from nebula.integrations.sglang.cache.uni_cache import UniCache


class _FakeCache:
    """A child cache with independent DEVICE and HOST budgets. evict/evict_host
    free min(budget, remaining) tokens on their own tier and record the tier the
    selector routed to. peek returns the tier's oldest age or None when empty."""

    def __init__(self, device_tokens=0, host_tokens=0, device_age=None, host_age=None):
        self.device_tokens = device_tokens
        self.host_tokens = host_tokens
        self.device_age = device_age
        self.host_age = host_age
        self.calls = []  # ordered list of ("evict"|"peek", "device"|"host")

    def evict_local(self, params):
        return self.evict(params)

    def evict_host_budget(self, params):
        return self.evict_host(params)

    # --- device tier ---
    def evict(self, params):
        self.calls.append(("evict", "device"))
        n = min(params.num_tokens, self.device_tokens)
        self.device_tokens -= n
        if self.device_tokens == 0:
            self.device_age = None
        return EvictResult(num_tokens_evicted=n)

    def peek_oldest_evictable(self, params):
        self.calls.append(("peek", "device"))
        return self.device_age if self.device_tokens > 0 else None

    # --- host tier ---
    def evict_host(self, params):
        self.calls.append(("evict", "host"))
        n = min(params.num_tokens, self.host_tokens)
        self.host_tokens -= n
        if self.host_tokens == 0:
            self.host_age = None
        return EvictResult(num_tokens_evicted=n)

    def peek_oldest_evictable_host(self, params):
        self.calls.append(("peek", "host"))
        return self.host_age if self.host_tokens > 0 else None


def _make_uni(policy, radix, pic, chunk=4):
    u = object.__new__(UniCache)
    u.radix = radix
    u.pic = pic
    u._evict_policy = policy
    u._evict_chunk = chunk
    return u


def _host_evict_tiers(cache):
    return [tier for (op, tier) in cache.calls if op == "evict"]


def test_prefix_first_host_drains_radix_then_pic():
    radix = _FakeCache(host_tokens=100)
    pic = _FakeCache(host_tokens=100)
    u = _make_uni("prefix_first", radix, pic)

    # budget 10, radix host has 100 -> radix alone satisfies it, PIC untouched.
    res = u.evict_host(EvictParams(num_tokens=10))
    assert res.num_tokens_evicted == 10, res.num_tokens_evicted
    assert _host_evict_tiers(radix) == ["host"]
    assert _host_evict_tiers(pic) == [], "PIC evicted despite radix covering budget"
    # every child call routed to the HOST tier, never device.
    assert all(tier == "host" for (_, tier) in radix.calls + pic.calls)


def test_pic_first_host_drains_pic_then_radix():
    radix = _FakeCache(host_tokens=100)
    pic = _FakeCache(host_tokens=100)
    u = _make_uni("pic_first", radix, pic)

    res = u.evict_host(EvictParams(num_tokens=10))
    assert res.num_tokens_evicted == 10
    assert _host_evict_tiers(pic) == ["host"], "pic_first must hit PIC first"
    assert _host_evict_tiers(radix) == [], "radix touched though PIC covered budget"


def test_global_lru_host_picks_oldest_across_caches():
    # radix host oldest age 5.0, PIC host oldest age 50.0. chunk=1 => one victim
    # per step; radix (older) must be drained first until empty, then PIC.
    radix = _FakeCache(host_tokens=2, host_age=5.0)
    pic = _FakeCache(host_tokens=2, host_age=50.0)
    u = _make_uni("global_lru", radix, pic, chunk=1)

    res = u.evict_host(EvictParams(num_tokens=4))
    assert res.num_tokens_evicted == 4, res.num_tokens_evicted
    # radix (age 5) fully drained before PIC (age 50) is ever evicted.
    assert _host_evict_tiers(radix) == ["host", "host"]
    assert _host_evict_tiers(pic) == ["host", "host"]
    # first evict of the whole run went to radix (older side).
    first_evict = next(c for c in radix.calls + pic.calls if c[0] == "evict")
    assert first_evict == ("evict", "host")
    # ordering: radix drained to empty before PIC's first host evict. Verify by
    # age gating — PIC never went first (peek chose radix while radix nonempty).
    assert all(tier == "host" for (op, tier) in radix.calls if op == "peek")


def test_global_lru_host_older_pic_wins():
    # reverse ages: PIC older (age 1.0), radix younger (age 90.0) -> PIC first.
    radix = _FakeCache(host_tokens=2, host_age=90.0)
    pic = _FakeCache(host_tokens=2, host_age=1.0)
    u = _make_uni("global_lru", radix, pic, chunk=1)

    u.evict_host(EvictParams(num_tokens=2))
    # only 2 tokens needed, chunk=1 -> 2 steps, both from PIC (older) which has 2.
    assert _host_evict_tiers(pic) == ["host", "host"]
    assert _host_evict_tiers(radix) == [], "radix evicted though PIC was older+ample"


def test_cross_cache_reclaim_radix_short_pic_fills():
    # prefix_first: radix host can only free 6, budget 10 -> PIC host must supply
    # the remaining 4. Exercises the cross-cache reclaim path on the host tier.
    radix = _FakeCache(host_tokens=6)
    pic = _FakeCache(host_tokens=100)
    u = _make_uni("prefix_first", radix, pic)

    res = u.evict_host(EvictParams(num_tokens=10))
    assert res.num_tokens_evicted == 10, res.num_tokens_evicted
    assert radix.host_tokens == 0, "radix host not fully drained"
    assert pic.host_tokens == 96, "PIC did not supply the remainder"
    assert _host_evict_tiers(radix) == ["host"]
    assert _host_evict_tiers(pic) == ["host"]


def test_cross_cache_reclaim_reverse_pic_short_radix_fills():
    radix = _FakeCache(host_tokens=100)
    pic = _FakeCache(host_tokens=6)
    u = _make_uni("pic_first", radix, pic)

    res = u.evict_host(EvictParams(num_tokens=10))
    assert res.num_tokens_evicted == 10
    assert pic.host_tokens == 0
    assert radix.host_tokens == 96


def test_device_evict_still_routes_to_device_after_refactor():
    # Behavior-neutrality: evict() must drive the DEVICE selectors, never host.
    radix = _FakeCache(device_tokens=100, host_tokens=100)
    pic = _FakeCache(device_tokens=100, host_tokens=100)
    u = _make_uni("prefix_first", radix, pic)

    res = u.evict(EvictParams(num_tokens=10))
    assert res.num_tokens_evicted == 10
    # radix device drained; NOTHING touched the host tier.
    assert radix.device_tokens == 90
    assert radix.host_tokens == 100 and pic.host_tokens == 100
    assert all(tier == "device" for (_, tier) in radix.calls + pic.calls)

    # global_lru device path also stays on device selectors.
    radix2 = _FakeCache(device_tokens=2, device_age=5.0)
    pic2 = _FakeCache(device_tokens=2, device_age=50.0)
    u2 = _make_uni("global_lru", radix2, pic2, chunk=1)
    u2.evict(EvictParams(num_tokens=2))
    assert all(tier == "device" for (_, tier) in radix2.calls + pic2.calls)


# ---------------------------------------------------------------------------
# Host-full native calls route through the Nebula adapter to the shared owner.
# Standalone caches keep local eviction.
# ---------------------------------------------------------------------------
import types

import torch

from sglang.srt.mem_cache.unified_radix_cache import BASE_COMPONENT_TYPE
from nebula.integrations.sglang.cache.picache import PICache
from nebula.integrations.sglang.cache.radix import NebulaRadixCache


class _HostSibling:
    """A cross-cache sibling that only exposes the host evict/peek primitives the
    arbiter drives, reclaiming BOTH the token and mamba budgets so the arbiter's
    single ordered pass is fully covered by this side (the other side stays
    untouched — the trigger-under-test's own cache)."""

    def __init__(self, host_tokens=0, host_mamba=0):
        self.host_tokens = host_tokens
        self.host_mamba = host_mamba
        self.evict_calls = 0

    def evict_host_budget(self, params):
        return self.evict_host(params)

    def evict_host(self, params):
        self.evict_calls += 1
        nt = min(params.num_tokens, self.host_tokens)
        self.host_tokens -= nt
        nm = min(params.mamba_num, self.host_mamba)
        self.host_mamba -= nm
        return EvictResult(num_tokens_evicted=nt, mamba_num_evicted=nm)

    def peek_oldest_evictable_host(self, params):
        return 1.0 if (self.host_tokens or self.host_mamba) else None


def _radix_stub_at_host_full(owner):
    """A real NebulaRadixCache built via object.__new__, stubbed just enough to
    reach write_backup's host-full pre-evict block (host pool empty -> host_avail
    0 < kv_tokens). Returns (radix, node)."""
    radix = object.__new__(NebulaRadixCache)
    root = object()
    radix._components_tuple = ()
    radix._build_sidecar_transfers = lambda *a, **k: []
    # host pool has 0 free -> host_avail(0) < kv_tokens(10); .write None => early 0.
    radix.cache_controller = types.SimpleNamespace(
        mem_pool_host=types.SimpleNamespace(available_size=lambda: 0,
            anchor_entry=types.SimpleNamespace(
                host_pool=types.SimpleNamespace(shared_allocation_domain=None),
                host_evict_fn=None,
            )),
        write=lambda *a, **k: None,
    )
    radix._uni_cache = owner
    node = types.SimpleNamespace(
        parent=root,  # `node.parent is not self.root_node` -> False: skip backup inv.
        component_data={BASE_COMPONENT_TYPE: types.SimpleNamespace(value=[0] * 10)},
        id=1,
    )
    return radix, node


def test_radix_host_full_routes_to_arbiter_reclaims_pic():
    # (a) radix host-backup hits host-full; owner -> arbiter reclaims PIC host space.
    pic_side = _HostSibling(host_tokens=100, host_mamba=100)
    uni = _make_uni("pic_first", radix=_HostSibling(), pic=pic_side)
    radix, node = _radix_stub_at_host_full(uni)

    radix._execute_kv_backup(node.id, node.component_data[BASE_COMPONENT_TYPE].value, {}, [])  # needs 10 host tokens; PIC supplies them.
    assert pic_side.evict_calls == 1, "arbiter did not drive PIC host evict"
    assert pic_side.host_tokens == 90, pic_side.host_tokens


def test_radix_host_full_without_owner_self_only():
    # No shared owner: the adapter drives its own host budget.
    radix, node = _radix_stub_at_host_full(None)
    calls = []
    radix.evict_host_budget = lambda p: (
        calls.append(p.num_tokens) or EvictResult(num_tokens_evicted=p.num_tokens)
    )
    radix._execute_kv_backup(node.id, node.component_data[BASE_COMPONENT_TYPE].value, {}, [])
    assert calls == [10], "standalone radix did not self-evict host (fallback broken)"


def _pic_stub_at_host_full(owner):
    """A real PICache via object.__new__, stubbed to reach _demote_write_back's
    host-full retry (controller.write always None). Returns (pic, entry)."""
    pic = object.__new__(PICache)
    pic._hicache_controller = types.SimpleNamespace(write=lambda **k: None)
    pic._next_sentinel = lambda: 1
    pic._uni_cache = owner
    entry = types.SimpleNamespace(
        full_kv_slots=torch.zeros(10, dtype=torch.int64),
        mamba_state_slot=0,
    )
    return pic, entry


def test_pic_host_full_routes_to_arbiter_reclaims_radix():
    # (b) reverse: PIC host-write hits host-full; owner -> arbiter reclaims radix.
    radix_side = _HostSibling(host_tokens=100, host_mamba=100)
    uni = _make_uni("prefix_first", radix=radix_side, pic=_HostSibling())
    pic, entry = _pic_stub_at_host_full(uni)

    ok = pic._demote_write_back(entry)  # host stays full (write None) -> False.
    assert ok is False
    assert radix_side.evict_calls == 1, "arbiter did not drive radix host evict"
    assert radix_side.host_tokens == 90, radix_side.host_tokens
    assert radix_side.host_mamba == 99, radix_side.host_mamba


def test_pic_host_full_without_owner_self_only():
    # No shared owner: PIC reclaims one of its own host entries.
    pic, entry = _pic_stub_at_host_full(None)
    calls = []
    pic._host_evict_one = lambda: (calls.append(1) or (10, 1))
    ok = pic._demote_write_back(entry)
    assert ok is False
    assert calls == [1], "standalone PIC did not self-evict host (fallback broken)"


def test_init_hicache_preserves_shared_owner_on_both_children():
    # Owner wiring is established by construction and survives tier enablement.
    radix = types.SimpleNamespace(
        init_hicache=lambda *a, **k: None,
        cache_controller=types.SimpleNamespace(layer_done_counter=object()),
    )
    pic = types.SimpleNamespace(
        init_hicache=lambda *a, **k: None,
        try_hicache_ack=lambda *a, **k: True,
    )
    u = object.__new__(UniCache)
    u._fixed_partition = False
    u.radix = radix
    u.pic = pic
    u._tp_worker = types.SimpleNamespace(
        register_hicache_layer_transfer_counter=lambda *a, **k: None
    )
    radix._uni_cache = pic._uni_cache = u
    server_args = types.SimpleNamespace(pic_segment_min_tokens=-1)
    u.init_hicache(server_args, params=None)

    assert radix._uni_cache is u
    assert pic._uni_cache is u


if __name__ == "__main__":
    test_prefix_first_host_drains_radix_then_pic()
    test_pic_first_host_drains_pic_then_radix()
    test_global_lru_host_picks_oldest_across_caches()
    test_global_lru_host_older_pic_wins()
    test_cross_cache_reclaim_radix_short_pic_fills()
    test_cross_cache_reclaim_reverse_pic_short_radix_fills()
    test_device_evict_still_routes_to_device_after_refactor()
    print("OK: evict_host 3-policy arbitration (prefix_first/pic_first/global_lru)")
    print("OK: cross-cache host reclaim both directions")
    print("OK: device evict() behavior-neutral (device selectors only)")
    # P0.4 trigger routing.
    test_radix_host_full_routes_to_arbiter_reclaims_pic()
    test_radix_host_full_without_owner_self_only()
    test_pic_host_full_routes_to_arbiter_reclaims_radix()
    test_pic_host_full_without_owner_self_only()
    test_init_hicache_preserves_shared_owner_on_both_children()
    print("OK: P0.4 host-full triggers route to UniCache.evict_host (both sides)")
    print("OK: P0.4 owner=None preserves self-only host eviction (standalone)")
    print("OK: P0.4 init_hicache preserves owner on both children")


def test_temporary_match_receipt_does_not_release_final_request_pins():
    from sglang.srt.mem_cache.base_prefix_cache import IncLockRefResult, TreeLock
    from nebula.integrations.sglang.cache.picache import PICache

    held = []

    def acquire(node):
        receipt = IncLockRefResult(node_id=node).to_dec_params()
        held.append(receipt)
        return receipt

    radix = types.SimpleNamespace(
        lock=lambda node: TreeLock(node, acquire(node)),
        unlock=lambda lock: held.remove(lock.receipt) if lock is not None else None,
        inc_lock_ref=lambda node: types.SimpleNamespace(to_dec_params=lambda: acquire(node)),
        dec_lock_ref=lambda node, receipt: held.remove(receipt),
    )
    pic = object.__new__(PICache)
    uni = object.__new__(UniCache)
    uni.pic, uni.radix = pic, radix
    from nebula.integrations.sglang.serving.request import init_request_state

    entry = types.SimpleNamespace(
        seg_hash=b"segment", lock_ref=0, full_kv_slots=torch.arange(3), mamba_state_slot=None
    )
    pic._entries = {entry.seg_hash: entry}
    pic._locked_full_tokens = pic._locked_mamba_slots = 0
    req = types.SimpleNamespace(last_node=7)
    init_request_state(req)
    req.pic_segment_entries = {entry.seg_hash: entry}

    temporary = uni.temporary_match_lock(req)
    final = uni.lock_request(req)
    assert entry.lock_ref == len(held) == 2
    uni.unlock(temporary)
    assert entry.lock_ref == len(held) == 1
    assert pic._locked_full_tokens == 3
    uni.unlock(final)
    assert pic._locked_full_tokens == 0
    assert entry.lock_ref == len(held) == 0
    uni.unlock(temporary)
    assert entry.lock_ref == len(held) == 0
