from types import SimpleNamespace
from unittest.mock import Mock

import pytest
import torch

from sglang.srt.mem_cache.base_prefix_cache import (
    BasePrefixCache,
    EvictParams,
    MatchPrefixParams,
    MatchResult,
)
from sglang.srt.managers.schedule_batch import ReqKvInfo
from nebula.integrations.sglang.cache.uni_cache import UniCache
from sglang.srt.mem_cache.unified_radix_cache import UnifiedRadixCache
from nebula.integrations.sglang.cache.picache import PICache, SegmentEntry, acquire_segment_lock, release_segment_lock

from .cache_fixtures import _mk_write_picache, _StubWriteController
from sglang.srt.managers.cache_controller import HiCacheAck


@pytest.fixture(autouse=True)
def native_runtime():
    from sglang.test.test_utils import published_topology
    with published_topology(device="cpu") as args:
        args._mamba_cache_chunk_size = 1
        yield


def _ack_cache(**kwargs):
    cache = object.__new__(UnifiedRadixCache)
    cache.buffer_pipeline = None
    cache.metrics_collector = None
    cache.tree_core = SimpleNamespace(enable_storage=False, finish_write_through=lambda *_: None)
    for name, value in kwargs.items():
        setattr(cache, name, value)
    return cache


def _mk_bare_picache():
    """A PICache with ONLY the foreign-ack bookkeeping attrs set, no CUDA/pools.

    B2 unit tests never touch device slots (they stub _free_device_slots), so
    booting real KV/mamba pools is unnecessary — bypass __init__ and set just the
    two fields on_hicache_ack / _next_sentinel read."""
    pic = object.__new__(PICache)
    pic._early_loads = {}
    pic._entries = {}
    pic._pic_pending = {}
    pic._pic_sentinel = -1000
    pic._host_lru = []
    return pic


# --- Task B2: PIC sentinel + _pic_pending + on_hicache_ack -------------------


def test_on_hicache_ack_write_frees_pinned_load_noop():
    pic = _mk_bare_picache()  # minimal, no GPU: stub free
    freed = []
    pic._free_device_slots = lambda slots: freed.append(slots)  # test seam
    s1 = pic._next_sentinel()
    s2 = pic._next_sentinel()
    assert s1 == -1000 and s2 == -1001  # never -1
    # B5: the write ack now also FINALIZES the demote (device freed -> entry
    # host-only + joins host-LRU), so entryW must be a real entry object.
    entryW = SegmentEntry(
        seg_hash=b"w", token_ids=None,
        full_kv_slots=torch.tensor([1, 2]), mamba_state_slot=3,
        host_value=torch.tensor([9]), mamba_host_value=8,
    )
    pic._pic_pending[s1] = (entryW, "write", "SLOTS")
    pic._pic_pending[s2] = ("entryL", "load", None)
    pic.on_hicache_ack(s1)  # write -> free pinned + finalize host-only
    pic.on_hicache_ack(s2)  # load  -> no-op
    assert freed == ["SLOTS"]
    assert s1 not in pic._pic_pending and s2 not in pic._pic_pending
    # finalized: device-absent, host copy kept, joined host-LRU.
    assert entryW.full_kv_slots is None and entryW.mamba_state_slot is None
    assert entryW.host_value is not None
    assert any(x is entryW for x in pic._host_lru)
    with pytest.raises(KeyError, match=str(s1)):
        pic.on_hicache_ack(s1)
    assert freed == ["SLOTS"]


def test_on_hicache_ack_unknown_raises():
    pic = _mk_bare_picache()
    with pytest.raises(KeyError, match="-99999"):
        pic.on_hicache_ack(-99999)


@pytest.mark.parametrize("kind", ["load", "wt_backup"])
def test_on_hicache_ack_consumes_real_pending_exactly_once(kind):
    pic = _mk_bare_picache()
    sentinel = pic._next_sentinel()
    pic._pic_pending[sentinel] = (object(), kind, None)
    pic.on_hicache_ack(sentinel)
    assert not pic._pic_pending
    with pytest.raises(KeyError, match=str(sentinel)):
        pic.on_hicache_ack(sentinel)


def test_foreign_ack_write_through_routes_unknown_to_handler():
    handler = Mock(return_value=True)
    ns = _ack_cache(ongoing_write_through={}, foreign_ack_handler=handler)
    # unknown ack -> handler called, no KeyError, early return
    UnifiedRadixCache._finish_write_through_ack(ns, -1001)
    handler.assert_called_once_with(-1001)


@pytest.mark.parametrize("ack_id", [7, -1001])
@pytest.mark.parametrize("with_handler", [False, True])
def test_unknown_native_write_ack_raises_unless_foreign_handler_accepts_negative_id(
    ack_id, with_handler
):
    handler = Mock(side_effect=lambda value: value < 0) if with_handler else None
    cache = _ack_cache(ongoing_write_through={}, foreign_ack_handler=handler)
    if ack_id < 0 and with_handler:
        UnifiedRadixCache._finish_write_through_ack(cache, ack_id)
        handler.assert_called_once_with(ack_id)
    else:
        with pytest.raises(KeyError, match=str(ack_id)):
            UnifiedRadixCache._finish_write_through_ack(cache, ack_id)
        if handler is not None:
            handler.assert_called_once_with(ack_id)


@pytest.mark.parametrize("ack_id", [7, -1001])
@pytest.mark.parametrize("with_handler", [False, True])
def test_unknown_native_load_ack_raises_unless_foreign_handler_accepts_negative_id(
    ack_id, with_handler
):
    handler = Mock(side_effect=lambda value: value < 0) if with_handler else None
    event = SimpleNamespace(query=lambda: True, synchronize=lambda: None)
    cache = _ack_cache(
        cache_controller=SimpleNamespace(ack_load_queue=[HiCacheAck(None, event, [ack_id])]),
        pp_rank=0,
        _all_reduce=lambda _count, _op: None,
        ongoing_load_back={},
        foreign_ack_handler=handler,
    )
    if ack_id < 0 and with_handler:
        UnifiedRadixCache.loading_check(cache, finish_count=1)
        handler.assert_called_once_with(ack_id)
    else:
        with pytest.raises(KeyError, match=str(ack_id)):
            UnifiedRadixCache.loading_check(cache, finish_count=1)
        if handler is not None:
            handler.assert_called_once_with(ack_id)


def test_blocking_native_write_drain_delivers_known_pic_duplicate_once():
    pic = _mk_bare_picache()
    sentinel = pic._next_sentinel()
    pic._pic_synced_write_acks = {sentinel}
    event = SimpleNamespace(synchronize=lambda: None)
    cache = _ack_cache()
    cache.ongoing_write_through = {7: (None, None, [])}
    cache.foreign_ack_handler = pic.try_hicache_ack
    cache.enable_storage = False
    cache.cache_controller = SimpleNamespace(
        ack_write_queue=[HiCacheAck(None, event, [7, sentinel])],
        start_writing=lambda: None
    )
    cache.writing_check(write_back=True)
    assert not cache.ongoing_write_through
    assert not cache.cache_controller.ack_write_queue
    assert not pic._pic_synced_write_acks


def test_foreign_ack_write_through_known_unchanged():
    handler = Mock(return_value=False)
    sentinel = ("node", "lock", "publish")
    ns = _ack_cache(ongoing_write_through={7: sentinel},
                         foreign_ack_handler=handler)
    # A foreign consumer declining the ack must preserve native pop/publication.
    try:
        UnifiedRadixCache._finish_write_through_ack(ns, 7)
    except Exception:
        pass
    handler.assert_called_once_with(7)
    assert 7 not in ns.ongoing_write_through


# --- Task A2: build_cache hierarchical init + wire + threshold -------------


def _build_unicache(monkeypatch, hierarchical, knob=-1):
    """Build a UniCache through build_cache with a real PICache over fake pools.

    The native UnifiedRadixCache + init_hicache path needs a served model's KV
    pools / host memory / controller threads — infeasible in a unit test. We
    stub UnifiedRadixCache with a double whose init_hicache mimics the native
    contract (sets cache_controller + load_back_threshold=10, registry.py:167 /
    unified_radix_cache.py:544) so the A2 build wiring is exercised faithfully:
    OFF -> controller stays None; ON -> counter registered, threshold overridden
    from the knob, foreign_ack_handler + _hicache_controller wired to PIC.
    """
    import nebula.integrations.sglang.cache.radix as urc
    from nebula.integrations.sglang.cache.factory import build_cache

    class _FakeRadix:
        def __init__(self, params):
            self.cache_controller = None
            self.foreign_ack_handler = None
            self.load_back_threshold = None

        def init_hicache(self, sa, params):
            self.cache_controller = SimpleNamespace(layer_done_counter=object())
            self.load_back_threshold = 10  # native default; A2 overrides it

    monkeypatch.setattr(urc, "NebulaRadixCache", _FakeRadix)

    rtp = SimpleNamespace(mamba_allocator=object(), mamba_pool=object())
    params = SimpleNamespace(
        req_to_token_pool=rtp, token_to_kv_pool_allocator=object()
    )
    sa = SimpleNamespace(
        page_size=1,
        pic_rope=False, pic_recompute_tokens=0,
        pic_checkpoint_algo=None, pic_redknot_enable=False,
        pic_enable=True,
        disaggregation_mode="null",
        enable_hierarchical_cache=hierarchical,
        pic_segment_min_tokens=knob,
    )
    ctx = SimpleNamespace(
        server_args=sa,
        model_config=SimpleNamespace(hf_config=SimpleNamespace(architectures=["Qwen3_5MoeForConditionalGeneration"])),
        params=params,
        is_hybrid_ssm=True,
        enable_hierarchical_cache=hierarchical,
        tp_worker=Mock(),
    )
    cache = build_cache(ctx)
    return cache, ctx


def test_build_hierarchical_off_controller_none(monkeypatch):
    # gate equivalence: enable_hierarchical_cache=False -> controller None.
    cache, ctx = _build_unicache(monkeypatch, hierarchical=False)
    assert cache.radix.cache_controller is None
    assert cache.pic._hicache_controller is None
    assert cache.radix.foreign_ack_handler is None
    ctx.tp_worker.register_hicache_layer_transfer_counter.assert_not_called()
    assert cache.radix._uni_cache is cache
    assert cache.pic._uni_cache is cache


def test_build_hierarchical_on_wires_controller_and_handler(monkeypatch):
    cache, ctx = _build_unicache(monkeypatch, hierarchical=True, knob=-1)
    assert cache.radix.cache_controller is not None
    # bound methods are re-created on each access, so `is` never holds; `==`
    # compares (__self__, __func__) -> proves it is PIC's own on_hicache_ack.
    assert cache.radix.foreign_ack_handler == cache.pic.try_hicache_ack
    assert cache.radix.foreign_ack_handler.__func__ is PICache.try_hicache_ack
    assert cache.radix.foreign_ack_handler.__self__ is cache.pic
    assert cache.pic._hicache_controller is cache.radix.cache_controller
    ctx.tp_worker.register_hicache_layer_transfer_counter.assert_called_once_with(cache)
    # knob=-1 -> load back all (-1), never the native default 10.
    assert cache.radix.load_back_threshold == -1
    assert cache.radix._uni_cache is cache
    assert cache.pic._uni_cache is cache


def test_only_consuming_batch_waits_on_early_layer(monkeypatch):
    from sglang.srt.managers.cache_controller import LayerDoneCounter

    cache, _ = _build_unicache(monkeypatch, hierarchical=True)
    counter = object.__new__(LayerDoneCounter)
    native = Mock()
    counter.events = [native]
    counter.num_counters = 1
    cache.cache_controller.layer_done_counter = counter
    early = Mock()
    cache.set_consumer(early)
    counter.wait_until(2)
    early.wait.assert_called_once_with(2)
    cache.set_consumer(-1)
    counter.wait_until(3)
    early.wait.assert_called_once()
    cache.set_consumer(0)
    counter.wait_until(5)
    native.wait.assert_called_once_with(5)
    assert counter.events[:counter.num_counters] == [native]


def test_build_hierarchical_on_threshold_tracks_knob(monkeypatch):
    # small-seg threshold aligned to the single knob, never hardcoded 10.
    cache, _ = _build_unicache(monkeypatch, hierarchical=True, knob=32)
    assert cache.radix.load_back_threshold == 32


# --- Task A3: radix-only hicache hooks delegate past __getattr__ -> pic -------


def test_hicache_hooks_delegate_to_radix(monkeypatch):
    cache, _ = _build_unicache(monkeypatch, hierarchical=False)
    # enable_storage is a UniCache property forwarding to radix, NOT __getattr__
    # falling through to pic: prove it reads radix even when pic disagrees.
    cache.radix.enable_storage = "RADIX"
    cache.pic.enable_storage = "PIC"  # __getattr__ would return this if not delegated
    assert cache.enable_storage == "RADIX"
    # Behavioral: each no-arg hook must FORWARD to radix.<m> (not reimplement or
    # route to pic). Stub radix.<m> to return a unique sentinel and assert the
    # UniCache method hands that exact object back.
    for m in ("check_hicache_events", "ready_to_load_host_cache",
              "flush_write_through_acks"):
        sentinel = object()
        setattr(cache.radix, m, lambda s=sentinel: s)
        assert getattr(cache, m)() is sentinel, f"{m} not forwarded to radix"
    # init_load_back takes one arg and unpacks radix's (new_len, last_node) tuple;
    # with req=None it forwards radix's result verbatim.
    sentinel = (0, "NODE")
    cache.radix.init_load_back = lambda params: sentinel
    assert cache.init_load_back(SimpleNamespace(req=None)) == sentinel


# --- Task A4: match_prefix propagates radix prefix host-hit signals -----------
#
# A host-demoted radix prefix hit must reach the native admission path:
# needs_host_load_back() (schedule_batch.py) fires only if the MatchResult that
# UniCache.match_prefix returns carries host_hit_length / mamba_host_hit_length.
# Both the b==0 (pure-PIC extend) and b>0 (synthetic seg0) return paths must
# forward these from the radix rmatch. The scatter worker leg must NOT (no
# request-level radix linkage -> would wrongly trigger admission load-back).


class _HostHitRadix(BasePrefixCache):
    """Radix double reporting a host-only prefix hit (host_hit_length=64).

    `slots` is the device prefix (p = numel); hb (when cow_mamba=True) stashes
    req.mamba_cow_src_index so the b>0 synthetic-seg0 build succeeds.
    """

    def __init__(self, slots, hb=None, host_hit=64):
        self.slots = slots
        self.p_dev = int(slots.numel())
        self.hb = hb
        self.host_hit = host_hit  # host-only tokens beyond the device prefix
        self.req_to_token_pool = SimpleNamespace(mamba_allocator=object())
        self.token_to_kv_pool_allocator = SimpleNamespace(device="cpu")
        self.page_size = 1
        self.disable = False

    def match_prefix(self, params):
        if params.cow_mamba and self.hb is not None:
            params.req.kv.mamba_cow_src_index = torch.tensor(
                [self.hb], dtype=torch.int64
            )
        return MatchResult(
            device_prefix_len=int(self.slots.numel()),
            last_device_node="dn",
            last_host_node="hn",
            best_match_node="bn",
            host_hit_length=self.host_hit,
            mamba_host_hit_length=self.host_hit,
        )

    def path_device_indices(self, node):
        if node == "bn":
            return torch.arange(self.p_dev + self.host_hit)
        return self.slots

    def init_load_back(self, params):
        # native load-back: return the [p, p+host_hit) device slots + deep node.
        new = torch.arange(
            self.p_dev, self.p_dev + self.host_hit, dtype=torch.int64
        )
        return int(new.numel()), "bn"

    def checkpoint(self, req, *, finished):
        pass

    def prefix_device_indices(self, req):
        return req._pic_prefix_indices[:req.prefix_len]

    def reset(self):
        pass

    def cache_unfinished_req(self, req, **kw):
        pass

    def evict(self, params):
        pass

    def inc_lock_ref(self, node):
        from sglang.srt.mem_cache.base_prefix_cache import IncLockRefResult

        return IncLockRefResult()

    inc_host_lock_ref = inc_lock_ref

    def dec_lock_ref(self, node, params=None):
        pass

    dec_host_lock_ref = dec_lock_ref


class _HostHitPic(BasePrefixCache):
    """PIC double: seg (5,8) is a hit; empty match otherwise."""

    def __init__(self):
        self.req_to_token_pool = SimpleNamespace(mamba_allocator=object())
        self.mamba_allocator = self.req_to_token_pool.mamba_allocator
        self.token_to_kv_pool_allocator = SimpleNamespace(device="cpu")
        self.page_size = 1
        self.disable = False

    def match_prefix(self, params):
        per = []
        for (s, e) in params.req.pic_segments:
            if (s, e) == (5, 8):
                per.append(SegmentEntry(
                    seg_hash=b"h58", token_ids=torch.tensor([0, 0, 0]),
                    full_kv_slots=torch.tensor([50, 51, 52]),
                    mamba_state_slot=7))
            else:
                per.append(None)
        dev = (torch.tensor([50, 51, 52]) if any(p for p in per)
               else torch.empty(0, dtype=torch.int64))
        params.req._pic_prefix_indices = dev
        return MatchResult(int(dev.numel()), None, None, None, pic_segment_entries=per)

    def checkpoint(self, req, *, finished):
        pass

    def prefix_device_indices(self, req):
        return req._pic_prefix_indices[:req.prefix_len]

    def reset(self):
        pass

    def cache_unfinished_req(self, req, **kw):
        pass

    def evict(self, params):
        pass

    def inc_lock_ref(self, node):
        pass

    def dec_lock_ref(self, node, params=None):
        pass


def _mk_req(segments):
    return SimpleNamespace(
        pic_segments=list(segments), origin_input_ids=list(range(12)),
        extra_key=None, kv=ReqKvInfo(),
        positional_embed_overrides=None,
    )


def test_match_propagates_host_hit_b0_path():
    # p=0 -> b=0 (pure-PIC extend). non-scatter req: res must carry the radix
    # prefix's host-hit signals so needs_host_load_back() fires.
    cache = UniCache(radix=_HostHitRadix(torch.empty(0, dtype=torch.int64)),
                     pic=_HostHitPic())
    req = _mk_req([(0, 128)])
    res = cache.match_prefix(MatchPrefixParams(key=None, req=req))
    assert res.host_hit_length == 64
    assert res.mamba_host_hit_length == 64
    assert res.last_host_node == "hn"


def test_match_propagates_host_hit_b_gt0_path():
    # R5: b is computed at the DEEP consensus depth = p(5) + host_hit(3) = 8, which
    # is a SEP boundary -> b=8 (synthetic seg0 spans the host tail). The b>0
    # MatchResult must still carry the radix host-hit signals so native admission
    # load-back fires (A4). pic_segments rebase to the DEEP b, not the device p.
    cache = UniCache(radix=_HostHitRadix(torch.arange(5), hb=999, host_hit=3),
                     pic=_HostHitPic())
    req = _mk_req([(0, 3), (3, 5), (5, 8), (8, 12)])
    res = cache.match_prefix(MatchPrefixParams(key=None, cow_mamba=True, req=req))
    assert req.pic_segments == [(0, 8), (8, 12)]  # b=8 (deep) fired (rebased)
    assert res.host_hit_length == 3
    assert res.mamba_host_hit_length == 3
    assert res.last_host_node == "hn"


def test_match_scatter_leg_does_not_propagate_host_hit():
    # scatter worker leg (pic_scatter_single_seg): b==0 returns bare PIC res,
    # NO host-hit propagation (no request-level radix linkage).
    cache = UniCache(radix=_HostHitRadix(torch.empty(0, dtype=torch.int64)),
                     pic=_HostHitPic())
    req = _mk_req([(0, 128)])
    req.pic_scatter_single_seg = True
    res = cache.match_prefix(MatchPrefixParams(key=None, req=req))
    assert res.host_hit_length == 0
    assert res.mamba_host_hit_length == 0


# --- Task A5: b at deep consensus, same-node mamba, never b=0 for a prefix -----
#
# R5 reorder: b is resolved at the FULL device+host consensus depth (best_match_node)
# at match time, so b and its COW mamba anchor to the SAME node (spec §5①). seg0's
# host-resident slots are patched device-resident in init_load_back after native
# load-back. The deprecated "consensus diverges / COW src empty -> b=0" fallback for
# an existing prefix is gone; genuine no-prefix (deep==0) -> b==0 pure-PIC stays.

from nebula.integrations.sglang.cache.prefix_keys import RADIX_PREFIX_SEG0_HASH  # noqa: E402


def test_b_never_zero_when_prefix_has_foldable_boundary():
    # behavioral: an existing device prefix (p=5) with a SEP boundary at 5 -> b>0
    # (synthetic seg0), NEVER pure-PIC. host_hit=0 => deep==p (device-only path).
    cache = UniCache(radix=_HostHitRadix(torch.arange(5), hb=999, host_hit=0),
                     pic=_HostHitPic())
    req = _mk_req([(0, 5), (5, 8), (8, 12)])
    res = cache.match_prefix(MatchPrefixParams(key=None, cow_mamba=True, req=req))
    assert req.pic_segments == [(0, 5), (5, 8), (8, 12)]  # b=5 fired
    seg0 = res.pic_segment_entries[0]
    assert seg0 is not None and seg0.seg_hash == RADIX_PREFIX_SEG0_HASH
    # device-only prefix is self-contained -> no admission load-back needed.
    assert getattr(req, "uni_needs_seg0_loadback") is False


def test_deep_b_and_mamba_same_node_no_pure_pic_bail():
    # host-demoted prefix: best_match_node (deep=p+host_hit=8) deeper than device
    # (p=5). b is computed at the DEEP depth (8), rebased there, and its COW mamba
    # comes from the SAME deep node (hb=999) — no pure-PIC bail.
    cache = UniCache(radix=_HostHitRadix(torch.arange(5), hb=999, host_hit=3),
                     pic=_HostHitPic())
    req = _mk_req([(0, 3), (3, 5), (5, 8), (8, 12)])
    res = cache.match_prefix(MatchPrefixParams(key=None, cow_mamba=True, req=req))
    assert req.pic_segments == [(0, 8), (8, 12)]  # deep b=8, not device p=5
    assert req.uni_radix_prefix_len == 8
    seg0 = res.pic_segment_entries[0]
    assert seg0 is not None and seg0.seg_hash == RADIX_PREFIX_SEG0_HASH
    assert seg0.mamba_state_slot == 999          # same-node COW mamba h(b)
    # KV tail [5,8) is host at match -> needs the admission load-back patch.
    assert req.uni_needs_seg0_loadback is True


def test_init_load_back_patches_seg0_slots():
    # Admission load-back splices loaded device slots into seg0 and refreshes
    # mamba; the returned native length advances the request prefix length.
    cache = UniCache(radix=_HostHitRadix(torch.arange(5), hb=999, host_hit=3),
                     pic=_HostHitPic())
    req = _mk_req([(0, 3), (3, 5), (5, 8), (8, 12)])
    res = cache.match_prefix(MatchPrefixParams(key=None, cow_mamba=True, req=req))
    # simulate schedule_batch consuming the MatchResult onto the req.
    req.prefix_len = res.device_prefix_len
    req.pic_segment_entries = {
        e.seg_hash: e for e in res.pic_segment_entries if e is not None
    }
    seg0 = req.pic_segment_entries[RADIX_PREFIX_SEG0_HASH]
    assert int(seg0.full_kv_slots.numel()) == 5           # device part only, pre-load

    new_indices, last_node = cache.init_load_back(SimpleNamespace(req=req))
    req.prefix_len += new_indices

    assert seg0.full_kv_slots.tolist() == [0, 1, 2, 3, 4, 5, 6, 7]  # patched to b=8
    assert seg0.mamba_state_slot == 999
    assert last_node == "bn"
    assert new_indices == 3                  # native admission advances prefix_len
    assert req.uni_needs_seg0_loadback is False
    assert cache.prefix_device_indices(req).tolist() == [0, 1, 2, 3, 4, 5, 6, 7]


def test_init_load_back_raises_on_partial_load():
    # Correctness backstop: a load-back that yields seg0 KV != b (device full /
    # host tail not fully loaded) must RAISE, never forward a short seg0 (silent
    # wrong output, §5① hazard). -O-safe (raise, not assert).
    cache = UniCache(radix=_HostHitRadix(torch.arange(5), hb=999, host_hit=3),
                     pic=_HostHitPic())
    req = _mk_req([(0, 3), (3, 5), (5, 8), (8, 12)])
    res = cache.match_prefix(MatchPrefixParams(key=None, cow_mamba=True, req=req))
    req.prefix_len = res.device_prefix_len
    req.pic_segment_entries = {
        e.seg_hash: e for e in res.pic_segment_entries if e is not None
    }
    # radix load-back returns too many slots -> got(5+7=12) != b(8).
    cache.radix.init_load_back = lambda params: (7, "bn")
    with pytest.raises(RuntimeError):
        cache.init_load_back(SimpleNamespace(req=req))


def test_segment_entry_host_fields_default_none():
    from nebula.integrations.sglang.cache.picache import SegmentEntry
    e = SegmentEntry(seg_hash=b"x", token_ids=None, full_kv_slots=None,
                     mamba_state_slot=0)
    assert e.host_value is None and e.mamba_host_value is None


# --- Task B3: PIC segment write-through (finish backup to host) ---------------
#
# write-through is a BACKUP: the segment stays DEVICE-RESIDENT, host is a copy
# (spec §4.1). controller.write self-pumps; native _resolve_pool_transfers_
# allocation backfills the MAMBA PoolTransfer host_indices in place, and the KV
# host indices are the write() return value. HAZARD: the write ack routes via
# the native tolerant pop -> foreign_ack_handler -> on_hicache_ack; B3 must NOT
# register it as kind=="write" (that would FREE the live device slot). Instead,
# kind=="wt_backup" protects the DMA source until its no-free ACK clears pending.






def _register_cacheable(pic):
    """Register one cacheable segment through the sole funnel (_insert_segment)."""
    return pic._insert_segment(
        seg_hash=b"seg0",
        token_ids=torch.tensor([1, 2, 3, 4]),
        full_kv_slots=torch.tensor([10, 11, 12, 13], dtype=torch.int64),
        mamba_state_slot=7,
    )


def test_host_write_through_backfills_entry_from_pooltransfer():
    from sglang.srt.mem_cache.hicache_storage import PoolName

    ctrl = _StubWriteController()
    pic = _mk_write_picache(ctrl)
    entry = _register_cacheable(pic)  # routes through _pic_host_write

    # KV host = write() return value; mamba host = backfilled MAMBA PoolTransfer.
    assert entry.host_value.tolist() == [1000, 1001, 1002, 1003]
    assert entry.mamba_host_value == 2000
    assert len(ctrl.calls) == 1
    dev_idx, node_id, extra = ctrl.calls[0]
    assert dev_idx.tolist() == [10, 11, 12, 13]        # KV device slots
    assert node_id == -1000                             # first PIC sentinel
    assert len(extra) == 1 and extra[0].name == PoolName.MAMBA
    assert extra[0].device_indices.tolist() == [7]     # [mamba_state_slot]


def test_write_through_ack_does_not_free_device_slot():
    # The pending backup protects the DMA source; its ACK only clears pending.
    ctrl = _StubWriteController()
    pic = _mk_write_picache(ctrl)
    entry = _register_cacheable(pic)
    before_kv, before_mamba = entry.full_kv_slots, entry.mamba_state_slot
    sentinel = ctrl.calls[0][1]  # -1000
    pending_entry, kind, pinned = pic._pic_pending[sentinel]
    assert pending_entry is entry and kind == "wt_backup" and pinned is None
    freed = []
    pic._free_device_slots = lambda slots: freed.append(slots)
    pic.on_hicache_ack(sentinel)
    assert freed == []
    assert entry.full_kv_slots is before_kv and entry.mamba_state_slot == before_mamba
    assert pic._pic_pending == {}


def test_host_write_gate_dormant_when_controller_none():
    # gate equivalence: no controller -> _pic_host_write is a no-op, host stays None.
    pic = _mk_write_picache(controller=None)
    entry = _register_cacheable(pic)
    assert entry.host_value is None and entry.mamba_host_value is None
    assert pic._pic_pending == {}


# --- write policy fidelity: PIC mirrors native hicache_write_policy -----------
#
# write_through (threshold 1): back up at registration (1st access).
# write_through_selective (2): back up on the first REUSE (2nd access).
# write_back: never on the access path -> deferred to demote.


def test_write_through_backs_up_at_registration():
    # threshold 1: registration alone (hit_count 1 >= 1) fires the host backup.
    pic = _mk_write_picache(_StubWriteController(write_policy="write_through"))
    entry = _register_cacheable(pic)
    assert entry.host_value is not None            # backed eagerly at insert
    assert entry.hit_count == 1


def test_write_through_selective_backs_up_on_first_reuse():
    # threshold 2: registration (hit 1) does NOT back up; the first match (hit 2) does.
    ctrl = _StubWriteController(write_policy="write_through_selective")
    pic = _mk_write_picache(ctrl)
    entry = _register_cacheable(pic)
    assert entry.host_value is None                # 1 < 2: not backed at registration
    assert len(ctrl.calls) == 0
    hit = pic._match_segment(b"seg0", torch.tensor([1, 2, 3, 4]))
    assert hit is entry
    assert entry.host_value is not None            # 2 >= 2: backed on first reuse
    assert len(ctrl.calls) == 1
    # a further reuse must not re-write (idempotent on host_value).
    pic._match_segment(b"seg0", torch.tensor([1, 2, 3, 4]))
    assert len(ctrl.calls) == 1


def test_write_back_never_backs_up_on_access_path():
    # write_back: neither registration nor reuse writes host — deferred to demote.
    ctrl = _StubWriteController(write_policy="write_back")
    pic = _mk_write_picache(ctrl)
    entry = _register_cacheable(pic)
    assert entry.host_value is None and len(ctrl.calls) == 0
    pic._match_segment(b"seg0", torch.tensor([1, 2, 3, 4]))   # reuse
    assert entry.host_value is None and len(ctrl.calls) == 0
    assert entry.hit_count == 2                     # access still counted


def test_selective_never_reused_demote_drops_no_backup():
    # native selective evicts a never-reused (un-backed) node via _evict_regular
    # (drop, no host copy). PIC mirror: _demote_or_drop with no host copy under a
    # non-write_back policy drops the entry instead of write-back.
    ctrl = _StubDemoteController(write_policy="write_through_selective")
    pic = _mk_demote_picache(ctrl)
    entry = _mk_device_entry()                       # host_value None (never reused)
    pic._store_entry(entry)

    nt, nm = pic._demote_or_drop(entry)

    assert (nt, nm) == (4, 1)                        # freed this round (dropped)
    assert entry.seg_hash not in pic._entries        # deleted, not kept host-only
    assert len(pic.token_to_kv_pool_allocator.freed) == 1
    assert ctrl.writes == []                         # NO host backup at eviction
    assert pic._host_lru == [] and pic._pic_pending == {}


# --- Task B4: PIC segment load-back (host-only hit -> device, enqueue-rebind) --
#
# A host-only hit (entry.full_kv_slots is None and host_value set) must be loaded
# back to device via the shared controller and enqueue-REBOUND immediately
# (spec §4.2.3): full_kv_slots / mamba_state_slot swap at submit time, the DMA
# lands later, forward waits per-layer via the pool. The MAMBA transfer gives BOTH
# host+device so the controller skips its own mamba alloc; the KV device is the
# load() return. The load ack registers kind="load" (B2 no-op). PIC NEVER
# self-calls start_loading (spec §5③).


class _StubMambaAllocator:
    def __init__(self):
        self.freed = []

    def alloc(self, n):
        return torch.tensor([900] * n, dtype=torch.int64)

    def free(self, slots):
        self.freed.append(slots)


class _StubLoadController:
    """Records load() + start_loading; mirrors the native two-sided contract.

    controller.load allocs the KV device from its full_attn_allocator (== the PIC
    token_to_kv_pool_allocator, spec §3) and returns it; the MAMBA PoolTransfer is
    given both host+device so the controller skips its own mamba alloc."""

    def __init__(self, kv_full=False):
        self.load_calls = []
        self.start_loading_called = False
        self.kv_full = kv_full

    def load(self, host_indices, priority=None, node_id=-1, extra_pools=None):
        self.load_calls.append((host_indices, node_id, list(extra_pools or [])))
        if self.kv_full:
            return None  # device KV pool full
        return torch.arange(500, 500 + len(host_indices), dtype=torch.int64)

    def start_loading(self):
        self.start_loading_called = True


def _mk_loadback_picache(controller):
    """Bare PICache exercising _pic_host_load_back, no GPU/pools."""
    pic = object.__new__(PICache)
    pic._early_loads = {}
    pic._entries = {}
    pic._pic_pending = {}
    pic._pic_sentinel = -1000
    pic._hicache_controller = controller
    pic.mamba_allocator = _StubMambaAllocator()
    pic.token_to_kv_pool_allocator = SimpleNamespace(device="cpu")
    return pic


def _mk_host_only_entry():
    """A host-only SegmentEntry: device-absent (full_kv_slots None), host copy live,
    mamba_host_value stored as an int (B1 contract)."""
    return SegmentEntry(
        seg_hash=b"ho", token_ids=torch.tensor([1, 2, 3]),
        full_kv_slots=None, mamba_state_slot=-1,
        host_value=torch.tensor([100, 101, 102], dtype=torch.int64),
        mamba_host_value=2000,
    )


def test_load_back_enqueue_rebind_immediate():
    from sglang.srt.mem_cache.hicache_storage import PoolName

    ctrl = _StubLoadController()
    pic = _mk_loadback_picache(ctrl)
    entry = _mk_host_only_entry()

    ok = pic._pic_host_load_back(entry)
    assert ok is True

    # enqueue-rebind is IMMEDIATE: KV = load() return, mamba = the new device slot.
    assert entry.full_kv_slots.tolist() == [500, 501, 502]
    assert entry.mamba_state_slot == 900
    # after rebind the host-only predicate is False (device-resident now).
    assert not (entry.full_kv_slots is None and entry.host_value is not None)

    # load ack registered as kind="load" under the first PIC sentinel.
    sentinel = -1000
    assert pic._pic_pending[sentinel] == (entry, "load", None)

    host_i, node_id, extra = ctrl.load_calls[0]
    assert node_id == -1000
    assert host_i.tolist() == [100, 101, 102]           # KV host indices
    assert len(extra) == 1 and extra[0].name == PoolName.MAMBA
    mt = extra[0]
    # int mamba_host_value re-wrapped as a length-1 int64 tensor (controller len()).
    assert mt.host_indices.numel() == 1
    assert mt.host_indices.tolist() == [2000]
    assert mt.host_indices.dtype == torch.int64
    assert mt.device_indices.tolist() == [900]          # new device mamba slot

    # PIC must NOT self-pump the load queue (spec §5③).
    assert ctrl.start_loading_called is False


def test_load_back_ack_is_noop():
    # the load ack (kind="load") must NOT free anything nor touch the rebound entry.
    ctrl = _StubLoadController()
    pic = _mk_loadback_picache(ctrl)
    entry = _mk_host_only_entry()
    pic._pic_host_load_back(entry)
    sentinel = -1000

    freed = []
    pic._free_device_slots = lambda slots: freed.append(slots)
    before_kv = entry.full_kv_slots
    before_mamba = entry.mamba_state_slot
    pic.on_hicache_ack(sentinel)   # load kind -> no-op
    assert freed == []
    assert entry.full_kv_slots is before_kv
    assert entry.mamba_state_slot == before_mamba
    assert sentinel not in pic._pic_pending


def test_load_back_gate_dormant_when_controller_none():
    # gate equivalence: no controller -> load-back is a no-op, entry stays host-only.
    pic = _mk_loadback_picache(controller=None)
    entry = _mk_host_only_entry()
    assert pic._pic_host_load_back(entry) is False
    assert entry.full_kv_slots is None       # not rebound
    assert pic._pic_pending == {}


def test_load_back_device_full_frees_mamba_no_rebind():
    # device KV pool full (load() -> None): free the reserved mamba slot, leave the
    # entry host-only (non-hit this round), never partially rebind.
    ctrl = _StubLoadController(kv_full=True)
    pic = _mk_loadback_picache(ctrl)
    entry = _mk_host_only_entry()
    assert pic._pic_host_load_back(entry) is False
    assert entry.full_kv_slots is None                    # not rebound
    assert entry.mamba_state_slot == -1                   # untouched
    assert pic._pic_pending == {}                         # no ack registered
    assert len(pic.mamba_allocator.freed) == 1            # reserved mamba freed
    assert pic.mamba_allocator.freed[0].tolist() == [900]


def test_load_back_mamba_full_keeps_host_entry_and_does_not_submit():
    ctrl = _StubLoadController()
    pic = _mk_loadback_picache(ctrl)
    pic.mamba_allocator.alloc = lambda _: None
    pic.mamba_allocator.available_size = lambda: 0
    pic.mamba_allocator.size = 0
    pic._uni_cache = SimpleNamespace(
        evict=Mock(return_value=SimpleNamespace(mamba_num_evicted=0))
    )
    entry = _mk_host_only_entry()
    host_value = entry.host_value
    assert pic._pic_host_load_back(entry) is False
    assert entry.full_kv_slots is None
    assert entry.mamba_state_slot == -1
    assert entry.host_value is host_value
    assert entry.mamba_host_value == 2000
    assert pic._pic_pending == {}
    assert pic._pic_sentinel == -1000
    assert ctrl.load_calls == []
    assert pic.mamba_allocator.freed == []
    pic._uni_cache.evict.assert_called_once()


# --- Task B5: device->host demote + PIC host-LRU ------------------------------
#
# UniCache.evict stays layer-aware: dormant (controller None) -> current
# free+delete (gate-off bit-identical); hierarchical -> each PIC "drop" becomes
# "demote first". write_through target (the default): host copy already backed at
# insert (B3) -> free DEVICE sync, entry survives host-only, joins host-LRU, no
# pending. write_back fallback (no host copy): controller.write + pin device until
# the synchronously drained write-ack finalizes it before reclaim returns. host full during a
# write_back: evict a host-LRU victim (evict_host + MambaPoolHost.free) first.


class _StubKvAllocator:
    def __init__(self):
        self.freed = []

    def free(self, slots):
        self.freed.append(slots)


class _StubDemoteController:
    """write_back write() + host-tier free primitives.

    write(): host-full one-shot (host_full flag) returns None until a host-LRU
    victim is evicted (evict_host clears it); otherwise backfills the MAMBA
    PoolTransfer host_indices in place and returns the KV host indices.
    evict_host()/MambaPoolHost.free() record host frees.
    """

    def __init__(self, host_full=False, write_policy="write_back"):
        self.writes = []
        self.ack_write_queue = []
        self.synchronized = []
        self.host_full = host_full
        self.write_policy = write_policy
        self.evict_host_calls = []
        # mem_pool_host.entry_map[PoolName.MAMBA].host_pool.free records mamba host.
        from sglang.srt.mem_cache.hicache_storage import PoolName

        self._mamba_free = []
        mamba_pool = SimpleNamespace(free=lambda idx: self._mamba_free.append(idx))
        self.mem_pool_host = SimpleNamespace(
            entry_map={PoolName.MAMBA: SimpleNamespace(host_pool=mamba_pool)}
        )

    def write(self, device_indices, priority=None, node_id=-1, extra_pools=None):
        self.writes.append((device_indices, node_id, list(extra_pools or [])))
        if self.host_full:
            return None
        for pt in extra_pools or []:
            pt.host_indices = torch.arange(
                3000, 3000 + len(pt.device_indices), dtype=torch.int64
            )
        self.ack_write_queue.append(SimpleNamespace(
            finish_event=SimpleNamespace(
                synchronize=lambda: self.synchronized.append(node_id)
            ),
            node_ids=[node_id],
        ))
        return torch.arange(4000, 4000 + len(device_indices), dtype=torch.int64)

    def evict_host(self, host_indices, backup_only=True):
        self.evict_host_calls.append((host_indices, backup_only))
        self.host_full = False  # freed room
        return len(host_indices)


def _mk_demote_picache(controller):
    from sglang.srt.mem_cache.evict_policy import LRUStrategy

    pic = object.__new__(PICache)
    pic._early_loads = {}
    pic._entries = {}
    pic._resident_full_tokens = pic._resident_mamba_slots = 0
    pic._locked_full_tokens = pic._locked_mamba_slots = 0
    pic._pic_pending = {}
    pic._pic_sentinel = -1000
    pic._host_lru = []
    pic._hicache_controller = controller
    pic.token_to_kv_pool_allocator = _StubKvAllocator()
    pic.mamba_allocator = _StubMambaAllocator()
    pic.eviction_strategy = LRUStrategy()
    pic._replica_evict_first = False
    pic.metrics_collector = None
    return pic


def _mk_device_entry(seg_hash=b"d", host_value=None, mamba_host_value=None):
    return SegmentEntry(
        seg_hash=seg_hash, token_ids=torch.tensor([1, 2, 3, 4]),
        full_kv_slots=torch.tensor([10, 11, 12, 13], dtype=torch.int64),
        mamba_state_slot=7, host_value=host_value, mamba_host_value=mamba_host_value,
    )


@pytest.mark.parametrize("kind", ["wt_backup", "load", "write"])
def test_pending_device_slots_are_not_admission_capacity(kind):
    pic = _mk_demote_picache(_StubDemoteController())
    pic._inflight_full_tokens, pic._inflight_mamba_slots = 7, 2
    entry = _mk_device_entry(host_value=torch.arange(4), mamba_host_value=20)
    pic._store_entry(entry)
    sentinel = pic._next_sentinel()
    pinned = (entry.full_kv_slots, entry.mamba_state_slot) if kind == "write" else None
    pic._pic_pending[sentinel] = (entry, kind, pinned)
    params = EvictParams(num_tokens=4, mamba_num=1)

    assert pic.evictable_size() == pic.full_evictable_size() == 0
    assert pic.mamba_evictable_size() == 0
    assert pic.protected_size() == pic.total_size() == 4
    assert pic.full_evictable_size() + pic.full_protected_size() == 4 + 7
    assert pic.mamba_evictable_size() + pic.mamba_protected_size() == 1 + 2
    acquire_segment_lock(pic, entry)
    assert pic.protected_size() == 4  # Request and DMA pins own the same slots.
    assert pic.mamba_protected_size() == 1 + 2
    release_segment_lock(pic, entry)
    assert pic.peek_oldest_evictable(params) is None
    result = pic.evict(params)
    assert (result.num_tokens_evicted, result.mamba_num_evicted) == (0, 0)
    assert pic.token_to_kv_pool_allocator.freed == pic.mamba_allocator.freed == []

    pic.on_hicache_ack(sentinel)
    if kind == "write":
        assert entry.full_kv_slots is None and entry.mamba_state_slot is None
        assert pic.evictable_size() == pic.mamba_evictable_size() == 0
        assert pic.peek_oldest_evictable(params) is None
        assert pic.total_size() == pic.protected_size() == 0
        assert pic.full_protected_size() == 7 and pic.mamba_protected_size() == 2
    else:
        assert pic.evictable_size() == pic.full_evictable_size() == 4
        assert pic.mamba_evictable_size() == 1
        assert pic.peek_oldest_evictable(params) == entry.last_access_time
        assert pic.evictable_size() + pic.protected_size() == pic.total_size() == 4
        assert pic.full_evictable_size() + pic.full_protected_size() == 4 + 7
        assert pic.mamba_evictable_size() + pic.mamba_protected_size() == 1 + 2
        result = pic.evict(params)
        assert (result.num_tokens_evicted, result.mamba_num_evicted) == (4, 1)
    assert len(pic.token_to_kv_pool_allocator.freed) == len(pic.mamba_allocator.freed) == 1


def test_demote_write_through_sync_frees_backed_copy():
    pic = _mk_demote_picache(_StubDemoteController())
    entry = _mk_device_entry(host_value=torch.tensor([1000, 1001, 1002, 1003]),
                             mamba_host_value=2000)
    pic._store_entry(entry)
    freed = []
    pic._free_device_slots = lambda pinned: freed.append(pinned)

    nt, nm = pic._demote_or_drop(entry)

    assert (nt, nm) == (4, 1)                       # counts toward device budget
    assert len(freed) == 1                          # device freed once, sync
    assert entry.full_kv_slots is None and entry.mamba_state_slot is None
    assert entry.host_value is not None             # host copy kept
    assert entry.seg_hash in pic._entries           # survives on host
    assert any(x is entry for x in pic._host_lru)   # joined host-LRU
    assert pic._pic_pending == {}                   # sync -> no async pending


def test_demote_write_back_sync_frees_before_return():
    ctrl = _StubDemoteController()
    pic = _mk_demote_picache(ctrl)
    for allocator in (pic.token_to_kv_pool_allocator, pic.mamba_allocator):
        def free_after_sync(slots, free=allocator.free):
            assert ctrl.synchronized == [-1000]  # DMA must finish before either free
            free(slots)

        allocator.free = free_after_sync
    entry = _mk_device_entry()                       # host_value None -> write_back
    pic._store_entry(entry)
    dev_kv_before = entry.full_kv_slots

    nt, nm = pic._demote_or_drop(entry)

    assert (nt, nm) == (4, 1)                        # freed before reclaim returns
    assert len(ctrl.writes) == 1                     # controller.write issued
    sentinel = ctrl.writes[0][1]
    assert sentinel == -1000
    assert entry.host_value.tolist() == [4000, 4001, 4002, 4003]
    assert entry.mamba_host_value == 3000
    assert ctrl.synchronized == [sentinel]
    assert len(pic.token_to_kv_pool_allocator.freed) == 1
    assert pic.token_to_kv_pool_allocator.freed[0] is dev_kv_before
    assert len(pic.mamba_allocator.freed) == 1
    assert pic.mamba_allocator.freed[0].tolist() == [7]
    assert entry.full_kv_slots is None and entry.mamba_state_slot is None
    assert pic._entries[entry.seg_hash] is entry
    assert any(x is entry for x in pic._host_lru)
    assert pic._pic_pending == {}
    # Only the synchronized write still awaiting its queued delivery may repeat.
    assert len(ctrl.ack_write_queue) == 1
    assert pic._pic_synced_write_acks == {sentinel}
    with pytest.raises(KeyError, match="-99999"):
        pic.on_hicache_ack(-99999)
    pic.on_hicache_ack(sentinel)
    assert not pic._pic_synced_write_acks
    with pytest.raises(KeyError, match=str(sentinel)):
        pic.on_hicache_ack(sentinel)
    assert len(pic.token_to_kv_pool_allocator.freed) == 1
    assert len(pic.mamba_allocator.freed) == 1


def test_write_back_ack_relocked_does_not_free_device():
    # HAZARD guard: an entry demoted via write_back stays DEVICE-resident (full_kv
    # set) until its write-ack. If a new request matches it as a device hit and
    # inc_lock_ref's it (lock_ref>0) before the ack lands, the ack must NOT free
    # the device slots (an active forward owns them -> corruption) and must NOT
    # finalize to host-only. Host copy persists for a future demote.
    ctrl = _StubDemoteController()
    pic = _mk_demote_picache(ctrl)
    entry = _mk_device_entry()                       # host_value None -> write_back
    pic._store_entry(entry)
    dev_kv_before = entry.full_kv_slots
    assert pic._demote_write_back(entry) is True  # isolate the pre-ACK window
    sentinel = ctrl.writes[0][1]
    pending_entry, kind, pinned = pic._pic_pending[sentinel]
    assert pending_entry is entry and kind == "write"
    assert pinned[0] is dev_kv_before and pinned[1] == 7
    assert entry.full_kv_slots is dev_kv_before
    assert pic.token_to_kv_pool_allocator.freed == pic.mamba_allocator.freed == []

    # re-lock via the real path: match returns the entry, schedule inc_lock_ref's it.
    node = SimpleNamespace(pic_segment_entries={entry.seg_hash: entry}, pic_entry_locks={})
    pic.inc_lock_ref(node)
    assert entry.lock_ref == 1

    freed = []
    pic._free_device_slots = lambda p: freed.append(p)
    pic.on_hicache_ack(sentinel)

    assert freed == []                               # device NOT freed while live
    assert entry.full_kv_slots is dev_kv_before      # still device-resident
    assert entry.host_value is not None              # host copy kept for later demote
    assert not any(x is entry for x in pic._host_lru)  # NOT host-only
    assert sentinel not in pic._pic_pending          # sentinel dropped

    # companion: once the request finishes (lock_ref==0), the next demote is the
    # write_through-sync path (host copy exists) -> device freed, host-only, joins LRU.
    pic.dec_lock_ref(node)
    assert entry.lock_ref == 0
    nt, nm = pic._demote_or_drop(entry)
    assert (nt, nm) == (4, 1)
    assert len(freed) == 1                            # device freed exactly now
    assert entry.full_kv_slots is None and entry.mamba_state_slot is None
    assert any(x is entry for x in pic._host_lru)


def test_host_lru_members_never_device_resident():
    pic = _mk_demote_picache(_StubDemoteController())
    entry = _mk_device_entry(host_value=torch.tensor([1000, 1001, 1002, 1003]),
                             mamba_host_value=2000)
    pic._store_entry(entry)
    pic._free_device_slots = lambda pinned: None
    pic._demote_or_drop(entry)
    assert pic._host_only(entry) is True
    assert any(x is entry for x in pic._host_lru)

    # simulate a B4 load-back rebind: device-resident again -> NOT a host member.
    pic._set_device_slots(entry, torch.tensor([20, 21, 22, 23], dtype=torch.int64), 9)
    assert pic._host_only(entry) is False
    # a rebound entry is skipped by host-victim selection (lazily cleaned).
    assert pic._host_lru_pop_victim() is None


def test_host_full_drops_lru_victim():

    ctrl = _StubDemoteController(host_full=True)
    pic = _mk_demote_picache(ctrl)
    # a host-only victim already in the host-LRU (device-absent, host copy live).
    victim = SegmentEntry(
        seg_hash=b"victim", token_ids=torch.tensor([9, 9]),
        full_kv_slots=None, mamba_state_slot=None,
        host_value=torch.tensor([5000, 5001], dtype=torch.int64),
        mamba_host_value=6000,
    )
    pic._store_entry(victim)
    pic._host_lru.append(victim)

    # a fresh device entry demoting write_back -> first write() host-full -> evict
    # the victim (evict_host + MambaPoolHost.free), then the retried write lands.
    entry = _mk_device_entry()
    pic._store_entry(entry)
    ok = pic._demote_write_back(entry)

    assert ok is True
    assert len(ctrl.evict_host_calls) == 1
    assert ctrl.evict_host_calls[0][0].tolist() == [5000, 5001]  # victim KV host
    assert len(ctrl._mamba_free) == 1
    assert ctrl._mamba_free[0].tolist() == [6000]               # victim mamba host
    assert victim.host_value is None and victim.mamba_host_value is None
    assert victim.seg_hash not in pic._entries                  # host-only -> deleted
    assert len(ctrl.writes) == 2                                # host-full + retry


def test_evict_gate_off_unchanged():
    # controller None -> demote path is dormant: free device + delete, no host.
    from sglang.srt.mem_cache.base_prefix_cache import EvictParams

    pic = _mk_demote_picache(controller=None)
    e1 = _mk_device_entry(seg_hash=b"a")
    e2 = _mk_device_entry(seg_hash=b"b")
    pic._store_entry(e1)
    pic._store_entry(e2)

    res = pic.evict(EvictParams(num_tokens=4, mamba_num=0))

    assert res.num_tokens_evicted >= 4
    # exactly the freed-device + delete behavior, no host tier touched.
    assert len(pic.token_to_kv_pool_allocator.freed) >= 1
    assert len(pic._entries) < 2                    # at least one deleted
    assert pic._host_lru == []                      # no host demote off-path
    assert pic._pic_pending == {}


def test_load_back_evict_target_is_unicache(monkeypatch):
    # Load-back can reclaim Mamba slots from radix through the shared cache.
    import nebula.integrations.sglang.cache.allocation as pa

    seen = []
    monkeypatch.setattr(pa, "_alloc_one_mamba",
                        lambda pool, tree_cache, **_: seen.append(tree_cache) or 900)

    ctrl = _StubLoadController()
    pic = _mk_loadback_picache(ctrl)
    marker = object()
    pic._uni_cache = marker            # what UniCache.__init__ sets
    pic._pic_host_load_back(_mk_host_only_entry())
    assert seen == [marker]            # evict target is the UniCache, not `pic`


def test_unicache_wires_uni_cache_ref_on_pic():
    # UniCache.__init__ sets pic._uni_cache = self so load-back evicts the full cache.
    cache = UniCache(radix=_HostHitRadix(torch.empty(0, dtype=torch.int64)),
                     pic=_HostHitPic())
    assert cache.pic._uni_cache is cache


def test_reset_clears_host_lru_and_pending():
    # Finding 1: flush wholesale-clears the host pool; a retained host-LRU member
    # or pinned write-back would later free reindexed (live) slots. reset() must
    # drop both.
    pic = _mk_demote_picache(_StubDemoteController())
    pic._inflight_full_tokens = 5
    pic._inflight_mamba_slots = 2
    pic._pic_residency_deltas = {}
    pic._free_device_slots = lambda pinned: None
    backed = _mk_device_entry(seg_hash=b"backed",
                              host_value=torch.tensor([1000, 1001, 1002, 1003]),
                              mamba_host_value=2000)
    pic._store_entry(backed)
    pic._demote_or_drop(backed)                 # -> host-only, joins host-LRU
    unbacked = _mk_device_entry(seg_hash=b"unbacked")
    pic._store_entry(unbacked)
    pic._demote_write_back(unbacked)            # -> pinned write-back in _pic_pending
    assert pic._host_lru and pic._pic_pending

    pic.reset()
    assert pic._host_lru == [] and pic._pic_pending == {}


def test_demote_write_back_host_full_no_victim_returns_false():
    # host full AND nothing evictable -> _demote_write_back returns False, device
    # stays resident, no pending recorded (no leak, no partial state).
    ctrl = _StubDemoteController(host_full=True)   # write() -> None persistently
    pic = _mk_demote_picache(ctrl)                 # empty host-LRU -> no victim
    entry = _mk_device_entry()
    pic._store_entry(entry)
    dev_before = entry.full_kv_slots

    assert pic._demote_write_back(entry) is False
    assert entry.full_kv_slots is dev_before       # device NOT freed
    assert entry.host_value is None                # not backed
    assert pic._pic_pending == {}                  # no pending
    assert ctrl.evict_host_calls == []             # no victim to evict
    assert len(ctrl.writes) == 1                   # one failed write, no retry


def test_rebind_then_redemote_evict_no_double_free():
    # load-back rebinds a host-only entry, then it is demoted again: device freed
    # once PER cycle, host copy kept, no double-free, no duplicate host-LRU member.
    pic = _mk_demote_picache(_StubDemoteController())
    entry = _mk_device_entry(host_value=torch.tensor([1000, 1001, 1002, 1003]),
                             mamba_host_value=2000)
    pic._store_entry(entry)
    freed = []
    pic._free_device_slots = lambda pinned: freed.append(pinned)

    pic._demote_or_drop(entry)                      # cycle 1: write_through demote
    assert len(freed) == 1 and pic._host_only(entry)

    pic._set_device_slots(entry, torch.tensor([20, 21, 22, 23], dtype=torch.int64), 9)  # rebind
    assert not pic._host_only(entry)

    pic._demote_or_drop(entry)                      # cycle 2: re-demote
    assert len(freed) == 2 and pic._host_only(entry)
    # the stale cycle-1 ref must not duplicate the entry in host-LRU.
    assert sum(1 for x in pic._host_lru if x is entry) == 1


# --- Write-pump convergence: flush param + batched merge + per-step pump -------
#
# PIC host-backup writes are enqueued on the finish path (flush=False: host alloc
# + queue append, returns host_indices) and flushed in ONE batched start_writing()
# by the per-step pump (UniCache.check_hicache_events -> pic_drain_writes), so the
# 1188 inline device_indices.cpu() syncs leave the per-request finish path.


def test_controller_write_flush_false_enqueues_without_flush():
    # Task 1 (native, additive): flush=False enqueues (host alloc + queue append),
    # returns non-None host_indices, and does NOT call start_writing. Default
    # flush=True self-pumps -> radix write-through byte-identical. Tests the REAL
    # HiCacheController.write via a fake self (no CUDA/pools).
    from sglang.srt.managers.cache_controller import HiCacheController

    flushed = []
    fake = SimpleNamespace(
        mem_pool_host=SimpleNamespace(alloc=lambda n: torch.arange(n)),
        write_queue=[],
        start_writing=lambda: flushed.append(1),
    )
    host = HiCacheController.write(fake, torch.tensor([1, 2, 3]), flush=False)
    assert host is not None and int(host.numel()) == 3   # host_indices returned now
    assert len(fake.write_queue) == 1                    # op left on the queue
    assert flushed == []                                 # start_writing NOT invoked
    # default flush=True keeps the radix path self-pumping.
    HiCacheController.write(fake, torch.tensor([4, 5]))
    assert flushed == [1]


def test_merge_ops_mixes_radix_and_pic_pool_transfers():
    # Task 2 correctness gate: the shared write_queue holds radix ops (no
    # pool_transfers) AND PIC ops (mamba PoolTransfer). merge_ops must cat KV
    # indices across BOTH, preserve every node_id (radix id + PIC sentinel for ack
    # routing), and build ONE merged MAMBA transfer from the PIC op only.
    from sglang.srt.mem_cache.hicache_storage import PoolName, PoolTransfer
    from sglang.srt.mem_cache.hybrid_cache.hybrid_cache_controller import (
        CacheOperation,
    )

    radix_op = CacheOperation(
        host_indices=torch.tensor([10, 11]),
        device_indices=torch.tensor([0, 1]),
        node_id=7,
    )  # radix write-through: no pool_transfers
    mamba_pt = PoolTransfer(
        name=PoolName.MAMBA,
        host_indices=torch.tensor([200]),
        device_indices=torch.tensor([5]),
    )
    pic_op = CacheOperation(
        host_indices=torch.tensor([12]),
        device_indices=torch.tensor([2]),
        node_id=-1000,
        pool_transfers=[mamba_pt],
    )
    merged = CacheOperation.merge_ops([radix_op, pic_op])

    # KV host/device indices concatenated across both ops, order preserved.
    assert merged.host_indices.tolist() == [10, 11, 12]
    assert merged.device_indices.tolist() == [0, 1, 2]
    # both node_ids survive -> writing_check routes radix id natively, PIC sentinel
    # via foreign_ack_handler -> on_hicache_ack.
    assert merged.node_ids == [7, -1000]
    # exactly one MAMBA transfer, from the PIC op (radix contributed none).
    assert merged.pool_transfers is not None and len(merged.pool_transfers) == 1
    mt = merged.pool_transfers[0]
    assert mt.name == PoolName.MAMBA
    assert mt.host_indices.tolist() == [200]
    assert mt.device_indices.tolist() == [5]


def test_pic_writes_defer_then_drain_in_one_batch():
    # Task 3: two _pic_host_write enqueue (flush=False) WITHOUT flushing; host
    # indices are set synchronously (enqueue return); one pic_drain_writes issues a
    # SINGLE batched start_writing draining both.
    ctrl = _StubWriteController(write_policy="write_through")
    pic = _mk_write_picache(ctrl)

    e1 = pic._insert_segment(
        seg_hash=b"s1", token_ids=torch.tensor([1, 2, 3, 4]),
        full_kv_slots=torch.tensor([10, 11, 12, 13], dtype=torch.int64),
        mamba_state_slot=7,
    )
    e2 = pic._insert_segment(
        seg_hash=b"s2", token_ids=torch.tensor([5, 6, 7, 8]),
        full_kv_slots=torch.tensor([20, 21, 22, 23], dtype=torch.int64),
        mamba_state_slot=9,
    )
    # both enqueued (flush=False) -> NO inline flush on the finish path.
    assert ctrl.start_writing_calls == 0
    assert len(ctrl.write_queue) == 2
    # host indices set synchronously despite deferral (enqueue returns them).
    assert e1.host_value is not None and e1.mamba_host_value is not None
    assert e2.host_value is not None and e2.mamba_host_value is not None

    pic.pic_drain_writes()                       # per-step pump: ONE batched flush
    assert ctrl.start_writing_calls == 1
    assert ctrl.write_queue == []


def test_pic_drain_writes_dormant_when_controller_none():
    # gate equivalence: no controller -> pic_drain_writes is a no-op (bit-identical
    # hierarchical-OFF path).
    pic = _mk_write_picache(controller=None)
    pic.pic_drain_writes()   # must not raise


@pytest.mark.parametrize("duplicate,initial_lock", [(False, 0), (True, 0), (True, 2)])
@pytest.mark.parametrize("outcome", ["loaded", "kv_full", "no_evictable", "exception"])
def test_match_lifetime_during_host_load(monkeypatch, duplicate, initial_lock, outcome):
    from sglang.srt.mem_cache.allocator.mamba import MambaSlotAllocator
    from nebula.integrations.sglang.cache import picache as pic_module
    from nebula.algorithms.hypic import HYPICSetting
    from nebula.algorithms.registry import get_algorithm

    ctrl = _StubLoadController(kv_full=outcome == "kv_full")
    ctrl.write_policy = "write_through_selective"
    pic = _mk_demote_picache(ctrl)
    pic.disable = False
    pic.algorithm = get_algorithm("hypic", HYPICSetting(position_correction=False, recompute_tokens=0))
    pic.mamba_pool = object()
    pic.dummy_token_ids = ()
    pic._backed_evict_first = True
    pic.mamba_allocator = MambaSlotAllocator(2, "cpu")
    slots = pic.mamba_allocator.alloc(2)
    a = _mk_device_entry(host_value=torch.arange(4), mamba_host_value=20)
    pic._set_device_slots(a, a.full_kv_slots, int(slots[0]))
    acquire_segment_lock(pic, a, initial_lock)
    b = _mk_host_only_entry()
    b.token_ids = torch.tensor([5, 6, 7, 8])
    c = _mk_device_entry()
    c.token_ids = torch.tensor([9, 10, 11, 12])
    pic._set_device_slots(c, c.full_kv_slots, int(slots[1]))
    if outcome == "no_evictable":
        acquire_segment_lock(pic, c)
    for entry in (a, b, c):
        key_req = SimpleNamespace(
            origin_input_ids=entry.token_ids, pic_segments=[(0, len(entry.token_ids))],
            pic_segment_cacheable=[True], pic_segment_roles=["chunk"],
        )
        entry.seg_hash = pic.segment_key(key_req, key_req.pic_segments[0])
        pic._store_entry(entry)
    tokens = a.token_ids.tolist() * (2 if duplicate else 1) + b.token_ids.tolist() + [99]
    end = len(tokens) - 1
    req = SimpleNamespace(kv=ReqKvInfo(), origin_input_ids=tokens,
                          pic_segments=[(s, s + 4) for s in range(0, end, 4)] + [(end, end + 1)],
                          pic_segment_cacheable=[True] * (end // 4) + [False],
                          pic_segment_roles=["chunk"] * (end // 4) + ["query"])
    monkeypatch.setattr(pic_module, "get_server_args", lambda: SimpleNamespace(pic_segment_min_tokens=-1))
    load = ctrl.load

    def checked_load(*args, **kwargs):
        if outcome != "loaded":
            assert a.lock_ref == initial_lock + (2 if duplicate else 1)
            assert b.lock_ref == 1  # host entry is pinned before allocation/load
        if outcome == "exception":
            raise ValueError("load failed")
        return load(*args, **kwargs)

    ctrl.load = checked_load
    params = MatchPrefixParams(key=None, req=req)
    try:
        if outcome == "exception":
            with pytest.raises(ValueError, match="load failed"):
                pic.match_prefix(params)
        else:
            result = pic.match_prefix(params)
            req.prefix_len = result.device_prefix_len
            expected = a.full_kv_slots.tolist() * (2 if duplicate else 1)
            if outcome == "loaded":
                expected += b.full_kv_slots.tolist()
                assert pic.mamba_allocator.available_size() == 0
            else:
                assert b.full_kv_slots is None
                assert result.pic_segment_entries[-2] is None
                assert pic.mamba_allocator.available_size() == (0 if outcome == "no_evictable" else 1)
            assert pic.prefix_device_indices(req).tolist() == expected
            if outcome == "no_evictable":
                assert c.seg_hash in pic._entries  # pinned state was not evicted
                assert ctrl.load_calls == []
                assert pic._pic_pending == {}
            else:
                assert c.seg_hash not in pic._entries
    finally:
        assert a.lock_ref == initial_lock and b.lock_ref == 0
        assert c.lock_ref == (1 if outcome == "no_evictable" else 0)


@pytest.mark.parametrize("initial_lock", [0, 2])
@pytest.mark.parametrize("fold_prefix", [False, True])
@pytest.mark.parametrize("fail", [False, True])
@pytest.mark.parametrize("host_mamba", [False, True])
def test_uni_match_lifetime_native_radix_locks(monkeypatch, fold_prefix, fail, host_mamba, initial_lock):
    from sglang.srt.mem_cache.base_prefix_cache import EvictParams
    from sglang.srt.mem_cache.radix_cache import RadixKey
    from sglang.srt.mem_cache.unified_cache.components import ComponentType
    from .test_write_through_lru import radix_cache

    full, mamba = ComponentType.FULL, ComponentType.MAMBA
    radix = radix_cache(SimpleNamespace(write_policy="write_through"))
    core = radix.tree_core
    root = radix.root_node
    dn, bn, deeper = [core._new_node() for _ in range(3)]
    for node, parent, key in [(dn, root, [0, 1]), (bn, dn, [2, 3, 4]), (deeper, bn, [5])]:
        node.parent, node.key = parent, RadixKey(key)
        parent.children[node.key.child_key(1)] = node
    dn.component_data[full].value = torch.arange(2)
    bn.component_data[full].host_value = torch.arange(3)
    if host_mamba:
        bn.component_data[mamba].host_value = torch.tensor([77])
        core.host_lru_lists[mamba].insert_mru(bn)
    core.component_evictable_size_[full] = 2
    for node in (dn, bn, deeper):
        core._update_evictable_leaf_sets(node)
    for _ in range(initial_lock):
        radix.inc_lock_ref(bn.id)
        radix.inc_host_lock_ref(bn.id)
    radix.path_device_indices = lambda _node: torch.arange(2)

    def match(params):
        if params.cow_mamba:
            params.req.kv.mamba_cow_src_index = torch.tensor([77])
        best = deeper if fold_prefix and not params.cow_mamba else bn
        return MatchResult(2, dn.id, bn.id, best.id,
                           host_hit_length=4 if best is deeper else 3,
                           mamba_host_hit_length=3 if host_mamba else 0)

    radix.match_prefix = match
    pic = _HostHitPic()
    comp = UniCache(radix=radix, pic=pic)
    req = _mk_req([(0, 5), (5, 8), (8, 12)] if fold_prefix else [(0, 8), (8, 12)])
    expected_segments = list(req.pic_segments)
    pic_match = pic.match_prefix

    def delegate(params):
        # Borrowed native device/host values must resist delegated reclamation.
        assert dn.component_data[full].lock_ref == initial_lock + 1
        assert bn.component_data[full].host_lock_ref == initial_lock + 1
        assert bn.component_data[mamba].host_lock_ref == initial_lock + 1
        assert deeper.component_data[full].host_lock_ref == 0
        assert radix.evict_local(EvictParams(num_tokens=2)).num_tokens_evicted == 0
        assert radix.evict_host_budget(EvictParams(num_tokens=3)).num_tokens_evicted == 0
        assert dn.component_data[full].value.tolist() == [0, 1]
        assert bn.component_data[full].host_value.tolist() == [0, 1, 2]
        if fail:
            raise ValueError("PIC delegate failed")
        return pic_match(params)

    pic.match_prefix = delegate
    try:
        if fail:
            with pytest.raises(ValueError, match="PIC delegate failed"):
                comp.match_prefix(MatchPrefixParams(key=None, req=req))
        else:
            result = comp.match_prefix(MatchPrefixParams(key=None, req=req))
            assert result.last_device_node == dn.id and result.best_match_node == bn.id
    finally:
        assert req.pic_segments == expected_segments
        assert dn.component_data[full].lock_ref == initial_lock
        assert bn.component_data[full].host_lock_ref == initial_lock
        assert bn.component_data[mamba].host_lock_ref == initial_lock
