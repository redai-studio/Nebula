from types import SimpleNamespace
import pytest

import torch

from sglang.srt.mem_cache.base_prefix_cache import (
    BasePrefixCache,
    EvictParams,
    MatchPrefixParams,
)
from nebula.integrations.sglang.cache.uni_cache import UniCache


class _Req(SimpleNamespace):
    def __init__(self, **kwargs):
        kv = kwargs.pop("kv", SimpleNamespace())
        for name in ("cache_protected_len", "mamba_cow_src_index", "mamba_pool_idx", "mamba_last_track_seqlen", "mamba_ping_pong_track_buffer"):
            if name in kwargs:
                setattr(kv, name, kwargs.pop(name))
        super().__init__(kv=kv, **kwargs)

    def owned_kv_len(self):
        return len(getattr(self, "origin_input_ids", []))


class _RecordingCache(BasePrefixCache):
    def checkpoint(self, req, *, up_to, **kwargs):
        self.calls.append("finish")

    def release_req_segment_locks(self, req):
        self.dec_lock_ref(req)
        req._pic_locks_released = True

    """Minimal BasePrefixCache double that records delegated calls."""

    def __init__(self, tag):
        self.tag = tag
        self.calls = []
        self.lock_nodes = []  # records the arg passed to inc/dec_lock_ref
        self.req_to_token_pool = SimpleNamespace(
            mamba_allocator=object(), free=lambda req: setattr(req.kv, "req_pool_idx", None),
        )
        self.token_to_kv_pool_allocator = SimpleNamespace(device="cpu", page_size=1)
        self.page_size = 1
        self.disable = False
        self._evictable = 3 if tag == "pic" else 5
        self._active_kv_reqs = {}
        self.algorithm = SimpleNamespace(requires_global_scoring_prefix=False)

    def reset(self):
        self.calls.append("reset")

    def match_prefix(self, params):
        self.calls.append("match")
        from sglang.srt.mem_cache.base_prefix_cache import MatchResult

        return MatchResult(
            0,
            None,
            None,
            None,
            pic_segment_entries=None,
        )

    def free_kv_row(self, kv, ranges):
        self.calls.append("free")

    def on_release(self, req, *, checkpointed):
        self.calls.append("release")

    def cache_unfinished_req(self, req, **kw):
        self.calls.append("unfinished")

    def _settle_radix_adopt(self, req):
        self.calls.append("settle")

    def evict_local(self, params):
        return self.evict(params)

    def evict_host_budget(self, params):
        return self.evict_host(params)

    def evict(self, params):
        from sglang.srt.mem_cache.base_prefix_cache import EvictResult

        self.calls.append("evict")
        return EvictResult()

    def inc_lock_ref(self, node):
        from sglang.srt.mem_cache.base_prefix_cache import IncLockRefResult

        self.calls.append("inc")
        self.lock_nodes.append(node)
        return IncLockRefResult()

    def dec_lock_ref(self, node, params=None):
        from sglang.srt.mem_cache.base_prefix_cache import DecLockRefResult

        self.calls.append("dec")
        self.lock_nodes.append(node)
        return DecLockRefResult()

    def evictable_size(self):
        return self._evictable

    def protected_size(self):
        return self._evictable

    def full_evictable_size(self):
        return self._evictable

    def full_protected_size(self):
        return self._evictable

    def mamba_evictable_size(self):
        return self._evictable

    def mamba_protected_size(self):
        return self._evictable

    def total_size(self):
        return self._evictable

    def pretty_print(self):
        self.calls.append("pretty")

    def supports_mamba(self):
        return True


def test_skeleton_delegates_match_and_writeback_to_pic():
    radix, pic = _RecordingCache("radix"), _RecordingCache("pic")
    comp = UniCache(radix=radix, pic=pic)
    assert isinstance(comp, BasePrefixCache)
    assert comp.supports_mamba() is True  # uni is hybrid-capable
    req = _Req(pic_segments=None)
    comp.match_prefix(MatchPrefixParams(key=None, req=req))
    comp.cache_unfinished_req(req)
    # M1: match + unfinished go to PIC only; radix idle.
    assert pic.calls == ["match", "unfinished"]
    assert radix.calls == []


def test_skeleton_trait_attrs_present():
    radix, pic = _RecordingCache("radix"), _RecordingCache("pic")
    comp = UniCache(radix=radix, pic=pic)
    assert comp.req_to_token_pool is pic.req_to_token_pool
    assert comp.token_to_kv_pool_allocator is pic.token_to_kv_pool_allocator
    assert comp.page_size == 1 and comp.disable is False


def test_noretrack_mamba_component_nulls_branching():
    from nebula.integrations.sglang.cache.radix import UniCacheMambaComponent
    from sglang.srt.mem_cache.base_prefix_cache import MatchResult, MatchPrefixParams

    # Fake super().finalize by monkeypatching the base to return a known branching.
    inst = UniCacheMambaComponent.__new__(UniCacheMambaComponent)
    base_result = MatchResult(None, None, None, None, mamba_branching_seqlen=64)
    req = _Req()

    import sglang.srt.mem_cache.unified_cache.components.mamba as mc
    orig = mc.MambaComponent.finalize_match_result_in_tree_core
    mc.MambaComponent.finalize_match_result_in_tree_core = (
        lambda self, r, p, v, b: base_result
    )
    try:
        out = inst.finalize_match_result_in_tree_core(
            MatchResult(None, None, None, None),
            MatchPrefixParams(key=None, req=req), [], 0,
        )
    finally:
        mc.MambaComponent.finalize_match_result_in_tree_core = orig

    assert out.mamba_branching_seqlen is None       # retrack disabled for scheduler


# --- Task 3: uni match merge ---

from sglang.srt.mem_cache.base_prefix_cache import MatchResult
from nebula.integrations.sglang.cache.uni_cache import _prefix_boundary
from nebula.integrations.sglang.cache.picache import SegmentEntry


def test_prefix_boundary_p_on_sep_returns_p():
    # p (all-component consensus match == the mamba node) is a SEP boundary
    # -> b = p (segments stay whole).
    assert _prefix_boundary(384, {0, 128, 384, 400}) == 384


def test_prefix_boundary_not_on_sep_snaps_to_deepest_below():
    # R5 (§5①): the deep consensus depth is not a SEP boundary -> snap DOWN to the
    # deepest boundary below it (128), never the deprecated b=0. Segments stay whole
    # (b=128 is a boundary) and b>0 for an existing prefix is preserved.
    assert _prefix_boundary(384, {0, 128, 400}) == 128


def test_prefix_boundary_no_match():
    assert _prefix_boundary(0, {0, 64}) == 0


class _FakeRadix(BasePrefixCache):
    def checkpoint(self, req, *, up_to, **kwargs):
        pass

    def path_device_indices(self, node):
        return self.slots

    """Returns a fixed real-pos prefix of length `p` and stashes mamba node.

    Records the cow_mamba flag of every match_prefix call in `cow_flags` so the
    two-phase probe (cow=False) -> COW (cow=True) sequence can be asserted. On a
    cow_mamba=True call it stashes req.kv.mamba_cow_src_index as a tensor of node
    mamba slots (native COW behavior); the phase-1 probe leaves it untouched."""

    def __init__(self, p, mamba_node, slots, hb=999):
        self.p, self.mamba_node, self.slots = p, mamba_node, slots
        self.hb = hb  # last COW src slot -> int seg0 mamba slot; None forces fallback
        self.cow_flags = []
        self.req_to_token_pool = SimpleNamespace(mamba_allocator=object())
        self.token_to_kv_pool_allocator = SimpleNamespace(device="cpu")
        self.page_size = 1
        self.disable = False

    def match_prefix(self, params):
        self.cow_flags.append(bool(params.cow_mamba))
        # Native COW (cow_mamba=True) stashes a tensor of node mamba slots;
        # hb=None leaves it unset -> exercises the defensive pure-PIC fallback.
        if params.cow_mamba and self.hb is not None:
            params.req.kv.mamba_cow_src_index = torch.tensor(
                [self.hb], dtype=torch.int64
            )
        return MatchResult(int(self.slots.numel()), "radixnode", "radixnode", "radixnode")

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


class _FakePic(BasePrefixCache):
    def checkpoint(self, req, *, up_to, **kwargs):
        pass

    mamba_allocator = object()

    """Matches extend segments; seg (5,8) is a hit."""

    def __init__(self):
        self.last_match = None  # records the most recent MatchResult
        self.req_to_token_pool = SimpleNamespace(mamba_allocator=object())
        self.token_to_kv_pool_allocator = SimpleNamespace(device="cpu")
        self.page_size = 1
        self.disable = False

    def match_prefix(self, params):
        segs = params.req.pic_segments
        per = []
        for (s, e) in segs:
            if (s, e) == (5, 8):
                per.append(SegmentEntry(seg_hash=b"h58",
                    token_ids=torch.tensor([0, 0, 0]),
                    full_kv_slots=torch.tensor([50, 51, 52]), mamba_state_slot=7))
            else:
                per.append(None)
        dev = (torch.tensor([50, 51, 52]) if any(p for p in per)
               else torch.empty(0, dtype=torch.int64))
        params.req._pic_prefix_indices = dev
        res = MatchResult(int(dev.numel()), None, None, None, pic_segment_entries=per)
        self.last_match = res
        return res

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


def _req(segs, extra_key=None, has_override=False):
    return _Req(
        pic_segments=list(segs), origin_input_ids=list(range(12)),
        extra_key=extra_key,
        mamba_cow_src_index=None,
        positional_embed_overrides=(object() if has_override else None),
    )


def test_match_prefix_aligned_prepends_synthetic_seg0():
    # frontend segs: [0,3),[3,5) inside prefix b=5; [5,8) hit; [8,12) query.
    radix = _FakeRadix(p=5, mamba_node=5, slots=torch.arange(5))
    comp = UniCache(radix=radix, pic=_FakePic())
    req = _req([(0, 3), (3, 5), (5, 8), (8, 12)])
    res = comp.match_prefix(MatchPrefixParams(key=None, cow_mamba=True, req=req))
    # pic_segments rebased: seg0=[0,5) + extend [5,8),[8,12).
    assert req.pic_segments == [(0, 5), (5, 8), (8, 12)]
    entries = res.pic_segment_entries
    # seg0 mamba = radix's OWN COW slot h(b) (spec §230-231: no PIC coupling).
    # _FakeRadix stashes hb=999 as mamba_cow_src_index[-1].
    assert entries[0] is not None and entries[0].mamba_state_slot == 999
    assert entries[0].full_kv_slots.tolist() == [0, 1, 2, 3, 4]
    assert entries[1] is not None and entries[2] is None
    # device_indices = radix prefix ++ PIC hit slots.
    assert req._pic_prefix_indices.tolist() == [0, 1, 2, 3, 4, 50, 51, 52]


@pytest.mark.parametrize("next_prefix", [5, 3, 0])
def test_repeated_match_preserves_original_segments(next_prefix):
    from nebula.integrations.sglang.transfer.scatter_xfer import pic_combine_cached_tokens

    original = [(0, 3), (3, 5), (5, 8), (8, 12)]
    radix = _FakeRadix(p=5, mamba_node=5, slots=torch.arange(5))
    pic = _FakePic()
    pic.mamba_allocator = None
    comp = UniCache(radix=radix, pic=pic)
    req = _req(original)
    req.pic_segment_cacheable = [True, True, True, False]
    req.is_pic_combine = True
    req.pic_combine = [{"room": 1, "seg_index": i} for i in range(3)]
    params = MatchPrefixParams(key=None, req=req)
    comp.match_prefix(params)
    radix.slots = torch.arange(next_prefix)
    comp.match_prefix(params)
    assert req.pic_prebase_segments == original
    expected = ([(0, next_prefix)] + [s for s in original if s[0] >= next_prefix]
                if next_prefix else original)
    assert req.pic_segments == expected
    assert req.pic_segment_cacheable == [True] * (len(expected) - 1) + [False]
    assert bool(req.uni_used_radix) == bool(next_prefix)
    sched = SimpleNamespace(_pic_scatter_seg_recomputed={(1, i): False for i in range(3)})
    assert pic_combine_cached_tokens(sched, req) == 8


def test_match_prefix_no_int_mamba_slot_falls_back_to_pure_pic():
    # Defensive fallback: b>0 triggers the phase-2 COW re-match, but native COW
    # produces no src (hb=None -> req.kv.mamba_cow_src_index stays None) -> cannot
    # build seg0, fall back to pure PIC. pic_segments untouched.
    radix = _FakeRadix(p=5, mamba_node=5, slots=torch.arange(5), hb=None)
    comp = UniCache(radix=radix, pic=_FakePic())
    req = _req([(0, 3), (3, 5), (5, 8), (8, 12)])
    res = comp.match_prefix(MatchPrefixParams(key=None, req=req))
    assert radix.cow_flags == [False, True]                       # probe + COW
    assert req.pic_segments == [(0, 3), (3, 5), (5, 8), (8, 12)]  # no rebase
    assert len(res.pic_segment_entries) == 4                       # no synthetic seg0


def test_match_prefix_misaligned_is_pure_pic():
    radix = _FakeRadix(p=5, mamba_node=6, slots=torch.arange(5))  # 6 not boundary
    comp = UniCache(radix=radix, pic=_FakePic())
    req = _req([(0, 3), (3, 6), (6, 8), (8, 12)])
    res = comp.match_prefix(MatchPrefixParams(key=None, cow_mamba=True, req=req))
    assert req.pic_segments == [(0, 3), (3, 6), (6, 8), (8, 12)]  # untouched
    assert len(res.pic_segment_entries) == 4                      # no synthetic seg0


def test_match_prefix_override_disables_pic_and_radix():
    radix = _FakeRadix(p=5, mamba_node=5, slots=torch.arange(5))
    comp = UniCache(radix=radix, pic=_FakePic())
    req = _req([(0, 5), (5, 8), (8, 12)], has_override=True)
    res = comp.match_prefix(MatchPrefixParams(key=None, cow_mamba=True, req=req))
    # override -> no PIC hit, no radix prefix (spec §7 guard).
    assert all(e is None for e in (res.pic_segment_entries or []))
    assert res.device_prefix_len == 0


def test_match_prefix_extra_key_disables_pic_and_radix():
    # extra_key mismatch guard (controller ruling #1): PIC ignores extra_key, so
    # a set extra_key must force miss or same-tokens/diff-extra_key would hit.
    radix = _FakeRadix(p=5, mamba_node=5, slots=torch.arange(5))
    comp = UniCache(radix=radix, pic=_FakePic())
    req = _req([(0, 5), (5, 8), (8, 12)], extra_key="tenant-A")
    res = comp.match_prefix(MatchPrefixParams(key=None, cow_mamba=True, req=req))
    assert all(e is None for e in (res.pic_segment_entries or []))
    assert res.device_prefix_len == 0


# --- Task 1: two-phase COW match + int h(b) seg0 ---


def test_b0_stays_pure_pic_no_cow():
    # b==0 (§11 zero-regression): only the phase-1 probe (cow_mamba=False) runs,
    # NEVER a second COW match, and no COW artifacts land on req. Result is the
    # pure-PIC result byte-for-byte.
    radix = _FakeRadix(p=5, mamba_node=0, slots=torch.arange(5))  # node 0 -> b==0
    pic = _FakePic()
    comp = UniCache(radix=radix, pic=pic)
    req = _req([(0, 10), (10, 20)])
    res = comp.match_prefix(MatchPrefixParams(key=None, req=req))
    assert radix.cow_flags == [False]                 # phase-1 only, never re-matched
    assert getattr(req, "mamba_cow_src_index", None) is None
    assert getattr(req, "uni_used_radix", False) is False
    assert res.pic_segment_entries == pic.last_match.pic_segment_entries


def test_b_gt_0_rematches_with_cow_and_builds_int_seg0():
    # b>0: phase-1 probe (cow=False) computes b with zero COW side effects, then
    # a phase-2 COW re-match (cow=True) allocs the dst + stashes the src tensor.
    # seg0.mamba_state_slot = radix's OWN COW slot h(b) (spec §230-231: radix
    # owns its own mamba; under no_buffer this slot is populated). _FakeRadix
    # stashes hb=999.
    radix = _FakeRadix(p=10, mamba_node=10, slots=torch.arange(10))
    comp = UniCache(radix=radix, pic=_FakePic())
    req = _req([(0, 10), (10, 20)])
    res = comp.match_prefix(MatchPrefixParams(key=None, req=req))
    assert radix.cow_flags == [False, True]           # phase-1 probe, phase-2 COW
    assert req.uni_used_radix is True
    seg0 = res.pic_segment_entries[0]
    assert seg0.seg_hash == b"__radix_prefix_seg0__"
    assert seg0.mamba_state_slot == 999               # radix COW -> int slot


# --- finish routes by worker role (request-level -> radix, snapshot -> PIC) ---


@pytest.mark.parametrize(("role", "checkpoint", "adopts"), [
    ({}, True, True),
    ({"pic_scatter_single_seg": True}, True, False),
    ({"is_pic_combine": True}, True, True),
    ({"pic_combine": [{}], "is_pic_combine": False}, True, False),
    ({}, False, False),
])
def test_native_release_routes_by_worker_role(role, checkpoint, adopts):
    from sglang.srt.managers.schedule_batch import ReqKvInfo
    from sglang.srt.mem_cache.common import release_kv_cache
    from sglang.test.test_utils import published_topology

    radix, pic = _RecordingCache("radix"), _RecordingCache("pic")
    comp = UniCache(radix=radix, pic=pic)
    req = _Req(
        pic_segments=[(0, 5)], origin_input_ids=list(range(5)),
        kv=ReqKvInfo(req_pool_idx=0, kv_committed_len=5, kv_allocated_len=5),
        finished=lambda: True, refresh_fill_ids=lambda: None, lock=None,
        skip_radix_cache_insert=False, **role,
    )
    with published_topology(device="cpu"):
        release_kv_cache(req, comp, checkpoint=checkpoint)
    assert req.kv.is_kv_released
    assert pic.calls == (["unfinished"] if checkpoint else []) + [
        "free", "settle" if adopts else "release",
    ]
    assert radix.calls == (["finish", "release"] if adopts else [])


# --- b==0 match linkage exposure by role ---


def test_uni_b0_scatter_worker_no_radix_linkage():
    # scatter WORKER b==0: pure PIC, NO radix node linkage exposed (finish stays
    # PIC-only). Exposing linkage would inc_lock_ref a radix node with no matching
    # dec at the pure-PIC finish -> lock leak.
    radix = _FakeRadix(p=5, mamba_node=0, slots=torch.arange(5))  # b==0
    comp = UniCache(radix=radix, pic=_FakePic())
    req = _req([(0, 10), (10, 20)])
    req.pic_scatter_single_seg = True  # scatter worker leg
    res = comp.match_prefix(MatchPrefixParams(key=None, req=req))
    assert res.last_device_node is None                 # pure PIC linkage, no radix
    assert req.pic_segments == [(0, 10), (10, 20)]


def test_uni_b0_combine_exposes_radix_linkage_and_routes_to_radix():
    # combine b==0: non-scatter now -> radix node linkage exposed so finish's
    # radix checkpoint can insert the request-level seq (next turn fires b>0).
    radix = _FakeRadix(p=5, mamba_node=0, slots=torch.arange(5))  # b==0
    comp = UniCache(radix=radix, pic=_FakePic())
    req = _req([(0, 10), (10, 20)])
    req.is_pic_combine = True
    res = comp.match_prefix(MatchPrefixParams(key=None, req=req))
    assert res.last_device_node == "radixnode"          # radix linkage exposed
    assert req.pic_segments == [(0, 10), (10, 20)]


def test_uni_b0_decode_combine_carrier_no_radix_linkage():
    # decode carrier b==0: pure PIC, no radix linkage (same lock-leak avoidance as
    # scatter worker).
    radix = _FakeRadix(p=5, mamba_node=0, slots=torch.arange(5))  # b==0
    comp = UniCache(radix=radix, pic=_FakePic())
    req = _req([(0, 10), (10, 20)])
    req.pic_combine = object()
    req.is_pic_combine = False
    res = comp.match_prefix(MatchPrefixParams(key=None, req=req))
    assert res.last_device_node is None
    assert req.pic_segments == [(0, 10), (10, 20)]


def test_uni_b0_nonscatter_exposes_radix_linkage_and_routes_to_radix():
    # Default (non-scatter) b==0: extend ran pure PIC (pic_segments untouched, no
    # prefix reuse) but radix node linkage is exposed so the finish path's
    # radix checkpoint can insert the request-level seq -> next turn fires b>0.
    radix = _FakeRadix(p=5, mamba_node=0, slots=torch.arange(5))  # b==0
    comp = UniCache(radix=radix, pic=_FakePic())
    req = _req([(0, 10), (10, 20)])
    res = comp.match_prefix(MatchPrefixParams(key=None, req=req))
    assert res.last_device_node == "radixnode"          # radix linkage exposed
    assert res.best_match_node == "radixnode"
    assert getattr(req, "uni_used_radix", False) is False  # no prefix reuse at b==0
    assert req.pic_segments == [(0, 10), (10, 20)]      # extend untouched



def test_settle_radix_adopt_balances_lockref_and_inflight():
    # Flag-ON finish bookkeeping: radix adopts real-pos private/decode; PIC must
    # undo its OWN cache_unfinished_req side effects (transition lock_ref++ +
    # residual inflight) and free the query's PIC-exclusive mamba snapshot, WITHOUT
    # freeing any radix-owned slot and leaving cacheable snapshot entries alive.
    from nebula.integrations.sglang.cache.picache import PICache, SegmentEntry

    pic = PICache.__new__(PICache)  # bypass pool wiring; settle needs only these
    pic.policy = SimpleNamespace(compose="transition", rope=False)
    # state at finish entry == state AFTER cache_unfinished_req: alloc added
    # priv(20+20+10=50)+pub(20+20=40)=90 tok, 3 mamba; unfinished handed the two
    # cacheable public(40)+mamba(2) to lock_ref -> residual 50 tok / 1 mamba.
    pic._inflight_full_tokens = 50
    pic._inflight_mamba_slots = 1
    pic._inflight_full_tokens += 8  # + a hit seg's private (radix adopts; step 4)
    freed = []
    pic.mamba_allocator = SimpleNamespace(free=lambda t: freed.append(int(t[0])))

    e1 = SegmentEntry(seg_hash=b"a", token_ids=torch.tensor([1]),
                      full_kv_slots=torch.arange(20), mamba_state_slot=10)
    e2 = SegmentEntry(seg_hash=b"b", token_ids=torch.tensor([2]),
                      full_kv_slots=torch.arange(20), mamba_state_slot=11)
    e1.lock_ref = 1  # cache_unfinished_req transition protect
    e2.lock_ref = 1
    pic._entries = {b"a": e1, b"b": e2}
    pic._locked_full_tokens, pic._locked_mamba_slots = 40, 2
    req = _Req(
        pic_segments=[(0, 20), (20, 40), (40, 50)],
        pic_segment_cacheable=[True, True, False],  # last = query
        pic_segment_entries={b"a": e1, b"b": e2},
        # the two cacheable segs were registered (handed off) in cache_unfinished_req.
        pic_settled_miss_segments={(0, 20), (20, 40)},
        pic_miss_segment_slots={
            (0, 20): (torch.arange(20), torch.arange(20), 10),
            (20, 40): (torch.arange(20), torch.arange(20), 11),
            (40, 50): (torch.arange(10), None, 12),  # query: priv+mamba, no public
        },
        # a hit segment: real-pos private (8) adopted by radix -> inflight removed.
        pic_owned_hit_slots={(50, 58): torch.arange(8)},
        pic_entry_locks={b"a": (e1, 1), b"b": (e2, 1)},
        pic_inflight_tokens=58, pic_inflight_mamba=1,
    )
    pic._settle_radix_adopt(req)

    assert e1.lock_ref == 0 and e2.lock_ref == 0        # no leaked lock_ref
    assert pic._inflight_full_tokens == 0               # inflight balanced
    assert pic._inflight_mamba_slots == 0
    assert freed == [12]                                # only query mamba freed
    # public slots NOT freed (shared entry still hittable): full_kv_slots intact.
    assert e1.full_kv_slots.numel() == 20 and e2.full_kv_slots.numel() == 20
    # NOTE: two attempted fixes for the priv/hit_private leak were tried here
    # (2026-09-15) and both reverted: (1) a naive "beyond cache_protected_len"
    # position check -- unsafe because insert()'s _add_new_node can adopt the
    # exact same tensor into a live radix leaf; (2) a "free iff not currently
    # live" check (_free_if_not_live, all_values_flatten-based) -- unsafe
    # because insert()'s OWN dup_start:consumed_from slice can already have
    # freed the exact same slots moments earlier in the same call chain, so a
    # post-hoc liveness check can't tell that apart from "never freed" and
    # double-frees it (confirmed via a negative pool-usage crash, faster than
    # the original leak). See Task #20 / PICache._settle_radix_adopt for the
    # full writeup; the real fix must live inside insert()'s own accounting.


def test_settle_radix_adopt_addition_removes_all_inflight():
    # Addition: cache_unfinished_req did NO lock_ref++/inflight handoff, so settle
    # removes ALL of this req's inflight (priv+pub) + frees the query mamba.
    from nebula.integrations.sglang.cache.picache import PICache

    pic = PICache.__new__(PICache)
    pic.policy = SimpleNamespace(compose="addition", rope=False)
    pic._inflight_full_tokens = 90   # priv 50 + pub 40, nothing removed yet
    pic._inflight_mamba_slots = 3
    freed = []
    pic.mamba_allocator = SimpleNamespace(free=lambda t: freed.append(int(t[0])))
    req = _Req(
        pic_segments=[(0, 20), (20, 40), (40, 50)],
        pic_segment_cacheable=[True, True, False],
        pic_segment_entries={}, pic_entry_locks={}, pic_owned_hit_slots={},
        pic_inflight_tokens=90, pic_inflight_mamba=3,
        pic_miss_segment_slots={
            (0, 20): (torch.arange(20), torch.arange(20), 10),
            (20, 40): (torch.arange(20), torch.arange(20), 11),
            (40, 50): (torch.arange(10), None, 12),
        },
    )
    pic._settle_radix_adopt(req)
    assert pic._inflight_full_tokens == 0 and pic._inflight_mamba_slots == 0
    assert freed == [12]


def test_settle_radix_adopt_fully_hit_no_miss_releases_hit_lock_and_inflight():
    # Finding #1: a fully-hit non-scatter req has pic_miss_segment_slots == {} but
    # still holds a hit entry lock (+1 at match) and total_hit inflight. steps 1 & 4
    # must run even with no miss segs, else the lock_ref + inflight leak forever.
    from nebula.integrations.sglang.cache.picache import PICache, SegmentEntry

    pic = PICache.__new__(PICache)
    pic.policy = SimpleNamespace(compose="transition", rope=False)
    pic._inflight_full_tokens = 8   # only the hit seg's private
    pic._inflight_mamba_slots = 0
    e = SegmentEntry(seg_hash=b"h", token_ids=torch.tensor([1]),
                     full_kv_slots=torch.arange(8), mamba_state_slot=5)
    e.lock_ref = 1  # +1 from inc_lock_ref at match
    pic._entries = {b"h": e}
    pic._locked_full_tokens, pic._locked_mamba_slots = 8, 1
    req = _Req(
        pic_segments=[(0, 8)],
        pic_segment_entries={b"h": e},          # dec_lock_ref iterates this
        pic_miss_segment_slots={},              # fully hit: no miss
        pic_owned_hit_slots={(0, 8): torch.arange(8)},
        pic_entry_locks={b"h": (e, 1)},
        pic_inflight_tokens=8, pic_inflight_mamba=0,
    )
    pic._settle_radix_adopt(req)
    assert e.lock_ref == 0                       # step 1 ran despite empty miss_slots
    assert pic._inflight_full_tokens == 0        # step 4 removed hit inflight


# --- Task 1 (evict-policy): PIC LRU clock unified to shared logical counter ---


def test_pic_last_access_uses_shared_logical_counter():
    # PIC entry stamps must come from the same counter radix uses, so the two
    # indices are comparable for global-LRU. A fresh hit must produce a strictly
    # larger stamp than a radix access taken just before it (and NOT a ~1e9
    # wall-clock second).
    from sglang.srt.mem_cache.unified_cache.components import (
        get_and_increase_time_counter,
    )
    from nebula.integrations.sglang.cache.picache import PICache, SegmentEntry

    pic = PICache.__new__(PICache)  # bypass pool wiring; host backup is dormant
    pic._hicache_controller = None
    tok = torch.tensor([1, 2, 3])
    entry = SegmentEntry(seg_hash=b"seg-clock", token_ids=tok,
                         full_kv_slots=torch.arange(3), mamba_state_slot=0)
    pic._entries = {b"seg-clock": entry}
    before = get_and_increase_time_counter()
    hit = pic._match_segment(b"seg-clock", tok)
    after = get_and_increase_time_counter()
    assert before < hit.last_access_time < after


# --- Task 5: evict fan-out + size/lock_ref merge ---


def test_size_accounting_sums_both():
    radix, pic = _RecordingCache("radix"), _RecordingCache("pic")  # 5 / 3
    comp = UniCache(radix=radix, pic=pic)
    assert comp.evictable_size() == 8


def test_size_and_observability_surface_sums_both():
    # FIX 1: the full BasePrefixCache size/observability surface must delegate
    # to BOTH sub-caches (missing methods crashed the first idle transition).
    radix, pic = _RecordingCache("radix"), _RecordingCache("pic")  # 5 / 3
    comp = UniCache(radix=radix, pic=pic)
    assert comp.evictable_size() == 8
    assert comp.protected_size() == 8
    assert comp.full_evictable_size() == 8
    assert comp.full_protected_size() == 8
    assert comp.mamba_evictable_size() == 8
    assert comp.mamba_protected_size() == 8
    assert comp.total_size() == 8
    comp.pretty_print()  # must not crash; both sub-caches print (OOM path)
    assert "pretty" in radix.calls and "pretty" in pic.calls


def test_evict_fans_out_to_both():
    radix, pic = _RecordingCache("radix"), _RecordingCache("pic")
    comp = UniCache(radix=radix, pic=pic)
    comp._evict_policy = "prefix_first"
    comp.evict(EvictParams(num_tokens=4))
    assert "evict" in radix.calls and "evict" in pic.calls


class _FakeEvictCache(BasePrefixCache):
    def checkpoint(self, req, *, up_to, **kwargs):
        pass

    """Sub-cache double: entries carry last_access; evict() sheds coldest-first up
    to the requested token budget and records the shed entry names."""

    def __init__(self, entries):
        # entries: list of (name, last_access, tokens)
        self.entries = list(entries)
        self.evicted = []
        self.req_to_token_pool = SimpleNamespace(mamba_allocator=object())
        self.token_to_kv_pool_allocator = SimpleNamespace(device="cpu")
        self.page_size = 1
        self.disable = False

    def evict_local(self, params):
        return self.evict(params)

    def evict_host_budget(self, params):
        return self.evict_host(params)

    def evict(self, params):
        from sglang.srt.mem_cache.base_prefix_cache import EvictResult

        freed = 0
        for e in sorted(self.entries, key=lambda x: x[1]):  # coldest (oldest) first
            if freed >= params.num_tokens:
                break
            self.entries.remove(e)
            self.evicted.append(e[0])
            freed += e[2]
        return EvictResult(num_tokens_evicted=freed)

    def reset(self):
        pass

    def match_prefix(self, params):
        from sglang.srt.mem_cache.base_prefix_cache import MatchResult

        return MatchResult(torch.empty(0, dtype=torch.int64), None, None, None)

    def cache_unfinished_req(self, req, **kw):
        pass

    def inc_lock_ref(self, node):
        pass

    def dec_lock_ref(self, node, params=None):
        pass

    def has_evictable_device(self, params):
        return bool(self.entries)

    def peek_oldest_evictable(self, params):
        # read-only: oldest (min last_access) remaining entry, or None if empty.
        return min((e[1] for e in self.entries), default=None)


def test_evict_sheds_cold_radix_before_hot_pic():
    # BUG1: the old full-budget fan-out handed BOTH sub-caches the SAME budget, so
    # PIC always shed a full budget even when radix already freed enough -> it
    # evicted the hot prime-registered scatter segment and single-turn hit
    # collapsed 0.995->0.62. radix-first + PIC-for-remainder sheds the COLD combine
    # radix entry and LEAVES the hot PIC entry resident.
    radix = _FakeEvictCache([("cold_radix", 1.0, 10)])
    pic = _FakeEvictCache([("hot_pic", 100.0, 10)])
    comp = UniCache(radix=radix, pic=pic)
    comp._evict_policy = "prefix_first"
    comp.evict(EvictParams(num_tokens=10))
    assert radix.evicted == ["cold_radix"]           # cold radix shed
    assert pic.evicted == []                          # hot PIC entry retained
    assert [e[0] for e in pic.entries] == ["hot_pic"]


def test_evict_spills_remainder_to_pic_when_radix_short():
    # radix cannot cover the budget -> PIC evicts ONLY the un-freed remainder
    # (not the full budget): radix frees 10, remainder 5 comes from PIC.
    radix = _FakeEvictCache([("r", 1.0, 10)])
    pic = _FakeEvictCache([("p_cold", 2.0, 5), ("p_hot", 100.0, 5)])
    comp = UniCache(radix=radix, pic=pic)
    comp._evict_policy = "prefix_first"
    res = comp.evict(EvictParams(num_tokens=15))
    assert radix.evicted == ["r"]
    assert pic.evicted == ["p_cold"]                 # only remainder, hot kept
    assert res.num_tokens_evicted == 15



def test_lock_ref_routes_req_to_pic_and_node_to_radix():
    # FIX 2: scheduler passes the req; radix wants req.last_node, PIC wants req.
    radix, pic = _RecordingCache("radix"), _RecordingCache("pic")
    comp = UniCache(radix=radix, pic=pic)
    sentinel_node = object()
    req = _Req(last_node=sentinel_node)
    comp.inc_lock_ref(req)
    comp.dec_lock_ref(req)
    assert radix.calls == ["inc", "dec"] and pic.calls == ["inc", "dec"]
    assert radix.lock_nodes == [sentinel_node, sentinel_node]  # radix gets node
    assert pic.lock_nodes == [req, req]                         # PIC gets req


def test_lock_ref_gate_config_last_node_none_skips_radix():
    # §11 gate config b==0 -> req.last_node is None -> radix idle, PIC-only lock.
    radix, pic = _RecordingCache("radix"), _RecordingCache("pic")
    comp = UniCache(radix=radix, pic=pic)
    req = _Req(last_node=None)
    comp.inc_lock_ref(req)
    comp.dec_lock_ref(req)
    assert radix.calls == [] and pic.calls == ["inc", "dec"]
    assert pic.lock_nodes == [req, req]


# --- Task 2: PICache.peek_oldest_evictable -----------------------------------

def _make_empty_picache():
    from nebula.integrations.sglang.cache.picache import PICache
    pic = PICache.__new__(PICache)  # bypass pool wiring
    pic._entries = {}
    pic._pic_pending = {}
    return pic


def _insert_one_segment(pic, seg_hash):
    from nebula.integrations.sglang.cache.picache import SegmentEntry
    e = SegmentEntry(seg_hash=seg_hash, token_ids=torch.tensor([1]),
                     full_kv_slots=torch.arange(1), mamba_state_slot=0)
    pic._entries[seg_hash] = e
    return e


def test_picache_peek_oldest_evictable_returns_min_unlocked():
    from sglang.srt.mem_cache.base_prefix_cache import EvictParams
    pic = _make_empty_picache()
    e1 = _insert_one_segment(pic, seg_hash=b"old")
    e2 = _insert_one_segment(pic, seg_hash=b"new")
    e1.last_access_time = 10.0
    e2.last_access_time = 20.0
    assert pic.peek_oldest_evictable(EvictParams(num_tokens=1)) == 10.0
    e1.lock_ref = 1  # locked -> excluded
    assert pic.peek_oldest_evictable(EvictParams(num_tokens=1)) == 20.0
    e2.lock_ref = 1
    assert pic.peek_oldest_evictable(EvictParams(num_tokens=1)) is None


def test_picache_device_eligibility_preserves_holds_backups_and_fresh_snapshot():
    pic = _make_empty_picache()
    entries = [SimpleNamespace(full_kv_slots=object(), lock_ref=0, is_replica=False,
                               host_value=object(), mamba_state_slot=1, mamba_host_value=2)
               for _ in range(5)]
    locked, pending, pinned, host_only, available = entries
    locked.lock_ref = 1
    host_only.full_kv_slots = None
    pic._entries = dict(enumerate(entries))
    pic._pic_pending = {1: (pending, "load", None)}
    pic._hicache_controller = object()
    pins = {id(pinned), id(available)}
    pic._pic_pin_snapshot = lambda: pins.copy()
    params = EvictParams(num_tokens=1, host_backed_only=True)
    assert not pic.has_evictable_device(params)
    pins.remove(id(available))
    assert pic.has_evictable_device(params)
    available.mamba_host_value = None
    assert not pic.has_evictable_device(params)
    available.mamba_host_value = 2
    available.is_replica = True
    assert not pic.has_evictable_device(params)
    available.is_replica, available.host_value = False, None
    assert not pic.has_evictable_device(params)
    assert pic.has_evictable_device(EvictParams(num_tokens=1))


def test_picache_device_eligibility_drains_touches_and_stops_at_first_candidate():
    pic = _make_empty_picache()
    entry = SimpleNamespace(full_kv_slots=object(), lock_ref=1)

    class Entries(dict):
        def values(self):
            yield entry
            raise AssertionError("eligibility must not scan past its first candidate")

    pic._entries = Entries()
    pic._pic_drain_hit_touches = lambda: setattr(entry, "lock_ref", 0)
    assert pic.has_evictable_device(EvictParams(num_tokens=1))


def test_picache_peek_empty_returns_none():
    from sglang.srt.mem_cache.base_prefix_cache import EvictParams
    pic = _make_empty_picache()
    assert pic.peek_oldest_evictable(EvictParams(num_tokens=1)) is None


# --- Task 3: UniCache.evict policy dispatch ----------------------------------


def _make_unicache_over_shared_pool():
    # Two evict-capable doubles wired into a UniCache; the peek/evict age math is
    # what the policy dispatch consumes. Empty until _seed_two_indices_with_ages.
    return UniCache(radix=_FakeEvictCache([]), pic=_FakeEvictCache([]))


def _seed_two_indices_with_ages(uni):
    """Put one evictable radix entry (age 30) and one evictable PIC entry
    (age 10) into `uni`, both unlocked. Ages are what matter."""
    uni.radix.entries.append(("radix_e", 30.0, 1))
    uni.pic.entries.append(("pic_e", 10.0, 1))


def test_global_lru_evicts_globally_oldest_first():
    from sglang.srt.mem_cache.base_prefix_cache import EvictParams
    uni = _make_unicache_over_shared_pool()
    _seed_two_indices_with_ages(uni)      # pic age 10, radix age 30
    uni._evict_policy = "global_lru"
    uni._evict_chunk = 1
    # Budget enough for exactly one unit: the PIC entry (age 10) must go first,
    # the radix entry (age 30) must survive.
    res = uni.evict(EvictParams(num_tokens=1))
    assert res.num_tokens_evicted > 0
    assert uni.pic.peek_oldest_evictable(EvictParams(num_tokens=1)) is None  # pic gone
    assert uni.radix.peek_oldest_evictable(EvictParams(num_tokens=1)) == 30.0  # radix kept


def test_prefix_first_evicts_radix_first():
    from sglang.srt.mem_cache.base_prefix_cache import EvictParams
    uni = _make_unicache_over_shared_pool()
    _seed_two_indices_with_ages(uni)      # pic age 10, radix age 30
    uni._evict_policy = "prefix_first"
    uni.evict(EvictParams(num_tokens=1))
    # radix-first: the radix entry goes even though it is NEWER than the pic entry
    assert uni.radix.peek_oldest_evictable(EvictParams(num_tokens=1)) is None
    assert uni.pic.peek_oldest_evictable(EvictParams(num_tokens=1)) == 10.0


def test_pic_first_evicts_pic_first():
    from sglang.srt.mem_cache.base_prefix_cache import EvictParams
    uni = _make_unicache_over_shared_pool()
    _seed_two_indices_with_ages(uni)
    uni._evict_policy = "pic_first"
    uni.evict(EvictParams(num_tokens=1))
    assert uni.pic.peek_oldest_evictable(EvictParams(num_tokens=1)) is None
    assert uni.radix.peek_oldest_evictable(EvictParams(num_tokens=1)) == 30.0


def test_dynamic_cache_endpoints_reuse_ordered_eviction_with_common_backup_filters():
    from dataclasses import astuple
    from itertools import product

    from sglang.srt.mem_cache.base_prefix_cache import EvictResult

    def run(policy, p, host, preference, pc_backed, empty_pc, budget):
        uni = _make_unicache_over_shared_pool()
        uni._evict_policy, uni._dynamic_cache_p = policy, p
        uni._backed_evict_first = uni._host_device_evict_first = preference
        calls = []

        def unexpected(*args):
            raise AssertionError(
                "dynamic-cache endpoint must not scan occupancy or candidates"
            )

        uni._dynamic_cache_sizes = unexpected
        for tag, cache, backed in (
            ("pc", uni.radix, pc_backed),
            ("pic", uni.pic, not pc_backed),
        ):
            cache.remaining = [0, 0, 0] if tag == "pc" and empty_pc else [8, 8, 4]

            def evict(params, cache=cache, tag=tag, backed=backed):
                eligible = backed or not (
                    params.host_backed_only or params.device_backed_only
                )
                freed = [
                    min(max(n, 0), available) if eligible else 0
                    for n, available in zip(astuple(params)[:3], cache.remaining)
                ]
                cache.remaining = [n - f for n, f in zip(cache.remaining, freed)]
                calls.append((tag, astuple(params), tuple(freed)))
                return EvictResult(*freed)

            cache.evict = cache.evict_host = evict
            cache.peek_oldest_evictable = cache.peek_oldest_evictable_host = unexpected
        result = (uni.evict_host if host else uni.evict)(budget)
        return result, calls

    budgets = [EvictParams(num_tokens=4), EvictParams(mamba_num=4), EvictParams(10, 3, 6)]
    for p, host, preference, pc_backed, empty_pc, budget in product(
        (0.0, 1.0), (False, True), (False, True), (False, True), (False, True), budgets
    ):
        args = (p, host, preference, pc_backed, empty_pc, budget)
        expected = run("prefix_first" if p == 0 else "pic_first", *args)
        assert run("dynamic-cache", *args) == expected


def test_dynamic_cache_device_eligibility_keeps_victim_order_and_empty_sides():
    for pc_entries, pic_entries, budget, expected in (
        ([], [], 8, []),
        ([("r", 30, 2)], [], 8, ["r"]),
        ([], [("p", 10, 2)], 8, ["p"]),
        ([("r0", 30, 2), ("r1", 40, 3)],
         [("p0", 5, 4), ("p1", 10, 1)], 8, ["p0", "r0", "r1"]),
    ):
        uni = _make_unicache_over_shared_pool()
        uni.radix.entries, uni.pic.entries = list(pc_entries), list(pic_entries)
        uni._evict_policy, uni._dynamic_cache_p = "dynamic-cache", 0.5
        uni._dynamic_cache_sizes = lambda host: [
            [sum(e[2] for e in pc_entries), 0, 0],
            [sum(e[2] for e in pic_entries), 0, 0],
        ]
        order = []

        def peek(cache, params):
            assert cache is uni.radix, "device share arbitration must not request PIC's oldest age"
            return cache.peek_oldest_evictable(params)

        def evict(cache, params):
            assert (params.num_tokens, params.swa_num_tokens, params.mamba_num) == (1, 0, 0)
            result = cache.evict(params)
            order.extend(cache.evicted[-1:])
            return result

        uni._evict_dispatch(EvictParams(num_tokens=budget), evict, peek)
        assert order == expected


def test_dynamic_cache_eligibility_preserves_zero_release_fallback():
    from sglang.srt.mem_cache.base_prefix_cache import EvictResult

    uni = _make_unicache_over_shared_pool()
    _seed_two_indices_with_ages(uni)
    uni._evict_policy, uni._dynamic_cache_p = "dynamic-cache", 0.5
    uni._dynamic_cache_sizes = lambda host: [[1, 0, 0], [1, 0, 0]]
    calls = []

    def evict(cache, params):
        calls.append("pc" if cache is uni.radix else "pic")
        return EvictResult() if cache is uni.pic else cache.evict(params)

    result = uni._evict_dispatch(
        EvictParams(num_tokens=1), evict, lambda cache, params: cache.peek_oldest_evictable(params),
    )
    assert calls == ["pic", "pc"] and result.num_tokens_evicted == 1


@pytest.mark.parametrize("policy", ["lru", "lfu"])
@pytest.mark.parametrize("replicas_first", [False, True])
@pytest.mark.parametrize("change", ["none", "touch", "unpin", "retire", "fallback"])
def test_dynamic_device_frontier_preserves_repeated_sort_victims(policy, replicas_first, change):
    from nebula.integrations.sglang.cache.picache import LRUStrategy, LFUStrategy
    from .test_picache_hit_progress import _cache, _entry

    def run(enabled):
        pic = _cache()
        strategy_type = LRUStrategy if policy == "lru" else LFUStrategy
        # Identical policy, deliberately outside the proved exact-type fast path.
        pic.eviction_strategy = (strategy_type if enabled else type("SamePolicy", (strategy_type,), {}))()
        pic._replica_evict_first = replicas_first
        entries = [_entry(pic, key, age=age) for key, age in
                   ((b"a", 1), (b"b", 2), (b"c", 2), (b"d", 4), (b"e", 5))]
        entries[1].is_replica = entries[2].is_replica = True
        entries[3].hit_count = 3
        progress = pic._pic_hit_progress
        if change == "unpin":
            progress.pins[id(entries[0])] = 1
        retire, failing = progress.retire, [change in ("retire", "fallback")]

        def try_retire(entry):
            if failing[0] and (change == "fallback" or entry is entries[0]):
                return False
            return retire(entry)

        progress.retire = try_retire
        priorities, priority = [], pic.eviction_strategy.get_priority
        pic.eviction_strategy.get_priority = lambda entry: priorities.append(entry.seg_hash) or priority(entry)
        uni = UniCache.__new__(UniCache)
        uni.pic, uni.radix = pic, _FakeEvictCache([("r0", 0, 2), ("r1", 3, 3)])
        uni._evict_policy, uni._dynamic_cache_p, uni._evict_chunk = "dynamic-cache", 0.5, 1
        order, calls, scopes = [], [], []
        drop = pic._drop_entry

        def drop_entry(entry):
            result = drop(entry)
            if pic._entries.get(entry.seg_hash) is not entry:
                order.append(entry.seg_hash)
            return result

        pic._drop_entry = drop_entry

        def evict(cache, params):
            calls.append("pic" if cache is pic else "pc")
            scopes.append(pic.__dict__.get("_pic_evict_frontier") is not None)
            before = len(uni.radix.evicted)
            result = cache.evict(params)
            order.extend(uni.radix.evicted[before:])
            if len(calls) == 1:
                progress.pins.clear()
                failing[0] = False
                if change == "touch":
                    target = next(iter(pic._entries.values()))
                    target.last_access_time = 100
                    pic._pic_inc_hit_count(target)
            return result

        result = uni._evict_global_lru(
            EvictParams(num_tokens=11), evict,
            lambda cache, params: cache.peek_oldest_evictable(params),
            sizes=[[5, 0, 0], [10, 0, 0]],
        )
        assert "_pic_evict_frontier" not in pic.__dict__
        assert scopes and all(value is enabled for value in scopes)
        if change == "fallback":
            assert calls[:2] == ["pic", "pc"]
        return order, calls, progress.snapshot_calls, result.num_tokens_evicted, len(priorities)

    expected, actual = run(False), run(True)
    assert actual[:4] == expected[:4]
    if change == "none":
        assert actual[-1] == 5 and actual[-1] < expected[-1]
        assert actual[0].index(b"b") < actual[0].index(b"c")
    if change == "touch":
        assert actual[-1] == 6  # Initial five entries plus only the touched candidate.
    if change in ("unpin", "retire", "fallback"):
        assert b"a" in actual[0]


def test_dynamic_device_frontier_restores_failed_pop_and_clears_scope_on_exception():
    from nebula.integrations.sglang.cache.picache import LRUStrategy
    from .test_picache_hit_progress import _cache, _entry

    pic = _cache()
    pic.eviction_strategy = LRUStrategy()
    entries = [_entry(pic, key, age=age) for key, age in ((b"pinned", 1), (b"failed", 2))]
    pic._pic_hit_progress.pins[id(entries[0])] = 1
    uni = UniCache.__new__(UniCache)
    uni.pic, uni.radix = pic, _FakeEvictCache([])
    uni._evict_policy, uni._dynamic_cache_p, uni._evict_chunk = "dynamic-cache", 0.5, 1
    saved = []

    def fail(entry):
        saved.append(pic._pic_evict_frontier["heap"])
        raise RuntimeError("retire failed")

    pic._pic_hit_progress.retire = fail
    with pytest.raises(RuntimeError, match="retire failed"):
        uni._evict_global_lru(
            EvictParams(num_tokens=1), lambda cache, params: cache.evict(params),
            lambda cache, params: cache.peek_oldest_evictable(params), sizes=[[0, 0, 0], [4, 0, 0]],
        )
    assert "_pic_evict_frontier" not in pic.__dict__
    assert {id(item[-1]) for item in saved[0]} == {id(entry) for entry in entries}


@pytest.mark.parametrize("evictions", [0, 2])
@pytest.mark.parametrize("p", [0.0, 0.5, 1.0])
@pytest.mark.parametrize("policy", ["lru", "lfu"])
def test_prealloc_frontier_reuses_inner_evictions_and_closes_before_takeover(monkeypatch, evictions, p, policy):
    from nebula.integrations.sglang.cache.picache import LRUStrategy, LFUStrategy
    from nebula.integrations.sglang.serving.scheduler import NebulaSchedulerMixin
    from nebula.integrations.sglang.transfer import scatter_xfer as sx
    from .test_picache_hit_progress import _cache, _entry

    pic = _cache()
    pic.eviction_strategy, pic.mamba_allocator = (LRUStrategy if policy == "lru" else LFUStrategy)(), None
    for age, key in enumerate((b"a", b"b", b"c")):
        _entry(pic, key, age=min(age, 1))
    priorities, priority = [], pic.eviction_strategy.get_priority
    pic.eviction_strategy.get_priority = lambda entry: priorities.append(entry.seg_hash) or priority(entry)
    uni = UniCache.__new__(UniCache)
    uni.pic, uni.radix, uni.req_to_token_pool = pic, _FakeEvictCache([]), SimpleNamespace(mamba_allocator=None)
    uni._evict_policy, uni._dynamic_cache_p, uni._evict_chunk = "dynamic-cache", p, 1
    scheduler = NebulaSchedulerMixin()
    scheduler.tree_cache, scheduler._pic_skip_transfer = uni, False
    req = SimpleNamespace(rid="frontier", pic_combine=[], pic_segments=[])
    heaps, closed = [], []

    def evict_once():
        if p in (0.0, 1.0):
            return uni.evict(EvictParams(num_tokens=1))
        return uni._evict_global_lru(
            EvictParams(num_tokens=1), lambda cache, params: cache.evict(params),
            lambda cache, params: cache.peek_oldest_evictable(params),
            sizes=[[0, 0, 0], [pic.total_size(), 0, 0]],
        )

    def prealloc(*args):
        assert pic._pic_prealloc_frontier and "_pic_evict_frontier" not in pic.__dict__
        for _ in range(evictions):
            assert evict_once().num_tokens_evicted == 2
            heaps.append(pic._pic_evict_frontier["heap"])
        assert len(priorities) == (3 if evictions else 0)
        if evictions:
            assert list(pic._entries) == [b"c"]  # Equal-priority b precedes c by insertion order.

    def takeover(*args):
        assert "_pic_prealloc_frontier" not in pic.__dict__ and "_pic_evict_frontier" not in pic.__dict__
        closed.append(True)

    monkeypatch.setattr(sx, "_attn_tp_gt1", lambda _: False)
    monkeypatch.setattr(sx, "prealloc_and_push_handles", prealloc)
    monkeypatch.setattr(sx, "take_over_home_cold", takeover)
    monkeypatch.setattr(sx, "combine_gate_hashes", lambda _: [])
    monkeypatch.setattr(sx, "combine_ready", lambda *args: True)
    assert scheduler._pic_park_combine_until_ready(req) is False
    assert closed == [True] and pic._pic_hit_progress.snapshot_calls == evictions * (2 if p == 0.5 else 1)
    if evictions:
        assert heaps[0] is heaps[1]
    # A new scope reuses only the order, including one built by preallocation.
    assert evict_once().num_tokens_evicted == 2
    assert len(priorities) == 3
    assert "_pic_evict_frontier" not in pic.__dict__


@pytest.mark.parametrize("existing", ["none", "scope", "owner", "hybrid", "host", "tp"])
def test_prealloc_frontier_exception_respects_existing_scope_and_exclusions(monkeypatch, existing):
    from nebula.integrations.sglang.cache.picache import LRUStrategy
    from nebula.integrations.sglang.serving.scheduler import NebulaSchedulerMixin
    from nebula.integrations.sglang.transfer import scatter_xfer as sx
    from .test_picache_hit_progress import _cache, _entry

    pic = _cache()
    pic.eviction_strategy, pic.mamba_allocator = LRUStrategy(), None
    _entry(pic, b"a")
    _entry(pic, b"b")
    uni = UniCache.__new__(UniCache)
    uni.pic, uni.radix, uni.req_to_token_pool = pic, _FakeEvictCache([]), SimpleNamespace(mamba_allocator=None)
    uni._evict_policy, uni._dynamic_cache_p, uni._evict_chunk = "dynamic-cache", 0.5, 1
    scheduler = NebulaSchedulerMixin()
    scheduler.tree_cache, scheduler._pic_skip_transfer = uni, False
    req = SimpleNamespace(pic_combine=[])
    original = dict(heap=None, dirty=False, disabled=False)
    owner, released = object(), []
    if existing in ("scope", "owner"):
        pic._pic_evict_frontier = original
    if existing == "owner":
        pic._pic_prealloc_frontier = owner
    if existing == "hybrid":
        uni.req_to_token_pool.mamba_allocator = object()
    if existing == "host":
        pic._hicache_controller = object()
    uni.radix.unlock = released.append

    def prealloc(*args):
        if existing == "none":
            assert pic._pic_prealloc_frontier is True
            uni._evict_global_lru(
                EvictParams(num_tokens=1), lambda cache, params: cache.evict(params),
                lambda cache, params: cache.peek_oldest_evictable(params), sizes=[[0, 0, 0], [4, 0, 0]],
            )
        else:
            assert pic.__dict__.get("_pic_prealloc_frontier") is (owner if existing == "owner" else None)
        raise RuntimeError("prealloc failed")

    monkeypatch.setattr(sx, "_attn_tp_gt1", lambda _: existing == "tp")
    monkeypatch.setattr(sx, "prealloc_and_push_handles", prealloc)
    with pytest.raises(RuntimeError, match="prealloc failed"):
        scheduler._pic_park_combine_until_ready(req)
    assert released == [None]
    assert pic.__dict__.get("_pic_evict_frontier") is (original if existing in ("scope", "owner") else None)
    assert pic.__dict__.get("_pic_prealloc_frontier") is (owner if existing == "owner" else None)


@pytest.mark.parametrize("change", ["store", "rebind", "reset"])
def test_dynamic_device_frontier_disables_after_layout_mutation(change):
    from nebula.integrations.sglang.cache.picache import LRUStrategy
    from .test_picache_hit_progress import _cache, _entry

    pic = _cache()
    pic.eviction_strategy = LRUStrategy()
    pic._pic_residency_deltas = {}
    for age, key in enumerate((b"a", b"b", b"c")):
        _entry(pic, key, age=age)
    uni = UniCache.__new__(UniCache)
    uni.pic, uni.radix = pic, _FakeEvictCache([])
    uni._evict_policy, uni._dynamic_cache_p, uni._evict_chunk = "dynamic-cache", 0.5, 1
    scans, changed = [], []
    original_scan = pic._device_entries

    def evict(cache, params):
        result = cache.evict(params)
        if not changed:
            if change == "store":
                _entry(pic, b"new", age=-1)
            elif change == "rebind":
                entry = next(iter(pic._entries.values()))
                pic._set_device_slots(entry, torch.tensor([99, 100]), None)
            else:
                pic.reset()
            assert pic._pic_evict_frontier["disabled"]
            changed.append(True)
            pic._device_entries = lambda **kwargs: scans.append(True) or original_scan(**kwargs)
        return result

    uni._evict_global_lru(
        EvictParams(num_tokens=8), evict,
        lambda cache, params: cache.peek_oldest_evictable(params), sizes=[[0, 0, 0], [6, 0, 0]],
    )
    assert scans and "_pic_evict_frontier" not in pic.__dict__


@pytest.mark.parametrize("excluded", ["host", "global", "mamba", "swa", "host_cache", "fifo"])
def test_dynamic_device_frontier_keeps_unproved_paths_outside_scope(excluded):
    from nebula.integrations.sglang.cache.picache import LRUStrategy
    from sglang.srt.mem_cache.evict_policy import FIFOStrategy
    from sglang.srt.mem_cache.base_prefix_cache import EvictResult
    from .test_picache_hit_progress import _cache, _entry

    pic = _cache()
    pic.eviction_strategy = FIFOStrategy() if excluded == "fifo" else LRUStrategy()
    _entry(pic, b"pic")
    if excluded == "host_cache":
        pic._hicache_controller = object()
    uni = UniCache.__new__(UniCache)
    uni.pic, uni.radix = pic, _FakeEvictCache([])
    uni._evict_policy, uni._dynamic_cache_p, uni._evict_chunk = "dynamic-cache", 0.5, 1
    params = EvictParams(num_tokens=1, mamba_num=int(excluded == "mamba"),
                         swa_num_tokens=int(excluded == "swa"))

    def evict(cache, budget):
        assert "_pic_evict_frontier" not in pic.__dict__
        return EvictResult(num_tokens_evicted=budget.num_tokens,
                           swa_num_tokens_evicted=budget.swa_num_tokens,
                           mamba_num_evicted=budget.mamba_num)

    uni._evict_global_lru(
        params, evict, lambda cache, params: 0,
        sizes=None if excluded == "global" else [[1, 0, 1], [2, 0, 1]], host=excluded == "host",
    )
    assert "_pic_evict_frontier" not in pic.__dict__


def test_dynamic_cache_eligibility_keeps_host_global_and_multi_resource_peeks():
    for host, policy, budget in (
        (True, "dynamic-cache", EvictParams(num_tokens=1)),
        (False, "global_lru", EvictParams(num_tokens=1)),
        (False, "dynamic-cache", EvictParams(num_tokens=1, mamba_num=1)),
        (False, "dynamic-cache", EvictParams(num_tokens=1, swa_num_tokens=1)),
    ):
        uni = _make_unicache_over_shared_pool()
        _seed_two_indices_with_ages(uni)
        uni._evict_policy, uni._dynamic_cache_p = policy, 0.5
        uni._dynamic_cache_sizes = lambda host: [[1, 0, 0], [1, 0, 0]]
        peeks = []

        def unexpected(params):
            raise AssertionError("eligibility shortcut crossed its device full-token scope")

        def peek(cache, params):
            peeks.append(cache)
            return cache.peek_oldest_evictable(params)

        uni.pic.has_evictable_device = unexpected
        uni._evict_dispatch(budget, lambda cache, params: cache.evict(params), peek, host=host)
        assert uni.pic in peeks


def test_dynamic_cache_host_backup_pass_uses_host_occupancy():
    uni = _make_unicache_over_shared_pool()
    _seed_two_indices_with_ages(uni)
    uni._evict_policy, uni._dynamic_cache_p = "dynamic-cache", 0.5
    uni._host_device_evict_first = True
    tiers = []
    uni._dynamic_cache_sizes = lambda host: tiers.append(host) or [[1, 0, 0], [1, 0, 0]]
    for cache in (uni.radix, uni.pic):
        cache.evict_host = cache.evict
        cache.peek_oldest_evictable_host = cache.peek_oldest_evictable
    uni.evict_host(EvictParams(num_tokens=1))
    assert tiers and all(tiers)


def test_dynamic_cache_partition_validation_and_soft_eviction():
    uni = _make_unicache_over_shared_pool()
    uni._evict_policy = "dynamic-cache"
    _seed_two_indices_with_ages(uni)
    # The shared native loop must prefer the over-share class, even when the
    # other class is older. Common backup eligibility applies before this choice;
    # a locked/empty class still falls back.
    uni._dynamic_cache_sizes = lambda host: [[1, 0, 0], [1, 0, 0]]
    assert uni.set_cache_partition(0.25, 10)
    for p, version in [
        (0.9, 9),
        (float("nan"), 11),
        (1.1, 11),
        (True, 11),
        (0.5, True),
        (10**1000, 11),
    ]:
        assert not uni.set_cache_partition(p, version)
    assert uni._dynamic_cache_p == 0.25
    assert uni.set_cache_partition(0.25, 10)  # retransmission is idempotent
    assert not uni.set_cache_partition(0.75, 10)
    uni.evict(EvictParams(num_tokens=1))
    assert uni.radix.evicted == ["radix_e"] and uni.pic.evicted == []
    uni.evict(EvictParams(num_tokens=1))
    assert uni.pic.evicted == ["pic_e"]

    uni = _make_unicache_over_shared_pool()
    uni._evict_policy = "dynamic-cache"
    _seed_two_indices_with_ages(uni)
    uni._dynamic_cache_sizes = lambda host: [[1, 0, 0], [1, 0, 0]]
    assert uni.set_cache_partition(0.75, 1)
    # Host arbitration uses the same percentage and native host victim methods.
    uni.radix.evict_host = uni.radix.evict
    uni.pic.evict_host = uni.pic.evict
    uni.radix.peek_oldest_evictable_host = uni.radix.peek_oldest_evictable
    uni.pic.peek_oldest_evictable_host = uni.pic.peek_oldest_evictable
    uni.evict_host(EvictParams(num_tokens=1))
    assert uni.pic.evicted == ["pic_e"] and uni.radix.evicted == []


def test_dynamic_cache_ownership_counts_backups_and_preserves_native_dimensions():
    from sglang.srt.mem_cache.unified_cache.components import ComponentType as CT
    from sglang.srt.mem_cache.unified_radix_cache import UnifiedTreeNode

    uni = _make_unicache_over_shared_pool()
    uni.radix.tree_core = SimpleNamespace(
        component_evictable_size=lambda ct: {CT.FULL: 4, CT.MAMBA: 1}.get(ct, 0),
        component_protected_size=lambda ct: {CT.FULL: 8, CT.MAMBA: 2}.get(ct, 0),
    )
    root = UnifiedTreeNode((CT.FULL, CT.MAMBA))
    node = UnifiedTreeNode((CT.FULL, CT.MAMBA))
    root.children["child"] = node
    node.parent = root
    node.component_data[CT.FULL].host_value = torch.arange(12)
    node.component_data[CT.MAMBA].host_value = torch.tensor([2])
    uni.radix.root_node = root
    pic = _make_empty_picache()
    entry = _insert_one_segment(pic, b"both")
    entry.host_value = torch.arange(5)
    entry.mamba_host_value = 3
    entry.lock_ref = 1  # protected residency still occupies space
    uni.pic._entries = pic._entries
    assert uni._dynamic_cache_sizes(False) == [[12, 0, 3], [1, 0, 1]]
    assert uni._dynamic_cache_sizes(True) == [[12, 0, 1], [5, 0, 1]]


def test_dynamic_device_census_matches_full_residency_lifecycle():
    from nebula.integrations.sglang.cache.picache import acquire_segment_lock, release_segment_lock
    from .test_picache_hit_progress import _cache, _entry

    pic = _cache()
    pic.mamba_pool = None
    uni = UniCache.__new__(UniCache)
    uni.pic, uni.radix = pic, _FakeEvictCache([])
    uni.radix.tree_core = SimpleNamespace(
        component_evictable_size=lambda ct: 0,
        component_protected_size=lambda ct: 0,
    )

    def check():
        full = sum(e.full_kv_slots.numel() for e in pic._entries.values()
                   if e.full_kv_slots is not None)
        states = sum(e.mamba_state_slot is not None for e in pic._entries.values())
        assert uni._dynamic_cache_sizes(False) == [[0, 0, 0], [full, 0, states]]
        assert pic.total_size() == full

    host = _entry(pic, b"host", host=True)
    pic._set_device_slots(host, None, 7)
    assert uni._dynamic_cache_sizes(False)[1] == [0, 0, 1]
    check()
    pic._set_device_slots(host, None, None)
    source = _entry(pic, b"source")
    replica = _entry(pic, b"replica")
    replica.is_replica = True
    transient = _entry(pic, b"transient", transient=True)
    acquire_segment_lock(pic, source)
    pic._pic_hit_progress.pins[id(transient)] = 1
    pic._pic_pending[-1] = (replica, "load", None)
    check()
    pic._set_device_slots(source, torch.arange(3), 7)
    assert uni._dynamic_cache_sizes(False)[1] == [7, 0, 1]
    check()
    _entry(pic, b"source")  # Replacement excludes the stale locked identity.
    release_segment_lock(pic, source)
    check()
    pic._set_device_slots(host, None, 7)  # State-only entries remain counted.
    assert uni._dynamic_cache_sizes(False)[1] == [6, 0, 1]
    check()
    pic._set_device_slots(host, torch.arange(4), 7)
    pic._pic_pending[-2] = (host, "early_load", None)
    host.full_kv_slots.add_(100)  # Slot IDs can change without changing occupancy.
    check()
    pic._pic_pending.clear()
    assert pic._drop_entry(replica)[0] == 2
    check()
    pic._set_device_slots(host, None, None)
    check()
    pic._pic_hit_progress.pins.clear()
    pic._pic_residency_deltas = {}
    pic.reset()
    check()


def test_dynamic_device_census_does_not_query_full_tensor_numel(monkeypatch):
    from .test_picache_hit_progress import _cache, _entry

    pic = _cache()
    entry = _entry(pic, b"source")
    pic._set_device_slots(entry, torch.arange(3), 7)
    pic.mamba_pool = None
    uni = UniCache.__new__(UniCache)
    uni.pic = pic
    uni.radix = SimpleNamespace(tree_core=SimpleNamespace(
        component_evictable_size=lambda ct: 0,
        component_protected_size=lambda ct: 0,
    ))

    def unexpected(*args):
        raise AssertionError("device census must reuse the existing FULL total")

    monkeypatch.setattr(torch.Tensor, "numel", unexpected)
    assert uni._dynamic_cache_sizes(False) == [[0, 0, 0], [3, 0, 1]]


@pytest.mark.parametrize("mode", ["host", "subclass", "duck"])
def test_dynamic_census_fallback_preserves_entry_scan(mode):
    from nebula.integrations.sglang.cache.picache import PICache
    from .test_picache_hit_progress import _cache, _entry

    pic = _cache()
    entry = _entry(pic, b"source")
    pic._set_device_slots(entry, torch.arange(3), 7)
    entry.host_value, entry.mamba_host_value = torch.arange(5), 8
    if mode == "subclass":
        class DerivedPICache(PICache):
            pass

        derived = DerivedPICache.__new__(DerivedPICache)
        derived.__dict__.update(pic.__dict__)
        pic = derived
    elif mode == "duck":
        pic = SimpleNamespace(_entries=pic._entries)

    def unexpected():
        raise AssertionError("fallback must scan entries")

    pic.total_size = unexpected
    uni = UniCache.__new__(UniCache)
    uni.pic = pic
    uni.radix = SimpleNamespace(
        tree_core=SimpleNamespace(component_evictable_size=lambda ct: 0,
                                  component_protected_size=lambda ct: 0),
        root_node=SimpleNamespace(children={}),
    )
    assert uni._dynamic_cache_sizes(mode == "host") == [
        [0, 0, 0], [5 if mode == "host" else 3, 0, 1]
    ]


def test_dynamic_cache_mamba_share_tracks_actual_release_and_scheduler_updates():
    from sglang.srt.managers.io_struct import SetInternalStateReq
    from sglang.srt.managers.scheduler import Scheduler
    from sglang.srt.mem_cache.base_prefix_cache import EvictResult

    uni = _make_unicache_over_shared_pool()
    uni._evict_policy = "dynamic-cache"
    scheduler = object.__new__(Scheduler)
    scheduler.tree_cache = uni
    req = SetInternalStateReq(
        server_args={"pic_cache_partition": {"p": 0.5, "version": 2}}
    )
    assert scheduler.set_internal_state(req).updated
    req.server_args["pic_cache_partition"]["version"] = 1
    assert not scheduler.set_internal_state(req).updated
    calls = []

    def evict(cache, params):
        calls.append("pc" if cache is uni.radix else "pic")
        return EvictResult(num_tokens_evicted=4, mamba_num_evicted=1)

    uni._evict_global_lru(
        EvictParams(num_tokens=1, mamba_num=3),
        evict,
        lambda c, p: 0,
        sizes=[[12, 0, 3], [400, 0, 1]],
    )
    assert calls == ["pc", "pc", "pic"]


@pytest.mark.parametrize("phase2_depth, source", [(0, None), (3, 999)])
def test_phase2_unusable_checkpoint_restores_pic_abort_ownership(
    monkeypatch, phase2_depth, source,
):
    # The first probe can hit h(10), while its segment-aligned truncation at
    # b=8 only has h(3), or no state. Neither state can represent seg0 [0,8).
    radix = _FakeRadix(p=10, mamba_node=10, slots=torch.arange(10))
    native_match = radix.match_prefix
    req = _req([(0, 3), (3, 8), (8, 12)])
    req.kv.mamba_pool_idx = torch.tensor(77)
    req.kv.mamba_needs_clear = True
    req.uni_used_radix = True
    req.uni_needs_seg0_loadback = True

    def match(params):
        if not params.cow_mamba:
            return native_match(params)
        radix.cow_flags.append(True)
        if source is not None:
            params.req.kv.mamba_cow_src_index = torch.tensor([source])
            params.req.kv.mamba_needs_clear = False
        return MatchResult(phase2_depth, "shallow", "shallow", "shallow")

    monkeypatch.setattr(radix, "match_prefix", match)
    pic = _FakePic()
    comp = UniCache(radix=radix, pic=pic)
    res = comp.match_prefix(MatchPrefixParams(key=None, req=req))
    assert res is pic.last_match
    assert res.last_device_node is res.best_match_node is res.last_host_node is None
    assert req.pic_segments == [(0, 3), (3, 8), (8, 12)]
    assert req.uni_radix_prefix_len == 0
    assert req.uni_used_radix is False
    assert req.uni_needs_seg0_loadback is False
    assert req.kv.mamba_cow_src_index is None
    assert req.kv.mamba_needs_clear is True
    assert req.kv.mamba_pool_idx.item() == 77  # Native owns this request slot.

    # Exercise the actual post-allocation protection used by abort release.
    import nebula.integrations.sglang.cache.allocation as storage
    from nebula.integrations.sglang.cache.picache import PICache
    monkeypatch.setattr(storage, "alloc_for_extend", lambda batch: None)
    pic._active_kv_reqs = {}
    PICache.alloc_for_extend(pic, SimpleNamespace(reqs=[req], seq_lens_cpu=torch.tensor([12])))
    assert req.kv.cache_protected_len == 0
    assert req.kv.kv_allocated_len == 12
    assert req.kv.kv_committed_len == 12



def test_prefix_fold_preserves_query_cacheability_in_match_and_forward():
    from nebula.integrations.sglang.cache.picache import pic_global_segments

    class FlagAwarePic(_FakePic):
        def match_prefix(self, params):
            assert params.req.pic_segments == [(5, 8), (8, 12)]
            assert params.req.pic_segment_cacheable == [True, False]
            return super().match_prefix(params)

    req = _req([(0, 3), (3, 5), (5, 8), (8, 12)])
    req.pic_segment_cacheable = [True, True, True, False]
    comp = UniCache(_FakeRadix(5, 5, torch.arange(5)), FlagAwarePic())
    comp.match_prefix(MatchPrefixParams(key=None, req=req))
    assert req.pic_segments == [(0, 5), (5, 8), (8, 12)]
    assert req.pic_segment_cacheable == [True, True, False]
    assert pic_global_segments(req) == {(8, 12)}



def test_prefix_fold_keeps_none_flags_unchanged():
    req = _req([(0, 3), (3, 5), (5, 8), (8, 12)])
    req.pic_segment_cacheable = None
    comp = UniCache(_FakeRadix(5, 5, torch.arange(5)), _FakePic())
    comp.match_prefix(MatchPrefixParams(key=None, req=req))
    assert req.pic_segment_cacheable is None


@pytest.mark.parametrize("case", ["stored", "no_value", "failed", "declined", "no_meta", "wrong_end", "duplicate", "not_ready", "scatter"])
def test_mamba_checkpoint_store_reports_only_committed_home_identity(monkeypatch, case):
    from nebula.integrations.sglang.cache.radix import UniCacheMambaComponent
    from sglang.srt.mem_cache.unified_cache.components.mamba import MambaComponent
    from sglang.srt.mem_cache.unified_cache.unified_tree_core import ComponentType

    native_calls = []
    monkeypatch.setattr(MambaComponent, "cleanup_after_caching_req", lambda *args, **kwargs: native_calls.append(True))
    uni = SimpleNamespace(_pc_checkpoint_stores=[], _pic_residency_deltas={})
    node = SimpleNamespace(component_data={ComponentType.MAMBA: SimpleNamespace(value=object())})
    component = UniCacheMambaComponent.__new__(UniCacheMambaComponent)
    component.cache = SimpleNamespace(_uni_cache=uni, tree_core=SimpleNamespace(node_by_id=lambda node_id: node))
    req = SimpleNamespace(is_pic_combine=True, _pic_cache_feedback_ready=True,
        pic_load_meta={"cache_feedback": {"prefixes": [[101, 4], [202, 8]]}})
    params = SimpleNamespace(key=list(range(8)), mamba_value=object())
    result = SimpleNamespace(last_device_node=3, rotation_tail_declined=False, mamba_exist=False)
    if case == "no_value":
        node.component_data[ComponentType.MAMBA].value = None
    elif case == "failed":
        result = None
    elif case == "declined":
        result.rotation_tail_declined = True
    elif case == "no_meta":
        req.pic_load_meta = None
    elif case == "wrong_end":
        params.key = list(range(7))
    elif case == "duplicate":
        result.mamba_exist = True
    elif case == "not_ready":
        req._pic_cache_feedback_ready = False
    elif case == "scatter":
        req.is_pic_combine = False
    component.cleanup_after_caching_req(req, True, result, params)
    assert native_calls == [True]
    # Net PIC store/remove coalescing must not cancel this historical PC fact.
    uni._pic_residency_deltas.clear()
    if case == "stored":
        assert [(e.op, e.seg_token_hash) for e in uni._pc_checkpoint_stores] == [("pc_checkpoint_store", 202)]
    else:
        assert uni._pc_checkpoint_stores == []


def test_request_end_checkpoint_seeds_native_keep_slot(monkeypatch):
    from nebula.integrations.sglang.cache.radix import UniCacheMambaComponent
    from sglang.srt.mem_cache.unified_cache.components.mamba import MambaComponent

    copies = []
    pool = SimpleNamespace(
        get_mamba_ping_pong_keep_idx=lambda req: 0,
        mamba_pool=SimpleNamespace(copy_from=lambda src, dst: copies.append((src.tolist(), dst.tolist()))),
    )
    component = UniCacheMambaComponent.__new__(UniCacheMambaComponent)
    component.cache = SimpleNamespace(enable_mamba_extra_buffer=True, req_to_token_pool=pool)
    req = SimpleNamespace(kv=SimpleNamespace(
        mamba_pool_idx=torch.tensor(1), mamba_ping_pong_track_buffer=torch.tensor([5, 6]),
        mamba_last_track_seqlen=0,
    ))
    monkeypatch.setattr(MambaComponent, "prepare_for_caching_req",
        lambda self, req, params, length, finished: req.kv.mamba_last_track_seqlen)
    assert component.prepare_for_caching_req(req, SimpleNamespace(), 12, True) == 12
    assert copies == [([1], [5])]


@pytest.mark.parametrize('segments,flags,roles,expected,expected_roles', [
    ([(0,12)],[False],['query'],[(0,5),(5,12)],['system','query']),
    ([(0,7),(7,9),(9,12)],[False,True,False],['system','chunk','query'],
     [(0,5),(5,7),(7,9),(9,12)],['system','global','chunk','query']),
])
def test_prefix_cache_can_cut_inside_global_without_discarding_its_suffix(segments,flags,roles,expected,expected_roles):
    req = _req(segments)
    req.pic_segment_cacheable = flags
    req.pic_segment_roles = roles
    comp = UniCache(_FakeRadix(5,5,torch.arange(5)),_FakePic())
    comp.match_prefix(MatchPrefixParams(key=None,req=req))
    assert req.uni_radix_prefix_len == 5
    assert req.pic_segments == expected
    assert req.pic_segment_roles == expected_roles
    assert req.pic_prebase_segments == segments
    assert req.pic_prebase_cacheable == flags
    assert req.pic_segment_cacheable[1] is False


def _early_pc_fixture(monkeypatch):
    from sglang.srt.mem_cache.memory_pool import MHATokenToKVPool, UnquantizedKVCacheMethod
    from sglang.srt.mem_cache.unified_cache.components import ComponentType
    monkeypatch.setattr('sglang.srt.runtime_context.get_parallel', lambda: SimpleNamespace(
        tp_size=1, pp_size=1, attn_cp_size=1, attn_dcp_size=1))
    monkeypatch.delenv('SGLANG_RADIX_FORCE_MISS', raising=False)
    radix, pic = _RecordingCache('radix'), _RecordingCache('pic')
    pic.mamba_allocator = None
    pic.algorithm = SimpleNamespace(name='epic', settings=SimpleNamespace(
        correction_kind='range', recompute_positions=False, has_recompute_budget=False,
        dummy_tokens=0, dummy_content=None))
    pic.dummy_token_ids = ()
    pic.req_to_token_pool.mamba_allocator = None
    radix.tree_components = (ComponentType.FULL,)
    radix.tree_core = SimpleNamespace(match_full_device_prefix=lambda key:(min(len(key),4),'pc',4))
    from sglang.srt.mem_cache.base_prefix_cache import IncLockRefResult
    radix.inc_host_lock_ref = lambda node: IncLockRefResult()
    radix.dec_host_lock_ref = lambda *args: None
    pool = object.__new__(MHATokenToKVPool)
    pool.kv_cache_layout = 'nhd'
    pool.quant_method = UnquantizedKVCacheMethod()
    pool.dtype = torch.bfloat16
    pic.token_to_kv_pool_allocator.get_kvcache = lambda: pool
    cache = UniCache(radix, pic)
    radix.match_prefix = lambda params: MatchResult(
        0 if len(params.key) == 0 else 4, 'pc', 'pc', 'pc')
    req = _Req(rid="early-pc-fixture", origin_input_ids=[1,2,3,4,5], output_ids=[], extra_key=None,
        cache_salt=None, pic_segments=[(0,2),(2,4),(4,5)],
        pic_segment_cacheable=[True,True,False], pic_segment_roles=None,
        pic_combine=[dict(room=7,seg_index=0),dict(room=7,seg_index=1)],
        positional_embed_overrides=None, is_retracted=False, lock=None,
        _compute_max_prefix_len=lambda n:n-1)
    return cache, req


def test_early_pc_no_token_releases_pin_and_admission_relocks(monkeypatch):
    from nebula.integrations.sglang.transfer.scatter_xfer import release_combine_holds
    cache,req = _early_pc_fixture(monkeypatch)
    assert hasattr(cache, 'pin_combine_prefix')
    assert cache.pin_combine_prefix(req)
    assert req._pic_early_pc_keys == {(7,0),(7,1)}
    assert cache.radix.calls == ['inc']
    cache.pic._entries = {}
    from nebula.integrations.sglang.serving.admission import NebulaPrefillAdder
    scheduler = SimpleNamespace(tree_cache=cache, waiting_queue=[req], forward_ct=1)
    cache._pic_scheduler = lambda: scheduler
    req.is_pic_combine = True
    adder = object.__new__(NebulaPrefillAdder)
    adder.tree_cache, adder.can_run_list = cache, []
    adder._release_waiting_combine_holds(req)
    assert cache.radix.calls == ['inc','dec']
    assert not getattr(req,'_pic_early_pc_lock',None)
    req.last_node = 'pc'
    lock = cache.lock_request(req)
    assert cache.radix.calls == ['inc','dec','inc']
    assert not getattr(req,'_pic_early_pc_lock',None)
    cache.unlock(lock)
    assert cache.radix.calls == ['inc','dec','inc','dec']


def test_early_pc_force_miss_becomes_actual_cold_segments(monkeypatch):
    from nebula.integrations.sglang.serving.request import apply_cache_match
    from sglang.srt.mem_cache.radix_cache import RadixKey
    cache,req = _early_pc_fixture(monkeypatch)
    assert hasattr(cache, 'pin_combine_prefix')
    assert cache.pin_combine_prefix(req)
    cache.pic.match_prefix = _FakePic().match_prefix
    req.is_pic_combine = True
    req._pic_recompute_segments = {1}
    result = cache.match_prefix(MatchPrefixParams(key=RadixKey(req.origin_input_ids),req=req))
    apply_cache_match(req,result)
    assert req.uni_radix_prefix_len == 0
    assert req.pic_miss_segments == [(0,2),(2,4),(4,5)]
    assert req.pic_miss_token_positions.tolist() == [0,1,2,3,4]
    assert not getattr(req,'_pic_early_pc_lock',None)
    assert cache.radix.calls.count('inc') == cache.radix.calls.count('dec') == 2


def test_early_pc_abort_releases_pin_once_without_prealloc(monkeypatch):
    from nebula.integrations.sglang.transfer.scatter_xfer import cleanup_aborted_combine
    cache,req = _early_pc_fixture(monkeypatch)
    assert hasattr(cache, 'pin_combine_prefix')
    assert cache.pin_combine_prefix(req)
    scheduler = SimpleNamespace(tree_cache=cache)
    cleanup_aborted_combine(scheduler,req)
    cleanup_aborted_combine(scheduler,req)
    assert cache.radix.calls == ['inc','dec']


@pytest.mark.parametrize('case',['host','hybrid','retract','force','tp','dummy'])
def test_early_pc_unsupported_paths_keep_original_behavior(monkeypatch,case):
    cache,req = _early_pc_fixture(monkeypatch)
    if case == 'host':
        cache.radix.tree_core.match_full_device_prefix = lambda key:(0,'pc',0)
    elif case == 'hybrid':
        cache.pic.mamba_allocator = object()
    elif case == 'retract':
        req.is_retracted = True
    elif case == 'force':
        monkeypatch.setenv('SGLANG_RADIX_FORCE_MISS','1')
    elif case == 'tp':
        monkeypatch.setattr('sglang.srt.runtime_context.get_parallel',lambda:SimpleNamespace(
            tp_size=2,pp_size=1,attn_cp_size=1,attn_dcp_size=1))
    else:
        cache.pic.algorithm.settings.dummy_tokens = 4
    before = list(req.pic_segments), list(req.pic_combine)
    assert not cache.pin_combine_prefix(req)
    assert (req.pic_segments,req.pic_combine) == before
    assert cache.radix.calls == []


def test_early_pc_prealloc_exception_releases_pin(monkeypatch):
    from nebula.integrations.sglang.serving.scheduler import NebulaSchedulerMixin
    from nebula.integrations.sglang.transfer import scatter_xfer as sx
    cache,req = _early_pc_fixture(monkeypatch)
    monkeypatch.setattr(sx,'_attn_tp_gt1',lambda scheduler:False)
    def fail(*args):
        raise RuntimeError('prealloc failed')
    monkeypatch.setattr(sx,'prealloc_and_push_handles',fail)
    scheduler = object.__new__(NebulaSchedulerMixin)
    scheduler.tree_cache = cache
    with pytest.raises(RuntimeError,match='prealloc failed'):
        scheduler._pic_park_combine_until_ready(req)
    assert cache.radix.calls == ['inc','dec']
    assert not getattr(req,'_pic_early_pc_lock',None)


def test_early_pc_park_timeout_releases_pin_and_replies_once(monkeypatch):
    from nebula.integrations.sglang.transfer import scatter_xfer as sx
    cache,req = _early_pc_fixture(monkeypatch)
    assert cache.pin_combine_prefix(req)
    replies = []
    scheduler = SimpleNamespace(tree_cache=cache, ipc_channels=SimpleNamespace(
        send_to_tokenizer=SimpleNamespace(send_output=lambda *args:replies.append(args))))
    entry = {'req':req}
    parked = [entry]
    abort = SimpleNamespace(abort_message='timeout')
    sx._abort_parked_entry(scheduler,parked,entry,abort)
    sx._abort_parked_entry(scheduler,parked,entry,abort)
    assert parked == [] and len(replies) == 1
    assert cache.radix.calls == ['inc','dec']


def test_early_pc_probe_never_calls_normal_radix_match(monkeypatch):
    cache,req = _early_pc_fixture(monkeypatch)
    monkeypatch.setattr(cache.radix,'match_prefix',lambda *args:pytest.fail('normal match touched PC policy'))
    assert cache.pin_combine_prefix(req)
    cache.release_combine_prefix(req)
    assert cache.radix.calls == ['inc','dec']


@pytest.mark.parametrize('flags_none',[False,True])
def test_early_pc_native_probe_keeps_tree_topology_and_recency(monkeypatch,flags_none):
    from array import array
    from sglang.srt.mem_cache.base_prefix_cache import InsertParams
    from sglang.srt.mem_cache.cache_init_params import CacheInitParams
    from sglang.srt.mem_cache.radix_cache import RadixKey
    from sglang.srt.mem_cache.unified_radix_cache import UnifiedRadixCache
    from sglang.srt.mem_cache.unified_cache.components import ComponentType
    cache,req = _early_pc_fixture(monkeypatch)
    monkeypatch.setenv('SGLANG_UNIFIED_RADIX_TREE_CORE_BACKEND','python')
    radix = UnifiedRadixCache(CacheInitParams(
        req_to_token_pool=cache.req_to_token_pool,
        token_to_kv_pool_allocator=cache.token_to_kv_pool_allocator,
        page_size=1,disable=False,tree_components=(ComponentType.FULL,)))
    cache.radix = radix
    from nebula.integrations.sglang.cache.prefix_keys import scope_request_tokens,ScopedTokens
    if flags_none:
        req.origin_input_ids = array("q",req.origin_input_ids)
        req.pic_segment_cacheable = None
        req._compute_max_prefix_len = lambda n:3
    else:
        scope_request_tokens(req,cache.pic.algorithm,dummy_ids=())
    # Reuse the CPU fixture's slots with a real native tree, including a longer edge.
    key = RadixKey(ScopedTokens(req.origin_input_ids).cache_concat([6,7]))
    radix.insert(InsertParams(key=key,value=torch.arange(7)))
    core=radix.tree_core
    def snapshot():
        return [(n.id,n.parent.id if n.parent else None,tuple(n.children),len(n.key),n.last_access_time)
                for n in core._node_arena.values()]
    before=snapshot()
    lru={kind:tuple(lst.cache) for kind,lst in core.lru_lists.items()}
    monkeypatch.setattr(radix,'match_prefix',lambda *args:pytest.fail('normal match touched PC policy'))
    assert cache.pin_combine_prefix(req)
    assert req._pic_early_pc_keys == ({(7,0)} if flags_none else {(7,0),(7,1)})
    cache.release_combine_prefix(req)
    assert snapshot() == before
    assert {kind:tuple(lst.cache) for kind,lst in core.lru_lists.items()} == lru


@pytest.mark.parametrize('waiting_count', [1, 2])
def test_early_pc_partial_edge_hands_lock_to_exact_match_before_budget(monkeypatch, waiting_count):
    from copy import copy
    from sglang.srt.mem_cache.base_prefix_cache import InsertParams
    from sglang.srt.mem_cache.cache_init_params import CacheInitParams
    from sglang.srt.mem_cache.radix_cache import RadixKey
    from sglang.srt.mem_cache.unified_radix_cache import UnifiedRadixCache
    from sglang.srt.mem_cache.unified_cache.components import ComponentType
    from nebula.integrations.sglang.cache.picache import PICache
    from nebula.integrations.sglang.cache.prefix_keys import scope_request_tokens, ScopedTokens

    cache, req = _early_pc_fixture(monkeypatch)
    monkeypatch.setenv('SGLANG_UNIFIED_RADIX_TREE_CORE_BACKEND', 'python')
    freed = []
    allocator = cache.token_to_kv_pool_allocator
    allocator.free = lambda slots: freed.extend(slots.tolist())
    allocator.free_segment = lambda slots, start_pos: allocator.free(slots[start_pos:])
    allocator.available_size = lambda: len(freed)
    radix = UnifiedRadixCache(CacheInitParams(
        req_to_token_pool=cache.req_to_token_pool,
        token_to_kv_pool_allocator=allocator, page_size=1, disable=False,
        tree_components=(ComponentType.FULL,)))
    cache.radix = radix
    cache.pic.temporary_match_lock = lambda r: PICache.temporary_match_lock(cache.pic, r)
    cache.pic.unlock = lambda lock: PICache.unlock(cache.pic, lock)
    scope_request_tokens(req, cache.pic.algorithm, dummy_ids=())
    key = RadixKey(ScopedTokens(req.origin_input_ids).cache_concat([6, 7, 8, 9]))
    radix.insert(InsertParams(key=key, value=torch.arange(9)))
    matched, _, pinned = radix.tree_core.match_full_device_prefix(key[:4])
    assert (matched, pinned) == (4, 9)
    other = copy(req)
    other.rid = 'second-waiting-combine'
    other.pic_combine = [dict(room=8, seg_index=0), dict(room=8, seg_index=1)]
    other.last_node = None
    assert cache.pin_combine_prefix(req)
    if waiting_count == 2:
        assert cache.pin_combine_prefix(other)
    assert radix.evictable_size() == 0
    result = radix.match_prefix(MatchPrefixParams(key=key[:4]))
    assert result.device_prefix_len == 4
    req.last_node = result.last_device_node

    temporary = cache.temporary_match_lock(req)
    if waiting_count == 2:
        # A later FIFO request has not matched yet and still pins the deep
        # child. The existing NO_TOKEN cleanup must release all waiting holds.
        assert allocator.available_size() + radix.evictable_size() == 0
        cache.unlock(temporary)
        cache.pic._entries = {}
        req.is_pic_combine = other.is_pic_combine = True
        scheduler = SimpleNamespace(tree_cache=cache, waiting_queue=[req, other], forward_ct=1)
        cache._pic_scheduler = lambda: scheduler
        from nebula.integrations.sglang.serving.admission import NebulaPrefillAdder
        adder = object.__new__(NebulaPrefillAdder)
        adder.tree_cache, adder.can_run_list = cache, []
        adder._release_waiting_combine_holds(req)
        assert other.last_node is None  # It never needed its own admission turn.
        temporary = cache.temporary_match_lock(req)
    try:
        # The 4-token match stays pinned; its unused 5-token suffix must fund
        # the existing admission budget (free=0, need=2) in this same attempt.
        assert allocator.available_size() == 0
        assert allocator.available_size() + radix.evictable_size() >= 2
        radix.evict(EvictParams(num_tokens=2))
        assert freed == [4, 5, 6, 7, 8]
        assert allocator.available_size() >= 2
        assert radix.path_device_indices(req.last_node).tolist() == [0, 1, 2, 3]
    finally:
        cache.unlock(temporary)
    cache.release_combine_prefix(req)
    assert radix.evictable_size() == 4


@pytest.mark.parametrize('failure', ['acquire', 'handoff'])
def test_early_pc_temporary_lock_failure_balances_both_receipts(monkeypatch, failure):
    from nebula.integrations.sglang.cache.picache import PICache
    cache, req = _early_pc_fixture(monkeypatch)
    assert cache.pin_combine_prefix(req)
    req.last_node = 'pc'
    cache.pic.temporary_match_lock = lambda r: PICache.temporary_match_lock(cache.pic, r)
    cache.pic.unlock = lambda lock: PICache.unlock(cache.pic, lock)
    release = cache.release_combine_prefix
    def fail(*args):
        if failure == 'handoff':
            release(req)
        raise RuntimeError('lock transition failed')
    if failure == 'acquire':
        monkeypatch.setattr(cache.radix, 'lock', fail)
    else:
        monkeypatch.setattr(cache, 'release_combine_prefix', fail)
    with pytest.raises(RuntimeError, match='lock transition failed'):
        cache.temporary_match_lock(req)
    if failure == 'acquire':
        assert cache.radix.calls == ['inc']
        release(req)
        assert cache.radix.calls == ['inc', 'dec']
    else:
        assert cache.radix.calls == ['inc', 'inc', 'dec', 'dec']
        release(req)  # Both receipt releases remain idempotent.
        assert cache.radix.calls == ['inc', 'inc', 'dec', 'dec']


def test_early_pc_parked_pin_falls_back_without_touching_other_remote_buffer(monkeypatch):
    from sglang.srt.mem_cache.base_prefix_cache import InsertParams
    from sglang.srt.mem_cache.cache_init_params import CacheInitParams
    from sglang.srt.mem_cache.radix_cache import RadixKey
    from sglang.srt.mem_cache.unified_radix_cache import UnifiedRadixCache
    from sglang.srt.mem_cache.unified_cache.components import ComponentType
    from nebula.integrations.sglang.cache.prefix_keys import scope_request_tokens, ScopedTokens
    from nebula.integrations.sglang.serving.admission import NebulaPrefillAdder
    from nebula.integrations.sglang.transfer.scatter_xfer import combine_gate_hashes

    cache, req = _early_pc_fixture(monkeypatch)
    monkeypatch.setenv('SGLANG_UNIFIED_RADIX_TREE_CORE_BACKEND', 'python')
    req.origin_input_ids = [1, 2, 3, 4, 5, 6, 7]
    req._compute_max_prefix_len = lambda n: 4
    req.pic_segments = [(0, 2), (2, 4), (4, 6), (6, 7)]
    req.pic_segment_cacheable = [True, True, True, False]
    remote_leg = dict(room=7, seg_index=2)
    req.pic_combine.append(remote_leg)
    req._pic_combine_seg_hashes = {0: b'pc0', 1: b'pc1', 2: b'remote'}
    # Capacity12: native PC owns9, a real destination reservation owns2,
    # leaving one free slot for a waiting cold source that needs two.
    free = [11]
    allocator = cache.token_to_kv_pool_allocator
    allocator.free = lambda slots: free.extend(slots.tolist())
    allocator.free_segment = lambda slots, start_pos: allocator.free(slots[start_pos:])
    allocator.available_size = lambda: len(free)
    radix = UnifiedRadixCache(CacheInitParams(
        req_to_token_pool=cache.req_to_token_pool,
        token_to_kv_pool_allocator=allocator, page_size=1, disable=False,
        tree_components=(ComponentType.FULL,)))
    cache.radix = radix
    scope_request_tokens(req, cache.pic.algorithm, dummy_ids=())
    key = RadixKey(ScopedTokens(req.origin_input_ids).cache_concat([8, 9]))
    radix.insert(InsertParams(key=key, value=torch.arange(9)))
    assert radix.tree_core.match_full_device_prefix(key[:4])[::2] == (4, 9)
    assert cache.pin_combine_prefix(req)
    assert req._pic_early_pc_keys == {(7, 0), (7, 1)}
    entry = dict(req=req, hashes=combine_gate_hashes(req))
    assert entry['hashes'] == [b'remote']
    remote_info = dict(kv_slots=torch.tensor([9, 10]), dma_terminal=False)
    waiting_source = SimpleNamespace(is_pic_combine=False)
    scheduler = SimpleNamespace(tree_cache=cache, waiting_queue=[waiting_source],
        _pic_combine_parked=[entry], _pic_scatter_pending={(7, 2): remote_info})
    cache._pic_scheduler = lambda: scheduler
    adder = object.__new__(NebulaPrefillAdder)
    adder.tree_cache, adder.can_run_list = cache, []
    assert allocator.available_size() + radix.evictable_size() == 1
    adder._release_waiting_combine_holds(waiting_source)
    assert allocator.available_size() + radix.evictable_size() >= 2
    assert req._pic_recompute_segments == {0, 1}
    assert req.pic_combine == [remote_leg] and entry['hashes'] == [b'remote']
    assert scheduler._pic_scatter_pending[(7, 2)] is remote_info
    assert not remote_info.get('aborted', False)
    assert remote_info['kv_slots'].tolist() == [9, 10]
    assert not getattr(req, '_pic_early_pc_lock', None)
    adder._release_waiting_combine_holds(waiting_source)  # Repeated NO_TOKEN is harmless.
    radix.evict(EvictParams(num_tokens=2))
    assert allocator.available_size() >= 2 and not ({9, 10} & set(free))
    assert remote_info['kv_slots'].tolist() == [9, 10]


@pytest.mark.parametrize("policy", ["lru", "lfu"])
@pytest.mark.parametrize("p", [0.0, 0.5, 1.0])
def test_consecutive_device_reclaims_reuse_only_unchanged_order(policy, p):
    from nebula.integrations.sglang.cache.picache import LRUStrategy, LFUStrategy
    from .test_picache_hit_progress import _cache, _entry

    pic = _cache()
    pic.mamba_allocator = None
    pic.eviction_strategy = (LRUStrategy if policy == "lru" else LFUStrategy)()
    entries = [_entry(pic, key, age=i) for i, key in enumerate((b"a", b"b", b"c", b"d", b"e"))]
    uni = UniCache.__new__(UniCache)
    uni.pic, uni.radix = pic, _FakeEvictCache([])
    uni._evict_policy, uni._dynamic_cache_p, uni._evict_chunk = "dynamic-cache", p, 1
    priorities, priority = [], pic.eviction_strategy.get_priority
    pic.eviction_strategy.get_priority = lambda entry: priorities.append(entry.seg_hash) or priority(entry)

    uni._dynamic_cache_sizes = lambda host: [[0, 0, 0], [pic.total_size(), 0, 0]]

    def evict(victim):
        result = uni.evict(EvictParams(num_tokens=1))
        assert result.num_tokens_evicted == 2 and victim.seg_hash not in pic._entries
        assert "_pic_evict_frontier" not in pic.__dict__

    evict(entries[0])
    pic._pic_hit_progress.pins[id(entries[1])] = 1
    evict(entries[2])
    assert len(priorities) == 5
    pic._pic_hit_progress.pins.clear()
    entries[1].last_access_time = 100
    pic._pic_inc_hit_count(entries[1])
    pic._pic_inc_hit_count(entries[1])
    evict(entries[3])
    assert priorities[5:] == [b"b"]
    evict(_entry(pic, b"new", age=0))
    evict(entries[4])
    evict(entries[1])


@pytest.mark.parametrize("policy", ["lru", "lfu"])
def test_incremental_order_across_prealloc_and_admission(policy, monkeypatch):
    from nebula.integrations.sglang.cache.picache import (
        LRUStrategy, LFUStrategy, acquire_segment_lock, release_segment_lock,
    )
    from .test_picache_hit_progress import _cache, _entry

    pic = _cache()
    pic.mamba_allocator = None
    pic.eviction_strategy = (LRUStrategy if policy == "lru" else LFUStrategy)()
    a, b, c = [_entry(pic, key) for key in (b"a", b"b", b"c")]
    params = EvictParams(num_tokens=1)
    pic.evict(params)
    saved = pic._pic_device_order
    assert a.seg_hash not in pic._entries
    _entry(pic, b"d")  # Equal to c, despite a gap in insertion order.
    acquire_segment_lock(pic, b)
    pic._pic_prealloc_frontier = True
    with monkeypatch.context() as patch:
        def reject(entry):
            raise RuntimeError("retire failed")
        patch.setattr(pic._pic_hit_progress, "retire", reject)
        with pytest.raises(RuntimeError, match="retire failed"):
            pic.evict(params)
    assert pic._pic_evict_frontier["heap"] is saved[2] and id(b) in saved[3]
    del pic._pic_evict_frontier, pic._pic_prealloc_frontier
    release_segment_lock(pic, b)
    pic.evict(params)
    assert list(pic._entries) == [b"c", b"d"]
    pic.evict(params)
    assert pic._pic_device_order is saved and list(pic._entries) == [b"d"]
    _entry(pic, b"d")
    assert pic._pic_device_order is None


@pytest.mark.parametrize("policy,p", [
    ("global_lru", 0.5), ("dynamic-cache", 0.0), ("dynamic-cache", 0.5), ("dynamic-cache", 1.0),
])
def test_device_only_elides_empty_backup_passes_not_hit_touches(policy, p):
    from .test_picache_hit_progress import _cache, _entry
    from .test_radix_adapter import FULL, NebulaRadixCache, cache_and_leaves
    from nebula.integrations.sglang.cache.picache import acquire_segment_lock

    def run(device_only):
        uni = UniCache.__new__(UniCache)
        uni.radix, nodes, freed = cache_and_leaves(NebulaRadixCache)
        nodes[1].component_data[FULL].host_value = None
        uni.radix._uni_cache = uni
        uni._backed_evict_first = uni.radix._backed_evict_first = True
        uni._evict_policy, uni._dynamic_cache_p, uni._evict_chunk = policy, p, 1
        uni._device_only_full = device_only
        uni.pic = _cache()
        entry = _entry(uni.pic, b"locked")
        acquire_segment_lock(uni.pic, entry)
        drains = []
        drain = uni.pic._pic_drain_hit_touches

        def observe():
            drains.append(True)
            if len(drains) == 2:
                uni.pic._pic_hit_progress.touches.append((entry, 9))
            drain()

        uni.pic._pic_drain_hit_touches = observe
        budget = EvictParams(num_tokens=1)
        assert len(uni.radix._device_eviction_passes(budget)) == (1 if device_only else 2)
        result = uni.evict(budget)
        assert entry.last_access_time == 9 and entry.hit_count == 2
        assert result.num_tokens_evicted == 1
        return len(drains), uni.pic._pic_hit_progress.snapshot_calls, [v.tolist() for v in freed]

    assert run(True) == run(False)


def test_empty_backup_shortcut_requires_full_only_and_no_controllers():
    uni = _make_unicache_over_shared_pool()
    uni.radix.cache_controller = uni.pic._hicache_controller = None
    budget = EvictParams(num_tokens=1)
    assert not uni._empty_backup_pass(budget)
    uni._device_only_full = True
    assert uni._empty_backup_pass(budget)
    for field in ("host_backed_only", "device_backed_only", "swa_num_tokens", "mamba_num"):
        assert not uni._empty_backup_pass(EvictParams(num_tokens=1, **{field: 1}))
    uni.pic._hicache_controller = object()
    assert not uni._empty_backup_pass(budget)
    uni.pic._hicache_controller, uni.radix.cache_controller = None, object()
    assert not uni._empty_backup_pass(budget)


def test_device_only_reclaim_drains_before_skipping_the_host_scan():
    from .test_picache_hit_progress import _cache, _entry

    pic = _cache()
    entry = _entry(pic, b"item")
    progress = pic._pic_hit_progress
    params = EvictParams(num_tokens=1, host_backed_only=True)

    def unexpected():
        raise AssertionError("device-only cache has no backed candidates")

    pic._device_entries = unexpected
    for age, operation in enumerate((pic.has_evictable_device, pic.peek_oldest_evictable, pic.evict), 2):
        progress.touches.append((entry, age))
        operation(params)
        assert entry.last_access_time == age
        assert pic._entries[entry.seg_hash] is entry


@pytest.mark.parametrize("policy", ["lru", "lfu"])
def test_locked_device_victims_return_in_order_only_on_final_release(policy):
    from nebula.integrations.sglang.cache.picache import (
        LRUStrategy, LFUStrategy, acquire_segment_lock, release_segment_lock,
    )
    from .test_picache_hit_progress import _cache, _entry

    pic = _cache()
    pic.mamba_allocator = None
    pic.eviction_strategy = (LRUStrategy if policy == "lru" else LFUStrategy)()
    a, b, c, d, e = [_entry(pic, key) for key in (b"a", b"b", b"c", b"d", b"e")]

    def evict(victim):
        assert pic.evict(EvictParams(num_tokens=1)).num_tokens_evicted == 2
        assert victim.seg_hash not in pic._entries

    acquire_segment_lock(pic, a, 2)
    acquire_segment_lock(pic, b)
    evict(c)
    assert set(pic._pic_device_order[3]) == {id(a), id(b)}
    release_segment_lock(pic, a)
    evict(d)
    release_segment_lock(pic, b)
    release_segment_lock(pic, a)
    pic._pic_hit_progress.pins[id(a)] = 1
    evict(b)
    pic._pic_hit_progress.pins.clear()
    evict(a)
    evict(e)
