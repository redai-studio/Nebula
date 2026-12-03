"""Tests for nebula.integrations.sglang.cache.allocation.pic_alloc_for_extend."""
from __future__ import annotations

from types import SimpleNamespace

import pytest
import torch

from nebula.integrations.sglang.serving.segments import segment_hash
from nebula.algorithms import get_algorithm
from nebula.algorithms.hypic import HYPICSetting
import nebula.integrations.sglang.cache.allocation as pic_storage
import nebula.integrations.sglang.cache.picache as picache
from nebula.integrations.sglang.cache.allocation import alloc_for_extend as pic_alloc_for_extend
from nebula.integrations.sglang.cache.picache import PICache, SegmentEntry
from sglang.srt.managers.schedule_batch import ReqKvInfo


class _Args:
    pic_segment_min_tokens = -1


class _FakeAllocator:
    """Stands in for TokenToKVPoolAllocator."""

    page_size = 1
    device = "cpu"

    def __init__(self):
        self._cursor = 1000
        self.last_free = None

    def evict_to_free_tokens(self, tree_cache, num_tokens):
        return self.available_size() >= num_tokens

    def available_size(self):
        return 1 << 20

    def alloc(self, n):
        out = torch.arange(self._cursor, self._cursor + n, dtype=torch.int64)
        self._cursor += n
        return out

    def free(self, idx):
        self.last_free = idx


class _FakeMambaPool:
    def __init__(self):
        self._next = 50

    def available_size(self):
        return 64

    def alloc(self, n):
        out = torch.arange(self._next, self._next + n, dtype=torch.int64)
        self._next += n
        return out

    def free(self, idx):
        pass


class _FakeReqToTokenPool:
    """Stands in for HybridReqToTokenPool."""

    def __init__(self, size: int, max_context_len: int, mamba_pool):
        self.size = size
        self.max_context_len = max_context_len
        self.req_to_token = torch.zeros((size, max_context_len), dtype=torch.int32)
        self.free_slots = list(range(size))
        self.mamba_pool = mamba_pool
        # v0.5.14 renamed the pool's mamba accessor to `mamba_allocator`; both
        # pic_alloc and PICache read it under that name.
        self.mamba_allocator = mamba_pool

    def available_size(self):
        return len(self.free_slots)

    def write(self, indices, values):
        self.req_to_token[indices] = values

    def alloc(self, reqs):
        need = sum(1 for r in reqs if r.kv.req_pool_idx is None)
        if need > len(self.free_slots):
            return None
        chosen = self.free_slots[:need]
        self.free_slots = self.free_slots[need:]
        off = 0
        for r in reqs:
            if r.kv.req_pool_idx is None:
                r.kv.req_pool_idx = chosen[off]
                off += 1
        return [r.kv.req_pool_idx for r in reqs]


def _make_req(req_pool_idx_initial=None):
    return SimpleNamespace(
        kv=ReqKvInfo(req_pool_idx=req_pool_idx_initial),
        pic_hit_segments=[],
        pic_miss_segments=[],
        pic_segment_entries={},
        pic_miss_segment_slots={},
        pic_entry_locks={},
        _pic_locks_released=False,
        is_chunked=0,
    )


def _make_picache(algorithm=None):
    pic_storage.get_server_args = lambda: _Args()
    picache.get_server_args = lambda: _Args()  # picache reads its own name
    return PICache(
        req_to_token_pool=SimpleNamespace(mamba_allocator=_FakeMambaPool()),
        token_to_kv_pool_allocator=_FakeAllocator(),
        mamba_pool=_FakeMambaPool(),
        page_size=1,
        disable=False,
        algorithm=algorithm if algorithm is not None else get_algorithm("naive"),
    )


@pytest.mark.parametrize("loading", [False, True])
def test_full_attention_identity_hits_copy_before_forward_only_when_ready(loading):
    pic = _make_picache(get_algorithm("hypic", HYPICSetting(position_correction=False, recompute_tokens=0)))
    pic.mamba_allocator = None
    pool = _FakeReqToTokenPool(8, 64, None)
    values = torch.zeros(8192, 2)
    public = torch.tensor([7000, 7001, 7002, 7003])
    values[public] = torch.arange(8).reshape(4, 2).float()
    def copy(dst, src):
        values[dst] = values[src]
    pic.token_to_kv_pool_allocator.translate_kv_indices_for_transfer = lambda indices: indices
    pic.token_to_kv_pool_allocator.get_kvcache = lambda: SimpleNamespace(move_kv_cache=copy)
    key = segment_hash([10, 11, 12, 13])
    cached = pic._insert_segment(key, torch.tensor([10, 11, 12, 13]), public, None)
    if loading:
        cached.full_kv_slots._pic_load_ack = 7
        pic._pic_pending[7] = (cached, "load", None)
    req = _make_req()
    req.pic_segments = [(0, 4), (4, 5)]
    req.pic_segment_cacheable = [True, False]
    req.pic_hit_segments = [(0, 4, key)]
    req.pic_miss_segments = [(4, 5)]
    req.pic_segment_entries = {key: cached}
    pic_alloc_for_extend(SimpleNamespace(reqs=[req], tree_cache=pic,
                                        req_to_token_pool=pool, device="cpu"))
    private = values[req.pic_owned_hit_slots[(0, 4)]]
    if loading:
        assert req._pic_loading_hit_spans == {(0, 4)}
        assert not private.count_nonzero()
    else:
        assert not req._pic_loading_hit_spans
        assert torch.equal(private, values[public])


def test_pic_alloc_for_extend_hit_miss_last_segment():
    """One request with 3 segments: seg0 hit, seg1 miss (mid), seg2 miss (last)."""
    pic = _make_picache()

    # Seed PICache with a cached entry for seg0.
    seg0_ids = [10, 11, 12, 13]
    seg0_hash = segment_hash(seg0_ids)
    cached_slots = torch.tensor([7000, 7001, 7002, 7003], dtype=torch.int64)
    entry = pic._insert_segment(
        seg0_hash,
        torch.tensor(seg0_ids, dtype=torch.int64),
        cached_slots,
        mamba_state_slot=42,
    )

    # Build req with hit (0:4), miss (4:7), miss-last (7:10).
    req = _make_req()
    req.pic_segments = [(0, 4), (4, 7), (7, 10)]
    req.pic_segment_cacheable = [True, True, False]
    req.pic_hit_segments = [(0, 4, seg0_hash)]
    req.pic_miss_segments = [(4, 7), (7, 10)]
    req.pic_segment_entries = {seg0_hash: entry}

    mamba_pool = _FakeMambaPool()
    rttp = _FakeReqToTokenPool(size=8, max_context_len=64, mamba_pool=mamba_pool)

    batch = SimpleNamespace(
        reqs=[req],
        tree_cache=pic,
        req_to_token_pool=rttp,
        device="cpu",
    )

    out_cache_loc, rpi_device, rpi = pic_alloc_for_extend(batch)

    # Total miss tokens = 3 + 3 = 6 (private == out_cache_loc).
    assert out_cache_loc.shape == (6,), out_cache_loc.shape
    assert rpi.tolist() == [0]
    assert rpi_device.tolist() == [0]
    assert req.kv.req_pool_idx == 0

    # Converged fold: the hit range is written with an OWNED private copy
    # (identity copy of the entry public), not the borrowed entry public itself.
    # The forward fills the owned slots from entry.full_kv_slots.
    hit_priv = req.pic_owned_hit_slots[(0, 4)]
    assert hit_priv.tolist() != cached_slots.tolist()  # owned, physically distinct
    assert req.pic_inflight_tokens == 13
    assert req.pic_inflight_mamba == 2
    assert rttp.req_to_token[0, 0:4].tolist() == hit_priv.tolist()
    # Miss range 4:7 written with first chunk of out_cache_loc (private).
    assert rttp.req_to_token[0, 4:7].tolist() == out_cache_loc[0:3].tolist()
    # Miss range 7:10 written with second chunk (private).
    assert rttp.req_to_token[0, 7:10].tolist() == out_cache_loc[3:6].tolist()

    # pic_miss_segment_slots populated for both miss segments as 3-tuples.
    assert set(req.pic_miss_segment_slots.keys()) == {(4, 7), (7, 10)}
    priv0, pub0, mamba0 = req.pic_miss_segment_slots[(4, 7)]
    priv1, pub1, mamba1 = req.pic_miss_segment_slots[(7, 10)]
    assert priv0.tolist() == out_cache_loc[0:3].tolist()
    assert priv1.tolist() == out_cache_loc[3:6].tolist()
    # (4,7) is cacheable -> gets a public slot, physically separate from private.
    assert pub0 is not None and pub0.numel() == 3
    assert pub0.data_ptr() != priv0.data_ptr()
    # (7,10) is the query (non-cacheable last) -> private only, no public.
    assert pub1 is None
    assert isinstance(mamba0, int) and isinstance(mamba1, int)
    assert mamba0 != mamba1



def test_pic_alloc_hit_seg_scatter_worker_zero_copy():
    """Scatter WORKER legs (pic_scatter_single_seg, pure-PIC finish) hit segments
    read the snapshot directly: req_to_token points at entry.full_kv_slots, no owned
    copy, which avoids allocating private slots for the hit.
    combine is request-level now and instead takes the owned-copy branch."""
    pic = _make_picache(get_algorithm("hypic", HYPICSetting(position_correction=False, recompute_tokens=0)))

    seg0_ids = [10, 11, 12, 13]
    seg0_hash = segment_hash(seg0_ids)
    cached_slots = torch.tensor([7000, 7001, 7002, 7003], dtype=torch.int64)
    entry = pic._insert_segment(
        seg0_hash,
        torch.tensor(seg0_ids, dtype=torch.int64),
        cached_slots,
        mamba_state_slot=42,
    )

    req = _make_req()
    req.pic_segments = [(0, 4), (4, 7)]
    req.pic_segment_cacheable = [True, False]  # last = query
    req.pic_hit_segments = [(0, 4, seg0_hash)]
    req.pic_miss_segments = [(4, 7)]
    req.pic_segment_entries = {seg0_hash: entry}
    req.pic_scatter_single_seg = True   # worker leg → pure-PIC finish → zero-copy hit segs

    mamba_pool = _FakeMambaPool()
    rttp = _FakeReqToTokenPool(size=8, max_context_len=64, mamba_pool=mamba_pool)
    batch = SimpleNamespace(
        reqs=[req], tree_cache=pic, req_to_token_pool=rttp, device="cpu",
    )

    pic_alloc_for_extend(batch)

    # Zero-copy: req_to_token[hit range] == entry public slots verbatim (no copy).
    assert rttp.req_to_token[0, 0:4].tolist() == cached_slots.tolist()
    # No owned copy stashed for the hit seg.
    assert req.pic_owned_hit_slots == {}
    assert req.pic_borrowed_hit_slots[(0, 4)].data_ptr() == req.pic_segment_entries[req.pic_hit_segments[0][2]].full_kv_slots.data_ptr()
    assert req.pic_inflight_tokens == 3


def test_pic_alloc_seg0_radix_prefix_zero_copy_even_for_combine():
    """The synthetic b>0 prefix seg0 (RADIX_PREFIX_SEG0_HASH) is the radix tree's
    OWN prefix pages. Even for a request-level combine req (writes radix, so hit
    segs are otherwise owned copies), seg0 must be ZERO-COPY: req_to_token points
    at entry.full_kv_slots (the tree pages), no owned clone, no stash, and it is
    NOT counted in the PIC hit budget. An owned copy here would be a fresh dup
    that radix's insert skips freeing (prev_prefix_len=b) -> a b-page/turn leak."""
    from nebula.integrations.sglang.cache.prefix_keys import RADIX_PREFIX_SEG0_HASH
    from nebula.integrations.sglang.cache.picache import SegmentEntry

    pic = _make_picache(get_algorithm("hypic", HYPICSetting(position_correction=False, recompute_tokens=0)))

    tree_pages = torch.tensor([7000, 7001, 7002, 7003], dtype=torch.int64)
    seg0 = SegmentEntry(
        seg_hash=RADIX_PREFIX_SEG0_HASH,
        token_ids=None,
        full_kv_slots=tree_pages,
        mamba_state_slot=42,
    )

    req = _make_req()
    req.is_pic_combine = True  # request-level combine (writes radix; NOT scatter)
    req.pic_segments = [(0, 4), (4, 7)]
    req.pic_segment_cacheable = [True, False]  # last = query
    req.pic_hit_segments = [(0, 4, RADIX_PREFIX_SEG0_HASH)]
    req.pic_miss_segments = [(4, 7)]
    req.pic_segment_entries = {RADIX_PREFIX_SEG0_HASH: seg0}

    mamba_pool = _FakeMambaPool()
    rttp = _FakeReqToTokenPool(size=8, max_context_len=64, mamba_pool=mamba_pool)
    batch = SimpleNamespace(
        reqs=[req], tree_cache=pic, req_to_token_pool=rttp, device="cpu",
    )

    pic_alloc_for_extend(batch)

    # Zero-copy: req_to_token[0:4] == the radix tree pages verbatim (no fresh dup).
    assert rttp.req_to_token[0, 0:4].tolist() == tree_pages.tolist()
    # No owned copy stashed -> nothing for radix insert to leak.
    assert req.pic_owned_hit_slots == {}
    assert req.pic_borrowed_hit_slots[(0, 4)].data_ptr() == req.pic_segment_entries[req.pic_hit_segments[0][2]].full_kv_slots.data_ptr()
    assert req.pic_inflight_tokens == 3


def test_pic_alloc_rope_seg0_radix_prefix_zero_copy():
    """Borrow the native prefix slots at their existing RoPE positions."""
    from nebula.integrations.sglang.cache.prefix_keys import RADIX_PREFIX_SEG0_HASH
    from nebula.integrations.sglang.cache.picache import SegmentEntry

    pic = _make_picache(get_algorithm("hypic", HYPICSetting(recompute_tokens=0)))

    tree_pages = torch.tensor([7000, 7001, 7002, 7003], dtype=torch.int64)
    seg0 = SegmentEntry(
        seg_hash=RADIX_PREFIX_SEG0_HASH,
        token_ids=None,
        full_kv_slots=tree_pages,
        mamba_state_slot=42,
    )

    req = _make_req()
    req.is_pic_combine = True
    req.pic_segments = [(0, 4), (4, 7)]
    req.pic_segment_cacheable = [True, False]  # last = query
    req.pic_hit_segments = [(0, 4, RADIX_PREFIX_SEG0_HASH)]
    req.pic_miss_segments = [(4, 7)]
    req.pic_segment_entries = {RADIX_PREFIX_SEG0_HASH: seg0}

    mamba_pool = _FakeMambaPool()
    rttp = _FakeReqToTokenPool(size=8, max_context_len=64, mamba_pool=mamba_pool)
    batch = SimpleNamespace(
        reqs=[req], tree_cache=pic, req_to_token_pool=rttp, device="cpu",
    )

    pic_alloc_for_extend(batch)

    # Zero-copy: req_to_token[0:4] == the radix tree pages verbatim (no fresh dup).
    assert rttp.req_to_token[0, 0:4].tolist() == tree_pages.tolist()
    # No owned/rerotated copy stashed -> nothing for radix insert to leak, and
    # nothing for _settle_radix_adopt to erroneously (not-)free either.
    assert req.pic_owned_hit_slots == {}
    assert req.pic_borrowed_hit_slots[(0, 4)].data_ptr() == tree_pages.data_ptr()
    assert req.pic_inflight_tokens == 3


def test_pic_alloc_for_extend_all_miss_no_hits():
    pic = _make_picache()
    req = _make_req()
    req.pic_segments = [(0, 5)]
    req.pic_segment_cacheable = [True]
    req.pic_hit_segments = []
    req.pic_miss_segments = [(0, 5)]

    mamba_pool = _FakeMambaPool()
    rttp = _FakeReqToTokenPool(size=4, max_context_len=32, mamba_pool=mamba_pool)

    batch = SimpleNamespace(
        reqs=[req],
        tree_cache=pic,
        req_to_token_pool=rttp,
        device="cpu",
    )

    out_cache_loc, _, _ = pic_alloc_for_extend(batch)
    assert out_cache_loc.shape == (5,)
    assert rttp.req_to_token[0, 0:5].tolist() == out_cache_loc.tolist()
    assert (0, 5) in req.pic_miss_segment_slots


def test_pic_alloc_emits_private_public_mamba():
    """Non-rope (transition) standard alloc: 2 cacheable miss segs + 1 query seg.

    All entries are 3-tuples (private, public_or_None, mamba); cacheable segs get
    a physically separate public slot, and the query segment gets none.
    """
    pic = _make_picache(get_algorithm("hypic", HYPICSetting(position_correction=False, recompute_tokens=0)))
    req = _make_req()
    req.pic_segments = [(0, 3), (3, 6), (6, 9)]
    req.pic_segment_cacheable = [True, True, False]  # last = query
    req.pic_hit_segments = []
    req.pic_miss_segments = [(0, 3), (3, 6), (6, 9)]

    mamba_pool = _FakeMambaPool()
    rttp = _FakeReqToTokenPool(size=4, max_context_len=32, mamba_pool=mamba_pool)
    batch = SimpleNamespace(
        reqs=[req], tree_cache=pic, req_to_token_pool=rttp, device="cpu",
    )

    out_cache_loc, _, _ = pic_alloc_for_extend(batch)

    for (s, e), tup in req.pic_miss_segment_slots.items():
        assert len(tup) == 3  # (private, public, mamba)

    priv, pub, mamba = req.pic_miss_segment_slots[(0, 3)]
    assert pub is not None and pub.numel() == 3
    assert priv.numel() == 3 and priv.data_ptr() != pub.data_ptr()  # physical split
    assert mamba is not None

    qpriv, qpub, qmamba = req.pic_miss_segment_slots[(6, 9)]
    assert qpub is None  # query has no public
    assert qpriv.numel() == 3

    assert torch.equal(out_cache_loc[:3], priv)
    assert torch.equal(out_cache_loc[6:], qpriv)


def test_pic_alloc_rope_scatter_single_seg_last_segment_gets_public_slot():
    """Regression (7p1d rope scatter crash): a scatter single-seg sub-request
    whose sole miss is the structural last segment (len(pic_segments) > 1) MUST
    get a public slot in rope modes. cache_unfinished_req caches that segment
    (single_seg bypasses the last-seg skip) and asserts public is not None; the
    old rope alloc withheld the public slot for *any* last segment, so the
    sub-request crashed the prefill scheduler with
    'local miss segment must have a public slot in rope PIC modes'.
    """
    pic = _make_picache(get_algorithm("hypic", HYPICSetting(recompute_tokens=0)))

    # seg0 hit (0:4), seg1 miss == structural last segment (4:10).
    seg0_ids = [10, 11, 12, 13]
    seg0_hash = segment_hash(seg0_ids)
    entry = pic._insert_segment(
        seg0_hash,
        torch.tensor(seg0_ids, dtype=torch.int64),
        torch.tensor([7000, 7001, 7002, 7003], dtype=torch.int64),
        mamba_state_slot=42,
    )

    req = _make_req()
    req.pic_segments = [(0, 4), (4, 10)]  # len > 1
    # scatter single-seg leg → the router marks every seg cacheable (its sole
    # chunk is stored + pushed to combine).
    req.pic_segment_cacheable = [True, True]
    req.pic_hit_segments = [(0, 4, seg0_hash)]
    req.pic_miss_segments = [(4, 10)]  # miss == last segment
    req.pic_segment_entries = {seg0_hash: entry}
    req.pic_scatter_single_seg = True  # scatter sub-request

    mamba_pool = _FakeMambaPool()
    rttp = _FakeReqToTokenPool(size=4, max_context_len=32, mamba_pool=mamba_pool)
    batch = SimpleNamespace(
        reqs=[req], tree_cache=pic, req_to_token_pool=rttp, device="cpu",
    )

    pic_alloc_for_extend(batch)
    private, public, mamba = req.pic_miss_segment_slots[(4, 10)]
    assert public is not None, "single_seg last-seg miss must get a public slot"
    assert public.numel() == 6
    assert private.numel() == 6
    assert mamba is not None


def test_pic_alloc_rope_combine_last_query_segment_has_no_public_slot():
    """Counterpart: an ordinary (non-single_seg) multi-segment request's last
    (query) segment is never cached, so rope alloc must still withhold its
    public slot. Guards against the single_seg fix over-allocating."""
    pic = _make_picache(get_algorithm("hypic", HYPICSetting(recompute_tokens=0)))

    req = _make_req()
    req.pic_segments = [(0, 4), (4, 10)]
    req.pic_segment_cacheable = [True, False]  # last (query) not cacheable
    req.pic_hit_segments = []
    req.pic_miss_segments = [(0, 4), (4, 10)]  # both miss; (4,10) is last query
    # pic_scatter_single_seg defaults False (ordinary combine-style request).

    mamba_pool = _FakeMambaPool()
    rttp = _FakeReqToTokenPool(size=4, max_context_len=32, mamba_pool=mamba_pool)
    batch = SimpleNamespace(
        reqs=[req], tree_cache=pic, req_to_token_pool=rttp, device="cpu",
    )

    pic_alloc_for_extend(batch)
    _, pub_mid, _ = req.pic_miss_segment_slots[(0, 4)]
    _, pub_last, _ = req.pic_miss_segment_slots[(4, 10)]
    assert pub_mid is not None, "non-last miss must get a public slot"
    assert pub_last is None, "last query segment must not get a public slot"


def test_pic_alloc_hypic_single_segment_has_public_slots():
    pic = _make_picache(get_algorithm("hypic", HYPICSetting(recompute_tokens=0)))
    req = _make_req()
    req.pic_segments = [(0, 5)]
    req.pic_segment_cacheable = [True]
    req.pic_miss_segments = [(0, 5)]

    mamba_pool = _FakeMambaPool()
    rttp = _FakeReqToTokenPool(size=4, max_context_len=32, mamba_pool=mamba_pool)
    batch = SimpleNamespace(
        reqs=[req],
        tree_cache=pic,
        req_to_token_pool=rttp,
        device="cpu",
    )

    out_cache_loc, _, _ = pic_alloc_for_extend(batch)
    private, public, mamba = req.pic_miss_segment_slots[(0, 5)]
    assert out_cache_loc.tolist() == private.tolist()
    assert public is not None
    assert public.numel() == 5
    assert mamba is not None


def test_scatter_retire_releases_private_row_and_request_registration():
    from nebula.integrations.sglang.transfer.scatter_xfer import pic_scatter_retire
    from sglang.test.test_utils import published_topology

    pic = _make_picache(get_algorithm("hypic", HYPICSetting(position_correction=False, recompute_tokens=0)))
    req = _make_req()
    req.origin_input_ids = [10, 11, 12, 13, 14]
    req.pic_segments = req.pic_miss_segments = [(0, 5)]
    req.pic_segment_cacheable = [True]
    req.pic_scatter_single_seg = True
    req.lock = None
    req.return_logprob = False
    req.owned_kv_len = lambda: req.kv.kv_committed_len
    mamba_pool = _FakeMambaPool()
    rttp = _FakeReqToTokenPool(size=4, max_context_len=32, mamba_pool=mamba_pool)
    pic.req_to_token_pool = rttp
    rttp.free = lambda req: setattr(req.kv, "req_pool_idx", None)
    allocator = pic.token_to_kv_pool_allocator
    allocator.free_segments = lambda segments: allocator.free(segments[0][0])
    batch = SimpleNamespace(
        reqs=[req], tree_cache=pic, req_to_token_pool=rttp, device="cpu",
        seq_lens_cpu=torch.tensor([5]),
    )
    with published_topology(device="cpu"):
        pic.alloc_for_extend(batch)
        assert pic._active_kv_reqs[id(req.kv)] is req
        assert pic._inflight_full_tokens == 10
        private = req.pic_miss_segment_slots[(0, 5)][0]
        pic.cache_unfinished_req(req)
        seg_hash = pic.segment_key(req, (0, 5))
        entry = pic._entries[seg_hash]
        assert pic._inflight_full_tokens == 5

        entry.lock_ref += 1  # DMA owns an independent hold.
        scheduler = SimpleNamespace(
            tree_cache=pic, output_streamer=SimpleNamespace(stream_output=lambda *_: None),
        )
        pic_scatter_retire(scheduler, req, seg_hash, recomputed=True)
    assert torch.equal(allocator.last_free, private)
    assert pic._inflight_full_tokens == 0
    assert id(req.kv) not in pic._active_kv_reqs
    assert req.kv.is_kv_released and not req.kv.holds_kv
    assert entry.lock_ref == 1


@pytest.mark.parametrize("shared", [False, True])
def test_native_extend_dispatches_pic_protocol_before_native_allocation(monkeypatch, shared):
    from nebula.integrations.sglang.cache.uni_cache import UniCache
    from sglang.srt.mem_cache.allocation import alloc_for_extend

    cache = object.__new__(PICache)
    if shared:
        owner = object.__new__(UniCache)
        owner.pic = cache
        cache = owner
    calls = []
    result = (object(), object(), object())
    monkeypatch.setattr(
        pic_storage, "alloc_for_extend", lambda batch: (calls.append(batch) or result)
    )
    batch = SimpleNamespace(
        tree_cache=cache, reqs=[], seq_lens_cpu=torch.empty(0, dtype=torch.int64),
        maybe_evict_swa=lambda: pytest.fail("PIC dispatch reached native allocation"),
    )
    assert alloc_for_extend(batch) is result
    assert calls == [batch]


def test_native_extend_without_protocol_keeps_original_first_step():
    from sglang.srt.mem_cache.allocation import alloc_for_extend

    calls = []
    failure = RuntimeError("native SWA step")

    def native_step():
        calls.append("swa")
        raise failure

    batch = SimpleNamespace(tree_cache=SimpleNamespace(), maybe_evict_swa=native_step)
    with pytest.raises(RuntimeError) as caught:
        alloc_for_extend(batch)
    assert caught.value is failure
    assert calls == ["swa"]


def test_native_extend_propagates_pic_allocation_error(monkeypatch):
    from sglang.srt.mem_cache.allocation import alloc_for_extend

    failure = RuntimeError("PIC allocation failed")

    def allocate(batch):
        raise failure

    monkeypatch.setattr(pic_storage, "alloc_for_extend", allocate)
    batch = SimpleNamespace(tree_cache=object.__new__(PICache))
    with pytest.raises(RuntimeError) as caught:
        alloc_for_extend(batch)
    assert caught.value is failure


@pytest.mark.parametrize("algorithm", [get_algorithm("naive"), get_algorithm("hypic", HYPICSetting(recompute_tokens=0))])
@pytest.mark.parametrize("hybrid", [False, True])
def test_sub_min_storage_and_actual_request_accounting(monkeypatch, algorithm, hybrid):
    pic = _make_picache(algorithm)
    monkeypatch.setattr(pic_storage, "get_server_args", lambda: SimpleNamespace(pic_segment_min_tokens=8))
    req = _make_req()
    req.pic_segments = req.pic_miss_segments = [(0, 3), (3, 5)]
    req.pic_segment_cacheable = [True, False]
    pool = _FakeReqToTokenPool(2, 16, _FakeMambaPool() if hybrid else None)
    batch = SimpleNamespace(reqs=[req], tree_cache=pic, req_to_token_pool=pool, device="cpu")

    output, _, _ = pic_alloc_for_extend(batch)

    cached, query = (req.pic_miss_segment_slots[key] for key in req.pic_segments)
    assert output.tolist() == list(range(1000, 1005))
    assert (cached[1] is not None) == (algorithm.settings.position_correction)
    assert (cached[2] is not None) == (hybrid and algorithm.settings.position_correction)
    assert query[1] is None
    assert (query[2] is not None) == hybrid
    assert req.pic_inflight_tokens == (8 if algorithm.settings.position_correction else 5)
    assert req.pic_inflight_mamba == (int(hybrid) * (2 if algorithm.settings.position_correction else 1))
    assert pic._inflight_full_tokens == req.pic_inflight_tokens
    assert req.pic_owned_hit_slots == req.pic_borrowed_hit_slots == {}


def test_storage_requirements_preserve_batch_order_and_request_ownership(monkeypatch):
    import nebula.integrations.sglang.cache.allocation as allocation

    first, second = _make_req(), _make_req()
    borrowed = torch.tensor([80, 81])
    requirements = [
        allocation.RequestStorage(
            [allocation.MissStorage(2, 4, public=True, state=True)],
            [allocation.HitStorage(0, 2, torch.tensor([90, 91]), private=True)],
            torch.tensor([1, 2, 0, 3]),
        ),
        allocation.RequestStorage(
            [allocation.MissStorage(2, 5, public=False, state=False)],
            [allocation.HitStorage(0, 2, borrowed, private=False)],
        ),
    ]
    counts = []
    pool = _FakeReqToTokenPool(2, 8, _FakeMambaPool())
    batch = SimpleNamespace(
        reqs=[first, second], req_to_token_pool=pool, device="cpu",
        tree_cache=SimpleNamespace(add_inflight=lambda *value: counts.append(value)),
    )
    monkeypatch.setattr(allocation, "alloc_req_slots", lambda *args: [0, 1])
    monkeypatch.setattr(allocation, "alloc_token_slots", lambda cache, n: torch.arange(1000, 1000 + n))
    monkeypatch.setattr(allocation, "_alloc_one_mamba", lambda *args: 50)

    output, indices, indices_cpu = allocation.pic_alloc_for_extend(batch, requirements)

    assert output.tolist() == [1008, 1000, 1007, 1001, 1002, 1003, 1004]
    assert output.dtype == torch.int64
    assert indices.tolist() == indices_cpu.tolist() == [0, 1]
    assert first.pic_miss_segment_slots[(2, 4)][1].tolist() == [1005, 1006]
    assert first.pic_owned_hit_slots[(0, 2)].tolist() == [1007, 1008]
    assert second.pic_borrowed_hit_slots[(0, 2)].data_ptr() == borrowed.data_ptr()
    assert [req.pic_inflight_tokens for req in batch.reqs] == [6, 3]
    assert [req.pic_inflight_mamba for req in batch.reqs] == [1, 0]
    assert counts == [(9, 1)]


@pytest.mark.parametrize("algorithm", ["cacheblend", "a3"])
@pytest.mark.parametrize("has_pic_hit, recompute_tokens", [(False, 1), (True, 1), (True, 0)])
def test_token_selector_borrows_radix_prefix_during_scoring(algorithm, has_pic_hit, recompute_tokens):
    from nebula.integrations.sglang.cache.prefix_keys import RADIX_PREFIX_SEG0_HASH

    settings = type(get_algorithm(algorithm).settings)(recompute_tokens=recompute_tokens)
    pic = _make_picache(get_algorithm(algorithm, settings))
    pic.mamba_allocator = None
    pool = _FakeReqToTokenPool(8, 64, None)
    source = torch.tensor([7000, 7001, 7002, 7003])
    entry = SegmentEntry(seg_hash=RADIX_PREFIX_SEG0_HASH, token_ids=None, full_kv_slots=source)
    req = _make_req()
    req.is_pic_combine = True
    req.uni_radix_prefix_len = 4
    req.kv.cache_protected_len = 4
    req.pic_segments = [(0, 4), (4, 7)]
    req.pic_segment_cacheable = [True, False]
    req.pic_hit_segments = [(0, 4, RADIX_PREFIX_SEG0_HASH)]
    req.pic_miss_segments = [(4, 7)]
    req.pic_segment_entries = {RADIX_PREFIX_SEG0_HASH: entry}
    if has_pic_hit:
        doc_key = b"doc"
        req.pic_segments.insert(1, (4, 6))
        req.pic_segments[-1] = (6, 7)
        req.pic_segment_cacheable.insert(1, True)
        req.pic_hit_segments.append((4, 6, doc_key))
        req.pic_miss_segments = [(6, 7)]
        req.pic_segment_entries[doc_key] = SegmentEntry(
            seg_hash=doc_key, token_ids=None, full_kv_slots=torch.tensor([7100, 7101])
        )
    pic_alloc_for_extend(SimpleNamespace(reqs=[req], tree_cache=pic,
                                        req_to_token_pool=pool, device='cpu'))
    assert torch.equal(req.pic_segment_entries[RADIX_PREFIX_SEG0_HASH].full_kv_slots, source)
    assert set(req.pic_borrowed_hit_slots) == {(0, 4)}
    assert req.pic_borrowed_hit_slots[(0, 4)].data_ptr() == source.data_ptr()
    assert torch.equal(pool.req_to_token[0, :4], source)
    assert req.uni_radix_prefix_len == req.kv.cache_protected_len == 4
    assert req.pic_inflight_tokens == 3
    if has_pic_hit:
        private = req.pic_owned_hit_slots[(4, 6)]
        assert torch.equal(pool.req_to_token[0, 4:6], private)
        assert not torch.isin(private, req.pic_segment_entries[doc_key].full_kv_slots).any()
    else:
        assert not req.pic_owned_hit_slots


def test_dummy_workspace_is_separate_from_logical_kv_and_released_once():
    settings = HYPICSetting(recompute_tokens=0, dummy_tokens=4)
    pic = _make_picache(get_algorithm('hypic', settings))
    req = _make_req()
    req.pic_segments = [(0, 2), (2, 6), (6, 8), (8, 9)]
    req.pic_segment_cacheable = [True, True, True, False]
    req.pic_segment_roles = ['system', 'chunk', 'chunk', 'query']
    req.pic_miss_segments = list(req.pic_segments)
    pic.dummy_token_ids = (77,) * 4
    pool = _FakeReqToTokenPool(8, 64, _FakeMambaPool())
    batch = SimpleNamespace(reqs=[req], tree_cache=pic, req_to_token_pool=pool, device='cpu')
    out, _, _ = pic_alloc_for_extend(batch)
    assert out.numel() == 9
    assert set(req.pic_segment_workspace) == {(2, 6), (6, 8)}
    dummy = torch.cat(list(req.pic_segment_workspace.values()))
    assert dummy.numel() == 8
    assert not torch.isin(dummy, pool.req_to_token[0, :9].long()).any()
    assert req.pic_inflight_tokens == pic._inflight_full_tokens == 25
    pic.release_segment_workspace(req)
    assert req.pic_segment_workspace == {}
    assert req.pic_inflight_tokens == pic._inflight_full_tokens == 17
    assert pic.token_to_kv_pool_allocator.last_free.tolist() == dummy.tolist()
    pic.release_segment_workspace(req)
    assert req.pic_inflight_tokens == pic._inflight_full_tokens == 17


def test_home_cache_only_compile_keeps_pc_prefix_slots_and_budgets(monkeypatch):
    from nebula.integrations.sglang.cache.prefix_keys import RADIX_PREFIX_SEG0_HASH

    settings=HYPICSetting(recompute_tokens=0,dummy_tokens=4)
    pic=_make_picache(get_algorithm('hypic',settings))
    pic.dummy_token_ids=(77,)*4
    source=torch.arange(80,86)
    req=_make_req()
    req.pic_segments=[(0,6),(6,7)]
    req.pic_segment_cacheable=[True,False]
    req.pic_segment_roles=['system','query']
    req.pic_prebase_segments=[(0,2),(2,6),(6,7)]
    req.pic_prebase_roles=['system','chunk','query']
    req.pic_prebase_cacheable=[True,True,False]
    req.uni_radix_prefix_len=6
    req._pic_home_fused_spans={(2,6):123}
    req.pic_miss_segments=[(6,7)]
    req.pic_hit_segments=[(0,6,RADIX_PREFIX_SEG0_HASH)]
    req.pic_segment_entries={RADIX_PREFIX_SEG0_HASH:SimpleNamespace(full_kv_slots=source)}
    pool=_FakeReqToTokenPool(2,16,_FakeMambaPool())
    batch=SimpleNamespace(reqs=[req],tree_cache=pic,req_to_token_pool=pool,device='cpu')
    monkeypatch.setattr(pic_storage,'alloc_req_slots',lambda *args:[0])
    output,_,_=pic_alloc_for_extend(batch)
    private,public,state=req.pic_miss_segment_slots[(2,6)]
    assert private.numel()==0 and public.numel()==4 and state is not None
    torch.testing.assert_close(pool.req_to_token[0,:6].long(),source)
    assert not torch.isin(public,source).any()
    assert output.numel()==1 and req.uni_radix_prefix_len==6
    assert req.pic_segment_workspace[(2,6)].numel()==4
    assert req.pic_inflight_tokens==9 and req.pic_inflight_mamba==1


def test_home_cache_only_compile_reserves_physical_rows_without_logical_misses():
    from nebula.integrations.sglang.serving.admission import NebulaPrefillAdder

    req=SimpleNamespace(pic_segments=[(0,6),(6,7)],
        pic_segment_roles=['system','query'],pic_segment_cacheable=[True,False],
        pic_prebase_segments=[(0,2),(2,6),(6,7)],
        pic_prebase_roles=['system','chunk','query'],
        uni_radix_prefix_len=6,_pic_home_fused_spans={(2,6):123},
        pic_miss_segments=[(6,7)],pic_hit_segments=[],pic_hit_seam_positions={})
    adder=NebulaPrefillAdder.__new__(NebulaPrefillAdder)
    adder.tree_cache=SimpleNamespace(algorithm=get_algorithm('hypic',HYPICSetting(recompute_tokens=0,dummy_tokens=4)),
        dummy_token_ids=(77,)*4,req_to_token_pool=SimpleNamespace(mamba_allocator=object()))
    assert adder._pic_extra_forward_tokens(req)==8
    assert req.pic_miss_segments==[(6,7)] and req.uni_radix_prefix_len==6


@pytest.mark.parametrize("algorithm", ["a3", "cacheblend"])
def test_mixed_scoring_prefix_and_cache_only_compilation(monkeypatch, algorithm):
    from nebula.integrations.sglang.attention.flashattention import FlashAttentionPICBackend
    from nebula.integrations.sglang.serving.admission import NebulaPrefillAdder
    from nebula.integrations.sglang.cache.prefix_keys import RADIX_PREFIX_SEG0_HASH
    from nebula.integrations.sglang.execution.segment_forward import build_segment_forward, select_segment_forward
    from nebula.integrations.sglang.execution.segment_plan import cache_only_compile_spans

    pic=_make_picache(get_algorithm(algorithm))
    pic.mamba_allocator=None
    pic.dummy_token_ids=()
    source=torch.arange(80,86)
    req=_make_req()
    req.is_pic_combine=True
    req.origin_input_ids=list(range(1,9))
    req.get_fill_ids=lambda:req.origin_input_ids
    req.pic_segments=[(0,6),(6,7),(7,8)]
    req.pic_segment_cacheable=[True,True,False]
    req.pic_segment_roles=['system','chunk','query']
    req.pic_prebase_segments=[(0,2),(2,6),(6,7),(7,8)]
    req.pic_prebase_roles=['system','chunk','chunk','query']
    req.pic_prebase_cacheable=[True,True,True,False]
    req.uni_radix_prefix_len=req.kv.cache_protected_len=6
    req._pic_home_fused_spans={(2,6):123}
    req.pic_miss_segments=[(7,8)]
    req.pic_miss_token_positions=torch.tensor([7])
    req.pic_hit_segments=[(0,6,RADIX_PREFIX_SEG0_HASH),(6,7,b'doc')]
    req.pic_hit_seam_positions={}
    req.pic_segment_entries={RADIX_PREFIX_SEG0_HASH:SimpleNamespace(full_kv_slots=source),
                             b'doc':SimpleNamespace(full_kv_slots=torch.tensor([86]))}
    pool=_FakeReqToTokenPool(2,16,None)
    batch=SimpleNamespace(reqs=[req],tree_cache=pic,req_to_token_pool=pool,device='cpu')
    monkeypatch.setattr(pic_storage,'alloc_req_slots',lambda *args:[0])
    adder = NebulaPrefillAdder.__new__(NebulaPrefillAdder)
    adder.tree_cache = pic
    extra_rows = adder._pic_extra_forward_tokens(req)
    out,_,_=pic_alloc_for_extend(batch)
    req.kv.req_pool_idx=0
    assert req.uni_radix_prefix_len == req.kv.cache_protected_len == 6
    prefix_slots = source
    torch.testing.assert_close(pool.req_to_token[0, :6].long(), prefix_slots)
    assert cache_only_compile_spans(req)==[((2,6),'chunk')]
    forward=SimpleNamespace(input_ids=torch.tensor([8]),out_cache_loc=out,
        seq_lens_cpu=torch.tensor([8]),extend_seq_lens_cpu=[1],pic_algorithm=pic.algorithm)
    plan=build_segment_forward(batch,forward,score_hits=True)
    assert getattr(req, "pic_global_scoring_len", 0) == 0
    assert plan.works[0].cache_only and plan.works[0].span==(2,6)
    assert [p for work in plan.works if work.kind == "score" for p in work.real_positions] == list(range(6, 8))
    assert not torch.isin(plan.out_cache_loc, source).any()
    public = req.pic_miss_segment_slots[(2, 6)][1]
    torch.testing.assert_close(plan.out_cache_loc[:4], public)
    torch.testing.assert_close(plan.out_cache_loc[4:], pool.req_to_token[0, 6:8].long())
    compact, _ = select_segment_forward(plan, [[6]])
    assert [(work.kind, work.real_positions) for work in compact.works] == [
        ("compile", (2, 3, 4, 5)), ("link", (6,)), ("link", (7,)),
    ]
    assert extra_rows == plan.input_ids.numel() - 1
    backend = FlashAttentionPICBackend.__new__(FlashAttentionPICBackend)
    backend.req_to_token_pool = pool
    backend.init_forward_metadata(SimpleNamespace(
        pic_segment_forward=plan, pic_algorithm=pic.algorithm, pic_reqs=[req],
        seq_lens_cpu=torch.tensor([8]), seq_lens=torch.tensor([8]), out_cache_loc=plan.out_cache_loc,
    ))
    torch.testing.assert_close(backend.pic_forward_metadata.pic_kv_gather_slots[:6], prefix_slots)
    pic.cache_unfinished_req(req)
    key=pic.segment_key(req,(2,6),original=True)
    assert pic._entries[key].seg_token_hash==123
    assert req.pic_inflight_tokens == 2
    torch.testing.assert_close(pic._entries[key].full_kv_slots, public)
    pc_source=req.pic_segment_entries[RADIX_PREFIX_SEG0_HASH].full_kv_slots
    torch.testing.assert_close(pc_source,source)
    pic._settle_radix_adopt(req)
    assert pic._inflight_full_tokens==pic._inflight_mamba_slots==0
    assert not req.pic_miss_segment_slots and not req.pic_owned_hit_slots
