from types import SimpleNamespace

import pytest
import torch
import nebula.integrations.sglang.cache.picache as picache
from nebula.integrations.sglang.cache.picache import PICache
from nebula.algorithms import get_algorithm
from nebula.integrations.sglang.serving.segments import segment_hash
from sglang.srt.mem_cache.base_prefix_cache import MatchPrefixParams
from sglang.srt.mem_cache.radix_cache import RadixKey


class _Req:
    def __init__(self, pic_segments, fill_ids):
        self.pic_segments = pic_segments
        self.pic_segment_cacheable = [True] * len(pic_segments or ())
        if len(self.pic_segment_cacheable) > 1:
            self.pic_segment_cacheable[-1] = False
        self.fill_ids = fill_ids
        self.origin_input_ids = fill_ids


@pytest.fixture(autouse=True)
def server_args(monkeypatch):
    monkeypatch.setattr(
        picache, "get_server_args",
        lambda: SimpleNamespace(pic_segment_min_tokens=-1),
    )


def _pc():
    class A:
        page_size = 1
        def available_size(self): return 4096
        def alloc(self, n): return torch.arange(n, dtype=torch.int64)
        def free(self, idx): pass
    class M:
        def available_size(self): return 64
        def free(self, idx): pass
    class R: pass
    return PICache(R(), A(), M(), page_size=1, disable=False, algorithm=get_algorithm("naive"))


def test_match_no_segments_returns_empty():
    pc = _pc()
    req = _Req(pic_segments=None, fill_ids=[1, 2, 3])
    r = pc.match_prefix(MatchPrefixParams(key=RadixKey(token_ids=[1,2,3]), req=req))
    assert r.device_prefix_len == 0
    assert r.pic_segment_entries is None or all(x is None for x in r.pic_segment_entries)


def test_noncacheable_dummy_prefix_cannot_hit_a_pic_entry():
    pc = _pc()
    for tokens, slots in (([7, 7], [90, 91]), ([10, 11], [92, 93])):
        pc._insert_segment(segment_hash(tokens), torch.tensor(tokens), torch.tensor(slots), 7)
    req = _Req(pic_segments=[(0, 2), (2, 4), (4, 5)], fill_ids=[7, 7, 10, 11, 99])
    req.pic_segment_cacheable = [False, True, False]
    result = pc.match_prefix(MatchPrefixParams(key=RadixKey(token_ids=req.fill_ids), req=req))
    assert result.pic_segment_entries[0] is None
    assert req._pic_prefix_indices.tolist() == [92, 93]


def test_match_some_hit_some_miss():
    pc = _pc()
    seg_ids = torch.tensor([10, 11, 12], dtype=torch.int64)
    h = segment_hash(seg_ids.tolist())
    entry = pc._insert_segment(h, seg_ids, torch.tensor([900,901,902], dtype=torch.int64), 7)

    req = _Req(
        pic_segments=[(0,3), (3,6), (6,9)],
        fill_ids=[1,2,3, 10,11,12, 99,98,97],
    )
    r = pc.match_prefix(MatchPrefixParams(key=RadixKey(token_ids=req.fill_ids), req=req))
    assert r.pic_segment_entries is not None
    assert r.pic_segment_entries[0] is None
    assert r.pic_segment_entries[1] is entry
    assert r.pic_segment_entries[2] is None
    assert req._pic_prefix_indices.tolist() == [900, 901, 902]


def test_match_refreshes_last_access_time():
    pc = _pc()
    seg_ids = torch.tensor([10, 11, 12], dtype=torch.int64)
    h = segment_hash(seg_ids.tolist())
    entry = pc._insert_segment(h, seg_ids, torch.tensor([900,901,902], dtype=torch.int64), 7)
    old_ts = entry.last_access_time
    import time as _t; _t.sleep(0.001)
    req = _Req(pic_segments=[(0,3), (3,6)], fill_ids=[1,2,3, 10,11,12])
    pc.match_prefix(MatchPrefixParams(key=RadixKey(token_ids=req.fill_ids), req=req))
    assert entry.last_access_time == old_ts
    req2 = _Req(pic_segments=[(0,3), (3,6), (6,7)], fill_ids=[1,2,3, 10,11,12, 5])
    pc.match_prefix(MatchPrefixParams(key=RadixKey(token_ids=req2.fill_ids), req=req2))
    assert entry.last_access_time > old_ts


def test_inc_dec_lock_ref_on_req():
    pc = _pc()
    seg_ids = torch.tensor([10, 11, 12], dtype=torch.int64)
    h = segment_hash(seg_ids.tolist())
    entry = pc._insert_segment(h, seg_ids, torch.tensor([900,901,902], dtype=torch.int64), 7)

    class FakeReq:
        pass
    req = FakeReq()
    req.pic_segment_entries = {h: entry}
    req.pic_entry_locks = {}

    assert entry.lock_ref == 0
    pc.inc_lock_ref(req)
    assert entry.lock_ref == 1
    pc.inc_lock_ref(req)
    assert entry.lock_ref == 2
    pc.dec_lock_ref(req)
    assert entry.lock_ref == 1
    pc.dec_lock_ref(req)
    assert entry.lock_ref == 0

@pytest.mark.parametrize("rebased", [False, True])
def test_prepared_combine_recipe_key_reuse_requires_original_numbering(monkeypatch, rebased):
    from nebula.integrations.sglang.cache.prefix_keys import segment_cache_key
    pc = _pc()
    pc.algorithm = get_algorithm("hypic")
    pc.dummy_token_ids = (7, 8)
    req = _Req([(0, 2), (2, 4), (4, 5)], [10, 11, 12, 13, 99])
    req.pic_segment_roles = ["chunk", "chunk", "query"]
    prepared = {i: pc.segment_key(req, span, original=True)
                for i, span in enumerate(req.pic_segments[:-1])}
    # These are the exact bytes from the same producer used by preallocation,
    # with dummy AND transition identity, never router seg_token_hash u64s.
    for i, span in enumerate(req.pic_segments[:-1]):
        key = prepared[i]
        assert isinstance(key, bytes) and len(key) == 16
        assert key != segment_cache_key(req, span, dummy_ids=(), recurrent_transition=True)
        assert key != segment_cache_key(req, span, dummy_ids=pc.dummy_token_ids,
                                        recurrent_transition=False)
    req._pic_combine_seg_hashes = prepared
    if rebased:
        req.pic_prebase_segments = list(req.pic_segments)
        req.pic_prebase_roles = list(req.pic_segment_roles)
        req.pic_prebase_cacheable = list(req.pic_segment_cacheable)
        req.pic_segments = [(0, 4), (4, 5)]
        req.pic_segment_cacheable = [True, False]
        req.pic_segment_roles = ["chunk", "query"]
    producer = pc.segment_key
    expected = [producer(req, span) for span in req.pic_segments[:-1]]
    calls, seen = [], []
    def calculate(request, span, **kwargs):
        calls.append(span)
        return producer(request, span, **kwargs)
    monkeypatch.setattr(pc, "segment_key", calculate)
    monkeypatch.setattr(pc, "_match_segment", lambda key, tokens: seen.append(key))
    pc.match_prefix(MatchPrefixParams(key=RadixKey(token_ids=req.origin_input_ids), req=req))
    assert seen == expected
    if rebased:
        assert calls == [(0, 4)]
        assert seen[0] != prepared[0]
    else:
        assert calls == []
        assert all(key is prepared[i] for i, key in enumerate(seen))


@pytest.mark.parametrize("kind", ["list", "array", "scoped"])
@pytest.mark.parametrize("start,end", [(1, 3), (1, 1)])
def test_segment_token_ids_preserves_values_and_owns_storage(kind, start, end):
    from array import array
    from nebula.integrations.sglang.cache.prefix_keys import ScopedTokens

    ids = [7, 11, 13, 17]
    if kind == "array":
        ids = array("q", ids)
    elif kind == "scoped":
        ids = ScopedTokens(ids)
    expected = torch.tensor(ids[start:end], dtype=torch.int64)
    actual = picache._segment_token_ids(ids, start, end)
    assert actual.dtype == expected.dtype
    assert torch.equal(actual, expected)
    if start < end:
        ids[start] = 99
        assert torch.equal(actual, expected)
        actual[0] = -7
        assert ids[start] == 99
