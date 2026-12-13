"""Local combine admission and lifetime, without arrival-owned cache holds."""
from types import SimpleNamespace as NS

import pytest
import torch

from nebula.integrations.sglang.serving.scheduler import NebulaSchedulerMixin
from nebula.integrations.sglang.transfer import scatter_xfer as sx
from nebula.integrations.sglang.cache.uni_cache import UniCache
from sglang.srt.mem_cache.base_prefix_cache import MatchPrefixParams
from .test_uni_cache import _FakeRadix, _FakePic, _req


def request(cold=False):
    req = _req([(0, 3), (3, 5), (5, 8), (8, 12)])
    req.pic_segment_cacheable = [True, True, True, False]
    req.pic_segment_roles = ["chunk", "chunk", "chunk", "query"]
    req.pic_combine = [dict(room=1001, seg_index=i, inline_local=True,
                            is_local=True, inline_cold=cold, seg_token_hash=100+i)
                       for i in range(3)]
    req.pic_load_meta = {"reservation_id": 7}
    req.rid = "local"
    return req


def owner():
    cache = object.__new__(UniCache)
    cache.pic = NS(_entries={})
    cache.radix = NS(unlock=lambda lock: None)
    return NS(tree_cache=cache, tp_size=1)


@pytest.mark.parametrize("cold", [False, True])
@pytest.mark.parametrize("tp", [1, 2, 4, 8])
def test_all_inline_bypasses_arrival_ceremony(monkeypatch, cold, tp):
    req, scheduler = request(cold), owner()
    scheduler.tp_size = tp
    original, meta = req.pic_combine, req.pic_load_meta
    def forbidden(*a, **kw):
        pytest.fail("arrival ceremony reached")
    monkeypatch.setattr(sx, "prealloc_and_push_handles", forbidden)
    monkeypatch.setattr(sx, "combine_gate_hashes", forbidden)
    monkeypatch.setattr(sx, "take_over_home_cold", forbidden)
    assert NebulaSchedulerMixin._pic_park_combine_until_ready(scheduler, req) is False
    assert req.is_pic_combine and req._pic_zero_remote_local
    assert req.pic_combine is original and req.pic_load_meta is meta
    assert req._pic_combine_hashes == []
    assert not hasattr(req, "_pic_combine_hold_hashes")
    assert not hasattr(scheduler, "_pic_combine_parked")


@pytest.mark.parametrize("case", ["remote", "source", "empty", "scatter", "bad_index", "bad_span"])
def test_ineligible_keeps_original_path(monkeypatch, case):
    req, scheduler = request(), owner()
    if case == "remote": req.pic_combine[0]["is_local"] = False
    if case == "source": req.pic_combine[0]["source_load_meta"] = {"reservation_id": 9}
    if case == "empty": req.pic_combine = []
    if case == "scatter": req.pic_combine[0]["inline_local"] = False
    if case == "bad_index": req.pic_combine[0]["seg_index"] = -1
    if case == "bad_span": req.pic_segments[0] = (3, 0)
    class NormalPath(Exception): pass
    monkeypatch.setattr(sx, "prealloc_and_push_handles", lambda *a: (_ for _ in ()).throw(NormalPath()))
    monkeypatch.setattr(sx, "_attn_tp_gt1", lambda s: s.tp_size > 1)
    with pytest.raises(NormalPath):
        NebulaSchedulerMixin._pic_park_combine_until_ready(scheduler, req)
    assert not getattr(req, "_pic_zero_remote_local", False)


def local_cache(req, prefix=0):
    radix = _FakeRadix(p=prefix, mamba_node=prefix, slots=torch.arange(prefix))
    pic = _FakePic()
    pic._entries = {}
    pic.segment_key = lambda req, span, **kw: bytes([span[0], span[1]])
    cache = UniCache(radix=radix, pic=pic)
    scheduler = NS(tree_cache=cache, tp_size=1)
    assert NebulaSchedulerMixin._pic_park_combine_until_ready(scheduler, req) is False
    return scheduler, cache


def test_native_match_reclassifies_on_retry_without_forcing_pc_miss():
    req = request()
    scheduler, cache = local_cache(req, prefix=5)
    match = cache.match_prefix(MatchPrefixParams(key=None, req=req))
    assert req.uni_radix_prefix_len == 5
    assert req._pic_local_native_hit_spans == {(5, 8)}
    assert sx.pic_combine_cached_tokens(scheduler, req) == 8
    assert not getattr(req, "_pic_recompute_segments", ())
    # The second admission loses the old PIC hit and must publish its snapshot.
    # Supply the empty index list normally produced by the real PIC matcher.
    def miss(p):
        from sglang.srt.mem_cache.base_prefix_cache import MatchResult
        p.req._pic_prefix_indices = torch.empty(0, dtype=torch.int64)
        return MatchResult(0, None, None, None, pic_segment_entries=[None] * len(p.req.pic_segments))
    cache.pic.match_prefix = miss
    cache.match_prefix(MatchPrefixParams(key=None, req=req))
    assert req._pic_local_native_hit_spans == set()
    assert (5, 8) in req._pic_inline_recompute_spans
    assert sx.pic_combine_cached_tokens(scheduler, req) == 5
    assert req.pic_prebase_segments == [(0, 3), (3, 5), (5, 8), (8, 12)]
    assert not hasattr(req, "_pic_combine_hold_hashes")
    cache.pic.match_prefix = lambda p: _FakePic.match_prefix(cache.pic, p)
    cache.match_prefix(MatchPrefixParams(key=None, req=req))
    assert req._pic_local_native_hit_spans == {(5, 8)}
    assert (5, 8) not in req._pic_inline_recompute_spans
    assert sx.pic_combine_cached_tokens(scheduler, req) == 8


def test_pc_covered_cold_retains_fused_hash_and_prefix():
    req = request(cold=True)
    scheduler, cache = local_cache(req, prefix=5)
    cache.match_prefix(MatchPrefixParams(key=None, req=req))
    assert req._pic_home_fused_spans == {(0, 3): 100, (3, 5): 101}
    assert req.uni_radix_prefix_len == 5
    assert sx.pic_combine_cached_tokens(scheduler, req) == 8
    assert not getattr(req, "_pic_inline_recompute_spans", ())


@pytest.mark.parametrize("terminal", ["normal", "queued_cancel", "post_forward_cancel", "submission_failure"])
def test_no_hold_lifetime_is_exact_once(terminal):
    req = request()
    scheduler, cache = local_cache(req)
    req.inflight_middle_chunks = 0
    req._pic_local_native_hit_spans = {(5, 8)}
    req.pic_miss_segments = [(0, 3), (3, 5), (8, 12)]
    if terminal == "normal":
        NebulaSchedulerMixin._pic_finish_disagg_prefill(scheduler, req)
        assert req.cached_tokens == 3
    elif terminal == "post_forward_cancel":
        from sglang.srt.managers.schedule_batch import FINISH_ABORT
        req.to_finish = FINISH_ABORT("cancel after forward")
        NebulaSchedulerMixin._pic_finish_disagg_prefill(scheduler, req)
        assert not req._pic_cache_feedback_ready
    else:
        sx.terminalize_pic_before_forward(scheduler, req, terminal)
    sx.terminalize_pic_combine(scheduler, req)
    assert len(scheduler._pic_out_queue) == 1
    assert scheduler._pic_out_queue[0].pic_load_meta == req.pic_load_meta
    assert sx.cleanup_aborted_combine(scheduler, req) == 0
    assert not hasattr(req, "_pic_combine_hold_hashes")
    assert not getattr(scheduler, "_pic_local_hold_claims", {})
    assert not getattr(scheduler, "_pic_scatter_orphan_deadlines", {})


def test_native_pic_hit_lock_and_queued_eviction_snapshot_store():
    from .test_picache_lifecycle import _pc, _allocate_state
    from sglang.srt.mem_cache.base_prefix_cache import EvictParams
    pc, _, _ = _pc()
    req = request()
    radix = _FakeRadix(p=0, mamba_node=0, slots=torch.empty(0, dtype=torch.int64))
    cache = UniCache(radix=radix, pic=pc)
    scheduler = NS(tree_cache=cache, tp_size=1)
    key = pc.segment_key(req, (5, 8), original=True)
    entry = pc._insert_segment(key, torch.tensor([5, 6, 7]), torch.tensor([50, 51, 52]), 4,
                               seg_token_hash=102)
    initial_hits = entry.hit_count
    assert not NebulaSchedulerMixin._pic_park_combine_until_ready(scheduler, req)
    assert entry.hit_count == initial_hits and entry.lock_ref == 0
    result = cache.match_prefix(MatchPrefixParams(key=None, req=req))
    assert req._pic_local_native_hit_spans == {(5, 8)}
    assert entry.hit_count == initial_hits + 1 and entry.lock_ref == 0
    req.pic_segment_entries = {e.seg_hash: e for e in result.pic_segment_entries if e is not None}
    req.last_node = None
    lock = cache.temporary_match_lock(req)
    assert entry.lock_ref == 1
    cache.unlock(lock)
    assert entry.lock_ref == 0
    assert pc.evict(EvictParams(num_tokens=3)).num_tokens_evicted == 3
    cache.match_prefix(MatchPrefixParams(key=None, req=req))
    assert (5, 8) in req._pic_inline_recompute_spans
    assert sx.pic_combine_cached_tokens(scheduler, req) == 0
    req.pic_miss_segments = [(5, 8)]
    req.pic_segment_entries = {}
    req.pic_settled_miss_segments = set()
    req.pic_miss_segment_slots = {(5, 8): (torch.tensor([70, 71, 72]), torch.tensor([80, 81, 82]), 8)}
    _allocate_state(pc, req, pin_published=False)
    pc._seg_token_hash_from_ids = lambda ids: 102
    pc.cache_unfinished_req(req)
    published = pc._entries[key]
    assert published.full_kv_slots.tolist() == [80, 81, 82]
    assert published.seg_token_hash == 102 and published.lock_ref == 0
    assert pc._pic_residency_deltas[102].op == "store"
    assert not hasattr(req, "_pic_combine_hold_hashes")


@pytest.mark.parametrize("cold", [True, False])
def test_cold_under_pc_compiles_and_publishes_separate_snapshot(monkeypatch, cold):
    from .test_pic_alloc import _make_req, _make_picache, _FakeReqToTokenPool
    from nebula.algorithms import get_algorithm
    from nebula.algorithms.hypic import HYPICSetting
    from nebula.integrations.sglang.cache import allocation
    from nebula.integrations.sglang.cache.prefix_keys import RADIX_PREFIX_SEG0_HASH
    from nebula.integrations.sglang.execution.segment_forward import build_segment_forward
    from nebula.integrations.sglang.execution.segment_plan import cache_only_compile_spans
    pc = _make_picache(get_algorithm("hypic", HYPICSetting(recompute_tokens=0, dummy_tokens=0)))
    pc.mamba_allocator = pc.mamba_pool = None
    req = _make_req()
    req.origin_input_ids = [1, 2, 3, 4, 5, 6, 7]
    req.get_fill_ids = lambda: req.origin_input_ids
    req.pic_segments = [(0, 2), (2, 6), (6, 7)]
    req.pic_segment_cacheable = [True, True, False]
    req.pic_segment_roles = ["system", "chunk", "query"]
    req.pic_combine = [dict(room=1001, seg_index=1, inline_local=True, is_local=True,
                            inline_cold=cold, seg_token_hash=123)]
    source = torch.arange(80, 86)
    cache = UniCache(radix=_FakeRadix(6, 6, source), pic=pc)
    scheduler = NS(tree_cache=cache, tp_size=1)
    assert not NebulaSchedulerMixin._pic_park_combine_until_ready(scheduler, req)
    result = cache.match_prefix(MatchPrefixParams(key=None, req=req))
    req.pic_segment_entries = {e.seg_hash: e for e in result.pic_segment_entries if e is not None}
    req.pic_hit_segments = [(0, 6, RADIX_PREFIX_SEG0_HASH)]
    req.pic_miss_segments = [(6, 7)]
    req.pic_miss_token_positions = torch.tensor([6])
    assert cache_only_compile_spans(req) == [((2, 6), "chunk")]
    pool = _FakeReqToTokenPool(2, 16, None)
    batch = NS(reqs=[req], tree_cache=pc, req_to_token_pool=pool, device="cpu")
    monkeypatch.setattr(allocation, "alloc_req_slots", lambda *a: [0])
    out, _, _ = allocation.alloc_for_extend(batch)
    req.kv.req_pool_idx = 0
    forward = NS(input_ids=torch.tensor([7]), out_cache_loc=out, seq_lens_cpu=torch.tensor([7]),
                 extend_prefix_lens_cpu=[6], extend_seq_lens_cpu=[1], pic_algorithm=pc.algorithm)
    from nebula.integrations.sglang.execution.backend import _is_native_mla_suffix
    req.pic_hit_seam_positions = {}
    assert not _is_native_mla_suffix(batch, forward)
    assert (2, 6) not in req._pic_inline_recompute_spans
    plan = build_segment_forward(batch, forward)
    public = req.pic_miss_segment_slots[(2, 6)][1]
    assert plan.works[0].cache_only and plan.works[0].span == (2, 6)
    torch.testing.assert_close(plan.out_cache_loc[:4], public)
    assert not torch.isin(public, source).any()
    torch.testing.assert_close(pool.req_to_token[0, :6].long(), source)
    pc.cache_unfinished_req(req)
    key = pc.segment_key(req, (2, 6), original=True)
    assert pc._entries[key].seg_token_hash == 123
    torch.testing.assert_close(pc._entries[key].full_kv_slots, public)
    assert pc._pic_residency_deltas[123].op == "store"
    assert req.uni_radix_prefix_len == 6 and req.pic_miss_segments == [(6, 7)]
    assert sx.pic_combine_cached_tokens(scheduler, req) == 6


def test_reenqueue_after_pc_rebase_retains_validated_original_plan(monkeypatch):
    req = request(cold=True)
    scheduler, cache = local_cache(req, prefix=5)
    original_plan = req.pic_combine
    original_spans = req._pic_local_combine_spans
    cache.match_prefix(MatchPrefixParams(key=None, req=req))
    assert req.pic_segments == [(0, 5), (5, 8), (8, 12)]
    def forbidden(*a, **kw):
        pytest.fail("retracted local combine entered arrival ceremony")
    monkeypatch.setattr(sx, "prealloc_and_push_handles", forbidden)
    monkeypatch.setattr(sx, "combine_gate_hashes", forbidden)
    monkeypatch.setattr(sx, "take_over_home_cold", forbidden)
    monkeypatch.setattr(cache, "pin_combine_prefix", forbidden)
    assert not NebulaSchedulerMixin._pic_park_combine_until_ready(scheduler, req)
    assert req._pic_local_combine_spans is original_spans
    assert req.pic_combine is original_plan
    cache.match_prefix(MatchPrefixParams(key=None, req=req))
    assert req.pic_prebase_segments == [(0, 3), (3, 5), (5, 8), (8, 12)]
    assert req._pic_local_native_hit_spans == {(5, 8)}
    assert req._pic_home_fused_spans == {(0, 3): 100, (3, 5): 101}
    assert sx.pic_combine_cached_tokens(scheduler, req) == 8
    assert not hasattr(req, "_pic_combine_hold_hashes")


@pytest.mark.parametrize("plan", ["remote", "empty"])
def test_legacy_plan_without_runtime_keeps_normal_path(monkeypatch, plan):
    from nebula.integrations.sglang.serving import scheduler as scheduler_module
    req, scheduler = request(), owner()
    del scheduler.tp_size
    scheduler._pic_skip_transfer = False
    if plan == "remote":
        req.pic_combine[0]["is_local"] = False
    else:
        req.pic_combine = []
    class NormalPath(Exception): pass
    def unavailable():
        pytest.fail("unpublished parallel runtime queried")
    monkeypatch.setattr(scheduler_module, "get_parallel", unavailable)
    monkeypatch.setattr(sx, "_attn_tp_gt1", lambda s: False)
    monkeypatch.setattr(sx, "prealloc_and_push_handles", lambda *a: (_ for _ in ()).throw(NormalPath()))
    with pytest.raises(NormalPath):
        NebulaSchedulerMixin._pic_park_combine_until_ready(scheduler, req)
    assert not getattr(req, "_pic_zero_remote_local", False)

@pytest.mark.parametrize("tp", [2, 4])
def test_rank_missing_a_local_hit_recomputes_on_all_shards(monkeypatch, tp):
    from .test_picache_lifecycle import _pc

    pc, _, _ = _pc()
    req = request()
    radix = _FakeRadix(p=0, mamba_node=0, slots=torch.empty(0, dtype=torch.int64))
    cache = UniCache(radix=radix, pic=pc)
    scheduler = NS(tree_cache=cache, tp_size=tp)
    pc._pic_scheduler = lambda: scheduler
    key = pc.segment_key(req, (5, 8), original=True)
    entry = pc._insert_segment(key, torch.tensor([5, 6, 7]), torch.tensor([50, 51, 52]), 4,
                               seg_token_hash=102)
    def other_rank_missed(owner, votes):
        assert owner is scheduler
        assert votes[2] == 0
        votes[2] = 1
        return votes
    monkeypatch.setattr(sx, "_home_takeover_max", other_rank_missed)
    assert not NebulaSchedulerMixin._pic_park_combine_until_ready(scheduler, req)
    assert req._pic_zero_remote_local
    cache.match_prefix(MatchPrefixParams(key=None, req=req))
    assert not req._pic_local_native_hit_spans
    assert (5, 8) in req._pic_inline_recompute_spans
    assert req._pic_prefix_indices.numel() == 0
    assert entry.lock_ref == 0


def test_tp_prefix_missing_on_one_rank_and_mismatched_prefix(monkeypatch):
    req = request()
    scheduler, cache = local_cache(req, prefix=5)
    cache.pic._entries[bytes([0, 3])] = object()
    req.uni_radix_prefix_len = 5
    req.pic_prebase_segments = req.pic_segments
    req.pic_segments = req.pic_segments[2:]

    def peer_missing_first_snapshot(owner, votes):
        votes[2] = 1
        return votes

    monkeypatch.setattr(sx, "_home_takeover_max", peer_missing_first_snapshot)
    sx.agree_local_hits(scheduler, req, [object(), None])
    assert req._pic_local_prefix_missing == {(0, 3), (3, 5)}

    monkeypatch.setattr(sx, "_home_takeover_max", lambda owner, votes: votes[:-2] + [5, -3])
    with pytest.raises(RuntimeError, match="consistent radix prefix"):
        sx.agree_local_hits(scheduler, req, [object(), None])
