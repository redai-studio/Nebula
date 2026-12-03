"""A prefix may share global work, but never a different local computation."""
from array import array

import torch
import pytest

from nebula.integrations.sglang.cache.prefix_keys import ScopedTokens
from sglang.srt.mem_cache.base_prefix_cache import InsertParams, MatchPrefixParams
from sglang.srt.mem_cache.radix_cache import RadixCache, RadixKey


def matched_slots(cache, key):
    result = cache.match_prefix(MatchPrefixParams(key=key))
    return cache.path_device_indices(result.last_device_node)[:result.device_prefix_len].tolist()


def test_local_global_identity_controls_real_radix_match_and_insert_dedup():
    cache = RadixCache.create_simulated()
    ids = [11, 12, 13, 14, 15, 16]
    local = RadixKey(ScopedTokens(ids, [(2, 4, b'a'*16)]))
    contextual = RadixKey(ScopedTokens(ids))
    cache.insert(InsertParams(key=local, value=torch.arange(100, 106)))
    assert cache.match_prefix(MatchPrefixParams(key=contextual)).device_prefix_len == 2
    assert matched_slots(cache, contextual) == [100, 101]
    inserted = cache.insert(InsertParams(key=contextual, value=torch.arange(200, 206)))
    assert inserted.prefix_len == 2
    assert matched_slots(cache, contextual) == [100, 101, 202, 203, 204, 205]
    assert matched_slots(cache, local) == list(range(100, 106))


@pytest.mark.parametrize("algorithm_name", ["a3", "cacheblend"])
@pytest.mark.parametrize(
    "warm_docs,scored,native,prefix_len",
    [
        (0, False, False, 2),  # cold compile only
        (1, True, False, 4),   # a corrected hit followed by a cold document
        (2, True, False, 9),   # completed selector, followed by query and decode
        (2, False, False, 2),  # copied hits without completion of the selector
        (0, False, True, 9),   # native causal prefill and decode
    ],
    ids=["cold", "mixed", "corrected", "uncorrected", "native"],
)
def test_checkpoint_publishes_only_completed_request_prefix(
    algorithm_name, warm_docs, scored, native, prefix_len
):
    from nebula.algorithms import get_algorithm
    from nebula.integrations.sglang.cache.prefix_keys import scope_request_tokens
    from sglang.srt.mem_cache.common import release_kv_cache
    from sglang.test.test_utils import published_topology
    from .test_fixed_partition import caches, req_for

    with published_topology(device="cpu") as args:
        args._mamba_cache_chunk_size = 1
        algorithm = get_algorithm(algorithm_name)
        uni, freed, _ = caches(kv=64, algorithm=algorithm)
        uni.pic.mamba_allocator = None
        req = req_for(list(range(11, 20)))
        # The prompt ends at position 8; the last KV row was produced by decode.
        req.origin_input_ids = req.origin_input_ids[:8]
        req.pic_segments = [(0, 2), (2, 4), (4, 6), (6, 8)]
        req.pic_segment_cacheable = [False, not native, not native, False]
        req.pic_segment_roles = ["system", "chunk", "chunk", "query"]
        scope_request_tokens(req, algorithm)
        docs = [] if native else req.pic_segments[1:3]
        req.pic_hit_segments = [(s, e, uni.pic.segment_key(req, (s, e))) for s, e in docs[:warm_docs]]
        req.pic_miss_segments = [span for span in req.pic_segments if span not in docs[:warm_docs]]
        req._pic_independent_compile_spans = set(docs[warm_docs:])
        req.pic_global_scoring_len = len(req.origin_input_ids) if scored else 0
        for start, end in docs[warm_docs:]:
            private = uni.req_to_token_pool.req_to_token[0, start:end]
            public = torch.arange(start + 200, end + 200)
            req.pic_miss_segment_slots[start, end] = (private, public, None)
            req.pic_inflight_tokens += private.numel() + public.numel()
        uni.pic.add_inflight(req.pic_inflight_tokens, 0)

        key = RadixKey(req.full_untruncated_fill_ids)
        release_kv_cache(req, uni, checkpoint=True)
        assert matched_slots(uni.radix, key) == list(range(100, 100 + prefix_len))
        assert sorted(i for slots in freed for i in slots.tolist()) == list(range(100 + prefix_len, 109))
        for span in docs[warm_docs:]:
            assert uni.pic.segment_key(req, span) in uni.pic._entries


@pytest.mark.parametrize("algorithm_name,legacy_match", [("a3", 2), ("cacheblend", 2), ("hypic", 6)])
def test_old_selector_cache_identity_matches_only_global_tokens(algorithm_name, legacy_match):
    from types import SimpleNamespace
    from nebula.algorithms import get_algorithm
    from nebula.integrations.sglang.cache.prefix_keys import scope_request_tokens
    from nebula.integrations.sglang.serving.segments import segment_hash

    algorithm = get_algorithm(algorithm_name)
    ids = list(range(6))
    req = SimpleNamespace(origin_input_ids=ids, pic_segments=[(0, 2), (2, 4), (4, 6)],
                          pic_segment_roles=["system", "chunk", "query"],
                          pic_segment_cacheable=[False, True, False])
    scope_request_tokens(req, algorithm)
    recipe = repr((algorithm.name, algorithm.settings)).encode()
    old_chunk = segment_hash(ids[2:4], context=b"Nebula-prefix-v1\0" + recipe + b"chunk\0")
    old_key = RadixKey(ScopedTokens(ids, [(2, 4, old_chunk)]))
    assert old_key.match(RadixKey(req.origin_input_ids)) == legacy_match


def test_different_local_scope_forks_at_its_start_and_keeps_global_prefix():
    a = RadixKey(ScopedTokens([1, 2, 3, 4, 5], [(2, 4, b'a'*16)]))
    b = RadixKey(ScopedTokens([1, 2, 3, 4, 5], [(2, 4, b'b'*16)]))
    assert a.match(b) == 2
    assert a.child_key_at(2) != b.child_key_at(2)
    assert a[:2].match(RadixKey(array('q', [1, 2]))) == 2
    assert list(a.token_ids) == [1, 2, 3, 4, 5]


def test_scope_slices_concat_copy_pickle_and_decode_keep_real_tokens():
    import copy
    import pickle
    from sglang.srt.mem_cache.radix_cache import copy_key_tokens, concat_key_tokens
    tokens = ScopedTokens([1,2,3,4,5], [(1,3,b'a'*16),(4,5,b'b'*16)])
    for clone in [copy.copy(tokens), pickle.loads(pickle.dumps(tokens)), copy_key_tokens(tokens)]:
        assert clone == tokens
        assert clone.scopes == tokens.scopes
    joined = concat_key_tokens(tokens[:2], tokens[2:])
    assert joined == tokens
    joined.extend(array('q', [6,7]))
    assert list(joined) == [1,2,3,4,5,6,7]
    assert joined.scopes == tokens.scopes
    assert array('q', [1,2]) == ScopedTokens([1,2])
    assert not ScopedTokens([1,2]) == [3,4]


def test_recipe_captures_full_local_object_and_terminal_behavior():
    from types import SimpleNamespace
    from nebula.algorithms import get_algorithm
    from nebula.integrations.sglang.cache.prefix_keys import scope_request_tokens
    def req(segments, flags):
        r=SimpleNamespace(origin_input_ids=array('q',[1,2,3,4]),
            full_untruncated_fill_ids=array('q',[1,2,3,4]), pic_segments=segments,
            pic_segment_cacheable=flags, pic_segment_roles=None)
        scope_request_tokens(r,get_algorithm('hypic'))
        return r
    a=req([(0,1),(1,2),(2,4)],[False,True,False])
    b=req([(0,1),(1,3),(3,4)],[False,True,False])
    assert RadixKey(a.origin_input_ids).match(RadixKey(b.origin_input_ids)) == 1
    terminal=req([(0,1),(1,4)],[False,True])
    nonterminal=SimpleNamespace(origin_input_ids=array('q',[1,2,3,4,5]),
        full_untruncated_fill_ids=array('q',[1,2,3,4,5]),pic_segments=[(0,1),(1,4),(4,5)],
        pic_segment_cacheable=[False,True,False],pic_segment_roles=None)
    scope_request_tokens(nonterminal,get_algorithm('hypic'))
    assert RadixKey(terminal.origin_input_ids).match(RadixKey(nonterminal.origin_input_ids)) == 1
    # Decoding never turns the originally terminal compile into a contextual seam.
    terminal.full_untruncated_fill_ids.extend([5])
    scope_request_tokens(terminal,get_algorithm('hypic'))
    assert terminal.origin_input_ids.scopes == terminal.full_untruncated_fill_ids.scopes


@pytest.mark.parametrize('page_size', [1,2,4])
@pytest.mark.parametrize('bigram', [False,True])
def test_host_hash_identity_preserves_global_pages_and_survives_node_splits(page_size,bigram):
    from sglang.srt.mem_cache.cpp_utils.native_hash import get_native_hash
    ids=list(range(12))
    native=RadixKey(array('q',ids),is_bigram=bigram)
    global_=RadixKey(ScopedTokens(ids),is_bigram=bigram)
    local=RadixKey(ScopedTokens(ids,[(6,10,b'a'*16)]),is_bigram=bigram)
    raw_hashes=get_native_hash(native,None,page_size)
    assert get_native_hash(global_,None,page_size)==raw_hashes
    hashes=get_native_hash(local,None,page_size)
    shared_pages=(6-int(bigram))//page_size
    assert hashes[:shared_pages]==raw_hashes[:shared_pages]
    assert hashes[shared_pages:]!=raw_hashes[shared_pages:]
    first=get_native_hash(local[:4],None,page_size)
    suffix=get_native_hash(local[4:],bytes.fromhex(first[-1]),page_size)
    assert first+suffix==hashes
    assert list(local.token_ids)==ids


def test_hash_limit_and_unpaged_hash_keep_semantic_identity():
    from sglang.srt.mem_cache.cpp_utils.native_hash import get_native_hash
    tokens=ScopedTokens([1,2,3,4,5,6],[(2,4,b'a'*16)])
    limited=RadixKey(tokens,limit=5)
    assert get_native_hash(limited,None,1)==get_native_hash(RadixKey(tokens[:5]),None,1)
    assert get_native_hash(limited,None)!=get_native_hash(RadixKey(array('q',tokens[:5])),None)


def test_waiting_queue_uses_scoped_identity_after_first_cache_match(monkeypatch):
    from types import SimpleNamespace
    from sglang.srt.managers import schedule_policy as policy
    from nebula.algorithms import get_algorithm
    from nebula.integrations.sglang.cache.prefix_keys import scope_request_tokens
    def match(req,cache,prefix):
        scope_request_tokens(req,get_algorithm('hypic'))
        req.prefix_len=0
    monkeypatch.setattr(policy,'match_kv_cache',match)
    monkeypatch.setattr(policy,'IN_BATCH_PREFIX_CACHING_CHECK_THRESHOLD',16)
    monkeypatch.setattr(policy,'IN_BATCH_PREFIX_CACHING_DEPRIORITIZE_THRESHOLD',4)
    def req(rid,local):
        return SimpleNamespace(rid=rid,origin_input_ids=array('q',range(8)),output_ids=array('q'),
            pic_segments=[(0,2),(2,6),(6,8)],pic_segment_cacheable=[False,local,False],
            pic_segment_roles=None,extra_key=None,cache_salt=None)
    scheduler=SimpleNamespace(tree_cache=None,waiting_queue_radix_tree=RadixCache.create_simulated())
    assert policy.SchedulePolicy._compute_prefix_matches(scheduler,[req('local',True),req('global',False),req('same-global',False)],None)=={'same-global'}
