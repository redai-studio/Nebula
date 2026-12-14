"""Custom dummy text overrides the BOS-prefix count."""
from types import SimpleNamespace

import pytest

from nebula.integrations.sglang.serving.segments import get_pic_prefix_dummy_ids


@pytest.mark.parametrize("count", [0, 1, 4, 16])
def test_dummy_prefix_has_exact_bos_count(count):
    assert get_pic_prefix_dummy_ids(SimpleNamespace(bos_token_id=7), count) == [7] * count
    assert get_pic_prefix_dummy_ids(None, count, bos_token_id=9) == [9] * count


def test_zero_dummy_count_requires_no_tokenizer():
    assert get_pic_prefix_dummy_ids(None, 0) == []


@pytest.mark.parametrize("count,token", [(-1, 7), (True, 7), (4.0, 7), (4, None), (4, -1)])
def test_invalid_count_or_missing_bos_is_not_silently_ignored(count, token):
    with pytest.raises(ValueError):
        get_pic_prefix_dummy_ids(None, count, bos_token_id=token)


@pytest.mark.parametrize('count', [0, 1, 5])
def test_custom_dummy_content_uses_complete_encoding_without_special_tokens(count):
    from unittest.mock import Mock

    tokenizer = SimpleNamespace(encode=Mock(return_value=[11, 12, 13]))
    assert get_pic_prefix_dummy_ids(tokenizer, count, content='system prompt') == [11, 12, 13]
    tokenizer.encode.assert_called_once_with('system prompt', add_special_tokens=False)


@pytest.mark.parametrize('tokenizer,content,count', [
    (None, 'hello', 4), (SimpleNamespace(encode=lambda *a, **k: []), ' ', 4),
    (None, '', 4), (None, 'hello', 0),
])
def test_invalid_custom_dummy_content_is_rejected(tokenizer, content, count):
    with pytest.raises(ValueError):
        get_pic_prefix_dummy_ids(tokenizer, count, content=content)


@pytest.mark.parametrize('flags,explicit,scatter,meta,expected', [
    ([True, True, True, False], None, False, None, ['chunk', 'chunk', 'chunk', 'query']),
    ([False, True, False, True, False], None, False, None, ['system', 'chunk', 'global', 'chunk', 'query']),
    ([True], None, False, None, ['chunk']),
    ([True], ['system'], False, None, ['system']),
    ([True], None, True, {'seg_index': 0}, ['chunk']),
    ([True], None, True, {'seg_index': 2}, ['chunk']),
    ([False], None, False, None, ['query']),
    ([True, False], ['chunk', 'query'], False, None, ['chunk', 'query']),
    ([False, False], ['chunk', 'query'], False, None, ['chunk', 'query']),
])
def test_only_chunk_roles_receive_dummy(flags, explicit, scatter, meta, expected):
    from nebula.integrations.sglang.serving.segments import resolve_segment_roles, segment_dummy_ids

    req = SimpleNamespace(pic_segments=[(i, i+1) for i in range(len(flags))],
        pic_segment_cacheable=flags, pic_segment_roles=explicit,
        pic_scatter_single_seg=scatter, pic_scatter_meta=meta)
    req.pic_segment_roles = resolve_segment_roles(req)
    assert req.pic_segment_roles == expected
    for index, role in enumerate(expected):
        assert segment_dummy_ids((7, 7), role, local=flags[index]) == ((7, 7) if flags[index] and role == 'chunk' else ())


@pytest.mark.parametrize('roles', [['chunk'], ['query', 'chunk'], ['chunk', 'system'], ['system', 'bad'], ['global', 'query']])
def test_invalid_role_layout_is_rejected(roles):
    from nebula.integrations.sglang.serving.segments import resolve_segment_roles

    req = SimpleNamespace(pic_segments=[(0, 1), (1, 2)],
        pic_segment_cacheable=[True, False], pic_segment_roles=roles)
    with pytest.raises(ValueError):
        resolve_segment_roles(req)


def test_cache_identity_depends_on_compilation_recipe_not_placement():
    from nebula.integrations.sglang.cache.prefix_keys import segment_cache_key
    from nebula.integrations.sglang.serving.segments import segment_hash

    req = SimpleNamespace(origin_input_ids=[1,2,1,2],pic_segments=[(0,2),(2,4)],
        pic_segment_cacheable=[True,True],pic_segment_roles=['system','chunk'])
    system = segment_cache_key(req,(0,2))
    chunk = segment_cache_key(req,(2,4),dummy_ids=(7,7))
    assert system == segment_hash([1,2]) and system != chunk
    assert segment_cache_key(req,(0,2)) == system
    assert segment_cache_key(req,(2,4),dummy_ids=(8,8)) != chunk
    assert segment_cache_key(req,(2,4)) == system
    assert segment_cache_key(req,(2,4),recurrent_prefix=8) != system
    req.origin_input_ids = [9,9,1,2]
    req.pic_segment_roles = ['chunk','chunk']
    assert segment_cache_key(req,(2,4),dummy_ids=(7,7)) == chunk
    req.pic_prebase_segments = req.pic_segments
    req.pic_prebase_roles = req.pic_segment_roles
    req.pic_prebase_cacheable = req.pic_segment_cacheable
    req.pic_segments = [(0,4)]
    req.pic_segment_roles = ['system']
    req.pic_segment_cacheable = [False]
    assert segment_cache_key(req,(2,4),dummy_ids=(7,7),original=True) == chunk


def test_segment_role_index_is_local_to_one_layout():
    from nebula.integrations.sglang.cache.prefix_keys import segment_cache_key, segment_role_index

    req = SimpleNamespace(
        origin_input_ids=[1, 2, 3, 4], pic_segments=[(0, 2), (2, 4)],
        pic_segment_roles=['chunk', 'query'], pic_segment_cacheable=[True, False],
    )
    args = dict(dummy_ids=(7,), recurrent_prefix=1)
    chunk = segment_cache_key(req, (0, 2), **args)
    req.pic_prebase_segments = req.pic_segments
    req.pic_prebase_roles = req.pic_segment_roles
    req.pic_prebase_cacheable = req.pic_segment_cacheable
    req.pic_segment_roles = ['system', 'query']
    for original in (True, False):
        index = segment_role_index(req, original=original)
        key = segment_cache_key(req, (0, 2), original=original, role_index=index, **args)
        assert (key == chunk) is original


def test_segment_key_ignores_radix_scopes_but_reads_current_ids():
    from nebula.integrations.sglang.cache.prefix_keys import ScopedTokens, segment_cache_key

    spans = [(0, 2), (2, 4)]
    req = SimpleNamespace(origin_input_ids=[1, 2, 1, 2], pic_segments=spans,
                          pic_segment_cacheable=[True, True])
    key = segment_cache_key(req, spans[0], dummy_ids=(7,))
    req.origin_input_ids = ScopedTokens(req.origin_input_ids, [(0, 2, b"a"*16), (2, 4, b"b"*16)])
    assert req.origin_input_ids[:2] != req.origin_input_ids[2:]
    assert segment_cache_key(req, spans[1], dummy_ids=(7,)) == key
    assert segment_cache_key(req, spans[1], dummy_ids=(8,)) != key
    req.origin_input_ids[3] = 9
    assert segment_cache_key(req, spans[1], dummy_ids=(7,)) != key


def test_packed_segment_digests_match_individual_conversion():
    from array import array
    from nebula.integrations.sglang.cache.prefix_keys import (
        scope_request_tokens, segment_cache_key, segment_role_index,
    )

    spans = [(0, 2), (2, 4)]

    def request(ids):
        req = SimpleNamespace(origin_input_ids=ids, pic_segments=spans,
                              pic_segment_cacheable=[True, True], pic_segment_roles=["chunk"] * 2)
        scope_request_tokens(req, SimpleNamespace(name="epic", settings=()), dummy_ids=(7,))
        return req

    values = [-(1 << 31), 5, 6, (1 << 31) - 1]
    req = request(array("q", values))
    assert req.origin_input_ids.scopes == request(values).origin_input_ids.scopes
    for token in (6, 9):
        req.origin_input_ids[2] = token
        index = segment_role_index(req, original=True, pack_ids=True)
        for span in spans:
            for dummy in ((), (7,)):
                assert segment_cache_key(req, span, role_index=index, dummy_ids=dummy) == (
                    segment_cache_key(req, span, dummy_ids=dummy)
                )
    req.origin_input_ids[3] += 1
    index = segment_role_index(req, original=True, pack_ids=True)
    assert segment_cache_key(req, spans[0], role_index=index) == segment_cache_key(req, spans[0])
    with pytest.raises(OverflowError):
        segment_cache_key(req, spans[1], role_index=index)


def test_single_scatter_digest_tracks_content_and_recipe(monkeypatch):
    from array import array
    from unittest.mock import Mock

    from nebula.integrations.sglang.cache import prefix_keys

    req = SimpleNamespace(origin_input_ids=array("q", [1, 2]), pic_segments=[(0, 2)],
                          pic_segment_cacheable=[True], pic_scatter_single_seg=True)
    digest = Mock(wraps=prefix_keys.segment_hash)
    monkeypatch.setattr(prefix_keys, "segment_hash", digest)
    key = prefix_keys.segment_cache_key
    initial = key(req, (0, 2))
    assert key(req, (0, 2)) == initial and digest.call_count == 1
    req.origin_input_ids[1] = 3
    edited = key(req, (0, 2))
    assert edited != initial
    with_dummy = key(req, (0, 2), dummy_ids=(7,))
    assert with_dummy != edited
    req.pic_segment_roles = ["system"]
    assert key(req, (0, 2), dummy_ids=(7,)) == edited
    assert digest.call_count == 4
