"""Selector math, algorithm-owned settings, and chunk alignment."""
import msgspec
import pytest
import torch

from nebula.algorithms.a3 import A3Algorithm, A3Setting
from nebula.algorithms.cacheblend import CacheBlendAlgorithm, CacheBlendSetting
from nebula.algorithms.interface import TokenSelectionInput


ALGORITHMS = [(A3Algorithm, A3Setting), (CacheBlendAlgorithm, CacheBlendSetting)]


def selection_state():
    chunks = tuple((start, start + 3) for start in (2, 9))
    old = torch.arange(6, dtype=torch.float32).reshape(6, 1, 1)
    fresh = old + torch.tensor([1, 3, 2, 6, 4, 5]).reshape(6, 1, 1)
    return TokenSelectionInput(
        fresh_k_by_chunk=tuple(fresh.split(3)),
        old_k_by_chunk=tuple(old.split(3)),
        query_q=-torch.ones((1, 1, 1)),
        hit_chunks=chunks,
    )


@pytest.mark.parametrize("algorithm, settings, expected, minimum", [
    (A3Algorithm, A3Setting, [2, 3, 4], [4]),
    (CacheBlendAlgorithm, CacheBlendSetting, [9, 10, 11], [9]),
])
def test_selector_math_and_minimum_one(algorithm, settings, expected, minimum):
    state = selection_state()
    assert algorithm(settings(recompute_ratio=0.5)).select(state).tolist() == expected
    assert algorithm(settings(recompute_ratio=0.01)).select(state).tolist() == minimum
    assert algorithm(settings(recompute_tokens=3)).select(state).tolist() == expected
    assert algorithm(settings(recompute_tokens=1)).select(state).tolist() == minimum
    assert algorithm(settings(recompute_tokens=99)).select(state).tolist() == [2, 3, 4, 9, 10, 11]
    for options in (dict(recompute_tokens=0), dict(recompute_ratio=0)):
        configured = algorithm(settings(**options))
        assert configured.recompute_prefix_tokens(1, 6) == 0
        assert configured.select(state).numel() == 0


@pytest.mark.parametrize("algorithm", [A3Algorithm(), CacheBlendAlgorithm()])
def test_selector_keeps_chunk_alignment_error(algorithm):
    state = selection_state()
    field = "fresh_k_by_chunk" if isinstance(algorithm, A3Algorithm) else "old_k_by_chunk"
    state = msgspec.structs.replace(state, **{field: getattr(state, field)[:1]})
    with pytest.raises(AssertionError, match="align 1:1"):
        algorithm.select(state)


@pytest.mark.parametrize("algorithm, settings", ALGORITHMS)
@pytest.mark.parametrize("min_tokens, expected", [
    (0, (0, 1, 2)), (2, (1, 2)), (3, (2,)), (4, ()),
])
def test_checkpoint_candidate_chunks(algorithm, settings, min_tokens, expected):
    chunks = ((0, 0), (1, 3), (4, 7))
    configured = algorithm(settings(min_tokens=min_tokens))
    assert configured.candidate_chunks(chunks) == tuple(chunks[i] for i in expected)
    assert configured.candidate_chunks(()) == ()
    if min_tokens <= 0:
        assert configured.candidate_chunks(chunks) is chunks


@pytest.mark.parametrize("algorithm, settings", ALGORITHMS)
@pytest.mark.parametrize("invalid", [
    dict(check_layers=()), dict(check_layers=(True,)), dict(check_layers=[1]),
    dict(recompute_ratio=-0.1), dict(recompute_tokens=0, recompute_ratio=0.1),
    dict(min_tokens=-1), dict(recompute_positions=True),
])
def test_checkpoint_settings_preserve_validation(algorithm, settings, invalid):
    with pytest.raises(ValueError):
        settings(**invalid)


@pytest.mark.parametrize("algorithm, settings", ALGORITHMS)
def test_settings_are_owned_and_keep_defaults(algorithm, settings):
    configured = algorithm()
    assert type(configured.settings) is settings
    assert configured.settings.check_layers == (1,)
    assert configured.settings.recompute_ratio == 0.15
    assert configured.settings.min_tokens == 0
    assert configured.settings.dummy_tokens == 0
    other = next(cls for _, cls in ALGORITHMS if cls is not settings)
    with pytest.raises(TypeError, match="requires"):
        algorithm(other())


def test_settings_are_bound_and_absent_from_execution_state():
    algorithm = CacheBlendAlgorithm(CacheBlendSetting(check_layers=(2,), recompute_ratio=0.5))
    state = selection_state()
    assert algorithm.settings.check_layers == (2,)
    assert algorithm.select(state).tolist() == [9, 10, 11]
    assert not hasattr(state, "context") and not hasattr(state, "config")
    assert not hasattr(state.hit_chunks[0], "seg_hash")
