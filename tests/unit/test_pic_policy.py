"""HYPIC is parameterized by positional correction and a seam budget."""
import sys

import pytest

from nebula.algorithms.hypic import HYPICSetting, HYPICAlgorithm


def test_hypic_paper_defaults():
    settings = HYPICSetting()
    assert settings.compose == "transition"
    assert settings.position_correction and settings.recompute_positions
    assert settings.recompute_tokens == 8 and settings.dummy_tokens == 0
    assert settings.needs_transition_state and settings.needs_conv_tails
    assert settings.needs_prefix_correction and settings.keep_published_kv


@pytest.mark.parametrize("rope, tokens", [(False, 0), (True, 0), (True, 8), (True, 16)])
def test_hypic_parameters_resolve_without_presets(rope, tokens):
    settings = HYPICSetting(position_correction=rope, recompute_tokens=tokens)
    assert settings.position_correction is rope
    assert settings.recompute_positions is (tokens > 0)
    assert settings.needs_prefix_correction is (tokens > 0)
    assert settings.cross_segment_attention is rope
    assert settings.dummy_tokens == 0
    assert not hasattr(HYPICSetting, "from_mode")


@pytest.mark.parametrize("options", [
    dict(position_correction=False), dict(compose="addition"), dict(compose=None),
    dict(recompute_tokens=-1), dict(recompute_tokens=0.5), dict(recompute_tokens=True),
    dict(check_layers=(1,)), dict(recompute_tokens=0, recompute_ratio=0.15), dict(min_tokens=1),
])
def test_hypic_rejects_invalid_parameters(options):
    with pytest.raises(ValueError):
        HYPICSetting(**options)


@pytest.mark.parametrize("tokens, expected", [(0, 0), (2, 2), (8, 5)])
def test_hypic_full_attention_seam_preserves_only_first_chunk(tokens, expected):
    algorithm = HYPICAlgorithm(HYPICSetting(recompute_tokens=tokens))
    assert algorithm.recompute_prefix_tokens(0, 5) == 0
    assert algorithm.recompute_prefix_tokens(1, 5) == expected
    assert algorithm.cold_recompute_prefix_tokens(5) == tokens
    assert algorithm.recompute_prefix_tokens(1, 1) == min(tokens, 1)
    assert algorithm.recompute_prefix_tokens(1, 0) == 0


@pytest.mark.parametrize("ratio, short, long", [(0, 0, 0), (0.25, 1, 4), (1, 3, 16)])
def test_prefix_budget_ratio_is_per_segment(ratio, short, long):
    from nebula.algorithms.epic import EPICAlgorithm, EPICSetting

    for algorithm in (HYPICAlgorithm(HYPICSetting(recompute_ratio=ratio)),
                      EPICAlgorithm(EPICSetting(recompute_ratio=ratio))):
        assert algorithm.settings.recompute_tokens is None
        assert algorithm.settings.recompute_positions is bool(ratio)
        assert algorithm.recompute_prefix_tokens(0, 16) == 0
        assert algorithm.recompute_prefix_tokens(1, 3) == short
        assert algorithm.recompute_prefix_tokens(2, 16) == long
        assert algorithm.cold_recompute_prefix_tokens(16) == long


def test_zero_seam_does_not_disable_redknot_head_correction():
    from nebula.algorithms.redknot import RedKnotAlgorithm, RedKnotSetting

    assert HYPICAlgorithm(HYPICSetting(recompute_tokens=0)).recompute_prefix_tokens(1, 16) == 0
    redknot = RedKnotAlgorithm(RedKnotSetting())
    assert redknot.recompute_prefix_tokens(1, 16) == 16
    assert redknot.cold_recompute_prefix_tokens(16) == 0


def test_policy_is_frozen_and_hashable():
    algorithm = HYPICAlgorithm()
    assert hash(algorithm) == hash(HYPICAlgorithm())
    with pytest.raises((AttributeError, TypeError)):
        algorithm.settings.position_correction = False


@pytest.mark.parametrize("source_dtype", ["float32", "bfloat16"])
def test_composition_preserves_order_seeds_and_borrowed_states(source_dtype):
    import torch

    dtype = getattr(torch, source_dtype)
    cached = tuple(torch.tensor(values, dtype=dtype).reshape(-1, 1, 1, 1)
                   for values in ([2, 11], [3, 13]))
    fresh = tuple(torch.tensor([value], dtype=dtype).reshape(1, 1, 1, 1)
                  for value in (5, 7))
    sources = (cached, fresh)
    before = tuple(t.clone() for pair in sources for t in pair)
    initial = torch.zeros(2, 1, 1, 1, dtype=torch.bfloat16)
    final = torch.zeros(2, 1, 1, 1)

    HYPICAlgorithm().compose_recurrent_states(
        [[(0, 0, None), (1, 0, 0), (0, 1, 1)], []],
        sources, initial, final,
    )

    # 0*3+2 = 2; 2*7+5 = 19; 19*13+11 = 258.
    assert final.flatten().tolist() == [258, 0]
    assert initial.flatten().tolist() == [2, 19]
    for old, current in zip(before, (t for pair in sources for t in pair)):
        assert torch.equal(old, current)


def test_cpu_composes_one_source_without_triton(monkeypatch):
    import torch

    monkeypatch.setitem(sys.modules, "triton", None)
    monkeypatch.delitem(sys.modules, "nebula.algorithms.hypic.state_compose", raising=False)
    shape = (1, 1, 1, 1)
    sources = ((torch.full(shape, 3.0), torch.full(shape, 4.0)),)
    initial = torch.zeros(shape)
    final = torch.full(shape, 2.0)

    HYPICAlgorithm().compose_recurrent_states([[(0, 0, 0)]], sources, initial, final)

    assert initial.item() == 2.0
    assert final.item() == 11.0


def test_decayed_state_composition_uses_transition_math():
    assert HYPICAlgorithm().compose_decayed_state(2, 5, 0.25) == 5.5
