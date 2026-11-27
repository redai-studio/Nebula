"""Paper LegoLink parameters use native prefix correction, never checkpoint selection."""
import pytest

from nebula.algorithms import get_algorithm
from nebula.algorithms.epic import EPICAlgorithm, EPICSetting


def test_epic_defaults_are_legolink_16_from_the_first_layer():
    algorithm = get_algorithm("epic")
    settings = algorithm.settings
    assert settings.recompute_tokens == 16 and settings.dummy_tokens == 0
    assert settings.correction_kind == "range"
    assert settings.position_correction and settings.recompute_positions
    assert settings.check_layers == () and settings.recompute_ratio is None
    assert algorithm.recompute_prefix_tokens(0, 512) == 0
    assert algorithm.recompute_prefix_tokens(1, 512) == 16
    assert algorithm.recompute_prefix_tokens(3, 10) == 10
    assert algorithm.recompute_prefix_tokens(1, 0) == 0


def test_legolink_zero_requires_explicit_dummy_count():
    algorithm = EPICAlgorithm(EPICSetting(recompute_tokens=0, dummy_tokens=4))
    assert not algorithm.settings.recompute_positions
    assert algorithm.settings.dummy_tokens == 4
    assert algorithm.recompute_prefix_tokens(1, 512) == 0
    assert EPICSetting(recompute_tokens=0).dummy_tokens == 0


@pytest.mark.parametrize("tokens", [0, 8, 16])
def test_epic_and_hypic_share_full_attention_prefix_selection(tokens):
    from nebula.algorithms.hypic import HYPICAlgorithm, HYPICSetting

    epic = EPICAlgorithm(EPICSetting(recompute_tokens=tokens))
    hypic = HYPICAlgorithm(HYPICSetting(recompute_tokens=tokens))
    assert type(epic).recompute_prefix_tokens is type(hypic).recompute_prefix_tokens
    for index in (0, 1, 3):
        for length in (0, 1, 8, 16, 128):
            assert epic.recompute_prefix_tokens(index, length) == hypic.recompute_prefix_tokens(index, length)


@pytest.mark.parametrize("options", [
    dict(recompute_tokens=-1), dict(recompute_tokens=0.5), dict(recompute_tokens=True),
    dict(dummy_tokens=-1), dict(dummy_tokens=4.0), dict(dummy_tokens=True),
    dict(check_layers=(1,)), dict(recompute_ratio=1.1), dict(min_tokens=1),
    dict(position_correction=False),
])
def test_epic_rejects_invalid_counts_and_checkpoint_parameters(options):
    with pytest.raises(ValueError):
        EPICSetting(**options)
