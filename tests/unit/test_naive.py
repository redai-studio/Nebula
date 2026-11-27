"""Naive reuses KV unchanged and adds recurrent states without transitions."""
import pytest
import torch

from nebula.algorithms import get_algorithm
from nebula.algorithms.hypic import HYPICSetting


def test_naive_has_no_hit_correction_or_dummy_warmup():
    algorithm = get_algorithm("naive")
    settings = algorithm.settings
    assert settings.compose == "addition"
    assert settings.correction_kind is None
    assert not any((settings.position_correction, settings.recompute_positions,
                    settings.dummy_tokens, settings.keep_published_kv,
                    settings.cross_segment_attention, settings.needs_transition_state,
                    settings.needs_prefix_correction))
    assert not settings.needs_conv_tails
    for index in (0, 1, 3):
        for length in (0, 1, 32):
            assert algorithm.recompute_prefix_tokens(index, length) == 0


@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
def test_naive_adds_borrowed_states_and_seeds_forward_rows(dtype):
    algorithm = get_algorithm("naive")
    cached = torch.tensor([2, 11], dtype=dtype).reshape(2, 1, 1, 1)
    fresh = torch.tensor([5], dtype=dtype).reshape(1, 1, 1, 1)
    before = (cached.clone(), fresh.clone())
    initial = torch.zeros(2, 1, 1, 1, dtype=dtype)
    final = torch.zeros(2, 1, 1, 1)
    algorithm.compose_recurrent_states(
        [[(0, 0, None), (1, 0, 0), (0, 1, 1)], []],
        ((cached, None), (fresh, None)), initial, final,
    )
    assert final.flatten().tolist() == [18, 0]
    assert initial.flatten().tolist() == [2, 7]
    assert torch.equal(cached, before[0]) and torch.equal(fresh, before[1])
    assert algorithm.compose_decayed_state(2, 5, None) == 7
    assert algorithm.compose_decayed_state(2, 5, 0.25) == 7
    assert algorithm.compose_decayed_state(2, 5, 0.25, contextual=True) == 5.5


@pytest.mark.parametrize("options", [
    dict(position_correction=True), dict(recompute_positions=True),
    dict(dummy_tokens=1), dict(dummy_content="anchor"), dict(needs_transition_state=True),
    dict(needs_prefix_correction=True), dict(needs_conv_tails=True), dict(compose="transition"),
    dict(keep_published_kv=True), dict(cross_segment_attention=True),
    dict(check_layers=(1,)), dict(recompute_ratio=0.15), dict(min_tokens=1),
])
def test_naive_rejects_correction_settings(options):
    settings = type(get_algorithm("naive").settings)
    with pytest.raises(ValueError, match="naive"):
        settings(**options)


def test_addition_is_not_a_hypic_preset_or_composition():
    assert not hasattr(HYPICSetting, "from_mode")
    assert HYPICSetting().compose == "transition"
    with pytest.raises(ValueError, match="unsupported HYPIC"):
        HYPICSetting(compose="addition")


def test_naive_adds_local_states_but_executes_global_rows_with_their_transition():
    algorithm = get_algorithm('naive')
    cached = torch.tensor([2.,7.]).reshape(2,1,1,1)
    fresh = torch.tensor([3.,11.]).reshape(2,1,1,1)
    transition = torch.tensor([.5,.25]).reshape(2,1,1,1)
    initial = torch.zeros_like(fresh)
    final = torch.zeros(1,1,1,1)
    algorithm.compose_recurrent_states([[(0,0,None),(1,0,0),(0,1,None),(1,1,1)]],
        ((cached,None),(fresh,transition)),initial,final)
    assert initial.flatten().tolist() == [2.,11.]
    assert final.item() == 13.75
