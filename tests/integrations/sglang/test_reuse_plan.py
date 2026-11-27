from types import SimpleNamespace

import pytest
import torch

from nebula.algorithms.hypic import HYPICAlgorithm, HYPICSetting
from nebula.integrations.sglang.execution.segment_plan import prepare_reuse_plan, reset_reuse_plan


@pytest.mark.parametrize("rope,budget", [
    (False, {"recompute_tokens": 0}),
    (True, {"recompute_tokens": 0}),
    (True, {"recompute_tokens": 2}),
    (True, {"recompute_ratio": 1.0}),
])
def test_reuse_keeps_first_segment_and_recomputes_only_later_seam(rope, budget):
    req = SimpleNamespace(pic_segments=[(0, 3), (3, 6), (6, 7), (7, 8)],
                          pic_segment_cacheable=[True,True,True,False],
                          pic_segment_roles=["system", "chunk", "chunk", "query"])
    slots = [torch.arange(3), torch.arange(10, 13), torch.tensor([20]), None]
    policy = HYPICAlgorithm(HYPICSetting(position_correction=rope, **budget))
    reset_reuse_plan(req, policy.settings)
    reused = prepare_reuse_plan(
        req, policy, slots,
        has_state=True,
    )
    expected = [0, 1, 2, 12, 20] if policy.settings.recompute_positions else [0, 1, 2, 10, 11, 12, 20]
    assert torch.cat(reused).tolist() == expected
    if policy.settings.recompute_positions:
        assert req.pic_hit_seam_positions == {(3, 6): [3, 4]}
    assert slots[1].tolist() == [10, 11, 12]


@pytest.mark.parametrize("algorithm_name", ["hypic", "epic"])
def test_full_attention_can_recompute_an_entire_short_hit(algorithm_name):
    from nebula.algorithms import get_algorithm

    algorithm = get_algorithm(algorithm_name)
    req = SimpleNamespace(pic_segments=[(0, 2), (2, 5), (5, 6)],
                          pic_segment_cacheable=[True,True,False],
                          pic_segment_roles=["system", "chunk", "query"])
    reset_reuse_plan(req, algorithm.settings)
    reused = prepare_reuse_plan(req, algorithm, [torch.arange(2), torch.arange(3), None])
    assert torch.cat(reused).tolist() == [0, 1]
    assert req.pic_hit_seam_positions == {(2, 5): [2, 3, 4]}


@pytest.mark.parametrize("second_hit", [False, True])
def test_redknot_recomputes_hit_seams(second_hit):
    req = SimpleNamespace(
        pic_segments=[(0, 3), (3, 6), (6, 7)],
        pic_segment_cacheable=[True, True, False],
    )
    slots = [torch.arange(3), torch.arange(10, 13) if second_hit else None, None]
    from nebula.algorithms.redknot import RedKnotAlgorithm, RedKnotSetting
    policy = RedKnotAlgorithm(RedKnotSetting())
    reset_reuse_plan(req, policy.settings)
    reused = prepare_reuse_plan(req, policy, slots)
    assert reused == []
    assert req.pic_hit_seam_positions == {
        req.pic_segments[i]: list(range(*req.pic_segments[i]))
        for i in range(2) if slots[i] is not None
    }
