"""CPU checks for RedKnot head profiling and sparse FFN selection."""
import pytest
import torch

from nebula.algorithms.redknot import RedKnotSetting
from nebula.algorithms.redknot.head_config import HEAD_GLOBAL, HEAD_LOCAL, HeadClassConfig
from nebula.algorithms.redknot.head_profiler import HeadStatsCollector, classify_heads
from nebula.algorithms.redknot.sparse_ffn import (
    apply_sparse_ffn, select_important_tokens,
)


def test_explicit_head_config_is_retained_and_validated():
    from nebula.algorithms.redknot import RedKnotAlgorithm

    config = HeadClassConfig.from_heuristic(num_layers=4, num_heads=8)
    for dimensions in ({}, {"num_layers": 4, "num_heads": 8}):
        settings = RedKnotSetting(head_config=config, **dimensions)
        assert RedKnotAlgorithm(settings).settings.head_config is config
    for dimensions in ({"num_layers": 3, "num_heads": 8},
                       {"num_layers": 4, "num_heads": 4}):
        with pytest.raises(ValueError, match="dimensions must match"):
            RedKnotAlgorithm(RedKnotSetting(head_config=config, **dimensions))


def test_head_config_binding_preserves_input_settings():
    from nebula.algorithms.redknot import RedKnotAlgorithm

    settings = RedKnotSetting(num_layers=4, num_heads=8)
    algorithm = RedKnotAlgorithm(settings)
    assert settings.head_config is None
    assert (algorithm.settings.head_config.num_layers, algorithm.settings.head_config.num_heads) == (4, 8)


@pytest.mark.parametrize('rank,expected', [(0, ([1, 3], [0, 2])), (1, ([0, 1, 2], [3]))])
def test_head_groups_use_rank_local_indices(rank, expected):
    from nebula.algorithms.redknot import RedKnotAlgorithm

    config = HeadClassConfig(
        [[HEAD_GLOBAL, HEAD_LOCAL, HEAD_GLOBAL, HEAD_LOCAL,
          HEAD_LOCAL, HEAD_LOCAL, HEAD_LOCAL, HEAD_GLOBAL]],
        [[-1, 8, -1, 8, 8, 8, 8, -1]], 1, 8,
    )
    algorithm = RedKnotAlgorithm(RedKnotSetting(head_config=config))
    assert algorithm.head_indices(0, tp_rank=rank, tp_size=2) == expected
    assert algorithm.head_indices(0) == ([1, 3, 4, 5, 6], [0, 2, 7])


@pytest.mark.parametrize('rank,size', [(-1, 2), (2, 2), (0, 3), (0, 0)])
def test_head_groups_reject_invalid_shards(rank, size):
    config = HeadClassConfig.from_heuristic(1, 8)
    with pytest.raises(ValueError, match='head shard'):
        config.head_index_groups(0, tp_rank=rank, tp_size=size)


def _qk(length, head_dim, anchor=False):
    # One-hot keys make each q row specify the attention scores directly.
    k = torch.eye(head_dim)[:length].unsqueeze(1).expand(length, 2, head_dim).clone()
    q = torch.zeros(length, 2, head_dim)
    for i in range(length):
        q[i, 0, :i + 1] = -0.5 * (i - torch.arange(i + 1))
        if anchor:
            q[i, 1] = q[i, 0]
            q[i, 1, 0] = 50.0
    return q, k


def test_head_edge_mass_and_reset():
    collector = HeadStatsCollector()
    q, k = _qk(64, 64)
    collector.stash_alone_attention(5, q, k, torch.arange(64), 1.0, sink_size=4, window=8)
    local = collector.mean_edge_mass(5, 0)
    assert local < 0.2
    assert collector.mean_edge_mass(5, 1) > local * 1.6
    assert collector.mean_edge_mass(1, 0) is None
    collector.reset()
    assert collector.mean_edge_mass(5, 0) is None
    assert not collector._stash
    assert collector.max_seq_len == 0


def test_head_prefix_shift():
    collector = HeadStatsCollector()
    q, k = _qk(40, 128, anchor=True)
    collector.stash_alone_attention(3, q, k, torch.arange(40), 1.0)
    q, k = _qk(48, 128, anchor=True)
    collector.observe_prefix_shift(3, q, k, torch.arange(48), 1.0, prefix_len=8)
    recency = collector.mean_prefix_shift(3, 0)
    anchor = collector.mean_prefix_shift(3, 1)
    assert recency < 0.05
    assert anchor > 0.3 and anchor > recency * 10
    collector.observe_prefix_shift(99, q, k, torch.arange(48), 1.0, prefix_len=8)
    assert collector.mean_prefix_shift(99, 0) is None
    before = collector._shift_count[(3, 0)]
    collector.observe_prefix_shift(3, q, k, torch.arange(48), 1.0, prefix_len=9)
    assert collector._shift_count[(3, 0)] == before + 1
    collector.reset()
    assert collector.mean_prefix_shift(3, 0) is None


def test_head_ranking_floor_and_roundtrip(tmp_path):
    collector = HeadStatsCollector()
    for head in range(10):
        collector._edge_sum[(0, head)] = 0.05 * (head + 1)
        collector._edge_count[(0, head)] = 1
    collector._shift_sum[(0, 10)] = 0.80
    collector._shift_count[(0, 10)] = 1
    config = classify_heads(collector, 1, 12, target_global_ratio=0.2, local_window=64)
    for head in range(12):
        strategy = config.get_strategy(0, head)
        assert strategy.head_type == (HEAD_GLOBAL if head in (9, 10) else HEAD_LOCAL)
        assert strategy.window == (-1 if head in (9, 10) else 64)
    floor = classify_heads(HeadStatsCollector(), 1, 4, target_global_ratio=0.0)
    assert sum(floor.get_strategy(0, h).head_type == HEAD_GLOBAL for h in range(4)) == 1
    path = tmp_path / 'heads.json'
    config.to_json(str(path))
    assert HeadClassConfig.from_json(str(path)).summary() == config.summary()


def test_sparse_ffn_selection_and_scatter():
    torch.manual_seed(0)
    importance = torch.rand(4096) ** 8
    schedule = RedKnotSetting(sparse_ffn_enabled=True, dense_until=0, mass_thresh=0.3,
                                 deep_layer_start=10_000, recent_n=64, min_keep=1)
    keep = select_important_tokens(importance, schedule, layer_idx=5)
    assert 1 <= keep.sum() < importance.numel()
    assert keep[-64:].all()
    assert select_important_tokens(torch.zeros_like(importance), schedule, 5).all()
    dense = RedKnotSetting(sparse_ffn_enabled=True, dense_until=8, mass_thresh=1.0)
    assert select_important_tokens(importance, dense, 3).all()
    assert select_important_tokens(importance, dense, 20).all()
    floor = RedKnotSetting(sparse_ffn_enabled=True, dense_until=0, mass_thresh=0.001,
                              deep_layer_start=10_000, recent_n=0, min_keep=50)
    assert select_important_tokens(importance, floor, 5).sum() >= 50
    hidden = torch.randn(4096, 16)
    calls = []

    def mlp(x):
        calls.append(x.shape[0])
        return x * 2

    output = apply_sparse_ffn(hidden, mlp, torch.ones(4096, dtype=torch.bool))
    assert calls == [4096]
    assert torch.equal(output, hidden * 2)
    calls.clear()
    output = apply_sparse_ffn(hidden, mlp, keep)
    assert calls == [int(keep.sum())]
    assert torch.equal(output[keep], hidden[keep] * 2)
    assert (output[~keep] == 0).all()


def test_calibration_text_repeats_truncates_and_rejects_empty(tmp_path):
    import json
    import runpy
    from pathlib import Path
    from types import SimpleNamespace
    import pytest

    build = runpy.run_path(str(Path(__file__).resolve().parents[2] /
                               'tools/redknot/profile_heads.py'))['_build_calibration_text']
    tokenizer = SimpleNamespace(encode=lambda text, **_: list(text),
                                decode=lambda ids, **_: ''.join(ids))
    dataset = tmp_path / 'sample'
    dataset.mkdir()
    source = dataset / 'processed.jsonl'
    source.write_text(json.dumps({'chunks': ['ab', 'cd']}) + '\n')
    assert build(str(tmp_path), 'sample', 8, tokenizer, 2026) == 'ab\n\ncdab'
    with pytest.raises(ValueError, match='positive token budget'):
        build(str(tmp_path), 'sample', 0, tokenizer, 2026)
    source.write_text('')
    with pytest.raises(ValueError, match='nonempty data'):
        build(str(tmp_path), 'sample', 8, tokenizer, 2026)


def test_sparse_ffn_settings_disabled_by_default():
    importance = torch.tensor([100.0, 1.0, 1.0])
    disabled = RedKnotSetting(dense_until=0, recent_n=0)
    assert select_important_tokens(importance, disabled, 5).all()
    enabled = RedKnotSetting(sparse_ffn_enabled=True, dense_until=0, recent_n=0)
    assert select_important_tokens(importance, enabled, 5).tolist() == [True, False, False]
