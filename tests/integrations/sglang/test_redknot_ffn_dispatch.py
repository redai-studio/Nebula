from types import SimpleNamespace
from unittest.mock import Mock, patch

import torch

from nebula.algorithms.redknot import RedKnotSetting, RedKnotAlgorithm
from nebula.integrations.sglang.execution.sparse_ffn import try_run_sparse_ffn


def test_sparse_ffn_preserves_dense_gates_and_subset_call():
    layer = SimpleNamespace(layer_id=5, mlp=Mock(side_effect=lambda x, *args: x * 2))
    hidden = torch.tensor([[4.0, 3.0], [0.1, 0.0], [0.0, 0.1]])
    batch = SimpleNamespace(forward_mode=SimpleNamespace(is_extend=lambda: True))
    algorithm = RedKnotAlgorithm(RedKnotSetting(
        sparse_ffn_enabled=True, dense_until=4, recent_n=0))
    args = SimpleNamespace(pic_enable=True, _nebula_algorithm=algorithm)
    with patch("sglang.srt.runtime_context.get_server_args", return_value=args) as get_args:
        assert try_run_sparse_ffn(layer, hidden, batch, True) is None
        batch.forward_mode.is_extend = lambda: False
        assert try_run_sparse_ffn(layer, hidden, batch, False) is None
        get_args.assert_not_called()
        batch.forward_mode.is_extend = lambda: True
        args.pic_enable = False
        assert try_run_sparse_ffn(layer, hidden, batch, False) is None
        args.pic_enable = True
        args._nebula_algorithm = None
        assert try_run_sparse_ffn(layer, hidden, batch, False) is None
        args._nebula_algorithm = algorithm
        layer.layer_id = 3
        assert try_run_sparse_ffn(layer, hidden, batch, False) is None
        layer.mlp.assert_not_called()
        layer.layer_id = 5
        output = try_run_sparse_ffn(layer, hidden, batch, False)
    torch.testing.assert_close(output, torch.tensor([[8.0, 6.0], [0.0, 0.0], [0.0, 0.0]]))
    selected, actual_batch, allocator = layer.mlp.call_args.args
    torch.testing.assert_close(selected, hidden[:1])
    assert actual_batch is batch
    assert allocator is None


def test_head_config_and_profile_export_use_native_model_config(monkeypatch, tmp_path):
    from nebula.algorithms.redknot.head_config import HeadClassConfig
    from nebula.algorithms.redknot.head_profiler import HeadStatsCollector
    from nebula.integrations.sglang.execution import redknot_profile
    from nebula.integrations.sglang.server_args import resolve_algorithm
    from sglang.srt.server_args import ServerArgs

    args = ServerArgs(
        model_path="unused", pic_enable=True, pic_redknot_enable=True,
        pic_redknot_dense_prefix_layers=1, pic_redknot_global_head_stride=2,
        pic_redknot_local_window=16, pic_redknot_sink_size=2,
    )
    args._model_config = SimpleNamespace(
        hf_config=SimpleNamespace(num_hidden_layers=3, num_attention_heads=4),
    )
    config = resolve_algorithm(args).settings.head_config
    assert (config.num_layers, config.num_heads) == (3, 4)
    assert config.head_class[0] == ["dense"] * 4
    assert config.head_class[1] == ["global", "local", "global", "local"]
    assert config.head_window[1] == [-1, 16, -1, 16]
    assert resolve_algorithm(args).settings.head_config is config

    monkeypatch.setattr(redknot_profile, "get_server_args", lambda: args)
    monkeypatch.setattr(redknot_profile, "_profile_collector_cache", HeadStatsCollector())
    output = tmp_path / "heads.json"
    redknot_profile.export_profile_result(str(output))
    exported = HeadClassConfig.from_json(str(output))
    assert (exported.num_layers, exported.num_heads) == (3, 4)
    assert exported.sink_size == 2 and exported.dense_prefix_layers == 1


def test_segment_compilation_uses_dense_ffn_even_for_low_importance_rows():
    hidden = torch.tensor([[4.,3.],[.1,0.],[0.,.1],[.2,0.]])
    layer = SimpleNamespace(layer_id=5,mlp=lambda x,*_:x*2)
    batch = SimpleNamespace(forward_mode=SimpleNamespace(is_extend=lambda:True),
        pic_segment_forward=SimpleNamespace(works=[
            SimpleNamespace(kind='link',row_start=0,row_end=1),
            SimpleNamespace(kind='compile',row_start=1,row_end=3),
            SimpleNamespace(kind='link',row_start=3,row_end=4)]))
    settings = RedKnotSetting(sparse_ffn_enabled=True,dense_until=4,recent_n=0)
    args = SimpleNamespace(pic_enable=True,_nebula_algorithm=RedKnotAlgorithm(settings))
    with patch('sglang.srt.runtime_context.get_server_args',return_value=args):
        output = try_run_sparse_ffn(layer,hidden,batch,False)
        torch.testing.assert_close(output[:3],hidden[:3]*2)
        assert output[3].eq(0).all()
        batch.pic_segment_forward.works = [SimpleNamespace(kind='compile',row_start=0,row_end=4)]
        assert try_run_sparse_ffn(layer,hidden,batch,False) is None
