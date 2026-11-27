"""Opt-in capture and eager MLA metadata keep their native call-site contracts."""

from types import SimpleNamespace
from unittest.mock import Mock, patch

import pytest

from nebula.algorithms.interface import FullAttentionPIC
from nebula.integrations.sglang.diagnostics import layer_dump as capture
from nebula.integrations.sglang.attention.deepseek import DeepseekMHAPICForwardMixin


@pytest.mark.parametrize("enabled", [False, True])
def test_capture_gates_residual_snapshot(enabled):
    from sglang.srt.layers.layer_boundary.residual import batch

    hidden, forward_batch = object(), object()
    with patch.object(capture, "enabled", return_value=enabled), patch.object(capture, "dump") as dump, patch.object(batch, "snapshot") as snapshot:
        capture.capture_layer(1, "linear", hidden, forward_batch)
    if enabled:
        snapshot.assert_called_once_with(hidden, forward_batch)
        dump.assert_called_once_with(1, "linear", snapshot.return_value)
    else:
        snapshot.assert_not_called()
        dump.assert_not_called()


def test_ssm_capture_gates_index_evaluation_and_keeps_selected_state():
    with patch.object(capture, "gdn_enabled", return_value=False), patch.object(capture, "dump_ssm_state") as dump:
        capture.capture_ssm_state(1, "base_ssm_final", object(), object())
    dump.assert_not_called()
    index = Mock()
    index.item.return_value = 2
    state = object()
    with patch.object(capture, "gdn_enabled", return_value=True), patch.object(capture, "dump_ssm_state") as dump:
        capture.capture_ssm_state(1, "base_ssm_final", [None, None, state], [index])
    index.item.assert_called_once_with()
    dump.assert_called_once_with(1, "base_ssm_final", state)


def test_mla_metadata_is_bound_before_any_forward():
    attrs = ("kv_b_proj", "rotary_emb", "qk_nope_head_dim")
    owner = SimpleNamespace(attn_mha=SimpleNamespace(), _concat_and_cast_mha_k=Mock(), **{name: object() for name in attrs})
    DeepseekMHAPICForwardMixin.init_pic_mha_metadata(owner)
    for name in attrs:
        assert getattr(owner.attn_mha, name) is getattr(owner, name)
    assert owner.attn_mha.concat_and_cast_mha_k is owner._concat_and_cast_mha_k


def test_qwen_native_prepare_api_and_call_site_rope_positions():
    import inspect
    import torch

    from sglang.srt.models.qwen3_5 import Qwen3_5AttentionDecoderLayer as Layer

    assert list(inspect.signature(Layer.forward_prepare_native).parameters) == ['self', 'positions', 'hidden_states']
    hidden = torch.randn(2, 4)
    positions = torch.tensor([0, 1])
    real_positions = torch.tensor([3, 9])
    owner = SimpleNamespace(
        attn_output_gate=False, q_size=4, kv_size=4, layer_id=0,
        num_heads=1, num_kv_heads=1, head_dim=4,
        qkv_proj=lambda x: (x.repeat(1, 3), None),
        _apply_qk_norm=lambda q, k: (q, k),
        rotary_emb=Mock(side_effect=lambda p, q, k: (q, k)),
        attn=lambda q, k, v, batch: v, o_proj=lambda x: (x, None),
    )
    owner.forward_prepare_native = lambda **kwargs: Layer.forward_prepare_native(owner, **kwargs)
    owner._prepare_qkv_gate = lambda **kwargs: owner.forward_prepare_native(
        **{k: v for k, v in kwargs.items() if k != "forward_batch"}
    )
    module = 'sglang.srt.models.qwen3_5'
    with patch(module + '.dump_attention_inputs'), patch(module + '.dump_attention_context'), patch(module + '._fp8_tuple_input', return_value=False):
        pic = object()
        for algorithm, forwarded, expected in (
            (None, real_positions, positions),
            (pic, real_positions, real_positions),
            (pic, real_positions[:1], positions),
        ):
            batch = SimpleNamespace(pic_algorithm=algorithm, positions=forwarded, forward_mode=SimpleNamespace(is_extend_or_draft_extend_or_mixed=lambda: True))
            Layer.self_attention(owner, positions, hidden, batch)
            assert owner.rotary_emb.call_args.args[0] is expected


@pytest.mark.parametrize("rope,decode,virtual", [
    (None, False, False), (False, False, False), (True, True, False),
    (False, False, True), (True, False, True),
])
def test_deepseek_native_prepare_keeps_original_arguments(rope, decode, virtual):
    settings = SimpleNamespace(position_correction=rope)
    batch = SimpleNamespace(
        pic_algorithm=None if rope is None else Mock(spec=FullAttentionPIC, settings=settings),
        pic_segment_forward=object() if virtual else None,
        forward_mode=SimpleNamespace(is_decode_or_idle=lambda: decode),
    )
    original = Mock(return_value=object())

    class NativePrepare:
        def forward_normal_prepare(self, *args):
            return original(self, *args)

    class Attention(DeepseekMHAPICForwardMixin, NativePrepare):
        pass

    owner = Attention()
    owner.q_lora_rank = owner.rotary_emb = None
    positions, hidden, allocator = (object() for _ in range(3))
    assert owner.forward_normal_prepare(positions, hidden, batch, allocator) is original.return_value
    original.assert_called_once_with(owner, positions, hidden, batch, allocator)


def test_deepseek_pic_prepare_reuses_compressed_projection_and_native_mha_core():
    import torch

    from sglang.srt.models.deepseek_common.attention_forward_methods import DeepseekMHAForwardMixin

    real_positions = torch.tensor([3, 9])
    settings = SimpleNamespace(position_correction=True)
    batch = SimpleNamespace(
        pic_algorithm=Mock(spec=FullAttentionPIC, settings=settings),
        pic_segment_forward=object(),
        positions=real_positions,
        forward_mode=SimpleNamespace(is_decode_or_idle=lambda: False),
    )
    q_raw = torch.arange(12, dtype=torch.float32).reshape(2, 6)
    latent = torch.arange(8, dtype=torch.float32).reshape(2, 4)
    rope = Mock(side_effect=lambda p, q, k: (q + p[:, None, None], k + p[:, None, None]))
    rope.mscale = 1.0
    owner = SimpleNamespace(
        q_lora_rank=None, use_dsa=False, rotary_emb=rope,
        num_local_heads=2, qk_head_dim=3, qk_nope_head_dim=1, qk_rope_head_dim=2,
        kv_lora_rank=2, v_head_dim=2,
        q_proj=lambda h: (q_raw.clone(), None),
        kv_a_proj_with_mqa=lambda h: (latent.clone(), None),
        kv_a_layernorm=lambda x: x * 10, _set_mla_kv_buffer=Mock(),
        attn_mha=Mock(return_value=torch.arange(8).reshape(2, 2, 2)),
        o_proj=lambda x: (x + 1, None),
    )
    with patch("nebula.integrations.sglang.attention.deepseek._is_cuda", True):
        state = DeepseekMHAPICForwardMixin.forward_normal_prepare(
            owner, torch.tensor([0, 1]), object(), batch, object()
        )
    q, k, v, returned_batch = state
    expected_q = q_raw.view(2, 2, 3).clone()
    expected_q[..., 1:] += real_positions[:, None, None]
    assert torch.equal(q, expected_q)
    assert k is None and v is None and returned_batch is batch
    assert rope.call_args.args[0] is real_positions
    raw, kv_a, k_pe, written_batch = owner._set_mla_kv_buffer.call_args.args
    assert raw is None and written_batch is batch
    assert torch.equal(kv_a, latent[:, :2] * 10)
    assert torch.equal(k_pe, latent[:, None, 2:] + real_positions[:, None, None])
    output = DeepseekMHAForwardMixin.forward_normal_core(owner, *state)
    assert torch.equal(output, torch.arange(8).reshape(2, 4) + 1)
    args, kwargs = owner.attn_mha.call_args
    assert args[0] is q and args[1:3] == (None, None) and args[3] is batch
    assert kwargs == {"save_kv_cache": False, "key_value_num_tokens": None}


@pytest.mark.parametrize("invalid", ["cuda", "q_lora", "dsa", "mscale"])
def test_deepseek_pic_prepare_keeps_platform_and_model_guards(invalid):
    settings = SimpleNamespace(position_correction=True)
    batch = SimpleNamespace(
        pic_algorithm=Mock(spec=FullAttentionPIC, settings=settings),
        pic_segment_forward=object(),
        forward_mode=SimpleNamespace(is_decode_or_idle=lambda: False),
    )
    owner = SimpleNamespace(
        q_lora_rank=4 if invalid == "q_lora" else None, use_dsa=invalid == "dsa",
        rotary_emb=SimpleNamespace(
            mscale=1.5 if invalid == "mscale" else 1.0
        ),
    )
    with patch("nebula.integrations.sglang.attention.deepseek._is_cuda", invalid != "cuda"):
        with pytest.raises(AssertionError):
            DeepseekMHAPICForwardMixin.forward_normal_prepare(
                owner, object(), object(), batch, object()
            )


def test_deepseek_registry_routes_pic_to_existing_mha_and_keeps_native_fallback():
    from nebula.integrations.sglang.attention.deepseek import dispatch_pic_mha
    from sglang.srt.models.deepseek_common.attention_backend_handler import AttentionBackendRegistry
    from sglang.srt.models.deepseek_common.attention_forward_methods import AttnForwardMethod

    for name in ("fa3", "fa4", "triton", "unknown-backend"):
        handler = AttentionBackendRegistry.get_handler(name)
        assert handler.func is dispatch_pic_mha
        settings = SimpleNamespace(position_correction=True)
        batch = SimpleNamespace(
            pic_algorithm=Mock(spec=FullAttentionPIC, settings=settings),
            pic_segment_forward=object(),
            forward_mode=SimpleNamespace(is_decode_or_idle=lambda: False),
        )
        assert handler(object(), batch) is AttnForwardMethod.MHA
    original = Mock(return_value=AttnForwardMethod.MLA)
    batch.pic_algorithm = None
    owner = object()
    assert dispatch_pic_mha(original, owner, batch) is AttnForwardMethod.MLA
    original.assert_called_once_with(owner, batch)


@pytest.mark.parametrize("rope,virtual,expected", [
    (False, False, False), (False, True, True), (True, True, True),
])
def test_deepseek_virtual_segments_require_mha_but_raw_hot_reuse_keeps_mla(rope, virtual, expected):
    from nebula.integrations.sglang.attention.deepseek import uses_pic_mha

    batch = SimpleNamespace(
        pic_algorithm=Mock(spec=FullAttentionPIC, settings=SimpleNamespace(position_correction=rope)),
        pic_segment_forward=object() if virtual else None,
        forward_mode=SimpleNamespace(is_decode_or_idle=lambda: False),
    )
    assert uses_pic_mha(batch) is expected


def test_deepseek_body_graph_attention_uses_live_rows_and_zero_pads_output(monkeypatch):
    import torch
    from nebula.integrations.sglang.attention import deepseek
    from sglang.srt.layers.radix_attention import _force_eager_attn

    captured = SimpleNamespace(pic_algorithm=None, pic_segment_forward=None)
    live = SimpleNamespace(input_ids=torch.arange(3), positions=torch.tensor([8, 1, 9]),
        pic_algorithm=Mock(spec=FullAttentionPIC), pic_segment_forward=object(),
        forward_mode=SimpleNamespace(is_decode_or_idle=lambda: False))
    hidden = torch.arange(20, dtype=torch.float32).reshape(5, 4)
    monkeypatch.setattr(deepseek, "is_in_breakable_cuda_graph", lambda: True)
    monkeypatch.setattr(deepseek, "get_server_args", lambda: SimpleNamespace(pic_enable=True))
    monkeypatch.setattr(deepseek, "get_tc_piecewise_forward_context",
                        lambda: SimpleNamespace(forward_batch=live))

    def native(owner, positions, rows, batch, allocator):
        assert owner is native and allocator is hidden
        assert _force_eager_attn.get()
        assert deepseek.uses_pic_mha(batch)
        return rows + positions[:, None]

    native.q_lora_rank = 1  # Unsupported projection layout retains the original eager wrapper.
    actual = deepseek.forward_pic_mha_graph(native, native, torch.zeros(5), hidden, captured, hidden)
    torch.testing.assert_close(actual[:3], hidden[:3] + live.positions[:, None])
    assert actual.shape == hidden.shape and torch.count_nonzero(actual[3:]) == 0


@pytest.mark.parametrize("graph,pic", [(False, True), (True, False), (False, False)])
def test_deepseek_body_graph_hook_preserves_native_non_pic_paths(monkeypatch, graph, pic):
    from nebula.integrations.sglang.attention import deepseek

    monkeypatch.setattr(deepseek, "is_in_breakable_cuda_graph", lambda: graph)
    monkeypatch.setattr(deepseek, "get_server_args", lambda: SimpleNamespace(pic_enable=pic))
    batch, hidden, positions = object(), object(), object()
    original = lambda owner, positions, rows, current: (rows, current)
    assert deepseek.forward_pic_mha_graph(original, original, positions, hidden, batch) == (hidden, batch)


def test_native_deepseek_mro_selects_plugin_prepare_before_native_fallback():
    from inspect import getattr_static

    from sglang.srt.models.deepseek_common.attention_forward_methods import DeepseekMHAForwardMixin
    from sglang.srt.models.deepseek_v2 import DeepseekV2AttentionMLA

    mro = DeepseekV2AttentionMLA.__mro__
    assert mro.index(DeepseekMHAPICForwardMixin) < mro.index(DeepseekMHAForwardMixin)
    assert getattr_static(DeepseekV2AttentionMLA, "forward_normal_prepare") is DeepseekMHAPICForwardMixin.forward_normal_prepare


@pytest.mark.parametrize("prior_prefix", [None, False, True])
def test_segment_view_rebinds_native_write_plan_and_row_metadata(prior_prefix):
    import torch

    from nebula.integrations.sglang.execution.segment_forward import SegmentForward, bind_segment_forward
    from sglang.srt.model_executor.forward_batch_deepseek_mha_mixin import ForwardBatchDeepSeekMHAMixin
    from sglang.srt.models.deepseek_common.attention_forward_methods import DeepseekMHAForwardMixin

    class SegmentBatch(SimpleNamespace, ForwardBatchDeepSeekMHAMixin):
        pass

    segment_view = SegmentForward(
        torch.arange(5), torch.tensor([0, 1, 2, 0, 1]),
        torch.tensor([8, 9, 10, 20, 21]), [3, 2], [],
    )
    batch = SegmentBatch(
        extend_prefix_lens=torch.tensor([1, 2]),
        return_logprob=False,
        kv_loc_plan=object(), kv_loc_cols=object(),
        global_num_token_non_padded=torch.tensor(1),
        num_token_non_padded=torch.tensor(1),
        mha_one_shot=True, mha_return_lse=True,
        mha_one_shot_kv_indices=object(),
        attn_attend_prefix_cache=prior_prefix,
    )
    plan = object()
    translator = SimpleNamespace(bind_own_plan=Mock(
        side_effect=lambda fb: setattr(fb, "kv_loc_plan", plan)
    ))
    bind_segment_forward(batch, segment_view, translator)
    assert batch.kv_loc_plan is plan
    translator.bind_own_plan.assert_called_once_with(batch)
    torch.testing.assert_close(batch.extend_start_loc, torch.tensor([0, 3], dtype=torch.int32))
    assert batch.extend_num_tokens == batch.global_num_token_non_padded_cpu == 5
    assert batch.global_num_token_non_padded.item() == batch.num_token_non_padded.item() == 5
    assert batch.mha_one_shot is None and not batch.mha_return_lse
    assert batch.mha_one_shot_kv_indices is None
    assert batch.attn_attend_prefix_cache is None

    # The native MHA path establishes its own flags for the bound rows.
    attn = SimpleNamespace(
        forward_normal_prepare=lambda *args: batch,
        forward_normal_core=lambda *args, **kwargs: batch,
    )
    assert DeepseekMHAForwardMixin.forward_normal_one_shot_prepare(
        attn, batch.positions, None, batch, None
    ) is batch
    assert batch.mha_one_shot is True
    assert DeepseekMHAForwardMixin.forward_normal_one_shot_core(
        attn, None, torch.empty(5, 1, 1), None, batch
    ) is batch
    assert batch.attn_attend_prefix_cache is False


@pytest.mark.parametrize("case", ["pic", "off", "bf16", "gate", "layernorm", "other_head"])
def test_ring_qk_norm_order_is_scoped_to_fp32_qk_for_all_cache_modes(case):
    import torch

    from nebula.integrations.sglang.models.ring import ring_qk_norm

    x = torch.ones(2, 3, 64 if case == "other_head" else 128,
                   dtype=torch.bfloat16 if case == "bf16" else torch.float32)
    weight = torch.ones(x.shape[-1])
    z = torch.ones_like(x) if case == "gate" else None
    original = Mock(return_value=object())
    context = SimpleNamespace(config_bag=lambda name: SimpleNamespace(pic_enable=case != "off"))
    with patch("sglang.srt.runtime_context.get_context", return_value=context):
        result = ring_qk_norm(original, x, weight, None, z=z,
                              eps=1e-6, is_rms_norm=case != "layernorm")
    assert result is original.return_value
    assert original.call_args.args == (x, weight, None)
    expected = dict(z=z, eps=1e-6, is_rms_norm=case != "layernorm")
    if case in ("pic", "off"):
        expected["ordered_reduction"] = True
    assert original.call_args.kwargs == expected


@pytest.mark.parametrize("enabled,group_size,ordered", [
    (False, 512, True), (True, 512, True), (True, 1024, True), (True, 4096, False),
])
def test_ring_gate_norm_order_is_configured_once_for_all_cache_modes(enabled, group_size, ordered):
    from nebula.integrations.sglang.models.ring import configure_ring_gate_norm

    norm = SimpleNamespace(ordered_reduction=False, group_size=group_size)
    context = SimpleNamespace(config_bag=lambda name: SimpleNamespace(pic_enable=enabled))
    with patch("sglang.srt.runtime_context.get_context", return_value=context):
        assert configure_ring_gate_norm(None, norm) is None
    assert norm.ordered_reduction is ordered


def test_deepseek_projected_body_graph_keeps_attention_live_and_padding_zero(monkeypatch):
    import torch
    from types import SimpleNamespace
    from nebula.integrations.sglang.attention import deepseek

    algorithm = Mock(spec=FullAttentionPIC)
    algorithm.settings = SimpleNamespace(position_correction=False)
    live = SimpleNamespace(input_ids=torch.arange(3), positions=torch.tensor([2, 5, 9]),
                           pic_algorithm=algorithm, pic_segment_forward=object(),
                           forward_mode=SimpleNamespace(is_decode_or_idle=lambda: False))
    monkeypatch.setattr(deepseek, "is_in_breakable_cuda_graph", lambda: True)
    monkeypatch.setattr(deepseek, "get_server_args", lambda: SimpleNamespace(pic_enable=True))
    monkeypatch.setattr(deepseek, "get_tc_piecewise_forward_context", lambda: SimpleNamespace(forward_batch=live))
    writes = []
    def rope(pos, q, k):
        return q + pos[:, None, None], k + pos[:, None, None]
    rope.mscale = 1.0
    def attention(q, k, v, batch, save_kv_cache):
        assert batch is live and not save_kv_cache and k is v is None
        assert q.shape == (3, 1, 4)
        assert torch.equal(q[..., 2:], hidden[:3, None, 2:] + live.positions[:, None, None])
        return q[..., :2]
    attn = SimpleNamespace(q_lora_rank=None, use_dsa=False, dcp_size=1,
        num_local_heads=1, qk_head_dim=4, qk_nope_head_dim=2, qk_rope_head_dim=2,
        use_deep_gemm_bmm=False, w_kc=torch.ones(1,2,2,dtype=torch.bfloat16),
        w_vc=torch.ones(1,2,2,dtype=torch.bfloat16),
        kv_lora_rank=2, v_head_dim=2, rotary_emb=rope,
        q_proj=lambda x: (x.clone(), None), kv_a_proj_with_mqa=lambda x: (x.clone(), None),
        kv_a_layernorm=lambda x: x, _set_mla_kv_buffer=lambda *x: writes.append(x),
        attn_mha=attention, o_proj=lambda x: (x*3, None))
    hidden = torch.arange(20, dtype=torch.float32).reshape(5, 4)
    fallback = object()
    monkeypatch.setattr(deepseek, "_forward_pic_mha_eager", lambda *args: fallback)
    monkeypatch.setattr(deepseek, "resolve_attn_backend", lambda _: SimpleNamespace())
    assert deepseek.forward_pic_mha_graph(None, attn, torch.arange(5), hidden, object()) is fallback
    monkeypatch.setattr(deepseek, "resolve_attn_backend", lambda _: SimpleNamespace(fa_impl_ver=3))
    output = deepseek.forward_pic_mha_graph(None, attn, torch.arange(5), hidden, object())
    assert output.shape == (5, 2)
    torch.testing.assert_close(output[:3], hidden[:3, :2]*3, rtol=0, atol=0)
    assert torch.count_nonzero(output[3:]) == 0
    assert writes[0][-1] is live and writes[0][1].shape == (3, 2)


def test_deepseek_projected_body_graph_keeps_native_absorbed_no_plan(monkeypatch):
    import torch
    from nebula.integrations.sglang.attention import deepseek

    live = SimpleNamespace(input_ids=torch.arange(3), positions=torch.tensor([2, 5, 9]),
                           pic_algorithm=None, pic_segment_forward=None,
                           forward_mode=SimpleNamespace(is_decode_or_idle=lambda: False))
    monkeypatch.setattr(deepseek, "get_tc_piecewise_forward_context", lambda: SimpleNamespace(forward_batch=live))
    q = torch.arange(20, dtype=torch.float32).reshape(5, 1, 4)
    compressed = torch.arange(10, dtype=torch.float32).reshape(5, 2)
    pe = torch.ones(5, 1, 2)
    calls = []
    def rope(pos, q, k):
        return q + pos[:, None, None], k + pos[:, None, None]
    def native(q, k, v, batch, **kwargs):
        assert batch is live and k is v
        calls.append((q.clone(), k.clone(), kwargs))
        return q
    attn = SimpleNamespace(num_local_heads=1, qk_nope_head_dim=2, kv_lora_rank=2,
        v_head_dim=2, rotary_emb=rope, w_kc=torch.eye(2)[None], w_vc=torch.eye(2)[None],
        attn_mqa=native, _set_mla_kv_buffer=lambda *args: pytest.fail("native attention owns its KV write"))
    before = q.clone()
    actual = deepseek._forward_pic_attention_eager(attn, q, compressed, pe)
    torch.testing.assert_close(actual[:3], before[:3, 0, :2], rtol=0, atol=0)
    assert torch.count_nonzero(actual[3:]) == 0
    torch.testing.assert_close(calls[0][0], before[:3, :, :2], rtol=0, atol=0)
    torch.testing.assert_close(calls[0][1], compressed[:3, None], rtol=0, atol=0)
    torch.testing.assert_close(calls[0][2]["q_rope"], before[:3, :, 2:] + live.positions[:, None, None])
    torch.testing.assert_close(calls[0][2]["k_rope"], pe[:3] + live.positions[:, None, None])
