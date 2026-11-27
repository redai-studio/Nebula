"""Compact Ring norm references measured on release32e5ac, Torch2.11/Triton3.6."""

import hashlib

import pytest
import torch

pytestmark = pytest.mark.skipif(
    not torch.cuda.is_available(), reason="Ring normalization requires a CUDA GPU"
)


def _digest(tensor):
    return hashlib.sha256(tensor.cpu().view(torch.uint8).numpy().tobytes()).hexdigest()


def test_ordered_ring_qk_norm_preserves_old_bits_and_native_default():
    from sglang.kernels.ops.attention.fla.layernorm_gated import layernorm_fn

    i = torch.arange(128, dtype=torch.int32)
    x = torch.ldexp(((i * 37) % 257 - 128).float(), (i * 13) % 17 - 8)
    x = x.reshape(1, 1, 128).cuda()
    weight = (((i * 29) % 67 + 1).float() / 64).bfloat16().cuda()
    kwargs = dict(eps=1e-6, is_rms_norm=True)
    native = layernorm_fn(x, weight, None, **kwargs)
    disabled = layernorm_fn(x, weight, None, ordered_reduction=False, **kwargs)
    ordered = layernorm_fn(x, weight, None, ordered_reduction=True, **kwargs)
    assert torch.equal(native, disabled)
    assert _digest(ordered) == "ddcb95480f4e32cefcd2214baed00e79b864a9c926b2f017d6b6a8300780655f"


def test_ordered_ring_gate_norm_preserves_group512_old_bits():
    from sglang.kernels.ops.attention.fla.layernorm_gated import _layer_norm_fwd

    i = torch.arange(4 * 2048, dtype=torch.int32).reshape(4, 2048)
    x = torch.ldexp(((i * 37) % 257 - 128).float(), (i * 13) % 9 - 4)
    x = x.bfloat16().cuda()
    weight = (((torch.arange(2048) * 29) % 67 + 1).float() / 64).bfloat16().cuda()
    z = (((i * 17) % 31 - 15).float() / 8).bfloat16().cuda()
    kwargs = dict(eps=1e-6, z=z, group_size=512, is_rms_norm=True,
                  activation="sigmoid")
    native, _, native_rstd = _layer_norm_fwd(x, weight, None, **kwargs)
    disabled, _, disabled_rstd = _layer_norm_fwd(
        x, weight, None, ordered_reduction=False, **kwargs
    )
    ordered, _, ordered_rstd = _layer_norm_fwd(
        x, weight, None, ordered_reduction=True, **kwargs
    )
    assert torch.equal(native, disabled)
    assert torch.equal(native_rstd, disabled_rstd)
    assert _digest(ordered) == "8a8a8d56dd0c2e11fe99c4464b5213a1df0266a6816f309727d4df0afaa098f1"
    assert ordered_rstd.cpu().view(torch.int32).tolist() == [
        990921446, 990792810, 990864455, 990926864,
        990907162, 990860827, 990801597, 990930563,
        990849236, 990997581, 990865702, 990836429,
        990875451, 990847753, 990818242, 990852947,
    ]


@pytest.mark.parametrize('graph_layout', [False, True])
@pytest.mark.parametrize('tokens', [0, 3])
def test_ring_attention_flattens_graph_output_before_gate(graph_layout, tokens):
    from types import SimpleNamespace
    from sglang.srt.models.bailing_moe_linear import BailingMoELinearAttention

    hidden = torch.ones(tokens, 4)
    def attention(q, k, v, batch):
        return q if graph_layout else q.reshape(tokens, 4)
    def norm(x, gate):
        assert x.shape == gate.shape == (tokens, 4)
        return x
    layer = SimpleNamespace(
        query_key_value=lambda x: (torch.ones(tokens, 12), None),
        linear_silu=False, q_size_per_rank=4, kv_size_per_rank=4,
        use_qk_norm=False, linear_rope=False, linear_scale=False,
        tp_heads=2, tp_kv_heads=2, head_dim=2, attn=attention,
        g_proj=lambda x: (torch.zeros_like(x), None), group_norm_size=2,
        g_norm=norm, dense=lambda x: (x, None),
    )
    result = BailingMoELinearAttention.forward(layer, hidden, torch.arange(tokens), None)
    assert torch.equal(result, hidden)
