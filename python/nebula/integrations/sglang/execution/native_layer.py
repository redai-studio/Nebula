"""Run native layer boundaries from a PIC prefill pass."""
from __future__ import annotations

from typing import Tuple

import torch

from nebula.integrations.sglang.attention.flashattention import _decompress_mla_kv


def decompress_kv(
    self_attn, kv_a: torch.Tensor, k_pe: torch.Tensor
) -> Tuple[torch.Tensor, torch.Tensor]:
    """`(kv_a, k_pe)` (compressed, `kv_a` 2D `[n, kv_lora_rank]`) -> MHA-form
    `(k, v)` via this layer's `kv_b_proj`, matching `forward_normal_prepare`'s
    tail exactly."""
    return _decompress_mla_kv(
        self_attn, kv_a, k_pe, None,
        num_heads=self_attn.num_local_heads, concat_k=self_attn._concat_and_cast_mha_k,
    )


def _restore_residual_pair(hidden_states, residual, forward_batch):
    from sglang.srt.layers.layer_boundary import PLAIN_ADD
    from sglang.srt.layers.layer_boundary.residual.stream import ResidualStream

    if residual is None:
        forward_batch.residual_stream = ResidualStream()
        return hidden_states
    hidden_states, forward_batch.residual_stream = ResidualStream.from_handoff(
        hidden_states, residual, PLAIN_ADD
    )
    return hidden_states


def prepare_attention(layer, hidden_states, residual, forward_batch):
    """Import PIC's selected rows into the model's native attention boundary."""
    hidden_states = _restore_residual_pair(hidden_states, residual, forward_batch)
    hidden_states = layer.attn_boundary.prepare(hidden_states, forward_batch)
    return hidden_states, forward_batch.residual_stream.residual


def finish_attention_and_ffn(layer, attn_output, forward_batch, mlp=None):
    from sglang.srt.layers.layer_boundary import get_attn_tp_context

    get_attn_tp_context().clear_attn_inputs()
    hidden_states = layer.attn_boundary.finish(attn_output, forward_batch)
    hidden_states = layer.ffn_boundary.prepare(hidden_states, forward_batch)
    with layer.ffn_boundary.exit(forward_batch) as ffn_exit:
        hidden_states = (mlp or (lambda x: layer.mlp(x, forward_batch, None)))(hidden_states)
    hidden_states = ffn_exit.finish(hidden_states)
    return forward_batch.residual_stream.export(hidden_states)
