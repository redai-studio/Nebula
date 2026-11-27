from __future__ import annotations

from functools import partial
from typing import TYPE_CHECKING, Tuple

import torch

from nebula.algorithms.interface import FullAttentionPIC
from nebula.integrations.sglang.server_args import is_pic_enabled
from sglang.srt.model_executor.forward_batch_info import ForwardBatch
from sglang.srt.layers.radix_attention import force_eager_attention
from sglang.srt.model_executor.runner_backend_utils.breakable_cuda_graph import (
    eager_on_graph, is_in_breakable_cuda_graph,
)
from sglang.srt.model_executor.runner_backend_utils.tc_piecewise_cuda_graph import (
    get_tc_piecewise_forward_context,
)
from sglang.srt.runtime_context import get_server_args
from sglang.srt.models.deepseek_common.attention_backend_handler import (
    AttentionBackendRegistry,
)
from sglang.srt.models.deepseek_common.attention_forward_methods import AttnForwardMethod
from sglang.srt.models.deepseek_common.attention_forward_methods.forward_mha import resolve_attn_backend
from sglang.srt.models.deepseek_common.utils import _is_cuda
from sglang.srt.utils import BumpAllocator

if TYPE_CHECKING:
    from sglang.srt.models.deepseek_v2 import DeepseekV2AttentionMLA


def uses_pic_mha(forward_batch):
    algorithm = forward_batch.pic_algorithm
    return (isinstance(algorithm, FullAttentionPIC)
            and getattr(forward_batch, "pic_segment_forward", None) is not None
            and not forward_batch.forward_mode.is_decode_or_idle())


def dispatch_pic_mha(original, attn, forward_batch):
    if uses_pic_mha(forward_batch):
        return AttnForwardMethod.MHA
    return original(attn, forward_batch)


def forward_pic_mha_graph(original, attn, positions, hidden_states, forward_batch, *args, **kwargs):
    if is_in_breakable_cuda_graph() and is_pic_enabled(get_server_args()):
        if (attn.q_lora_rank is None and not attn.use_dsa and attn.dcp_size == 1
                and attn.rotary_emb is not None and not attn.use_deep_gemm_bmm
                and attn.w_kc.dtype == attn.w_vc.dtype in (torch.bfloat16, torch.float16)
                and not getattr(get_server_args(), "enable_lora", False)
                and getattr(resolve_attn_backend(forward_batch), "fa_impl_ver", None) == 3):
            q, kv_a, k_pe = _project_fresh_qk_compressed(attn, hidden_states)
            output = _forward_pic_attention_eager(attn, q, kv_a, k_pe)
            return attn.o_proj(output)[0]
        return _forward_pic_mha_eager(original, attn, positions, hidden_states, forward_batch, *args, **kwargs)
    return original(attn, positions, hidden_states, forward_batch, *args, **kwargs)


@eager_on_graph
def _forward_pic_mha_eager(original, attn, positions, hidden_states, forward_batch, *args, **kwargs):
    # Capture uses native MLA; replay must choose PIC MHA with this batch's rows.
    live = get_tc_piecewise_forward_context().forward_batch
    rows = live.input_ids.shape[0]
    with force_eager_attention():
        output = original(attn, live.positions, hidden_states[:rows], live, *args, **kwargs)
    return torch.nn.functional.pad(output, (0, 0, 0, hidden_states.shape[0] - rows))


def _pic_attention_capture_stub(attn, q, kv_a, k_pe):
    return q.new_empty((q.shape[0], attn.num_local_heads * attn.v_head_dim))


@eager_on_graph(capture_stub=_pic_attention_capture_stub)
def _forward_pic_attention_eager(attn, q, kv_a, k_pe):
    live = get_tc_piecewise_forward_context().forward_batch
    rows = live.input_ids.shape[0]
    capacity = q.shape[0]
    q, kv_a, k_pe = q[:rows], kv_a[:rows], k_pe[:rows]
    assert not uses_pic_mha(live) or not live.pic_algorithm.settings.position_correction or abs(getattr(attn.rotary_emb, "mscale", 1.0) - 1.0) < 1e-6
    q_pe, k_pe = attn.rotary_emb(live.positions, q[..., attn.qk_nope_head_dim:], k_pe)
    q[..., attn.qk_nope_head_dim:] = q_pe
    with force_eager_attention():
        if uses_pic_mha(live):
            attn._set_mla_kv_buffer(None, kv_a, k_pe, live)
            output = attn.attn_mha(q, None, None, live, save_kv_cache=False)
        else:
            # Preserve native absorbed MLA for warmup and ordinary no-plan suffixes.
            q_nope = torch.bmm(q[..., :attn.qk_nope_head_dim].transpose(0, 1), attn.w_kc).transpose(0, 1)
            compressed = kv_a.unsqueeze(1)
            latent = attn.attn_mqa(q_nope, compressed, compressed, live, q_rope=q_pe, k_rope=k_pe)
            output = latent.new_empty((rows, attn.num_local_heads * attn.v_head_dim))
            torch.bmm(latent.view(rows, attn.num_local_heads, attn.kv_lora_rank).transpose(0, 1),
                      attn.w_vc, out=output.view(rows, attn.num_local_heads, attn.v_head_dim).transpose(0, 1))
    output = output.reshape(rows, attn.num_local_heads * attn.v_head_dim)
    return torch.nn.functional.pad(output, (0, 0, 0, capacity - rows))


def compute_fresh_qk_compressed(
    self_attn, hidden_states: torch.Tensor, positions: torch.Tensor
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Fresh `(q, kv_a, k_pe)` for `hidden_states` at `positions`, mirroring
    `forward_normal_prepare`'s `q_lora_rank is None` branch (asserted by the
    caller) up to — but not including — `kv_b_proj` decompression, since
    Phase 2 writes the compressed pair back to the pool and only decompresses
    once for the whole (frozen+active) sequence. `kv_a` is 2D
    `[n, kv_lora_rank]`, `k_pe` is `[n, 1, qk_rope_head_dim]`, both ready for
    `set_mla_kv_buffer`.
    """
    q, kv_a, k_pe = _project_fresh_qk_compressed(self_attn, hidden_states)
    q_pe, k_pe = self_attn.rotary_emb(positions, q[..., self_attn.qk_nope_head_dim:], k_pe)
    q[..., self_attn.qk_nope_head_dim:] = q_pe
    return q, kv_a, k_pe


def _project_fresh_qk_compressed(self_attn, hidden_states):
    q = self_attn.q_proj(hidden_states)[0].view(
        -1, self_attn.num_local_heads, self_attn.qk_head_dim
    )
    latent_cache = self_attn.kv_a_proj_with_mqa(hidden_states)[0]
    kv_a, _ = latent_cache.split(
        [self_attn.kv_lora_rank, self_attn.qk_rope_head_dim], dim=-1
    )
    latent_cache = latent_cache.unsqueeze(1)
    kv_a = self_attn.kv_a_layernorm(kv_a)
    k_pe = latent_cache[:, :, self_attn.kv_lora_rank :]
    return q, kv_a, k_pe


class DeepseekMHAPICForwardMixin:
    """Prepare PIC fresh rows for the native MHA core.

    Real-position Q and compressed private KV are prepared here. The backend
    handles public segment writes and cached-hit rerotation during attention.
    """

    def init_pic_mha_metadata(self):
        # CUDA graph capture can prepare before the first eager forward.
        self.attn_mha.kv_b_proj = getattr(self, "kv_b_proj", None)
        self.attn_mha.rotary_emb = self.rotary_emb
        self.attn_mha.qk_nope_head_dim = self.qk_nope_head_dim
        self.attn_mha.concat_and_cast_mha_k = self._concat_and_cast_mha_k

    def forward_normal_prepare(
        self: "DeepseekV2AttentionMLA",
        positions: torch.Tensor,
        hidden_states: torch.Tensor,
        forward_batch: ForwardBatch,
        zero_allocator: BumpAllocator,
    ):
        if not uses_pic_mha(forward_batch) or self.rotary_emb is None or (
            not forward_batch.pic_algorithm.settings.position_correction
            and self.q_lora_rank is not None
        ):
            return super().forward_normal_prepare(
                positions, hidden_states, forward_batch, zero_allocator
            )
        assert _is_cuda, "PIC MLA prefill requires CUDA"
        assert self.q_lora_rank is None and not self.use_dsa, (
            "PIC MLA prefill requires non-DSA attention without Q-LoRA"
        )
        # Derotate/rerotate composes to a delta rotation only when the cos/sin
        # cache carries no extra amplitude scale.
        mscale = getattr(self.rotary_emb, "mscale", 1.0)
        assert not forward_batch.pic_algorithm.settings.position_correction or abs(mscale - 1.0) < 1e-6, (
            f"PIC MLA positional correction requires rotary_emb.mscale == 1.0, got {mscale}"
        )

        # Batch positions contain the real fresh-row placement; the argument may
        # still refer to the tensor from before PIC position preparation.
        q, kv_a, k_pe = compute_fresh_qk_compressed(
            self, hidden_states, forward_batch.positions
        )
        # CUDA stores the compressed pair and does not read latent_cache.
        self._set_mla_kv_buffer(None, kv_a, k_pe, forward_batch)
        selection = getattr(forward_batch, "pic_token_selection", None)
        if selection is not None and self.layer_id == selection.layer_id:
            from nebula.integrations.sglang.execution.token_selection import score_token_selection

            score_token_selection(self, q, forward_batch)

        return q, None, None, forward_batch


# Model discovery imports this adapter without resolving a global plugin hook.
for _backend, _handler in tuple(AttentionBackendRegistry._handlers.items()):
    AttentionBackendRegistry.register(_backend, partial(dispatch_pic_mha, _handler))
