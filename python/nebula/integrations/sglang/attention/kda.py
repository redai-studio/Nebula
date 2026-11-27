from typing import TYPE_CHECKING

import torch

from sglang.kernels.ops.attention.fla.chunk_delta_h import chunk_gated_delta_rule_fwd_h
from sglang.kernels.ops.attention.fla.chunk_intra import chunk_kda_fwd_intra
from sglang.kernels.ops.attention.fla.kda import (
    RCP_LN2, chunk_gla_fwd_o_gk, kda_gate_chunk_cumsum,
)
from sglang.kernels.ops.attention.fla.l2norm import l2norm_fwd
from sglang.kernels.ops.mamba.causal_conv1d_triton import causal_conv1d_fn
from sglang.srt.layers.radix_linear_attention import RadixLinearAttention

if TYPE_CHECKING:
    from sglang.srt.model_executor.forward_batch_info import ForwardBatch


class KDAPICMixin:
    def init_pic_metadata(self, forward_batch: "ForwardBatch"):
        from nebula.integrations.sglang.attention.gdn import GDNPICMixin

        cache = self.req_to_token_pool.mamba2_layer_cache(0)
        GDNPICMixin._build_segment_metadata(
            self, forward_batch, cache, conv_width=cache.conv[0].shape[-2],
        )

    def forward_extend_hypic(self, layer, forward_batch, mixed_qkv, a, b, **kwargs):
        return self._forward_extend_composed(layer, forward_batch, mixed_qkv, a, b)

    def forward_extend_naive(self, layer, forward_batch, mixed_qkv, a, b, **kwargs):
        return self._forward_extend_composed(layer, forward_batch, mixed_qkv, a, b)

    def _forward_extend_composed(
        self,
        layer: RadixLinearAttention,
        forward_batch: "ForwardBatch",
        mixed_qkv: torch.Tensor,
        a: torch.Tensor,
        b: torch.Tensor,
    ):
        """KDA forward with the batch algorithm's state composition.

        Steps:
        1. Conv1d (same as addition)
        2. Inline KDA FLA steps to get w, u, kg, Aqk
        3. fwd_h with initial_state=0 → per-seg S
        4. fwd_h with initial_state=I, u=0 → per-seg T
        5. Persist S, T; compose h_accum = h_accum @ T + S
        6. Pass3: fwd_h + fwd_o with composed h0 → final attention output
        """
        from nebula.integrations.sglang.attention.gdn import (
            _compose_pic_states, _convolve_pic_qkv, _write_pic_query_state,
        )

        assert isinstance(mixed_qkv, torch.Tensor)
        seq_len = mixed_qkv.shape[0]
        device = mixed_qkv.device

        mamba_cache_params = self.req_to_token_pool.mamba2_layer_cache(layer.layer_id)
        ssm_states = mamba_cache_params.temporal
        transition_pool = mamba_cache_params.transition
        compute_cu = self._pic_compute_cu_seqlens
        compute_indices = self._pic_compute_seg_indices
        num_segments = compute_cu.numel() - 1

        # Depthwise convolution is channel-independent, as in native KDA.
        packed = _convolve_pic_qkv(
            self, mamba_cache_params, layer, forward_batch, mixed_qkv, causal_conv1d_fn,
            layout="kda", activation="silu",
        )
        q, k, v = packed.split([layer.q_dim, layer.k_dim, layer.v_dim], dim=-1)
        # Reshape to (1, seq_len, H, D)
        q = q.unflatten(-1, (-1, layer.head_q_dim)).unsqueeze(0)
        k = k.unflatten(-1, (-1, layer.head_k_dim)).unsqueeze(0)
        v = v.unflatten(-1, (-1, layer.head_v_dim)).unsqueeze(0)

        # --- Inline KDA FLA steps ---
        # KDA uses l2norm on q/k before the kernel
        q_normed = l2norm_fwd(q.contiguous())
        k_normed = l2norm_fwd(k.contiguous())
        v_contig = v.contiguous()
        scale = layer.head_k_dim ** -0.5
        if a.ndim == 3:
            a = a.unflatten(-1, (-1, layer.head_k_dim))
        # Kimi passes raw projections. Match native KDA's fused activation,
        # beta sigmoid, and log2 gates used by its intra/output kernels.
        g_cumsum, beta_contig = kda_gate_chunk_cumsum(
            a.contiguous(), A_log=layer.A_log, dt_bias=layer.dt_bias,
            chunk_size=64, scale=RCP_LN2, cu_seqlens=compute_cu,
            lower_bound=layer.lower_bound, beta=b,
        )
        w, u, _, kg, Aqk, _ = chunk_kda_fwd_intra(
            q=q_normed, k=k_normed, v=v_contig,
            gk=g_cumsum, beta=beta_contig, scale=scale,
            cu_seqlens=compute_cu, chunk_size=64,
            safe_gate=layer.lower_bound is not None,
        )

        # --- Step 2: fwd_h with initial_state=0 → per-seg state S ---
        temp_states = self._pic_recompute_temp_states
        temp_states.zero_()
        chunk_gated_delta_rule_fwd_h(
            k=kg, w=w, u=u, gk=g_cumsum,
            initial_state=temp_states,
            initial_state_indices=compute_indices,
            cu_seqlens=compute_cu,
            use_exp2=True,
        )

        if transition_pool is not None or self._pic_requires_fresh_transition:
            # --- Step 3: T computation (h0=I, u=0) ---
            _, H_dim, D_k, D_v = ssm_states.shape
            temp_transitions = getattr(self, "_pic_temp_transitions_buf", None)
            trans_shape = (num_segments, H_dim, D_v, D_k)
            if (temp_transitions is None or temp_transitions.shape != trans_shape
                    or temp_transitions.device != device):
                temp_transitions = torch.empty(trans_shape, dtype=ssm_states.dtype, device=device)
                self._pic_temp_transitions_buf = temp_transitions
            temp_transitions.zero_()
            temp_transitions.diagonal(dim1=-2, dim2=-1).fill_(1)

            u_zero_shape = (1, seq_len, H_dim, D_v)
            u_zero = getattr(self, "_pic_u_zero_buf", None)
            if (u_zero is None or u_zero.shape != u_zero_shape
                    or u_zero.device != device):
                u_zero = torch.zeros(u_zero_shape, dtype=v_contig.dtype, device=device)
                self._pic_u_zero_buf = u_zero

            chunk_gated_delta_rule_fwd_h(
                k=kg, w=w, u=u_zero, gk=g_cumsum,
                initial_state=temp_transitions,
                initial_state_indices=compute_indices,
                cu_seqlens=compute_cu,
                use_exp2=True,
            )

        else:
            temp_transitions = None

        kernel_h0_buf = _compose_pic_states(
            self, forward_batch, ssm_states, transition_pool, temp_states, temp_transitions,
        )

        # --- Step 6: Pass3 — re-run with composed h0 ---
        _h2, v_new2 = chunk_gated_delta_rule_fwd_h(
            k=kg, w=w, u=u, gk=g_cumsum,
            initial_state=kernel_h0_buf,
            initial_state_indices=compute_indices,
            cu_seqlens=compute_cu,
            use_exp2=True,
        )
        core_attn_out = chunk_gla_fwd_o_gk(
            q=q_normed, v=v_new2, g=g_cumsum, A=Aqk, h=_h2, o=v_contig,
            scale=scale,
            cu_seqlens=compute_cu, chunk_size=64,
        )
        _write_pic_query_state(self, ssm_states, transition_pool, kernel_h0_buf)
        return core_attn_out
