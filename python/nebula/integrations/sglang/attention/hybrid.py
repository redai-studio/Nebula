from __future__ import annotations

import logging
from typing import Optional

import torch

from sglang.srt.layers.attention.base_attn_backend import SharedReadEnds
from sglang.srt.layers.radix_attention import RadixAttention
from sglang.srt.model_executor.cuda_graph_config import Backend, Phase, check_cuda_graph_backend
from sglang.srt.model_executor.forward_batch_info import ForwardBatch, ForwardMode

logger = logging.getLogger("sglang.srt.layers.attention.hybrid_linear_attn_backend")


class HybridLinearPICMixin:
    def _pic_linear_rope_kwargs(self, forward_batch: ForwardBatch) -> dict:
        """Bundle RoPE cache for linear backends that need it."""
        if (forward_batch.pic_algorithm.settings.compose != "transition"
                or not getattr(self.linear_attn_backend, "pic_state_needs_rope_rerotate", False)):
            return {}
        if self._pic_rope_cos_sin_cache is None:
            self._init_pic_rope_cache()
        return {
            "pic_rope_cos_sin_cache": self._pic_rope_cos_sin_cache,
            "pic_rope_is_neox": self._pic_rope_is_neox,
            "pic_rope_rotary_dim": self._pic_rope_rotary_dim,
        }

    def _init_pic_rope_cache(self):
        """Lazily initialize the rotary cache for Ring recurrent-state correction.

        Finds the rotary_emb on the model and stores cos_sin_cache, is_neox_style,
        and rotary_dim for Ring recurrent-state rotation.
        """
        if self._model_runner is None:
            logger.warning("_init_pic_rope_cache: no model_runner, cannot init rope cache")
            return
        model = self._model_runner.model
        # Walk model to find rotary_emb. Common locations:
        # model.model.layers[i].self_attn.rotary_emb (Qwen, Llama, etc.)
        # model.model.rotary_emb (some architectures)
        rotary_emb = None
        rotary_source = None
        if hasattr(model, "model"):
            inner = model.model
            if hasattr(inner, "rotary_emb"):
                rotary_emb = inner.rotary_emb
                rotary_source = "model.model.rotary_emb"
            elif hasattr(inner, "layers"):
                fallback = None
                fallback_source = None
                for idx, layer_module in enumerate(inner.layers):
                    for attr in ("self_attn", "attention"):
                        attn_holder = getattr(layer_module, attr, None)
                        if attn_holder is None or not hasattr(attn_holder, "rotary_emb"):
                            continue
                        source = f"model.model.layers.{idx}.{attr}.rotary_emb"
                        if fallback is None:
                            fallback = attn_holder.rotary_emb
                            fallback_source = source
                        attn = getattr(attn_holder, "attn", None)
                        layer_id = getattr(attn, "layer_id", None)
                        if layer_id in self.full_attn_layers:
                            rotary_emb = attn_holder.rotary_emb
                            rotary_source = source
                            break
                    if rotary_emb is not None:
                        break
                if rotary_emb is None:
                    rotary_emb = fallback
                    rotary_source = fallback_source
        if rotary_emb is None:
            # Fallback: search all modules
            for name, module in model.named_modules():
                if hasattr(module, "cos_sin_cache") and hasattr(module, "is_neox_style"):
                    rotary_emb = module
                    rotary_source = name
                    break
        if rotary_emb is None:
            logger.error("_init_pic_rope_cache: could not find rotary_emb on model")
            return

        self._pic_rope_cos_sin_cache = rotary_emb.cos_sin_cache
        self._pic_rope_is_neox = rotary_emb.is_neox_style
        self._pic_rope_rotary_dim = rotary_emb.rotary_dim
        logger.info(
            "PIC state rotation: initialized RoPE cache from %s "
            "(rotary_dim=%d, is_neox=%s, cache_len=%d, dtype=%s)",
            rotary_source,
            self._pic_rope_rotary_dim,
            self._pic_rope_is_neox,
            self._pic_rope_cos_sin_cache.shape[0],
            self._pic_rope_cos_sin_cache.dtype,
        )

# The native backend does not import this adapter; construction is plugin-owned.
from sglang.srt.layers.attention.hybrid_linear_attn_backend import HybridLinearAttnBackend


class NebulaHybridLinearAttnBackend(HybridLinearPICMixin, HybridLinearAttnBackend):
    """PIC plans and dispatch layered over the native hybrid backend."""

    def __init__(
        self, full_attn_backend, linear_attn_backend, full_attn_layers, model_runner=None
    ):
        super().__init__(full_attn_backend, linear_attn_backend, full_attn_layers)
        self._pic_rope_cos_sin_cache = None
        self._pic_rope_is_neox = True
        self._pic_rope_rotary_dim = 0
        self._model_runner = model_runner
        self._pic_shared_read_ready = False

    def init_forward_metadata_out_graph(self, forward_batch, in_capture=False):
        self._pic_shared_read_ready = False
        if getattr(forward_batch, "pic_segment_forward", None) is not None:
            return self.init_forward_metadata(forward_batch)
        return super().init_forward_metadata_out_graph(forward_batch, in_capture=in_capture)

    def can_run_prefill_cuda_graph(self, forward_batch):
        if getattr(forward_batch, "pic_segment_forward", None) is None:
            return True
        # Static native capture does not replay virtual PIC rows or their kernels.
        return not (
            self.use_captured_forward_metadata_for_breakable_cuda_graph
            or check_cuda_graph_backend(Phase.PREFILL, Backend.FULL)
        )

    def init_forward_metadata(self, forward_batch: ForwardBatch):
        self._pic_shared_read_ready = False
        if getattr(forward_batch, "pic_segment_forward", None) is not None:
            from nebula.integrations.sglang.attention.flashattention import get_native_pic_backend

            self._pic_segment_full_backend = get_native_pic_backend(self._model_runner)
            self._pic_segment_full_backend.init_forward_metadata(forward_batch)
            self.linear_attn_backend.init_forward_metadata(forward_batch)
            self._pic_linear_metadata_ready = False
            if (forward_batch.pic_algorithm.settings.compose == "transition"
                    and getattr(self.linear_attn_backend, "pic_state_needs_rope_rerotate", False)
                    and self._pic_rope_cos_sin_cache is None):
                self._init_pic_rope_cache()
            return
        super().init_forward_metadata(forward_batch)

    def prepare_prefill_shared_read_snapshot(self, forward_batch, *, num_qo_tokens):
        # No event on a partial/unsupported plan, or after a failed preparation.
        self._pic_shared_read_ready = False
        from sglang.srt.environ import envs

        if (not envs.SGLANG_ENABLE_PREFILL_WAR_READ_DONE.get()
                or envs.SGLANG_FORCE_COARSE_WAR_BARRIER.get()):
            return
        from sglang.srt.disaggregation.utils import DisaggregationMode
        from sglang.srt.layers.attention.linear.gdn_backend import GDNAttnBackend
        from sglang.srt.mem_cache.memory_pool import HybridLinearKVPool, MHATokenToKVPool
        from sglang.srt.runtime_context import get_disagg, get_exec, get_parallel, get_schedule
        from nebula.integrations.sglang.attention.flashattention import FlashAttentionPICBackend

        runner = self._model_runner
        full = getattr(self, "_pic_segment_full_backend", None)
        parallel = get_parallel()
        if not (
            forward_batch.forward_mode == ForwardMode.EXTEND
            and getattr(forward_batch, "pic_segment_forward", None) is not None
            and getattr(forward_batch, "pic_algorithm", None) is not None
            and num_qo_tokens >= forward_batch.input_ids.numel()
            and forward_batch.input_ids.is_cuda
            and not get_schedule().disable_overlap_schedule and not runner.is_draft_worker
            and runner.spec_algorithm.is_none()
            and get_exec().dllm.dllm_algorithm is None
            and not runner.model_config.is_encoder_decoder
            and parallel.pp_size == parallel.attn_cp_size == parallel.attn_dcp_size == 1
            and DisaggregationMode(get_disagg().disaggregation_mode) == DisaggregationMode.PREFILL
            and type(self.linear_attn_backend) is GDNAttnBackend
            and type(full) is FlashAttentionPICBackend
            and type(full.token_to_kv_pool) is HybridLinearKVPool
            and type(full.token_to_kv_pool.full_kv_pool) is MHATokenToKVPool
            and full.token_to_kv_pool.full_kv_pool.dtype in (torch.float16, torch.bfloat16)
            and not full.kv_index_translator.is_translating
            and full.kv_cache_dtype in (torch.float16, torch.bfloat16)
            and not full.use_mla and not full.use_sliding_window_kv_pool
            and forward_batch.pic_algorithm.settings.correction_kind not in ("token", "head")
            and self.can_run_prefill_cuda_graph(forward_batch)
            and not getattr(forward_batch, "can_run_tbo", False)
            and not getattr(forward_batch, "full_prefill_cuda_graph_capture", False)
            and not torch.cuda.is_current_stream_capturing()
        ):
            return
        # FA has already snapshotted req->KV rows. GDN snapshots req->state and
        # all PIC slot metadata here; held cache values and owned targets stay put.
        if self.linear_attn_backend.prepare_pic_shared_read_snapshot(forward_batch):
            self._pic_linear_metadata_ready = True
            self._pic_shared_read_ready = True

    def shared_read_ends(self, fm):
        if fm == ForwardMode.EXTEND and self._pic_shared_read_ready:
            return SharedReadEnds.PRE_REPLAY
        return super().shared_read_ends(fm)

    def forward_extend(
        self,
        layer: RadixAttention,
        forward_batch: ForwardBatch,
        save_kv_cache: bool = True,
        q: Optional[torch.Tensor] = None,
        k: Optional[torch.Tensor] = None,
        v: Optional[torch.Tensor] = None,
        mixed_qkv: Optional[torch.Tensor] = None,
        a: Optional[torch.Tensor] = None,
        b: Optional[torch.Tensor] = None,
        **kwargs,
    ):
        if getattr(forward_batch, "pic_algorithm", None) is None:
            return super().forward_extend(
                layer, forward_batch, save_kv_cache, q, k, v, mixed_qkv, a, b, **kwargs
            )
        if getattr(forward_batch, "pic_segment_forward", None) is None:
            raise ValueError("Hybrid PIC prefill requires a SegmentForward plan")
        layer_id = layer.layer_id if layer else kwargs["layer_id"]
        if layer_id in self.full_attn_layers:
            if not hasattr(layer, "rotary_emb"):
                for module in self._model_runner.model.modules():
                    if getattr(module, "attn", None) is layer and hasattr(module, "rotary_emb"):
                        layer.rotary_emb = module.rotary_emb
                        break
            return self._pic_segment_full_backend.forward_extend(
                q, k, v, layer, forward_batch, save_kv_cache, **kwargs
            )
        compose = forward_batch.pic_algorithm.settings.compose
        if compose == "addition":
            forward = self.linear_attn_backend.forward_extend_naive
        elif compose == "transition":
            forward = self.linear_attn_backend.forward_extend_hypic
        else:
            raise ValueError(f"Unsupported linear PIC composition: {compose!r}")
        if not self._pic_linear_metadata_ready:
            self.linear_attn_backend.init_pic_metadata(forward_batch)
            self._pic_linear_metadata_ready = True
        return forward(
            layer=layer, forward_batch=forward_batch, mixed_qkv=mixed_qkv,
            a=a, b=b, q=q, k=k, v=v,
            **{**kwargs, **self._pic_linear_rope_kwargs(forward_batch)},
        )
