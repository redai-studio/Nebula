"""Ring checkpoint compatibility over native Bailing configuration and kernels.

Ring decode uses SGLang's native SegLA projection. Its FP32 reduction order
can differ from the legacy ordered projection and change generated outputs
and accuracy.
"""

import logging

from transformers import PretrainedConfig
from sglang.srt.configs.bailing_hybrid import BailingHybridConfig


logger = logging.getLogger(__name__)

RING_ARCHITECTURES = (
    "BailingMoELinearForCausalLM", "BailingMoeLinearForCausalLM",
    "BailingMoeLinearV2ForCausalLM",
)


class RingConfig(BailingHybridConfig):
    model_type = "bailing_moe_linear"

    def __init__(self, **kwargs):
        # Preserve loaded checkpoint defaults; Bailing's constructor adds MLA fields.
        kwargs.setdefault("use_kda", False)
        kwargs.setdefault("for_nextn_model", False)
        kwargs.setdefault("layer_group_size", 1)
        kwargs.setdefault("num_linear_key_value_heads", kwargs.get("num_attention_heads", 1))
        kwargs.setdefault("head_dim", kwargs.get("hidden_size", 0) // max(kwargs.get("num_attention_heads", 1), 1))
        PretrainedConfig.__init__(self, **kwargs)


def adapt_ring_config(config, *args, **kwargs):
    if getattr(config, "use_kda", False):
        return config
    if isinstance(config, BailingHybridConfig) and not isinstance(config, RingConfig):
        return config
    if (getattr(config, "model_type", None) != "bailing_moe_linear"
            and not any(arch in RING_ARCHITECTURES for arch in (config.architectures or []))):
        return config
    if not isinstance(config, RingConfig):
        config = RingConfig(**(config.to_dict() | {"model_type": config.model_type}))
    from sglang.srt.configs.linear_attn_model_registry import (
        LinearAttnModelSpec, get_linear_attn_spec, register_linear_attn_model,
    )

    if get_linear_attn_spec(config) is None:
        register_linear_attn_model(LinearAttnModelSpec(
            config_class=RingConfig,
            backend_class_name="sglang.srt.layers.attention.linear.lightning_backend.LightningAttentionBackend",
            support_mamba_cache_extra_buffer=True,
        ))
    return config


def ring_qk_norm(original, x, weight, bias=None, z=None, **kwargs):
    """Keep Ring's FP32 Q/K RMS reduction order stable across compilers.

    This hook targets Bailing's local Q/K normalization alias. A separate
    constructor hook configures supported gated output norms.
    """
    import torch
    if (
        x.dtype == torch.float32
        and x.ndim == 3
        and x.shape[-1] == 128
        and z is None
        and bias is None
        and kwargs.get("is_rms_norm", False)
    ):
        kwargs["ordered_reduction"] = True
    return original(x, weight, bias, z=z, **kwargs)


def configure_ring_gate_norm(result, norm, *args, **kwargs):
    """Select the same ordered RMS reduction for Ring's gated output norm."""
    if norm.group_size in (512, 1024):
        norm.ordered_reduction = True
    return result


def register_ring_models():
    from sglang.srt.environ import envs
    from sglang.srt.models.registry import ModelRegistry

    if "ring" in envs.SGLANG_DISABLED_MODEL_ARCHS.get():
        return
    try:
        from sglang.srt.models.bailing_moe_linear import BailingMoELinearForCausalLM
    except ImportError as exc:
        # Match native optional-model discovery on hosts without its backend dependencies.
        logger.warning("Cannot register Ring model aliases: %s", exc)
        return

    for name in RING_ARCHITECTURES:
        # Explicit external model implementations retain their native precedence.
        ModelRegistry.models.setdefault(name, BailingMoELinearForCausalLM)
