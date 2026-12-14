"""Register Nebula adapters through SGLang's existing plugin mechanism."""

import logging
from functools import partial

from nebula.algorithms.interface import LinearAttentionPIC
from nebula.integrations.sglang.server_args import is_pic_enabled, resolve_algorithm

logger = logging.getLogger(__name__)


def _prefill_lm_head(original, processor, hidden_states, lm_head, embedding_bias=None):
    """Bucket only the rows of the dense output projection, after attention."""
    import torch

    rows = hidden_states.shape[0]
    pad = -rows % 32
    if rows >= 12 and pad and hidden_states.ndim == 2 and hidden_states.is_cuda:
        from sglang.srt.layers.logits_processor import should_apply_lm_head_quant_method
        from sglang.srt.runtime_context import get_disagg, get_server_args

        if (get_disagg().disaggregation_mode == "prefill"
                and is_pic_enabled(get_server_args())
                and embedding_bias is None and not hasattr(lm_head, "set_lora")
                and not processor.use_fp32_lm_head and processor.rl_on_policy_target is None
                and hidden_states.dtype == torch.bfloat16
                and getattr(getattr(lm_head, "weight", None), "dtype", None) == hidden_states.dtype
                and not should_apply_lm_head_quant_method(lm_head, getattr(lm_head, "quant_method", None))):
            # The graph covers the transformer. The eager head selects a GEMM
            # for each new request count, even with a fixed token bucket.
            padded = torch.nn.functional.pad(hidden_states, (0, 0, 0, pad))
            return original(processor, padded, lm_head, embedding_bias)[:rows]
    return original(processor, hidden_states, lm_head, embedding_bias)


def _linear_settings(server_args):
    algorithm = resolve_algorithm(server_args)
    if not isinstance(algorithm, LinearAttentionPIC):
        raise ValueError("selected algorithm has no linear-attention capability")
    return algorithm.settings

from nebula.integrations.sglang.models.ring import (
    adapt_ring_config,
    configure_ring_gate_norm,
    register_ring_models,
    ring_qk_norm,
)


def _create_flash_backend(original, runner, **kwargs):
    args = runner.server_args
    if is_pic_enabled(args):
        from nebula.integrations.sglang.attention.flashattention import FlashAttentionPICBackend

        kwargs.setdefault("backend_cls", FlashAttentionPICBackend)
    return original(runner, **kwargs)


def _register_attention_backends():
    from sglang.srt.utils import is_cuda

    if not is_cuda():
        return
    from sglang.srt.layers.attention.attention_registry import (
        ATTENTION_BACKENDS,
        register_attention_backend,
    )

    for name in ("fa3", "fa4"):
        original = ATTENTION_BACKENDS[name]
        if getattr(original, "func", None) is not _create_flash_backend:
            register_attention_backend(name)(partial(_create_flash_backend, original))


def _create_unified_cache(original, ctx, **kwargs):
    if is_pic_enabled(ctx.server_args):
        from nebula.integrations.sglang.cache.radix import NebulaRadixCache

        kwargs.setdefault("cache_class", NebulaRadixCache)
    return original(ctx, **kwargs)


def _get_prefill_adder_class(original, scheduler):
    if is_pic_enabled(scheduler.server_args):
        from nebula.integrations.sglang.serving.admission import NebulaPrefillAdder

        return NebulaPrefillAdder
    return original(scheduler)


def _get_replay_forward_context_batch(original, forward_batch, static_forward_batch):
    if getattr(forward_batch, "pic_algorithm", None) is not None:
        return forward_batch
    return original(forward_batch, static_forward_batch)


def _wrap_attention_backend(original, runner, full_attn_backend, **kwargs):
    from sglang.srt.configs.hybrid_arch import mambaish_config
    from sglang.srt.utils import is_npu

    if (
        is_pic_enabled(runner.server_args)
        and mambaish_config(runner.model_config) is not None
        and not is_npu()
    ):
        from nebula.integrations.sglang.attention.hybrid import (
            NebulaHybridLinearAttnBackend,
        )

        kwargs.setdefault(
            "hybrid_backend_factory",
            partial(NebulaHybridLinearAttnBackend, model_runner=runner),
        )
    elif is_pic_enabled(runner.server_args) and not is_npu():
        from nebula.integrations.sglang.attention.flashattention import FlashAttentionPICMixin

        if not isinstance(getattr(full_attn_backend,"prefill_backend",full_attn_backend),FlashAttentionPICMixin):
            from nebula.integrations.sglang.attention.flashattention import get_native_pic_backend
            from sglang.srt.layers.attention.hybrid_attn_backend import HybridAttnBackend

            full_attn_backend = HybridAttnBackend(runner,get_native_pic_backend(runner),full_attn_backend)
        prefill = getattr(full_attn_backend,"prefill_backend",None)
        if prefill is not None:
            full_attn_backend.can_run_prefill_cuda_graph = prefill.can_run_prefill_cuda_graph
    return original(runner, full_attn_backend, **kwargs)


def _create_hybrid_req_pool(original, configurator, **kwargs):
    if is_pic_enabled(configurator.server_args):
        from nebula.integrations.sglang.cache.mamba_pool import NebulaReqToTokenPool

        settings = _linear_settings(configurator.server_args)
        kwargs.setdefault("req_pool_factory", partial(NebulaReqToTokenPool,
            transition=settings.needs_transition_state, conv_tails=settings.needs_conv_tails))
    return original(configurator, **kwargs)


def _create_decode_req_pool(original, configurator, **kwargs):
    if is_pic_enabled(configurator.server_args):
        from nebula.integrations.sglang.cache.mamba_pool import build_decode_req_pool

        settings = _linear_settings(configurator.server_args)
        kwargs.setdefault("req_pool_factory", partial(build_decode_req_pool,
            transition=settings.needs_transition_state, conv_tails=settings.needs_conv_tails))
    return original(configurator, **kwargs)


def _configure_mamba_pool(_result, configurator):
    if is_pic_enabled(configurator.server_args) and configurator.mambaish_config is not None:
        configurator.extra_mamba_cache_bytes_per_req = _extra_mamba_state_bytes(
            configurator, _linear_settings(configurator.server_args)
        )


def _create_mamba_host_pool(original, mamba_pool, **kwargs):
    from nebula.integrations.sglang.cache.mamba_pool import NebulaMambaPool

    if isinstance(mamba_pool, NebulaMambaPool):
        from nebula.integrations.sglang.cache.mamba_host_pool import NebulaMambaPoolHost
        from sglang.srt.runtime_context import get_memory

        host_cls = kwargs.setdefault("mamba_host_pool_cls", NebulaMambaPoolHost)
        if (
            host_cls is NebulaMambaPoolHost
            and kwargs.get("layout") == "layer_first"
            and get_memory().hicache_io_backend == "kernel"
        ):
            # The KV pool owns its layout independently of the packed Mamba state.
            kwargs["layout"] = "page_first"
            logger.info("PIC HiCache kernel host layouts: KV=layer_first Mamba=page_first")
    return original(mamba_pool, **kwargs)


def _allocate_peer_guards(original, pool):
    from sglang.srt.mem_cache.memory_pool import MHATokenToKVPool
    from sglang.srt.runtime_context import get_disagg, get_server_args
    from nebula.integrations.sglang.serving.messages import MAX_PEER_GUARDS, PEER_GUARD_BYTES

    if type(pool) is not MHATokenToKVPool or pool.kv_cache_layout != "nhd" or pool.page_size != 1:
        return original(pool)
    try:
        mode = get_disagg().disaggregation_mode
        enabled = (get_disagg().disaggregation_transfer_backend == "nixl" and (
            (mode == "prefill" and is_pic_enabled(get_server_args()))
            or (mode == "decode" and get_server_args().tp_size == 1)))
    except (ValueError, AttributeError):
        enabled = False
    if not enabled:
        return original(pool)

    import torch
    from nebula.integrations.sglang.transfer.nixl import _guarded_buffers

    rows = [pool.head_num * h * pool.store_dtype.itemsize for h in (pool.head_dim, pool.v_head_dim)]
    if (min(rows) < PEER_GUARD_BYTES or pool.layer_num * sum(rows) > 1024 * 1024
            or 2 * pool.layer_num > MAX_PEER_GUARDS or torch.device(pool.device).type != "cuda"):
        return original(pool)

    # Do not cross an extra 2 MiB large-allocation boundary for any layer.
    block = 2 * 1024 * 1024
    if any(((pool.size + 1) * n - 1) // block != ((pool.size + 2) * n - 1) // block
           for n in rows):
        return original(pool)
    # Native torch.zeros initializes the private row on the same stream.
    # Restore size and the exact native tensor shapes before descriptor creation.
    size = pool.size
    try:
        pool.size = size + 1
        original(pool)
    except torch.cuda.OutOfMemoryError:
        pool.k_buffer = pool.v_buffer = None
    finally:
        pool.size = size
    if pool.k_buffer is None:
        return original(pool)
    ready = torch.cuda.current_stream(pool.device).record_event()
    for buffers in (pool.k_buffer, pool.v_buffer):
        for i, raw in enumerate(buffers):
            public = buffers[i] = raw[:-1]
            public._pic_guard_ready = ready
            _guarded_buffers[public.data_ptr()] = public


def _create_kv_class(original, transfer_backend, class_type):
    from sglang.srt.disaggregation.utils import KVClassType, TransferBackend

    selected = original(transfer_backend, class_type)
    if transfer_backend == TransferBackend.NIXL and class_type == KVClassType.MANAGER:
        from nebula.integrations.sglang.transfer.nixl import NebulaNixlKVManager, NixlKVManager

        if selected is NixlKVManager:
            return NebulaNixlKVManager
    return selected


def _extra_mamba_state_bytes(configurator, settings):
    from math import prod

    params = configurator.mambaish_config.mamba2_cache_params
    extra = 0
    if settings.needs_conv_tails:
        extra += sum(prod(shape) for shape in params.shape.conv) * params.dtype.conv.itemsize
    if settings.needs_transition_state:
        shape = params.shape.temporal
        extra += (
            shape[0] * shape[2] * shape[2]
            * params.dtype.temporal.itemsize
        )
    return extra * len(params.layers)


def _create_tree_cache(original, ctx):
    from nebula.integrations.sglang.cache.factory import validate_cache_configuration

    validate_cache_configuration(ctx)
    return original(ctx)


def register():
    from sglang.srt.plugins.hook_registry import HookRegistry, HookType
    from sglang.srt.utils import is_cuda
    from sglang.srt.mem_cache.registry import register_radix_cache_backend
    from nebula.integrations.sglang.cache.factory import build_cache
    from nebula.integrations.sglang.serving.scheduler import run_batch

    register_radix_cache_backend("nebula", build_cache)
    HookRegistry.register(
        "sglang.srt.managers.scheduler.Scheduler.run_batch",
        run_batch,
        HookType.AROUND,
    )
    HookRegistry.register(
        "sglang.srt.mem_cache.registry.create_tree_cache",
        _create_tree_cache,
        HookType.AROUND,
    )

    HookRegistry.register(
        "sglang.srt.utils.hf_transformers.config.get_config",
        adapt_ring_config,
        HookType.AFTER,
    )
    if is_cuda():
        HookRegistry.register(
            "sglang.srt.mem_cache.memory_pool.MHATokenToKVPool._create_buffers_normal",
            _allocate_peer_guards,
            HookType.AROUND,
        )
        from nebula.integrations.sglang.attention.deepseek import forward_pic_mha_graph
        from nebula.integrations.sglang.execution.token_selection import (
            enable_token_selection,
            forward_token_selection_layer,
            forward_token_selection_logits,
            forward_token_selection_graph,
            sample_prefill_rows,
        )

        for model, layer in (
            ("llama.LlamaModel", "llama.LlamaDecoderLayer"),
            ("qwen3_moe.Qwen3MoeModel", "qwen3_moe.Qwen3MoeDecoderLayer"),
        ):
            HookRegistry.register(
                f"sglang.srt.models.{model}.__init__",
                enable_token_selection,
                HookType.AFTER,
            )
            HookRegistry.register(
                f"sglang.srt.models.{layer}.forward",
                forward_token_selection_layer,
                HookType.AROUND,
            )
        HookRegistry.register(
            "sglang.srt.model_executor.runner.prefill_cuda_graph_runner.PrefillCudaGraphRunner._execute_body_capture",
            forward_token_selection_graph,
            HookType.AROUND,
        )
        HookRegistry.register(
            "sglang.srt.layers.logits_processor.LogitsProcessor._compute_lm_head",
            _prefill_lm_head,
            HookType.AROUND,
        )
        HookRegistry.register(
            "sglang.srt.model_executor.model_runner.ModelRunner.sample",
            sample_prefill_rows,
            HookType.AROUND,
        )
        HookRegistry.register(
            "sglang.srt.layers.logits_processor.LogitsProcessor.forward",
            forward_token_selection_logits,
            HookType.AROUND,
        )

        HookRegistry.register(
            "sglang.srt.models.deepseek_v2.DeepseekV2AttentionMLA.forward",
            forward_pic_mha_graph,
            HookType.AROUND,
        )
        HookRegistry.register(
            "sglang.srt.models.bailing_moe_linear.layernorm_fn",
            ring_qk_norm,
            HookType.AROUND,
        )
        HookRegistry.register(
            "sglang.srt.models.bailing_moe_linear.BailingGroupRMSNormGate.__init__",
            configure_ring_gate_norm,
            HookType.AFTER,
        )
    HookRegistry.register(
        "sglang.srt.managers.scheduler.Scheduler.get_prefill_adder_class",
        _get_prefill_adder_class,
        HookType.AROUND,
    )
    HookRegistry.register(
        "sglang.srt.model_executor.runner.prefill_cuda_graph_runner.get_replay_forward_context_batch",
        _get_replay_forward_context_batch,
        HookType.AROUND,
    )
    HookRegistry.register(
        "sglang.srt.mem_cache.registry.create_unified_radix_cache",
        _create_unified_cache,
        HookType.AROUND,
    )
    for method, hook in (
        ("_build_hybrid_req_pool", _create_hybrid_req_pool),
        ("_build_hybrid_mamba_decode_req_pool", _create_decode_req_pool),
    ):
        HookRegistry.register(
            "sglang.srt.mem_cache.kv_cache_configurator.KVCacheConfigurator." + method,
            hook,
            HookType.AROUND,
        )
    HookRegistry.register(
        "sglang.srt.mem_cache.kv_cache_configurator.KVCacheConfigurator.__post_init__",
        _configure_mamba_pool,
        HookType.AFTER,
    )
    HookRegistry.register(
        "sglang.srt.layers.attention.attention_registry.attn_backend_wrapper",
        _wrap_attention_backend,
        HookType.AROUND,
    )
    HookRegistry.register(
        "sglang.srt.mem_cache.hybrid_cache.hybrid_pool_assembler.build_mamba_host_pool",
        _create_mamba_host_pool,
        HookType.AROUND,
    )
    HookRegistry.register(
        "sglang.srt.disaggregation.utils.get_kv_class",
        _create_kv_class,
        HookType.AROUND,
    )
    _register_attention_backends()
    register_ring_models()
