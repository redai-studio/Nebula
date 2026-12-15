"""Build the PIC cache using SGLang pools and its native radix cache."""
import logging
import os

from nebula.algorithms.interface import FullAttentionPIC, LinearAttentionPIC, PICAlgorithm

logger = logging.getLogger(__name__)


def build_cache(ctx):
    from sglang.srt.arg_groups.overrides import resolving_view

    from nebula.integrations.sglang.cache.picache import PICache
    from nebula.integrations.sglang.server_args import resolve_algorithm

    args = resolving_view(ctx.server_args)
    algorithm = resolve_algorithm(args, ctx.model_config)
    validate_model(ctx.model_config.hf_config.architectures[0], algorithm)
    pure_pic = os.environ.get("PIC_DISABLE_UNICACHE")
    if pure_pic and os.environ.get("PIC_CACHE_PARTITION") == "fixed":
        raise ValueError("fixed cache partition is incompatible with PIC_DISABLE_UNICACHE")
    params = ctx.params
    pic = PICache(
        req_to_token_pool=params.req_to_token_pool,
        token_to_kv_pool_allocator=params.token_to_kv_pool_allocator,
        mamba_pool=getattr(params.req_to_token_pool, "mamba_pool", None),
        page_size=args.page_size,
        disable=False,
        algorithm=algorithm,
    )
    if pure_pic:
        logger.info("PIC enabled (pure PICache): algorithm=%s", algorithm.name)
        return pic

    from sglang.srt.mem_cache.unified_cache.components import ComponentType
    from nebula.integrations.sglang.cache.radix import NebulaRadixCache, UniCacheMambaComponent
    from nebula.integrations.sglang.cache.uni_cache import UniCache

    params.tree_components = (
        (ComponentType.FULL, ComponentType.MAMBA) if ctx.is_hybrid_ssm else (ComponentType.FULL,)
    )
    params.component_registry_override = {ComponentType.MAMBA: UniCacheMambaComponent}
    uni = UniCache(radix=NebulaRadixCache(params), pic=pic, tp_worker=ctx.tp_worker)
    if ctx.enable_hierarchical_cache:
        uni.init_hicache(ctx.server_args, params)
    elif not ctx.is_hybrid_ssm:
        # Only the factory knows this tree was built without any host tier.
        uni._device_only_full = True
    logger.info("PIC enabled (uni): algorithm=%s", algorithm.name)
    return uni


def validate_cache_configuration(ctx):
    from sglang.srt.arg_groups.overrides import resolving_view

    server_args = resolving_view(ctx.server_args)
    if (server_args.pic_enable and ctx.enable_hierarchical_cache
            and server_args.hicache_host_memory_mode != "cache"):
        raise ValueError("PIC HiCache requires --hicache-host-memory-mode cache")
    if getattr(server_args, "hicache_write_policy", None) == "write_through_lru":
        if not server_args.pic_enable:
            raise ValueError("write_through_lru requires a PIC algorithm")
        if (not ctx.enable_hierarchical_cache or ctx.disable_radix_cache
                or os.environ.get("PIC_DISABLE_UNICACHE")):
            raise ValueError(
                "write_through_lru requires HiCache with UniCache"
            )

def validate_model(model_arch: str, algorithm: PICAlgorithm | None) -> None:
    """Reject unsupported algorithm/model combinations before creating storage."""
    if algorithm is None:
        raise ValueError("PIC cache requires a configured PIC algorithm; select pic_algorithm")
    if model_arch not in algorithm.supported_model_archs:
        raise ValueError(f"{algorithm.name} does not support model architecture {model_arch}")
    if not isinstance(algorithm, FullAttentionPIC):
        raise ValueError(f"{algorithm.name} has no full-attention capability for {model_arch}")
    if model_arch not in {"DeepseekV2ForCausalLM", "MistralForCausalLM", "Qwen3MoeForCausalLM"} and not isinstance(algorithm, LinearAttentionPIC):
        raise ValueError(f"{algorithm.name} has no linear-attention capability for {model_arch}")
