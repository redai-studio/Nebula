"""Plugin registration preserves the native cache construction lifecycle."""

import pytest
from types import SimpleNamespace
from unittest.mock import ANY, Mock, patch

from nebula.integrations.sglang.cache.radix import NebulaRadixCache
from nebula.integrations.sglang.models.ring import adapt_ring_config
from nebula.integrations.sglang.plugin import (
    _allocate_peer_guards,
    _configure_mamba_pool,
    _create_decode_req_pool,
    _create_hybrid_req_pool,
    _create_mamba_host_pool,
    _create_kv_class,
    _get_prefill_adder_class,
    _get_replay_forward_context_batch,
    _create_unified_cache,
    _prefill_lm_head,
    _register_attention_backends,
    _wrap_attention_backend,
    register,
)
from sglang.srt.mem_cache.registry import create_unified_radix_cache
from sglang.srt.plugins.hook_registry import HookRegistry, HookType
from sglang.srt.runtime_context import get_context


def test_cache_plugin_registration():
    with patch.object(HookRegistry, "register") as registration, patch(
        "nebula.integrations.sglang.plugin._register_attention_backends"
    ), patch("sglang.srt.mem_cache.registry.register_radix_cache_backend") as cache_registration, patch(
        "sglang.srt.utils.is_cuda", return_value=True
    ):

        register()
    from nebula.integrations.sglang.cache.factory import build_cache

    cache_registration.assert_called_once_with("nebula", build_cache)
    registration.assert_any_call(
        "sglang.srt.mem_cache.registry.create_unified_radix_cache",
        _create_unified_cache,
        HookType.AROUND,
    )
    registration.assert_any_call(
        "sglang.srt.managers.scheduler.Scheduler.get_prefill_adder_class",
        _get_prefill_adder_class,
        HookType.AROUND,
    )
    registration.assert_any_call(
        "sglang.srt.model_executor.runner.prefill_cuda_graph_runner.get_replay_forward_context_batch",
        _get_replay_forward_context_batch,
        HookType.AROUND,
    )
    registration.assert_any_call(
        "sglang.srt.models.deepseek_v2.DeepseekV2AttentionMLA.forward",
        ANY,
        HookType.AROUND,
    )
    from nebula.integrations.sglang.execution.token_selection import (
        enable_token_selection,
        forward_token_selection_graph,
        forward_token_selection_layer,
        forward_token_selection_logits,
    )
    for model, layer in (
        ("llama.LlamaModel", "llama.LlamaDecoderLayer"),
        ("qwen3_moe.Qwen3MoeModel", "qwen3_moe.Qwen3MoeDecoderLayer"),
    ):
        registration.assert_any_call(
            f"sglang.srt.models.{model}.__init__", enable_token_selection, HookType.AFTER,
        )
        registration.assert_any_call(
            f"sglang.srt.models.{layer}.forward", forward_token_selection_layer, HookType.AROUND,
        )
    registration.assert_any_call(
        "sglang.srt.layers.logits_processor.LogitsProcessor.forward",
        forward_token_selection_logits,
        HookType.AROUND,
    )
    registration.assert_any_call(
        "sglang.srt.model_executor.runner.prefill_cuda_graph_runner.PrefillCudaGraphRunner._execute_body_capture",
        forward_token_selection_graph,
        HookType.AROUND,
    )
    registration.assert_any_call(
        "sglang.srt.mem_cache.memory_pool.MHATokenToKVPool._create_buffers_normal",
        _allocate_peer_guards,
        HookType.AROUND,
    )
    registration.assert_any_call(
        "sglang.srt.layers.logits_processor.LogitsProcessor._compute_lm_head",
        _prefill_lm_head,
        HookType.AROUND,
    )
    from nebula.integrations.sglang.execution.token_selection import sample_prefill_rows
    registration.assert_any_call(
        "sglang.srt.model_executor.model_runner.ModelRunner.sample", sample_prefill_rows, HookType.AROUND
    )
    assert registration.call_count == 24
    registration.assert_any_call(
        "sglang.srt.utils.hf_transformers.config.get_config",
        adapt_ring_config,
        HookType.AFTER,
    )
    registration.assert_any_call(
        "sglang.srt.layers.attention.attention_registry.attn_backend_wrapper",
        _wrap_attention_backend,
        HookType.AROUND,
    )
    registration.assert_any_call(
        "sglang.srt.disaggregation.utils.get_kv_class",
        _create_kv_class,
        HookType.AROUND,
    )


def test_cache_factory_keeps_native_hicache_setup():
    args = SimpleNamespace(pic_enable=True)
    params = SimpleNamespace(req_to_token_pool=SimpleNamespace(), component_registry_override=None)
    ctx = SimpleNamespace(server_args=args, params=params, is_hybrid_swa=False,
                          is_hybrid_ssm=True, enable_hierarchical_cache=True, tp_worker=Mock())
    cache = Mock()
    constructor = Mock(return_value=cache)
    with get_context().override_server_args(), patch("sglang.srt.mem_cache.registry.use_mlx", return_value=False):
        result = _create_unified_cache(create_unified_radix_cache, ctx, cache_class=constructor)
    assert result is cache
    constructor.assert_called_once_with(params)
    assert len(params.tree_components) == 2
    cache.init_hicache.assert_called_once_with(args, params)
    ctx.tp_worker.register_hicache_layer_transfer_counter.assert_called_once_with(cache.cache_controller.layer_done_counter)


@pytest.mark.parametrize("policy", ["write_through", "write_through_lru"])
def test_cache_plugin_defaults_to_nebula_adapter(policy):
    for enabled in (False, True):
        original = Mock()
        ctx = SimpleNamespace(server_args=SimpleNamespace(pic_enable=enabled))
        with get_context().override_server_args(hicache_write_policy=policy):
            assert _create_unified_cache(original, ctx) is original.return_value
        original.assert_called_once_with(ctx, **({"cache_class": NebulaRadixCache} if enabled else {}))


def test_pool_factory_and_memory_budget_preserve_mode_semantics():
    from sglang.srt.mem_cache.kv_cache_configurator import KVCacheConfigurator
    from nebula.integrations.sglang.cache.mamba_pool import (
        NebulaReqToTokenPool, build_decode_req_pool,
    )

    config = SimpleNamespace(mamba2_cache_params=SimpleNamespace(
        shape=SimpleNamespace(conv=[(3, 2), (4, 2)], temporal=(3, 5, 7)),
        dtype=SimpleNamespace(conv=SimpleNamespace(itemsize=2), temporal=SimpleNamespace(itemsize=4)),
        layers=[1, 2],
    ))
    tails = (3 * 2 + 4 * 2) * 2 * 2
    for enabled, name, extra in (
        (False, "hypic", 0), (True, "naive", 0),
        (True, "hypic", tails + 3 * 7 * 7 * 4 * 2),
    ):
        # Use the native slotted class: plugin data cannot be attached to it.
        configurator = object.__new__(KVCacheConfigurator)
        configurator.server_args = SimpleNamespace(pic_enable=False, pic_algorithm=name if enabled else None,
                                                         pic_checkpoint_algo=None, pic_redknot_enable=False)
        configurator.mambaish_config = config
        configurator.extra_mamba_cache_bytes_per_req = 0
        _configure_mamba_pool(None, configurator)
        assert configurator.extra_mamba_cache_bytes_per_req == extra
        for hook, constructor in (
            (_create_hybrid_req_pool, NebulaReqToTokenPool),
            (_create_decode_req_pool, build_decode_req_pool),
        ):
            original = Mock()
            hook(original, configurator)
            factory = original.call_args.kwargs.get("req_pool_factory")
            if enabled:
                assert factory.func is constructor
                assert factory.keywords == {"transition": name == "hypic", "conv_tails": name == "hypic"}
            else:
                assert factory is None


def test_pic_factory_preserves_native_streaming_validation():
    from sglang.srt.mem_cache.registry import create_tree_cache

    for backend in ("custom", "nebula"):
        ctx = SimpleNamespace(is_hybrid_swa=False, is_hybrid_ssm=True)
        cache = Mock()
        cache.supports_streaming_session.return_value = False
        with get_context().override_server_args(radix_cache_backend=backend, enable_streaming_session=True), patch(
            "sglang.srt.mem_cache.registry.get_radix_cache_factory", return_value=Mock(return_value=cache)
        ) as custom:
            with pytest.raises(NotImplementedError, match="streaming sessions run on UnifiedRadixCache"):
                create_tree_cache(ctx)
        custom.assert_called_once_with(backend)


def test_mamba_host_factory_selects_pic_adapter_only():
    from nebula.integrations.sglang.cache.mamba_host_pool import NebulaMambaPoolHost
    from nebula.integrations.sglang.cache.mamba_pool import NebulaMambaPool

    for pool in (object(), NebulaMambaPool.__new__(NebulaMambaPool)):
        original = Mock()
        assert _create_mamba_host_pool(original, pool) is original.return_value
        kwargs = {"mamba_host_pool_cls": NebulaMambaPoolHost} if isinstance(pool, NebulaMambaPool) else {}
        original.assert_called_once_with(pool, **kwargs)


@pytest.mark.parametrize(
    ("kv_layout", "io_backend", "mamba_layout"),
    [
        ("layer_first", "kernel", "page_first"),
        ("page_first", "kernel", "page_first"),
        ("page_first_direct", "direct", "page_first_direct"),
        ("layer_first", "direct", "layer_first"),
    ],
)
def test_pic_mamba_host_layout(kv_layout, io_backend, mamba_layout):
    from nebula.integrations.sglang.cache.mamba_pool import NebulaMambaPool

    pool = NebulaMambaPool.__new__(NebulaMambaPool)
    def make_host(pool, **kwargs):
        return kwargs["layout"]

    with get_context().override_server_args(
        hicache_mem_layout=kv_layout, hicache_io_backend=io_backend
    ):
        assert _create_mamba_host_pool(make_host, pool, layout=kv_layout) == mamba_layout
        assert _create_mamba_host_pool(make_host, object(), layout=kv_layout) == kv_layout
        assert _create_mamba_host_pool(
            make_host, pool, layout=kv_layout, mamba_host_pool_cls=object
        ) == kv_layout


def test_flash_backend_registration_keeps_native_factory_and_is_idempotent():
    from nebula.integrations.sglang.attention.flashattention import FlashAttentionPICBackend
    from sglang.srt.layers.attention.attention_registry import ATTENTION_BACKENDS

    originals = {name: Mock() for name in ("fa3", "fa4")}
    with patch.dict(ATTENTION_BACKENDS, originals), patch(
        "sglang.srt.utils.is_cuda", return_value=True
    ):
        _register_attention_backends()
        factories = {name: ATTENTION_BACKENDS[name] for name in originals}
        _register_attention_backends()
        for name, factory in factories.items():
            assert ATTENTION_BACKENDS[name] is factory
            for enabled in (False, True):
                runner = SimpleNamespace(server_args=SimpleNamespace(
                    pic_enable=enabled, pic_redknot_enable=False
                ))
                assert factory(runner) is originals[name].return_value
                kwargs = {"backend_cls": FlashAttentionPICBackend} if enabled else {}
                originals[name].assert_called_with(runner, **kwargs)


def test_full_attention_wrapper_preserves_pic_graph_guard():
    runner = SimpleNamespace(server_args=SimpleNamespace(pic_enable=True), model_config=object())
    prefill = SimpleNamespace(can_run_prefill_cuda_graph=Mock(return_value=False))
    native = object()
    hybrid = SimpleNamespace(prefill_backend=prefill)
    original = Mock()
    with patch("sglang.srt.configs.hybrid_arch.mambaish_config", return_value=None), \
         patch("sglang.srt.utils.is_npu", return_value=False), \
         patch("nebula.integrations.sglang.attention.flashattention.get_native_pic_backend", return_value=prefill), \
         patch("sglang.srt.layers.attention.hybrid_attn_backend.HybridAttnBackend", return_value=hybrid) as construct:
        _wrap_attention_backend(original, runner, native)
    construct.assert_called_once_with(runner, prefill, native)
    original.assert_called_once_with(runner, hybrid)
    batch = object()
    assert hybrid.can_run_prefill_cuda_graph(batch) is False
    prefill.can_run_prefill_cuda_graph.assert_called_once_with(batch)


def test_nixl_factory_preserves_other_backends_and_custom_managers():
    from sglang.srt.disaggregation.nixl.conn import NixlKVManager
    from sglang.srt.disaggregation.utils import KVClassType, TransferBackend
    from nebula.integrations.sglang.transfer.nixl import NebulaNixlKVManager

    for backend, kind, selected, expected in (
        (TransferBackend.NIXL, KVClassType.MANAGER, NixlKVManager, NebulaNixlKVManager),
        (TransferBackend.NIXL, KVClassType.SENDER, NixlKVManager, NixlKVManager),
        (TransferBackend.FAKE, KVClassType.MANAGER, NixlKVManager, NixlKVManager),
        (TransferBackend.NIXL, KVClassType.MANAGER, object, object),
    ):
        original = Mock(return_value=selected)
        assert _create_kv_class(original, backend, kind) is expected
        original.assert_called_once_with(backend, kind)


def test_plugin_application_keeps_optional_nixl_backend_lazy():
    import os
    import subprocess
    import sys

    code = '''
import sys
from nebula.integrations.sglang.plugin import register
from sglang.srt.plugins.hook_registry import HookRegistry
register()
HookRegistry.apply_hooks()
assert len(HookRegistry._patched) == 12, HookRegistry._patched
assert 'sglang.srt.disaggregation.nixl.conn' not in sys.modules
from sglang.srt.configs import model_config
from sglang.srt.utils.hf_transformers.config import get_config
assert model_config.get_config is get_config
from types import SimpleNamespace
from sglang.srt.managers.scheduler import Scheduler
from sglang.srt.managers.schedule_policy import PrefillAdder
from nebula.integrations.sglang.serving.admission import NebulaPrefillAdder
scheduler = Scheduler.__new__(Scheduler)
scheduler.server_args = SimpleNamespace(pic_enable=True)
assert scheduler.get_prefill_adder_class() is NebulaPrefillAdder
scheduler.server_args.pic_enable = False
assert scheduler.get_prefill_adder_class() is PrefillAdder
'''
    result = subprocess.run(
        [sys.executable, "-c", code],
        env=dict(os.environ, CUDA_VISIBLE_DEVICES=""),
        capture_output=True, text=True,
    )
    assert result.returncode == 0, result.stderr


def test_ring_aliases_resolve_without_overriding_external_models():
    from sglang.srt.models.registry import ModelRegistry
    from sglang.srt.models.bailing_moe_linear import BailingMoELinearForCausalLM
    from nebula.integrations.sglang.models.ring import register_ring_models

    names = ("BailingMoELinearForCausalLM", "BailingMoeLinearForCausalLM",
             "BailingMoeLinearV2ForCausalLM")
    with patch.dict(ModelRegistry.models, {}, clear=True):
        register_ring_models()
        for name in names:
            model, architecture = ModelRegistry.resolve_model_cls(name)
            assert model is BailingMoELinearForCausalLM
            assert architecture == name
        external = object()
        ModelRegistry.models[names[0]] = external
        register_ring_models()
        assert ModelRegistry.models[names[0]] is external



@pytest.mark.parametrize("external", [None, "arch", "class"])
def test_ring_configs_publish_native_prefix_cache_capabilities(external):
    from transformers import PretrainedConfig
    from sglang.srt.configs import linear_attn_model_registry as registry
    from nebula.integrations.sglang.models.ring import RingConfig, RING_ARCHITECTURES, register_ring_models

    custom = registry.LinearAttnModelSpec(
        config_class=RingConfig, backend_class_name="external.Backend",
        arch_names=list(RING_ARCHITECTURES) if external == "arch" else [],
    )
    with patch.object(registry, "_LINEAR_ATTN_MODEL_REGISTRY", [custom] if external else []):
        register_ring_models()
        for name in RING_ARCHITECTURES:
            config = adapt_ring_config(PretrainedConfig(
                model_type="bailing_moe_linear", architectures=[name]))
            spec = registry.get_linear_attn_spec(config)
            if external:
                assert spec is custom
            else:
                assert spec is not None
                assert spec.uses_mamba_radix_cache and spec.support_mamba_cache
                assert spec.support_mamba_cache_extra_buffer
                assert spec.backend_class_name.endswith("lightning_backend.LightningAttentionBackend")
            assert registry.get_linear_attn_config(config)[0] is spec
            before = list(registry._LINEAR_ATTN_MODEL_REGISTRY)
            assert adapt_ring_config(config) is config
            register_ring_models()
            assert registry._LINEAR_ATTN_MODEL_REGISTRY == before


def test_ring_config_reuses_native_shapes_without_adding_mla_defaults():
    from copy import deepcopy
    from transformers import PretrainedConfig
    from sglang.srt.configs.bailing_hybrid import BailingHybridConfig
    from nebula.integrations.sglang.models.ring import adapt_ring_config

    source = PretrainedConfig(
        model_type="bailing_moe_linear", architectures=["BailingMoeLinearV2ForCausalLM"],
        num_hidden_layers=20, layer_group_size=5, num_attention_heads=16,
        num_linear_key_value_heads=8, head_dim=128, hidden_size=2048,
        partial_rotary_factor=0.5, routed_scaling_factor=2.5,
    )
    before = source.to_dict()
    config = adapt_ring_config(source)
    assert isinstance(config, BailingHybridConfig)
    assert source.to_dict() == before
    for key in ("architectures", "model_type", "num_linear_key_value_heads",
                "partial_rotary_factor", "routed_scaling_factor"):
        assert getattr(config, key) == getattr(source, key)
    assert not hasattr(config, "qk_nope_head_dim")
    assert not hasattr(config, "kv_lora_rank")
    from sglang.srt.configs.hybrid_arch import hybrid_lightning_config
    from sglang.srt.configs.model_config import is_hybrid_swa_model
    assert hybrid_lightning_config(SimpleNamespace(hf_config=config)) is config
    assert not is_hybrid_swa_model(config.architectures, config)
    assert config.full_attention_layer_ids == [4, 9, 14, 19]
    assert len(config.linear_layer_ids) == 16
    assert deepcopy(config).to_dict() == config.to_dict()
    config.to_json_string()  # HF serialization constructs a default instance.
    with patch("sglang.srt.configs.bailing_hybrid.get_parallel",
               return_value=SimpleNamespace(attn_tp_size=2)):
        params = config.mamba2_cache_params
        assert params.shape.temporal == (4, 128, 128)
        assert params.layers == config.linear_layer_ids
    assert adapt_ring_config(config) is config
    other = PretrainedConfig(model_type="qwen3")
    assert adapt_ring_config(other) is other

@pytest.mark.parametrize("mode,rows,expected", [
    ("prefill", 1, 1), ("prefill", 12, 32), ("prefill", 32, 32),
    ("prefill", 33, 64), ("decode", 33, 33),
])
def test_dense_output_padding_only_in_prefill(monkeypatch, mode, rows, expected):
    import torch
    from sglang.srt import runtime_context

    monkeypatch.setattr(runtime_context, "get_disagg", lambda: SimpleNamespace(disaggregation_mode=mode))
    monkeypatch.setattr(runtime_context, "get_server_args", lambda: SimpleNamespace(pic_enable=True))
    monkeypatch.setattr(torch.Tensor, "is_cuda", property(lambda _: True))
    processor = SimpleNamespace(use_fp32_lm_head=False, rl_on_policy_target=None)
    head = SimpleNamespace(weight=torch.eye(8, dtype=torch.bfloat16))
    hidden = torch.arange(rows * 8).reshape(rows, 8).bfloat16()
    calls = []

    def project(processor, x, head, bias):
        calls.append(len(x))
        return x @ head.weight.T

    assert torch.equal(_prefill_lm_head(project, processor, hidden, head), hidden)
    assert calls == [expected]
    head.quant_method = Mock()
    assert torch.equal(_prefill_lm_head(project, processor, hidden, head), hidden)
    assert calls[-1] == rows
