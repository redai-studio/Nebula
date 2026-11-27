"""Algorithm identity and explicit parameters replace HYPIC presets."""
from array import array
from types import SimpleNamespace

import pytest
from sglang.srt.server_args import ServerArgs
from sglang.srt.arg_groups.overrides import resolving_view, resolution_result
from nebula.integrations.sglang.server_args import PICServerArgs
from nebula.integrations.sglang.server_args import resolve_algorithm, resolve_dummy_ids


def test_pic_flags_exist_with_defaults():
    args = ServerArgs(model_path="dummy")
    assert not args.pic_enable
    assert not hasattr(args, "pic_separator_str")
    assert not hasattr(args, "pic_mode") and not hasattr(args, "pic_recompute")
    assert args.pic_rope is None and args.pic_recompute_tokens is None
    assert args.pic_dummy_tokens is None
    assert args.pic_checkpoint_layers is None
    assert args.pic_recompute_ratio is None
    assert args.pic_segment_min_tokens == -1
    assert args.pic_scatter_timeout_s == 600.0
    assert args.pic_scatter_data_deadline_s == 300.0


@pytest.mark.parametrize("name", ["naive", "hypic", "epic", "cacheblend", "a3", "redknot"])
@pytest.mark.parametrize("view", [False, True])
def test_algorithm_selection_enables_pic_without_legacy_enable_flag(name, view):
    args = ServerArgs(model_path="dummy", pic_algorithm=name,
                      chunked_prefill_size=-1, page_size=1)
    args._model_config = SimpleNamespace(hf_config=SimpleNamespace(
        num_hidden_layers=3, num_attention_heads=4, architectures=["DeepseekV2ForCausalLM"]))
    config = resolving_view(args) if view else args
    algorithm = resolve_algorithm(config)
    assert algorithm.name == name
    assert resolving_view(args).pic_enable
    assert resolution_result(args, "pic_enable")
    assert not args.pic_enable  # The raw launch input is preserved.
    assert resolve_algorithm(resolving_view(args)) is algorithm


def test_algorithm_selection_prepares_input_ids_request_without_legacy_enable_flag():
    from nebula.integrations.sglang.serving.request import attach_request

    args = ServerArgs(model_path="dummy", pic_algorithm="naive")
    request = SimpleNamespace(origin_input_ids=[1, 2])
    attach_request(request, SimpleNamespace(), args)
    assert request.pic_segments == [(0, 2)]
    assert request.pic_segment_cacheable == [False]


def test_algorithm_selection_reaches_early_validation_and_runtime_projection():
    from sglang.srt.runtime_context import _build_config_bags

    args = ServerArgs(model_path="dummy", pic_algorithm="hypic", chunked_prefill_size=-1)
    args.resolve_once()
    config = resolving_view(args)
    assert not args.pic_enable and args._raw_input["pic_enable"] is False
    assert config.pic_enable and config.radix_cache_backend == "nebula"
    assert config.linear_attn_prefill_backend == config.linear_attn_decode_backend == "triton"
    assert _build_config_bags(args)["nebula"].pic_enable


@pytest.mark.asyncio
async def test_algorithm_selection_reaches_native_pic_tokenization(monkeypatch):
    from sglang.srt.managers import tokenizer_manager
    from sglang.srt.managers.io_struct import GenerateReqInput

    args = ServerArgs(model_path="dummy", pic_algorithm="naive", chunked_prefill_size=-1)
    args.resolve_once()
    assert not args.pic_enable
    manager = tokenizer_manager.TokenizerManager.__new__(tokenizer_manager.TokenizerManager)
    manager.server_args, manager.tokenizer, manager.mm_processor = args, object(), None

    class ReachedPIC(Exception):
        pass

    def tokenize(obj, text, tokenizer):
        assert text == "<pic>document</pic>query" and tokenizer is manager.tokenizer
        raise ReachedPIC

    async def native_tokenize(*args):
        pytest.fail("explicit algorithm must use PIC segment tokenization")

    monkeypatch.setattr(tokenizer_manager, "tokenize_request", tokenize)
    manager._tokenize_texts = native_tokenize
    monkeypatch.delenv("PIC_DIAG_FORCE_SPLIT", raising=False)
    with pytest.raises(ReachedPIC):
        await manager._tokenize_one_request(GenerateReqInput(text="<pic>document</pic>query"))


@pytest.mark.parametrize("flags,message,error", [
    ({"enable_streaming_session": True}, "streaming", ValueError),
    ({"chunked_prefill_size": 2048}, "chunked_prefill_size", AssertionError),
    ({"page_size": 16}, "page_size", AssertionError),
    ({"pic_checkpoint_algo": "epic"}, "contradicts", ValueError),
])
def test_algorithm_selection_does_not_skip_early_constraints(flags, message, error):
    options = dict(model_path="dummy", pic_algorithm="hypic", chunked_prefill_size=-1)
    options.update(flags)
    with pytest.raises(error, match=message):
        ServerArgs(**options).resolve_once()


def test_algorithm_selection_configures_pic_hicache_before_full_resolution(monkeypatch):
    monkeypatch.delenv("PIC_DISABLE_UNICACHE", raising=False)
    args = ServerArgs(model_path="dummy", pic_algorithm="naive", enable_hierarchical_cache=True)
    assert PICServerArgs.configure_pic_hicache(args) == {"hicache_write_policy": "write_through_lru"}


def test_redknot_selection_checks_constraints_without_legacy_enable_flag():
    args = ServerArgs(model_path="dummy", pic_algorithm="redknot")
    args._model_config = SimpleNamespace(hf_config=SimpleNamespace(architectures=["MistralForCausalLM"]))
    with pytest.raises(AssertionError, match="only supports"):
        PICServerArgs.check_redknot_constraints(args)


@pytest.mark.parametrize("architecture", ["DeepseekV2ForCausalLM", "MistralForCausalLM", "Qwen3MoeForCausalLM"])
def test_pic_token_selector_checks_architecture_not_directory_name(caplog, architecture):
    args = ServerArgs(model_path="/models/custom-checkpoint", pic_enable=True,
                      pic_algorithm="cacheblend", chunked_prefill_size=-1, page_size=1)
    args._model_config = SimpleNamespace(hf_config=SimpleNamespace(architectures=[architecture]))
    PICServerArgs.check_pic_constraints(args)
    assert "PIC heuristic gate" not in caplog.text
    args._model_config = SimpleNamespace(hf_config=SimpleNamespace(architectures=["UnknownModel"]))
    with pytest.raises(ValueError, match="does not support model architecture"):
        PICServerArgs.check_pic_constraints(args)


def test_pic_enable_requires_chunked_prefill_disabled():
    with pytest.raises(AssertionError, match="chunked_prefill_size"):
        ServerArgs(model_path="Qwen/Qwen3.5-35B-A3B", pic_enable=True,
                   chunked_prefill_size=2048).resolve_once()


def test_pic_rejects_unsupported_streaming_sessions():
    with pytest.raises(ValueError, match="PIC does not support streaming"):
        ServerArgs(model_path="Qwen/Qwen3.5-35B-A3B", pic_enable=True,
                   chunked_prefill_size=-1, enable_streaming_session=True).resolve_once()


@pytest.mark.parametrize(("flags", "message"), [
    ({"enable_pdmux": True}, "split-prefill"),
    ({"is_embedding": True}, "embedding prefill"),
    ({"speculative_algorithm": "EAGLE"}, "speculative decoding"),
    ({"decoupled_spec_role": "verifier"}, "speculative decoding"),
])
def test_pic_rejects_unsupported_execution_modes(flags, message):
    args = ServerArgs(model_path="Qwen/Qwen3.5-35B-A3B", pic_enable=True, **flags)
    with pytest.raises(ValueError, match=message):
        PICServerArgs.check_pic_constraints(args)
    args.pic_enable = False
    assert PICServerArgs.check_pic_constraints(args) == {}


def test_cli_exposes_algorithm_and_parameters_not_presets():
    import argparse

    parser = argparse.ArgumentParser()
    ServerArgs.add_cli_args(parser)
    parsed = parser.parse_args([
        "--model", "dummy", "--pic-algorithm", "epic",
        "--pic-recompute-tokens", "0", "--pic-dummy-tokens", "4", "--pic-rope",
    ])
    assert parsed.pic_algorithm == "epic" and parsed.pic_rope
    assert parsed.pic_recompute_tokens == 0 and parsed.pic_dummy_tokens == 4
    launch = ServerArgs.from_cli_args(parsed)
    assert resolve_algorithm(launch).name == "epic"
    assert resolving_view(launch).pic_enable
    for removed in ("--pic-mode", "--no-pic-recompute"):
        with pytest.raises(SystemExit):
            parser.parse_args(["--model", "dummy", removed, "transition"])


def test_pic_resolution_preserves_raw_parameters_and_selects_plugin_cache():
    args = ServerArgs(model_path="dummy", pic_enable=True,
                      pic_recompute_tokens=0, pic_rope=False,
                      chunked_prefill_size=-1, page_size=1)
    args.resolve_once()
    cfg = resolving_view(args)
    assert args.pic_recompute_tokens == 0 and args.pic_rope is False
    assert args.radix_cache_backend is None and cfg.radix_cache_backend == "nebula"
    assert cfg.linear_attn_prefill_backend == cfg.linear_attn_decode_backend == "triton"
    assert cfg.mamba_radix_cache_strategy == "auto"
    assert cfg.hicache_write_policy == "write_through"
    assert resolve_algorithm(cfg).settings.recompute_tokens == 0
    assert not resolve_algorithm(cfg).settings.recompute_positions


@pytest.mark.parametrize("name,tokens,ratio,layer", [
    ("hypic", 8, None, ()), ("epic", 16, None, ()),
    ("cacheblend", None, 0.15, (1,)), ("a3", None, 0.15, (1,)),
])
def test_launch_defaults_come_from_algorithm_settings(name, tokens, ratio, layer):
    settings = resolve_algorithm(ServerArgs(model_path="dummy", pic_enable=True,
                                            pic_algorithm=name)).settings
    assert settings.recompute_tokens == tokens
    assert settings.recompute_ratio == ratio
    assert settings.check_layers == layer
    assert settings.dummy_tokens == 0


@pytest.mark.parametrize("name", ["hypic", "epic", "a3", "cacheblend"])
def test_recompute_budget_flags_are_shared_and_exclusive(name):
    import argparse

    parser = argparse.ArgumentParser()
    ServerArgs.add_cli_args(parser)
    flags = ["--model-path", "dummy", "--pic-enable", "--pic-algorithm", name]
    for option, value, field, expected in (
        ("--pic-recompute-tokens", "3", "recompute_tokens", 3),
        ("--pic-recompute-ratio", "0.25", "recompute_ratio", 0.25),
    ):
        parsed = ServerArgs.from_cli_args(parser.parse_args(flags + [option, value]))
        assert getattr(resolve_algorithm(parsed).settings, field) == expected

    args = ServerArgs(model_path="dummy", pic_enable=True, pic_algorithm=name,
                      pic_recompute_ratio=0.25, pic_recompute_tokens=0)
    with pytest.raises(ValueError, match="mutually exclusive"):
        resolve_algorithm(args)


@pytest.mark.parametrize("name", ["hypic", "epic", "a3", "cacheblend", "redknot"])
@pytest.mark.parametrize("flags,count,content", [
    ({}, 4, "algorithm anchor"),
    ({"pic_dummy_tokens": 0}, 0, "algorithm anchor"),
    ({"pic_dummy_tokens": 6}, 6, "algorithm anchor"),
    ({"pic_dummy_content": "explicit anchor"}, 4, "explicit anchor"),
    ({"pic_dummy_tokens": 6, "pic_dummy_content": "explicit anchor"}, 6, "explicit anchor"),
])
def test_dummy_defaults_belong_to_each_algorithm(monkeypatch, name, flags, count, content):
    import importlib
    from transformers import PretrainedConfig

    module = importlib.import_module(f"nebula.algorithms.{name}")
    settings_name = {"hypic": "HYPICSetting", "epic": "EPICSetting", "a3": "A3Setting",
                     "cacheblend": "CacheBlendSetting", "redknot": "RedKnotSetting"}[name]
    base = getattr(module, settings_name)
    class AlgorithmDefaults(base, frozen=True, kw_only=True):
        dummy_tokens: int = 4
        dummy_content: str | None = "algorithm anchor"
    monkeypatch.setattr(module, settings_name, AlgorithmDefaults)
    args = ServerArgs(model_path="dummy", pic_enable=True, pic_algorithm=name, **flags)
    args._model_config = SimpleNamespace(hf_config=PretrainedConfig(num_hidden_layers=3, num_attention_heads=4))
    settings = resolve_algorithm(args).settings
    assert settings.dummy_tokens == count
    assert settings.dummy_content == content


@pytest.mark.parametrize("tokens", [0, 16])
def test_dummy_count_is_independent_of_recomputation(tokens):
    from nebula.integrations.sglang.serving.request import attach_request

    args = ServerArgs(model_path="dummy", pic_enable=True, pic_algorithm="epic",
                      pic_recompute_tokens=tokens, pic_dummy_tokens=4)
    req = SimpleNamespace(input_ids=array("q", [1, 2]), pic_scatter_single_seg=True)
    assert list(req.input_ids) == [1, 2]
    attached = SimpleNamespace(origin_input_ids=req.input_ids)
    attach_request(attached, req, args)
    assert attached.pic_segments == [(0, 2)]
    assert attached.pic_segment_cacheable == [True]
    assert attached.pic_segment_roles == ['chunk']
    assert resolve_dummy_ids(resolve_algorithm(args).settings, args, SimpleNamespace(bos_token_id=99)) == (99,) * 4
    assert not hasattr(attached, 'pic_dummy_token_ids')
    assert resolve_algorithm(args).settings.recompute_positions is (tokens > 0)


def test_zero_recompute_does_not_add_dummy_tokens():
    from nebula.integrations.sglang.serving.request import attach_request

    args = ServerArgs(model_path="dummy", pic_enable=True, pic_algorithm="epic",
                      pic_recompute_tokens=0)
    req = SimpleNamespace(input_ids=[1, 2], pic_scatter_single_seg=True)
    attached = SimpleNamespace(origin_input_ids=req.input_ids)
    attach_request(attached, req, args)
    assert resolve_dummy_ids(resolve_algorithm(args).settings, args, None) == ()
    assert req.input_ids == [1, 2]


def test_dummy_warmup_works_without_worker_tokenizer():
    from nebula.integrations.sglang.serving.request import attach_request

    args = ServerArgs(model_path="dummy", pic_enable=True, pic_algorithm="epic",
                      pic_recompute_tokens=0, pic_dummy_tokens=4)
    args._model_config = SimpleNamespace(hf_config=SimpleNamespace(bos_token_id=77))
    req = SimpleNamespace(input_ids=[1, 2], pic_scatter_single_seg=True)
    attached = SimpleNamespace(origin_input_ids=req.input_ids)
    attach_request(attached, req, args)
    assert resolve_dummy_ids(resolve_algorithm(args).settings, args, None) == (77,) * 4
    assert list(req.input_ids) == [1, 2]


def test_naive_does_not_force_transition_backend():
    args = ServerArgs(model_path="dummy", pic_enable=True, pic_algorithm="naive",
                      chunked_prefill_size=-1, page_size=1)
    overrides = PICServerArgs.check_pic_constraints(args)
    assert "linear_attn_prefill_backend" not in overrides
    assert not resolve_algorithm(args).settings.recompute_positions


@pytest.mark.parametrize("flags", [
    dict(pic_redknot_enable=True, pic_redknot_head_config="/missing/heads.json"),
    dict(pic_redknot_profile_enable=True, pic_redknot_sparse_ffn_enable=True),
])
def test_disabled_pic_ignores_algorithm_constraints(flags):
    args = ServerArgs(model_path="dummy", **flags)
    assert PICServerArgs.check_pic_constraints(args) == {}
    assert PICServerArgs.check_redknot_constraints(args) is None


@pytest.mark.parametrize("name", ["redknot", "epic"])
def test_canonical_identity_does_not_rewrite_legacy_flags(name):
    args = ServerArgs(model_path="dummy", pic_enable=True, pic_algorithm=name,
                      chunked_prefill_size=-1, page_size=1)
    args._model_config = SimpleNamespace(hf_config=SimpleNamespace(
        num_hidden_layers=3, num_attention_heads=4, architectures=["DeepseekV2ForCausalLM"]))
    PICServerArgs.check_pic_constraints(args)
    PICServerArgs.check_redknot_constraints(args)
    assert resolve_algorithm(args).name == name
    assert args.pic_checkpoint_algo is None and not args.pic_redknot_enable


@pytest.mark.parametrize('count', [None, 0, 4])
def test_custom_dummy_content_is_tokenized_once_without_requiring_bos(monkeypatch, count):
    from unittest.mock import Mock
    from nebula.integrations.sglang.serving.request import attach_request

    args = ServerArgs(model_path='dummy', pic_enable=True, pic_algorithm='epic',
                      pic_dummy_tokens=count, pic_dummy_content='system prompt')
    tokenizer = SimpleNamespace(encode=Mock(return_value=[11, 12]))
    load = Mock(return_value=tokenizer)
    monkeypatch.setattr('transformers.AutoTokenizer.from_pretrained', load)
    from nebula.integrations.sglang.cache.picache import PICache
    from nebula.integrations.sglang.serving.scheduler import NebulaSchedulerMixin

    scheduler = NebulaSchedulerMixin()
    cache = PICache.__new__(PICache)
    cache.algorithm = resolve_algorithm(args)
    scheduler.tree_cache = SimpleNamespace(pic=cache)
    scheduler.server_args = args
    scheduler.tokenizer = None
    scheduler._pic_init_dummy_ids()
    assert cache.dummy_token_ids == (11, 12)

    for _ in range(2):
        request = SimpleNamespace(input_ids=[1, 2], pic_scatter_single_seg=True)
        attached = SimpleNamespace(origin_input_ids=request.input_ids)
        attach_request(attached, request, args)
        assert not hasattr(attached, 'pic_dummy_token_ids')
        assert list(request.input_ids) == [1, 2]
    load.assert_called_once()
    tokenizer.encode.assert_called_once_with('system prompt', add_special_tokens=False)
