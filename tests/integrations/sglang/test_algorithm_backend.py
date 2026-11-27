"""CPU lifecycle/dispatch checks; numerical executors are exercised on GPU."""
from __future__ import annotations

import ast
import pickle
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch

import nebula
import pytest
from nebula.algorithms import registry
from nebula.algorithms.hypic import HYPICSetting
from nebula.algorithms.interface import FullAttentionPIC, LinearAttentionPIC
from nebula.integrations.sglang.execution import backend as api
from nebula.integrations.sglang import server_args as configuration
from nebula.integrations.sglang.cache.factory import validate_model
from sglang.srt.arg_groups.overrides import resolving_view
from sglang.srt.server_args import ServerArgs
from transformers import PretrainedConfig


def args(**flags):
    value = ServerArgs(model_path="dummy", **flags)
    value._model_config = SimpleNamespace(hf_config=PretrainedConfig(
        architectures=["DeepseekV2ForCausalLM"], num_hidden_layers=3, num_attention_heads=4))
    return value


def executor_gate(relative_path):
    path = Path(nebula.__file__).parent / relative_path
    tree = ast.parse(path.read_text())
    gate = next(node for node in tree.body if isinstance(node, ast.FunctionDef)
                and node.name == "should_run")
    namespace = {}
    exec(compile(ast.Module(body=[gate], type_ignores=[]), str(path), "exec"), namespace)
    return namespace["should_run"]


@pytest.mark.parametrize("name,pic,profile,executor_path", [
    ("naive", True, False, None), ("hypic", True, False, None),
    ("epic", True, False, None), ("redknot", True, False, None),
    ("redknot", True, True, "integrations/sglang/execution/redknot_profile.py"),
    ("redknot", False, True, None),
    ("cacheblend", True, False, None), ("a3", True, False, None),
])
def test_worker_dispatch_preserves_extend_decode_idle_and_batch_gates(name, pic, profile, executor_path):
    flags = dict(pic_enable=False, pic_redknot_profile_enable=profile)
    if pic:
        flags["pic_algorithm"] = name
    if name == "redknot":
        flags["pic_redknot_enable"] = True
    elif name != "hypic":
        flags["pic_algorithm"] = name
    launch = args(**flags)
    algorithm = api.resolve_algorithm(launch)
    assert (algorithm.name if algorithm is not None else None) == (name if pic else None)
    extend = SimpleNamespace(is_extend=lambda: True,is_target_verify=lambda:False,is_draft_extend_v2=lambda:False)
    decode = SimpleNamespace(is_extend=lambda: False)
    idle = SimpleNamespace(is_extend=lambda: False)
    hit = SimpleNamespace(pic_hit_segments=[(0,1,b'hit')])
    miss = SimpleNamespace(pic_hit_segments=[], pic_segment_cacheable=[False])
    prime = SimpleNamespace(pic_hit_segments=[], pic_segment_cacheable=[True])
    runner, result = SimpleNamespace(server_args=launch), object()
    prepared = object()
    selection_view = object()
    with patch.object(api, "import_module") as load, \
         patch("nebula.integrations.sglang.execution.segment_forward.build_segment_forward"), \
         patch("nebula.integrations.sglang.execution.segment_forward.segment_batch_view",return_value=prepared):
        selection = load.return_value.prepare_token_selection
        selection.return_value = selection_view
        if executor_path:
            load.return_value.should_run = executor_gate(executor_path)
            load.return_value.run_prefill.return_value = result
        for mode in (extend, decode, idle):
            for reqs in ([miss], [hit], [prime], [miss, hit], []):
                batch, forward = SimpleNamespace(reqs=reqs), SimpleNamespace(forward_mode=mode,pic_reqs=reqs)
                expected = bool(executor_path) and mode is extend and reqs == [miss]
                expects_selection = name in ("cacheblend", "a3") and mode is extend and hit in reqs
                active, outcome = api.try_run_prefill(algorithm, runner, batch, forward)
                assert outcome is (result if expected else None)
                if expects_selection:
                    assert active is selection_view
                    selection.assert_called_once_with(runner, batch, forward, algorithm)
                else:
                    assert active is (prepared if pic and mode is extend and reqs and not expected else forward)
                    selection.assert_not_called()
                selection.reset_mock()
                if expected:
                    load.return_value.run_prefill.assert_called_once_with(
                        runner, batch, forward, algorithm)
                else:
                    load.return_value.run_prefill.assert_not_called()
                load.return_value.run_prefill.reset_mock()
        empty = object()
        assert api.try_run_prefill(algorithm,runner,None,empty) == (empty,None)
        if executor_path is None and name not in ("cacheblend", "a3"):
            load.assert_not_called()


@pytest.mark.parametrize("mla,rope,recompute,kind,positions,prefix,original", [
    (True, False, 0, "link", (2, 3), 2, True),
    (True, False, 0, "link", (0, 3), 2, False),
    (True, False, 0, "link", (2, 3), 1, False),
    (True, False, 0, "compile", (2, 3), 2, False),
    (True, True, 0, "link", (2, 3), 2, False),
    (True, False, 8, "link", (2, 3), 2, False),
    (False, False, 0, "link", (2, 3), 2, False),
])
def test_only_raw_hot_mla_reuses_original_native_batch(mla, rope, recompute, kind, positions, prefix, original):
    import torch

    algorithm = SimpleNamespace(settings=SimpleNamespace(
        correction_kind="prefix", position_correction=rope, recompute_positions=bool(recompute)))
    runner = SimpleNamespace(attn_backend=SimpleNamespace(prefill_backend=SimpleNamespace(use_mla=mla)))
    forward = SimpleNamespace(
        extend_prefix_lens_cpu=[prefix], extend_seq_lens_cpu=[len(positions)], seq_lens_cpu=torch.tensor([4]),
    )
    req = SimpleNamespace(
        pic_segments=[(pos, pos + 1) for pos in range(4)],
        pic_miss_segments=[(pos, pos + 1) for pos in positions],
        pic_segment_cacheable=[kind == "compile" for _ in range(4)],
        pic_hit_seam_positions={},
    )
    batch, prepared = SimpleNamespace(reqs=[req]), object()
    with patch("nebula.integrations.sglang.execution.segment_forward.build_segment_forward") as build, \
         patch("nebula.integrations.sglang.execution.segment_forward.segment_batch_view", return_value=prepared) as prepare:
        active, result = api._run_segment_prefill(algorithm, runner, batch, forward)
    assert result is None and active is (forward if original else prepared)
    assert build.call_count == (0 if original else 1)
    assert prepare.call_count == (0 if original else 1)


@pytest.mark.parametrize("flags", [
    {},
    {"pic_checkpoint_algo": "cacheblend"}, {"pic_redknot_enable": True},
])
@pytest.mark.parametrize("cached", [False, True])
def test_disabled_pic_has_no_algorithm_or_dummy_prefix(monkeypatch, flags, cached):
    from nebula.integrations.sglang.serving.request import attach_request

    launch = args(**flags)
    if cached:
        launch._nebula_algorithm = object()
    monkeypatch.setattr(configuration, "get_algorithm", lambda *args: pytest.fail("PIC algorithm constructed"))
    assert api.resolve_algorithm(launch) is None
    assert api.resolve_algorithm(launch, launch._model_config) is None
    assert api.resolve_algorithm(resolving_view(launch)) is None
    assert launch._nebula_algorithm is None
    forward = object()
    assert api.try_run_prefill(None,object(),object(),forward) == (forward,None)
    assert api.try_run_prefill(object(),SimpleNamespace(server_args=launch),object(),forward) == (forward,None)
    request = SimpleNamespace(input_ids=[1, 2], pic_segments=[(0, 2)],
                              pic_segment_cacheable=[True], pic_scatter_single_seg=True)
    attached = SimpleNamespace(origin_input_ids=request.input_ids)
    attach_request(attached, request, launch)
    assert not hasattr(attached, 'pic_dummy_token_ids')
    assert request.input_ids == [1, 2]


def test_nebula_cache_without_pic_algorithm_is_rejected():
    from nebula.integrations.sglang.cache.factory import build_cache

    launch = args(radix_cache_backend="nebula")
    with pytest.raises(ValueError, match="select pic_algorithm"):
        build_cache(SimpleNamespace(server_args=launch, model_config=launch._model_config))


@pytest.mark.parametrize("name", ["native", "", "unknown"])
def test_explicit_unknown_algorithm_does_not_fall_back_to_native(name):
    with pytest.raises(KeyError, match="unknown PIC backend"):
        api.resolve_algorithm(args(pic_algorithm=name))


def test_native_worker_forward_without_pic_algorithm(monkeypatch):
    from sglang.srt.managers import tp_worker

    logits = object()
    model_runner = SimpleNamespace(forward=Mock(return_value=SimpleNamespace(
        logits_output=logits, can_run_graph=False, expert_distribution_metrics=None,
        routed_experts_output=None, indexer_topk_output=None)))
    worker = SimpleNamespace(pic_algorithm=None, model_runner=model_runner,
                             is_dllm=lambda: False, pp_group=SimpleNamespace(is_last_rank=True))
    forward = SimpleNamespace(apply_deprecated_skip_attn_backend_init=Mock())
    for hook in ("start_forward_timing", "finish_forward_timing", "capture_pre_sample_logits"):
        monkeypatch.setattr(tp_worker, hook, Mock())
    result = tp_worker.TpModelWorker.forward_batch_generation(
        worker, None, forward_batch=forward, is_verify=True)
    assert result.logits_output is logits
    model_runner.forward.assert_called_once_with(forward, pp_proxy_tensors=None)


def test_raw_resolved_worker_pool_and_batch_share_one_configured_algorithm():
    from nebula.integrations.sglang.plugin import _linear_settings
    from nebula.integrations.sglang.cache.picache import PICache
    from nebula.integrations.sglang.execution.segment_forward import PICForwardBatch

    launch = args(pic_enable=True, pic_rope=True, pic_recompute_tokens=8)
    algorithm = api.resolve_algorithm(launch)
    assert api.resolve_algorithm(resolving_view(launch)) is algorithm
    with patch.object(configuration, "get_algorithm", side_effect=AssertionError("reparsed")):
        assert api.resolve_algorithm(launch, launch._model_config) is algorithm
        assert _linear_settings(resolving_view(launch)).needs_transition_state
        cache = PICache.__new__(PICache)
        cache.algorithm = api.resolve_algorithm(launch)
        batch = PICForwardBatch()
        batch.init_pic_metadata(SimpleNamespace(tree_cache=cache, reqs=[]))
        assert batch.pic_algorithm is algorithm
    assert isinstance(algorithm, FullAttentionPIC) and isinstance(algorithm, LinearAttentionPIC)
    assert algorithm.settings.position_correction and algorithm.settings.recompute_positions
    assert not hasattr(algorithm, "selector")
    assert not hasattr(batch, "pic_mode") and not hasattr(batch, "pic_policy")
    # Shadow/native activation clears the sole reference, retaining batch data.
    batch.pic_algorithm = None
    assert batch.pic_reqs == []


def test_worker_settings_are_isolated_and_survive_spawn_serialization():
    first = args(pic_enable=True, pic_algorithm="a3", pic_checkpoint_layers="2",
                 pic_recompute_ratio=0.7, pic_checkpoint_min_tokens=12)
    second = args(pic_enable=True, pic_algorithm="a3", pic_recompute_ratio=0.2)
    a, b = api.resolve_algorithm(first), api.resolve_algorithm(second)
    assert a is not b and a.settings is not b.settings
    assert a.settings.check_layers == (2,)
    assert a.settings.min_tokens == 12
    assert b.settings.recompute_ratio == 0.2
    restored = pickle.loads(pickle.dumps(first))
    c = api.resolve_algorithm(restored)
    assert c is restored._nebula_algorithm and c is not a
    assert c.settings == a.settings
    assert type(c) is type(a) and isinstance(c, FullAttentionPIC)


def test_unknown_algorithm_is_rejected_without_checkpoint_conversion():
    launch = args(pic_enable=True, pic_algorithm="unknown", pic_checkpoint_layers="not-an-int")
    with pytest.raises(KeyError, match="unknown PIC backend"):
        api.resolve_algorithm(launch)


def test_redknot_model_dimensions_are_bound_once_and_mismatch_is_rejected():
    launch = args(pic_enable=True, pic_redknot_enable=True, pic_redknot_local_window=16)
    algorithm = api.resolve_algorithm(launch)
    assert algorithm.settings.head_config.head_window[2][1] == 16
    assert api.resolve_algorithm(launch) is algorithm
    different_model = SimpleNamespace(hf_config=SimpleNamespace(num_hidden_layers=4, num_attention_heads=4))
    with pytest.raises(ValueError, match="differs"):
        api.resolve_algorithm(launch, different_model)
    assert api.resolve_algorithm(launch) is algorithm
    other = api.resolve_algorithm(args(pic_enable=True, pic_redknot_enable=True, pic_redknot_local_window=32))
    assert other.settings.head_config.head_window[2][1] == 32
    assert other.settings.head_config is not algorithm.settings.head_config


@pytest.mark.parametrize("explicit,checkpoint,redknot,enabled,error", [
    ("epic", None, True, True, "contradicts"),
    ("hypic", "epic", False, True, "contradicts"),
    ("epic", None, True, False, "contradicts"),
    ("hypic", "epic", False, False, "contradicts"),
    ("a3", "epic", True, False, "mutually exclusive"),
    (None, "epic", True, True, "mutually exclusive"),
])
def test_conflicting_launch_aliases_are_rejected(explicit, checkpoint, redknot, enabled, error):
    with pytest.raises(ValueError, match=error):
        api.resolve_algorithm(args(pic_algorithm=explicit, pic_checkpoint_algo=checkpoint,
                                   pic_redknot_enable=redknot, pic_enable=enabled))


@pytest.mark.parametrize("name,expected", [
    ("cacheblend", (True, True, False)), ("a3", (True, False, True)), ("epic", (False, False, False)),
])
def test_concrete_algorithms_keep_declared_inputs(name, expected):
    settings = registry.get_algorithm(name).settings
    assert (settings.needs_fresh_k, settings.needs_old_k, settings.needs_query_q) == expected


def test_full_only_model_guard():
    with pytest.raises(ValueError, match="redknot does not support"):
        validate_model("Qwen3_5MoeForCausalLM", registry.get_algorithm("redknot"))


@pytest.mark.parametrize("name", ["naive", "hypic", "a3", "cacheblend", "epic", "redknot"])
@pytest.mark.parametrize("model_arch", [
    "Qwen3_5MoeForCausalLM", "Qwen3_5MoeForConditionalGeneration",
    "KimiLinearForCausalLM", "BailingMoeLinearV2ForCausalLM",
    "BailingMoELinearForCausalLM", "DeepseekV2ForCausalLM",
    "MistralForCausalLM", "Qwen3MoeForCausalLM", "UnknownModel",
])
def test_algorithm_architecture_gate_includes_gqa_models(name, model_arch):
    settings = HYPICSetting(position_correction=model_arch != "KimiLinearForCausalLM",
                             recompute_tokens=0) if name == "hypic" else None
    algorithm = registry.get_algorithm(name, settings)
    supported = model_arch != "UnknownModel" and (
        name == "naive"
        or (name == "hypic" and model_arch in {
            "Qwen3_5MoeForCausalLM", "Qwen3_5MoeForConditionalGeneration",
            "KimiLinearForCausalLM", "BailingMoeLinearV2ForCausalLM", "BailingMoELinearForCausalLM"})
        or (name != "hypic" and model_arch == "DeepseekV2ForCausalLM")
        or (name in {"cacheblend", "a3", "epic"}
            and model_arch in {"MistralForCausalLM", "Qwen3MoeForCausalLM"}))
    if supported:
        validate_model(model_arch, algorithm)
    else:
        with pytest.raises(ValueError, match="does not support model architecture"):
            validate_model(model_arch, algorithm)


def test_model_support_uses_algorithm_declaration(monkeypatch):
    algorithm = registry.get_algorithm("a3")
    monkeypatch.setattr(type(algorithm), "supported_model_archs", ())
    with pytest.raises(ValueError, match="a3 does not support"):
        validate_model("DeepseekV2ForCausalLM", algorithm)


def test_naive_never_prepends_dummy_tokens_or_uses_hypic_overrides(monkeypatch):
    from nebula.integrations.sglang.serving import segments
    from nebula.integrations.sglang.serving.request import attach_request

    monkeypatch.setattr(segments, "get_pic_prefix_dummy_ids",
                        lambda tokenizer: pytest.fail("naive must not request dummy tokens"))
    launch = args(pic_enable=True, pic_algorithm="naive")
    with pytest.raises(ValueError, match="naive"):
        api.resolve_algorithm(args(pic_enable=True, pic_algorithm="naive", pic_rope=True))
    algorithm = api.resolve_algorithm(launch)
    assert algorithm.name == "naive"
    assert not algorithm.settings.position_correction
    assert not algorithm.settings.recompute_positions
    req = SimpleNamespace(input_ids=[1, 2], pic_scatter_single_seg=True)
    attached = SimpleNamespace(origin_input_ids=req.input_ids)
    attach_request(attached, req, launch)
    assert not hasattr(attached, 'pic_dummy_token_ids')
    assert req.input_ids == [1, 2]


@pytest.mark.parametrize('flags', [dict(pic_rope=False), dict(pic_recompute_tokens=0),
    dict(pic_checkpoint_layers='1'), dict(pic_recompute_ratio=0.1)])
def test_redknot_rejects_ignored_token_recipe_overrides(flags):
    with pytest.raises(ValueError, match='head parameters'):
        api.resolve_algorithm(args(pic_enable=True, pic_algorithm='redknot', **flags))


def test_redknot_dummy_count_is_validated_and_preserved():
    with pytest.raises(ValueError, match='nonnegative integers'):
        api.resolve_algorithm(args(pic_enable=True, pic_algorithm='redknot', pic_dummy_tokens=-1))
    assert api.resolve_algorithm(args(pic_enable=True, pic_algorithm='redknot', pic_dummy_tokens=4)).settings.dummy_tokens == 4
