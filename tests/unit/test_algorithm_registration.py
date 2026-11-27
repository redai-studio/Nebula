"""Built-in algorithm construction and operation contracts."""
from types import SimpleNamespace
from typing import ClassVar

import pytest
from nebula.algorithms import registry
from nebula.algorithms.cacheblend.selection import CheckpointSelector
from nebula.algorithms.interface import FullAttentionPIC, LinearAttentionPIC, PICAlgorithm, PICSetting


def test_get_algorithm_creates_all_builtins():
    from nebula.algorithms.redknot import RedKnotSetting

    for name in ("naive", "hypic", "redknot", "cacheblend", "a3", "epic"):
        settings = RedKnotSetting(num_layers=4, num_heads=4) if name == "redknot" else None
        algorithm = registry.get_algorithm(name, settings)
        assert algorithm.name == name
        assert isinstance(algorithm, PICAlgorithm)
        assert isinstance(algorithm, FullAttentionPIC)
        assert isinstance(algorithm, LinearAttentionPIC) is (name in ("naive", "hypic"))
        assert algorithm is not registry.get_algorithm(name)
        assert not hasattr(algorithm, "selector")
        assert not hasattr(algorithm, "full_attention") and not hasattr(algorithm, "linear_attention")
        assert type(algorithm).__struct_fields__ == ("settings",)
        assert set(type(algorithm.settings).__struct_fields__) == set(PICSetting.__struct_fields__)
        assert algorithm.settings.correction_kind == (
            "token" if name in ("cacheblend", "a3") else
            "head" if name == "redknot" else
            None if name == "naive" else "range")
        assert all(type(value) is bool for value in (
            algorithm.settings.position_correction, algorithm.settings.recompute_positions,
            algorithm.settings.keep_published_kv,
            algorithm.settings.cross_segment_attention,
        ))
        assert 0 <= algorithm.recompute_prefix_tokens(1, 8) <= 8
        if name in ("cacheblend", "a3"):
            assert algorithm.recompute_prefix_tokens(1, 8) == 0
            assert algorithm.settings.check_layers == (1,)
            assert algorithm.candidate_chunks(()) == ()
        elif name == "redknot":
            local, other = algorithm.head_indices(3)
            assert sorted(local + other) == list(range(4))
            assert algorithm.local_window_and_sink(3) == (512, 4)


@pytest.mark.parametrize("name", ["native", "missing", "", " hypic", "../hypic"])
def test_unknown_algorithm_is_rejected_before_import(monkeypatch, name):
    monkeypatch.setattr(registry, "import_module", lambda module: pytest.fail("unexpected import"))
    with pytest.raises(KeyError, match="unknown PIC backend"):
        registry.get_algorithm(name)


def test_builtin_modules_are_imported_lazily():
    import subprocess
    import sys

    subprocess.run([sys.executable, "-c", '''
import sys
from nebula.algorithms import get_algorithm
for name in ('a3', 'cacheblend', 'epic'):
    assert 'nebula.algorithms.' + name not in sys.modules
for name in ('hypic', 'redknot'):
    get_algorithm(name)
assert not any('nebula.algorithms.' + name in sys.modules for name in ('a3', 'cacheblend', 'epic'))
assert 'nebula.integrations.sglang.execution.redknot_profile' not in sys.modules
assert get_algorithm('a3').name == 'a3'
assert 'nebula.algorithms.cacheblend.selection' in sys.modules
assert 'nebula.algorithms.epic' not in sys.modules
assert get_algorithm('cacheblend').name == 'cacheblend'
'''], check=True)


class NoCapability(PICAlgorithm):
    name: ClassVar[str] = "hypic"


@pytest.mark.parametrize("result, error, message", [
    (object(), TypeError, "must return PICAlgorithm"),
    (PICAlgorithm(PICSetting()), ValueError, "name must match"),
    (NoCapability(PICSetting()), ValueError, "at least one"),
])
def test_builtin_result_validation(monkeypatch, result, error, message):
    monkeypatch.setattr(registry, "import_module", lambda module: SimpleNamespace(
        HYPICAlgorithm=lambda: result))
    with pytest.raises(error, match=message):
        registry.get_algorithm("hypic")


def test_linear_only_algorithm_preserves_model_guard():
    from nebula.integrations.sglang.cache.factory import validate_model

    class LinearOnly(PICAlgorithm, LinearAttentionPIC):
        name: ClassVar[str] = "linear_only"
        supported_model_archs: ClassVar[tuple[str, ...]] = ("Qwen3_5MoeForCausalLM",)

    algorithm = LinearOnly(PICSetting())
    assert not isinstance(algorithm, FullAttentionPIC) and isinstance(algorithm, LinearAttentionPIC)
    with pytest.raises(ValueError, match="no full-attention capability"):
        validate_model("Qwen3_5MoeForCausalLM", algorithm)


@pytest.mark.parametrize("arch", ["DeepseekV2ForCausalLM", "MistralForCausalLM", "Qwen3MoeForCausalLM"])
def test_full_attention_models_use_naive_not_hypic(arch):
    from nebula.integrations.sglang.cache.factory import validate_model

    naive = registry.get_algorithm("naive")
    validate_model(arch, naive)
    assert not any((naive.settings.position_correction, naive.settings.has_recompute_budget,
                    naive.settings.dummy_tokens, naive.settings.dummy_content))
    with pytest.raises(ValueError, match="hypic does not support"):
        validate_model(arch, registry.get_algorithm("hypic"))


def test_constructor_receives_original_settings_and_preserves_capabilities(monkeypatch):
    class BothCapabilities(PICAlgorithm, FullAttentionPIC, LinearAttentionPIC):
        name: ClassVar[str] = "hypic"

    settings = PICSetting()
    expected = BothCapabilities(settings)
    calls = []
    def construct(value):
        calls.append(value)
        return expected
    def load(module):
        assert module == "nebula.algorithms.hypic"
        return SimpleNamespace(HYPICAlgorithm=construct)
    monkeypatch.setattr(registry, "import_module", load)
    assert registry.get_algorithm("hypic", settings) is expected
    assert calls == [settings]
    assert expected.settings is settings
    assert isinstance(expected, FullAttentionPIC) and isinstance(expected, LinearAttentionPIC)
    assert registry.get_algorithm("hypic", settings) is expected
    assert calls == [settings, settings]


def test_constructor_typeerror_is_not_reinterpreted(monkeypatch):
    error = TypeError("constructor implementation error")
    def construct():
        raise error
    monkeypatch.setattr(registry, "import_module", lambda module: SimpleNamespace(
        HYPICAlgorithm=construct))
    with pytest.raises(TypeError, match="constructor implementation error") as caught:
        registry.get_algorithm("hypic")
    assert caught.value is error


@pytest.mark.parametrize("base, operation, args", [
    (CheckpointSelector, "select", (None,)),
    (FullAttentionPIC, "head_indices", (0,)),
    (LinearAttentionPIC, "compose_recurrent_states", (None, None, None, None)),
    (LinearAttentionPIC, "compose_decayed_state", (None, None, None)),
])
def test_base_operations_raise_and_do_not_declare_support(base, operation, args):
    value = base()
    with pytest.raises(NotImplementedError):
        getattr(value, operation)(*args)


def test_hypic_inherits_both_bases_without_token_or_head_support():
    policy = registry.get_algorithm("hypic")
    assert isinstance(policy, FullAttentionPIC)
    assert isinstance(policy, LinearAttentionPIC)
    assert policy.settings.correction_kind == "range"
    assert policy.settings.needs_conv_tails


def test_common_settings_are_neutral_and_owned_by_algorithm():
    class Neutral(PICAlgorithm, FullAttentionPIC, LinearAttentionPIC):
        pass

    algorithm = Neutral(PICSetting())
    assert "settings" not in getattr(FullAttentionPIC, "__annotations__", {})
    assert "settings" not in getattr(LinearAttentionPIC, "__annotations__", {})
    assert algorithm.settings.correction_kind is None
    assert algorithm.settings.check_layers == ()
    assert algorithm.settings.compose is None and algorithm.settings.recompute_tokens is None
    assert algorithm.settings.recompute_ratio is None
    assert not algorithm.settings.sparse_ffn_enabled
    assert not any((algorithm.settings.position_correction, algorithm.settings.recompute_positions,
                    algorithm.settings.keep_published_kv,
                    algorithm.settings.cross_segment_attention))
    assert not any((algorithm.settings.needs_fresh_k, algorithm.settings.needs_old_k,
                    algorithm.settings.needs_query_q, algorithm.settings.needs_transition_state,
                    algorithm.settings.needs_conv_tails, algorithm.settings.needs_prefix_correction))
    assert not hasattr(LinearAttentionPIC(), "recompute_prefix_tokens")

    configured = Neutral(PICSetting(position_correction=True, dummy_tokens=4,
                                    needs_transition_state=True))
    assert configured.settings.position_correction and configured.settings.dummy_tokens == 4
    assert configured.settings.needs_transition_state
    with pytest.raises(AttributeError):
        configured.settings.position_correction = False


@pytest.mark.parametrize("tokens", [0, 8, 16])
def test_prefix_correction_is_shared_and_parameterized(tokens):
    class Configured(PICAlgorithm, FullAttentionPIC):
        pass

    configured = Configured(PICSetting(recompute_tokens=tokens))
    assert configured.recompute_prefix_tokens(0, 8) == 0
    assert configured.recompute_prefix_tokens(1, 8) == min(tokens, 8)


@pytest.mark.parametrize("name, expected", [
    ("a3", (True, False, True)),
    ("cacheblend", (True, True, False)),
    ("epic", (False, False, False)),
])
def test_algorithms_own_explicit_selector_requirements(name, expected):
    settings = registry.get_algorithm(name).settings
    assert isinstance(settings, PICSetting)
    assert (settings.needs_fresh_k, settings.needs_old_k,
            settings.needs_query_q) == expected
    assert settings.check_layers == (() if name == "epic" else (1,))


@pytest.mark.parametrize("name", ["naive", "hypic", "redknot", "a3", "cacheblend", "epic"])
def test_algorithm_settings_reject_wrong_correction_kind(name):
    settings = type(registry.get_algorithm(name).settings)
    with pytest.raises(ValueError, match="correction_kind"):
        settings(correction_kind="invalid")


@pytest.mark.parametrize("field", [
    "position_correction", "recompute_positions",
    "keep_published_kv", "cross_segment_attention", "needs_fresh_k", "needs_old_k",
    "needs_query_q", "needs_transition_state", "needs_conv_tails", "needs_prefix_correction",
])
def test_execution_settings_reject_non_boolean_flags(field):
    with pytest.raises(ValueError, match="boolean"):
        PICSetting(**{field: 1})


@pytest.mark.parametrize("name", ["naive", "hypic", "redknot", "a3", "cacheblend", "epic"])
def test_algorithms_reject_settings_from_another_algorithm(name):
    other = "redknot" if name == "hypic" else "hypic"
    settings = registry.get_algorithm(other).settings
    with pytest.raises(TypeError, match="requires"):
        registry.get_algorithm(name, settings)
