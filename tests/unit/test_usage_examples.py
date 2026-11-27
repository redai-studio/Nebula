"""CPU checks for prompt boundaries and example request/configuration contracts."""
import importlib
from pathlib import Path

import pytest


@pytest.fixture
def examples(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).parents[2] / "examples"))
    return tuple(importlib.import_module(name) for name in ("offline", "online"))


class Tokenizer:
    def apply_chat_template(self, messages, **kwargs):
        assert kwargs == dict(tokenize=False, add_generation_prompt=True, enable_thinking=False)
        return "SYSTEM:" + messages[0]["content"] + " USER:" + messages[1]["content"] + " ASSISTANT:"


def test_immutable_segments_are_warmed_independently_with_identical_boundaries(examples):
    offline, _ = examples
    prompt, warmups = offline.build_prompts(Tokenizer(), 2, "END")
    assert prompt.count("<pic>") == prompt.count("</pic>") == 3
    assert warmups == [f"<pic>{document * 2}</pic>" for document in offline.DOCUMENTS]
    assert all(warmup in prompt for warmup in warmups)
    assert offline.QUERY in prompt and f"<pic>{offline.SYSTEM}</pic>" not in prompt
    assert prompt.endswith("ASSISTANT:END")


@pytest.mark.parametrize("algorithm", ["naive", "hypic", "cacheblend", "a3", "epic", "redknot"])
def test_algorithm_maps_directly_to_engine_identity(examples, algorithm):
    offline, _ = examples
    args = offline.parse_args(["--model-path", "/models/test", "--algorithm", algorithm])
    config = offline.engine_kwargs(args)
    assert config["pic_algorithm"] == algorithm
    assert "pic_enable" not in config and config["page_size"] == 1
    assert config["chunked_prefill_size"] == -1
    assert "pic_dummy_tokens" not in config and "pic_dummy_content" not in config
    assert "pic_mode" not in config and "pic_checkpoint_algo" not in config
    assert "pic_checkpoint_layers" not in config
    assert "pic_recompute_ratio" not in config
    assert "pic_recompute_tokens" not in config
    if algorithm == "redknot":
        assert config["disable_radix_cache"]


def test_legolink_zero_is_explicit_parameters_in_example(examples):
    offline, _ = examples
    args = offline.parse_args(["--model-path", "dummy", "--algorithm", "epic",
                               "--recompute-tokens", "0", "--dummy-tokens", "4"])
    config = offline.engine_kwargs(args)
    assert config["pic_recompute_tokens"] == 0 and config["pic_dummy_tokens"] == 4


def test_ratio_is_forwarded_and_conflicts_with_a_token_count(examples):
    offline = examples[0]
    ratio_args = ["--model-path", "dummy", "--algorithm", "hypic", "--recompute-ratio", "0.25"]
    assert offline.engine_kwargs(offline.parse_args(ratio_args))["pic_recompute_ratio"] == 0.25
    with pytest.raises(SystemExit):
        offline.parse_args(ratio_args + ["--recompute-tokens", "0"])


def test_removed_preset_is_rejected_by_example(examples):
    with pytest.raises(SystemExit):
        examples[0].parse_args(["--model-path", "dummy", "--pic-mode", "transition"])


def test_distributed_sends_only_combined_text_to_frontend(examples):
    _, online = examples
    payloads = list(online.request_payloads("model", "combined", ["warm1", "warm2"], 32, True))
    assert payloads == [{"model": "model", "prompt": "combined", "max_tokens": 32,
                         "temperature": 0, "stream": False}]


def test_standalone_warms_all_documents_before_combining(examples):
    _, online = examples
    payloads = list(online.request_payloads("model", "combined", ["warm1", "warm2"], 32, False))
    assert [p["prompt"] for p in payloads] == ["warm1", "warm2", "combined"]
    assert [p["max_tokens"] for p in payloads] == [1, 1, 32]
    assert all(p["ignore_eos"] for p in payloads[:-1])


def test_invalid_repeat_rejected_before_loading_model(examples):
    offline, _ = examples
    with pytest.raises(SystemExit):
        offline.parse_args(["--model-path", "/models/test", "--doc-repeat", "0"])
