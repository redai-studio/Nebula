"""Exercise installed entry-point discovery with the real Python binding."""
import pytest

from dynamo.common.configuration.groups.router_args import (
    build_router_config,
    parse_worker_router_config,
    router_mode_factories,
)
from dynamo.llm import RouterMode
from nebula.integrations.dynamo.configuration import router_modes


@pytest.mark.parametrize("mode", router_modes())
def test_pic_routing_advertisement_retains_mode_and_tuning(mode):
    assert mode in router_mode_factories()
    with pytest.warns(FutureWarning, match="--router-policy-config"):
        config, remainder = parse_worker_router_config(
            [
                "--router-mode", mode, "--no-router-kv-events",
                "--router-kv-overlap-score-credit", "2.5",
                "--tensor-parallel-size", "2",
            ]
        )
    assert remainder == ["--tensor-parallel-size", "2"]
    assert config.use_kv_events is False
    advertisement = build_router_config(config)
    assert advertisement.router_mode == RouterMode.RoundRobin
    assert advertisement.routing_extension == mode
    assert advertisement.kv_router_config.overlap_score_credit == 2.5


def test_native_modes_do_not_enable_extension():
    config, _ = parse_worker_router_config(["--router-mode", "round-robin"])
    assert build_router_config(config).routing_extension is None


@pytest.mark.parametrize("name", ["round-robin", "custom-route"])
def test_router_extension_rejects_duplicate_names(monkeypatch, name):
    from types import SimpleNamespace
    from dynamo.common.configuration.groups import router_args

    entry = SimpleNamespace(name="test", load=lambda: lambda: {name: object()})
    monkeypatch.setattr(router_args, "entry_points", lambda **kw: [entry, entry])
    router_args.router_mode_factories.cache_clear()
    try:
        with pytest.raises(ValueError, match="duplicate router mode"):
            router_args.router_mode_factories()
    finally:
        router_args.router_mode_factories.cache_clear()
