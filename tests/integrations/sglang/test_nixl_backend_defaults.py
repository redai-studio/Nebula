"""CPU configuration checks; SGLANG_SOURCE_ROOT may specify the native repo."""
import ast
import importlib.util
import json
import os
import uuid
from pathlib import Path
from types import SimpleNamespace as NS

import pytest


ROOT = Path(__file__).resolve().parents[3]


def _construct(params, *, mode="prefill", backend="UCX", pic=True, adapter=True):
    if os.environ.get("SGLANG_SOURCE_ROOT"):
        native = Path(os.environ["SGLANG_SOURCE_ROOT"]) / "python/sglang"
    else:
        spec = importlib.util.find_spec("sglang")
        if spec is None:
            pytest.skip("Install SGLang or set SGLANG_SOURCE_ROOT")
        native = Path(spec.origin).parent
    path = native / "srt/disaggregation/nixl/conn.py"
    tree = ast.parse(path.read_text())
    cls = next(n for n in tree.body if getattr(n, "name", None) == "NixlKVManager")
    init = next(n for n in cls.body if getattr(n, "name", None) == "__init__")
    nodes, started = [], False
    for node in init.body:
        if isinstance(node, ast.Assign) and any(isinstance(t, ast.Name) and t.id == "backend" for t in node.targets):
            started = True
        if started and isinstance(node, ast.FunctionDef) and node.name == "create_backend":
            break
        if started:
            nodes.append(node)
    instance = NS(server_args=NS(pic_enable=False, pic_algorithm="hypic" if pic else None))
    if adapter:
        plugin = ROOT / "python/nebula/integrations/sglang"
        args_tree = ast.parse((plugin / "server_args.py").read_text())
        enabled = next(n for n in args_tree.body if getattr(n, "name", None) == "is_pic_enabled")
        manager_tree = ast.parse((plugin / "transfer/nixl.py").read_text())
        manager = next(n for n in manager_tree.body if getattr(n, "name", None) == "NebulaNixlKVManager")
        default = next(n for n in manager.body if getattr(n, "name", None) == "backend_params_defaults")
        namespace = {}
        exec(compile(ast.Module(body=[enabled, default], type_ignores=[]), str(plugin), "exec"), namespace)
        owner = type("Adapter", (), {"backend_params_defaults": namespace["backend_params_defaults"]})()
        owner.server_args = instance.server_args
        instance = owner
    namespace = dict(envs=NS(SGLANG_DISAGGREGATION_NIXL_BACKEND=NS(get=lambda: backend),
                            SGLANG_DISAGGREGATION_NIXL_BACKEND_PARAMS=NS(get=lambda: json.dumps(params))),
                     DisaggregationMode=NS(PREFILL="prefill"), disaggregation_mode=mode,
                     json=json, uuid=uuid, self=instance, nixl_agent_config=lambda **kw: NS(**kw),
                     nixl_thread_sync_t=NS(NIXL_THREAD_SYNC_STRICT="STRICT"),
                     nixl_agent=lambda name, config: NS(config=config))
    exec(compile(ast.Module(body=nodes, type_ignores=[]), str(path), "exec"), namespace)
    return namespace["backend_params"], vars(instance.agent.config)


@pytest.mark.parametrize("options,params,expected", [
    ({}, {}, {"split_batch_size": "1", "num_threads": "8"}),
    ({}, {"split_batch_size": "1024", "num_threads": "2", "custom": "keep"},
     {"split_batch_size": "1024", "num_threads": "2", "custom": "keep"}),
    ({"pic": False}, {}, {"num_threads": "8"}),
    ({"adapter": False}, {}, {"num_threads": "8"}),
    ({"backend": "OBJ"}, {}, {"num_threads": "8"}),
    ({"backend": "UCCL"}, {}, {"num_cpus": "8"}),
    ({"mode": "decode"}, {}, {"split_batch_size": "1"}),
])
def test_backend_defaults_preserve_explicit_parameters_and_native_config(options, params, expected):
    actual, config = _construct(params, **options)
    assert actual == expected
    assert config == {"backends": [], "num_threads": 0 if options.get("mode") == "decode" else 8,
                      "sync_mode": "STRICT"}


@pytest.mark.parametrize("params", [{"split_batch_size": 1}, [], None])
def test_backend_defaults_preserve_original_parameter_validation(params):
    with pytest.raises(ValueError, match="string keys and string values"):
        _construct(params)
