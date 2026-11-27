# Nebula tests

Nebula-owned Python checks live here; generic upstream tests stay in their SGLang or Dynamo fork.
Rust core tests stay with `crates/nebula-core`.
The [usage examples](../examples/README.md) demonstrate inference and deployment.

| Directory | Purpose | Dependencies |
| --- | --- | --- |
| `unit/` | Algorithm selection, composition policy, segmentation, package resources, installer and example contracts | Python, pytest, Torch; Git for installer checks; no SGLang service or GPU |
| `integrations/sglang/` | Execution dispatch, request, scheduler, cache, transport and model-adapter contracts | Matching patched SGLang/Nebula runtime; some CUDA cases run when a GPU is available; no model weights or service |
| `integrations/dynamo/` | Dynamo–SGLang worker admission, shared completion, control messages, cache partition and launcher contracts | Matching patched Dynamo, SGLang and Nebula; no model weights or service |
| `kernels/` | Real attention/state-copy kernels and host/device pool round trips | CUDA runtime and a free GPU; no model weights |
| `e2e/` | Opt-in real-model regressions and baseline/PIC serving smoke | Model weights and free GPUs, or running model-serving endpoints; explicit opt-in |

Run from the Nebula repository root with the paired runtime from [`requirements/versions.json`](../requirements/versions.json).
The [installation guide](../README.md#installation) lists system prerequisites.
Install and activate the runtime, then add the test runner:

```bash
python3 tools/install.py
source .venv/bin/activate-nebula
python -m pip install pytest pytest-asyncio
python -m pytest -q

# Engine-independent subset, also usable on a CPU host with Torch installed.
python -m pytest -q tests/unit

# Dynamo adapter checks, including cache-partition control.
python -m pytest -q tests/integrations/dynamo

# Rust policy, directory and feedback checks; not collected by pytest.
cargo test -p nebula-core
```

`pyproject.toml` selects unit, SGLang and Dynamo integration tests by default, excluding `tests/kernels` and `tests/e2e` before collection.
Some integration cases run CUDA attention, prefix-restoration and stream-ordering checks when a GPU is available and otherwise skip.
CPU integration cases can still import CUDA/NIXL dependencies: CPU mock tensors do not make the import chain engine-independent.
Neither fork's upstream CI discovery includes this separate repository.
There is currently no cross-repository CI job in Nebula; invoke these suites explicitly in the matching environment.

Test ownership follows the behavior under test, not its original repository:

- Shared PIC mathematics and cache semantics: `unit/` and Rust core module tests.
  Rust segmentation/hash, fan-out wire metadata and capacity-share configuration tests also live in `crates/nebula-core`; PIC preprocessing integration tests live in `crates/nebula-dynamo`.
- Nebula engine/runtime integration: `integrations/sglang/` and `integrations/dynamo/`; `test_worker.py` covers reservation deduplication, cancellation isolation, completion and transport, `test_cache_partition.py` covers partition control, and `test_launcher.py` covers process cleanup and automatic/external discovery-service lifecycle.
- Native prefill, decode and cancellation behavior: Dynamo's `components/src/dynamo/sglang/tests/`; generic engine behavior remains in SGLang's native tests.
  Keep these tests upstream-owned instead of copying them.
- Host-dependent Rust dispatch/lifecycle integration: `crates/nebula-dynamo/` tests, built with the matching Dynamo fork and the Cargo patches documented in [the Dynamo guide](../docs/integrations/dynamo.md).
  Run `cargo test` with this crate's manifest and export `DYNAMO_CHECKOUT` to that fork's absolute path; the PIC preprocessing test reuses its small tokenizer fixture without model weights.
  Native prefill handoff, token validation and ordinary-tokenizer regressions stay in Dynamo; independent policy tests stay in `nebula-core`.

For changes at the Dynamo worker boundary, run the Nebula Dynamo suite above and these native regressions from the matching Dynamo checkout:

```bash
python -m pytest -q \
  components/src/dynamo/sglang/tests/test_sglang_prefill_handler.py \
  components/src/dynamo/sglang/tests/test_sglang_decode_cancellation.py
```

Run kernel files in separate processes.
The native NVLink allocator cannot construct independent Mamba pools from both round-trip files in one process.

```bash
CUDA_VISIBLE_DEVICES=0 bash -e -c '
  for test in tests/kernels/test_*.py; do
    python -m pytest -q "$test"
  done
'
```

The serving smoke retains its original constructed-case assertions: equal output and PIC latency below 60% of baseline latency.
It does not replace the paper matrix.
Start appropriately configured servers, then opt in:

```bash
PIC_RUN_SMOKE=1 \
PIC_BASELINE_URL=http://localhost:30000 \
PIC_PIC_URL=http://localhost:30001 \
python -m pytest -q tests/e2e
```

Representative checks are organized by behavior:

- `unit/test_install.py`: frozen source checkouts, preservation of local changes, dry-run commands, native-library path selection, pinned discovery-service binaries and failure propagation without building the runtime.
- `unit/test_usage_examples.py`: prompt boundaries, independent tagged-document warmup, algorithm flags and standalone/distributed client payloads.
- `unit/test_redknot.py`: head profiling/classification and sparse-FFN selection.
- `kernels/test_redknot_attention.py`: FlashInfer attention against an eager reference, including local-window/sink overlap.
- `e2e/test_redknot.py`: dense/global equivalence and PIC/local-head smoke.
- `e2e/test_cacheblend_concurrency.py`: serial/concurrent output parity for CacheBlend and A³ under SGLang's deterministic inference mode, including asynchronous requests and an explicit three-request batch.
- `e2e/test_unicache.py`: prefix reuse and output parity against full recompute.

These real-model tests launch their own engines.
Run them separately on free GPUs; their opt-ins are independent of `PIC_RUN_SMOKE`:

```bash
PIC_RUN_REDKNOT=1 PIC_MODEL=/path/to/DeepSeek-V2-Lite-Chat \
  python -m pytest -q tests/e2e/test_redknot.py
PIC_RUN_CACHEBLEND=1 PIC_MODEL=/path/to/DeepSeek-V2-Lite-Chat \
  python -m pytest -q tests/e2e/test_cacheblend_concurrency.py
PIC_RUN_UNICACHE=1 PIC_MODEL=/path/to/Qwen3.5-35B-A3B PIC_TP=2 \
  python -m pytest -q tests/e2e/test_unicache.py
```

See [validation scope](../docs/validation.md) for the coverage and limitations of these tests.
