# Usage examples

Run these commands from the Nebula repository root.
The four entry points are [offline](offline.py), [online](online.py), [single-node distributed](launch_single_node.sh) and [multi-node distributed](launch_multi_node.sh).
They use synthetic documents.

## Prerequisites

Install the paired runtime from this repository root, following the [root README](../README.md#installation) for system prerequisites:

```bash
python3 tools/install.py
source .venv/bin/activate-nebula
```

This builds the pinned SGLang and Dynamo forks and installs Nebula with the locked runtime dependencies, plus pinned `etcd` and `nats-server` binaries in `.venv/bin`.
Activation supplies the CUDA/NIXL library and plugin paths.
Model weights, their Transformers tokenizer, and sufficient free GPU memory are required.
Distributed launchers automatically manage etcd and NATS by default; see the [Dynamo guide](../docs/integrations/dynamo.md#build-and-launch).
They enable Breakable prefill graphs with token buckets up to 4,096; use `--cuda-graph-max-bs-prefill` to adjust this limit.

## 1. Single-node offline

`offline.py` starts one `sglang.Engine`, warms each document as an independent `<pic>...</pic>` prompt, generates one combined answer from the chat-templated full prompt, and shuts down the engine.
`--tp-size` controls tensor parallelism within this instance.

```bash
QWEN=/path/to/Qwen3.5-35B-A3B
DEEPSEEK=/path/to/DeepSeek-V2-Lite-Chat

CUDA_VISIBLE_DEVICES=0,1 python examples/offline.py \
  --model-path "$QWEN" --tp-size 2 --algorithm hypic

CUDA_VISIBLE_DEVICES=0 python examples/offline.py \
  --model-path "$DEEPSEEK" --algorithm cacheblend \
  --checkpoint-layers 1 --recompute-ratio 0.15
# Use --algorithm a3 with the same arguments. EPIC uses a per-chunk prefix budget.

CUDA_VISIBLE_DEVICES=0 python examples/offline.py \
  --model-path "$DEEPSEEK" --algorithm redknot
# Optional: --redknot-head-config /path/to/calibrated-heads.json
```

| Algorithm | Engine configuration | Supported models |
| --- | --- | --- |
| Naive | `pic_algorithm=naive` | Qwen3.5 MoE, Ring Linear, KimiLinear, DeepSeek-V2, Mistral, Qwen3 MoE |
| HYPIC | `pic_algorithm=hypic` (positional correction and 8-token seam) | Qwen3.5 MoE, Ring Linear, KimiLinear |
| CacheBlend | `pic_algorithm=cacheblend` | DeepSeek-V2, Mistral, Qwen3 MoE |
| A³ | `pic_algorithm=a3` | DeepSeek-V2, Mistral, Qwen3 MoE |
| EPIC | `pic_algorithm=epic` | DeepSeek-V2, Mistral, Qwen3 MoE |
| RedKnot | `pic_algorithm=redknot`, `disable_radix_cache=True` | DeepSeek-V2 |

All six use PIC, page size 1 and disabled chunked prefill.
HYPIC, EPIC, A³ and CacheBlend accept either `--recompute-ratio` or `--recompute-tokens`.
Checkpoint algorithms use a zero-based `--checkpoint-layers`.
They are mutually exclusive with RedKnot.
Without a head JSON, RedKnot uses heuristic classification, not measured calibration; [the profiling tool](../tools/redknot/profile_heads.py) can generate a config from calibration data.
RedKnot currently requires pure PIC: radix-prefix reuse can produce incompatible local-head cache row counts, so its recipe disables the radix cache.
RedKnot re-forwards hit-token rows and can report `cached_tokens=0` while reusing cached local-head outputs.

`--doc-repeat`, `--max-new-tokens`, `--context-length` and `--mem-fraction-static` control example size and memory.
Both Python examples apply the tokenizer's chat template with `enable_thinking=False`, keeping `<pic>...</pic>` around reusable documents.
Unmarked text is global and can reuse the native prefix cache, but cannot enter the independent PIC cache.
For a Ring template that ignores this option, append `--chat-template-suffix $'\n</think>\n\n'`.

## 2. Single-node online

Start one server in a terminal, using the same model as the client:

```bash
CUDA_VISIBLE_DEVICES=0,1 python -m sglang.launch_server \
  --model-path "$QWEN" --served-model-name nebula --tp 2 \
  --host 127.0.0.1 --port 30000 --trust-remote-code \
  --pic-algorithm hypic \
  --page-size 1 --chunked-prefill-size -1 --mem-fraction-static 0.8 \
  --cuda-graph-backend-prefill disabled --enable-cache-report
```

Wait for `curl --fail http://127.0.0.1:30000/health` to succeed, then run:

```bash
python examples/online.py --model-path "$QWEN" --algorithm hypic \
  --base-url http://127.0.0.1:30000 --served-model-name nebula
```

The client warms each tagged document independently, without a chat template, before its combined request.
It sends the combined templated text to `/v1/completions` so the server can split PIC segments.
Client `--algorithm` labels the expected server configuration; it does not change a running server.
For DeepSeek, use its model path and TP size, then select the server algorithm directly:

- CacheBlend/A³: `--pic-algorithm cacheblend` or `a3`.
  Both default to check layer 1, 15% recomputation and no dummy prefix.
- EPIC: `--pic-algorithm epic`, defaulting to LegoLink-16.
  Add `--pic-recompute-tokens 0 --pic-dummy-tokens 4` for LegoLink-0.
- RedKnot: `--pic-algorithm redknot --disable-radix-cache`, optionally `--pic-redknot-head-config /path/to/calibrated-heads.json`.

Stop this foreground server with Ctrl-C after requests complete.

## 3. Single-node distributed

The wrapper starts a frontend, two TP1 prefill workers on GPUs 0 and 1, and one TP1 decode worker on GPU 2.
Activate `.venv/bin/activate-nebula` first to supply `NIXL_PLUGIN_DIR` and `LD_LIBRARY_PATH`.
With both discovery URLs unset, the wrapper starts local etcd and NATS with JetStream:

```bash
export MODEL=/path/to/Qwen3.5-35B-A3B SERVED=nebula
unset ETCD_ENDPOINTS NATS_SERVER
export NAMESPACE=nebula-example LOGDIR=/tmp/nebula-example
bash examples/launch_single_node.sh --context-length 16384 --trust-remote-code
```

`N_PREFILL`, `DECODE_GPU`, `HTTP_PORT` (default 8000), `PY`, `MEM_FRACTION` and `PIC_ALGORITHM` can override the defaults.
The wrapper requires TP1.
Its fixed local status/bootstrap ports and discovery ports 2379, 2380 and 4222 must be free; use a distinct log directory for each tracked deployment.
The launcher waits for discovery readiness; inspect `$LOGDIR/*.log` for successful worker startup and wait for `curl --fail http://127.0.0.1:8000/v1/models` to list `nebula`.
Automatically selected URLs are saved in `$LOGDIR/.nebula-pids/services.env`.
To reuse existing services, export both `ETCD_ENDPOINTS` and `NATS_SERVER` before launch; setting only one is rejected.

```bash
python examples/online.py --model-path "$MODEL" --algorithm hypic \
  --base-url http://127.0.0.1:8000 --served-model-name nebula --distributed

# After requests complete, stop this deployment and its automatically started services.
LOGDIR=/tmp/nebula-example bash examples/launch_single_node.sh down
```

`--distributed` leaves document prefill to Dynamo scatter, with no separate client warmup.
The frontend constructs segment metadata from the text.
The `down` command verifies boot identity and process start times before sending SIGKILL to recorded groups; it is not graceful draining.
Keep the PID directory until cleanup succeeds, including after a partial launch.
It removes only its own discovery-service state and leaves logs in `LOGDIR`; external etcd and NATS services are left running.
Full logs stay on the deployment host.

## 4. Multi-node distributed

`launch_multi_node.sh` runs one role in the foreground.
On every host activate the same runtime and use the same `NAMESPACE` and `SERVED`.
The frontend starts shared etcd and NATS with JetStream when both discovery URLs are unset; workers require both URLs pointing to these services.
Set `MODEL` to that host's copy of the same weights.
Worker addresses and NIXL transfers must be reachable across hosts; retain the network-interface configuration required by your runtime.
On multi-interface hosts, set `SGLANG_HOST_IP` and `DYN_SYSTEM_HOST` to that host's reachable IP.

```bash
# Frontend host:
export DISCOVERY_HOST=frontend-host LOGDIR=/tmp/nebula-frontend
export NAMESPACE=nebula-example SERVED=nebula
unset ETCD_ENDPOINTS NATS_SERVER
bash examples/launch_multi_node.sh frontend

# Each worker host:
export ETCD_ENDPOINTS=http://frontend-host:2379
export NATS_SERVER=nats://frontend-host:4222
export NAMESPACE=nebula-example SERVED=nebula
export MODEL=/path/to/Qwen3.5-35B-A3B

# Each prefill host:
CUDA_VISIBLE_DEVICES=0 DYN_SYSTEM_PORT=8081 BOOTSTRAP_PORT=8998 \
  bash examples/launch_multi_node.sh prefill --context-length 16384 --trust-remote-code

# Decode host, with the same model and shared variables:
CUDA_VISIBLE_DEVICES=0 DYN_SYSTEM_PORT=8082 BOOTSTRAP_PORT=8999 \
  bash examples/launch_multi_node.sh decode --context-length 16384 --trust-remote-code
```

`DISCOVERY_HOST` must resolve to a reachable address on the frontend host; it defaults to `DYN_SYSTEM_HOST`, or `127.0.0.1` when neither is set.
Allow workers to reach ports 2379 and 4222; etcd also uses local peer port 2380.
Discovery URLs are saved in `$LOGDIR/.nebula-pids/services.env`, and service logs remain in `LOGDIR`.
To reuse existing services, export both URLs on the frontend as well; setting only one is rejected.
Use distinct `DYN_SYSTEM_PORT` and `BOOTSTRAP_PORT` values for workers sharing a host.
`TP` controls each worker's tensor parallelism; select that many GPUs in `CUDA_VISIBLE_DEVICES`.
Native extra arguments after the role are forwarded to that process.
The default router is `pic_dynamic_sched`; `ROUTER_MODE` selects another supported policy.
These distributed launch examples use HYPIC; they do not establish a distributed accuracy result for every algorithm in the table.

After worker startup and model registration, run the online command above with `--base-url http://frontend-host:8000 --distributed`.
Stop workers first, then the frontend with Ctrl-C after requests finish.
Frontend exit stops its automatically started services and removes their state while preserving logs; external services are left running.
No launcher performs SSH or stops processes on other hosts.

See [validation coverage and limitations](../docs/validation.md#coverage-and-limitations).
