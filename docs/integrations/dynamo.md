---
# SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
title: Nebula developer guide
---

Nebula distributes position-independent cached prompt segments across SGLang prefill workers.
The Dynamo frontend assigns context segments, dispatches scatter work, and pins the full-prompt combine request to a prefill home before the normal prefill/decode handoff.
Spans marked `<pic>...</pic>` are local; unmarked spans are global and stay at the combine home.
There is no separate router process.

## Compatibility

The Dynamo fork is based on official Dynamo **v1.6.0**, commit `701da25292ecca8f64d770cc0b17d389200019a1`, and integrates the existing Nebula implementation with companion SGLang **v0.5.22**.
Native Dynamo routing, backend features, and dependency settings are retained.
Nebula extends the router and worker paths.
Use the paired fork revisions in [versions.json](../../requirements/versions.json).
Measured coverage and limitations are listed in [validation](../validation.md).

## Code map

`lib/` and `components/` paths below belong to the Dynamo fork; `crates/` and `python/nebula/` paths belong to Nebula.

| Module | Responsibility |
| --- | --- |
| `lib/llm/src/preprocessor/extension.rs` | Text-encoding result and metadata merge; native preprocessing keeps timing and token-budget checks. |
| `crates/nebula-dynamo/src/tokenization.rs` | Encodes PIC segments with the native tokenizer and supplies ranges, hashes and cacheability metadata. |
| `lib/llm/src/entrypoint/input/common.rs` | Attaches the registered routing operator before native prefill. |
| `crates/nebula-dynamo/src/` | Scatter admission/combine, permits, completion reconciliation, cache controller, residency discovery/events, and endpoint installation. |
| `lib/llm/src/kv_router/extension.rs` | Single frontend extension contract for text encoding, operator construction, per-router/binding state, namespace endpoints, and prefill response observation. |
| `crates/nebula-core/src/` | Assignment policies, token reservations, residency directory, dynamic cache policy/configuration, segmentation/hash, and PIC protocol/fan-out construction. |
| `lib/llm/src/kv_router/prefill_router/` | Pinned prefill/bootstrap/decode handoff and plugin lifecycle. |
| `python/nebula/integrations/dynamo/worker.py` | Worker state, peer endpoints, completion acknowledgements, residency events, and engine callbacks. |
| `components/src/dynamo/sglang/request_handlers/llm/prefill_handler.py` | Native request preparation and invocation of the Nebula prefill mixin. |
| Nebula `python/nebula/` | Segment cache, scheduler integration, combine, and NIXL transfer. |

The reusable `nebula_core` crate owns directory and policy types without depending on the LLM pipeline.
`nebula-dynamo` imports these types directly and uses the native `dynamo-llm`, `dynamo-kv-router` and `dynamo-runtime` APIs.
The Python binding registers this adapter before constructing routers.
The native LLM and KV-router crates do not depend on Nebula; it retains pipeline and prefill lifecycle ownership and calls the registered extension.
Chat and completion pipelines share the routing logic while each creates its own connection edges.
The worker plugin uses the existing handler context and engine.
Its `extension_tasks(runtime)` hook supplies endpoint-serving coroutines; Nebula selects the endpoints for each worker role, while native `asyncio.gather` retains startup failure, cancellation and graceful-shutdown ownership.

The native Python `EventPublisher(endpoint, topic)` transports bytes without PIC schema knowledge.
Nebula publishes on `pic-residency` and consumes those events through Dynamo's Rust event subscriber.

Router state belongs to its native prefill router; binding state is published atomically with each native binding.
Completion lookup therefore sees the same model/namespace/generation and active cache controller as routing.
The response observer follows the native prefill task, including cancellation and drop, so a cancelled combine still reconciles work before releasing reservations.
A PIC mode without a registered extension fails explicitly.
Rust embedding applications must call `nebula_dynamo::register()` before constructing frontends; it installs the extension that provides routing and text tokenization.

The two directory-limit fields retained on native model cards preserve their wire format and validation.
Only Nebula applies these limits; an adapter test checks that native wire defaults match the independent directory defaults.

The adapter has its own Cargo workspace so core-only development does not resolve or compile the engine dependencies.
Build the adapter against the pinned thin fork; it is not an ABI plugin for an arbitrary prebuilt Dynamo wheel.

## Routing and completion

Select a policy with `python -m dynamo.frontend --router-mode`: `pic_scatter_rr`, `pic_scatter_lpt`, `pic_transfer_rr`, `pic_transfer_lpt`, `pic_scatter_locality`, `pic_transfer_locality`, or `pic_dynamic_sched`.
Requests without local spans pass through.

The preprocessor tokenizes the prompt segments and assigns stable token hashes.
The residency directory records which prefill workers hold each segment and its memory tier.
A scatter policy distributes missing segments; a transfer policy computes missing segments at the combine home.
Locality policies prefer a home holding more of the request's cached tokens.
All global spans remain part of the full prompt sent to the home and are never independently scattered or PIC-cached.

Scatter subrequests use the existing prefill `generate` endpoint with `pic_scatter_single_seg`, `pic_scatter_meta`, and reservation `pic_load_meta`.
Their first `pic_scatter_admitted` response acknowledges scheduler admission, not computation completion.
Scatter does not start a prefill/decode bootstrap.
The combine carries the original prompt, segment boundaries, `pic_combine`, and `routing.prefill_worker_id`.
Its per-home permit is released when prefill completes, independently of decode; `PIC_MAX_COMBINE_INFLIGHT` defaults to 8 per home.
Failed or cancelled prefill retains the permit until `work_close` confirms completion, a no-work fence, or worker disappearance.

Version-1 `compute_done` closes reservations using model, namespace, router connection, generation, reservation, and worker identities.
The frontend returns an application acknowledgement and its contiguous closed frontier.
Uncertain delivery or cancelled combine handoff triggers `work_close` reconciliation.
Only a matching completion, an authoritative no-work fence, or raw worker disappearance releases the reservation.
Repeated admission shares one engine submission and one combine consumption task.

Namespace-qualified `backend.pic_scatter_handle_<namespace>` endpoints carry scatter handles, `work_close`, and `cache_partition`; the frontend serves its completion receiver at that same leaf in its own component.
The prefill `pic_resident_segments` endpoint provides a physical residency snapshot on subscription/reconnection.
`pic-residency` events carry subsequent store/remove updates.
Potentially delivered DMA handles remain pending until the engine finishes them; a lost RPC acknowledgement cannot establish that DMA never began.

`PIC_DIRECTORY_MODE` selects `events`, `optimistic`, or `hybrid` (default).
Hybrid predictions use `PIC_OPTIMISTIC_TTL_MS` (default 5000 ms; 0 disables expiry).
Optimistic-only pruning retains Nebula's size and recency semantics inside its own policy.
Native Dynamo v1.6 TTL pruning remains unchanged.
Directory policy does not change reservation closure.

## Cache allocation feedback

`PIC_EVICT_POLICY` defaults to `dynamic-cache`, enabling soft PC/PIC capacity shares.
The router attaches segment identities and a PIC residency snapshot to the combine; its successful `compute_done` returns the actual usable radix-prefix length from that home.
Prefix identities include the home, LoRA and multimodal context.
Remote Full KV residency is not a usable local prefix, especially when a Mamba checkpoint is absent.
Native KV event publishing is not needed by this feedback.

Only an applied reservation completion samples the policy.
Direct completion and `work_close` reconciliation share that rule, so duplicate, stale and failed completions do not supply extra samples.
Invalid cache feedback does not block reservation release.
PC history learns actual prefix hits and, in event-enabled directory modes, successful Mamba checkpoint insertion facts from the companion plugin.
`pc_checkpoint_store` seeds only PC history, never a PIC directory holder or a policy sample.
Delivery remains asynchronous and best-effort; dense checkpoints still learn from hits.
PIC history uses the existing cluster residency directory and its configured optimistic behavior.

For each nonempty ghost window, the policy uses nonoverlapping token counts: `p = clamp(p + 0.01 (G_pc - G_pic) / (G_pc + G_pic), 0, 1)`.
Empty ghost windows leave the share unchanged; a configured fixed share overrides adaptation.

`PIC_DYNAMIC_CACHE_INITIAL_P` sets the initial PC share (default 0.5), `PIC_DYNAMIC_CACHE_UPDATE_REQUESTS` sets the successful-sample window (default 16), and `PIC_DYNAMIC_CACHE_FIXED_P` fixes the share when explicitly configured.
All shares must be finite and in [0, 1].
Only changed shares trigger an update broadcast; discovery changes and failed acknowledgements still resend the latest share.
Workers apply it asynchronously to subsequent eviction without immediately moving data.
The worker's retained-cache hard quota and PC/PIC LRU/LFU policies are configured separately in the companion SGLang plugin.

## Build and launch

Run the unified installer from the Nebula repository root after installing the [system prerequisites](../../README.md#installation):

```bash
python3 tools/install.py
source .venv/bin/activate-nebula
```

[versions.json](../../requirements/versions.json) supplies source URLs, exact fork commits, Python 3.12, CUDA 13.0.3 and Rust 1.96.1.
[requirements/runtime.txt](../../requirements/runtime.txt) locks runtime and native-build dependencies for Ubuntu 24.04 x86_64, including the CUDA 13 NIXL and CuPy packages.
The installer builds SGLang, Dynamo's Rust Python binding and Python components, and Nebula in `.venv`, with source checkouts in `.venv/src`, and installs pinned `etcd` and `nats-server` binaries in `.venv/bin`.
It patches the binding's Cargo workspace to the matching Nebula and Dynamo crates, installs the resulting release wheel, then checks dependency consistency, imports, entry points and native library loading.
`source .venv/bin/activate-nebula` supplies `LD_LIBRARY_PATH` and `NIXL_PLUGIN_DIR` for subsequent frontend and worker processes.
The matching binding exposes `EventPublisher(endpoint, topic)` and `RouterConfig.routing_extension`.
Nebula registers the existing seven `pic_*` CLI names through the `dynamo.router_modes` Python entry-point group.
Each builder advertises native RoundRobin transport plus an opaque `routing_extension` name and KV tuning.
Dynamo passes the name to the registered Rust adapter; the adapter validates it (including LoRA restrictions) before the initial-worker wait and supplies the routing operator.
Unknown or unavailable extensions fail explicitly.
Native modes leave the field absent.
A worker's explicit router configuration still replaces the frontend configuration, including the extension selection.

Frontend and workers use the same paired revisions.
Python callers select PIC routing through the CLI configuration builder or `nebula.integrations.dynamo.configuration.router_modes()`.

For binding development after installation, rebuild the matching source with the same Cargo patches.
Set `NEBULA_CHECKOUT` to the absolute Nebula repository path and `DYNAMO_CHECKOUT` to `$NEBULA_CHECKOUT/.venv/src/dynamo`.
Use the activated environment and Rust version from `requirements/versions.json`:

```bash
cd "$DYNAMO_CHECKOUT/lib/bindings/python"
RUSTUP_TOOLCHAIN=1.96.1 maturin develop --uv --release --locked \
  --config "patch.crates-io.nebula-core.path=\"$NEBULA_CHECKOUT/crates/nebula-core\"" \
  --config "patch.crates-io.nebula-dynamo.path=\"$NEBULA_CHECKOUT/crates/nebula-dynamo\"" \
  --config "patch.crates-io.dynamo-llm.path=\"$DYNAMO_CHECKOUT/lib/llm\"" \
  --config "patch.crates-io.dynamo-kv-router.path=\"$DYNAMO_CHECKOUT/lib/kv-router\"" \
  --config "patch.crates-io.dynamo-runtime.path=\"$DYNAMO_CHECKOUT/lib/runtime\""
```

The [four usage examples](../../examples/README.md) cover offline and online inference, single-host distributed serving, and multi-host serving.
`examples/launch_single_node.sh` starts two prefill workers and one decode worker; `examples/launch_multi_node.sh` runs one foreground role for explicit placement.
Both use the same worker arguments and require the matching CUDA/NIXL runtime and reachable worker addresses.
When both `ETCD_ENDPOINTS` and `NATS_SERVER` are unset, the single-host launcher starts local etcd (client port 2379, peer port 2380) and NATS with JetStream (port 4222); the multi-host frontend starts the shared services at `DISCOVERY_HOST` (default `DYN_SYSTEM_HOST`, then `127.0.0.1`).
Multi-host workers require both URLs pointing to those shared services; see the [example commands](../../examples/README.md#4-multi-node-distributed).
Setting both URLs reuses external services without taking ownership; setting only one is rejected.

The launchers record owned service state and automatic URLs under `LOGDIR/.nebula-pids`, including `services.env`, with logs in `LOGDIR`.
The single-host `down` command checks boot identity and process start time before stopping only that deployment and its owned services.
The multi-host frontend stops its owned services when it exits or receives Ctrl-C.
Both cleanup paths remove only owned service state, preserve logs and leave external services running.
Full runtime logs remain on the deployment host.

## Native ownership

The native pipeline owns construction, stream lifetime, binding replacement and cancellation.
Nebula supplies the routing operator and binding state through extension hooks.
Native preprocessing retains tokenizer and final-request ownership.
Token-before-terminal delivery and staged-KV cleanup stay at native prefill/decode barriers so stop filtering, late-error propagation and cleanup remain intact.
Transport failure classification stays native because only the transport can distinguish a lost target from a possibly delivered request.

Native regressions remain in Dynamo; policy and adapter tests belong to Nebula.
See [tests](../../tests/README.md) for the paired suites and build requirements.
