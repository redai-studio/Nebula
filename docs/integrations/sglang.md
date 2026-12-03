# SGLang integration

Install the paired runtime from the Nebula repository root; see [installation](../../README.md#installation) for system prerequisites.

```bash
python3 tools/install.py
source .venv/bin/activate-nebula
```

The installer reads fork source URLs, exact commits and toolchain versions from [versions.json](../../requirements/versions.json), installs [the runtime lock](../../requirements/runtime.txt), and builds the paired SGLang and Dynamo sources with Nebula in one environment.
It keeps those checkouts under `.venv/src` and activates the CUDA/NIXL library and plugin paths.
Standard FA3 attention uses the pinned SGLang kernel wheel. The installer builds Nebula's SM90 row-cutoff and BF16 bitmap tail operators separately from the pinned FA3 and CUTLASS sources.
The `nebula` entry point registers engine hooks, while existing `PIC_*` settings, CLI names and wire fields retain their meanings.
This is a versioned integration, not a zero-patch plugin for arbitrary upstream wheels.

For exact serial/batched token comparisons, use `enable_deterministic_inference=True` (`--enable-deterministic-inference`) with identical input tokens and cache priming.
Greedy sampling (`temperature=0`) alone does not make the default engine kernels batch-invariant.
The [concurrency regression](../../tests/e2e/test_cacheblend_concurrency.py) checks CacheBlend and A³ using `PIC_MODEL` and `PIC_TP` to select the model and tensor-parallel size.
It can change attention execution paths and increase latency; Nebula does not enable it by default.

## Engine modules

The PIC implementation lives in the separately installable [`nebula` package](../../README.md), under `python/nebula/`.
Native engine integration remains under `python/sglang/srt/` in the separate patched SGLang fork.

| Plugin module | Responsibility |
|---|---|
| `algorithms` | Composition semantics and checkpoint/head/token selection; no engine allocation or transport ownership. |
| `integrations/sglang/{plugin,server_args,models}` | Plugin registration, configuration and model compatibility. |
| `integrations/sglang/serving` | Request/forward-batch metadata, tokenization, IPC admission and TP-safe scheduler progress. |
| `integrations/sglang/cache` | Concrete storage allocation, entry ownership, pools, radix/PIC arbitration and eviction. |
| `integrations/sglang/transfer` | NIXL registration and writes, source holds, completion and late-WRITE quarantine. |
| `integrations/sglang/execution` | Prefill dispatch, segment forward views, and layer execution. |
| `integrations/sglang/attention` | Native attention adapters, PIC rotary restoration, SegLA prefill and convolution-history handling. |
| `integrations/sglang/serving/segments.py` | Segment tokenization, local cache identity, cacheability and dummy-prefix handling. |
| `integrations/sglang/diagnostics` | Opt-in layer/attention capture for paper reproduction. |
| `algorithms/hypic` | HYPIC policy and recurrent-state composition kernels; no engine imports. |

The [algorithm guide](../algorithms.md#algorithm-interface) defines selection and registration.
SGLang resolves the configured algorithm in `server_args.py` and dispatches it in `execution/backend.py`.

Token selectors receive logical `(start, end)` spans and the tensors needed for scoring.
The SGLang adapter resolves cached entries from its own hit metadata.
SGLang allocation, radix-cache and entry lifetime implementations reside under `integrations/sglang/cache`; segment helpers live in `integrations/sglang/serving/segments.py`.
Request-object tokenization updates belong to `integrations/sglang/serving/tokenizer_manager.py`.

The SGLang plugin entry point is `nebula`; existing CLI names, `PIC_*` settings, wire fields and native IPC class identities remain unchanged.
The internal configuration namespace and cache-backend key are `nebula`.

The native scheduler delegates request preparation and progress to plugin hooks.
The upstream plugin framework selects focused factory adapters.
Hybrid attention uses a plugin subclass of the unchanged native implementation; the other attention integrations retain explicit model execution hooks.
FlashAttention keeps its native metadata and graph lifecycle; the plugin owns a separate PIC plan.
Native cache ownership and eviction loops call policy extension points; the plugin declares additional persistent state rather than defining PIC fields in the native pool.
Request extension schemas, IPC handoff state and room/DMA ownership methods live in the plugin.
Native dataclass and tagged IPC struct identities, scheduler call sites, physical allocator integration and NIXL submission/completion hooks remain the version-specific porting surface.
This is an explicit integration patch, not a zero-patch plugin for arbitrary upstream versions.
The legacy sglang-router PIC policies and HTTP handle/residency endpoints are removed; distributed serving uses the companion Dynamo adapter.

## Native extension contracts

| Boundary | Upstream contract | Nebula responsibility and necessary extension |
|---|---|---|
| Configuration | `ServerArgs` is a sealed msgspec input record. Resolution declares derived values; runtime configuration bags publish them. | PIC fields form a `nebula` namespace collected once at construction. Existing resolution hooks validate PIC constraints and select the registered cache backend. Derived native values are read through resolving views or native bags. Native field metadata permits only the decisions PIC actually declares. |
| Cache selection | `register_radix_cache_backend` and `create_tree_cache` retain native post-construction checks. | The plugin registers `nebula` and wraps construction validation. It supplies a focused radix-cache subclass only when PIC is enabled. Native OFF selection remains unchanged. |
| Cache identity and request resources | Radix nodes are integer IDs backed by `TreeCore`; request resources live in `req.kv`. A prefix match describes a length and actions. | PIC retains segment metadata beside the match and materializes its physical prefix only where needed. It uses native paths for native radix indices. No legacy mutable node or request-resource aliases are introduced. |
| Request locks | Native locks return receipts used by matching, admission and release. | Generic request-aware permanent and temporary lock hooks allow composite PIC/radix receipts. Temporary admission pins and final request pins have independent ownership, preventing an overlapping guard from losing a pin. |
| KV allocation and release | Native allocation prebudgets Mamba capacity; checkpoints adopt rows, and native release frees unadopted rows. | One custom extend-allocation delegation handles discontinuous PIC slots. PIC release settles segment snapshots and external inflight accounting; it does not free a row already owned by native release. Eviction qualifiers let native walks select host-backed or device-backed entries. |
| Persistent Mamba state | `register_slot_state` carries sibling state through native clear, copy, snapshots and RDMA descriptions. | A pool state factory and request-pool factory selectors allocate/register transition matrices and convolution tails. Native copy loops remain authoritative. The native extra-bytes field accounts for these states with its existing pipeline-parallel scaling. |
| Host transfer layout | Native primary state and newly registered sibling buffers may use different host strides. | PIC's host subclass keeps its advertised packed per-layer transfer format and registers whole allocations, including gaps between layer views. Descriptor ordering and item lengths are validated before transfer. Normal prefill-to-native-decode transfer selects explicitly named recurrent entries; PIC peers retain checkpoint entries. A bootstrap capability distinguishes these consumers while preserving native layer pairing checks. Native DMA kernels and page ownership are reused. |
| Scheduler and wire messages | Native tagged msgspec IPC and asynchronous tokenization preserve request class identities and cancellation ownership. | PIC fields are declared before the native metaclass seals a struct. Typed control envelopes preserve nested message types under native encoding. Explicit scheduler call sites cover admission, combine gating, completion and retirement. |
| Model execution | Decoder boundaries own residual streams; `KVLocPlan` owns read/write locations. | The adapter uses native residual import/export and execution boundaries. Checkpoint row selection rebuilds its own dense-shadow plan and row metadata; changing only `out_cache_loc` would leave a stale native plan. Backend mathematics stay in the common PIC backend package. |
| Ring arithmetic | SegLA decode uses the upstream projection. FLA RMS normalization provides an optional ordered reduction. | Ring FP32 Q/K normalization with head dimension 128 and gated output normalization with group size 512 or 1024 use ordered reduction. |
| PIC rotary arithmetic | Native eager rotary arithmetic rounds each BF16/FP16 product before the final addition or subtraction. | GQA and MLA reuse an arithmetic-only plugin kernel that preserves these rounding points with FMA contraction disabled. Original Torch indexing and native pool writes keep their validation and layout handling. Token count is a runtime argument, so variable RAG lengths reuse compiled kernels. A fresh forward sidecar caches rotary terms by table identity, positions identity and direction; it retains the source tensors until retirement. GQA also prepares its gather slots once per batch. Unsupported layouts keep the eager path. |
| Attention metadata and graphs | Captured attention reuses graph-owned metadata. | PIC keeps a separate sidecar plan and passes the live forward batch to replay hooks; native execution keeps the static batch. Preserve each validated recipe's graph setting; graph support is not implied for every executor. |
| NIXL source lifetime | Native staging, abort/ACK bookkeeping and terminal transfer polling remain authoritative. | Submitted-handle tracking and a source-lifetime barrier prevent request/cache retirement while DMA can still read source memory, including collective failures observed on another rank. Abort queries read native persistent room tombstones, and remote handles use the native parallel context. Host-memory registration and source descriptors remain plugin responsibilities. |

## Cache and protocol contracts

### Segment identity and cacheability

Applications mark independent local spans as `<pic>...</pic>`.
Each maximal unmarked span is global and executes in its request prefix; tags are removed before tokenization.
Only local spans can be independently computed, published to the PIC cache, transferred or scattered.
Global spans remain eligible for native prefix-cache reuse, never independent PIC reuse.
These modes apply at any position, including between local spans, rather than only to a final query.

Router and engine tokenization produce aligned ranges, local/cacheability flags and system/chunk/global/query roles.
`seg_is_cacheable` is the engine predicate.
The engine's segment hash and the router's directory key have separate representations and must not be substituted for each other.

The algorithm owns its defaults.
Set either `--pic-recompute-tokens` or `--pic-recompute-ratio` to override the token budget.
`--pic-dummy-tokens` controls isolated warmup independently.
Tokenization, chat formatting, warmup and dummy-prefix settings are part of the request recipe; module organization does not select or change them.

Dummy rows belong to individual chunk compilation lanes in one forward, not to the logical request.
Temporary slots are accounted for at admission and released after forwarding; public KV, radix indices and transport contain only real tokens.
The native API accepts `pic_segment_roles` for pretokenized input; text requests derive roles from markup.
Input logprobs are not supported on this PIC execution path.

PIC rejects PD-multiplexed split-prefill, embedding prefill, and speculative decoding during configuration validation.
Streaming sessions are also rejected because segment ownership is not integrated with session-slot save/restore.

### Hierarchical cache options

Nebula extends the hierarchical cache options below.
Explicit write-policy values override automatic selection.
`write_through_lru` requires a PIC algorithm; selecting it without PIC raises `ValueError`.

| Argument | Description | Default | Choices |
| --- | --- | --- | --- |
| `--hicache-write-policy` | The write policy of hierarchical cache. | `write_through_lru` for hierarchical PIC/UniCache; `write_through` otherwise | `write_back`, `write_through`, `write_through_selective`, `write_through_lru` |
| `--hicache-write-lru-size` | Cold candidate positions per index for `write_through_lru`; backed and pending positions count, required radix ancestors are additional. | `8` | Positive integer |

### Ownership and progress

1. The router dispatches segment work and a full-prompt combine request with immutable work identities.
   Scheduler admission is distinct from compute completion.
   From the moment a combine is parked waiting for segments, the 300-second data deadline covers the remaining source queueing, compute and transfer wait.
   Expiry triggers local recompute of missing segments; multiple attention ranks agree on those segments before falling back.
   The separate 600-second deadline aborts a combine still in this wait stage, not an executing request.
   Explicit terminal failures trigger fallback without waiting for the data deadline.
   Neither timeout proves that an in-flight DMA write has stopped.
2. Combine records a rank-invariant leg-key snapshot before transactional receive preallocation.
   A local resident segment takes a cache hold; a duplicate remote hit can return a zero-data skip handle.
   Allocation failures retain the existing rollback/local-recompute path.
3. `control_plane` appends messages to the scheduler out-queue.
   It does not allocate, evict or free cache slots.
   The worker main process sends these messages through Dynamo.
   Residency deltas share the same per-tick delivery.
4. NIXL source pins remain held until all submitted transfer handles are terminal.
   Host sources also retain their existing host-transfer protection.
   A logical fallback does not prove that DMA stopped: potentially live destination slots remain quarantined until completion notifications or the existing fence allow physical reclamation.
5. `PICache` owns segment entry accounting; the existing allocators and cache controllers perform physical allocation/reclamation.
   Request-prefix and segment identities remain distinct even when they use shared memory pools.
   Directory eviction is not authority to free a worker's physical slots.
   Distributed combine misses remain request-owned and are not published; only independently compiled local spans enter the PIC index.
   Native full-attention identity reuse copies public hits to private KV before forward and copies completed private misses to public KV before publication.
6. Compute-completion metadata is emitted once, with intermediate chunks retaining the existing deferred-completion rule.
   Router reservation closure and retry acknowledgements are implemented in the Dynamo adapter, not inferred from cache events.

On attention TP greater than one, every prefill rank agrees on source-pin release, destination publication, quarantine reclamation and combine release in the same tick order.
Collective entry depends on configuration.
Handles carry the destination's registered GPU ordinal and retain `home_tp_rank` filtering before deduplication.
Cache changes become visible to scheduling on the same tick across shards.

PIC-private hits normally become valid during forward.
Identity reuse of a contiguous cached prefix copies all full-attention layers in unquantized static NHD pools and unified MHA pools before native early PD transfer, using the allocator’s transfer indices on the same stream.
Range-position correction can also restore an owned prefix before early transfer in supported static NHD MHA pools and FP16/BF16 MLA pools with 512 latent and 64 rotary dimensions.
Restoration runs under the native schedule-stream WAR barrier when possible, or the forward-stream HiCache consumer barrier when needed; readiness is tied to the owned allocation and restored prefix length.
Token/head correction and prefixes containing fresh holes wait for forward completion.
Ordinary radix prefixes retain native early transfer.
Request-owned slots remain held through their normal lifecycle.

The public serving path uses native NIXL for data and Dynamo RPC for control.
The HYPIC standalone HTTP handle sender is not substituted for that RPC path.

### Cache policy selection

Capacity allocation and victim selection are independent.
Worker `PIC_CACHE_PARTITION=fixed` enforces 1:1 retained-cache hard quotas for full KV and Mamba capacity; the default `soft` setting permits shared capacity.
`PIC_DYNAMIC_CACHE_FIXED_P` fixes a soft share in the router and is not the hard partition switch.
Adaptive shares are enabled by default on frontend and workers; see [Dynamo feedback](dynamo.md#cache-allocation-feedback).

`PIC_EVICT_POLICY` defaults to `dynamic-cache`; `prefix_first` and `pic_first` select a fixed eviction preference, and `global_lru` compares both indices on their shared access clock.
`PIC_SEGMENT_EVICT_POLICY` selects PIC LRU/LFU (default LRU); native `--eviction-policy` configures radix content eviction.
Resource-policy selection does not change the PIC algorithm's numerical recipe.

### Physical ownership

Radix owns request-level, real-position KV and usable recurrent checkpoints; PIC owns segment-level reusable snapshots.
They share physical pools but must not adopt the same slots as independent owners.
Pure scatter requests borrow pinned PIC slots; a request whose output is adopted by radix needs independently owned slots for PIC hits.
Read-only radix prefixes remain borrowed.
A³ and CacheBlend publish a contiguous request prefix to radix after native causal computation or the configured PIC correction. Publication stops before the first cold document compiled without its original causal context, or an independent hit still awaiting correction. Cold document snapshots remain eligible for PICache. On a radix hit, scoring reads the pinned prefix KV and computes only the suffix.

Selected-token layers use native attention and FFN boundaries, including the attention TP reduction before post-attention normalization.
Storage allocation copies the public hits used by native MLA graph execution.
Native MLA uses a contiguous fresh suffix.
A fully restored owned prefix can also return to native FlashAttention suffix execution for supported static MHA and MLA pools when the batch has no positional recomputation or segment workspace; the MLA path additionally excludes dummy prefixes and host hits.
Fragmented rows and independent compilation use the PIC MHA execution plan.
Eligible FA3 full-attention groups read unchanged local pages directly; canonical compact groups avoid identity gathers, and compatible MLA groups share expanded KV instead of duplicating overlapping prefixes.
Ring segment composition reads the state pool updated by DMA, so reused physical slots cannot retain a separate stale state copy.

Matching keeps local spans whole but may split a global span at a native prefix checkpoint, paired with the corresponding usable recurrent state.
Release settles only the request's actual acquisitions, excluding rows already adopted or freed by native code.
Mamba eviction retries use the composite cache so both radix and PIC can reclaim eligible entries.
Retained-cache quotas never authorize freeing live requests or DMA-pinned entries.

## Model and storage constraints

Ring SegLA cached-hit prefill batches 2–8 consecutive state rotations and compositions into one plugin kernel to reduce repeated host dispatch under the newer native execution stack.
It preserves the sequential FP32 arithmetic, existing Torch-computed decay factors and quantization boundaries, with FMA contraction disabled.
The fast path covers contiguous 8/16-head states with 128-dimensional key/value axes and NeoX rotary dimension 64.
Misses, diagnostics and other layouts retain the existing path; native model boundaries are unchanged.

The shared GQA/MLA rotary cache belongs to one forward metadata object.
In v0.5.22, rotary lookup tables and PIC position tensors are read-only during that forward; a table replacement has a different identity and gets a separate cache entry.
The cache retains both input tensors, preventing identity reuse, and the next forward starts empty.
It does not cache per-layer KV data or bypass index checks.

PIC preserves native automatic `mamba_radix_cache_strategy` selection and its overlap validation.

PIC's persistent host tier requires `hicache_host_memory_mode=cache`.
The native `buffer_only` mode has transient ownership and a separate acknowledgement namespace; sharing its IDs with PIC without a unified ownership scheme is unsafe.
The packed host adapter also rejects incompatible target/draft side-state layouts rather than omitting buffers.
Supporting heterogeneous MTP/PLE siblings requires per-entry transport strides or a jointly specified packed format.

Full HYPIC warmup, chat formatting, separator placement, seed, dummy-prefix settings and sampling are reproduction inputs.
An upstream API migration must not silently change them.
The segmented-data deadline remains 300 seconds and the combine segment-wait timeout remains 600 seconds.
Neither bounds total end-to-end request latency.


See [algorithm support](../algorithms.md), [tests](../../tests/README.md) and [validation scope](../validation.md).
