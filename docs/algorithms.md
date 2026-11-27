# PIC algorithms

PIC algorithms choose reusable state and recomputation.
Cache capacity, eviction, placement and transport are separate resource policies; they do not choose the numerical recipe.
Each algorithm owns its implementation under `python/nebula/algorithms/<name>/`.

## Supported execution paths

| Algorithm | SGLang configuration | Supported models |
| --- | --- | --- |
| Naive | `pic_algorithm=naive` | Qwen3.5 MoE, Ring Linear, KimiLinear, DeepSeek-V2, Mistral, Qwen3 MoE |
| HYPIC | `pic_algorithm=hypic` | Qwen3.5 MoE, Ring Linear, KimiLinear |
| CacheBlend | `pic_algorithm=cacheblend` | DeepSeek-V2, Mistral, Qwen3 MoE |
| A³ | `pic_algorithm=a3` | DeepSeek-V2, Mistral, Qwen3 MoE |
| EPIC | `pic_algorithm=epic` | DeepSeek-V2, Mistral, Qwen3 MoE |
| RedKnot | `pic_algorithm=redknot`, `disable_radix_cache=True` | DeepSeek-V2 |

`--pic-algorithm NAME` selects an algorithm explicitly.
Existing `--pic-checkpoint-algo` and `--pic-redknot-enable` names remain accepted aliases; contradictory selections are rejected.
Algorithm parameters are explicit; there is no HYPIC preset selector.

Use the [offline and online examples](../examples/README.md) for launch commands, checkpoint layers, recompute ratios and prompt formatting.
The examples use page size 1 and disabled chunked prefill.
Checkpoint selectors and RedKnot are mutually exclusive.
Distributed examples exercise HYPIC, not every backend.

## Algorithm interface

[get_algorithm](../python/nebula/algorithms/registry.py) creates a configured concrete `PICAlgorithm` subclass that owns its settings and directly implements `FullAttentionPIC`, `LinearAttentionPIC`, or both.
The immutable `PICSetting` record declares shared execution and storage requirements, recompute budgets, recurrent composition, token selection and RedKnot settings.
Algorithm subclasses override defaults and implement their own validation and recipe resolution.
Common settings default to disabled; all operations use that record.
Engines read `algorithm.settings` for position correction, recomputation, warmup, KV retention and tensor/state requirements.
Algorithms implement their computation operations.
Each built-in algorithm validates its fixed `correction_kind` (`None`, `range`, `token` or `head`) and supported settings when created.
Execution dispatches on that declaration.
The default full-attention policy derives cold and hit seam lengths from the configured token count or ratio.
A backend that publishes a recurrent suffix state must use the same seam at reuse.
The linear-attention interface exposes matrix and decay-and-add composition, with an optional fused operation.
Selecting `pic_algorithm` enables PIC without a separate `pic_enable=True`.
Without an algorithm selection or the legacy enable flag, the engine runs its native path.
An algorithm contains no engine executor, allocator or transport.

The SGLang entry translates canonical and legacy flags once into the selected algorithm's `<Algorithm>Setting` class.
The raw launch record retains the resulting algorithm, so resolved argument views, pool requirements, worker binding and cache all consume the same instance.
Original launch fields remain unchanged.
Recompute and dummy counts are independent; setting one to zero does not change the other.
RedKnot head configuration uses only model layer/head counts; binding rejects a worker with different dimensions.

The worker holds the configured algorithm in `ForwardBatch.pic_algorithm`.
`try_run_prefill` builds a `SegmentForward` plan of isolated compilation and contextual linking rows and hands its batch view to SGLang's native `ModelRunner.forward()`.
Eligible contiguous suffixes use native attention directly after their owned prefix KV has been restored; uncorrected native MLA suffixes also bypass the segment plan.
For CacheBlend and A³, the check layer scores hits, then the model compacts rows at the layer boundary.
The native loop runs the remaining layers and logits, and the worker handles sampling.
RedKnot head profiling uses a separate eager path for a single request without cache hits or cacheable segments.

| Capability | Algorithm responsibility | Engine responsibility |
| --- | --- | --- |
| `FullAttentionPIC` | KV positional reuse, cold and hit recomputation ranges, token selection and head-output reuse | Supply tensor views, execute token/head plans, capture and publish results |
| `LinearAttentionPIC` | Implement matrix or decay-and-add state composition | Supply layouts, ordered Lightning steps, borrowed buffers and native forward kernels |

Naive and HYPIC directly implement both interfaces.
CacheBlend and A³ implement checkpoint token selection.
EPIC supplies fixed-prefix ranges to native full-attention execution, while RedKnot supplies head-aware full-attention operations.
These four full-attention algorithms do not implement `LinearAttentionPIC`.
Registering a capability does not implement a new engine kernel or remove model restrictions.
HYPIC, EPIC, A³ and CacheBlend accept one recompute budget: `recompute_tokens` (a nonnegative integer) or `recompute_ratio` (a fraction in `[0, 1]`).
Omit both for the algorithm's default.
Set either to zero to skip token recomputation.
A positive ratio rounds down and selects at least one token when candidates are available.
The algorithms define the candidate pool and the selection rule.

The shared settings choose positional correction, whether forward positions must include recomputation, dummy-prefix token count, published-KV lifetime, and cross-segment attention.
Full attention computes prefix recomputation counts.
Token correction implements `candidate_chunks` and `select`; `check_layers` and comparison-input requirements are declared in the shared settings.
Head correction instead implements `head_indices` and `local_window_and_sink`; RedKnot keeps its sparse-FFN enable flag and six policy parameters in the same settings record; its methods resolve the per-layer threshold and dense fallback.
There is no universal `splice` or model-forward operation: the adapter uses these decisions with its existing kernels.

The checkpoint contract is:

- HIT chunks use the same logical `(start, end)` spans as the segment plan.
- `A3Setting` and `CacheBlendSetting`: check layer, recompute budget and minimum candidate size.
- `TokenSelectionInput`: requested fresh/cached K, query Q and HIT chunk ranges; no settings.
- `needs_fresh_k`, `needs_old_k`, `needs_query_q`: settings flags for only the comparison tensors needed.
- `candidate_chunks(chunks)`: applies the algorithm's bound candidate threshold.
- `algorithm.settings.check_layers`: the single zero-based check layer.
- `select(state)`: returns an integer tensor of absolute positions within the reassembled sequence, restricted to candidate hit chunks.

Shorter-than-threshold chunks remain cached.
The engine constructs checkpoints, executes the selected rows and manages private storage; selectors do not own those operations.
Cached and fresh K use the same real-position coordinate system, and `query_q` covers the trailing noncacheable query.
CacheBlend consumes fresh and cached K.
A³ consumes fresh K and query Q.
The native model keeps all scoring rows through the check layer and compacts them after its FFN.
This dynamic row path uses eager prefill with PP=1, CP=1, and unpadded token rows replicated across attention TP ranks.
Full-prompt hidden state capture, routed-expert capture, and scoring at explicit prompt positions require a stable row layout.

`get_algorithm(name, settings)` accepts `naive`, `hypic`, `redknot`, `cacheblend`, `a3` and `epic`.
It imports the selected built-in module on demand and constructs its algorithm class with the supplied settings, or the class defaults when omitted.
RedKnot binds its head configuration during construction without modifying the supplied settings.
Each call constructs an algorithm; only Python's normal module cache is used.
The SGLang CLI bridge translates options into the selected algorithm's settings.

| Extension | Implement | Reuse |
| --- | --- | --- |
| Token-ranking method | Implement `candidate_chunks` and `select`; set `check_layers` and comparison-input requirements | Native check-layer selection and KV storage |
| Head-output reuse | Full-attention policy and head configuration | Supported head-aware attention and output capture |
| Recurrent composition | Linear-state requirements and composition operations, plus the full-attention policy for hybrid models | Supported recurrent layouts and native kernels |

These contracts expose the existing execution primitives, not arbitrary replacement of model forward.
New tensor layouts or kernels require an engine binding.
Token algorithms declare their comparison inputs through these settings flags.
Selection output checks validate positions against candidate hit chunks.

## Naive

`--pic-algorithm naive` directly reuses cached full-attention KV without positional correction, hit-token recomputation or dummy-token warmup.
For linear attention it adds cached recurrent states without state rerotation.
Each segment starts convolution with zero history.
The final segment's own convolution state is written back for decode.
`NaiveSetting` rejects correction, dummy warmup, and cross-segment convolution history.
On Mistral and Qwen3 MoE, it only concatenates cached KV at their original encoded positions.

## Segment preheat

Each cold chunk executes independently in the same forward as the other segments.
When `dummy_content` is set, its complete encoding without special tokens precedes each chunk, overriding `dummy_tokens`.
Otherwise `dummy_tokens` BOS tokens are used.
Each algorithm declares these defaults in its own settings class.
Launch options override them only when supplied; `--pic-dummy-tokens 0` disables the prefix when no dummy content is configured.
The system segment never receives dummy tokens.
A chunk sees only its own dummy and real tokens during preheat; the query and seam corrections see the preceding real context.
A cold chunk in a query request compiles independently and links its seam under the same prefix as a cached chunk.
Dummy KV and state contributions are not published or transferred, and request token IDs and segment boundaries remain unchanged.

`<pic>...</pic>` marks local chunks; unmarked text remains global, with a system prefix and trailing query recognized by position.
Interior regular spans use the global role.
Only local chunks receive dummy context and publish PIC entries; global text can still use the native prefix cache.
Prefix keys include the local object and its compilation recipe, so changing local/global markup cannot reuse incompatible state; preceding global prefixes remain shareable.
Pretokenized input can supply aligned cacheability flags and `pic_segment_roles` explicitly.
Cache identity includes actual dummy token IDs and, for recurrent caches, the interior-state split width.

## HYPIC

HYPIC defines transition and decay composition, seam lengths and auxiliary state requirements through `HYPICSetting`.
The SGLang adapter supplies the shared RoPE kernel, SGLang's native Ring SegLA decode projection and GDN/KDA convolution-tail layout.

| Parameter | Default | Meaning |
| --- | --- | --- |
| `position_correction` / `--pic-rope` | `True` | Correct cached KV to reuse positions |
| `recompute_tokens` / `--pic-recompute-tokens` | `8` | Recompute the beginning of each later hit segment |
| `recompute_ratio` / `--pic-recompute-ratio` | Unset | Size the seam as a fraction of each segment |
| `dummy_tokens` / `--pic-dummy-tokens` | `0` | Isolated warmup BOS prefix; independent of recomputation |

Set `recompute_tokens=0` to disable seam recomputation.
Also set `position_correction=False` for reuse without full-attention KV position correction.
A positive seam requires positional correction.
The system segment is not seam-recomputed; chunks retain at least one cached interior token for recurrent-state composition, so increasing the seam does not select Full Recompute.

The positional correction flag does not disable the model's native RoPE.
Ring's linear-state rerotation remains part of HYPIC transition composition even when full-attention KV position correction is disabled; Naive performs neither correction.
Qwen3.5's positional path stores segment-relative K and rerotates it at reuse.
KimiLinear supports the same correction and seam parameters; its MLA layers use NoPE, so positional correction copies their KV unchanged while seam rows attend to prior context.
Its KDA layers compose segment states using the native gate activation and retain convolution history for contextual seam and query rows.
Changing warmup, separators, sampling or these parameters changes the numerical recipe.

GDN and Lightning derive independent segment state, compose it in request order, then compute outputs seeded by the composed prefix.
GDN computes the segment state and optional transition together; isolated compilation publishes them directly from its output pass.
Computation rows contain independent compilation and contextual seam/query lanes.
Cached state excludes the seam; Ring suffix state keeps the whole chunk's RoPE origin.
Zero-seam layouts retain contiguous batching and fused consecutive-hit composition.
The adapter supplies tensor layouts, projections, output buffers and physical writeback.

## EPIC

EPIC uses the paper's LegoLink fixed-prefix algorithm, through native attention from layer zero.
Each eligible hit chunk recomputes a prefix sized by its token budget, capped at the chunk length.

| Parameter | Default | Paper configuration |
| --- | --- | --- |
| `recompute_tokens` / `--pic-recompute-tokens` | `16` | LegoLink-16 |
| `recompute_ratio` / `--pic-recompute-ratio` | Unset | Size the prefix as a fraction of each chunk |
| `dummy_tokens` / `--pic-dummy-tokens` | `0` | No dummy warmup for LegoLink-16 |

Use `recompute_tokens=0, dummy_tokens=4` for LegoLink-0.
Isolated warmup prepends exactly four BOS tokens, runs prefill, and publishes only the real chunk's KV.
The dummy prefix is not added to the assembled request.
It uses the tokenizer's BOS ID, or the model configuration on tokenizer-free Dynamo workers; missing BOS metadata raises an error.
A zero recompute count does not implicitly add dummy tokens.

## A³ and CacheBlend

Both default to a recompute ratio of `0.15`, a zero-based check layer of `1`, and zero dummy tokens.
`--pic-recompute-tokens` or `--pic-recompute-ratio` sets the budget across all eligible hit tokens in a request.
`--pic-checkpoint-layers` chooses the check layer.
A³ ranks query attention to fresh check-layer keys with five-token smoothing.
CacheBlend ranks fresh-versus-cached key deviation.

## RedKnot

RedKnot classifies heads as dense, global or local.
Global/dense heads use full causal context; local heads use a causal window plus sink tokens.
The cache stores prime-time local-head outputs (`z_off`) and reuses them only for local head channels.
Global and dense heads recompute the full segment.
Rows re-enter forward even when local-head outputs are reused, so the generic `cached_tokens` counter can be zero despite actual reuse.

The [head profiling tool](../tools/redknot/profile_heads.py) produces a calibrated configuration with PIC and RedKnot profiling enabled.
It uses `input_ids` so calibration requests do not create cacheable text segments.
Without a head JSON the example uses heuristic classification; this is not measured calibration.
Optional sparse FFN selection is an additional approximation and has separate accuracy characteristics.

The supported example disables radix-prefix caching because mixed radix/PIC reuse exposed incompatible local-head cache row counts.
That mixed path is not validated.
Unchanged output across a refactor is not a claim of equivalent algorithm quality.
See [validation](validation.md).
