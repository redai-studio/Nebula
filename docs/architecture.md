# Architecture

Nebula distributes position-independent cached prompt segments using SGLang for model execution and NVIDIA Dynamo for cluster serving.
It is installed separately from the two matching integration forks in [versions.json](../requirements/versions.json).
Unmodified upstream wheels do not supply the required hooks.

## Algorithm and resource boundary

PIC algorithms define reusable mathematical state and recomputation decisions.
Ghost, fixed partition, LRU/LFU, replica placement and admission are resource policies; they do not select the numerical composition method.
The execution adapter translates between the two and SGLang's concrete tensor layout.

The three boundaries are:

| Boundary | Owns | Consumes / produces |
|---|---|---|
| PIC algorithms | Composition, token/head selection, recomputation ranges and auxiliary state requirements | Borrowed tensor views and logical positions / selected positions, state requirements and composed state |
| Engine adapters and data plane | Native forward integration, tensor layout, batching, CUDA Graphs, allocation, pins, publication and transfer | Algorithm requirements and cluster work / model outputs, reusable state and completion feedback |
| Cluster control plane | Cache directory, capacity-share policy, placement, load reservations and reconciliation | Residency/load/completion feedback / scatter, reuse, combine and capacity decisions |

`nebula-core` implements the control-plane policies and `nebula-dynamo` binds them to Dynamo.
The worker bridge translates their messages into engine IPC; neither routing nor capacity policy interprets tensor state or changes seam, recompute ratios or head selection.

Algorithms directly implement full-attention and/or linear-attention interfaces.
Full attention describes positional reuse, token/head recomputation and reusable head outputs.
Linear attention describes recurrent-state requirements and composition.
An algorithm supplies only the capabilities it implements; an engine must reject a model requiring an unsupported capability.
Algorithm settings and their validation belong to each algorithm; the engine translates CLI arguments into those settings.
The algorithms package root contains only exports, operation/data contracts and registry code; token selection math and candidate filtering live with each algorithm.

| Algorithm | Full attention | Linear attention |
|---|---|---|
| Naive | Direct cached KV reuse | State addition with zero convolution history per segment |
| CacheBlend / A³ | Checkpoint token selection and KV reuse | Unsupported |
| EPIC | Fixed-prefix recomputation and KV reuse | Unsupported |
| HYPIC | Positional reuse and optional seam recomputation | Transition/decay composition and convolution history |
| RedKnot | Per-layer head computation and cached local-head outputs | Unsupported |

HYPIC's policy preserves the Ring/Bailing recipe's cross-segment full-attention scope; the adapter identifies the model family and invokes the existing path.
RedKnot independently requests execution of hit rows for global heads and reuse of cached local-head outputs; its behavior does not depend on HYPIC seam settings.
Checkpoint selectors exclude below-threshold chunks before preparing their declared comparison inputs.
Excluded chunks remain hits with their cached values.
`compose_recurrent_states` applies the ordered HYPIC recurrence to borrowed state/transition tensors and engine-provided output buffers.
GDN and KDA bind their existing layouts and forward rows to this operation, retaining their different prefix-seeding rules.
Model projections, native kernel calls and buffer preparation remain engine-specific; the catalog is not a claim that an unimplemented engine can run every backend.

Lightning calls `compose_decayed_state` with the incoming state, contribution, decay and whether the rows are contextual.
HYPIC can also supply a fused operation.
The adapter owns ordered traversal, incoming-state seeds, tensor layout checks, diagnostics and physical writeback.
A recomputed seam receives its incoming state for output, while the cached full segment advances the subsequent state.
Scalar decays remain scalars.
The hybrid adapter enables recurrent-state rotation for transition composition on backends that require it.

`cache/allocation.py` resolves and allocates the physical storage for each request.
Admission and allocation share the same requirements for public KV/state, private or borrowed hit slots, and exact forward positions.
Full owned and borrowed slot records are separate from kernel views: excluding a recomputed seam from a rerotation view must not exclude its private slots from resource accounting or reclamation.
HYPIC declares its state needs in `PICSetting`: transition state, convolution tails, and prefix correction.
The integration maps the first two fields to the pool's allocation flags and memory budget.
`needs_prefix_correction` is a resolved recipe requirement even for cold or hit-free batches; it preserves reconstruction metadata and precision choices.
The full-attention interface supplies the recompute lengths for cold compilation and KV hits.
Admission, allocation and the forward adapters use those lengths for budgeting and physical row planning.
Algorithm settings validate their execution flags and supported recipe at construction.
SGLang retains model compatibility checks and uses the configured state requirements to build pools.
The generic pool does not import HYPIC or infer algorithm mathematics; native slotted configuration objects receive no plugin-specific attributes.

Cache matching retains temporary entry pins while `execution/segment_plan.py` maps algorithm-selected recomputation ranges to seam and RedKnot request metadata and borrowed tensors.
Request entry holds and outstanding token/state accounting record actual acquisitions and handoffs; release never infers ownership from the algorithm name or another request's nonzero lock count.
Radix adoption and native row release retain their existing physical freeing responsibilities.
DMA holds, TP completion agreement and late transfer quarantine remain distinct from request holds.

Each concrete algorithm inherits `PICAlgorithm` and owns one settings record; token and head correction are separate operations on one `FullAttentionPIC` base, with no selector wrapper or separate token/head protocol.
`correction_kind` declares no correction (`None`), range, token or head correction.
The immutable `PICSetting` declares shared execution/storage requirements, recompute budgets, recurrent-composition and token-selection options, and RedKnot settings with neutral defaults.
Each algorithm overrides its own defaults and validates its recipe.
Engines read `algorithm.settings`; algorithms implement the computation operations they enable.
Algorithm settings reject an incorrect correction kind or unsupported configuration before execution.
The plain, slotless `FullAttentionPIC` and `LinearAttentionPIC` mixins compose with the frozen `PICAlgorithm` base without a custom metaclass or capability containers.
The native worker holds that object directly after model metadata is available and before pool construction.
Cache and batch retain the same object, and batch activation uses only `pic_algorithm`.
The two capabilities share lifecycle boundaries.
HYPIC retains its scalar/matrix composition kernels.
On full-attention models, Naive, HYPIC, EPIC and the selected suffix of CacheBlend/A³ use the native PIC layer/attention path.
Content selectors only add the early check-layer calculation and convert selected positions to the same range metadata used by fixed-prefix recomputation.
RedKnot retains head-aware attention.
Cache state remains scoped to the worker's configured model and recipe; states from different algorithms or settings are not interchangeable.

`execution/segment_forward.py` builds a `SegmentForward` physical row view for isolated local compilation and contextual linking, while logical request positions and ownership stay unchanged.
Eligible contiguous suffixes run native attention after their owned prefix KV has been restored; uncorrected native MLA suffixes can also run without a segment plan.
Supported native prefill body graphs capture model computation while PIC attention and state composition use the live batch outside the graph.
Static attention capture and token/head correction with a segment plan run eagerly; expanded MLA also excludes TC-piecewise and two-batch overlap execution.
Ring configuration and normalization hooks bind the checkpoint to SGLang's native Bailing model and SegLA decode operator.

## Source ownership

| Location | Responsibility |
| --- | --- |
| `python/nebula/algorithms/` | One package per PIC algorithm; shared contracts and built-in construction |
| `python/nebula/integrations/sglang/serving/segments.py` | SGLang-side segment markup, roles and cacheability |
| `python/nebula/integrations/sglang/` | Model forward, concrete storage, scheduler and transport adapters |
| `python/nebula/integrations/dynamo/` | Routing configuration and SGLang worker bridge |
| `crates/nebula-core/` | Directory, placement, reservations, capacity shares and feedback; no Dynamo dependency |
| `crates/nebula-dynamo/` | Dynamo tokenization, routing, discovery and control RPC integration |
| SGLang and Dynamo forks | Native lifecycle hooks, message extension points and resource ownership boundaries |

Engine-specific layouts stay in the engine adapter.
Shared cache semantics do not require engines to share allocators, cache entries or transfer implementations.
Adding an engine requires implementing these execution/storage bindings; registering an algorithm alone does not provide vLLM or another engine integration.

See [algorithms](algorithms.md), [SGLang integration](integrations/sglang.md) and [Dynamo integration](integrations/dynamo.md) for their contracts.
Runnable commands belong to [examples](../examples/README.md).
