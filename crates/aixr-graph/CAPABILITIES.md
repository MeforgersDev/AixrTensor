# Strict graph capabilities and native view lowering

The catalog enumerates all current static float graph schema operations with
CPU F32/F64 support and exact Vulkan F32 constraints. Catalog support means
code scope, not proof that every input or physical adapter can execute it.
The host-only inspect command runs shape/attribute/type validation and
actual strict lowering before any adapter initialization.

```sh
cargo run -p aixr-graph --bin aixr-capabilities -- catalog
cargo run -p aixr-graph --features vulkan --bin aixr-capabilities -- inspect crates/aixr-graph/fixtures/matmul_bias_relu.axt.json vulkan
```

The JSON report distinguishes validated, unsupported, and feature-unavailable
preflight. It never claims to check physical device limits, allocation
admission, or actual input values. Running the graph still checks those
constraints. Unsupported operations fail explicitly; CPU fallback is forbidden.

## Resident materialized logical views

CPU graph validation retains logical shape/stride/contiguity semantics (for
example reshape of a noncontiguous value needs an explicit contiguous op).
The Vulkan lowering stores every intermediate as logically ordered contiguous
device values. Native rank-two transpose, arbitrary positive-step slice,
gather, index-select, deterministic scatter-add, concat and stack now compose
in actual resident graph execution. Reshape/contiguous/identity F32 cast can
alias an immutable already-materialized buffer. Arbitrary valid permutation and
broadcast use bounded integer offset metadata from shapes, with native
device gather. Binary broadcasts use that same path when necessary, retaining
the native row Add bias fast path. Host-side remapping computes *addresses*,
not tensor arithmetic. No tensor readback occurs until requested outputs
or a scalar device index-bounds flag. Buffer layout in a CPU-oriented
validation trace is logical schema metadata, not physical device layout.

The graph work guard counts potentially quadratic scatter scanning,
cumulative ordered concat passes, and generated coordinate map work before
dispatch. Indices, dimensions and flattened axis products must fit checked
u32 device indexing. Generated indices are bounded by the graph's validated
tensor element limit and are uploaded as exact u32 words. Device-side index
validation may require a scalar readback; `index_upload_bytes` and
`validation_download_bytes` are subsets of the actual transfer counters.
Backend admission, storage range and driver limitations remain independent.

## Comparison scope

Pinned upstream source inspected in the existing backend lane:
[ggml Vulkan source](https://github.com/ggml-org/llama.cpp/tree/7b4e98e2c4df963fdcaed2dacd6cbd200a3d1ed1/ggml/src/ggml-vulkan)
(MIT; get_rows/copy/indexing implementations and device shader dispatch).
This graph lowering uses the project's own integer metadata mapping and
native shaders, rather than vendoring an upstream graph implementation.
Independent scalar graph oracle compares all selected outputs of real
software Vulkan graph fixtures; physical GPU and upstream external graph
executor equivalence are not qualified by this suite.

## Vector and batched broadcast matmul

The strict F32 graph path promotes vectors to singleton matrices and removes
those logical output axes without copying values. Equal batches (including
rank-one vector dot) reuse native tiled kernels directly. For genuinely
broadcast operands, metadata expansion computes checked integer offsets and
native resident gather materializes the repeated matrices before tiled
matmul. The original inputs are not downloaded; index validation flags and
mapping bytes remain explicit in the trace. Matrix products fit the
backend's u32 index contract even for an empty batch. Per-buffer dimension
and element caps, cumulative temporary value/map elements and generated
address work are checked at host preflight, prior to device creation.
These estimates are logical admission bounds rather than measured RSS or
device heap allocation.

Pinned source-only comparison: [Candle tensor.rs](https://github.com/huggingface/candle/blob/e3e84bdddd7166561f862054a54a82fa49bde1b8/candle-core/src/tensor.rs#L1499)
(MIT/Apache-2.0; inspected `matmul` and `broadcast_matmul`).
Candle checks rank, contraction, batch and zero-work cases, with a separate
broadcast operation. AixrTensor uses its own compatible logical promotion
and explicit resident integer maps, not Candle execution or copied code.
The native software device fixture compares vector/vector, vector/matrix,
matrix/vector, differently ranked and two-sided batches, empty batches and
zero-size contractions against the independent F64 graph oracle. No
physical GPU speedup or external-runtime numerical equivalence is inferred.
