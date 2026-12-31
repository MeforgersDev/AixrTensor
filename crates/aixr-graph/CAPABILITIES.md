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
