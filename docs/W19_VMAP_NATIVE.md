# W19 native graph-wide vectorization and bounded forward-mode derivative

This adds the independent native `aixr_pipeline_runtime::vmap`
transform toward extension row X01. The generated graph is ordinary
native typed IR, executed once through the existing CPU or strict
native provider. No host loop reruns the original graph to implement
vmap. Loops appear only in independent test oracles. The source DAG
is validated first; every generated operation has explicit native
shape/dtype validation, resource limits, and final full graph
validation. Inputs select arbitrary signed axis positions in their
new ranks (including negative indices), or broadcast as shared unmapped
values; constants retain original payload and are broadcast inside
the native graph. All transformed intermediates use a canonical leading
mapped axis, including checked scalar/rank alignment before ordinary
broadcasting, matrix/vector matmul normalization, and reduction axis
shifts. Output axes move independently to selected positions.
Nested vmap applies the same transform to the already transformed
native graph.

Primitive rules cover existing typed arithmetic/logical/select,
casts, reshape/permute/broadcast, concat/stack/slice, all existing
axis and axes reductions, vector/matrix/batched matmul, axis and
ND gather/scatter. Arbitrary-rank axis gather is lowered to
native GatherNd with an explicit batch dimension, preserving
logical axis order and native checked index rejection. Quantized
affine ops support shared original direct scale/zero-point parameters
and shift per-axis metadata; mapped/derived quantization parameters
reject before execution rather than producing a disguised loop.
Empty batch and mapped output axes are supported. The native
compiler does not infer invariance for returning unmapped results.

`lower_jvp` constructs a native forward-mode derivative graph for
a bounded floating subset (add/sub/mul/div, dot/matmul product rule,
selected unary, shape transforms, concatenation, additive/mean
reductions and checked finite guard), then uses exactly the same
vmap batching transform. Direction inputs share each primal
input's axes. Source constants receive a native zero tangent.
Unsupported derivative rules explicitly reject. This is not a
general reverse-mode/autograd batching system or higher-order
transform. JVP F64 arithmetic is actually executed on native CPU;
the pre-existing strict typed Vulkan operator set has no F64
arithmetic gradient and is not implicitly extended.

## Pinned competitor actual source

- JAX `a910e9f3ebccc0e33b30e6c26f329f664b5b221f` Apache-2.0:
  `jax/_src/interpreters/batching.py::BatchTrace.process_primitive`
  (250), `batch` (313), `_batch_inner` (329), actual source SHA256
  `b79232617b906162d474daa1e44f5814f79cdde3b95d6faa6276b9d5cfeb55e8`.
  JAX uses primitive-specific batching rules and tracer axes rather
  than repeated executions. Aixr's independently authored native
  static graph transformation is smaller and has explicit unsupported
  constraints; no code imported.
- MLX `dc57a4699930bb992b7add01b652207a27971dea` MIT:
  `mlx/transforms.cpp` primitive vmap call/output axes (971),
  public vector vmap (1012), actual source SHA256
  `7047b1a8e692b9dac694fe94171047d0f8e42d09e454443b09ba01af98bf4b51`.
  MLX propagates primitive axes; Aixr explicitly normalizes axes in
  a validated native typed DAG and uses existing native providers.
  Both pinned licenses read.

## Actual verification

- **175 exact I32 output scalars** in independent arithmetic and
  original native graph lane-loop oracle across batch sizes 0/1/2/7/13,
  mapped negative input/output axes, unmapped inputs/constants,
  vector matrix multiplication, scalar broadcast, GatherAxis
  translation, independent reductions and nested native transform.
  Matched checked invalid negative index in original and transformed
  graph; invalid mapped axis and generated DAG limits fail.
- Native F64 batched forward-mode JVP: **10 exact primal and 10 exact
  directional values** matching independent product-rule arithmetic,
  maximum independent central finite difference discrepancy
  6.857447942820727e-11.
- Actual software Vulkan typed native vmap for eight independently
  matched lanes: 10 dispatches vs 40 for actual native source graph
  loop, 204 vs 512 tensor upload bytes, measured total native
  peak live backing 804 vs 160 bytes. Batching reduces launches and
  transfer traffic for this fixture but increases peak live bytes;
  no universal memory/speed claim. Both measured execution contexts
  release live allocations after result publication.
- Actual tests of mapped scatter updates and Bool Select/reductions,
  shared per-axis affine quantization with mapped parameter rejection.

Reproduction:

```sh
cargo test --locked -p aixr-pipeline-runtime --test vmap_native -- --nocapture
# Actual native Vulkan loader; software adapter explicitly selected/labelled.
cargo test --locked -p aixr-pipeline-runtime --features vulkan --test vmap_native -- --ignored --test-threads=1 --nocapture
```

X01 is **PARTIAL** until complete derivative/gradient coverage,
unmapped output invariance and additional effect/quantization rules are
qualified. No reverse-mode or physical GPU qualification is inferred.
