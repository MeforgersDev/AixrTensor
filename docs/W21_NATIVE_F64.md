# W21 strict native Float64 typed Vulkan extension (GF14 slice)

This extends the previous typed native F32 bridge with a distinct native
Float64 shader. It does **not** qualify physical GPU or every backend
dtype/layout/operation combination, and therefore does not close GF14.

## Source and feature contract

Khronos Vulkan-Docs pinned
`dad857284bf63d027ac9d6a97e9a1689831bab0d` (CC-BY-4.0),
`chapters/features.adoc` SHA-256
`8ae73593cdaed62dfb12042fda28b5d2d589afa96177586bfc30c3aeee9107e8`,
`features-shaderFloat64` (677) and `features-shaderInt64` (685):
device feature explicitly gates native 64-bit float/integer shader
arithmetic. Aixr enables shaderFloat64 only when advertised. A distinct
`typed_f64.comp` and native SPIR-V module are selected only on admitted
devices. The arithmetic module declares `Shader` and `Float64`
capabilities, not `Int64` or a downcast to float32. Existing F64
two-word storage, casts and generic remap conservatively still require
advertised shaderInt64; devices lacking it are explicitly unsupported
on this route. No implicit CPU fallback or F32 demotion.

Original bounded shader directly packs/unpacks two aligned native u32
words as doubles. Independent checked shape/stride plans cover direct
N-dimensional broadcasting, ordered arbitrary-axis reductions and
vector/matrix/batched leading broadcast contraction in the shader,
without materializing broadcast operands. Dot products visit K in
ascending order with separate precise F64 multiplication and addition.
Reduction order is canonical logical row-major. Native max/min and
ReLU handle contagious NaN and signed-zero ordering; Neg and Abs
retain raw bit semantics. Native Div/Sqrt tested IEEE behavior on the
actual software adapter. Empty output, empty selected reduction,
zero-K, scalar output, shape/axis/term caps and unsupported capability
are preflighted, with no tensor traffic on rejected graphs. The
typed Float64 arithmetic module uses actual device storage and dispatch,
with metadata uploads only. Shader digest and Float64 capability
are included in the persisted native driver pipeline-cache key.

Supported: Add/Sub/Mul/Div/Min/Max, Neg/Abs/ReLU/Sqrt,
Sum/Mean/Min/Max reduction, vector/matrix/batched MatMul.
Unsupported F64 Exp/Log/Sin/Cos/Tanh/Sigmoid/Softplus and floating
Bool comparison are rejected; no fabricated approximation or silent
conversion. Software IEEE qualification below is specific to the
tested driver; physical device floating-point controls remain separate.

## Actual native results

Mesa llvmpipe LLVM 19.1.7, SoftwareCpu, shaderFloat64 and shaderInt64
both advertised. Actual SPIR-V validation, native dispatch and
readback:

- 1,600 F64 binary/unary scalar comparisons across signed zero,
  infinities, quiet/signaling NaN category, subnormal and normal extremes,
  values beyond 2^53, broadcast and direct scalar operations. All
  finite/signed-zero payloads bit-identical; NaN category matching.
  No intermediate tensor uploads; unsupported unary/compare and
  foreign backing reject before traffic.
- 480 exact independent selected-axis reductions for every nonempty
  subset of a rank-3 shape, keepdim and four reduction operators.
  Explicit order-dependent cancellation, ±0, Inf/NaN, empty sum/mean,
  empty extrema rejection, duplicate axis and work cap tested.
- 498 exact independent batched broadcast matrix outputs, maximum
  absolute error 0, including zero-K, scalar/vector contraction and
  preflight work cap.
- Resident five-node strict typed graph (MatMul→Add→Abs→Mean→Neg):
  16 exact independent and native CPU F64 scalars, including values
  above 2^53, five native dispatches; unsupported F64 Sin after valid
  prefix and resident budget rejection occurred before traffic.
- Same-file actual ONNX Runtime 1.22.0 CPU and Aixr native CPU/Vulkan:
  141 native cases / 1,570 exact scalar values (30 newly admitted
  F64 cases / 306 bit-exact values), across Add/Sub/Mul/Div/Neg/Abs,
  ReduceSum/Min/Max and MatMul with three shapes. Three actual
  same-file F64 Sin cases accepted by independent ORT/CPU and rejected
  strictly on native before traffic. Separate checked integer overflow
  remains rejected. Full observed coverage JSON:
  [W21_NATIVE_F64_GPU_COVERAGE.json](W21_NATIVE_F64_GPU_COVERAGE.json).
  Prior W20 historical report is retained unchanged.

A mixed-provider fixture formerly used F64 multiplication as its one
unsupported CPU region. Since multiplication now has actual native
support, the fixture instead uses the still-unimplemented strict
FloatPowI rule, with an independently updated mathematical oracle
and actual same-file ORT `Pow` reference. This preserves the intended
three native/CPU/native boundaries, exact independent values, checked
overflow and transfer ownership assertions; it does not weaken or
pretend the previous unsupported feature remains unsupported.

Reproduce with the actual software ICD and Khronos validation:

```sh
cargo test --locked -p aixr-vulkan --test vulkan_f64_native -- \
  --ignored --test-threads=1 --nocapture
cargo test --locked -p aixr-typed-graph --features vulkan --test f64_bridge -- \
  --ignored --test-threads=1 --nocapture
bash crates/aixr-onnx/tests/reference/run_typed_gpu_coverage_ort.sh
bash crates/aixr-pipeline-runtime/tests/reference/run_provider_ort.sh
```

GF14 remains open for complete hardware/backend/operation coverage.

Focused strict Clippy across Vulkan, typed graph, ONNX Vulkan coverage and
pipeline crates and formatting passed. The migrated actual mixed provider
test retained 608 exact scalar outputs across 32 runs; the separate pinned
ORT same-file fixture retained 228 exact outputs across 12 runs. No VUID,
synchronization hazard or validation errors were observed in the native
Float64, typed graph, mixed provider and ORT logs.
