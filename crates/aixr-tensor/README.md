# AixrTensor Rust entry point

The `aixr-tensor` crate provides a single dependency for the native workspace.
Re-exported types are the actual subsystem types; the crate does not convert
tensors between wrappers, dispatch implicitly, or change error contracts.

Use a Git dependency pinned to the revision you have qualified, or a local
path when developing within this workspace:

```toml
[dependencies]
aixr-tensor = { git = "https://github.com/MeforgersDev/AixrTensor.git", branch = "v2/native-runtime", default-features = false, features = ["math", "graph"] }
```

| Feature | Namespace |
| --- | --- |
| No default features | Native `Tensor`, `ops`, layout and dtypes |
| `math` (default) | `math`: linear algebra, signal, sparse, formula, quant, precision, integer and CPU compute |
| `grad` | `grad`: tape, graph gradients, checkpointed differentiation |
| `graph` | `graph`: functional and typed graphs, optimizations, execution plans |
| `runtime` | `runtime`: sessions, memory, placement, pipeline, providers |
| `formats` | `formats`: ONNX, GGUF, DLPack, model loading |
| `model` | `model`: compact decoder, native text, tokenizer and sessions |
| `training` | `training`: neural network modules, transformers, training and collectives |
| `bench` | `bench`: numerical comparison |
| `vulkan` | `vulkan`: optional native compute backend and device integrations for selected features |
| `full-cpu` | All CPU namespace families |
| `full-vulkan` | All families plus Vulkan and adapter training integration |

```rust
use aixr_tensor::prelude::*;
use aixr_tensor::math::linalg::{SymmetricEigen, SymmetricEigenOptions};

fn main() -> Result<()> {
    let a = Tensor::from_f64(vec![2., 1., 1., 2.], &[2, 2])?;
    let eigen = SymmetricEigen::factor(&a, SymmetricEigenOptions::default())?;
    println!("{:?}", eigen.eigenvalues());
    Ok(())
}
```

The `build_features()` function reports compiled feature families. It is not
a device probe and does not assert support for arbitrary graph operations.
Strict device selection and operator admission remain in the underlying
runtime. CPU builds need no Vulkan driver; Vulkan execution requires one.

## Eager dtype and device facade

With the default `math` feature, `aixr_tensor::eager::EagerTensor` represents
actual native CPU storage (F32/F64, F16/BF16 compact bits, eight signed/unsigned
integer widths, and Boolean), and, with `vulkan`, resident typed GPU storage.
Existing `Tensor`, `DType`, and subsystem APIs remain unchanged.

```rust
use aixr_tensor::{EagerTensor, ElementType, Tensor};
use aixr_tensor::eager::OverflowPolicy;

let x: EagerTensor = Tensor::from_f32(vec![1., 2., 3., 4.], &[2, 2])?.into();
let h = x.to_dtype(ElementType::F16, OverflowPolicy::Checked)?;
assert_eq!(h.logical_bytes()?, 8);
let y = h.matmul(&h, OverflowPolicy::Checked)?;
assert_eq!(y.as_dense().unwrap().to_vec_f32()?, vec![7., 10., 15., 22.]);
# Ok::<(), aixr_tensor::Error>(())
```

| Operation | Supported eager route |
| --- | --- |
| CPU F32/F64 | Native core view/slice/reshape, binary arithmetic and matmul; core promotes mixed widths |
| CPU integer/Boolean | Typed native views, exact int/float conversion with caller overflow policy for integer width changes; same-type integer arithmetic/matmul, Boolean logical ops |
| CPU F16/BF16 | Compact immutable storage, raw packed view remaps/copy, direct per-lane binary arithmetic, F32 sum and compact/F32 matmul/attention |
| Resident Vulkan | Explicit upload/download for F32/F64 and all typed integer/Bool variants; context-checked view operations, native typed arithmetic/matmul/reductions, logical ops and supported casts; compact packed transfer/copy/reshape, F32/compact matmul and GQA |

`to_device` never hides a transfer inside arithmetic. Vulkan contexts must be
the same Arc-owned backend; cross-context migration requires an explicit
download and upload. GPU operations obey the underlying device capability
checks, including shaderInt64 and F64 restrictions. Unsupported combinations
return errors, not CPU fallback. CPU compact remaps copy only u16 words, not dense widened values. Compact
CPU binary operations require a matching half format, compute each pair in
F32 and round back once; sum returns F32. Compact CPU attention admits finite
selected values/scores and rejects overflow; dense core streaming supports
its existing exceptional-value policy. Typed/compact GPU casts require an
explicit F32 intermediate for other width changes.

`attention` accepts rank-four [B,Hq,Q,D], [B,Hkv,K,D], [B,Hkv,K,Dv],
with native GQA group sharing, causal masking or shared/per-query-group
Boolean mask. CPU dense routes to core streaming, compact CPU evaluates
selected score lanes without a dense score matrix, GPU F32 uses resident
partitioned GQA and compact GPU uses direct packed streaming. CPU
`ragged_attention` exposes core packed ragged score policies and counters.
CPU `attention_training_forward`, `attention_backward`, `attention_jvp`
and `attention_vjp_jvp` use the native finite-profile streaming gradient
kernels with deterministic dropout/offset support. CPU `ragged_attention_backward`
retains native score accounting. CPU compact first-order differentiation decodes only admitted lanes through
the precision-native streaming kernel and produces F32 gradients; higher
derivatives still require explicit F32 conversion. Resident Vulkan backward
directly consumes packed or F32 inputs and emits F32 gradients with top-left
causal/allow-mask semantics. CUDA F32 backward supports causal offsets. GPU
dropout and analytical higher derivatives are not exposed.

Native GPU compact binary (same logical shape/format), unary, trailing-axis
sum and layer/RMS normalization use packed lane decoding; reductions and
normalization return F32, while elementwise rounds to the selected compact
format. CPU compact normalization computes statistics in F64 without
materializing widened input and emits F32. GPU compact nontrailing sums and
slice, permute and broadcast reject rather than silently widening.
GPU compact device copies retain exact packed bits.

CPU worker-selected `matmul_with_execution` and reusable `EagerPreparedMatmul`
expose core worker/packing evidence. CPU dense arg extrema preserve first-NaN
semantics; CPU/GPU topk and sort return same-device I64 indices. The facade
also exposes variance/stddev, Boolean select, CPU updates, and seeded CPU
uniform generation with explicit unsupported-type errors. Logical bytes
are not physical allocation or peak memory.
No physical GPU performance claim is made.

### CUDA feature

Opt in to `cuda` (it enables `math`) for bounded native F32 CUDA Driver API
execution. `EagerDevice::Cuda(Rc<cuda::Session>)` holds a real driver context;
the CUDA session and buffer are deliberately thread-local, so enabling this
feature makes the eager device/tensor enum itself non-Send/non-Sync. The core
`Tensor` type is unchanged. Explicit upload/download, independent device
copy, metadata reshape, equal-shape add/sub/mul and rank-two F32 matmul are
implemented. CUDA driver/device/module/backend failures remain errors; native F32 GQA attention supports unmasked/causal profiles and explicit absolute positions. CUDA native first-order backward is also available. CUDA arbitrary masks, dropout, higher derivatives, reductions, additional dtypes and automatic cross-device transfers are not available through this baseline. CUDA + formats also exposes the optional scoped CUDA DLPack interop. No physical CUDA performance or
hardware qualification is claimed.

### Bounded eager graph profile

`EagerProgram` validates a topologically ordered DAG of explicitly typed
and placed `EagerValueSpec` values. Input IDs precede node IDs; all references
must name already available values. Operations infer output shape, dtype
and exact device context, and must match each declared result contract.
Execution verifies every concrete input/result contract. The profile
uses actual eager kernels for binary, matmul, sum, reshape, explicit cast,
explicit transfer, and dense/grouped attention. It supports compact CPU
and resident Vulkan operations and the bounded resident CUDA F32 subset
through the same native facade. There is no implicit host fallback.

Admission checks node and value counts, logical element/payload totals,
and attention mask metadata. Attention nodes additionally enforce their
pair/scratch limits; native backends retain their own allocation/work limits.
Logical totals are not physical peak-memory claims. Results are returned
only when every node succeeds; native dispatch/allocation counters are not
rolled back. This is an explicit eager program, not a compiler, fusion
engine, or promise of general F16/BF16 typed-graph schema parity.

`ragged_attention_vulkan` explicitly exposes token-major resident F32 GQA,
prefix metadata, positions, causal/window/CSR and native ALiBi/softcap
options, finite per-key score bias and final virtual zero-value sink logits.
`ragged_attention_backward_vulkan` exposes resident first-order gradients.
Native evidence includes metadata/scratch bytes and structural score-pair upper
bounds (not exact CPU dot counts). The explicit native API supports signed
or absolute ALiBi and query-block CSR. `ragged_attention_profile` and
`ragged_attention_backward_profile` map the common CPU score contract to
resident Vulkan where representable, using absolute-distance ALiBi,
query-block-size 1 CSR, checked positional/metadata conversion, finite F32
bias/sinks and distinct backend evidence. CPU -Inf score-bias exclusion
requires an explicit allow-mask representation for Vulkan; unsupported inputs
are rejected, not silently reinterpreted.
