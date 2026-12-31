# Source-level reference and functional comparison

This matrix separates code inspection from executed comparison. AixrTensor's
runtime is native Rust/GLSL and does not call the external libraries. Optional
comparison programs are independent of the native workspace.

## Evidence classification

- SOURCE: upstream implementation inspected at a pinned revision. This is
  not evidence that AixrTensor implements its full semantics.
- ORACLE: native execution checked against independent mathematical reference.
- EXTERNAL: both actual engines executed matching inputs under an explicit
  numeric tolerance/format contract.
- SOFTWARE_VULKAN: real Vulkan dispatch/readback with a software CPU adapter;
  never physical GPU or physical acceleration evidence.
- PHYSICAL: specific identified hardware executed the test.
- NOT_RUN: not measured. A smaller tested subset is not full API parity.

Codes and line counts of external repositories, generated binaries, vendor
libraries and documentation are excluded from native implementation counts.

## Native tensor and GEMM

| Reference implementation at exact revision | Native corresponding implementation | Scope |
|---|---|---|
| [Candle Tensor::matmul](https://github.com/huggingface/candle/blob/e3e84bdddd7166561f862054a54a82fa49bde1b8/candle-core/src/tensor.rs#L1499), [CPU storage matmul dispatch](https://github.com/huggingface/candle/blob/e3e84bdddd7166561f862054a54a82fa49bde1b8/candle-core/src/cpu_backend/mod.rs#L3055), MIT/Apache-2.0 | `crates/aixr-core/src/ops/math.rs::matmul`, `crates/aixr-cpu-opt/src/gemm.rs::matmul_with_report` | Checked native dense F32/F64; optimized blocked execution; Candle delegates to its own optimized CPU path. Same-shape finite comparison is distinct from batched broadcasting/device parity. |
| [Candle Tensor::transpose](https://github.com/huggingface/candle/blob/e3e84bdddd7166561f862054a54a82fa49bde1b8/candle-core/src/tensor.rs#L2299) | `crates/aixr-core/src/tensor.rs::permute`, `layout.rs` | Native logical strides/offsets; no claim of identical aliasing/write semantics. |
| [Candle softmax](https://github.com/huggingface/candle/blob/e3e84bdddd7166561f862054a54a82fa49bde1b8/candle-nn/src/ops.rs#L22) | `crates/aixr-core/src/ops/reduction.rs::softmax` | Stable finite row softmax, max subtraction and normalization; special-value policies are separate. |
| [ggml graph matmul construction](https://github.com/ggml-org/ggml/blob/f60c9ab38a8d62bbc237960727709361c9bbb0fe/src/ggml.c#L3436), [CPU dispatch](https://github.com/ggml-org/ggml/blob/f60c9ab38a8d62bbc237960727709361c9bbb0fe/src/ggml-cpu/ggml-cpu.c#L1361), MIT | `crates/aixr-graph/src/execute.rs`, `aixr-core/src/ops/math.rs` | SOURCE + native independent oracle; GGML uses its own tensor graph/CPU type traits and specialized quantized dot products. Do not infer equivalent quant block representation or full model execution. |

Reference commit IDs are pinned so changes to the default branch do not
silently change the comparison. For external code only the source behavior
and identifiable paths are recorded; no external library implementation has
been included in the runtime.

## Executed comparison: Candle CPU

The optional [Candle driver](../comparisons/candle/README.md) built the
actual pinned Candle source and ran 48 finite contiguous/transposed F32/F64
cases through matmul, bias/ReLU and softmax. 48/48 passed against both
Candle and a separate scalar F64 implementation. Aggregate maximum absolute
difference: 5.483627319336e-6 vs Candle, 9.536743164062e-6 vs F64.
The controlled one-thread warm timing comparison found Candle faster
than the optimized native matrix product by approximately 2.3–3.1× in
four tested shape/dtype cases. Equivalence of numerical results does not
establish performance parity; packed CPU microkernel work is an open gate.

## GGUF, packed graph, solver and device identity

| Area | Upstream source and behavior | AixrTensor evidence | Remaining gap |
|---|---|---|---|
| GGUF metadata and block decode | [llama.cpp/ggml gguf_init_from_reader](https://github.com/ggml-org/llama.cpp/blob/7b4e98e2c4df963fdcaed2dacd6cbd200a3d1ed1/ggml/src/gguf.cpp), [dequantize_row_q4_0 / q8_0](https://github.com/ggml-org/llama.cpp/blob/7b4e98e2c4df963fdcaed2dacd6cbd200a3d1ed1/ggml/src/ggml-quants.c), MIT. | [aixr-gguf](../crates/aixr-gguf/README.md), actual upstream C/C++ parser and 64 exact F32 bit patterns; actual BERT vocabulary GGUF file fields matched. | Metadata-only real file, supported little-endian types only, no arbitrary model inference. |
| Q4/Q8 graph | [ggml generic packed dot](https://github.com/ggml-org/llama.cpp/blob/7b4e98e2c4df963fdcaed2dacd6cbd200a3d1ed1/ggml/src/ggml-cpu/quants.c), MIT, integer-dot block scales and different layout. | [quant graph](../crates/aixr-graph/QUANT_GRAPH.md): direct actual ggml dot and native graph -4.375 on equivalent representable values; actual native software Vulkan 2 packed layers, 8 dispatches, output [24,4,15,-5]. | Single external dot fixture, not whole ggml graph or arbitrary quantized numerical parity; encoding and activation precision differ. |
| Symmetric eigen and SPD solve | [DSYEV](https://github.com/Reference-LAPACK/lapack/blob/6ec7f2bc4ecf4c4a93496aa2fa519575bc0e39ca/SRC/dsyev.f), [DGESV](https://github.com/Reference-LAPACK/lapack/blob/6ec7f2bc4ecf4c4a93496aa2fa519575bc0e39ca/SRC/dgesv.f), BSD-style. Tridiagonal reduction and LU are distinct from our Jacobi/CG algorithms. | [aixr-iterative](../crates/aixr-iterative/README.md), actual separately linked system LAPACK (ILAVER 3.12.0, not asserted build of pinned source) on SPD inputs n=3,11,29,63. Max eigen abs error 1.279e-13; solution abs error 1.232e-14. | Large nonsymmetric/rank-deficient/general eigensystems, performance, and other solvers not compared. |
| Vulkan identity and reuse | [ggml Vulkan instance/device creation](https://github.com/ggml-org/llama.cpp/blob/7b4e98e2c4df963fdcaed2dacd6cbd200a3d1ed1/ggml/src/ggml-vulkan/ggml-vulkan.cpp), MIT. Shared logical device, device enumeration and cache. | [Vulkan session](../crates/aixr-vulkan/DEVICE_SESSIONS.md) implements explicit atomic expected UUID, shared executor clones, strict foreign-resource checks; independent native software tests. | Upstream Vulkan runtime not executed on same inputs, physical GPU not tested, persistent graph-context reuse remains an integration gate. |

Read the linked module reports for exact fixtures, limitations, source
function names and reproducible commands. A separate upstream C probe,
optional comparison executable or independent mathematical oracle never
becomes a runtime dependency.

## Typed expression compiler

The native [formula compiler](../crates/aixr-formula-compiler/REFERENCES.md)
was compared at source level to MLIR CSE (pinned
`de34a25a7cc4f6232803698f121abc4c0f0af2d1`, Apache-2.0 WITH LLVM-exception)
and tinygrad UOp interning/toposort (pinned
`b0b1c7c6e764c2bcc70a0a5e785ad24cd39063bf`, MIT). MLIR has memory/effect
reasoning beyond this pure scalar IR; tinygrad has a device compiler and
tensor execution beyond this pointwise scope. Native CSE reduced one
expression from 9 to 5 instructions (4 hits), with 1,000 identical
native output rows and independent formula checks. JVP/VJP passed
independent finite differences and adjoint identity. External compiler
execution was NOT_RUN.

## Native C caller and actual ggml / ONNX Runtime

The [C ABI comparison report](../crates/aixr-capi/REFERENCE_COMPARISON.md)
identifies pinned ggml/llama.cpp
`7b4e98e2c4df963fdcaed2dacd6cbd200a3d1ed1` and ONNX Runtime source
`f217402897f40ebba457e2421bc0a4702771968e` (both MIT) and their actual C
API source paths. An independently compiled C caller executed native
AixrTensor library operations. A separate ggml CPU build from the pinned
source and official ONNX Runtime 1.22.0 binary each executed the same 2×2
F32 fixtures: Add [6,8,10,12], MatMul [19,22,43,50]. Both match the native
C ABI and the independent golden vectors. Linux ABI symbol enumeration
matched 41 header functions. This does not establish ORT provider/session
or full ggml graph/API compatibility. Windows native C linker/harness is
not qualified; the Rust workspace has a separate Windows CI lane.

## Model decode, dynamic shapes, integer and compact precision

| Area | Pinned source and native comparison | Evidence / limitation |
|---|---|---|
| Decoder and KV cache | [llama.cpp Llama architecture](https://github.com/ggml-org/llama.cpp/blob/7b4e98e2c4df963fdcaed2dacd6cbd200a3d1ed1/src/models/llama.cpp), [decoder](../crates/aixr-decoder/README.md), MIT. RoPE, QKV, norms, attention, FFN and KV cache. | Native 92 seeded F64/F32 model fixtures, exact incremental/full prefill agreement, independent scalar oracle. Full upstream runtime identical-model execution NOT_RUN. |
| GGUF model execution | [llama.cpp model loader](https://github.com/ggml-org/llama.cpp/blob/7b4e98e2c4df963fdcaed2dacd6cbd200a3d1ed1/src/llama-model.cpp), [Aixr model loader](../crates/aixr-model-loader/README.md). | Actual tiny Aixr-dialect GGUF file read and tokens run in CLI, exact logits vs directly constructed model and independent closed form. Dense F32 conversion disclosed. Not arbitrary Llama checkpoints. |
| Dynamic shape inference | [Candle shape source](https://github.com/huggingface/candle/blob/e3e84bdddd7166561f862054a54a82fa49bde1b8/candle-core/src/shape.rs), [aixr-dynamic](../crates/aixr-dynamic/README.md), MIT OR Apache-2.0. | Actual Candle matmul, bias, ReLU and flatten in four shapes, 50 output elements exact. Native 150 shape cases incl zero extents; specialization to checked static native graph, not full general dynamic operator support. |
| Native integer/bool arithmetic | [Candle CPU kernels](https://github.com/huggingface/candle/tree/e3e84bdddd7166561f862054a54a82fa49bde1b8/candle-core/src/cpu_backend), [aixr-integer](../crates/aixr-integer/README.md). | 243 exact values in 9 executed Candle operations, 9,000 native checked/wrapping/saturating host cases and 90 random strided shape cases. Reference comparison excludes different overflow policies. |
| Packed FP16/BF16 Vulkan | [ggml Vulkan shader source](https://github.com/ggml-org/llama.cpp/tree/7b4e98e2c4df963fdcaed2dacd6cbd200a3d1ed1/ggml/src/ggml-vulkan/vulkan-shaders), [compact operators](../crates/aixr-vulkan/COMPACT_OPERATIONS.md). | Actual compact GPU command execution on software adapter, independent F64 and native F32 math. Input storage 1,044 vs 2,080 dense F32 bytes in the fixture. Upstream Vulkan runtime and physical accelerator timing NOT_RUN. |

Read the per-crate comparison reports for full names, fixture details,
reference execution instructions, and explicit unsupported semantics.
