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

## Packed CPU microkernels, direct compact inference, memory and HVP

| Area | Reference and native corresponding code | Executed comparison / limits |
|---|---|---|
| Packed CPU GEMM | [Candle CPU matmul](https://github.com/huggingface/candle/blob/e3e84bdddd7166561f862054a54a82fa49bde1b8/candle-core/src/cpu_backend/mod.rs), gemm 0.19.0 VCS `86102c5b712737978371ac9ef7a11982f686d7bc` MIT; [packed native path](../crates/aixr-cpu-opt/README.md) | Native direct vs packed strict bit parity, actual Candle same-input execution. Examples single-thread strict F32 p50 0.3856→0.2941 ms (192³) and 1.3159→0.9938 ms (257×251×259); F64 0.8307→0.5965 and 2.7166→1.6037. Some FMA workloads regress; default stays unchanged and packed is opt-in. |
| Direct GGUF linear | [ggml CPU dot](https://github.com/ggml-org/llama.cpp/blob/7b4e98e2c4df963fdcaed2dacd6cbd200a3d1ed1/ggml/src/ggml-cpu/quants.c), MIT; [aixr-gguf-matmul](../crates/aixr-gguf-matmul/README.md) | Direct actual upstream exact-grid Q4/Q8 generic kernels 12/12 F32 bits. Off-grid activation illustrates the different Q8 activation quantization contract; no blanket parity. 180 independent five-format native tests and no full dense weight expansion. |
| Compact decoder | [llama.cpp model graph](https://github.com/ggml-org/llama.cpp/blob/7b4e98e2c4df963fdcaed2dacd6cbd200a3d1ed1/src/models/llama.cpp), [compact native decoder](../crates/aixr-compact-decoder/README.md) | 12 same-file mixed-format synthetic models, 360 logits exact vs native dense decoder. Actual packed matrix payload 57,096 B, owned norms 1,280 B, dense equivalent 151,296 B, KV 1,536 B. Input file remains in memory; not RSS. Full external model NOT_RUN. |
| Host arena liveness | [ONNX Runtime memory planner](https://github.com/microsoft/onnxruntime/tree/f217402897f40ebba457e2421bc0a4702771968e/onnxruntime/core/framework), MIT; [execution plan](../crates/aixr-execution-plan/README.md) | Actual identical native kernels with reuse disabled/enabled: physical allocation capacity 240→112 bytes, 8→4 allocations, four measured slot reassignments. Actual ORT CPU fixture outputs [1,4,0,0] match; not an ORT allocator benchmark. |
| GPU indexing | [ggml Vulkan shader source](https://github.com/ggml-org/llama.cpp/tree/7b4e98e2c4df963fdcaed2dacd6cbd200a3d1ed1/ggml/src/ggml-vulkan/vulkan-shaders), MIT; [native indexing](../crates/aixr-vulkan/INDEXING_OPERATIONS.md) | Actual software Vulkan, independent coordinate math, exact duplicate scatter input order/bit-preserving copy. A resident gather→scatter→transpose produced [1,3,15,4,8,6], 5 dispatches, 8 mid-chain scalar bounds bytes and 24 output bytes. External GPU runtime/physical acceleration NOT_RUN. |
| Second-order formula | [JAX transformation API](https://github.com/jax-ml/jax/blob/843c313e5e9b8d30551203a18d9e28ff83f0/jax/_src/api.py), Apache-2.0; [native numerical formulas](../crates/aixr-formula-numeric/REFERENCES.md) | Native second directional dual and reverse HVP, 100-point central gradient finite-difference max abs error 2.480e-11. Actual JAX execution NOT_RUN; no JAX dependency. |

## DLPack managed tensor ownership

[Official DLPack v1.4 header](https://github.com/dmlc/dlpack/blob/6eca9e643fcf7e870b7a1c99ee7fb166c5c2c459/include/dlpack/dlpack.h)
(Apache-2.0) was used for the actual independent C11 harness. The native
[DLPack bridge](../crates/aixr-dlpack/REFERENCE_DLPACK.md) implements CPU
F32/F64 copy-only ownership transfer, signed strides, explicit byte bounds,
aligned copied exports, and exactly-once producer callbacks. The C
harness verified DLTensor 48 bytes, legacy managed 64 bytes, versioned
managed 80 bytes and all offsets on Linux. The adapted ABI declarations
preserve the Apache license and attribution. DLPack does not encode an
allocation length; the caller must honestly provide the readable extent.
No claim of arbitrary untrusted pointer validity, Python capsule support,
GPU or zero-copy interop, or Windows C qualification.

## Persistent execution infrastructure

| Area | Reference and native source | Executed evidence and boundary |
|---|---|---|
| Byte/BPE tokenizer | [llama.cpp vocabulary source](https://github.com/ggml-org/llama.cpp/blob/7b4e98e2c4df963fdcaed2dacd6cbd200a3d1ed1/src/llama-vocab.cpp), MIT; [tiktoken](https://github.com/openai/tiktoken/tree/79dc2c0533685b893616c78160b5d9e40876e724), MIT; [native tokenizer](../crates/aixr-tokenizer/README.md). | Actual pinned tiktoken Rust build without Python feature, 11 compatible token sequences exact; 16,383 exhaustive strings vs independent oracle. Explicit supported pair-BPE dialect; not arbitrary tiktoken/SentencePiece equivalence. |
| Native tile executor | Candle [CPU source](https://github.com/huggingface/candle/tree/e3e84bdddd7166561f862054a54a82fa49bde1b8/candle-core/src), rayon-core 1.13.0 VCS `7af20d7692d5decbcb4adcaa079cd607e3e50814` MIT OR Apache-2.0; [CPU executor](../crates/aixr-cpu-executor/README.md). | 72 actual native math configurations and independent scalar parity; four persistent distinct threads, concurrency/bounds/cancel/panic/shutdown tested. External pool runtime performance NOT_RUN. |
| Gradient checkpoint | [PyTorch checkpoint.py](https://github.com/pytorch/pytorch/blob/f2e53d14a867e50cca386b5723c83f0b75d1e36f/torch/utils/checkpoint.py), license and functions in [source study](../crates/aixr-checkpoint-grad/REFERENCES.md). | Actual 48-layer F64 fixture: 99,328→22,528 B tracked peak activation bytes, 8,192 B retained; 48 extra recomputed forward layers. Bitwise identical gradients and 250 training steps, independent scalar FD max 7.870e-12. PyTorch execution NOT_RUN. |
| Native Vulkan transfer | [ggml Vulkan buffers](https://github.com/ggml-org/llama.cpp/blob/7b4e98e2c4df963fdcaed2dacd6cbd200a3d1ed1/ggml/src/ggml-vulkan/ggml-vulkan-buffers.cpp), MIT; [transfer implementation](../crates/aixr-vulkan/TRANSFER_OPERATIONS.md). | Native same-session device-range chain 36 copied bytes, two submissions, zero host traffic/dispatch; cross-session 20 B actual readback and 20 B upload, exact raw bits and concurrent opposite-direction copying. Software adapter, separate logical contexts; no P2P or hardware claim. |

Persistent [graph sessions](../crates/aixr-graph/SESSION.md) reuse a real
native Vulkan context and bounded exact-bit inline constant cache. The
same graph was executed twice: first tensor upload 56 B, second 0 B
(three cache hits), changed input 24 B. Each execution has three actual
dispatches and 16 B requested output. A repeated attention graph uploads
only 120 B mask data on the second execution (440 B first). Mutable
external activations continue to upload. Serialized exclusive job
execution prevents per-job stats contamination. Cancelled or invalid
preflight produces zero device work. Cooperative cancellation cannot
interrupt already-submitted synchronous operations. Graph cache and
backend context are persistent; integration into the general multi-device
runtime queue and physical hardware qualification are separate gates.

The [native graph C ABI](../crates/aixr-graph-capi/REFERENCE_COMPARISON.md)
is a synchronous CPU graph session interface with bounded JSON and
SafeTensors graph weights/inputs, typed owned result handles and explicit
output/trace reads. Pinned ONNX Runtime C session APIs were inspected at
source level and an actual native ORT 1.22.0 CPU session executed equivalent
2×2 F32 reference model fixtures. Add [6,8,10,12] and MatMul [19,22,43,50]
match actual Aixr graph C session/golden values. No provider, async, GPU
C session or arbitrary ONNX model compatibility is claimed.

## Integrated runtime and native generation/training

| Area | Reference/code scope | Executed evidence |
|---|---|---|
| Vulkan graph lowering | [graph capabilities](../crates/aixr-graph/CAPABILITIES.md), prior pinned ggml Vulkan indexing review | Actual resident 15-node graph, 22 dispatches, 200 input/index bytes (148 index metadata), 356 download bytes (28 validation); independent oracle exact. 24 repeated multi-rank graph shape/axis/broadcast fixtures. No intermediate tensor readback. |
| Persistent registered runtime | [runtime](../crates/aixr-runtime/README.md), native graph sessions and arena execution | Real runtime queued repeated Vulkan jobs with 56,0,24,24,24 B input uploads, 15 dispatches, mathematical parity and cancellation/ownership. Opt-in prepared CPU jobs reuse one structural graph/arena under explicit bounds, actual allocation IDs and inputs staged fresh. |
| Native allocation ledger | [device memory budgets](../crates/aixr-vulkan/DEVICE_MEMORY_BUDGETS.md), pinned ggml/Vulkan source | Software 257-F32 actual driver allocation 1,028 B device +1,028 B staging, peak 2,056 B; clone final release/re-admission, bounded concurrency and rejected pre-transfer destination budget. Graph cache example actual live 56 B, peak 120 B, clear releases native allocations. Not physical free VRAM. |
| CPU graph prepared execution | [parallel arena](../crates/aixr-execution-plan/PARALLEL.md), prior Candle BarrierPool/source review | Persistent arena and actual CpuPool reused, example 112 B physical arena, four lifetime allocations, zero new per run, independent output check; no blanket speed claim. |
| Text runtime | [native text generation](../crates/aixr-text-runtime/README.md), supported explicit Aixr GGUF dialect | Same-file tokenizer and compact matrices actual CLI, prompt ab→[256]→[120,120,120] xxx, same-token dense/compact logits exact. Matrix packed 17,500 B, norms 384 B, dense equivalent 95,360 B, not RSS. Trained external model inference NOT_RUN. |
| Training | [native training runtime](../crates/aixr-training-runtime/REFERENCES.md), pinned PyTorch Adam source | 161 native AdamW steps fixed dataset MSE 0.403038955→0.000260194; saved/recomputed state exact. 640-byte checkpoint resumes 130 steps bitwise. Independent finite differences max 3.909e-12. External end-to-end training NOT_RUN. |
| Async runtime C ABI | [runtime C ABI report](../crates/aixr-runtime-capi/REFERENCE_COMPARISON.md), [ORT RunAsync C source](https://github.com/microsoft/onnxruntime/blob/f217402897f40ebba457e2421bc0a4702771968e/onnxruntime/core/session/onnxruntime_c_api.cc) MIT | Actual native C asynchronous session/jobs, timeouts/cancel/ownership and official native ORT RunAsync real callback CPU fixture: Add [6,8,10,12], MatMul [19,22,43,50] exact. 29 exported native async C functions; no GPU/provider or Windows C qualification. |

All source comparisons, actual external comparisons, mathematical oracles,
software device execution and physical hardware gates remain distinct.

## Typed sessions, explicit placement and broader native kernels

| Area | Source/reference and native scope | Executed comparison |
|---|---|---|
| Six-dtype graph/session | Pinned Candle [CPU dtype/storage](https://github.com/huggingface/candle/tree/e3e84bdddd7166561f862054a54a82fa49bde1b8/candle-core/src) and ORT [session source](https://github.com/microsoft/onnxruntime/blob/f217402897f40ebba457e2421bc0a4702771968e/onnxruntime/core/session/inference_session.cc), [typed graph](../crates/aixr-typed-graph/README.md) | 48 cross-type native graphs against independent host loops; persistent validated typed session real worker admission/owned result, CLI results exact I64 above 2^53 and INT64_MAX. Separate graph dialect, no arbitrary existing graph substitution. Source-only external evaluation in graph ops. |
| Typed tensor C and typed graph C | [tensor ABI](../crates/aixr-typed-capi/REFERENCE_COMPARISON.md), [graph ABI](../crates/aixr-typed-graph-capi/REFERENCE_COMPARISON.md); ORT CPU 1.22.0 official native binary and pinned source | Actual ORT native C tensor representation 24 values across six dtype arrays byte exact incl I64 extrema/signed zero. Actual native ORT typed Add/Greater matches eight graph output values exactly. Actual C header/symbols 17 tensor and 15 graph functions. No Windows native harness/GPU qualification. |
| Heterogeneous stage pipeline | [ORT graph partitioner](https://github.com/microsoft/onnxruntime/blob/f217402897f40ebba457e2421bc0a4702771968e/onnxruntime/core/framework/graph_partitioner.cc), MIT, [pipeline](../crates/aixr-pipeline-runtime/README.md) | Actual explicit CPU→Vulkan→CPU unsplit math reference, deterministic stage DAG and placement policy. 32 B logical host boundary estimate equals actual stage binding bytes; GPU input upload24→16 B and result readback16 B each. Device policy explicitly allows CPU stages or fails closed; no hidden fallback, no P2P claim, software adapter only. |
| Graph autodiff | [PyTorch engine.cpp](https://github.com/pytorch/pytorch/blob/f2e53d14a867e50cca386b5723c83f0b75d1e36f/torch/csrc/autograd/engine.cpp), source-only; [native graph grad](../crates/aixr-graph-grad/REFERENCES.md) | 33 directly admitted native Tape ops, F64 finite difference max 1.355e-10; mixed/F32 tests, actual native SGD and bit-exact checkpoint resume. |
| Native text session and sampling | [llama.cpp source](https://github.com/ggml-org/llama.cpp/tree/6ea86e84164929ef675bc0dbbfaef131f9117427), MIT; [text session](../crates/aixr-text-session/README.md) | Native bounded token-history replay (not serialized external KV), model fingerprint, actual separate-process resume exact. 1,000 independent categorical draws exact; deterministic sampled CLI checkpoint129→141 B and uninterrupted state equal. External sampler sequence NOT_RUN due different RNG and policy. |
| Vulkan elementwise | [ggml Vulkan](https://github.com/ggml-org/llama.cpp/tree/7b4e98e2c4df963fdcaed2dacd6cbd200a3d1ed1/ggml/src/ggml-vulkan/vulkan-shaders), [native elementwise](../crates/aixr-vulkan/ELEMENTWISE_OPERATIONS.md) | Actual native software 24×24 raw F32 edge comparisons each for max/min/equal/greater versus core, SiLU finite/edge and explicit bound checks. No physical accelerator speed claim. |
| Vulkan spatial | [native spatial](../crates/aixr-vulkan/SPATIAL_OPERATIONS.md), pinned ggml im2col/pool shader source and ONNX Conv/Pool specifications | Direct native grouped/strided/dilated/asymmetric Conv2D and max/avg pool matches CPU F32 and independent F64. Resident conv→pool [10], 52 B input/weight upload, two dispatches, 144 parameter bytes and zero intermediate host transfer. Graph lowering additionally verified against separate scalar oracle. |

## Extended runtime conformance

| Area | Reference scope | Executed evidence |
|---|---|---|
| Native integer N-D operations | [Integer contract](../crates/aixr-integer/ND.md), [typed graph](../crates/aixr-typed-graph/ND.md); Candle pinned source-only dtype gate and shape operations | 56 independent native and 30 typed graph random cases; exact per-product/ordered-add overflow policy, vector and broadcast-batched matmul; native typed C computes 18,014,398,509,481,986 as I64 without F64 conversion. |
| Async heterogeneous pipeline | [Pipeline runtime](../crates/aixr-pipeline-runtime/README.md); pinned ORT RunAsync / termination APIs, source-only | CPU queue admission, scoped IDs, result retention, cancellation and failure charge release; actual software Vulkan queued CPU→Vulkan→CPU jobs match unsplit oracle; native device-budget failure does not publish intermediate results. One serialized persistent dispatcher; no concurrent GPU queue claim. |
| Concurrent typed graph C API | [Native C API reference](../crates/aixr-typed-graph-capi/REFERENCE_COMPARISON.md); ORT native CPU reference, exact prior eight values | 21 verified exported C symbols; native pthread concurrent request cancellation, cooperative 1ms timeout and BUSY lifetime handling; persistent typed workers and independent owned results. |
| Native convolution/pooling/attention gradient lowering | [Graph autodiff references](../crates/aixr-graph-grad/REFERENCES.md); pinned PyTorch ConvolutionMM2d and attention source | 37 admitted native Tape ops; all advanced finite differences max 5.78e-11; 500 SGD steps from 1.1775 MSE to 3.532227188396e-15 for synthetic convolution and 400 bit-exact resumed steps; no general training or GPU gradient qualification. |
| Native text C API | [Text C API](../crates/aixr-text-capi/README.md); pinned llama.cpp C context and state APIs, source-only | 14 native C exports, owned model bytes and KV sessions; 129-byte checkpoint and 259 bit-identical logits across sampled resume on the original repository-authored fixture. No external binary KV or model token parity claim. |
| Native stable logsumexp and affine normalization | [Vulkan row kernels](../crates/aixr-vulkan/AFFINE_NORMALIZATION.md) | Actual software device finite/nonfinite/empty row math compared against core and independent F64; resident affine→LSE chain with no intermediate transfer. Four-dispatch affine graph matches independent CPU oracle. |

## Runtime integration, indexing and memory reuse

- [Exact N-D integer indexing](../crates/aixr-integer/INDEXING.md) and
  [typed graph](../crates/aixr-typed-graph/INDEXING.md): pinned Candle and
  ONNX source contracts inspected; 72 random native and 30 graph oracle
  workloads, actual typed session CLI preserving 9007199254740993.
- [Typed runtime ownership](../crates/aixr-runtime/README.md): pinned ORT
  CPU/runtime source inspected; shared native Runtime admission, direct
  typed CPU worker execution, exact I64/BOOL, cancellation and teardown.
- [Native staging pool](../crates/aixr-vulkan/STAGING_POOL.md): pinned
  ggml Vulkan synchronous staging source and Vulkan fence contract;
  repeated real alloc/map/copy/dispatch/readback and purge under explicit
  caps. Retained idle allocations remain charged to actual native ledger.
- [General matmul](../crates/aixr-graph/CAPABILITIES.md): pinned Candle
  matmul/broadcast source; native resident 11-shape test and independent
  scalar graph oracle; software only.
- [Native pipeline C ABI](../crates/aixr-pipeline-capi/README.md): pinned
  ORT RunAsync source only, actual C CPU/GPU-software staged jobs and
  independent unsplit graph math; bounded owned results and native
  pthread cancellation/timeout, no hard GPU interruption.

## Expanded verified native paths (W14)

| Capability | Pinned reference inspected | Native implementation and evidence boundary |
|---|---|---|
| Typed work admission | [Candle](https://github.com/huggingface/candle/blob/e3e84bdddd7166561f862054a54a82fa49bde1b8/candle-core/src/tensor.rs), MIT OR Apache-2.0; `matmul`, `broadcast_matmul`, `scatter_add`, `gather`, `index_select` | Checked exhaustive logical unit estimates in `aixr-typed-graph/src/work.rs`, graph/Runtime admission and native C rejection before worker creation; exact I64 and independent i128 fixture. Source inspection, not external typed scheduler parity. |
| Affine normalization and extrema adjoints | [PyTorch v2.8.0 derivatives](https://github.com/pytorch/pytorch/blob/ba56102387ef21a3b04b357e5b183d48f0afefc7/tools/autograd/derivatives.yaml), BSD-style; maximum/minimum/clamp/native_layer_norm; [layer norm CPU frame](https://github.com/pytorch/pytorch/blob/ba56102387ef21a3b04b357e5b183d48f0afefc7/aten/src/ATen/native/cpu/layer_norm_kernel.cpp), `layer_norm_backward_frame` | Native `aixr-autograd/src/norm.rs`, Tape and graph lowering. 126 independent norm partials, max F64 abs 4.32e-11, F32/mixed 7.728e-8. 350-step actual native SGD 0.863665→1.01461e-19 MSE and 250 exact checkpoint replay steps. Source-only PyTorch comparison; degenerate clamp is treated as constant with zero VJP, extrema NaN policy explicit. |
| Native device buffer reuse | [ggml Vulkan](https://github.com/ggml-org/ggml/blob/f60c9ab38a8d62bbc237960727709361c9bbb0fe/src/ggml-vulkan/ggml-vulkan.cpp), MIT; `ggml_vk_preallocate_buffers`, `ggml_vk_synchronize`; [allocation/bind](https://github.com/ggml-org/ggml/blob/f60c9ab38a8d62bbc237960727709361c9bbb0fe/src/ggml-vulkan/ggml-vulkan-buffers.cpp), `ggml_vk_find_memory_properties`, `ggml_vk_create_buffer` | Strict actual `aixr-vulkan/src/device_pool.rs` allocation reuse. 18 native software matmuls, 210 exact F64 oracle outputs, 7 real device allocations/404 charged bytes, 65 hits, purge zero; actual handle equality and disjoint live aliases. No suballocation or hardware claim. |
| Persistent staging cache | [wgpu staging belt](https://github.com/gfx-rs/wgpu/blob/832efa0afa144ebb51841cc1ab7daf226b8faf6d/wgpu/src/util/belt.rs), MIT OR Apache-2.0; `StagingBelt::allocate/finish/recall` | Native whole SRC/DST buffers with fence completion and actual allocation ledger, exposed through graph/Runtime/pipeline. Separate caches, purge/re-admission and measured driver backing. Different allocation model, no external runtime parity. |
| Cooperative multi-sequence generation | [llama.cpp server context](https://github.com/ggml-org/llama.cpp/blob/6ea86e84164929ef675bc0dbbfaef131f9117427/tools/server/server-context.cpp), MIT; `server_slot::handle_last_sampled_token`, `update_slots` | Native `aixr-text-session/src/scheduler.rs`, independent decoder KV/RNG, dynamic reservations, FIFO tick and native C ABI. 320 dynamic operations with 243,201 exact logit comparisons plus 18,648 exact solo-session comparisons. No fused batch or actual upstream logits claim. |
| Vector and broadcast matmul VJP | [Candle backprop](https://github.com/huggingface/candle/blob/e3e84bdddd7166561f862054a54a82fa49bde1b8/candle-core/src/backprop.rs#L459), MIT OR Apache-2.0; Matmul VJP and broadcast reduction; PyTorch Matmul derivative dispatch above | Native Tape/vector promotion and two native contractions with reduced broadcast adjoints. 27 workloads, 1,194 exact analytic gradient partials, finite-difference max 1.88e-10; 170 native SGD steps MSE 4.773333333→0, 110 byte-identical checkpoint replay. Reverse expansion admission checked before gradient allocation. Source-only comparison. |
| Prepared CPU shape coverage | [Candle tensor matmul/reduce](https://github.com/huggingface/candle/blob/e3e84bdddd7166561f862054a54a82fa49bde1b8/candle-core/src/tensor.rs), MIT OR Apache-2.0; [ggml matmul and reduction dispatch](https://github.com/ggml-org/ggml/tree/f60c9ab38a8d62bbc237960727709361c9bbb0fe/src/ggml-cpu), MIT | Persistent checked native indexed layouts in `aixr-cpu-executor` and `aixr-execution-plan`. 24 matmul/28 reduction cases with 3,848 exact independent results across prepared workers, serial arena and ordinary graph; actual `verify-parallel` CLI. Shape/layout limits are explicit, no upstream performance claim. |
| Common typed asynchronous dispatcher | [ORT InferenceSession::RunAsync](https://github.com/microsoft/onnxruntime/blob/f217402897f40ebba457e2421bc0a4702771968e/onnxruntime/core/session/inference_session.cc#L2954), MIT, callback through actual Run | Shared native float/Vulkan and typed CPU queue, bounded ownership and result slots, six-type C API. Actual ORT 1.22.0 C RunAsync four I64/Bool jobs, 32 exact values including INT64_MIN/MAX and >2^53. Native C pthread cancellation/wait+shared quota checks; no callback or provider compatibility claim. |

## W15: independently audited source gaps and actual reference execution

The [competitive audit](COMPETITOR_GAPS.md) records 150 individually
ranked acceptance entries across nine related scopes, with actual pinned
source paths, functions and license boundaries. It separates the native
subset from the remaining engineering work and from hardware qualification.
The [catalog JSON](competitive-audit/catalog.json) preserves IDs and
priority/intensity, not an invented percentage.

W15 extends actual reference execution beyond previous matrix fixtures:
the official pinned CPU llama.cpp library executed the same two original
standard Llama token-ID GGUF files, tied and untied, as the native
AixrTensor dense/compact code. 216 compared logits passed with maximum
absolute difference 1.192092895508e-7, independent positional math and
native dense/compact exact. Official ORT 1.22.0 CPU actual opset-13
reduction/Clip/Max/Min fixture yielded 82 same-model compared values,
F32 maximum independent difference 8.71615037923e-8 and F64 exact.

New verified native paths (details in [W15 milestone](MILESTONE_15.md))
include strict integer-only I32/U8/Bool software Vulkan arithmetic,
comparison and ordered reductions; physical VkDeviceMemory shared
blocks and per-lease accounting; persistent optimized native CPU
prepared graph; actual measured CPU topology profile; checked formula
SSA to native typed Runtime; weighted microbatch native GraphGrad
AdamW; exact six-dtype CPU copy-only DLPack interop. Each source
comparison remains bounded to its stated fixture. Physical GPU,
arbitrary checkpoint/tokenizer compatibility, fused device event DAG
and general reference performance equivalence are not inferred.

## W16: extended actual references

- [Model and vocabulary](W16_MODELS.md): pinned llama.cpp CPU exact
  5,880 token sequences, 54,214 IDs and 1,574 piece-byte comparisons
  across generated SPM/GPT-2/Llama3/Qwen2 vocabulary fixtures. Qwen2
  compact full/incremental 216 reference logits maximum absolute error
  2.0862e-7; standard-family C paths 952 logits max 1.1921e-7.
- [Native math/training](W16_MATH_AND_TRAINING.md): actual LAPACK
  3.12.1 across 432 rectangular/rank-deficient cases, singular values
  scaled error 4.885e-15, QR diagonal 8.882e-16 and minimum-norm relative
  error 1.610e-13; separate independent reconstruction/orthogonality.
- [Native graph/formula and ONNX](W16_FORMULA_GRAPH_ONNX.md): real
  official ONNX Runtime 1.22.0 matches 252 expanded-opset13 F32/F64
  outputs exactly; independent formula math/gradients and pass parity.
- [Native CPU](CPU_W16.md): actual prepared C runtime and ORT same-input
  12 exact outputs; native retained compact and tuned kernel measurements
  must not be confused with an external speed comparison.
- [DLPack](W16_DLPACK_BORROWED.md): exact official header native
  CPU foreign pointer and read-only ownership semantics, no writable
  Rust tensor exposure or GPU pointer import.
- [Native Vulkan events](W16_NATIVE_EVENTS.md) and
  [typed GPU runtime](W16_TYPED_GPU.md): actual driver software device
  arithmetic, resource leases, pressure and explicit native submission;
  these are not matched external GPU or physical hardware tests.

## W17: extended reference-backed native execution

- [Model families and K blocks](W17_MODELS.md): actual pinned llama.cpp
  Qwen3 and Gemma1 explicit compatibility mode, actual GGML K2–K6/K8
  dequantization 32,256 exact decoded bits; six packed-vs-native-dense
  logical model comparisons, actual decoded F32 and packed reference
  with separately specified activation quantization tolerances. Actual
  same-input ragged batch and prefix cache reuse, no production model
  or physical GPU inference claim.
- [Mixed CPU runtime](W17_CPU_MIXED_RUNTIME.md): actual same-process
  ORT1.22 and 2,145 exact dyadic values, retained per-channel affine
  storage and measured algorithm/worker choices. Native compressed
  path was slower than decoded ORT for that measured case.
- [Typed ONNX, derivative and sparse graphs](W17_GRAPH_ONNX_SPARSE.md):
  actual pinned ORT1.22 1,026 dynamic and 12 control-flow scalar outputs,
  native JVP/VJP independent finite differences (35 scalars, maximum
  1.130278e-9), pattern-preserving sparse gradients.
- [Training and distributed CPU](W17_TRAINING_DISTRIBUTED.md): actual
  half/BF16 storage/adjoints with F32 master, independent numerical
  update math, native rank processes over bounded TCP loopback and
  exact checkpoint parity; no inter-machine/physical accelerator claim.
- [Native fence](W17_NATIVE_FENCE_RUNTIME.md), [typed storage](W17_TYPED_STORAGE_LAYOUT.md)
  and [CPU memory tiers](W17_CPU_MEMORY_TIERS.md): actual software
  Vulkan, native fences and physical allocation ledgers, typed packed
  devices and explicit CPU disk spill/recompute. Distinguish software
  native proof from physical GPU/driver/transport throughput.

## W18: compiler, quantization, interchange and indexing

See [W18 integrated qualification](MILESTONE_18.md) for exact individual
reference fixtures, native results and limits. Actual pinned ORT includes
shared constant packs, hierarchy kernel outputs, dynamic reductions and
scatter (with independently verified reference empty-path divergences),
region control-flow and 10,524 exact QDQ scalars. Actual pinned GGML
decodes 94,208 independent native encoded block values bit exactly;
llama.cpp compares native converted and logically decoded models, exported
SafeTensors model weights and sampler candidate probabilities. Different
packed activation precision is reported separately, including the initial
BF16 strict comparison failure. Official DLPack header C consumers,
native ASan and C ASan/UBSan execute actual wide and compact representations,
ownership/extent checks and bounded malformed corpus; LSan and Windows
native C execution are separate gates. Native Vulkan integer and sparse
kernels execute on an actual software adapter, not physical GPU hardware.

## W19: advanced native model, provider, lifetime and ABI evidence

See [W19 milestone](MILESTONE_19.md) and per-path evidence for actual
ORT provider/typed device/branch PRE, 4,928 actual advanced llama.cpp
same-file logits, native GPU dense/decoded logical model comparison,
118,784 exact new low-bit GGML decoded values, actual native driver
resource experiments and eight compiled C ABI libraries. Separate
packed activation precision differences, software adapter identity,
finite differences, exact ownership and external source-only findings
are retained. Physical GPU and actual Windows C qualification are not
inferred from software or cross-target compilation.

## W20 additional actual reference gates

[W20 milestone](MILESTONE_20.md) records actual unmodified pretrained llama.cpp, real tokenizer/chat, seven new GGML IQ grids, actual GGML SSM, resident F32 typed Vulkan and same-file ORT, native independent external Vulkan runtime and C ABI. Source-only comparisons for JAX/IREE/Triton/TensorStore/MLIR/vLLM are separately labeled and independently verified; they do not constitute external runtime parity or generalized speedup.

## W21 actual external reference additions

[W21 milestone](MILESTONE_21.md) adds actual native oneDNN 3.7.2 compact integer/BF16/affine/block dots, real SmolVLM vision/language logical decoded reference, captured pretrained TinyStories, real native GGUF adapter reference, real F64 typed ONNX, native functional transformed mask same-file reference and actual GridSample/Resize ORT, native C/plugin/Windows ABI evidence. Strict logical decoded versus same-packed activation results are separately labeled. No physical hardware or universal speed equivalence is inferred.
