# Infrastructure acceptance and remaining integration matrix

This document tracks functional coverage rather than treating source line
count as proof of completeness. A listed native implementation is a bounded,
tested subset, not equivalence to a mature external framework. Code review,
independent math, external runtime parity, software device execution,
physical hardware qualification and release CI are separate gates.

## Current native path and the next integration gates

| Subsystem | Existing execution path | Required next gate |
|---|---|---|
| Tensor storage and type system | Checked F32/F64 core, immutable strided views; native six-dtype typed CPU graphs, N-dimensional integer matmul and indexed scatter/gather; typed sessions and bounded asynchronous typed jobs owned by common Runtime; native I32/U8/Bool software Vulkan words and compact formats separately | Unify dtype/storage descriptors and operation dispatch contracts across CPU/GPU, exact promotion/cast/indexing and alias/lifetime semantics |
| CPU math | Native scalar, blocked/SIMD, opt-in packed GEMM, sparse/linalg/FFT; native prepared arena/worker backend, actual retained packed-RHS CPU dispatch and four-row AVX2 microtile | Extend multi-level packed-kernel selection, dtype/ISA portfolios and autotuning; measure same-input end-to-end workload and remain within precision/worker/workspace budgets |
| Vulkan device lifetime | Actual persistent runtime contexts, UUID identity, resident resources, reusable clones, shader/transfer counters, checked native buffer-allocation ledger and opt-in whole-buffer caches or actual aligned shared VkDeviceMemory blocks exposed through persistent graph/runtime/pipeline | Shared-block tuning, cross-pool pressure coordination and true asynchronous device-specific event dependencies, asynchronous submission/event dependencies, device loss and cleanup conformance |
| Transfer | Same logical device copy, distinct logical-context explicit host staging; no fake P2P | Concurrent host/device allocation caps, cross-device dependency event lifecycle, actual physical multi-GPU topology/profile; report staged versus direct route and peer support separately |
| Graph IR | Validated static graph, native resident indexing/views and spatial kernels, machine-readable strict capability registry (44 of 44 operation names with bounded shapes), six-dtype typed dialect, symbolic specialization, packed dialect, checked Formula SSA to reusable native typed graph Runtime and independent oracle | One typed execution IR with clear resource/mutation/effect model, explicit dtype/backend/shape constraints; lower dynamic/compact/quantized graph into the same planner; compile and execute observed operations |
| Graph runtime | Native CPU graph and typed CPU jobs, separate strict native I32/U8/Bool Vulkan graph and persistent float/compact Vulkan graph sessions in common bounded runtime dispatch, opt-in prepared CPU arena+worker path, explicit placement planner and native heterogeneous pipeline with bounded async dispatcher and C ABI | Extend native operation coverage and unify dtype/device allocation/counter ledger across cancellation and failure |
| Memory | Actual pooled byte buffers, checked host arena reuse and activation replay | Track real live/pending/free host/device blocks and staging over graph/session life; budgeted eviction/recompute and spill path with measured physical or logical bytes distinguished |
| Model formats | Checked SafeTensors, GGUF subset incl opt-in standard Llama token IDs, ONNX opset13 bounded float reductions and clamp, direct compact GGUF matvec | Wider safe supported operators/types, bounded GGUF metadata+tokenizer+weights load; official model checkpoints/licences and matched logits/token sequences, reject unsupported arch rather than guess |
| Decoder | Real single-sequence native custom and supported standard Llama token-ID full prefill/step/KV cache, direct borrowed compact weights, same-file text/tokenizer deterministic greedy and sampled generation with model-fingerprinted history replay and owned C text session ABI with cooperative FIFO token scheduling and independent KV/RNG budgets | Model family-specific metadata/rope/normalization contract, batched/ragged decode and context/KV budget, expand actual same-file upstream logits evidence beyond two tiny GQA fixtures, no model inference claim for unsupported checkpoints |
| Tokenizer | Explicit deterministic custom byte BPE GGUF vocabulary, byte fallback/special policy and checked same-file model bridge | Supported standard tokenizer family parity tests, proper normalization/pre-tokenization; no broad tokenizer compatibility claim |
| Training | Native first-order differentiation, 42 static graph operation names (including extrema/clamp, affine norms and broadcast matmul VJP) lowered to Tape with independent finite differences, dense/conv/recurrent/attention fixtures, bounded checkpoint/replay and sequential native training runtime checkpoint/resume, native graph weighted microbatch/AdamW and numerical HVP | Unified train graph, dtype/device-aware autograd, optimizer and parameter state lifetime, checkpoint resume parity and GPU gradient kernels; actual matched training workload |
| Precision | F16/BF16 compact storage, Q4/Q8 CPU+software Vulkan, direct GGUF decode/linear | Integrate precision planner into graph/device dispatch, calibrated tolerances/error, measured memory/throughput with matching inputs and models |
| C ABI and DLPack | Native C tensor, synchronous CPU graph and asynchronous float/typed CPU runtime C ABI, explicit six-dtype CPU copy-only DLPack | Stable versioned ABI, ownership and actual async device output/transfer across session, Windows C compiler harness, C API coverage of actual supported device/graph operations; no arbitrary pointer validity or zero-copy claim |
| Multi-device/distributed | Actual native CPU profile calibration integrated with topology cost, budget foundations and real software Vulkan transfer paths | Actual multi-device execution, collective correctness/timeout/failure handling and device-local allocations, physical qualification before speed claims |
| Benchmark and reference | Actual Candle, ggml, ORT, system LAPACK, tiktoken comparisons on documented subsets; expanded CPU shape-matched MatMul and native typed RunAsync parity; native independent formulas | Systematic test catalog with exact version/shape/dtype/layout/seed/tolerance/determinism, cold/warm timings and memory; compare production-size workloads on physical host/GPUs |
| Release | Versioned native workspace CI, both Linux and Windows CPU configurations, shader validation and software Vulkan | Sustained green CI, restricted parser fuzzing, sanitizer/FFI boundary acceptance, reproducible build/source manifest, physical device acceptance; release and main merge require separate approval |

## Completion order

1. Integrate actual existing paths into one native runtime contract rather
   than accumulating disconnected components: typed graph, memory, CPU pool,
   Vulkan context, admission, cancellation, C ABI and reference verification.
2. Fill measurable gaps in supported operators/dtypes, model loading and
   decoder/tokenizer, memory and scheduler with strict error behavior.
3. Add actual multi-device/async/native accelerator qualification and training
   support only with appropriate device and mathematical evidence.
4. Sustain external reference comparisons; a speed claim requires a matched
   workload and measured baseline. A source-level similarity is not parity.
5. Maintain a per-operator DType×layout×backend support matrix and release
   acceptance. Unsupported and NOT_RUN are explicit, not silent fallback.

The target for native source and test coverage is a minimum, not a ceiling.
Additional code is justified by these functional gaps, never by artificial
line quotas or copied upstream implementations.

The detailed [W15 competitive gap audit](COMPETITOR_GAPS.md) and
[machine-readable catalog](competitive-audit/catalog.json) break the
remaining scopes into ranked individual acceptance requirements. Scope
overlaps are deliberate; source names and effort estimates are not
counts of production-complete functions or performance equivalence.

## W16 verified extensions and still-open boundaries

W16 advances the paths above with actual single-queue native F32 event DAG
and graph CLI, mapped staging/driver budget/cross-pool reclaim, strict
capability-selective signed I64 and typed Runtime/C Vulkan routing, prepared
CPU tuning and post-ops, direct compact Q/half execution, checked formula
kernels/pass management, expanded static ONNX, standard Llama/Qwen2
tokenizer/model paths and native KV snapshots, transactional F32 master
training with loss scaling and compact projections, bounded indexed data
streaming, local CPU rank collectives, SVD/pivot QR/min-norm least squares
and explicit read-only foreign CPU DLPack no-copy. The older rows above are
historical W15 baselines; current results and remaining acceptance gates
are in [W16 milestone](MILESTONE_16.md) and
[qualification record](competitive-audit/qualification.json).
Device-wide typed async, general backend/IR integration, real half graph
training, production model coverage, distributed physical rank traffic,
writable/GPU zero-copy and Windows native C qualification are still open.

## W17 verified extensions

The older matrix is a historical W15 baseline. W17 extends actual
native fence Runtime/C with one-shot callbacks for supported F32 and
signed I32/I64 graphs, a bounded native F32 scheduling window with
last-consumer physical reuse, packed small-width Vulkan storage,
feature-selective I64/U64 and exact/round casts/scatter, a native
mixed-storage CPU graph and generation-safe weight cache, measured
affine calibration and explicit disk/recompute memory tier, actual
Qwen3/Gemma1 compact and K-block formats, paged prefix reuse and ragged
batching, typed/dynamic ONNX with bounded lazy If/Loop and actual
external parity, reusable native derivative graphs and sparse
pattern-preserving gradients, incremental grouped training, half/BF16
activation/adjoint storage, native DAG rematerialization and bounded
CPU process rank transport. See [W17 qualification](MILESTONE_17.md).
Remaining device-wide layout/effect/provider IR, full typed native
GPU event/operator coverage, wider model formats/families, actual
physical training/inference, interop and platform/fuzz/ABI gates are
not qualified merely by these native subsets.

## W18 verified extensions and remaining gates

W18 now has native bound shared CPU constants and primitive/scratch
admission, actual typed CSE/constant folding and guarded domain stop,
CPU unary fusion and checked owned storage effects, native parallel
integer reduction and widened tiled matmul, software Vulkan CSR/BSR
and I8 sparse chains, indexed and adaptive physical allocation ledgers
and direct C telemetry, dynamic ONNX reductions/scatter and bounded
region SSA, native calibrated GGUF conversion, mapped SafeTensors Llama,
constrained and speculative native sampling, and 17 native DLPack scalar
representations with provenance and actual C/sanitizer tests.
See [W18 milestone](MILESTONE_18.md) and the
[frozen acceptance record](competitive-audit/qualification.json).
The remaining 34 entries explicitly cover common layout/provider and
lifetime/codegen, cross-provider/physical transport and training, broader
ISA and allocator/resource capabilities, wider models and GPU model
execution, and complete device/exchange/ABI/platform qualification. No
physical hardware or full production framework claim is inferred.

## W19 verified native extensions

Actual unified owned layout and provider partition, native signed
window lifetime scheduling and vmap/JVP subset, shared module parameter
preparation, native mixed-resource allocation, relocation and external
opaque FD, AVX512 kernels and transfer timing, virtual offset allocator,
advanced transformer families/low-bit formats and per-layer KV,
resident native Vulkan inference/reverse-mode/AdamW and head LoRA,
official DLPack exchange and cross-ABI handle separation are verified
within [W19's bounded acceptance](MILESTONE_19.md). The original remaining
16 gates stay explicit in the [frozen record](competitive-audit/qualification.json).
The [separate expanded audit](competitive-audit/expanded-qualification-w19.json)
adds concrete broader engineering targets without retroactively claiming
prior full-framework parity.

## W20 verified native extensions

[W20 milestone](MILESTONE_20.md) covers actual persistent measured tuning, transactional multidimensional storage, continuous native decoding with preemption/prefix COW, native expert ranks, hybrid sequence state, native compiler transforms and artifact relocation, actual pretrained and real tokenization/chat, device timestamps/cache and independent raw Vulkan exchange, retained native ABI ownership/ports. [W20 expanded qualification](competitive-audit/expanded-qualification-w20.json) retains 15 open expanded criteria; frozen first index retains 12. Physical qualification and Windows cross-ABI verification remain explicit.

## W21 verified native extensions

[W21 milestone](MILESTONE_21.md) covers native typed Float64, compiled/generated/replay artifacts, external dynamic provider and mixed partition, masked batched errors, mutable region bufferization, compact SIMD, multimodal/hybrid predictor extensions, grouped adapters, native rank-group collectives and differentiable resample. First index 10 remaining, expanded 2 partial remaining; [additional source-inspected ONNX extension](competitive-audit/onnx-extension-w21.json) remains open.
