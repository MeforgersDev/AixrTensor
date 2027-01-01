# Competitive source audit and implementation backlog

Baseline: AixrTensor `1f0b81c0c6bb8b548da41a87a7d084a4efa3d612` (W14),
110,267 raw native Rust/GLSL lines, 781 regular + 114 actual software Vulkan
tests, W14 GitHub CI 4/4. The comparison is a **selected engineering
capability catalog**, not a claim of total feature equivalence to all
external projects. Source inspection, actual external execution, native
independent math, software device execution and physical device
qualification are distinct evidence levels.

## Priority and intensity

Priority P0 = core correctness, ownership, or admission before widening
execution; P1 = important performance/runtime coverage; P2 = ecosystem
and scale; P3 = specialized completeness. Intensity is a relative
engineering judgment, not elapsed time or a promise of LOC: S (1)
focused change with bounded tests; M (3) one subsystem or several kernels;
L (8) cross-crate integration and conformance; XL (20) multi-backend,
larger architecture or hardware/system qualification. A large gap may
be split into separately verified slices. Status means **baseline**
coverage: native-tested subset, partial, or missing. Physical GPU status
is separately NOT_RUN. Unimplemented requirements remain open after
partial slices; no percentage based on superficial feature names.

## Reference source revisions

The following exact source revisions were read during this audit.
License notices are those of the cited repositories/files. No competitor
implementation was copied into AixrTensor.

| ID | Repository / pinned commit | License |
|---|---|---|
| R-ORT | [microsoft/onnxruntime](https://github.com/microsoft/onnxruntime/tree/f217402897f40ebba457e2421bc0a4702771968e) | MIT |
| R-PT | [pytorch/pytorch](https://github.com/pytorch/pytorch/tree/ba56102387ef21a3b04b357e5b183d48f0afefc7) | BSD-style, per-file notices |
| R-DNN | [oneapi-src/oneDNN](https://github.com/oneapi-src/oneDNN/tree/ff343c9b5ae692e7acae153328f74292cd8ecc4d) | Apache-2.0 |
| R-OV | [openvinotoolkit/openvino](https://github.com/openvinotoolkit/openvino/tree/84287e3261e297c55e762254f625b16387c482fc) | Apache-2.0 |
| R-NCCL | [NVIDIA/nccl](https://github.com/NVIDIA/nccl/tree/351f33fd087e0c4d0cfb99f1c61dc13da7996c28) | Apache-2.0 with retained BSD/per-file notices |
| R-TVM | [apache/tvm](https://github.com/apache/tvm/tree/51f2ced92f55aff18992ccfbe8c76834e5c4aa4c) | Apache-2.0 |

## Cross-cutting capability rows

Each row names the real reference function and current native path,
instead of crediting mere API names. Some rows are related; they are
separate acceptance work, not additive counts of external source code.

| ID | Capability / reference code | Current AixrTensor path & baseline status | Priority / intensity | Concrete acceptance gate |
|---|---|---|---|---|
| G01 | Blocked/padded layout descriptors, R-DNN `src/common/memory_desc_wrapper.hpp::span,size,is_dense` | `aixr-core` checked contiguous/strided views; `aixr-cpu-opt` private packed layouts; partial | P0 / XL | One owned dtype/device/layout/storage descriptor, checked byte span for padded/blocked/zero-stride and explicit materialization, alias and copy tests. |
| G02 | Primitive descriptor/compiled operation cache, R-DNN `src/common/primitive_cache.cpp::primitive_cache_t::get_or_create` | Prepared CPU and persistent Vulkan plans, no common cross-dtype executable cache; partial | P1 / L | Keyed by op, shape/stride/dtype, precision, device/driver and algorithm; bounded bytes, safe concurrent hit/evict, stale identity rejection. |
| G03 | Primitive attributes and post-ops, R-DNN `primitive_attr.hpp::set_post_ops,scales_,zero_points_` | CPU GEMM epilogue and graph passes; distinct packed paths; partial | P1 / L | Native fused bias+activation+scale with checked semantics and one RHS pack, same-input independent math, actual allocation/dispatch counters. |
| G04 | Allocator best-fit/coalesce, R-ORT `onnxruntime/core/framework/bfc_arena.cc::AllocateRawInternal,FreeAndMaybeCoalesce,Shrink` | Host pool plus whole device buffer caches; partial | P0 / XL | True device-memory suballocation with alignment/type, fragmentation and eviction; cross-pool pressure coordination, dedicated allocations and in-flight ownership. |
| G05 | Provider graph partition, R-ORT `onnxruntime/core/framework/graph_partitioner.cc::GraphPartitioner::Partition,GetCapability,Compile` | Explicit strict partition and real pipeline; six-type graph and packed paths separate; partial | P0 / XL | One capability registry including type/layout/shape and resource effects; multi-op regions, explicit boundary conversions/transfers, error trace and same graph execution. |
| G06 | Pass manager ordering, R-ORT `onnxruntime/core/optimizer/graph_transformer_mgr.cc::Register,ApplyTransformers,SetSteps` | `aixr-opt` individual deterministic transforms, static/dynamic dialects; partial | P1 / L | Versioned pass pipeline, convergence/iteration budgets, verification after pass, before/after exact output and resource deltas. |
| G07 | Graph group fusion, R-TVM `src/relax/transform/fuse_ops.cc::FuseOps` | Existing rewrite fusion and optimized kernel helpers; partial | P1 / XL | Fused typed executable IR for actual supported kernels, no intermediate host round trip; native execution and numerical/dispatch/memory proof. |
| G08 | Dynamic-size liveness, R-TVM `src/relax/transform/static_plan_block_memory.cc::StaticPlanBlockMemory,TokenAllocatorMixed::Alloc/Release` | Static host arena, typed symbolic specialization; partial | P1 / L | Reusable shape-specialized allocation plan, bounded dynamic dimensions/aliases and cross-run safe reuse with actual allocation counters. |
| G09 | Native CPU placement/NUMA, R-OV `src/inference/src/dev/threading/cpu_streams_executor.cpp::CPUStreamsExecutor::get_numa_node_id,get_socket_id,execute,run` | Persistent bounded FIFO workers, no socket/NUMA reservation or affinity; partial | P1 / L | Optional verified CPU topology and placement, per-stream budgets, worker shutdown/cancel and actual same-host performance. |
| G10 | Async infer request/callback, R-OV `src/inference/include/openvino/runtime/infer_request.hpp::start_async,wait_for,set_callback,cancel` | Shared runtime typed/float jobs, native device dispatch itself synchronous; partial | P0 / XL | Actual native timeline/fence async submissions; event dependencies and lease ownership through callback/poll. Cancel drains, device loss releases only after safety established. |
| G11 | Physical interconnect identification, R-NCCL `src/graph/topo.cc::ncclTopoGetSystem,ncclTopoGetSystemFromXml` | `aixr-plan/topology.rs` measured or synthetic directed route inputs; partial | P1 / XL | Actual device UUID/driver/link measurements with provenance and freshness; directed size buckets, distinguish host staging, no inferred physical P2P. |
| G12 | Collective all-reduce, R-NCCL `src/collectives.cc::ncclAllReduce`; R-PT `ProcessGroupNCCL::allreduce` | Native transfers only; missing real collective execution | P2 / XL | Actual rank-scoped native CPU collective first, then physical multi-device qualified all-reduce; exact independent reduce, duplicate/timeout/failure tests. |
| G13 | All-gather, reduce-scatter and broadcast, R-NCCL `ncclAllGather,ncclReduceScatter,ncclBroadcast` | No native collective kernel or distributed rank group; missing | P2 / XL | Explicit split/concat/reduce contracts, checked rank sizes/types, event lifetime and native parity across participants. |
| G14 | Point-to-point and asynchronous completion, R-NCCL `ncclSend,ncclRecv`, R-PT `WorkNCCL::wait` | Distinct logical-context host staging and local copy; partial | P2 / XL | Bounded real transport with sequence/ownership, timeout/abort, no deadlock; physical or network qualification separate. |
| G15 | AMP loss scaling, R-PT `torch/amp/grad_scaler.py::GradScaler.scale,unscale_,step,update` | F16/BF16 storage and native compact forward kernels, F32/F64 autodiff, F64 trainer; missing integrated mixed-precision loss scaling | P1 / L | Explicit scale/unscale, finite-check skips the entire update, backoff/growth, master weights, exact checkpoint of scaler/optimizer, real training parity. |
| G16 | Sparse indexed coalescing and sparse-dense op family, R-PT `aten/src/ATen/native/sparse/SparseTensorMath.cpp::coalesce_`, sparse addmm/mm ops | `aixr-sparse` canonical finite COO/CSR native F32/F64; partial | P2 / L | Native shape-checked batched/block formats, sparse graph dispatch and gradients, independent exact finite oracle, no silent densification. |
| G17 | Sparse accelerator and quantized sparse execution, R-PT sparse operator family; R-DNN blocked descriptors | Native CPU sparse, separate compact/quantized dense GPU; missing integrated GPU sparse | P2 / XL | Capability-specific actual native sparse kernels (CSR/block), peak measured memory lower than dense on matching data, strict unsupported sparse formats. |
| G18 | Mixed precision quant attributes, R-DNN `primitive_attr.hpp::scales_,zero_points_,post_ops_` | `aixr-precision` F16/BF16 and `aixr-quant` symmetric Q4/Q8; partial | P1 / L | Common storage/accumulation/precision policy with asymmetric/per-channel calibration and explicit scale metadata, actual error/bytes/latency. |
| G19 | ONNX provider execution and optimizer coverage, R-ORT `GraphPartitioner::Partition`, `GraphTransformerManager::ApplyTransformers` | `aixr-onnx` opset-13 static float subset only; partial | P1 / XL | Expand typed/dynamic/control-flow operator support individually with actual official ORT fixtures; explicit schema/version support; bounded shape and data parsing. |
| G20 | Actual hardware-aware kernel profile calibration, R-OV execution streams; R-NCCL topo discovery; R-DNN descriptor/cache key | `aixr-bench` native measured conformance and `aixr-plan` analytical profile inputs not connected at baseline; partial | P1 / M | Actual conformance-gated per-shape CPU profile observations feed freshness/identity-checked scheduling, retain raw samples, distinct cold/warm scope; GPU transfer/physical profiles separate. |

Additional subsystem-specific rows follow. The above gaps do not all
require an implementation identical to their external reference; the
requirements describe native functionality and truthful acceptance.

## Numerical, interop and remaining system gates

Further exact sources read:
[R-DLP](https://github.com/dmlc/dlpack/blob/6eca9e643fcf7e870b7a1c99ee7fb166c5c2c459/include/dlpack/dlpack.h)
(DLPack, Apache-2.0), and
[R-LAPACK](https://github.com/Reference-LAPACK/lapack/tree/6ec7f2bc4ecf4c4a93496aa2fa519575bc0e39ca)
v3.12.1 (BSD-style license). These reference external interfaces and
numerical routines, not dependencies of the native library.

| ID | Capability / reference code | Current AixrTensor path & baseline status | Priority / intensity | Concrete acceptance gate |
|---|---|---|---|---|
| G21 | Foreign-memory borrowing and ownership, R-DLP `DLManagedTensorVersioned`, deleter, `DLPACK_FLAG_BITMASK_IS_COPIED` | `aixr-dlpack` actual F32/F64 CPU copy-only, explicitly correct ownership; partial | P1 / L | Read-only zero-copy ownership with producer-deleter lifetime, explicit stride/offset and alias safety, actual foreign consumer; copy flag correct; no arbitrary pointer provenance claims. |
| G22 | Device interop, R-DLP `DLDeviceType::kDLVulkan,kDLROCM`, device and stream synchronization contract | Strict native Vulkan plus copy-only CPU DLPack; missing compatible device-backed interop | P2 / XL | Explicit device handle/fence/stream ownership for compatible external runtime, no host-copy disguised as zero-copy; reject unsupported device handle formats. |
| G23 | Stable singular-value decomposition, R-LAPACK `SRC/dgesvd.f::DGESVD` | `aixr-linalg` F64 LU, Cholesky, QR, `aixr-iterative` symmetric Jacobi eigensolver; missing native general rectangular SVD | P2 / L | Native rank-/shape-aware stable SVD, scaled extreme values, repeated singular values, orthogonality/residual parity against actual LAPACK; no performance claim. |
| G24 | Column-pivoted QR, R-LAPACK `SRC/dgeqp3.f::DGEQP3` | Unpivoted thin Householder QR, partial | P2 / M | Deterministic checked pivoting, norm updates, rank threshold, permutation reconstruction/orthogonality, actual matched reference. |
| G25 | Rank-deficient least squares, R-LAPACK `SRC/dgelsd.f::DGELSD` | Full-column-rank overdetermined QR least squares, singular rejection; partial | P2 / L | Native minimum-norm rank-deficient/underdetermined solve, independent residual and singular thresholds, actual matched numerical reference. |
| G26 | Memory pressure/arena recycling beyond buffers, R-ORT `BFCArena::Shrink,FreeAndMaybeCoalesce` and R-TVM storage-token liveness | Real host/device cache and activation replay; no unified host/device spill planner; partial | P1 / XL | Explicit budgeted eviction/recompute and optional disk tier with checked serialization/lifetime/atomic failure; actual resident/free/pending/spilled bytes; no silent fallback. |
| G27 | Multiple backend devices/providers, R-ORT provider capabilities and R-OV infer request | Strict CPU/Vulkan only, no native CUDA/SYCL/Metal devices; partial | P2 / XL | Individual capability-specific actual kernels, device enumeration and transfer; unsupported backend fails; hardware qualification on each provider separately. |
| G28 | Interchange ABI resource boundaries, R-DLP managed ownership, R-OV infer request lifetime | Actual Linux C ABI and cross-platform Rust CI, native Windows C harness not yet verified; partial | P0 / L | Versioned ABI size/layout/export tests, sanitizer/FFI and bounded parser fuzz, actual Windows compiler and caller; no physical GPU qualification inferred. |

### G20 implementation slice

W15 connects actual `aixr-bench::measure_cpu_profile` to the existing
`aixr-plan` measured-only placement policy. Warm and fresh-input first-call
samples are measured on a real native CPU operation, independent F64
conformance passes before timing and each timed output is bitwise checked.
The resulting exact shape/dtype key, timestamp, device fingerprint and
sample count are consumed by the existing scheduler; stale evidence is
rejected. Fresh-input timings do not imply hardware-cache flushing.
Conservative scratch is a supplied budget rather than RSS. Native GPU
measurement integration, physical directed transfer calibration and
hardware topology discovery remain separate gates.

## Domain inventories

The baseline audit contains 140 individually identifiable primary acceptance
rows across nine related scopes (plus 10 separately specified formula
opcode subrows, 150 entries in all), each with a reference source, existing
coverage or missing behavior, an engineering priority/intensity and
an executable acceptance condition. Cross-cutting rows can overlap
domain-level rows; counts are the number of audited requirements, not
a claim of 124 mutually independent features or a percentage of
competitor equivalence.

| Scope | Rows | Detailed audit |
|---|---:|---|
| Cross-cutting runtime, interoperability and numerical systems | 28 | G01–G28 above |
| Native CPU optimized execution | 16 | [C01–C16](competitive-audit/cpu.md) |
| Vulkan device memory / ownership | 17 | [D01–D17](competitive-audit/device-memory.md) |
| Typed GPU operators / dtype capabilities | 14 | [TG01–TG14](competitive-audit/typed-gpu.md) |
| Native formula, graph IR and compiler optimization | 16 + 10 opcode subrows | [GF01–GF16](competitive-audit/graph-formula.md) |
| Native model, tokenizer and decoder coverage | 20 | [M01–M20](competitive-audit/models.md) |
| Native training/autograd/optimizer runtime | 13 | [T01–T13](competitive-audit/training.md) |
| ONNX static import coverage | 8 | [ONX01–ONX08](competitive-audit/onnx.md) |
| Native typed DLPack interoperability | 8 | [DL01–DL08](competitive-audit/dlpack.md) |

The implementation sequence is P0 resource and mathematical contracts
first, P1 performance and native operator families second, P2/P3 ecosystem
and specialized features after their dependencies. Within a priority,
separate independently testable M/L slices are preferred to an untestable
XL monolith. Mark only the concrete verified slice closed; a hardware,
shape/dtype or compatibility gate left out of that slice remains open.

### Intensity distribution and structured catalog

Across 150 audit entries (including the 10 opcode subrows), 147 carry
priority/intensity and three already-bounded opcode subrows are marked
complete. Upper intensity is used where the audit gives a range (M–L or
L–XL). The estimated distribution is 3 S / 45 M / 59 L / 40 XL;
priority distribution is 56 P0 / 72 P1 / 19 P2. These are overlapping
engineering acceptance entries, including partially implemented features,
not unique open bugs or a summed implementation effort. The
[machine-readable catalog](competitive-audit/catalog.json) retains each
ID, baseline, source-linked audit file, rank and acceptance requirement.

### Dependency ordering across related rows

- Native tensor/storage descriptors (G01, TG01/TG06) and allocation/lease
  contracts (G04, D01–D17) precede safe provider dispatch (G05/GF14/TG04)
  and native device concurrency (G10/TG13). Separate host-dispatch queues
  do not prove device event graphs.
- CPU pack ownership and shape-specialized plans (G02/G03/G08, C01–C16)
  precede autotuning (C15/G20). Measured profile data must not override
  arithmetic correctness or memory budgets.
- Formula IR and operator capability (G06/G07, GF01–GF16 and subrows)
  precede backend lowering of formula derivatives (GF15), optimizer fusion
  and wider imported ONNX subgraphs (G19).
- Model geometry, tokenizer and tensor-format conformance (M01–M20) precede
  full upstream model logits and generation claims; model support does not
  establish batched GPU decoding, text preprocessing or training support.
- Native graph optimizer state (T01–T13) precedes AMP loss scaling (G15)
  and distributed gradient aggregation (G12–G14), whose physical device
  and transport qualification are independent.
- DLPack/FFI (G21/G22/G28) must preserve exact storage representation,
  ownership and explicit backend capability before adding native
  accelerator memory sharing. A correct copy-only interface is not zero-copy.

No task is closed solely because a reference API is named or a file
exists. Retain independent arithmetic, actual native execution and
reference-specific qualification as separate evidence.

### G04/TG01 cross-component qualification

The integrated W15 native software-device test
`vulkan_typed_suballocation::exact_typed_dispatch_reuses_shared_device_blocks_and_retired_leases`
uses the actual shared-block allocator for I32/Bool resident shaders.
Values retain high integer bits beyond F32 representation, broadcast
and comparison match independent widened host arithmetic, checked
overflow returns an error, wrapping produces INT32_MIN, and retired
blocks preserve live aliases through purge. Repeated execution
verified native reuse (66 existing-block slice placements in the
fixture) and final purge returned block backing and live slices to zero.
No physical device speed or asynchronous queue claim.

## W16 qualification against the frozen W15 catalog

The [qualification record](competitive-audit/qualification.json) fixes the
150-entry catalog and its original relative complexity scale (S=1, M=3,
L=8, XL=20) at W15. Nineteen bounded entries (56 points) were already
satisfied; 131 entries (1,354 points) were conservatively open. After the
native W16 verification, 33 additional bounded acceptance entries (206
points) have qualifying evidence, with 98 entries / 1,148 index points
remaining. These overlapping weights are an engineering index, not
person-hours, feature equivalence, or a measured percentage of all
competitor functionality. Partial implementation does not close a row.
The interim half-index milestone is 677 qualified points (471 more after
this milestone). Physical hardware qualifications remain separate.

Evidence is linked per row in the qualification record and in
[W16 milestone](MILESTONE_16.md); related open gates remain explicit.

## W17 qualification

The fixed W15 [qualification record](competitive-audit/qualification.json)
now has 69 newly satisfied bounded acceptance rows (630 accumulated
relative-index points of the original 1,354 open points, 46.5%). W17 adds
36 rows / 424 points; 62 rows / 724 points remain, and 47 more points
are necessary for the interim half-index milestone. These are overlapping
engineering acceptance entries, not hours or total competitor parity.
See [W17 milestone](MILESTONE_17.md) and linked per-row technical evidence.
The denominator and original criteria have not changed.

## W18 qualification: interim half-index milestone exceeded

The frozen W15 [qualification record](competitive-audit/qualification.json)
now records 97 newly satisfied bounded rows and 857 accumulated points
of the original 1,354 open points (63.3%). W18 adds 28 entries / 227
points. The half-index milestone (677) is exceeded by 180 points;
34 open entries / 497 points remain. This is a relative engineering
acceptance index, not measured work-hours or a claim of competitor
feature equivalence. Original catalog and acceptance criteria are unchanged.
See [W18 native conformance](MILESTONE_18.md) and per-entry evidence.

## W19 qualification and expanded source audit

The frozen W15 [qualification record](competitive-audit/qualification.json)
now records 115/131 baseline-open acceptance entries and 1,116/1,354
relative points (82.4%). W19 closes 18 bounded entries / 259 points;
16 entries / 238 points remain, predominantly physical/provider/ISA/ABI
qualification and broader model/quant/tokenizer coverage. The original
denominator remains unchanged.

The [expanded source audit](competitive-audit/EXPANSION_W19.md) examines
seven additional repositories (JAX, MLX, tinygrad, vLLM, IREE, Triton and
TensorStore) and deeper source-backed scope from other reference projects.
The [consolidated index](competitive-audit/expanded-qualification-w19.json)
contains 41 distinct additional entries / 553 points after duplicate
cross-linking. Three bounded entries / 26 points are already verified;
38 entries / 527 points remain, including partial native vmap and
compute profiling. These are engineering acceptance weights, not hours or
an exhaustive competitor equivalence score. See [W19](MILESTONE_19.md).

## W20 verified acceptance

[W20 milestone](MILESTONE_20.md) adds M01/M09/M11/G22 and 23 separately bounded expanded entries. The frozen [W15 qualification](competitive-audit/qualification.json) is 119/131 and 1184/1,354, with 12 open; [W20 expanded qualification](competitive-audit/expanded-qualification-w20.json) is 26/41, with 15 open. These are selected acceptance gates, not an exhaustive equivalence claim. Actual independent Vulkan exchange is software-qualified only; physical DL07 remains open.

## W21 verified acceptance and newly inspected ONNX scope

[W21 milestone](MILESTONE_21.md) closes two prior Windows ABI gates and 13 expanded gates. Frozen first index 121/131 and1195/1354; expanded 39/41 and525/553, two partial gates remain. [Third ONNX index](competitive-audit/onnx-extension-w21.json) identifies ten distinct operator/importer acceptance gates, including two verified partial native CPU spatial slices, no retroactive denominator change.
