# CPU execution feature gaps (W15 source review)

Scope: W14 AixrTensor 1f0b81c0c6bb8b548da41a87a7d084a4efa3d612.
S = a local checked API/test package; M = several tightly related files;
L = backend/planner integration and broad conformance; XL = multiple
native architectures or device/runtime subsystems. Priority P0/P1/P2
is functional dependency/impact, rather than an invented race percentage.
This is a scoped source audit; it is not external full-runtime equivalence.

## Source inspected (local actual files)

- Candle `e3e84bdddd7166561f862054a54a82fa49bde1b8`, MIT OR Apache-2.0,
  `candle-core/src/cpu_backend/mod.rs` `impl Map2 for MatMul::f`
  (1453ff), `ab_skip`, native gemm crate stride parameters,
  F16/F32/F64 gate, explicit thread parallelism, invariant RHS batch fold;
  no mirrored LHS fold because destination layout would overlap.
- ONNX Runtime `f217402897f40ebba457e2421bc0a4702771968e`, MIT,
  `onnxruntime/core/providers/cpu/math/matmul.cc`
  `MatMul<float>::PrePack` (175ff), `UseSharedPrePackedBuffers` (210ff),
  `Compute` (223ff); only B, shared ownership and matching metadata,
  fastmath-specific BF16 packing on supported ARM. MLAS
  `onnxruntime/core/mlas/lib/sgemm.cpp` `MlasSgemmOperation` (1083ff),
  `MlasGemmBatch` (1564ff), `MlasGemmPackBSize` (1639ff),
  `MlasGemmPackB` (1678ff): size-query then pack and packed compute.
- GGML `f60c9ab38a8d62bbc237960727709361c9bbb0fe`, MIT,
  `src/ggml-cpu/ggml-cpu.c` `ggml_get_type_traits_cpu` (433),
  `ggml_compute_forward_mul_mat_one_chunk` (1202),
  `ggml_compute_forward_mul_mat` (1361): selected tiled path, type traits,
  vec-dot type, conversion/workspace, worker partition.
  `src/ggml-cpu/repack.cpp` `repack_q4_0_to_q4_0_16_bl` (3698),
  `repack<block_q4_0,...>` (4248ff), `tensor_traits::compute_forward` (4554ff):
  architecture-specific interleaved quantized layouts and work sizing.
- oneDNN v3.9.2 `fef486592e40c9e907e615e747118620b4611e04`, Apache-2.0,
  `src/cpu/x64/matmul/brgemm_matmul.cpp`
  `init_scratchpad` call (382), kernel generation (439),
  `brgemm_matmul_t<isa>::execute_body` (482), balance211 + K partition,
  B reuse skip-copy logic (608ff), `copy_b_chunk_in_buffer` (1169ff);
  `brgemm_matmul_copy_utils.cpp::create_brgemm_matmul_copy_b` (5017ff).
  ISA-selected packed buffers, tail kernels, per-thread scratchpad and optional
  parallel reduction/postops. Reference source only; no vendor copying.

## Individual implementation effort and acceptance

| ID | gap | W14 state | W15 state | effort/priority | actual source mapping and next acceptance |
|---|---|---|---|---|---|
| C01 | Reusable constant RHS packs | Only per-call blocked SIMD pack (aixr-cpu-opt packing.rs), no prepared graph dispatch | Implemented opt-in inline immutable F32/F64 rank-two RHS cache, native K-major panels, real AVX2, retained bounded capacity | M P0 | ORT PrePack, MlasGemmPackB; one allocation per weight, reuse across graph nodes/runs, independent byte-exact test; shared cross-session cache still absent. |
| C02 | Batch invariant RHS folding | Native scalar broadcast indexed layout, no packed fold | Implemented contiguous LHS flatten-to-rows for rank-two immutable B, including vector/batched LHS, no expanded batch copy | M P0 | Candle Map2 invariant RHS fold; compare B-shared arbitrary leading batch dims and zero shapes with independent oracle. |
| C03 | Persistent mutable/external weight preparation | External refresh per execution, no versioned cached pack | Missing | L P1 | ORT shared PrePackedBuffers; explicit immutable external weight identity and version, re-pack changed bytes only, reject stale and foreign handles, charge shared memory lifetime. |
| C04 | Multi-row register-blocked prepared path | Separate eager packed_simd has 4 rows × 2 vectors; prepared native worker scalar | Implemented separate four-row AVX2 column microtile for full rows; explicit single-row control, ascending K | L P0 | oneDNN BRGEMM and GGML tiled dispatch; four-row path reuses B per K without nested threads; independent exact tail/zero tests, single-vs-multirow measured; multi-level K panels and larger ISA families remain. |
| C05 | K blocking / cache reuse across many panels | Eager GEMM config block_m/n/k; prepared worker each output reads K | Partial: cache reordering, not full multi-level cache planner | L P1 | MLAS operation packing, oneDNN K chunk loop; work/topology bounded block config, distinct cold/warm/repack and actual memory. |
| C06 | Fused epilogues in prepared graph | Eager CPU fused bias/relu, arena graph emits separate nodes | Partial | M–L P1 | oneDNN brgemm_kernel_execute_postops; verify optimizer only fuses single-use safe patterns, trace actual one dispatch, native dtype rounding and exact intermediate outputs retained when required. |
| C07 | ISA portfolio including AVX512, AMX, NEON/SVE | x86 AVX2 and optional FMA; scalar portable | Missing other ISA native kernels | XL P1 | oneDNN ISA-specialized JIT, GGML block traits; actual feature detection and unsupported explicit error, architecture-specific native CI/hardware verification, never claim untested ISA. |
| C08 | F16/BF16 native GEMM | compact/quant storage paths independent, floating arena only F32/F64 | Missing prepared half-native arithmetic | L P1 | Candle DType gate, oneDNN copy_b conversion path; exact half storage, F32 accumulation, independently predeclared precision metrics, mixed dtype admission. |
| C09 | Quantized prepared kernel integration | Native Q4/Q8 and GGUF decoder elsewhere; no shared prepared dispatch | Missing unified packed quantized graph path | XL P0 | GGML type_traits and repack block formats; retain actual native Q-blocks, independent dequant/dot oracle, exact metadata, real workspace counters, CPU ISA kernels and no F64 wrapper. |
| C10 | Explicit strides and transpose route | Core materializes views or stride handling, host arena rejects unsupported noncontiguous | Partial | L P1 | Candle stride parameters and ab_skip validation; authorized contiguous materialization vs direct strided/native views explicitly selected and reported. |
| C11 | Constant pack eviction and cache admission | No prepared pack before W15 | Partial: strict bounded construction and immutable ownership, reject over budget | L P1 | ORT shared ownership; add generation-safe eviction/re-admission across sessions, no live buffer eviction, actual capacity not RSS. |
| C12 | Scratch accounting per worker | Actual prepared tile scratch bounds, existing eager pack logical per-worker budget | Partial: new persistent cache separately tracked, fixed vector stack temporaries | L P0 | oneDNN scratchpad registration and work partition; consolidate cache, arena and scratch reservations under Runtime, preserve explicit semantics for allocator capacity vs physical RSS. |
| C13 | Runtime selection of optimized backend | Runtime opt-in prepared CPU worker mode, no retained pack config | Implemented opt-in nested Runtime PreparedCpu config, staged inline RHS exact-key reuse and native trace | M P0 | ORT session-specific pack; native Runtime tested exact B-change invalidation, A refresh and cross-session isolation; C ABI config/result trace remains next. |
| C14 | Worker topology and scheduling | Native bounded CPU pool, no NUMA, no split-K parallel | Partial | L–XL P2 | oneDNN balance211 partition/reduction, GGML thread chunks; affinity/cap discovery and independent per-worker output ownership; optional split-K separate numerical policy, never change strict default. |
| C15 | Autotune and measured kernel selection | Deterministic default tiles and capability resolver | Missing | L P1 | Reference specialized tiled dispatch; bounded deterministic warmups, correctness gate before tuning, reproducible machine/dtype/shape signature, no fabricated speed. |
| C16 | External implementation comparison | W14 actual Candle/ORT/GGML same finite shapes, different allocation scopes | Partial: actual W15 native prepared scope benchmark uses identical dyadic seeds and shapes | M P1 | Timing within same driver, median/p95 raw samples, pre-timing independent oracle, report retained pack capacity and actual scratch, no cross-process ratio to prior references. |

Runtime note: the actual new nested PreparedCpuConfig.packed_rhs option
defaults to None in existing callers, and each retained context holds one
normalized exact graph key with inline eligible RHS values. A weight change
causes context replacement before repacking, while changing inline A or
other non-weight input values does not evict the cache. External-only
weights do not silently become persistent packs. Context memory remains
bounded per configured context and is disposed at replacement/Runtime drop;
the existing context backend does not proactively evict on session close.
Cache capacity does not include graph metadata/key/input clones, arena
capacity or process RSS; existing graph/arena/scratch limits are separate.

Locally downloaded source SHA-256 fingerprints (no external implementation
copied into AixrTensor):
- Candle CPU backend: 0da73738ec8ed2ede1b9588f3bc766f060c268cd69081d88de7006ffb02bf642
- GGML CPU dispatch: 20ea4038bc80ff3b698d6edb15fa925b1360a75b79fcbd0f875762fe0503f5b5
- GGML repack: 7eab913f56d2aee7b424c7c47cf0d9eebf8f25b4866429b1e8f3ff4c7ca8f503
- ORT MatMul: f58f51a70e7f9f539657cdff9a401ad7d2a3481a83ad4d0fdb59abcc4095d06c
- ORT MLAS sgemm: 3017f67fa6e487b77a319e87f327102ba4f17540adc2be3f583dbefd6ca8b5ac
- oneDNN brgemm matmul: 78a3a2d300f5feca555472558b214a66f7483e55e0ee775c64e6739786e3edef
- oneDNN copy utils: 00c303bdd219e2a8fe0c75f56bba757b19997c422f5d6ec2ce237dd3c0eb241e

Same-process release microtile measurement, shared contended Linux AMD EPYC
host, strict AVX2, identical retained RHS and caller-preallocated input/output,
5 warmups, 31 alternating samples (median/p95 milliseconds). Independent F32/F64
scalar native K-order oracle passes all 206,854 outputs, exact bits.

| dtype and M×K×N | single-row median/p95 | four-row median/p95 | actual four-row vector tiles |
|---|---:|---:|---:|
| F32 192×192×192 | 2.152/5.226 | 1.660/3.510 | 1,152 |
| F32 257×251×259 | 3.499/9.491 | 2.438/5.079 | 2,048 |
| F64 192×192×192 | 3.202/5.455 | 1.997/3.025 | 2,304 |
| F64 257×251×259 | 5.293/12.064 | 3.733/7.333 | 4,096 |

Measured route scope is kernel-only, not a cross-framework graph benchmark.
The W14 external native comparison still shows further CPU optimization
gaps. New direct same-process measurement shows four-row local improvement
under observed contention; not universal speedup or physical device evidence.

Prepared graph execution measurement of initial retained one-row integration
vs original native scalar arena (separate from four-row kernel-only driver).
Same shapes, native dtype, input seeds and 31 samples after five warmups,
independent numerical oracle; 206,854 outputs exact against original arena.
Shared host was heavily contended by concurrent compilation; timings have
large tails and cannot establish a claim against external libraries.

| dtype and M×K×N | scalar arena median/p95 ms | retained RHS median/p95 ms | actual retained packed bytes |
|---|---:|---:|---:|
| F32 192×192×192 | 367.743/1029.052 | 16.911/231.573 | 147,456 |
| F32 257×251×259 | 1035.519/1760.170 | 31.175/74.107 | 265,056 |
| F64 192×192×192 | 499.397/1089.122 | 20.868/115.019 | 294,912 |
| F64 257×251×259 | 823.173/4680.255 | 36.756/173.630 | 522,080 |

The benchmark includes actual prepared graph execute, input copy, worker
tile scratch and output readback. Cold preparation separately recorded,
per-run packed allocation count zero. It does not measure W14 Candle,
GGML or ORT timing scope; no claim of parity/superiority against those.
