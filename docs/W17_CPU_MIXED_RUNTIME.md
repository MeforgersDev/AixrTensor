# W17 native mixed CPU graph, retained external weights and worker streams

Baseline: AixrTensor `d3cfb6ef3f5ed9d6a12bea2407b39f3d9de016d6`.
The code is native Rust; the optional comparison helper uses the official
ONNX Runtime C library **only** in the independent test driver.

## Source review (pinned, actual source)

- ONNX Runtime `f217402897f40ebba457e2421bc0a4702771968e` (MIT),
  `onnxruntime/core/providers/cpu/math/matmul.cc:175,210,223`,
  `MatMul<float>::PrePack/UseSharedPrePackedBuffers/Compute`, and
  `onnxruntime/core/framework/prepacked_weights_container.cc:21,46,50,55`
  (CPU allocation and named shared prepacks). These upstream routines
  move retained B buffers rather than recomputing them. Our
  `aixr_cpu_opt::WeightCache` implements independent immutable
  external identity/version/SHA-256 descriptor, generation-safe leases
  and LRU admission. It is not a wrapper over ORT.
- oneDNN `fef486592e40c9e907e615e747118620b4611e04` (Apache-2.0),
  `src/common/primitive_attr.hpp:556,582,610,633,685`
  (scales/zero points/post operations), and
  `src/cpu/x64/matmul/brgemm_matmul.cpp:530,534,623,934,998,1169`
  (partition, scratch, packed B copy). Our own supported native
  affine U8 channel decode and mixed graph post-ops have explicit
  per-channel scales/zero points, four-row AVX2 and exact F32 K-order
  arithmetic. Linux worker placement is independently verified; no
  oneDNN JIT, AMX, AVX512 or architecture-wide coverage claimed.
- TVM `51f2ced92f55aff18992ccfbe8c76834e5c4aa4c` (Apache-2.0),
  `src/relax/transform/static_plan_block_memory.cc:206,220,300,870,889`,
  `TokenAllocatorMixed::RequestReuse/Release`: storage-token liveness
  and provable dynamic-size equality. Our graph is deliberately
  specialized by exact dynamic row extent, canonical alias and checked
  last use; the independently implemented best-fit byte slots are
  re-used only for inactive values and retained within a bounded shape LRU.
- GGML/llama.cpp source under pinned `7b4e98e2c4df963fdcaed2dacd6cbd200a3d1ed1`,
  `ggml/src/ggml-cpu/ggml-cpu.c` type traits and CPU matmul work partition.
  The new native prepared Q4/Q8 path retains Aixr's original canonical
  block encodings. These are not claimed to be GGML on-wire block formats.

Actual fetched source SHA-256: matmul.cc
`f58f51a70e7f9f539657cdff9a401ad7d2a3481a83ad4d0fdb59abcc4095d06c`,
prepacked_weights_container.cc
`6b4b753a083db1bfc25d2f14cc90837064bc37d3b4c1563e89571542a1cab81e`,
primitive_attr.hpp
`d2dd88f270bf960bcfa0d532f04910baee1e99cd57c0299f8f35c49c1f7d57c8`,
brgemm_matmul.cpp
`78a3a2d300f5feca555472558b214a66f7483e55e0ee775c64e6739786e3edef`,
static_plan_block_memory.cc
`216b84364cd0725bc618078cbcb280f506404d1508a930d94bf75cd2446ad74d`.
Reference source inspected, never copied into project.

## Native contracts

- `WeightCache`: named version and full source representation/shape/
  policy SHA-256 digest, cache namespace, per-admission generation,
  immutable leases across independent sessions. Same version changed
  bytes rejected; changed newer version repacked; identical newer
  version reuses a live pack. Idle eviction leaves bounded version
  tombstones; superseded/evicted/foreign raw handles cannot reacquire.
  Already acquired old leases remain live and their actual Vec payload
  capacity remains charged. Concurrent access is mutex-protected.
  Limits separately bound source bytes, axes, identities and packs.
  The payload cap is not metadata allocator overhead, virtual memory or RSS.
- `AffineWeights`: zero-inclusive asymmetric per-output-channel U8
  calibration, independently imported exact zero point/scale/code
  metadata, F32 decode checked finite, native actual AVX2 arithmetic
  and scalar tails, no dense weight materialization. F16/BF16 and
  canonical Q4/Q8 preserved in actual native packs.
- `MixedGraph/MixedSession`: validated topological index references;
  exact storage admission F32/F64/F16/BF16 and external dense/compact/
  quantized/affine RHS; explicit compact activation encode/decode,
  fused ordered bias/scale/ReLU in same linear tile, native dense Add,
  read-only aliases, explicit returned value copies. Dynamic rows
  specialize actual liveness plan and allocation capacity; exact rows
  keyed per session, inactive slots reused, bounded retained arena LRU.
  Full feeds/weight lease validation before execution and cancellation
  cannot publish partial outputs. Explicit `DecodeCompact` counts dense
  **activation** materialization; ordinary GEMM counts zero dense
  conversion. This is a bounded native CPU DAG, not a full general typed
  compiler, a CUDA/Vulkan graph or arbitrary ONNX execution.
- `WeightByteView`: validated signed byte span, reverse rows,
  zero strides, unaligned offsets, F32/F64/compact typed reads.
  Explicit native direct route (compressed AVX2 or dense scalar)
  and caller-authorized materialized route have independently measured
  capacities. No implicit materialization/fallback.
- `ResidentParallelConfig`: independent row ranges, no split-K,
  exact output range and total work per-stream caps, bounded scoped
  workers (all joined before publication) and cooperative cancel.
  Linux affinity comes from actual sched_getaffinity; pinned worker
  applies own singleton affinity, verifies mask and observed sched_getcpu.
  Sysfs core/package/NUMA data unavailable on this host, represented None.
- `aixr_runtime::mixed_cpu::MixedHostRuntime`: opt-in CPU-specific
  host admission integrating shared weight cache capacity, per-session
  actual bounded reusable arena and result reservation under one owned
  payload budget. Output pre-admission cap shrinks to real capacity,
  retained results own RAII budget reservations even if session or
  runtime closes, concurrent sessions share cache with strict generation
  checks, cancellation and stale/foreign session rejection. This is a
  separate bounded CPU runtime API within the runtime crate, **not** the
  general Runtime asynchronous CPU/Vulkan provider dispatcher or C ABI.
  Borrowed inputs and graph/control metadata have independent limits;
  internal allocator/RSS or stack temporaries not claimed.

## Qualification against frozen acceptance

| Row | W17 status | Actual evidence / open boundary |
|---|---|---|
| C03 | bounded accepted | external immutable identity/version/cache and exact source digest; no redundant repack on unchanged newer version, eight concurrent acquisitions one pack, changed repack and exact old/new leases |
| C11 | bounded accepted | generation-safe eviction/re-admission, leased old generation capacity charged, live-pressure rejection, stale/foreign handles |
| C08 | bounded accepted | actual mixed prepared F16/BF16 input/weight compact storage, independent rounding and signed exponent/mantissa decode, strict F32 accumulation, separately predeclared F64 error thresholds |
| C09 | bounded accepted for native Q4/Q8 | actual common prepared mixed graph using canonical native retained integer blocks, direct packed kernels and exact independent dequant/dot, no expanded B; other GGML formats separate |
| C10 | bounded accepted | explicit signed/reverse/broadcast byte views with checked bounds and separate direct/caller-authorized materialization, actual exact outputs and capacity counters |
| C14 | bounded accepted | actual allowed CPU affinity, independent worker partitions, per-worker output cap, joined workers, cancellation, strict default K order; no split-K |
| C16 | bounded accepted | actual same-process official ORT1.22 native comparison, preallocated inputs/outputs, F64 independent exact oracle and 31 alternating raw timings, retained pack and conversion capacities; ORT internal scratch unknown, no universal speed ratio |
| G07 | bounded accepted | actual mixed-storage DAG with fused ordered linear post-ops, native single tile, exact arithmetic and allocation/dispatch evidence; broader graph/compiler fusion separate |
| G08 | bounded accepted | exact dynamic-row shape specializations, canonical aliases, bounded sizes, inactive slots/reused shape arena, real allocations and capacities |
| G18 | bounded CPU accepted | common explicit graph storage/accumulation/precision, affine per-channel metadata and actual calibration errors/bytes/latency; GPU policy remains separate |
| G02 | partial | common CPU external pack descriptors and bounded concurrent generation cache; general cross-device/driver compiled executable cache absent |
| G09 | partial | actual logical CPU affinity, per-stream budgets, worker lifetime and same-host measurements; physical package/core/NUMA placement not verifiable on this host |
| C12 | partial | owned cache/arena/results reservations combined in opt-in mixed host runtime; general Runtime integration/per-worker native scratch and all allocator overhead remain open |
| C07 | partial | actual AVX2/F16C and portable paths continued; no unverified new ISA claims |

## Reproduction and independent measurements

```sh
cargo test --locked -p aixr-cpu-opt -p aixr-runtime -p aixr-execution-plan
cargo run --locked --release -p aixr-cpu-opt --bin aixr-mixed -- crates/aixr-cpu-opt/fixtures/mixed_v1.json
ORT_HOME=/path/to/onnxruntime-linux-x64-1.22.0 sh crates/aixr-cpu-opt/tests/reference/run_w17_reference.sh
cargo run --locked --release -p aixr-cpu-opt --example w17_worker_bench
```

Native independent checks: 4,980 exact affine GEMM values incl scalar/AVX2
and partial tiles, 432 dynamic mixed graph outputs, 180 exact signed
direct/materialized outputs, 266 exact half/BF16 prepared outputs with
independent format conversion. Affine max calibration absolute error
0.01617634 on tested finite rows. F16 and BF16 independently measured
maximum F32 accumulation errors 2.42144e-7 / 1.19209e-7 and relative
L2 8.28083e-8 / 2.81647e-8; maximum original-dense differences
6.16939e-4 / 5.40311e-3 respectively (predeclared 0.003 / 0.02).
The native mixed CLI fixture executes graph and updates a weight
version across repeated same-shape runs; exact outputs and arena hits
verified.

Same-process external reference: `comparisons/results/w17-affine-ort.txt`.
33×129×65 native retained affine and official ORT1.22 decoded F32
reference, 2,145 independently exact dyadic F64 mathematical oracle
outputs before measurement, 3 warmups and 31 alternating samples checked
each iteration. Native retained pack 9,648 B vs 33,540 B reference
decoded B; input 17,028 B and output 8,580 B. Native median/p95
98,639/129,205 ns vs ORT 11,878/19,810 ns on this run: compressed
native kernel is **slower** on this workload. ORT's internal scratch/RSS
not observable by the driver, same caller preallocated A/B/Y with
different weight storage; no universal performance claim.

Same-host native worker experiment:
`comparisons/results/w17-resident-workers.txt`. 129×257×193,
24,897 independently exact dyadic outputs per invocation, 15 alternating
samples, one/four actually pinned scoped workers (observed CPUs 0–3) with
identical retained RHS and returned owned output. One/four median
6.879/10.215 ms, contended p95 66.873/47.114 ms respectively; no
speedup claim. The measured event includes native worker create/join,
not provider persistent worker scheduling.

Physical GPU, hardware NUMA placement, Windows C ABI, other ISA
hardware and general provider-wide mixed-precision execution not run.
