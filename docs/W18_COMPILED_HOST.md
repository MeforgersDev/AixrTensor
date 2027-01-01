# Native compiled host primitives, immutable bindings, and hierarchical panels

## Supported native implementation

This adds a bounded CPU route to the existing native mixed host runtime:

- `MixedHostRuntime::open_bound_session` validates all graph weight descriptors and retains one immutable `WeightLease` per unique handle. The same versioned pack can be used from multiple graph weight slots, sessions, and runs. `run_bound` does not accept replacement handles. New source versions invalidate old handles for subsequent jobs; already admitted immutable generations stay alive until all owners release. `purge_idle_weights` cannot evict a bound pack. The original unbound execution remains supported.
- `MixedHostRuntime::new_with_primitives` creates one process-local compiled primitive cache, not an output cache. `PrimitiveCache::get_or_compile` lowers a strict linear descriptor into worker-row partitions, checked output tile ranges and immutable ordered epilogues. Cache identity includes exact dimensions, canonical LE row strides, input and RHS storage types (F32, F64, compact/symmetric/affine), resolved native ISA, strict arithmetic revision, tile extent, worker count and K/N algorithm. Host architecture/OS/runtime CPU capability snapshot and the native kernel ABI revision are explicit. F32/F64 epilogue constants retain raw F64 bits in the key (signed zero and distinct NaN payloads do not alias). Placement and worker configuration are immutable per cache. Nothing is persisted to another machine or device. A stale/foreign generation fails new admission.
- Compiling a candidate preflights size and tile limits without allocation. Payload admission evicts only idle LRU entries; retained active leases prevent pressure eviction. One mutex guarantees a single compilation for concurrent identical requests. The cache measures descriptor/header and owned epilogue/stream/tile vector capacities, with count bounds for registry bookkeeping. This is not a machine-code JIT; lowering selects real precompiled native kernels with exact checked arguments. Host runtime does not claim common Vulkan/CUDA primitive-cache compatibility.
- `ResidentRhs::multiply_hierarchical` decodes each four-row A slab exactly once per outer K panel into caller-provided F32 or F64 scratch, partitions B column vectors into bounded N panels, and iterates bounded inner K micro-panels. Actual AVX2 registers retain four independent row accumulators across inner K chunks; global output bytes carry partial sums between outer K panels. The scalar path and unaligned/short row or column tails also iterate K ascending; no split-K, reassociation, or FMA. Empty K writes positive zero; empty M/N never accesses data; malformed shape, undersized scratch, overflow and cancellation reject before successful publication. Compact RHS uses its own native packed decoder, not a claim of dense hierarchical dispatch.
- Each job reserves the upper capacity of its typed per-worker scratch against the same `MixedHostRuntime` budget used for retained weight cache, compiled descriptor cache, session activation arenas and owned result payloads. Once all scratch allocations succeed, the actual Vec capacities replace the pessimistic scratch reservation. Separate current/peak reserved and actual scratch bytes are recorded. Workers own disjoint output tiles and their own typed scratch; all spawned threads join on success, cancellation or error before the job releases scratch. The result alone can outlive the session/runtime, and its lease retains the corresponding budget reservation. Internal stack, allocator metadata, epilogue graph metadata, borrowed feeds, thread creation and OS RSS are not presented as payload bytes.
- `CpuTopology::select_workers` supports deterministic first-allowed, distinct physical-core, NUMA-local, and round-robin across NUMA node policies from observed CPU records. Unknown required package/core/NUMA metadata is an error rather than invented topology. Linux affinity is revalidated against the actual allowed mask at dispatch, then each scoped thread pins itself and checks its observed CPU after native computation. The caller affinity is unchanged. Non-Linux pinning fails explicitly; unpinned native execution remains portable. Placement does not imply NUMA memory-page binding or physical P2P bandwidth.
- Corrects the Windows-only strict lint failure from the previous `DirBuilder` Unix permission block by binding mutability only on Unix. Directory uniqueness and Unix mode 0700 are preserved; no lint suppression.

### Entry points

```rust
let native = NativeHostConfig {
    workers: 2,
    hierarchy: HierarchicalConfig {
        outer_k: 128, inner_k: 32, vectors_per_n_panel: 4,
    },
    max_worker_scratch_bytes: 128 * 4 * (4 + 8),
    ..Default::default()
};
let runtime = MixedHostRuntime::new_with_primitives(host_config, native)?;
let weight = runtime.publish_weight(
    1, 1, WeightSource::F32 { k, n, values: matrix_b }, KernelPolicy::Auto,
)?;
let session = runtime.open_bound_session(graph, limits, &[weight, weight])?;
let result = runtime.run_bound(session, rows, &[input_bytes], &cancel)?;
```

Repeated slots in this example deliberately reference one logical RHS. Distinct
source identities are not globally content-deduplicated across arbitrary models.
Contact with the runtime is entirely native Rust; no external computation
dependency or Python is required. The optional references below exist only in
the benchmark harness.

## Independently read reference source

These pinned source files were fetched and inspected as implementation references, not imported or linked into native code. Actual external numerical parity below is ORT CPU 1.22.0 only.

| Reference / source | Independently observed function | Native counterpart / boundary |
| --- | --- | --- |
| [ONNX Runtime `gemm.cc`, f217402897f40ebba457e2421bc0a4702771968e:258–296](https://github.com/microsoft/onnxruntime/blob/f217402897f40ebba457e2421bc0a4702771968e/onnxruntime/core/providers/cpu/math/gemm.cc#L258) (MIT) | `Gemm<float>::PrePack` packs B and transfers buffers to shared prepacked storage; `UseSharedPrePackedBuffers` acquires it for another primitive. | `WeightCache::publish/acquire`, `MixedHostRuntime::open_bound_session/run_bound`: native immutable Arc-backed generations, actual pack count and retained bytes. ORT internal allocations are not measured. |
| [oneDNN `primitive_cache.cpp`, ff343c9b5ae692e7acae153328f74292cd8ecc4d:30–53](https://github.com/oneapi-src/oneDNN/blob/ff343c9b5ae692e7acae153328f74292cd8ecc4d/src/common/primitive_cache.cpp#L30) (Apache-2.0) | `primitive_cache_t::get_or_create` delegates keyed creation to a bounded LRU cache. | `host_primitive.rs::PrimitiveCache`: bounded bytes, generation and live lease admission; CPU-native lowering, not general oneDNN JIT or GPU primitive interop. |
| [oneDNN `brgemm.cpp`, same revision:791–831](https://github.com/oneapi-src/oneDNN/blob/ff343c9b5ae692e7acae153328f74292cd8ecc4d/src/cpu/x64/brgemm/brgemm.cpp#L791) (Apache-2.0) | `brgemm_kernel_create` chooses compatible IR/Xbyak implementations or rejects unsupported types. | `resident_hierarchical.rs`: separate original scalar/AVX2 loops, four-row register tile, K/N cache hierarchy, portable strict F32/F64. No AMX/AVX512/NEON kernel qualification. |
| [oneDNN `memory_tracking.hpp`, same revision:410–449, 502–527](https://github.com/oneapi-src/oneDNN/blob/ff343c9b5ae692e7acae153328f74292cd8ecc4d/src/common/memory_tracking.hpp#L410) (Apache-2.0) | `registry_t::book` accumulates aligned scratchpad capacity, registration and grantor are separate. | `HierarchicalScratch`, `WorkerScratchSet`, `mixed_cpu.rs::Budget/Reservation::commit_scratch` admit actual worker capacity and integrate global host payload accounting. |
| [OpenVINO `cpu_streams_executor.cpp`, 84287e3261e297c55e762254f625b16387c482fc:504–559](https://github.com/openvinotoolkit/openvino/blob/84287e3261e297c55e762254f625b16387c482fc/src/inference/src/dev/threading/cpu_streams_executor.cpp#L504) (Apache-2.0) | `get_numa_node_id/get_socket_id` observe stream topology; destructor stops, notifies, joins threads; `run/execute` select task route. | `resident_parallel.rs::CpuTopology` + actual compiled scoped worker execution/verified affinity/join and cancellation. No persistent OpenVINO thread pool implementation. |

Fetched source-file SHA-256, recorded separately from executable/reference package:
```
80b7423ed8ce1603f7b0b9f0fc9708c879f54e9787e402130933e05a39c4a717 primitive_cache.cpp
b6a2da86d654770e30f5f10442ef31d9010f10253e78c46df26f3f8dffe92b4e brgemm.cpp
f708ea51c79cfbfe711e11ce08cfd2bd8a85704433d4a4bb5bfafb1b9a39ec3e memory_tracking.hpp
c40c4e6a8f32a8d208e137d22168b04effc400b074f24c513d3a49c0b66e1f14 gemm.cc
e67f754495534a945ccdef7ae8710a20c01d655bf8def29d83954461a4977139 cpu_streams_executor.cpp
```

## Conformance and actual execution

- `w18_hierarchical`: 126,480 exact result values across F32/F64, scalar/Auto (AVX2 observed), panel geometry, every specified partial tile, empty K/M/N and tails. Reference uses original conventional row-major A/B and independent ascending-K scalar accumulation; NaN category, signed zero, invalid scratch/shape and cancellation are separate. Additional actual compiled F64, packed F16 and packed BF16 graph invocations produce 330 exact values on two sessions, explicitly distinct primitive keys and no hidden dense conversion.
- Cache tests cover eight simultaneous identical lookups (one compilation/seven hits), signed-zero and NaN-payload bit keys, changed dtype/shape/stride and tile geometry, invalid extents and epilogue, byte/count/tile limits, leased pressure rejection, explicit invalidation and generation change, foreign cache rejection. A deterministic cancellation predicate trips inside a real scoped worker's native K panel. The routine joins before returning; reusing the same compiled descriptor and scratch for a subsequent uncancelled run exactly overwrites its private discarded partial result.
- `w18_native_host`: 2,967 exact values across two concurrently running bound sessions, duplicate RHS slots, changed shape, cache invalidation and source version replacement; one native pack and one compiled primitive for the initial repeated operation, three cache hits. Closing both old sessions releases their generation, leaving the new generation intact. Runtime pressure test reserves cache, graph arena, output cap and worker scratch globally, rejects before native dispatch, does not leak job/result/scratch reservations, and preserves results after runtime destruction. Existing legacy mixed CPU budget tests still pass.
- Actual Linux placement test: three worker threads independently verify CPUs 0, 1, 2 (six actual verified stream executions across two linear operations). 357 independent exact values. Synthetic topology-policy tests separately verify SMT duplicate elimination, NUMA round-robin/locality and rejection of unavailable metadata. Actual host exposes affinity IDs but no package/core/NUMA IDs; nothing is asserted about those unknown physical fields.

### Actual external constant-pack conformance

`tests/reference/bound_ort.c` builds documented ONNX opset 13 wire model with one literal F32 initializer B, two Gemm nodes sharing it and an Add output. The native C API creates one actual ORT `OrtPrepackedWeightsContainer` and two native sessions from the same file bytes, then runs three different feeds per session. The paired Rust executable `aixr-runtime/examples/w18_bound_reference.rs` binds the identical native constant to two sessions. A separate F64 exact mathematical oracle validates each output; actual ORT output bytes are compared to native result bytes. 546/546 exact, one retained AixrTensor pack (1,216 bytes with vector padding), one compiled primitive, 11 primitive hits. This qualifies actual same-model numerical results and native immutable reuse, not hidden ORT packing counters.

### Same-process native and actual ORT kernel benchmark

Official ONNX Runtime Linux CPU 1.22.0 release package, C API, one thread,
optimizations disabled; preallocated dense inputs and output. Actual native
AVX2 selected automatically on the same host. At each shape a separate F64
oracle uses small exact dyadic values so every native and ORT output matches
bit-exact before timings. All native alternatives share the same immutable
F32 pack and caller-owned native output. Hierarchical outer K=128, inner K=32,
N vectors/panel=4; actual typed scratch 6,144 bytes (F32 and F64 capacities
included). Rotate route order; two warmup rounds and 17 measured samples.
Results describe this shared host only, with scheduling outliers visible at p95.

| Shape | Exact outputs | Native multi-row median/p95 (µs) | Native one-level K median/p95 (µs) | Native hierarchical median/p95 (µs) | ORT 1.22 median/p95 (µs) |
| --- | ---: | ---: | ---: | ---: | ---: |
| 17×129×67 | 1,139 | 12.860 / 47.091 | 14.361 / 40.551 | 12.639 / 27.101 | 5.719 / 1003.262 |
| 33×513×129 | 4,257 | 134.363 / 3099.030 | 140.492 / 3112.881 | 111.648 / 160.612 | 61.833 / 143.977 |

The larger shape shows a 16.9% median reduction vs this native multi-row path
and 20.5% vs its one-level K path. ORT remains faster by median in both
shapes. No broad external performance-equivalence claim. Actual native
pack capacities 37,152 / 279,072 bytes; input bytes 8,772 / 67,716 and
output 4,556 / 17,028. Actual native outer K panels 10 / 45, register
or scalar inner panels 455 / 3,009, N panels 30 / 225, decoded A scalar
loads 2,193 / 16,929. Reference script emits raw nanosecond samples and
the actual adapter/shape/byte evidence. ORT internal scratch and RSS are
not independently instrumented.

### Actual compiled Runtime placement and scratch experiment

A separate release run compares the complete bound graph entry point at
97×257×129 on one and four independently pinned CPU workers. The same
dyadic input/RHS and independent F64 mathematical oracle produce 12,513
exact output values per invocation; one compiled primitive per runtime,
13 hits, one cold miss. Native retained RHS is 139,808 bytes on both
routes and the activation arena is 50,052 bytes. Actual simultaneous
scratch capacities: 6,144 bytes for the one-worker route and 24,576 bytes
for four workers. Both current scratch and job counts return to zero.
Cache descriptor capacities are 272 and 440 bytes.

With live-affinity-mask-only revalidation (full topology discovery remains
separate), 11 alternating measured samples after two warmups gave one
worker 1.513380 ms median / 4.887936 ms p95 and four workers 2.986301 ms
median / 7.866715 ms p95. These include complete graph/runtime dispatch,
allocation and scoped-thread overhead; four-worker scheduling is slower on
this contended host and must not be selected from CPU count alone.
Verified affinity IDs were [0] and [0,1,2,3]; unavailable package/core/node
metadata stayed unknown. The benchmark emits raw timings and reservation
statistics for re-evaluation on target hardware.

Focused regressions: 131 regular native tests pass, one separate Vulkan
gate ignored (requires explicit adapter). Strict Linux Clippy and Windows
GNU cross-target Clippy pass. The independent ORT reference and native
placement executables are separate release invocations.

## Reproduction

```sh
cargo test --locked -p aixr-cpu-opt -p aixr-runtime -p aixr-memory
cargo clippy --locked -p aixr-cpu-opt -p aixr-runtime -p aixr-memory --all-targets -- -D warnings
cargo clippy --locked -p aixr-cpu-opt -p aixr-runtime -p aixr-memory --target x86_64-pc-windows-gnu --all-targets -- -D warnings
export ORT_HOME=/path/to/onnxruntime-linux-x64-1.22.0
bash crates/aixr-cpu-opt/tests/reference/run_w18_hierarchical.sh
bash crates/aixr-cpu-opt/tests/reference/run_w18_bound_ort.sh
cargo run --locked --release -p aixr-runtime --example w18_compiled_host
```

Linux actual executable tests and Windows GNU cross-target compilation/lint
are distinguished; no Windows physical execution is inferred from a
cross-target lint. The source supports the portable scalar path, but actual
NEON/SVE/AMX/AVX512 and hardware-specific NUMA memory placement remain
separate acceptance criteria. No GPU qualification is inferred.
