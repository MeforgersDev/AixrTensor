# Native dispatch, allocation lifetime, typed admission and training

## Implemented runtime paths

- Typed CPU graphs now have exhaustive checked cumulative scalar-work
  admission before native execution, including materialization, graph I/O,
  broadcast contraction, reduction, indexing validation and duplicate
  scatter writes. The existing native Runtime applies its configured cap
  to typed sessions. Costs are conservative logical units, not FLOPs.
- A common bounded dispatcher alternates ready float/Vulkan and typed CPU
  jobs. Native typed inputs, monotonic session/job handles, cooperative
  cancel/wait, retained results, one-time transfers and shared
  session/inflight/event/output quotas are enforced. The old synchronous
  entry point remains a convenience wrapper. Native typed CPU work uses
  persistent per-session worker pools, not one unified hardware queue.
- The additive native runtime C ABI has 23 typed entry points preserving
  F32/F64/I32/I64/U8/Bool. Actual six-type C execution, pthread wait/cancel
  and retained 256-result quota/retry passed. Official ORT 1.22.0 RunAsync
  executed four comparable I64/Bool jobs with 32 exact values (including
  INT64_MIN/MAX and integers >2^53) against the independent golden and
  native C ABI. This tests a subset, not arbitrary ORT provider/API parity.
- Existing native Vulkan staging allocations and new exact whole
  device-local allocation leases are separately opt-in and bounded.
  Actual GPU API completion, alias owners, physical backing charge,
  cache limits, generation-safe purge and same-pool pressure eviction are
  checked. Persistent graph, Runtime and synchronous/asynchronous pipeline
  configurations expose both pools, per-job deltas and independent purges.
  Native C pipeline adds four stats/purge calls. No suballocation within
  shared VkDeviceMemory blocks, cross-cache pressure coordination,
  preemptive device work, or native asynchronous event DAG claim.
- Prepared CPU worker and serial arena execution now support native vector
  and broadcast-batched matmul and multi-axis sum/mean/max/min/logsumexp,
  with checked immutable index layouts, native order and bounded tile
  work/output. Standalone strided logical values are materialized; the
  arena explicitly rejects unsupported graph views on its strict path.
- Native multi-sequence generation uses dynamic bounded FIFO token steps,
  independent decoder KV/RNG, checkpoints, cancellation and release.
  C ABI v2 adds four functions while preserving original signatures and
  layouts. Real native token work is performed on each step; no fused
  batching, arbitrary GGUF family compatibility, or peer-runtime
  performance equivalence is asserted.

## Mathematical and lifetime qualification

- 24 prepared matmul and 28 reduction cases: 3,848 bit-exact independent
  results in prepared CPU worker/serial arena/native graph paths. Actual
  CLI verify-parallel passed. Native cancellation and error cases include
  zero contraction, empty lanes, strided standalone input, NaN/Inf and
  signed-zero behavior and checked overflow.
- Native elementwise maximum/minimum/clamp and affine LayerNorm/RMSNorm
  reverse mode: 126 exact-domain independent finite-difference partials,
  F64 maximum absolute error 4.32e-11, F32/mixed 7.728e-8. A 350-step
  actual affine normalization training fixture reduced MSE 0.863665 to
  1.01461e-19; 250 checkpoint replay steps were byte-identical.
- Native vector/broadcast matmul VJP: 27 shape/dtype workloads, 1,194
  exact analytic partials, independent finite-difference max error
  1.88e-10. Ninety independent graph partials max 5.378e-12 and actual
  graph finite differences max 1.304e-5. 170 SGD steps on a shared
  batched-vector model reduced MSE from 4.773333333 to zero; 110 replay
  steps exact. Expanded reverse memory cost is checked separately from
  forward count; discrete comparisons still have no VJP.
- Actual native software Vulkan backend: 18 matrix operations, 210
  bit-exact independent F64 oracle outputs, 7 native device allocations
  (404 actual charged bytes), 65 reuse hits, purge to zero. In a true
  persistent graph CLI workload, cold staging/device allocations 2/6,
  warm 0/0; independent purges removed 40 B/2 and 48 B/3 respectively,
  retaining resident constants. Exact forward math and native C caller
  result values verified.
- Native text FIFO: 320 dynamic operations with 243,201 bitwise logit
  comparisons, plus 18,648 independent solo-context values. Checkpoint,
  KV payload, RNG and tokens matched. Native C harness reclaimed 3,072 B
  reserved cache and 188,160 dot terms, 259 identical logits.
- Native typed work preflight rejects a shape-only 1000×1000 matmul before
  worker creation; I64 >2^53 is retained exactly, duplicate scatter work
  and empty coordinate suffixes charged. A two-job native CLI fixture
  reports exactly 250 units per graph and 744 logical reserved bytes.

Source-level references, versions and independent or actual-reference
evidence boundaries are listed in [REFERENCE_PARITY.md](REFERENCE_PARITY.md).
Physical accelerator qualification remains NOT_RUN. These are controlled
fixtures, not a universal throughput, memory or accuracy guarantee.

## Integrated qualification

Linux default workspace and all-feature regular suites: 751 and 781 tests
passed respectively; strict default/all-feature Clippy and workspace
rustfmt passed. All 18 committed SPIR-V modules passed hash and validation
checks. Explicit native Mesa software Vulkan qualification: 114/114 tests passed
(75 backend, 21 graph, 9 Runtime, 9 pipeline), with the software-device
identity required and no physical accelerator claim.

## Inventory

110,267 raw workspace Rust/GLSL lines (71,369 in non-test files, 38,898
in test files), approximately 104,765 excluding blank and comment-prefix
lines. Additional 2,641 workspace C/header lines; optional external
comparators, docs, binary artifacts and vendor source excluded. 49 native
workspace crates. This is not an infrastructure completeness or
performance claim; the [acceptance matrix](INFRASTRUCTURE_MATRIX.md)
tracks open work rather than using source size as a substitute.

## External CPU comparison and native release qualification

Full integrated all-feature release build and five native C harness
invocations passed: shared asynchronous runtime (including actual ORT
RunAsync), typed graph (including actual ORT and concurrent C),
text generation, CPU pipeline and real software Vulkan pipeline.
No native software Vulkan validation diagnostic was observed.

The optional actual [Candle](../comparisons/candle/README.md) (48 matched
finite pipelines), [ORT](../comparisons/ort/README.md) (14 matched matrix
cases) and [GGML](../comparisons/ggml/README.md) (7 matched F32 matrix cases)
executed independently from the native runtime and all passed their
declared tolerances. All four Candle timed products also passed the
independent F64 oracle. The measurements below are from sequential
benchmark runs after integration tests, on a shared AMD EPYC 9V74 Linux
CPU host; one thread, identical dyadic input seed/shape, five warmups,
31 samples, median and nearest-rank p95. No hardware GPU measurements.

| shape, dtype | native optimized (ms median/p95, Candle driver) | Candle (ms median/p95) | native core C (ms median/p95, ORT driver) | ORT (ms median/p95) |
|---|---:|---:|---:|---:|
| 192×192×192 F32 | 0.449/0.917 | 0.220/0.819 | 2.898/4.773 | 0.220/0.442 |
| 257×251×259 F32 | 1.485/5.327 | 0.497/1.907 | 7.658/35.970 | 0.458/0.684 |
| 192×192×192 F64 | 0.782/3.155 | 0.369/0.901 | 2.320/2.764 | 0.374/0.506 |
| 257×251×259 F64 | 2.900/7.875 | 1.052/3.303 | 6.791/10.044 | 0.887/1.807 |

Comparisons are within each driver's scope. GGML persistent preallocated
graph compute F32 median/p95: 0.503/1.875 and 3.236/6.680 ms,
not ranked against allocation-inclusive API timings. All raw samples and
per-case numerical errors are retained under [comparisons/results](../comparisons/results).
Timings show meaningful remaining CPU optimization gaps; no universal
speedup, parity or peak physical memory claim.
