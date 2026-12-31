# Native optimized CPU matrix products

The crate provides blocked, layout-aware native F32/F64 GEMM, vector forms,
batch broadcasting, and an output epilogue for scalar/feature bias and ReLU.
No external tensor or numerical runtime is called. It borrows contiguous
input storage of the right dtype where possible, materializing logical
values only for noncontiguous views or promotion.

## Execution modes

- Scalar: portable blocked multiply-then-add; configurable M/N/K tile sizes.
- Auto: runtime-detected AVX2 (non-FMA), otherwise portable scalar.
- AVX2: explicit SIMD requirement, rejected on unsupported CPUs.
- AVX2+FMA: explicit fused multiply-add requirement. Its rounding differs
  from strict arithmetic and should be validated with tolerance/reference.

The x86 vector path processes up to four output rows in registers per
micro-tile: eight columns for F32 or four for F64. Each K block loads the
previous accumulators, visits K in ascending order, and stores the results.
Partial columns use scalar arithmetic in the selected rounding mode. Full
output rows are partitioned into disjoint scoped worker slices; worker count
is capped and no cross-thread reduction changes the summation order.
The epilogue updates each output partition in place after computing its
complete product. Strict mode does not use FMA and preserves K order with
different tile/worker choices; NaN payloads and floating-point environment
differences are not promised to be bit-identical across different machines.

The report distinguishes selected kernel from actual full-width SIMD use.
A narrow matrix can select an AVX2 policy but use only scalar column tails.
An empty output requires no product worker or input materialization.

## Safety boundaries

The SIMD module is the only unsafe execution code. Runtime CPU/OS feature
detection occurs before dispatch and is checked again at the SIMD wrapper.
The wrapper validates exact dense slice sizes with checked products; tile
loops establish row+microtile <= M, column+vector_width <= N and valid K
bounds. Unaligned vector loads/stores do not require special alignment.
C belongs to one disjoint mutable worker slice and A/B are immutable
borrowed data. Non-x86 builds do not compile the SIMD module. There is no
unchecked external-array pointer or shared mutable SIMD accumulation.

## Verify

Run native Cargo tests, Clippy and the release example:

~~~sh
cargo test --offline
cargo test --offline --release
cargo clippy --offline --all-targets -- -D warnings
cargo run --offline --release --example gemm_bench
~~~

Conformance uses independent F64 scalar dot-product references, actual
aixr-core matmul for strict parity, explicit scalar mul_add for FMA parity,
rectangular/odd tiles, batch and vector broadcasting, noncontiguous views,
mixed dtype, empty axes, adversarial cancellations and IEEE nonfinite
behavior. Physical execution on a non-x86 CPU has not yet been tested.

### Initial warm benchmark observation

Host: AMD EPYC 9V74 80-Core Processor virtual CPU, 9 available process
threads, AVX2 and FMA detected. Linux, Rust release build. Two warmups,
nine samples per candidate with rotated order. Times are end-to-end
function latency including allocation and worker launch, excluding result
destruction after the timer. A single-partition core baseline and
one/four-partition optimized strict AVX2 used identical inputs and
precision; all six cases had maximum output difference exactly zero.

| DType and matrix dimensions (M,K,N) | Core p50/p95 ms | AVX2 one p50/p95 ms | AVX2 four p50/p95 ms |
| --- | ---: | ---: | ---: |
| F32 192,192,192 | 6.672 / 13.417 | 0.536 / 0.860 | 1.884 / 12.516 |
| F32 257,251,259 | 13.055 / 35.925 | 1.729 / 3.904 | 2.163 / 4.121 |
| F32 384,384,384 | 109.895 / 152.586 | 13.843 / 34.360 | 8.114 / 79.838 |
| F64 192,192,192 | 4.540 / 7.517 | 1.099 / 2.743 | 4.526 / 14.492 |
| F64 257,251,259 | 30.394 / 85.957 | 7.146 / 37.030 | 12.548 / 27.031 |
| F64 384,384,384 | 112.979 / 435.529 | 22.708 / 41.082 | 35.850 / 83.856 |

This was an actively shared development host; high p95 variation and
small-job thread launch cost are visible. Results are not extrapolated to
other machines or shapes. The benchmark compares the existing core
end-to-end path (which materializes logical inputs) against a path that
borrows compatible contiguous inputs and uses SIMD; it does not isolate
SIMD instruction speed. It does not claim GPU performance, BLAS parity,
or universal speedup. A pinned, uncontended hardware rerun is needed before
making externally generalizable claims.
