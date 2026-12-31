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

## W7 opt-in packed CPU GEMM

`matmul_packed(a,b,gemm_config,packing_config)` and
`matmul_packed_with_report(...,epilogue)` retain original shape/batch/worker
contracts. Existing `matmul` and `matmul_with_report` still select the original
direct SIMD/scalar paths. Packing is deliberately opt-in because measurements
do not demonstrate universal superiority.

- A packed micro-panel stores four row elements per K position; B stores two
  full vector widths per K position. AVX2 register tiles are 4×16 (F32) and
  4×8 (F64), retaining two vector accumulators per row; B panel is reused
  across row blocks of the worker's matrix partition. A panel is reused
  across B microtiles. K order remains ascending across all tiles.
- Strict separate multiply/add and explicit FMA versions. SIMD row tails use
  only actual rows; remaining columns use original scalar arithmetic (no
  fabricated padding products). Original view materialization, mixed dtype,
  row-exclusive workers, bias/activation epilogue are retained.
- Checked panel size arithmetic, fallible buffer reservations, checked matrix
  lengths, runtime AVX2/FMA checks, exact micro-panel slices, and validated
  exclusive output tile extent before unsafe vector loads/stores.
  Logical workspace maximum per worker defaults to 512 KiB. If tile does not
  fit, SIMD support unavailable, row/column/depth tile too small, or workspace
  budget zero, use existing direct/scalar path. Workspace report is actual
  invocation count and largest allocated logical panel-buffer bytes from any
  one invocation; does not include outputs, logical input buffers, allocator
  capacity or thread stacks. Multiple workers multiply possible peak.
- No AVX512, autotuning, asynchronous shared packing, or hardware-specific
  performance claim. Non-x86 packed code is conditionally absent; physical
  non-x86 execution not tested.

Validation: original 18 tests + 6 new packed tests = 24 passing in debug and
release, all-target Clippy -D warnings. 90 combinations of odd shapes/block
sizes/workers across dtypes, fused and nonfused arithmetic, nonfinite
classification, exact finite/signed-zero bits, independent F64 oracle and
F32 forward error bound, logical strides/batch/mixed dtype/epilogue, vector
and empty forms, budget boundary and fallback.

### Native benchmark
`cargo run --offline --release --example packed_bench`. Same end-to-end inputs,
single worker, three warmups and eleven alternating samples, allocation and
packing included, output destruction excluded. Exact bit parity with direct
path for all finite measured outputs. AMD EPYC shared virtual host, substantial
timing variation. Default block sizes; actual workspace 98,304 B F32,
196,608 B F64.

| dtype / mode / M,K,N | direct p50/p95 ms | packed p50/p95 ms |
|---|---:|---:|
| F32 strict 192³ | 0.3856/0.5931 | 0.2941/0.9273 |
| F32 FMA 192³ | 0.3335/0.5148 | 0.2436/0.3922 |
| F32 strict 257,251,259 | 1.3159/1.5436 | 0.9938/3.4391 |
| F32 FMA 257,251,259 | 1.9974/9.0873 | 2.0775/10.5708 |
| F32 strict 384³ | 3.0967/41.2485 | 2.0395/12.8423 |
| F32 FMA 384³ | 3.0178/3.5933 | 1.8384/1.9996 |
| F32 strict 511,513,509 | 10.3065/11.5428 | 10.0058/17.0303 |
| F32 FMA 511,513,509 | 12.0807/13.4243 | 19.5617/24.0398 |
| F64 strict 192³ | 0.8307/1.2177 | 0.5965/0.8433 |
| F64 FMA 192³ | 0.7101/1.9844 | 0.4816/0.8899 |
| F64 strict 257,251,259 | 2.7166/3.0634 | 1.6037/1.9379 |
| F64 FMA 257,251,259 | 2.6009/3.4091 | 1.9130/2.0870 |
| F64 strict 384³ | 7.5158/15.7347 | 4.7646/6.1753 |
| F64 FMA 384³ | 6.3068/9.8300 | 3.9678/7.1860 |
| F64 strict 511,513,509 | 21.5493/31.6223 | 14.1722/21.2710 |
| F64 FMA 511,513,509 | 20.1442/25.9086 | 18.3460/60.4857 |

### Inspected external source and executed comparison

Candle commit
[e3e84bdddd7166561f862054a54a82fa49bde1b8](https://github.com/huggingface/candle/tree/e3e84bdddd7166561f862054a54a82fa49bde1b8)
(MIT OR Apache-2.0) `candle-core/src/cpu_backend/mod.rs`, native MatMul
implementation at lines 1453–1515: dispatches to gemm with actual strides and
Parallelism::None when thread count is one. Resolved gemm family crates are
0.19.0, MIT, VCS commit
[86102c5b712737978371ac9ef7a11982f686d7bc](https://github.com/sarah-ek/gemm/tree/86102c5b712737978371ac9ef7a11982f686d7bc)
as recorded by their published .cargo_vcs_info.json. Inspected actual cached
`gemm-common/src/gemm.rs` (`gemm_basic_generic`, cache tile and operand
packing decisions), `pack_operands.rs` (`pack_lhs`, `pack_rhs`), `cache.rs`
(`kernel_params`), and `gemm-f32/src/microkernel.rs` (FMA and horizontal
microkernel families). Registry checksum gemm:
aa0673db364b12263d103b68337a68fbecc541d6f6b61ba72fe438654709eacb;
gemm-common:
88027625910cc9b1085aaaa1c4bc46bb3a36aad323452b33c25b5e4e7c8e2a3e.
These use broader hardware-specific kernels and cache/packing policies.
The new native implementation is independently written, not vendor source.

Optional standalone source `reference/packed_candle_compare.rs` was executed
in separate Cargo package with path dependencies on pinned Candle, this crate,
and Aixr core. `RAYON_NUM_THREADS=1 CANDLE_NUM_THREADS=1 cargo run --offline
--release` (asserts Candle's runtime thread count). Same dtype/inputs and
single worker, 3 warmups, 11 rotated samples. Strict max difference vs Candle
was zero across these dyadic input fixtures (does not imply equal rounding
generally). Native direct/packed strict bit parity tested. Candle can use FMA
and additional hardware-specific optimizations; it is not a strict-rounding
baseline. p50/p95 in milliseconds:

| dtype / M,K,N | direct | packed strict | Candle | packed FMA |
|---|---:|---:|---:|---:|
| F32 192³ | 0.450/6.684 | 0.374/4.766 | 0.215/0.325 | 0.254/6.451 |
| F32 257,251,259 | 1.384/5.561 | 1.020/3.695 | 0.534/6.626 | 1.456/10.887 |
| F32 384³ | 9.800/21.804 | 3.336/13.825 | 3.653/9.723 | 4.242/11.080 |
| F64 192³ | 2.228/5.321 | 2.294/7.388 | 0.821/6.819 | 0.529/1.745 |
| F64 257,251,259 | 2.569/14.364 | 1.559/2.612 | 1.101/10.231 | 1.800/2.592 |
| F64 384³ | 14.805/38.566 | 6.816/22.027 | 6.180/29.490 | 7.544/29.703 |

Several strict medians improve over direct, but slower results and high tail
latency remain; the reference is often faster. The measurements do not
establish parity or universal acceleration. Keep opt-in and evaluate per
deployment/workload.
