# Aixr native CPU benchmark and conformance runner

This crate runs three actual native CPU workloads and checks them against
independent scalar F64 arithmetic **before** timing:

- rank-two matrix multiplication `A[m,k] @ B[k,n]`;
- last-axis sum of a rank-two tensor;
- a materialized arithmetic chain `relu((a + b) * c)`.

From the workspace root:

~~~sh
cargo run -p aixr-bench --release -- matmul --m 64 --n 48 --k 63 --dtype f32 --seed 42 --warmup 5 --samples 31 --format json
cargo run -p aixr-bench --release -- reduce --rows 32 --cols 513 --dtype f64 --format csv
cargo run -p aixr-bench --release -- elementwise --elements 4096 --verify-only
cargo test -p aixr-bench
~~~

The library also exposes `PreparedCase` for adapters and
`run_conformance` / `run_benchmark` for structured reports.

## Numerical methodology

Input values come from SplitMix64 and are converted to the requested dtype
before both engines see them. The scalar reference receives those same
values converted to F64, and has a separate implementation on plain Rust
slices. It does not invoke tensor-operator helpers.

For finite, bounded inputs the acceptance rule is computed independently
of candidate output. With unit roundoff `u` and arithmetic operation
count `q`, define `gamma(q,u) = q*u / (1-q*u)`. The per-element absolute
tolerance is:

~~~text
2 * (gamma(q,u_candidate) + gamma(q,u_reference)) * sum_abs_terms
    + 8 * (u_candidate + u_reference)
~~~

The factor of two and near-zero floor are a conservative declared margin.
Matmul uses `q=2*k` and a sum of absolute products; row sum uses the number of
summands and their absolute sum; the elementwise chain uses a 3-operation
bound and `(|a|+|b|)*|c|` because ReLU is 1-Lipschitz. This checks output
values for these controlled finite inputs; it is not a global model-level
precision guarantee. The runner rejects nonfinite comparison values and
incorrect shape/dtype. Reports include maximum absolute and relative
errors, relative L2 error, tolerance range maximum and violations.

## Timing and memory

The runner warms up both engines and uses alternating reference/candidate
sample order. It measures synchronous wall-clock time around execution
with output observed by a black box. Internal allocations and copies are
included; pre-generated input construction, conformance checking, report
formatting, and final output destruction are excluded. Sample nanoseconds
are preserved in the JSON report. Median, nearest-rank p95, minimum/maximum,
mean and population standard deviation are reported. Short measurements
can be dominated by timer, host scheduling and allocation overhead.

Memory values are only logical input/output payload lower bounds, not
measured RSS, allocator footprint, intermediate allocations or peak
memory. The reference precision is always F64, so comparing its timings
to F32 candidate timings is not an equal-precision speed ranking.
Neither timing is a GPU measurement. Use the same release build, machine,
workload, dtype, seed and sample configuration for follow-up measurements.
A deterministic FNV-1a-64 input fingerprint helps detect changed input
bytes, but is not a cryptographic digest. Results do not claim a universal
speedup.

Benchmark dimensions, total element counts, estimated work and sample counts
are bounded before allocating fixtures. `--verify-only` runs conformance
without collecting timing samples. Failed conformance prevents timing.

## Conformance-gated measured topology profile

`measure_cpu_profile` collects warm repeated-input and fresh-input first-call
native CPU execution samples **only after** independent F64 conformance
passes, validates each observed result bitwise against the qualified native
output, and constructs the planner's measured kernel profile with exact
shape/dtype, fingerprint, timestamp and sample count. Cold here means a
newly prepared input's first operation, **not** a hardware cache flush.
The scratch charge is an explicit conservative caller-supplied planning
budget, not measured RSS. Samples and combined fresh preparation are bounded.

~~~sh
cargo run --release -p aixr-bench --example profile_plan -- 'my-host|native-rust-cpu'
~~~

This example actually runs a 128×96×64 native MatMul, then feeds its
measurement into the existing freshness-checked topology scheduler. The
selected predicted duration comes from the measured warm p95, not an
invented profile. This is a CPU observation and analytical plan; no
physical link, accelerator or universal performance inference is made.
