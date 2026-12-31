# Aixr sparse

An independent native Rust CPU matrix implementation backed by canonical
coordinate lists (COO) or compressed sparse rows (CSR). Matrices support F32
and F64, including mixed-precision multiplication (promotes to F64).

## Contracts
- Shapes are rank two and checked for area overflow. COO accepts unsorted
  coordinates; bounds and finiteness are checked before sorting. Duplicate
  coordinates are summed in original input order in their native dtype.
  Exact cancellation and explicit zeros, including negative zero, are removed.
- CSR input requires exactly rows+1 row pointers, starting at zero, monotonic,
  ending at nnz, and equal index/value lengths. Row columns must strictly
  increase and lie inside the matrix. Explicit zero and nonfinite values are
  rejected. Internal buffers are private with read-only accessors.
- Implicit entries represent positive mathematical zero. This is a finite
  sparse algebra, not a drop-in IEEE NaN/Inf or signed-zero preserving dense
  representation. All dense multiplication inputs are checked finite,
  including unused entries, and nonfinite products or running sums return
  errors. F32 additions/multiplications use F32; F64 uses F64. No approximate
  dropping threshold is used.
- Dense conversion respects logical tensor views, including transposes.
  COO/CSR conversion and transpose never create a dense matrix.
- Sparse–dense multiplication accepts [M,K] × [K,N] or [K]. It walks nonzeros
  in ascending K order and updates only dense destination rows.
  Sparse–sparse multiplication walks contributing rows of B, accumulating
  touched columns in a per-row ordered map, then emits canonical nonzeros.
  No fully dense sparse operand or intermediate is constructed. The result
  can itself be dense in structure; sparse format does not guarantee savings.
- Rows reduces axis 0; Columns reduces axis 1; All returns a scalar. Sum,
  mean, min and max include implicit zeros. An empty sum is zero; empty mean
  is NaN; min/max of an empty nonempty-output lane returns an error.
- Storage reports native index width, values, index buffers (including CSR
  row pointers) and equivalent dense values. These are logical buffer sizes,
  not RSS, allocator capacity, or object header sizes. Empty density is zero.
  Vector allocations use checked reservations; standard library BTreeMap
  node allocation follows Rust's default allocator OOM behavior.
- No Python, unsafe code, external numerical framework, GPU execution,
  batching, sparse gradients, compressed index widths, or SIMD in this crate.

## Verification
`cargo test --offline` and `cargo test --offline --release`: 15 tests each.
`cargo clippy --offline --all-targets -- -D warnings`: passing.
Coverage includes malformed CSR/COO, duplicate order/cancellation, shape and
arithmetic overflow, nonfinite data, implicit-zero reductions, noncontiguous
tensor input, zero dimensions, double transpose, randomized coordinate
canonicalization, 143 shape combinations in both F32 and F64 against an
independent dense F64 oracle, comparison with core matmul, fractional F32 error
bounds, and a [2,1,000,000,000] sparse output containing only two nonzeros.

## Measured sparse vs dense core
`cargo run --offline --release --example sparse_bench`. Same F32 [257,251] ×
[251,129] matrix products, identical values for both implementations, prebuilt
CSR, 2 warmups and 9 alternating measurement samples. Timings include output
allocation and execution, not output destruction or construction of the input
CSR. Measured CSR construction is shown separately for reproducibility. This
is a shared virtual host; timings vary, particularly p95 and one-sample
construction times. Baseline is existing core matmul, not optimized BLAS or
the separate optimized CPU crate. Every output had max absolute difference 0.

| Actual density | CSR bytes | Dense bytes | CSR build ms | Core p50/p95 ms | CSR p50/p95 ms |
|---:|---:|---:|---:|---:|---:|
| 1.0371% | 10,092 | 258,028 | 0.2316 | 13.0024/14.7650 | 0.1871/2.1047 |
| 5.0258% | 40,968 | 258,028 | 4.1458 | 8.7753/19.1611 | 0.5296/3.8764 |
| 19.6785% | 154,392 | 258,028 | 0.2632 | 5.0646/6.5988 | 3.3483/5.3677 |
| 59.7563% | 464,628 | 258,028 | 0.6317 | 8.6057/14.3669 | 12.7502/39.3362 |
| 99.6078% | 773,112 | 258,028 | 0.5462 | 8.3584/21.0669 | 19.7373/22.6992 |

High densities were slower and larger. These observations do not establish a
universal sparse/dense break-even point.
