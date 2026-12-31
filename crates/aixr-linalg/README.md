# Aixr linear algebra

Native checked F64 CPU matrix routines. Callers may explicitly convert F32
tensors with `tensor.cast(DType::F64)`; this is not a native F32 factorization.
Logical tensor views are respected. Factor buffers are private.

## Factorization and solve contracts

- **LU** (`Lu::factor`): square Doolittle factorization with partial row
  pivoting (first maximum on ties). P maps factor rows to original input rows:
  PA = LU. L has unit diagonal. Extract lower/upper factors and permutation;
  solve vector or matrix RHS without repeated factorization. `log_determinant`
  returns sign and logarithm of absolute determinant (preserves scale for
  large/small determinants); conversion to scalar errors on overflow and may
  underflow to signed zero. Singular/tolerance-failed decomposition returns an
  error instead of reporting an exact determinant.
- **Cholesky** (`Cholesky::factor`): square SPD lower factor LLᵀ. Check
  symmetry with separate absolute/relative tolerance. Lower triangle is
  authoritative for accepted approximate symmetry. Pivot threshold applies
  to the Schur-complement diagonal before taking its square root. Solve via
  forward and transposed backward substitution; log determinant is twice
  the sum of log positive diagonal factors.
- **Triangular solve**: lower or upper, optional unit diagonal (stored
  diagonal ignored but still finite), vector/matrix RHS. Require the unused
  triangle to be exactly zero. Nonunit pivots must exceed tolerance.
- **Householder QR** (`Qr::factor`): rectangular or square, thin dimensions
  M×P and P×N with P=min(M,N). Store normalized reflector tails and coefficients
  compactly, derive explicit Q in reverse reflector order. Scaled column norm
  avoids squaring huge/tiny entries directly. QR is unpivoted: the count of
  accepted diagonal pivots is **not** a rank-revealing numerical rank estimate.
  Rectangular least squares for M>=N uses Qᵀ applied to RHS and triangular
  solve; it does not form normal equations and rejects missing/tolerance-failed
  diagonal pivots. No rank-deficient minimum norm or underdetermined solver.

Tolerance is `absolute + relative * max(abs(input))`, finite, nonnegative;
default relative is 32×f64 epsilon, absolute zero. Exact mode rejects computed
zero pivots only. This threshold is not a condition number estimate. LU and
Cholesky reject failing pivots; QR can still return factors for rank-deficient
input, but least squares checks its diagonal. Finiteness is checked on inputs
and arithmetic intermediates, so extreme dynamic ranges can fail even when
the final mathematical result is representable. No promise of avoiding all
intermediate overflow. Underflow follows F64 arithmetic.

Zero-order square systems have determinant 1 and solve empty RHS. Thin QR
supports zero dimensions. Input shape, RHS dimensions, and dtype validated.

## Independent verification

`cargo test --offline` and `cargo test --offline --release -- --nocapture`:
13 tests each. `cargo clippy --offline --all-targets -- -D warnings`: pass.
Tests use independent matrix product and recursive determinant expansion
(not the production operators or external BLAS). Analytical known solutions,
pivot permutation reconstruction, 14 random diagonally dominant systems
and SPD systems with 3 RHS, 154 rectangular/square QR reconstructions and
QᵀQ orthogonality, multiple-RHS least-squares residual orthogonality, tiny
subnormal and large scaled columns, singular and nearly singular rejection,
determinant overflow/underflow, nonfinite input and intermediate rejection,
transpose views, and empty shape behavior tested.

Hilbert(8), alternating ±1 true solution, independently computed RHS:
normwise backward error = ||Ax-b||inf / (||A||inf ||x||inf + ||b||inf).

| Solver | Backward error | Max absolute forward error |
|---|---:|---:|
| LU | 3.311744818e-17 | 2.090763646e-7 |
| Cholesky | 3.311744818e-17 | 1.314607335e-7 |
| QR least squares | 6.623489636e-17 | 1.976265993e-7 |

Small residuals do not imply tiny forward error on ill-conditioned systems.
No speed claims: algorithms are scalar dense CPU, no SIMD, BLAS, Python,
eigendecomposition, SVD, sparse factors, batched solvers or GPU.
