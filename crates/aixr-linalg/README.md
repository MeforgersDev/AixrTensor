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
  diagonal pivots. For rank-deficient or underdetermined cases use the SVD solver below.

- **Pivoted QR** (`PivotedQr::factor`): column-pivoted, rank-revealing thin
  QR with explicit permutation and numerical rank threshold.
- **SVD** (`Svd::factor`): thin one-sided Jacobi decomposition of general
  rectangular real matrices, including rank-deficient and underdetermined
  systems. Singular values are descending; range-safe scaled projections
  support a minimum-norm least-squares solution. `pseudo_inverse` materializes
  the tolerance-truncated Moore-Penrose inverse, without an identity matrix
  or normal equations. Its separate work limit bounds reconstruction.
- **Symmetric eigen** (`SymmetricEigen::factor`): bounded cyclic Jacobi
  similarity rotations on a scaled real symmetric matrix. Eigenvalues are
  ascending and corresponding orthonormal eigenvectors are columns. The
  lower triangle is authoritative within the supplied symmetry tolerance.
  Explicit order, sweep and estimated arithmetic-work limits reject excessive
  work. Convergence uses a maximum scaled off-diagonal-entry tolerance and
  is normwise, not a guarantee of relative accuracy for tiny eigenvalues.
  Degenerate eigenspaces have no unique basis.
  Batched matrices preserve leading dimensions and have explicit matrix-count,
  element and aggregate work limits; no partial results are returned.
- **Spectral operations**: reconstruct a symmetric matrix from supplied
  spectral weights; compute its principal positive-semidefinite square root,
  or its strictly positive-definite inverse square root for whitening. PSD
  square roots clip only negative eigenvalues within the supplied tolerance;
  inverse roots reject eigenvalues at or below tolerance. Each operation has
  an explicit work limit.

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
The spectral tests also independently check A Q = Q diag(lambda), Q^T Q = I,
reconstruction, known indefinite/repeated spectra, extreme global scales,
square roots, whitening, and the four Moore-Penrose identities (including
rank-deficient, rectangular and empty matrices). Use `cargo test --locked
-p aixr-linalg --test spectral` to run these fixtures.

The routines are scalar dense CPU implementations: no external BLAS or Python,
no general nonsymmetric eigensolver, sparse factorizations, batched solvers or
GPU factorization claim.
