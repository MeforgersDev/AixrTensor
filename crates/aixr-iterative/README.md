# Aixr iterative

Native checked F64 CPU cyclic symmetric Jacobi eigendecomposition and
matrix-free (optionally Jacobi-preconditioned) conjugate gradient. No BLAS or
LAPACK linkage in the production library, no external numerical dependency
beyond Aixr core and sparse. Explicit F64 inputs only.

## Symmetric eigen
- Requires finite square rank-two matrix; accepts small asymmetry under
  relative symmetry tolerance after scaling by the maximum input magnitude,
  then averages the two triangles. Solves that averaged matrix.
- Normalize matrix magnitude, rotate cyclic row/column pairs based on a
  stable tangent formula that avoids division by tiny off-diagonal entries.
  Accumulate eigenvector columns, sort eigenvalues ascending with deterministic
  tie order. Uses the Frobenius off-diagonal stopping criterion relative to
  initial matrix Frobenius norm; returns sweep/rotation counts and achieved
  ratio. Nonconvergence within the sweep budget is an error.
- Handles empty, zero, repeated eigenvalues, and scale extremes. Degenerate
  eigenspaces do not have unique eigenvectors. Very tiny scaled entries may
  underflow and very large true eigenvalues may overflow; overflow errors
  rather than silent nonfinite results. No general nonsymmetric eigensolver,
  SVD, or claims of rank revelation. Dense cyclic Jacobi is not intended as
  a high-performance substitute for tridiagonal reduction on large matrices.

## CG
- Matrix-free operator exposes dimension, apply and diagonal. Dense Tensor
  and CSR implementations use native F64 and logical matrix entries; CSR walk
  uses stored nonzeros only and never densifies the sparse matrix. User
  operators must overwrite all outputs and provide finite results.
- Optional Jacobi preconditioning requires finite positive diagonal entries.
  Caller must guarantee symmetric positive definiteness; detected nonpositive
  curvature is reported, not a proof of global SPD. Dot products use native
  checked F64 arithmetic; extreme range can overflow or underflow and trigger
  error or nonpositive-curvature breakdown. No guarantee for indefinite or
  nonsymmetric systems, no GMRES.
- Optional initial guess. Target is absolute + relative × ||b||₂. True residual
  is recomputed before convergence; restart if recursively updated residual
  falsely meets target. Final residual is independently recomputed for all
  statuses (Converged, IterationLimit, NonPositiveCurvature). Iteration limit
  returns an approximate solution, not a success status.

## Tests and reference comparison

`cargo test --offline` and release: 9 tests each; clippy all targets -D warnings.
Analytic spectra, known independently rotated spectra (22 sizes), A Q = Q Λ
eigenpair residual and QᵀQ orthogonality, nonconvergence, near zero and extreme
scales, repeated roots, shape/domain controls, dense/CSR tridiagonal Poisson
systems through n=67, 18 random SPD known solutions, Jacobi diagonal system,
iteration-limit and operator failure checks.

### Inspected reference source (not copied into this crate)
Reference-LAPACK v3.12.1 commit
[6ec7f2bc4ecf4c4a93496aa2fa519575bc0e39ca](https://github.com/Reference-LAPACK/lapack/tree/6ec7f2bc4ecf4c4a93496aa2fa519575bc0e39ca),
LICENSE BSD-style (3-clause redistribution conditions and additional
disclaimer); see upstream LICENSE for exact terms.
Inspection of `SRC/dsyev.f` (lines 244–263) shows reduction via DSYTRD,
then DSTERF (values only) or DORGTR/DSTEQR (vectors). This is algorithmically
different from our cyclic Jacobi. `SRC/dgesv.f` (166–171) calls DGETRF and
DGETRS (direct LU solve), different from our iterative CG.
The source checkout is not vendored, compiled, or counted as project LOC.

### Executed independent native reference
Optional standalone C oracle calls the host's DSYEV and DGESV. The linked
system library file was liblapack.so.3.12.1; its ILAVER reported **3.12.0**,
so this runtime binary is not asserted to be an exact build of the inspected
commit. SHA-256
7efae004d2cafae3d37c7690bbf3c1ad9e4cd01db01c125755d2db74f7a565b1.
No external process is needed by production operations or default tests.

```sh
cc -O2 -Wall -Wextra -Werror reference/lapack_oracle.c \
   -o /tmp/aixr-lapack-oracle -Wl,-l:liblapack.so.3
cargo run --offline --release --example lapack_compare -- /tmp/aixr-lapack-oracle
```

Fixed seed same-input SPD matrices A = UᵀU + 0.5I and RHS, actual F64 execution:

| n | Jacobi sweeps | max abs eigenvalue difference | CG iterations | max abs solution difference | true residual norm |
|---:|---:|---:|---:|---:|---:|
| 3 | 4 | 4.440892099e-16 | 3 | 2.220446049e-16 | 3.330669074e-16 |
| 11 | 6 | 3.552713679e-15 | 11 | 7.174816297e-15 | 2.174276772e-13 |
| 29 | 7 | 2.131628207e-14 | 35 | 7.320533069e-16 | 1.800791767e-14 |
| 63 | 10 | 1.278976924e-13 | 81 | 1.232347557e-14 | 1.780110743e-12 |

CG relative tolerance 1e-12; eigensolver default. This comparison establishes
agreement on those inputs, not a universal accuracy or performance claim.
