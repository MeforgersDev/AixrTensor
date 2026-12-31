# Native second-order formula differentiation

Native finite F64 scalar DAG evaluation with independent second-order
directional dual and differentiated reverse Hessian-vector products (HVP).
Dense Hessian assembly uses basis directions with explicit work limits.
Nonsmooth and unsupported derivative domains fail closed.

```sh
cargo test -p aixr-formula-numeric
cargo run --release -p aixr-formula-numeric --example numeric_lab
```

The known analytic and independent central finite-difference fixtures
verify primal, gradient, Hessian, directional HVP and adjoint identity.
A 100-point comparison measured maximum absolute HVP error 2.480e-11.
Softsign and SiLU experiments test numerical stability of known formulas,
not claims of newly invented mathematics or speed. JAX was inspected at
source level; see [REFERENCES.md](REFERENCES.md). External engine execution
and GPU acceleration are NOT_RUN.
