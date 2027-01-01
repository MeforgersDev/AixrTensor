# Native recorded custom pointwise differentiation

A-C02 bounded extension: `Tape::custom_pointwise` attaches a caller-declared
pointwise local Jacobian diagonal to an already computed immutable same-tape
primal. Input/partial handles are validated for ownership, uniqueness,
existing indices, exact shape/dtype and bounded 1..=256 arity before publication.
The output node retains the primal tensor value but does not follow ordinary
primal graph edges through the custom node. Numeric VJP reads the saved
derivative values. Recorded VJP emits seed-times-partial nodes; recorded JVP
emits a sum of direction-times-partial nodes. Partials themselves are ordinary
recorded native graphs, so differentiating either transform composes through
their actual dependence on the original inputs and seed. A custom derivative
does not need to equal the built-in derivative of its primal. The deliberate
override test demonstrates this, with second and third derivatives of the
declared partial graph. No numerical approximation in the implementation.

Reference architectural comparison: JAX
[custom_derivatives.py](https://github.com/jax-ml/jax/blob/c4e3f5a3563e4ef34ba8c4dfa797ca4a47c17188/jax/_src/custom_derivatives.py),
`custom_jvp` custom tangent rule with reverse-mode transposition; Apache-2.0.
This pointwise native scope is not a general JAX callback, arbitrary dense
Jacobian, custom batching or Python tracing implementation. Caller is
responsible for correctness/integrability of declared local derivatives.

Tests in `crates/aixr-autograd/tests/custom_recorded.rs`: 99 scalar
two-input fixtures, polynomial analytical derivatives, mixed Hessian symmetry,
forward-over-reverse, explicit non-unit differentiable cotangent seed,
third derivatives; override and duplicate/foreign/shape/budget guards;
F32 vector Hessian and central-difference HVP checks. Existing higher-order
normalization scope is retained. Full integrated suite remains separate.

Scoped native results: 3/3 tests passed, 1,584 analytical scalar comparisons,
plus nine F32 Hessian entries and three central-difference HVP components
and intentional override/guard cases. Reference source exact commit
c4e3f5a3563e4ef34ba8c4dfa797ca4a47c17188, fetched custom_derivatives.py SHA256
a0ccfb31504c78518d96b46c065cf9933b564288ba8324199524e0dab954bb8d.
No JAX executable parity claimed.
