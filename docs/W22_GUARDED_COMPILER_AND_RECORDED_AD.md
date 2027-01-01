# Reusable symbolic shape artifact and differentiable native transformations

## Guarded shape-polymorphic graph program

The version-one dynamic graph API remains compatible with existing fixed axes,
symbols, equality, broadcast and inferred reshape declarations. New declarations
allow integer expressions in input dimensions, reshape dimensions and expected
output shapes. Each expression compiles to a bounded postfix program using
immutable numbered symbol slots. Direct symbolic input axes bind the slots;
derived axes may precede their direct binders. Repeated symbols must agree.
There is no ambiguous algebraic solving or shape guessing.

The expression vocabulary is constant, symbol, add, subtract, multiply,
exact-divide, floor-divide, modulo, min and max. Arithmetic is checked at
every intermediate; nonintegral exact division, underflow, overflow and zero
divisors are errors. Comparison guards support equality, inequality and ordered
relations, plus a separate divisibility constraint. Guards operate on shape
metadata; dimensions are checked against rank, extent, tensor elements,
cumulative logical elements and scalar-work limits. The concrete graph
validator remains a separate authority before native tensor creation.

`GuardedArtifact::compile` checks count/rank/dependencies, symbol bindings,
bounded expression bytecode and statically declared outputs. An artifact
retains compiled expressions and a static graph template without the
expression trees. Each call to `specialize` / `run` builds fresh invocation
slots and guards; artifacts are immutable and concurrently reusable. Concrete
layouts and native graph metadata still materialize and undergo validation per
shape. This is actual shape-polymorphic CPU graph-program reuse, **not**
shape-independent GPU shader binary reuse or target-native JIT compilation.
The native CLI supports a bounded sequence of input files from one artifact:
```sh
aixr-dynamic guarded-run GRAPH INPUTS_1 INPUTS_2
```
Each successful invocation emits one JSON line with its guard instruction count,
symbol count and real native run report. A later invalid input returns an error;
earlier streamed results are not retrospectively withdrawn.

Example dimension declaration:
```json
{"expr":{"mul":[{"symbol":"B"},{"symbol":"K"}]}}
```
and a divisibility guard:
```json
{"kind":"divisible","dividend":{"symbol":"K"},"divisor":{"fixed":2}}
```

The fixture compiles exactly 29 expression/guard instructions and two slots.
One immutable artifact executes 50 distinct shapes (B=1..10, K=2..10 step 2),
6,600 exact F64 outputs versus independent hand arithmetic and the existing
scalar reference executor. Forty concurrent shape invocations also execute
natively. Seven bad input/guard configurations, invalid exact division,
underflow, overflow, zero divisors and deep expressions reject, without
poisoning later valid use. Existing shape-inference and CLI tests pass.

In a separate opt-in verification, a *single* independently encoded equivalent
dynamic ONNX graph (Reshape, Concat, Add, Shape, Mul, Reshape) is run through
the official native ONNX Runtime 1.22.0 CPU library. The same 50 shape pairs
and both outputs compare bit-for-bit: **6,600 exact F64 values**. The JSON
artifact and ONNX model are different formats with equivalent mathematical
operations, not the same serialized model. The reference process uses its own
ORT tensors; there is no ORT production runtime dependency or Python code.
```sh
ORT_HOME=/path/to/onnxruntime-linux-x64-1.22.0 \
  sh crates/aixr-dynamic/tests/reference/run_guarded_ort.sh
```

## Compositional derivative graph

The existing numeric first-order Tape APIs are unchanged. New APIs record
actual derivative computations as native Tape operations rather than saving
detached result tensors.

- `backward_graph` creates a differentiable scalar reverse graph.
- `vjp_graph` accepts a differentiable seed, preserving both primal and seed
  dependencies; repeated parents accumulate recorded adds.
- `differentiate` returns an explicit shaped zero for disconnected or constant
  roots.
- `jvp_graph` propagates true native forward tangents through reachable primal
  operations (a seeded intermediate is a local perturbation boundary). A
  tangent graph can itself be differentiated. This permits actual
  forward-over-reverse Hessian-vector products without dense Hessians.
- `jacobian` builds a dense tensor using actual native reverse basis VJPs.
  `hessian` differentiates the recorded scalar reverse graph and returns an
  actual dense Jacobian of that gradient; it preserves the original tape.
  Dense axes are `output.shape ++ input.shape` and bounded.
- The derivative recording transaction checks source node, new retained node
  and cumulative newly retained logical element limits. An error rolls back
  appended nodes. These bounds do not claim transient kernel memory or process
  RSS limits.

The supported recorded-rule subset covers arithmetic, vector/batched
matrix products, exp/log/sqrt/tanh/sigmoid/silu, reduction and broadcasting,
logsumexp, softmax/log-softmax, view transformations, reshape/permutation,
slice, concat/stack, gather/index-select/scatter-add, casts, and piecewise
extrema/abs/relu/clamp rules with the existing first-order tie/domain
conventions and frozen masks. Non-smooth higher derivatives at breakpoints
have no general mathematical meaning. The numerically specialized
normalization adjoints are deliberately not decomposed into unstable graph
formulas; recorded higher-order normalization errors explicitly, while the
existing optimized first-order path is unchanged. General custom-rule
registry integration and device differentiation remain open.

Verification includes fifth-order scalar polynomial differentiation, analytic
dense Hessian symmetry, exact rectangular matmul Jacobian and Hessian,
native forward-over-reverse HVP plus independent hand/central-difference
oracles, softmax and log-softmax Jacobians including differentiable seed
dependencies, repeated-index/scatter second derivatives, broadcast
logsumexp, rollback and foreign-handle rejection, disconnected graph
isolation, and 32 deterministic nonlinear mixed broadcast/division/SILU
fixtures compared with independent analytic gradients and finite-difference
HVPs (192 components).

## Source-design comparison (not copied)

The pinned primary implementations used for comparison are:

- JAX Apache-2.0:
  [shape algebra and solving](https://github.com/jax-ml/jax/blob/a910e9f3ebccc0e33b30e6c26f329f664b5b221f/jax/_src/export/shape_poly.py)
  `_DimExpr` (421), `solve_dim_vars` (2007). Aixr uses an intentionally
  bounded direct input binding and integer postfix evaluation instead of JAX's
  generalized constraint solving and compiler ecosystem. Inspected SHA-256:
  `c78b12dd9244bf2bd5ea1cae747d7f370334ae91aea1ec8185fa4c84d3fea571`.
- PyTorch BSD:
  [symbolic ShapeEnv](https://github.com/pytorch/pytorch/blob/ba56102387ef21a3b04b357e5b183d48f0afefc7/torch/fx/experimental/symbolic_shapes.py)
  (3555). Aixr has explicit user-declared guards and immutable artifacts, not
  Dynamo's arbitrary Python operation capture. Inspected SHA-256:
  `5149dde2ea39f25fe40933abcc2519b823fa77ca1f988489f96e96f8c63ca4b4`.
- JAX Apache-2.0:
  [mixed-mode API](https://github.com/jax-ml/jax/blob/a910e9f3ebccc0e33b30e6c26f329f664b5b221f/jax/_src/api.py)
  `jacfwd` (704), `jacrev` (789), `hessian` (859). Aixr now implements
  actual recordable forward and reverse transforms in Rust; it does not claim
  JAX transformation or backend coverage. Inspected SHA-256:
  `75815880817d01170a12a72f72223965175a3e99d2ca3abe2bd70202809c83e2`.

A-C01: demonstrated bounded graph-native symbolic artifact reuse and actual
external equivalence (50 shapes), not general symbolic target-code caching.
A-C02: substantial recorded higher-order AD and mixed-mode implementation;
normalization-specific higher-order, custom primitive AD integration and
device/higher-order coverage remain outside the demonstrated subset.
