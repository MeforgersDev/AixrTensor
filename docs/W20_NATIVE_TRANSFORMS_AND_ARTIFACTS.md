# W20: native vectorized adjoints, custom rules and portable specialization

## Native vmap and reverse differentiation

The previous vectorizer already rewrote each supported operation into a
single typed DAG with mapped axes normalized to the leading dimension. This
extension adds structural proof of unmapped output invariance. A requested
invariant output may have an arbitrary backward dependency cone, so long as
it contains only constants and unmapped external inputs. The compiler retains
an independent unbatched value; it never reads lane zero from an empty batch
or relies on comparing sample outputs. When the same invariant value is
consumed by a mapped operation, the native graph explicitly broadcasts it.
A dependence on a mapped input rejects even if some particular input values
coincidentally make the output constant. Nesting and zero-size batches are
tested.

The reverse-mode builder accepts separate output cotangent seeds and returns
per-input gradient tensors with independently requested output axes. It
accumulates all cotangent contributions from multiple outputs and shared
subexpressions, reduces broadcast dimensions back to each original operand
shape, normalizes vector/matrix/batched matmul geometry, and emits native
adjoints for addition/subtraction/multiplication/division, selected unary
and integer-power functions, unary chains, sum/mean, reshape, permute,
broadcast, concatenation/stack/slice, select, gather and float scatter-add.
Repeated gather indices accumulate through a native scatter-add operation.
Shared primal parameters return **per-lane** gradients; the API never
silently sums those lanes. Min/max subgradients, unsupported casts and
unsupported checked/effectful derivative rules explicitly reject. For
Abs/Relu the selected derivative at zero is zero. The typed DAG is revalidated
before execution and there is no host lane loop in the implementation.

The strict typed Vulkan dialect previously admitted F32 storage, layouts
and casts but not floating arithmetic. New resident F32 binary/unary,
selected-axis reduction and vector/matrix/batched contraction bridges use
existing actual F32 device kernels through the typed storage lease.
Broadcast and permutation are materialized by native device remap; the
typed lease never exposes an unchecked float pointer and no operand payload
is read back or staged through host memory. Admission checks dtype, actual
device health, dimensions, descriptor and dispatch limits, scalar work,
and conservative extra native backing for materialized operands, and
rejects unsupported nodes before the graph uploads or dispatches anything.
F64 arithmetic, unsupported floating unary functions and unsupported
typed effects remain explicit rejection cases. F32 row reductions use
existing compensated parallel accumulation, not bitwise-identical scalar
CPU accumulation, so numerical comparisons declare the tolerance.

## Registered custom native rule graphs

A registry holds immutable typed primal/JVP/VJP/mapped-batch rule graphs,
separately authored from the primal. Registration validates the external
floating tuple signature, including dtype, concrete shape and names for
every rule's inputs and outputs, distinct normalized mapped axes, and
allowed pure-effect subset. A streaming SHA256 digest identifies the
implementation; replacing a symbol requires its exact current registry
generation. A stale or foreign handle, invalid rule, conflicting shape,
unknown variant, failed cache admission or effectful rule rejects. Previously
admitted pure execution retains its immutable lease; subsequent admission
cannot use a stale compiled wrapper. Derivative mathematical equivalence
is not assumed from metadata and is checked independently in the fixtures.

The rule linker expands multiple registered tuple calls into one native
SSA graph. It verifies each call's exact input geometry even where native
arithmetic might accept unintended broadcasting, isolates private generated
identifiers, preserves constants and unique output bindings, and checks all
symbol generations collectively at compile/execute admission. No nested
host callback or per-call tensor readback implements the linked program.

## Portable specialization and registered symbol relocation

A validated provider specialization exports a canonical, versioned, length-
and SHA256-framed artifact containing symbolic typed IR, graph and constant
digests, explicit provider policy, input dtype/device/layout/backing span,
effects, native region membership and output shapes. It excludes process
identity, UUID-specific session identifiers, device handles and machine
addresses. Loading independently parses within a byte limit, validates
framing, encoding, constant and graph hashes, checks caller policy, verifies
the entire graph and actual input layout/runtime capability, and recompiles
symbolic regions locally. The resulting plan must match the declared
requirements. The ordinary plan cache is not modified by either accepted
or rejected artifact restores. SHA256 integrity is not a digital signature
or authorization to load arbitrary executable code. The format does not
embed machine-code kernels.

The registered artifact additionally records the symbol, immutable
implementation digest and rule selector. A new registry may relocate the
symbol only after registering the identical implementation and validating the
inner native specialization; the loaded graph must exactly equal that rule.
A changed implementation or foreign/stale registry generation cannot
execute the artifact. This supports portable **native typed graph symbols**,
not arbitrary external host shared-library/plugin functions or serialized
GPU pipelines.

The ordinary aixr-provider CLI supports saving and loading the symbolic
artifact while keeping exact AXTBIN data input/output:

    aixr-provider graph.json input.axtbin output.axtbin --save-plan plan.axrplan
    aixr-provider plan.axrplan input.axtbin output2.axtbin --load-plan

An explicit native provider policy is required for native artifact load,
and the original standalone graph file is unnecessary.

## Actual pinned source comparison

These are independently implemented native Rust rules; no external code was
copied. JAX and IREE source and license files were retrieved at the exact
commits below; their runtime was not executed as part of this crate test.

| Source pin / file | Relevant source evidence | Native equivalent |
|---|---|---|
| [JAX a910e9f3](https://github.com/jax-ml/jax/tree/a910e9f3ebccc0e33b30e6c26f329f664b5b221f), Apache-2.0, jax/_src/interpreters/ad.py | get_primitive_transpose line 304 and backward_pass3 line 313: reverse traversal, per-value accumulation and primitive transpose rule selection. SHA256 1dfb9d055d0b1a0ee1f094756731eba2fed8c12dc6d01913b77ee15d4ef60889 | vmap/reverse.rs lower_vjp, accumulate and per-op adjoints compiled to ordinary typed DAG |
| same pin, jax/_src/custom_derivatives.py | custom_jvp line 88, custom_vjp line 534: user-supplied derivative functions, separate from primal tracing. SHA256 e086e45766466aed1d8cb437a71edf880e5a53cb3cb413ec60d22f52a35f1f9d | custom_primitive.rs Registry, immutable rule graph signatures, native compile/link |
| same pin, jax/_src/export/_export.py | Exported.serialize line 298, deserialize line 332: export with derivative order, reconstruct with custom-call trust boundary. SHA256 c969f5b0931e8b6acf1164f5cf6a4d09cce8d6ca8ede686c15f78afc56628b69 | typed_provider/artifact.rs and registered symbol frame, local capability revalidation |
| [IREE 07c56e2c](https://github.com/iree-org/iree/tree/07c56e2c0c88bc93d6a7b182413cd7cb2501d98b), Apache-2.0 WITH LLVM-exception, runtime/src/iree/vm/bytecode/module.c | iree_vm_bytecode_module_query_required_features line 1046: archive parse, FlatBuffer verification, declared feature requirements. SHA256 ec0a17cdc8381972526d96e51455aae40495179d3b854c1e83f820262dd4a40b | native artifact version/digest/framing, local plan requirements recomputation |

JAX license SHA256 cfc7749b96f63bd31c3c42b5c471bf756814053e847c10f3eb003417bc523d30;
IREE license SHA256 579fa63489ca4714793e90fa778b320f84527d7ebee37f1798db487e80c13cc0.

## Verified fixtures

- F64 native CPU batched reverse mode: 380 independent analytic and
  finite-difference scalar gradients across batch 0/1/3/11/23 with
  matrix/vector contraction, shared parameters and multiple output seeds,
  maximum absolute finite-difference deviation 1.8788504085875957e-10;
  77 exact repeated-index gather/slice/select derivatives; unmapped
  invariants survive nested and zero-size batches.
- Actual SoftwareCpu Vulkan native F32 reverse-mode: 136 bit-exact CPU
  gradient and independent dyadic analytic comparisons, 17 primal row
  reductions within two relative F32 epsilons (max absolute 1.5258789e-5),
  10 actual device dispatches, 356 tensor-upload bytes. Actual strict
  matrix VJP: 209 exact CPU plus independent primal/gradient scalars,
  9 actual device dispatches. Existing native I32
  vmap vs eight independent calls retained 10/40 dispatches, 204/512
  upload bytes; peak live backing 804/160 bytes (not a universal speed or
  memory comparison).
- Custom CPU rule tuples: 400 exact analytic primal, JVP and VJP scalar
  values, maximum independent finite-difference discrepancy
  1.120694648193421e-10; 42 exact explicit custom batched results.
  Linked two native tuple calls into one native CPU region, 9 exact values.
  Actual SoftwareCpu Vulkan custom primal/JVP/VJP/batch rules: 70 exact
  CPU-parity scalars, 27 device dispatches.
- Portable CPU artifact: 1,208 bytes, 555 exact independently expected values
  in 37 independently admitted runs, 1,224 malformed framing, corruption,
  forged metadata, incorrect graph/constant digest, policy or layout rejects.
  Separate 13 real CLI processes generated 195 exact scalar results,
  after removing the original graph file. Separate native Vulkan context
  reload: 225 exact independently expected values, 30 actual dispatches.
  Registered symbol artifact relocated into fresh registry/state/context;
  204 sampled malformed envelopes rejected.
- Actual SoftwareCpu Vulkan F32 bridge: 228 bit-exact IEEE/finite binary
  scalar comparisons, 752 unary/reduction comparisons, maximum absolute
  discrepancy 9.5367431640625e-7; 81 exact independent F32 vector,
  matrix, batched-broadcast and empty-K contraction scalars; empty sum/mean and invalid empty
  extrema, unsupported-graph and foreign-lease rejection before traffic.

Reproduce using native Rust tests (no Python dependency):

    cargo test --locked -p aixr-pipeline-runtime --features vulkan
    cargo test --locked -p aixr-pipeline-runtime --features vulkan -- --ignored --test-threads=1 --nocapture --skip actual_provider_ort_same_model
    cargo test --locked -p aixr-typed-graph --features vulkan
    cargo test --locked -p aixr-typed-graph --features vulkan -- --ignored --test-threads=1 --nocapture
    bash crates/aixr-pipeline-runtime/tests/reference/run_provider_ort.sh
    bash crates/aixr-onnx/tests/reference/run_typed_gpu_coverage_ort.sh

Actual native qualification here is software Vulkan only. Physical Intel
Arc/other hardware, arbitrary third-party native plugins, unsupported
derivative/effect rules, shape-polymorphic artifacts and higher-order
custom-call AD remain separate unqualified capabilities.

Final independent test run: 50 regular typed-graph tests, 19 existing/new
typed software Vulkan tests plus the separately run new vector/matrix
matmul test (20 distinct native typed tests), 34 regular pipeline tests
and 18 distinct actual pipeline software Vulkan tests. Strict Clippy with
all targets for the Vulkan, typed-graph, pipeline-runtime and ONNX coverage
crates, workspace rustfmt, and all selected native tests passed. The
Vulkan validation messages contained no VUID or synchronization hazard.

Actual ONNX Runtime 1.22.0 same serialized model coverage:
[W20_TYPED_GPU_COVERAGE.json](W20_TYPED_GPU_COVERAGE.json) records **111
strict software Vulkan successful cases with 1,264 exact scalars**, including
12 F32 Add/Mul/Neg/MatMul cases with 156 exact independent CPU/ORT/native
scalars. Nine F64 arithmetic cases remain rejected before device traffic
(and successful in the independent CPU/ORT comparisons). The previous W19
99 native / 18 unsupported case report remains unchanged as historical
evidence. A separate mixed-provider reference fixture now uses F64
arithmetic (because F32 is newly native); independent same-file ORT result:
12 runs, 228 exact scalar outputs. The real mixed native/CPU/provider test
retains three separate regions and 608 exact outputs across 32 executions,
with checked-overflow rollback and resident input validation.

### Bounded qualification

- X01: native transformed graph, mapped/unmapped axes, structural invariance,
  nested/empty batching, native VJP and JVP, independent scalar and
  finite-difference proofs, and actual strict F32/I32 native dispatch and
  allocation observations. Unsupported derivative and effect rules reject.
- X02: registered custom native typed tuple primitive, immutable implementation
  digest, independently authored native JVP/VJP/batch rules, linked calls,
  independently checked mathematical results and generation invalidation,
  signature and effect rejection.
- X04 (including registered native graph symbol relocation): portable
  versioned native symbolic compiled specialization, constant and graph
  digest, declared provider/dtype/layout/effect requirements rechecked by
  actual local compile; fresh-process native execution, fresh registry
  and native device-context relocation, corrupt and unsupported metadata
  rejection. This does not include arbitrary external native shared-library
  symbols or machine-code/GPU-pipeline caches.

No claim is made about code-generation cache (X07), arbitrary dynamically
loaded providers (PVD01), physical GPU coverage or all JAX/IREE functionality.
