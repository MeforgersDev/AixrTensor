# Differentiable tuple-carry scan and bounded control flow

The native training graph now supports an independent `ScanPlan` compiled from
statically typed F32/F64 graph regions. Its interface accepts a tuple of carried
tensors, zero or more scanned tensors, and shared tensors (including trainable
parameters). Each scanned input specifies its axis and traversal direction;
each stacked output independently specifies its output axis and direction.
A carry's shape/dtype must remain invariant. The actual iteration count can
be zero, can be the common sequence extent, or can be a bounded loop count
with no sequence inputs. A checked scalar post-body predicate may terminate
early; an initially false predicate performs no iteration.

The body is a reusable native float graph or signature-matched nested
conditional regions. The condition graphs are explicit native primal
executions that return numerical zero or one. Both branches are statically
validated; only the selected branch runs. Branch predicates and loop
termination are **discrete** decisions. The differentiable region records
exactly the selected branch and executed iteration sequence, with neither a
surrogate derivative of the branch nor a derivative of iteration count.
At a discontinuous path boundary a general classical derivative does not
exist. The implementation is bounded and does not claim unbounded dynamic
while compilation or arbitrary typed nonfloating carry integration.

Every differentiable body operation is lowered by the same checked native
graph-to-Tape dispatcher as ordinary static training. One shared tape
preserves dependencies across all carry transfers and reuses the same shared
parameter variables. Native slice/reshape/stack operations connect sequence
inputs and outputs to the tape; the backward API accepts multiple independent
output seeds, accumulating contributions in deterministic order. A zero-step
iteration yields the initial carry and correctly shaped empty scan tensors,
without recording a body. Gradients of untouched inputs are disconnected.

Before allocating native forward tensors, compile and invocation admission
check region/depth limits, all body signatures and invariant carry metadata,
scan axis/rank/sequence lengths, declared output shapes, finite external
values and conservative logical-element, work and tape-node bounds. Reverse
seeds have exact shape/dtype, finite values, storage bounds and aggregate
work restrictions. A failed invocation produces no externally visible
partial recurrent state. The statistics distinguish planned versus executed
iterations, predicate checks, selected branch visits, admitted cost and actual
retained tape nodes.

## Verification

The deterministic suite exercises 40 distinct reusable scan invocations,
two simultaneous carries (scalar and vector), two differently oriented
scanned inputs, differently oriented outputs, a shared trainable coefficient,
selected branch histories, bounded early exit, explicit loop count, empty
sequence and initially false execution. Native outcomes are checked against
an independent scalar recurrence. For every differentiable input, multiple
seeded output contributions are compared with independent central
differences of that recurrence, with stable branch/termination decisions
verified on both sides of the finite difference, covering 726 independently
compared gradient components. Invalid carry signatures,
scan axes, branch signatures, sequence extents, trip count, invocation
budgets and reverse seeds are rejected.

The optional native ORT gate builds independent equivalent ONNX Scan/Loop
graphs with standard protobuf encoding; the native ScanSpec and ONNX graph
remain different formats with equivalent semantics. Actual verified output:
24 native Scan invocations and 396 bit-exact F64 values; 12 bounded early
Loop invocations and 189 bit-exact F64 values. Executed loop lengths were
2, 3, 4, 5, 7 and 8. Total: 36 actual ORT runs, 585 bit-exact F64 values.
```sh
ORT_HOME=/path/to/onnxruntime-linux-x64-1.22.0 \
  sh crates/aixr-graph-grad/tests/reference/run_scan_ort.sh
```

Primary reference designs: JAX Apache-2.0
[scan/while transformations](https://github.com/jax-ml/jax/blob/a910e9f3ebccc0e33b30e6c26f329f664b5b221f/jax/_src/lax/control_flow/loops.py)
(`scan`, transpose, `while_loop`) and ONNX Runtime MIT
[CPU loop implementation](https://github.com/microsoft/onnxruntime/blob/f217402897f40ebba457e2421bc0a4702771968e/onnxruntime/core/providers/cpu/controlflow/loop.cc)
(`LoopImpl::Execute`). This is a native append-only tape pathwise transform
with bounded finite execution history, not JAX's general transposition/compiler
ecosystem, and does not extend the existing ONNX importer. No Python or ORT
dependency is introduced into production execution.
