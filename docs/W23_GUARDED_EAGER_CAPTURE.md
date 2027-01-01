# Native guarded eager capture

The new aixr-core module records explicit native Rust tensor operations into
bounded, immutable SSA segments. On a cache miss the supplied pure tracing
closure performs each native operation immediately while recording its
operand handles, operation attributes and output metadata. A successful trace
stores only the plan and guards, not the tensor payloads or the closure.
On a cache hit native operations are dispatched from that plan without
re-running the tracing closure or recording a second plan.

The guards include exact input dtype, shape, strides, offset and backing
storage length. Optional designated input-value guards compare actual IEEE
bits, including signed zeros. Keys carry program, revision and segment
identities. The caller must advance the key or explicitly guard external
value-dependent specialization and version any captured static values.
The tracing wrapper exposes shape/dtype rather than raw tensor contents
and rejects handles from a different trace. This does not intercept
arbitrary Rust functions or infer arbitrary external control dependencies.

A cache contains bounded LRU variants. Input/guard budgets are checked before
recording, and operation shape/work/value/retained-logical-byte budgets
before every dispatch. Shape guard misses trace distinct variants;
failed traces are not cached, and failed replays do not retry a user closure.
Actual supported operations include binary broadcast arithmetic, rank-two
matmul, unary nonlinear operations, reductions, reshape, permutation,
broadcast views, contiguous materialization and dtype cast.

An explicit effect call is a graph break. The caller's callback executes
once, returns its actual value and is never inserted into the cached pure
plan. The caller passes that returned tensor into a later segment to resume.
If its metadata differs, the downstream segment alone acquires a new guard
variant; the earlier effect is not automatically retried. This API does not
claim transparent arbitrary-code capture, arbitrary opaque side-effect
analysis, automatic dynamo-style Python tracing or optimized native machine
code emission.

Focused tests run 36 native eager/break/resume invocations, alternating
data/layout/dtype and callback result geometry, with 702 exact F64-bit
output comparisons against directly composed native eager operators,
67 replay hits versus 5 successful captures, and exactly 36 callback
executions. Separate tests verify signed-zero value guard, program revision,
LRU eviction, malformed handle and budget rejection, and callback failure
without replay. All three focused native tests and strict scoped Clippy pass.

Reference design: PyTorch Dynamo guarded output-graph organization at
[ba56102](https://github.com/pytorch/pytorch/tree/ba56102387ef21a3b04b357e5b183d48f0afefc7),
not a build/runtime dependency.
