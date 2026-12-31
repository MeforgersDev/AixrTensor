# Typed graph persistent job session

The W10 typed graph now has an explicit persistent job session. This uses
the existing native bounded `aixr-cpu-executor::CpuPool` instead of spawning
one OS thread per graph or routing through an external framework. One job
runs one graph on one worker. Nodes inside a graph retain their existing
strict native dispatch/order. Concurrent host callers may run multiple
admitted jobs independently. Not a generic runtime replacement, not
node-parallel or GPU execution, and no performance claim.

## API

```rust
use aixr_typed_graph::{
    CancellationToken, SessionConfig, TypedSession, WorkerConfig,
};
let session = TypedSession::new(&graph, &limits, SessionConfig {
    workers: WorkerConfig { workers: 2, queue_capacity: 4 },
    max_inflight_jobs: 6,
    max_inflight_logical_bytes: 1024 * 1024,
})?;
let result = session.run(owned_external_inputs, &CancellationToken::new())?;
let stats = session.stats();
session.shutdown()?;
// result is still owned and usable.
```

One immutable validated graph snapshot is retained from `new`; external inputs
are validated against it, never replan the DAG. Graph changes require another
session. Run accepts an owned TensorSet, returns an owned JobReport containing
an exact typed ExecutionReport, job ID and observed OS worker ThreadId.
Results have no float conversion of I64/Bool. The graph does not retain
handles to returned outputs. Ordinary unprepared execute API remains available.

Admission is immediate rejection on excess, rather than an unbounded
session queue or silent fallback. Maximum admitted jobs must be between
1 and workers+queue capacity. Underlying pool separately bounds actual queue
capacity and owns persistent workers. Session stats include real pool
submitted/completed/queue peak snapshots (worker completion bookkeeping may
lag result delivery), job counters and peak/current logical reservations.
IDs are assigned only on admission and fail before wrapping.

## Logical ownership and limits

Per validated job reservation is:
- sum of declared logical bytes of all graph values (including views),
- plus expected external input logical bytes (owned input staging),
- plus retained output logical bytes (owned result staging).

All additions checked. Session rejects configurations unable to fit one
job. Admission gates the sum of reservations for queued/running jobs and
their count, with RAII release on success, error or cancellation. It does
not count unadmitted caller-supplied arguments (including validation before
admission), the retained graph snapshot, allocator capacity, intermediate
kernel scratch, JSON encoding, stacks, or results after delivery. This is a
logical admission policy, not a physical allocator or process RSS cap.
Input ownership moves into a private one-shot payload; worker takes it and
drops before returning result. A skipped cancelled callback is cleaned
after the underlying pool drains. Native intermediate values are dropped
before publication. Delivered results remain independently owned by caller.

Cancellation is monotonic and checked before admission, during underlying
queue admission, before worker invocation, between typed nodes and input/output
boundaries, and before successful result publication. Native kernel calls
are not asynchronously interruptible. No result is published on cancelled
or failed jobs, and admitted work is drained before reservation release.
Final cancellation check is success publication linearization point; a token
cancelled afterward does not retract delivered output. Validation/overflow/
capacity/pool errors are typed. Nested pool submissions still fail through
CpuPool; panic=abort or unrecoverable process failures cannot be contained.
shutdown consumes session, closes/joins workers. Drop also joins via pool.

## CLI

From crate directory:
```sh
cargo run --offline -- session-run fixtures/session.json \
  fixtures/session-requests.json 2 2 4 1024
```
Arguments: graph, JSON array of input maps, workers, queue capacity, max
inflight jobs, logical byte budget. CLI executes requests sequentially using
the same persistent session and streams a successful JobReport JSON line per
request, then a session_stats JSON line. Failure exits 2 and emits no result
line for failed job, stopping later requests; previously published successful
lines remain valid. CLI loads bounded request file (up to 1024 requests).
Library supports concurrent host submissions.

Actual fixture reserves 96 logical bytes per job (60 native graph, 16 external
input, 20 returned output). Two successful jobs yield exact I64 results
9007199254740994 and 9223372036854775807, with corresponding Bool masks.
Lifetime admitted/success/worker-submitted counts = 2; peak inflight one
job/96 bytes; current zero after both deliveries. An overflow fixture emits
only the prior valid result then exits with failure at node y.

## Verification

W10's 12 conformance tests retained plus one admission-gate unit test and
seven session integration tests (20 total). Real concurrent independent
host callers, exact large-I64 and Bool oracle values, immutable snapshot,
result ownership after explicit shutdown, invalid input and overflow
failure recovery, precancellation, admitted cancellation/capacity rejection
and follow-up computation, CLI success and CLI failure publication, distinct
logical byte and job count admission caps. No benchmark.

## Source-only reference

Actual ONNX Runtime checkout
[f217402897f40ebba457e2421bc0a4702771968e](https://github.com/microsoft/onnxruntime/tree/f217402897f40ebba457e2421bc0a4702771968e)
(MIT). Inspected `onnxruntime/core/session/inference_session.cc`:
`Initialize` near 1797 (initialization/state checks), `ValidateInputsOutputs`
near 2380 and `ValidateInputs`/`ValidateOutputs` near 2519/2524,
`Run` near 2663 and validation of each feed/fetch at 2721–2722,
`RunAsync` near 2954 (schedules Run on intra-op thread pool and callback
reports zero fetch count on failed status). Aixr differs by owned typed
payload API, explicit bounded logical admission and synchronous completion;
no ONNX Runtime async callback interface or execution provider implementation.
Source-only inspection, not vendored, linked or executed for this wave.
Actual testing is against the existing native typed graph and independent
host arithmetic.
