# aixr-runtime

Native CPU graph queue with bounded admission, resource sessions and owned host
storage. Production dispatch calls `aixr-graph::execute`, which executes
`aixr-core` operators. It does not simulate successful GPU work or silently
fall back from an unsupported device.

## Run

```sh
cargo test -p aixr-runtime
cargo run -p aixr-runtime --example dispatch
```

For a standalone checkout use `--manifest-path Cargo.toml` in the package.

## Resource model

- A runtime has one native CPU device resource and a configurable bounded set of
  worker threads. A private dispatch interface separates the backend from
  queue management; only the native CPU implementation is registered. Other
  device names and foreign device IDs are rejected.
- Each session owns submitted event IDs and published output IDs. Handles are
  scoped to the runtime and session, monotonically minted and never recycled
  within a runtime. Cross-session and stale IDs are explicit errors.
- Submission validates the graph, applies graph limits, reserves an estimate
  of cumulative graph value bytes, then stages actual little-endian input
  buffers and preallocates actual output buffers through `aixr-memory`.
  The queue record becomes visible only after all admission succeeds.
  Failed submissions drop every partial reservation and buffer.
- Native core computation still uses its own typed allocations. Consequently
  the host pool cap is a hard admission/retained byte-storage accounting
  boundary **for its own buffers**, not a process-wide RSS cap or exact native
  kernel scratch bound. Cumulative logical graph bytes trade conservatism for
  predictable admission; no physical scratch backing is implied.
- Fixed worker threads, global/per-session inflight counts, session/event
  descriptor limits and reserved output descriptor slots bound admission.
  Terminal event records remain until forgotten, so a client cannot create
  unbounded history. Output records remain until released or the session closes.
- `pause_dispatch` stops queued dispatch, not running work; admission may still
  fill the configured queue. `resume_dispatch` wakes workers.
- Queued cancellation drops the queue payload immediately. Running cancellation
  is cooperative at graph boundaries, since the W1 executor has no safe
  per-kernel interruption. It discards unpublished results and frees the
  admission lease only when running work terminates. Shutdown stops admission,
  closes sessions and joins native workers, which may wait for an already
  running graph to finish. A timeout only stops the wait, not the job.
- `borrow_output` returns an immutable, shared actual host buffer. Releasing
  its resource handle invalidates the table entry without invalidating an
  existing borrowed object; the underlying capacity stays charged until its
  last owner drops. `read_output` and `to_core_tensor` explicitly copy and
  decode little-endian values. No zero-copy or GPU claim.
- `EventTrace` records relative monotonic submission/admission/start/finish
  timestamps and actual CPU graph/operator host-wall timings. Estimated
  admission bytes, actual input/output pool capacity and observed execution
  scope are separate. Timings are not benchmark or physical GPU evidence.

The test suite includes mathematical/native output checks, resource quotas,
concurrency, stale handles, real host-pool admission and rollback, cancellation,
and explicit injected failure/panic recovery. Injected errors are unit-test
faults, not observed hardware failures.

Dependencies are the project's core, graph and memory packages. No unsafe code
or external tensor framework.
