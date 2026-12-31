# Native typed graph C ABI

The synchronous C interface executes the actual `aixr-typed-graph` validated
CPU DAG. No fallback, external engine, GPU, C async API, or implicit promotion.
The graph dialect is documented in that crate. Example:

```json
{"version":1,"inputs":[{"id":"x","shape":[2],"dtype":"i64"},{"id":"one","shape":[],"dtype":"i64","constant":{"dtype":"i64","values":[1]}}],"nodes":[{"id":"y","inputs":["x","one"],"op":{"kind":"integer_binary","op":"add","overflow":"checked"}}],"outputs":["y"]}
```
Input bytes are `{"x":{"shape":[2],"data":{"dtype":"i64","values":[9007199254740993,-4]}}}`.
The C output is native-endian int64_t [9007199254740994,-3]. Input JSON is
deserialized directly into typed literals, not a generic floating tree.
Duplicate external input names are rejected; unknown fields and malformed
types are rejected by the typed schema. The graph validator enforces explicit
operation types, cast modes and overflow policy. Errors from graph execution
(including native overflow, invalid input, or inexact casts) are a unified
EXECUTION status because the underlying typed graph error carries text, not
a structured category. The thread-local diagnostic includes the actual error.
Floats honor the typed dialect's numeric and special NaN/Inf tokens; NaN
payload preservation is not promised, and integer values are never read via
floats. BOOL outputs use native C uint8_t bytes 0 or 1.

## Scope and limits

* Context, session, result handles are monotonic numeric tokens, disjoint
  by registry and scoped to their context. Releasing a session keeps its
  owned results valid until result release or context destruction. All
  registry mutations are mutex-serialized; execution runs outside the registry on persistent CPU workers.
* Up to 8 contexts, 64 registered sessions globally, 256 results and 256 request tokens per context. Budget is
  1..256 MiB proxy charge per context: graph JSON byte count plus cumulative
  validated logical tensor bytes per session (up to 128 MiB graph logical),
  plus logical output bytes per retained result (up to 64 MiB result).
  Quota is checked before graph execution. This is not an allocator/RSS
  cap and does not count transient buffers, JSON parse overhead, native
  scratch, metadata or FloatScalar representation overhead.
* Graph file <=8 MiB, input file <=32 MiB; max 256 graph inputs/outputs,
  1024 nodes, 4096 edges, 128-byte ids, rank 16, each dimension and logical
  element count <=8,388,608. Graph/input bytes copied, no foreign data
  retained. Empty graph/input files rejected; no external inputs use {}.
* Array reads are dtype-exact and preserve declared output order. Result
  metadata reports actual native CPU backend, graph nodes executed and
  native validated cumulative logical bytes. Text output NUL terminated;
  graph IDs cannot contain NUL. No raw pointer returned to foreign callers.
* Caller guarantees real initialized, readable/writable, aligned and
  disjoint foreign allocation bounds. Null/address/length checks do not
  prove allocation validity. Ordinary Rust unwind contained; panic may
  poison the registry (then subsequent access errors), OOM abort, process
  faults and invalid foreign addresses cannot be recovered through API.

## Verification
```sh
cargo test --offline
cargo test --offline --release
cargo clippy --offline --all-targets -- -D warnings
bash tests/run_c_harness.sh debug
bash tests/run_c_harness.sh release
ORT_HOME=/path/to/onnxruntime-linux-x64-1.22.0 bash tests/run_c_harness.sh debug
```
C11 harness invokes actual dynamic library, including its exact output
values, lifetime, metadata, size queries, stale/wrong-context rejection,
and header/export symbol equality. Optional ORT fixture executes independent
typed ONNX Add/Greater model. No ORT dependency in this crate, no Windows
C harness execution claimed.

## Persistent native sessions and cancellation (W12)

The original ABI version and 15 existing function signatures are retained.
Both the existing blocking `aixr_tgraph_run` and the new blocking
`aixr_tgraph_run_request` call actual `TypedSession::run` on the native
persistent CPU executor, with two workers and six queue slots per session.
Each session admits up to eight jobs, with a 512 MiB native per-session
inflight logical reservation cap; one job reservation includes cumulative
graph-native logical bytes, separately owned external input logical bytes
and separately owned output logical bytes. The C boundary additionally
admits at most eight active calls per session and 32 globally, including
JSON copies/parses; C admission also reserves result count and future
retained-result logical bytes before the worker call. These limits are
separate from the retained context proxy budget and do not imply an RSS cap.

`aixr_tgraph_session_admission` exposes C active/reserved-result counters
and actual native admission/worker counters, plus per-job native/external/
output/total reservations. Old `context_stats.charged_bytes` continues to
report retained graph + result charge only; reserved result bytes are
shown separately. Native counters may not include C-level admission,
parse errors, or C publication cancellation. Native worker snapshot
completion can lag result delivery, as in TypedSession.

Request lifecycle:
1. Create token for a particular context+session. The token does not start
   work or reserve graph bytes.
2. Call `run_request` synchronously (can do so on a C pthread). Once
   admitted, token is one-shot; another thread can call request_cancel.
   Pre-cancel is allowed. Requests not yet admitted on C budget/descriptor
   failure may be retried. A successfully admitted request transitions
   to done on any outcome; cancellation of a done request is invalid.
3. Release request token. Active request/session/context release returns
   BUSY and does not invalidate handles. Session release invalidates its
   inactive request tokens but retains owned results, as before. Session
   and context worker shutdown happens outside registry lock. C run owns
   its input copy and holds a scoped RAII reservation/result ID until
   success or failure; the registry mutex is not held while copying input,
   parsing, native execution/draining, or deadline waiting.
4. `timeout_ms = UINT64_MAX` disables timeout; zero cancels immediately;
   positive values up to one day are cooperative relative deadlines from
   admitted C call, including JSON decode. Deadline timer signals native
   cancellation; API waits for admitted work to drain and returns TIMEOUT
   without publishing a result. Cancellation is cooperative at native
   graph boundaries, cannot interrupt an individual kernel, and may
   return after the deadline. Caller-supplied foreign buffers must remain
   valid for the entire synchronous call, even after requesting cancel.
   A single timer thread per timed active C call is bounded by admission.
5. `result_worker` returns native completed job ID and actual Rust worker
   thread string (not OS/GPU hardware ID); result metadata/values and
   worker identity survive releasing its session.

The C harness also launches pthreads, waits for actual native admission
on an 8,388,608-element broadcast/reduction graph, observes BUSY releases,
cancels via another thread while another session executes I64 Add and BOOL
Greater, confirms no partial result, cooperative timeout, restored counters,
and exact result lifetime/read. No node-parallel, hard preemption, or
GPU capability claims.
