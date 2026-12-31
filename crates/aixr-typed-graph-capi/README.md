# Native typed graph C ABI

The synchronous C interface executes the actual `aixr-typed-graph` validated
CPU DAG. No fallback, external engine, GPU, async queue, or implicit promotion.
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
  operations are mutex-serialized, not a parallel execution claim.
* Up to 8 contexts, 64 sessions and 256 results per context. Budget is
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
