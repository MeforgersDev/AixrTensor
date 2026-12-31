# Native C interface for asynchronous heterogeneous pipelines

Independent C ABI v1 over the real W12 AsyncPipelineRuntime. The dynamic
library uses the native pipeline queue and graph/Vulkan sessions; it does
not implement a substitute executor or route work through external
frameworks. Default CPU-only; Vulkan requires the feature and explicit
UUID/policy registration. Software adapters are correctness-only.

## Ownership and bounded inputs

All handles are monotonic nonzero process-local integers. The C registry
owns runtime records, each scoped session/job/result mapping, and immutable
terminal Completion records. No Rust object pointer is returned through
the ABI. C caller JSON is read within bounded supplied lengths, parsed
synchronously, and owned by the submitted queue job. Inputs use the native
JSON TensorSet format. Config JSON cap 64 KiB, pipeline/input JSON use
native pipeline/graph limits, and output JSON is bounded at 128 MiB.
Pointer validity beyond length and alignment checks is the caller's
responsibility; writable/readable regions must be valid and disjoint.

Registry runtime open/pending handles are capped at 64. Config enforces
hard count limits (1024 sessions; 4096 job/inflight/result records);
logical byte caps <=1 GiB. Queue limits account for queued/running and
retained native output payload. A separate per-runtime owned result
record/logical-byte cap applies to taken Completion objects. These are
logical tensor payload charges, not physical process RSS or GPU memory.
Record metadata/serialization are not exact allocation measurements.

Create accepts NULL/0 defaults or JSON with optional fields:
max_sessions, max_jobs, max_inflight, max_session_inflight,
max_logical_bytes, max_session_logical_bytes, max_results,
max_result_logical_bytes, devices (native VulkanRegistration array).
If overriding logical queue limits set both global and per-session
appropriately; omitted fields use defaults. Empty input JSON means empty
TensorSet. Vulkan device config includes actual UUID, optional expected
index, allow_software, cache_bytes/cache_entries and optional native
memory_budget fields. No automatic device detection or fallback.

## Calls

Create runtime, open session, submit pipeline bytes and inputs bytes.
Poll/wait return JSON status (phase, timestamps, counters, charge) via
caller-owned memory. A successful status copy returns OK even when the
job phase is failed or cancelled; check phase for execution outcome.
Cancel reports queued/running/already terminal.
Queued cancellation produces a terminal record without a graph report.
Running cancellation is cooperative at completed CPU stage or native
synchronous Vulkan boundaries. No in-flight submission is interrupted.
A timeout stops waiting, not the job.

Take moves the native completion from its terminal job to a separate
session-owned immutable result handle. It reserves result logical bytes/
record before consuming the job; capacity rejection leaves that job
available for retry. Successful take invalidates the job handle. Result
copy can repeat; release invalidates the result handle. Job release
discards a terminal job without taking it. Session close invalidates
all its job/result handles and cancels its pending native work.
Runtime destroy removes its registry entry, joins dispatcher shutdown,
and drops owned results once outstanding in-process calls return.
Global and per-runtime handle locks are never held while waiting on an
execution, shutdown, or copying JSON; overlapping close/cancel can make
a handle stale. An already started immutable result copy may finish
after release, using its private Arc snapshot; no raw pointer outlives
a call.

Every JSON copy call uses NULL/0 for sizing and writes exact byte count
to needed (without NUL). Provide capacity >= needed for copying.
Insufficient capacity leaves destination untouched; status snapshots
can change before the next call, so re-query on short-buffer error.
Result snapshots are immutable. JSON serialization is two-pass
(count and bounded direct write), not a retained duplicate buffer.
A separate thread-local UTF8 error copy function preserves the last
error during query/copy. C codes are in include/aixr_pipeline.h.
Panics caught at the ABI become INTERNAL.

## Reproducible tests

    tests/run_c_harness.sh debug cpu
    tests/run_c_harness.sh release cpu
    cargo test -p aixr-pipeline-capi
    AIXR_PIPELINE_TEST_UUID=<actual-uuid> tests/run_c_harness.sh debug vulkan
    AIXR_PIPELINE_TEST_UUID=<actual-uuid> tests/run_c_harness.sh release vulkan

Native C harness runs matrix projection, bias, ReLU, final F64 conversion
and multiply on owned CPU or heterogeneous pipeline. It checks exact
golden output values, explicit Vulkan transfer bytes, bounded result
admission retry, stale and foreign handles, short-buffer semantics,
invalid lengths, zero retained charges and real concurrent C-thread
wait/cancellation. Rust ABI test additionally compares copied output
values against the independent F64 oracle of the original unsplit native
graph. Vulkan evidence uses explicit software adapter, not physical
hardware or performance qualification.

## Source comparison

Pinned ONNX Runtime v1.22.0 commit
f217402897f40ebba457e2421bc0a4702771968e (MIT), inspected through local Git
source. include/onnxruntime/core/session/onnxruntime_c_api.h declares
RunAsync, RunAsyncCallbackFn, RunOptionsSetTerminate and ReleaseValue.
onnxruntime/core/session/inference_session.cc InferenceSession::RunAsync
schedules work on its intra-op pool and invokes a completion callback.
The AixrTensor ABI instead uses bounded queued job/result records with
explicit poll/wait and caller-owned JSON buffers, not ORT's callback ABI.
No ORT code is copied or linked. No external C runtime speed, memory
equivalence or cancellation-latency claim is made.
