# Explicit heterogeneous pipeline runtime

A native graph-stage DAG. Every stage is explicitly CPU or a named persistent
strict Vulkan graph session. There is no implicit partitioning, provider
selection, fallback, external tensor framework, or P2P transfer.

## Plan format and resource ownership

A Pipeline declares external named tensors (shape/dtype), a list of named
stages (backend, native Graph, external bindings), and named final outputs.
Each stage binding targets a non-inline graph input and refers to a pipeline
input or an explicitly declared stage output. Inline constants are native
graph constants, not implicit bindings. All names, counts, duplicate
bindings, shape/dtype equality, missing inputs, and stage cycles are checked.
The deterministic Kahn traversal accepts stages declared out of dependency
order. Static graph validation and native capability preflight run for
**all** stages, before any job is dispatched. A named Vulkan stage also
requires an explicitly registered UUID-selected persistent session.

Graph resource limits apply per stage. Pipeline limits separately bound
stage/input/output/binding counts, aggregate graph nodes, logical elements
and estimated work, logical binding and final publication bytes, devices,
and input JSON bytes. Values are retained in host TensorSet ownership
through their final declared consumer, then released. Final outputs
publish only after all stages succeed. A stage failure or cancellation
discards all internal tensors and never returns a partial named output
set. Failed admitted stages retain their actual trace/counters where
available; preflight fails before any stage execution.

## Device boundary and counters

All stage outputs are actual native host TensorData. CPU output is produced
by native CPU operations. GPU stage outputs are actually downloaded by
a persistent VulkanGraphSession, and GPU stage external inputs are
actually uploaded. Even Vulkan-to-Vulkan dependencies are **host staged**,
not device-to-device or peer direct. The logical boundary counters count
bytes per binding (including duplicate consumers), not measured memcpy,
PCIe wire protocol, or peak allocation. Heterogeneous boundary means
different named backend registrations or CPU/Vulkan, not necessarily
different physical GPUs. Native session delta counters measure actual
device tensor upload/download, parameter upload, validation-flag readback,
submissions and dispatch separately. Native parameter bytes and scalar
validation readbacks are not added to logical graph boundary bytes.

Registered devices require a nonzero real UUID; optional expected ordinal
is checked by the native session. Physical is default unless explicit
software opt-in. An optional memory budget sets native device, staging,
total-byte and allocation-count ceilings per session; inline constant
cache limits remain independent. Repeated pipeline runs serialize through
one pipeline lock and reuse the registered native sessions. Inputs crossing
a stage remain external and never become resident constant cache entries.
Cancellation is cooperative at CPU stage boundaries and at native
synchronous Vulkan operation boundaries. No in-flight submission is
forcibly interrupted. Device terminal errors are not retried on CPU.

## Commands

    cargo run -p aixr-pipeline-runtime --features vulkan --bin aixr-pipeline -- inspect crates/aixr-pipeline-runtime/fixtures/heterogeneous.pipeline.json
    cargo run -p aixr-pipeline-runtime --features vulkan --bin aixr-pipeline -- run crates/aixr-pipeline-runtime/fixtures/heterogeneous.pipeline.json crates/aixr-pipeline-runtime/fixtures/inputs.json devices.json
    cargo run -p aixr-pipeline-runtime --features vulkan --bin aixr-pipeline -- verify crates/aixr-pipeline-runtime/fixtures/heterogeneous.pipeline.json crates/aixr-pipeline-runtime/fixtures/inputs.json devices.json

The registration file contains an array of configurations, e.g.
replace UUID below with the selected device's actual 32 hexadecimal digit ID:

    [{"id":"accel","uuid":"ACTUAL_DEVICE_UUID","allow_software":false,"cache_bytes":1048576,"cache_entries":64}]

The optional memory_budget object contains max_device_bytes,
max_staging_bytes, max_total_bytes, max_allocations; omitted uses the
native session's unlimited allocation policy. Optional expected_index
binds the ordinal and UUID atomically. Software qualification requires
explicitly selecting the software device and allow_software=true.
Verify executes the same native pipeline and compares against the
independent scalar F64 oracle at each graph stage. Exit 2 indicates
validation, failed or cancelled execution; exit 3 numeric disagreement.

## Source comparison

Pinned [ONNX Runtime v1.22.0](https://github.com/microsoft/onnxruntime/tree/f217402897f40ebba457e2421bc0a4702771968e),
commit f217402897f40ebba457e2421bc0a4702771968e, MIT license, reviewed from
the local Git source:

- onnxruntime/core/framework/graph_partitioner.cc:
  GetCapabilityForEP and the get_capabilities helper query execution
  provider capability, filter empty subgraphs and feed provider-specific
  graph fusion/compilation.
- include/onnxruntime/core/framework/execution_provider.h:
  IExecutionProvider::GetCapability exposes the provider capability interface.
- onnxruntime/core/framework/data_transfer_manager.cc:
  DataTransferManager::GetDataTransfer and CopyTensor route device-aware
  tensor copies through registered transfer implementations.

AixrTensor instead accepts a declared stage assignment and explicit
bindings rather than automatic execution-provider partition/fusion.
Its native capability checks reject the whole declared pipeline before
dispatch; host boundary semantics are explicit. It does not claim ORT
graph partitioning compatibility, hardware transfer equivalence, or
external runtime performance. No upstream code or dependency is copied.
The heterogeneous fixture is validated using independent native F64 math
and actual explicitly selected software Vulkan.

## Explicit graph-to-pipeline partition planner

The partition module accepts a native Graph and a caller-selected policy:

- {"policy":"cpu_only"} — place every node on native CPU.
- {"policy":"strict_vulkan","device":"accel"} — require whole-graph
  strict Vulkan capability preflight and reject unsupported shapes,
  dtypes, operators or lowering budgets.
- {"policy":"vulkan_with_cpu","device":"accel"} — explicitly authorizes
  CPU placement for individual nodes rejected by strict static Vulkan
  preflight. This is a planning decision, not execution fallback. A
  feature-disabled Vulkan build always rejects Vulkan policies; a missing,
  terminal or unsupported actual adapter is never silently replaced.

The planner validates the original DAG, tests actual operand shape/dtype
and attributes via a native single-node capability graph, walks the
deterministic topological order and groups consecutive nodes with the same
placement. It constructs exact named external dependencies from real
producer outputs; original inline constants remain inline and may be
duplicated in separate groups. Graph inputs returned directly are
materialized through explicit passthrough stages. All original nodes
execute even if their results are unused; a group without exported
values emits one internal sink output (reported separately). Grouped
graphs undergo full static lowering preflight and pipeline validation
again. A validated single-node capability is not physical GPU
qualification; a whole-stage preflight or actual execution can still fail.
The planner does not retry rejected group placement or perform automatic
runtime fallback.

Estimates are logical declared host-binding bytes and final publication
bytes; they are not bandwidth, physical wire volume, kernel timings or
optimality claims. Native GPU transfers are measured only at execution.
Topology-preserving contiguous grouping is deterministic rather than
cost-optimal partitioning.

    cargo run -p aixr-pipeline-runtime --features vulkan --bin aixr-pipeline -- partition crates/aixr-pipeline-runtime/fixtures/partition.axt.json crates/aixr-pipeline-runtime/fixtures/partition.policy.json
    cargo run -p aixr-pipeline-runtime --features vulkan --bin aixr-pipeline -- verify-partition crates/aixr-pipeline-runtime/fixtures/partition.axt.json crates/aixr-pipeline-runtime/fixtures/partition.policy.json crates/aixr-pipeline-runtime/fixtures/partition.inputs.json devices.json

Partition prints a report containing the executable pipeline, per-node
placement reasons and logical estimates. Verify-partition executes through
the strict pipeline runtime then compares against the original unsplit
graph's independent F64 oracle (not merely the partitioned graph oracle).
This can expose numerical differences across stage precision boundaries.
In the supplied projection fixture, F64 matrix product and conversion
require CPU, F32 bias/ReLU use the explicitly selected Vulkan registration,
and final F64 conversion/multiply require CPU. The expected logical
heterogeneous boundary is 32 bytes; the actual software Vulkan session
performs two dispatches and downloads 16 bytes, first upload 24 bytes,
second upload 16 bytes through the immutable inline bias cache.

The source comparison above remains the pinned ONNX Runtime v1.22.0 MIT
source at f217402897f40ebba457e2421bc0a4702771968e. Its
graph_partitioner.cc GetCapabilityForEP and IExecutionProvider::GetCapability
select provider subgraphs and may fuse them for provider compilation;
our planner intentionally groups explicit static placements without
provider priority or graph fusion. No source is copied, no ORT partition
compatibility is asserted, and no external-runtime timing is compared.

## Bounded asynchronous pipeline sessions

The asynchronous module owns a persistent PipelineRuntime and exactly one
native dispatch thread. Multiple callers can submit work concurrently, but
complete pipelines are intentionally serialized: this matches the underlying
native pipeline/session execution contract, not an assertion of hardware
queue overlap. The registered Vulkan contexts and immutable inline-input
caches are reused across jobs.

QueueLimits bounds open sessions, global and per-session active jobs,
retained terminal job records, global and per-session logical payload
charges. Submission consumes the owned Pipeline and TensorSet after
validating every stage, device registration, input and binding. Its logical
charge is eight bytes per cumulative logical graph element (maximum native
dtype width), including source inputs and named final publication copies.
It is a conservative payload admission estimate, **not** actual Rust
Scalar Vec capacity, process RSS, GPU allocations, metadata or transfer
protocol overhead. A successful terminal record retains only its
validated logical output charge. Failed/cancelled terminal records retain
no output bytes, but still occupy a bounded record slot.

Open a session, submit a pipeline, poll or wait with an explicit timeout.
Cancel queued work releases its owned inputs immediately; running work
uses a shared native cancellation token. CPU stages and submitted Vulkan
operations are not forcibly interrupted. A completion racing cancellation
cannot publish partial or late results when cancellation wins the worker's
terminal-state lock. Failed/cancelled native job traces can still contain
real completed-stage/transfer evidence. Queued cancellation has no native
report. A wait timeout only stops waiting.

Take_result consumes a terminal record and moves the unique owned report
to the caller, releasing queue charge; release discards it instead. The
original handle becomes stale. Caller-owned result memory after take is
outside runtime accounting. Handles are scoped to a nonreused runtime,
resource session and job sequence. Close_session immediately invalidates
all session handles and cancels its queued/running jobs. Running charges
remain until dispatch returns. Shutdown stops admission, cancels remaining
work and joins the dispatcher; terminal results remain available for
explicit take/release or close. Native contexts remain owned by the queue
object until drop. A panic cannot publish results; a poisoned underlying
native session is not retried with another backend.

Pause/resume controls queue dispatch only, useful for deterministic
queued cancellation and admission tests. No pause implies forced
suspension of a running kernel.

Example CLI for repeated independent queued jobs:

    cargo run -p aixr-pipeline-runtime --features vulkan --bin aixr-pipeline -- queue-verify crates/aixr-pipeline-runtime/fixtures/heterogeneous.pipeline.json crates/aixr-pipeline-runtime/fixtures/inputs.json 2 devices.json

The command enqueues all jobs, resumes dispatch, verifies outputs using
independent scalar math, transfers each completed report to the caller,
and prints the final zero-charge queue statistics. Device configuration
is identical to synchronous execution.

The async tests cover concurrent submitting threads, deterministic timeout
and queued cancellation, session/global logical admission, retained output
charging and ownership, stale/foreign IDs, real running CPU cancellation
and recovery, genuine mid-stage Vulkan budget failure, and repeated actual
software Vulkan hybrid partition work compared to independent original
unsplit graph math. Native transfers remain explicitly host-staged.

### Async source reference

Pinned ONNX Runtime v1.22.0 commit
f217402897f40ebba457e2421bc0a4702771968e (MIT), same local Git source as
the partition review above:

- include/onnxruntime/core/session/onnxruntime_c_api.h:
  RunAsyncCallbackFn / RunAsync describe callback completion and output
  ownership; RunOptionsSetTerminate requests termination.
- onnxruntime/core/session/inference_session.cc:
  InferenceSession::RunAsync delegates asynchronous work to its intra-op
  pool and reports completion via callback.

Our queue is a bounded native persistent dispatcher with explicit poll/wait
handles and logical-byte admission, not ORT's callback ABI. No external
runtime code or dependency is used, and no equivalence of interruption
latency, allocator usage or execution throughput is claimed.
