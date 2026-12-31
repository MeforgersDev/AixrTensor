# aixr-runtime

Native graph queue with bounded admission, resource sessions and owned host
storage. Native CPU is the default. The optional `vulkan` feature dispatches
the strict contiguous F32 subset implemented by `aixr-graph::vulkan`; it
does not simulate successful GPU work or fall back to CPU.

## Run

```sh
cargo test -p aixr-runtime
cargo run -p aixr-runtime --example dispatch
cargo test -p aixr-runtime --features vulkan
cargo test -p aixr-runtime --features vulkan --test vulkan_runtime -- --ignored --test-threads=1 --nocapture
```

The last command requires a real, explicitly installed software Vulkan ICD.
The ignored fixtures fail if no software adapter can be enumerated; they do
not silently count a CPU fallback as success. For a standalone checkout use
`--manifest-path Cargo.toml` in the package.

## CPU and Vulkan selection

```rust
use aixr_runtime::{Runtime,RuntimeConfig,VulkanDeviceConfig,enumerate_vulkan_adapters};

// CPU-only configuration performs no Vulkan discovery.
let cpu = Runtime::new(RuntimeConfig::bounded(1 << 20, 2))?;
assert_eq!(cpu.devices().len(), 1);

// Example for an explicitly selected physical Vulkan adapter, using --features vulkan.
// Inspect enumerate_vulkan_adapters()? and choose an exact index.
// Register software Vulkan only with allow_software=true.
# if false {
let adapters = enumerate_vulkan_adapters()?;
let chosen = &adapters[0];
let mut cfg = RuntimeConfig::bounded(1 << 20, 2);
let mut vk = VulkanDeviceConfig::new(chosen.adapter_index, false);
vk.expected_uuid = Some(chosen.uuid.clone());
vk.max_inflight = 2; // queued + running
vk.max_contexts = 1; // persistent logical contexts, not hardware queues
cfg.vulkan_devices.push(vk);
let rt = Runtime::new(cfg)?;
let device = rt.find_device(&format!("vulkan:{}", chosen.adapter_index))?;
# }
# Ok::<(), aixr_runtime::Error>(())
```

- Vulkan must be compiled in and separately registered. Registration resolves an
  exact adapter index; an optional expected UUID must match. Physical
  integrated/discrete Vulkan devices are permitted; software CPU adapters need
  explicit opt-in. Other nonphysical kinds are rejected. There is no automatic
  adapter selection or fallback.
- Registration opens exactly max_contexts persistent logical devices. Each
  creation checks the expected ordinal and resolved UUID against the same
  physical handle used to create the context. Job reports must match
  registered adapter UUID, name, kind, vendor, device, API and driver.
  There is no re-enumeration or device creation per job: the already-open
  strict native context remains bound to its physical device.
- Each context is leased exclusively to one worker. Context job sequence
  IDs and before/after cumulative snapshots identify the actual measured
  per-job counters; concurrent contexts have separate sequences. The API
  vulkan_context_stats(device) snapshots them individually outside the
  scheduler lock, not as an atomic multi-context snapshot.
- Inline input provenance is retained after host staging. The worker moves
  decoded inline values back into the graph before dispatch; external values
  remain external. Persistent sessions retain exact-bit inline data buffers
  with a configurable per-context budget (default 4 MiB logical device bytes
  and independently 4 MiB retained host key capacity, 128 entries). Set
  constant_cache_bytes_per_context or constant_cache_entries_per_context
  to zero to disable. Multiple contexts have separate caches and budgets.
  These are not total device or process memory limits. Runtime sessions share
  the registered device cache; applications requiring tenant isolation should
  use separate Runtime instances or disable it. No cross-job intermediate
  or output caching.
  clear_vulkan_cache(device) waits for active context operations and clears
  each retained cache; future jobs may refill it. It does not alter
  published host output ownership.
- Device heap sizes are driver-reported properties, not free memory budgets.
  Host pool staging capacity and admission estimates are distinct from actual
  Vulkan upload/download/dispatch/submission counters. No fake GPU memory
  cap or physical GPU qualification is reported.

## Resource model

- Each session owns submitted event IDs and published output IDs. Handles are
  scoped to the runtime and session, monotonically minted and never recycled
  within a runtime. Cross-session and stale IDs are explicit errors.
- Submission validates the graph, applies graph limits, reserves an estimate
  of cumulative graph value bytes, then stages actual little-endian input
  buffers and preallocates actual output buffers through `aixr-memory`.
  The queue record becomes visible only after all admission succeeds.
  Failed submissions drop every partial reservation and buffer.
- Native core computation and Vulkan backend device buffers still use their own
  allocations. The host pool is a retained byte-storage accounting boundary for
  its own buffers, not a process-wide RSS cap or exact kernel/device scratch
  bound. Cumulative logical graph bytes are an admission estimate; no physical
  scratch backing is implied.
- Fixed worker threads, global/per-device/per-session inflight counts,
  per-device context concurrency, session/event descriptor limits and reserved
  output descriptor slots bound admission. Workers skip queued jobs whose
  device context limit is occupied; other eligible devices can run.
- Terminal event records remain until forgotten. Output records remain until
  released or the session closes. `pause_dispatch` stops queued dispatch,
  not running work; admission may still fill the configured queue.
  `resume_dispatch` wakes workers.
- Queued cancellation drops the queue payload immediately. Running native CPU
  cancellation is cooperative at graph boundaries; Vulkan cancellation uses
  the session token at completed synchronous upload, dispatch and readback
  boundaries, never interrupts an in-flight submission. Partial actual
  counters are preserved when admitted work fails or is cancelled, but
  outputs are never published. An unhealthy terminal context is not retried
  or recreated automatically. Shutdown closes sessions and joins workers;
  their persistent device resources are released with the runtime. A timeout
  only stops the wait, not the job.
- `borrow_output` returns an immutable, shared actual host buffer. Releasing
  its resource handle invalidates the table entry without invalidating an
  existing borrowed object; the underlying capacity stays charged until its
  last owner drops. `read_output` and `to_core_tensor` explicitly copy and
  decode little-endian values.
- `EventTrace` records relative monotonic timestamps, backend and target
  identity, actual backend graph/operator host-wall timings, staging capacities
  and separate estimated admission bytes. Vulkan stats come from the actual
  completed backend run, including dispatches, submissions and upload/download
  byte counters. Synchronous host wait is not a GPU timestamp or comparative
  benchmark. A queued cancellation or terminal context rejection before native admission
  has no fabricated counters. An admitted failed or cancelled session job
  can report real zero or partial deltas without a graph output report.

No unsafe code or external tensor framework in this runtime package. CPU and
software Vulkan qualification are distinct from physical GPU performance.

## Persistent context evidence

With one software Vulkan context and one repeated input graph, the first
job uploads 56 bytes, the second uploads no input bytes (three cache hits),
and changing one input uploads only that 24-byte input. Re-submitting that
value as an external input always transfers its 24 bytes. All jobs execute
the same real three dispatches and match the independent native scalar
F64 oracle. A separate test permits two persistent contexts, disables
caching, and checks each actual job's 56 input upload bytes. These are
correctness and transfer-accounting measurements, not physical GPU
qualification or speed comparisons.

Reference architecture study: existing execution-plan package documents
ONNX Runtime v1.22.0 at pinned commit
f217402897f40ebba457e2421bc0a4702771968e (MIT). In that checkout
onnxruntime/core/framework/session_state.cc owns per-session allocation
patterns; execution_frame.cc manages per-run allocation traces;
sequential_executor.cc runs the execution plan. AixrTensor's runtime
instead exclusively leases its own native VulkanGraphSession, with
private native counters and bounded immutable inputs. No ORT code or
runtime dependency is used here; no new ORT performance claim.

## Opt-in prepared native CPU mode

Default CPU dispatch is unchanged. Set RuntimeConfig.prepared_cpu to
Some(PreparedCpuConfig) to select strict native parallel host-arena
execution for the registered CPU device. Configure contexts,
arena_budget_per_context, scratch_budget_per_context, tile_elements,
workers_per_context and worker_queue_capacity explicitly. Context count
is limited by runtime dispatch workers; the nested worker count and
per-context capacity totals are checked before admission. Each prepared
context creates its actual CPU workers/arena on first use.

The context retains one exact serialized structural graph key (bounded
by graph_file_bytes) and one PreparedExecution. All input values are
removed by staging before key generation. Every submission reloads its
actual owned staged values into the arena and publishes fresh output
handles only on success. A changed graph or resource-session owner
evicts the prior prepared executor before allocation. The arena may
retain old storage bytes until reload/eviction; it exposes no cached
tensor or prior result, and is not a secure zeroization mechanism.
Cross-session jobs cannot hit the prior owner's prepared executor.
A closed session's idle context remains bounded until replacement or
runtime drop. Unsupported operations and insufficient arena/scratch
budgets fail without falling back to the default CPU backend.

EventTrace.cpu_arena contains measured configured/distinct workers,
completed tiles, arena physical capacity and allocation counts,
per-run scratch and input/output payload capacities, slot reassignments
and prepared-hit/run-index metadata. The persistent arena and scratch
budgets are separate from the runtime host-pool admission/staging cap.
A cancelled native CPU job cooperatively stops at worker tile boundaries,
drains admitted work, returns no output and does not invent a successful
arena trace; the next job reloads all inputs. Tests compare native
prepared graph results to the independent F64 scalar graph oracle,
including changed inputs, structural and owner eviction, unsupported
and budget failures, and cooperative cancellation/recovery.

## Native per-context Vulkan buffer budget

Each registered Vulkan device may specify
`VulkanDeviceConfig.device_memory_budget_per_context`. This applies
independently to each actual logical context in the registered pool.
`VulkanMemoryBudget` limits native device storage/parameter bytes,
host-visible Vulkan staging bytes, total bytes, and allocation count.
`Runtime::vulkan_context_stats` exposes the observed native session ID,
actual live/pending/peak buffer allocation sizes, denied and rolled-back
reservations, and retained resources. Logical constant-cache limits are
distinct from actual driver memory requirements. A zero-cap job is
admitted to the queue but allocation fails closed and no output handle
is published. Clearing the cache releases its native buffer ownership.
This is not physical free VRAM, total process memory, or a driver-wide limit.

The strict graph backend now lowers native indexed operations and logical
views, with distinct metadata-upload and scalar-validation-readback
counters. See [graph capabilities](../aixr-graph/CAPABILITIES.md).

## Native typed CPU sessions inside Runtime

The typed graph path uses the same existing Runtime instance, registered CPU
DeviceId, SessionId table, scheduler mutex, global admission caps, and shared
host BufferPool. It is not a second Runtime or F64 conversion layer.
aixr_runtime::typed_graph re-exports the explicitly typed graph dialect
(I32/I64/U8/Bool/F32/F64); native persistent TypedSession workers execute
the validated graph. Only the registered native CPU device is supported;
Vulkan and prepared CPU arena execution are not routed/fallen back to.
Use ordinary submit_graph exclusively for ordinary float sessions.

Typical lifecycle:

    let owner = runtime.open_typed_session(runtime.cpu_device(), &graph, &limits, config)?;
    let job = runtime.reserve_typed_job(owner)?;
    let result = runtime.execute_typed_job(owner, job, external)?;
    runtime.close_session(owner)?;

open_typed_session checks configured runtime shape/count/total element
limits, typed graph limits, checked cumulative typed scalar-work admission,
and per-graph logical byte estimate. Worker
count across all typed sessions (including retiring pools) is bounded by
RuntimeConfig.workers; typed worker pools are separate from existing float
dispatcher workers, not a combined hardware thread cap.

reserve_typed_job obtains a monotonic runtime/session-scoped TypedJobId
and actual host-pool admission reservation (logical native values, external
inputs and returned output estimate). Reservation is not memory backing for
typed tensors, not RSS. Native typed session itself also validates inputs
and enforces its own logical/job limits. Global max_inflight and max_events
are shared across float and typed work; typed session limits bound pending
and running typed reservations. Typed output is returned as owned
JobReport directly, not stored in float output handles; it is outside
in-flight reservation after delivery. Caller controls retained outputs.

execute_typed_job is a synchronous compatibility wrapper around the common
dispatcher. submit_typed_job and enqueue_typed_job support asynchronous owned
inputs, poll/wait/cancel, exclusive take_typed_result and explicit release.
Native float/Vulkan and typed CPU work alternate when both queues are ready.
Typed job phases include Reserved, Queued, Running and terminal state. A
retained successful result holds its charged slots until result transfer or
discard; caller-owned typed outputs after delivery are outside Runtime.
Paused synchronous calls reject without consuming a reservation; queued
async work can wait for resume or cancellation. Foreign or stale IDs reject.

close_session invalidates typed handles, removes pending reservations and
requests running cancellations. Running jobs drain before ownership retires;
the worker pool is dropped/joined outside the scheduler lock, retirement
is counted even during teardown. Shutdown waits for typed running jobs and
worker retirement. TypedRuntimeStats shows typed sessions, reservations,
running work, logical bytes and outcomes; typed_session_stats snapshots the
persistent executor. RuntimeStats tracks the shared dispatch and retained event/output limits;
typed-specific statistics describe typed queue and native worker activity. Typed completed/
failed/cancelled counters are terminal execution outcomes; unused reservation
release/close is not executed work.

Tests verify actual concurrent execution and persistent worker identity,
I64 exactness above 2^53 and at INT64_MAX, Bool outputs, shared ordinary/typed
admission, stale/foreign ownership, paused work, invalid/overflow cleanup,
pre-cancellation and closing a running million-element typed graph. No
conversion to floating graph or external tensor engine.

### Reference comparison

Actual ONNX Runtime checkout
https://github.com/microsoft/onnxruntime pinned
f217402897f40ebba457e2421bc0a4702771968e, MIT repository LICENSE.
onnxruntime/core/session/inference_session.cc::InferenceSession::Initialize
(1797) prepares the reusable session; InferenceSession::Run (2663 onward)
accepts OrtValue feeds/fetches, tracks concurrent runs and session thread
pool spinning. Our Runtime owns prepared typed sessions and accepts owned
typed inputs, using persistent native TypedSession workers and explicit
reservation handles. onnxruntime/core/session/onnxruntime_c_api.cc::
OrtApis::CreateSession (721), CreateSessionFromArray (733), calls to
session->Run (815 onward) embody explicit session creation/run ownership.
GetTensorMutableData (1079) exposes typed tensor data; this path returns
owned typed Rust data. RunOptionsSetTerminate/UnsetTerminate API table
(2702/2703) reflects cancellation requests; native typed executor checks
its cooperative token instead. No upstream code copied or ORT API/model
compatibility claim. Native C RunAsync comparison now exercises the documented
I64/Bool operator subset against official ORT 1.22.0 and independent values.
