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
vk.max_contexts = 1; // simultaneous per-job context creation, not hardware queues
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
- The registered identity is re-enumerated immediately before a job's strict
  graph dispatch. The returned report must match the adapter UUID, name, kind,
  vendor, device, driver and API identity. The current graph API accepts an
  adapter index only: a driver reordering the adapters between the check and
  context creation could perform work before post-dispatch mismatch is detected;
  a mismatched result is never published. An atomic UUID-checked backend
  context constructor would be needed to eliminate that narrow race.
- The graph executor owns a separate Vulkan context per job, with synchronous
  fences and requested output download. Context creation/teardown is therefore
  bounded by per-adapter host worker concurrency. There is no persistent
  device context, shared device allocation pool, GPU queue overlap, or
  asynchronous Vulkan cancellation claim.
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
- Queued cancellation drops the queue payload immediately. Running cancellation
  is cooperative at graph boundaries; native executors have no safe per-kernel
  interruption. A completed dispatch report is retained if available, but
  unpublished outputs are discarded when cancellation wins. Shutdown stops
  admission, closes sessions and joins workers; an already running graph may
  finish first. A timeout only stops the wait, not the job.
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
  benchmark. A rejected or interrupted dispatch without a report has no
  fabricated counters.

No unsafe code or external tensor framework in this runtime package. CPU and
software Vulkan qualification are distinct from physical GPU performance.
