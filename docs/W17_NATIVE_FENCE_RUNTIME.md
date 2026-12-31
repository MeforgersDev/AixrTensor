# Native fence Runtime, completion and device lifetime (W17)

Baseline: `d3cfb6ef3f5ed9d6a12bea2407b39f3d9de016d6`.

## Real execution and explicit admission

* `Runtime::submit_graph_native_fence` selects the exact registered Vulkan
  context and uses the actual W16 `AsyncExecution` native VkFence commands
  instead of the synchronous per-kernel graph path. It shares bounded
  Runtime input staging, dispatch admission, cancellation, session and
  owned-output handles. CPU and invalid/unsupported F32 routes are not
  substituted. The supported F32 subset is that of the existing
  `native_async` lowering. It preflights every node and event/readback
  cap before any GPU upload; a worker may publish the strict preflight
  error as a failed job. No per-node timing is fabricated. Exact native
  issue/fence/DAG evidence survives result ownership and C runtime teardown.
* `Runtime::open_typed_session_native_fence` is an **explicit** native
  signed I32/I64 route through the same registered context pool.
  Session admission checks actual device support (including optional
  shaderInt64), graph-wide limits, supported nodes and shape/dtype
  contracts. Native signed arithmetic/unary, broadcast, reshape alias,
  rank-2 tiled I32/scalar I64 matmul and integer reductions are supported.
  Other typed op/dtype/rank combinations are rejected, including dead
  unsupported nodes; neither the synchronous GPU route nor CPU is chosen
  as fallback. Existing synchronous typed API stays available separately.
* Every native signed compute command includes parameter copy and status
  initialization, compute dispatch, producer visibility barrier, and
  optional native 4-byte checked status readback. Issue uses the actual
  native command queue with zero host fence waits. The whole DAG is sealed
  before observation. Checked failure in an ancestor invalidates the
  **entire** graph output transaction, including independently computed
  outputs; it is never masked by a later operation. Host readback is typed
  I32/I64, not through float. Every pending native command owns referenced
  VkBuffer/parameter/staging/pipeline/descriptor leases until its own fence
  completes; dropping an executor drains. A cancellation discards results,
  not already launched commands.
* Both floating and typed Runtime jobs can register one terminal callback
  (`set_completion_callback`, `set_typed_completion_callback`) with a
  separate bounded quota. The dedicated completion service runs on the
  actual terminal transition, outside registry locks; it does not poll a
  fake status worker. The Runtime dispatch workers own the native context
  while issuing/observing fences. Callback acceptance/terminal publication
  is linearized with the event record, completion status is an owned
  snapshot, and Rust callback panics are contained. Late registration is
  supported; duplicate registration is rejected. Accepted queued/running
  cancellation/close callbacks drain. Reentrant query and shutdown are
  supported; callbacks must terminate and must not unwind across C ABI.
  There is one completion service per Runtime, not one thread per event.
* Additive C API uses original C runtime/session/result tables:
  `aixr_async_submit_vulkan_fence`, `aixr_async_typed_vulkan_fence_session_open`,
  `aixr_async_job_set_completion_callback`,
  `aixr_async_typed_job_set_completion_callback`, job/result fence info
  for actual submission/observation counters. Existing CPU and typed C
  ABI structs and default route remain unchanged.
* F32 `submit_native_graph_windowed` and the actual `aixr-async --windowed`
  CLI allow a separate pending-command limit smaller than the complete DAG.
  A preflighted, topologically ordered native graph observes the oldest
  actual fence only when the pending-window cap is reached. Last-consumer
  use counts and completed fence observations retire dead value records
  before additional commands issue. Pending consumers retain their own
  allocation leases. Windowed issue may wait; its report explicitly labels
  `windowed` and counts all observed waits. The default complete route
  retains zero issue waits and is not silently changed. NativeGraphJob
  also retires completed values after complete issue instead of retaining
  them through final destruction; output readback ownership persists.

## Exact observed evidence

Actual Mesa llvmpipe with synchronization validation, **not a physical
B580 device**:

* Signed native fork/join, both exact widths, all three overflow policies,
  whole and shared native allocation modes: **3,192** independent exact
  values. Signed tiled matrix/reduction and empty product identity:
  **250** independently matched values. Two hidden checked failure
  branches (overflow and zero divisor) refuse every output after drain;
  cancellation/foreign event/shared block retirement verified. No issued
  GPU arithmetic is performed on CPU.
* Common Runtime native float and signed graph on same registered context,
  one-shot callbacks, late registration, duplicate rejection, cancellation,
  reentrant query/close/shutdown, explicit preflight rejection without
  native traffic: **4/4** focused tests, **13** exact F32/I64 results.
  Signed result includes values beyond 2^53, checked error withheld all.
* Native C user-entry harness compiled against the actual header: six
  exact native F32/I64 output values, callback success/failure,
  reentrant poll, hidden checked error, same native context and
  independently retained result traces after destroy.
* Actual windowed F32 branching and shared predecessor: **1,024** exact
  independent scalar values, **53** actual native submissions/50
  compute dispatches. Same physical device budget 65,536 B: complete
  issue rejected when requesting 73,728 B device backing (actual
  total peak 73,920 B); explicit outstanding window 3 completed with
  36,896 B actual total peak, four VkDeviceMemory blocks and 98 existing
  block slice placements, 50 value records retired during issue,
  no denied reservations, final backing zero after purge. This is
  a native allocation/reuse result, not wall-time or VRAM bandwidth
  superiority. No mutable alias reordering claim.

## Source audit and frozen acceptance boundaries

The pinned OpenVINO source
`84287e3261e297c55e762254f625b16387c482fc` (inference
`include/openvino/runtime/infer_request.hpp`, start_async/wait_for/cancel/
set_callback) and CubeCL
`b0f5047569e3841fc28489df5a66d91e36b36e37`
(`crates/cubecl-runtime/src/client/base.rs`, stream/buffer completion;
`server/base.rs`, lifetime) source contracts previously audited in W16
are the comparison basis. No vendor source copied, no external provider
execution or throughput parity inferred.

| Frozen ID | W17 qualification | Open boundaries |
|---|---|---|
| G10 | Native actual F32/signed registered Runtime fence submit/poll/wait/cancel + Rust/C completion callback; leases drain, no registry lock callback. | Actual device-loss fault injection/physical hardware NOT_RUN; existing native Context recovery refuses resource destruction/reuse if completion is unknown. Do not claim physical multi-queue overlap. Count only bounded native callback/ownership gate, not universal async provider coverage. |
| TG13 | Real signed I32/I64 native dependencies with optional shaderInt64, actual independent grouped checked status copy, nonblocking native transfer, explicit cancellation and no host arithmetic. | Native packed/new widths, GPU float casts, gather/scatter, all remaining typed operations not admitted to this signed fence route. No cross-queue claim. |
| GF09 | Actual event-aware last-consumer reclamation and bounded window; branching producer/consumer dependency and retained leases, same-cap native block reuse, signed reshape aliases. | Unified effect-aware planner for all typed/graph dialects and hardware/device-loss fault injection open. |
| GF10/G05/GF14 | Strict per-dialect native signed/F32 capability and resource contracts with exact Runtime traces. | No unified mutable-resource effect IR, cross-provider partition, transfers or all-device codegen claim. |

## Reproduction

Use actual selected software ICD and validation, never assume adapter identity:

```sh
export VK_LAYER_ENABLES=VK_VALIDATION_FEATURE_ENABLE_SYNCHRONIZATION_VALIDATION_EXT
cargo test --locked -p aixr-vulkan --test vulkan_signed_fence -- --ignored --test-threads=1 --nocapture
cargo test --locked -p aixr-runtime --features vulkan --test native_fence_runtime -- --include-ignored --test-threads=1 --nocapture
cargo test --locked -p aixr-graph --features vulkan --test native_fence_liveness -- --ignored --nocapture
export AIXR_TYPED_VULKAN_TEST_UUID="$(cargo run --locked --quiet -p aixr-graph --features vulkan --bin aixr -- devices --json | jq -er '.[] | select(.id=="vulkan:0" and .adapter.kind=="SoftwareCpu") | .adapter.uuid')"
bash crates/aixr-runtime-capi/tests/run_native_fence_c.sh debug
```
