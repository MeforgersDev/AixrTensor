# Native device observation, driver cache, allocation provenance, and address replay

This bounded extension builds on the native Vulkan 1.1 backend (no tensor
execution delegated to another library). The software Vulkan adapter is a
real Vulkan implementation on this host, not a physical accelerator result.

## Source comparison

The following exact upstream source files were downloaded and read at their
pinned revisions for behavioral comparison. The implementation below is
independent Rust/GLSL, not copied source or an upstream wrapper.

| Reference | Source behavior | Native implementation |
|---|---|---|
| [wgpu](https://github.com/gfx-rs/wgpu/tree/832efa0afa144ebb51841cc1ab7daf226b8faf6d), MIT OR Apache-2.0 | `wgpu-hal/src/vulkan/device.rs` lines 3315 `create_pipeline_cache`, 3329 `pipeline_cache_validation_key`, 3335 `create_query_set`, 3482 `pipeline_cache_get_data`; SHA256 `c2a6da966033ce5672c128e84b7373a4b147ec904a3570bc9e6e89a061af99c2`. `command.rs::write_timestamp` (606), SHA256 `7c6b9703c223e9542af4b23421459ae5f7d714a6875e6d3a0122b05a0402d008`. Native query timestamps and pipeline cache driver data/validation key. | `pipeline_cache.rs` actual driver object, serialization/compatibility envelope and immutable filesystem generation; `backend/compute_profile.rs` bounded query pair around native dispatch, actual queue bits/period and host correlation. |
| [VulkanMemoryAllocator](https://github.com/GPUOpen-LibrariesAndSDKs/VulkanMemoryAllocator/tree/1d8f600fd424278486eade7ed3e877c99f0846b1), MIT | `include/vk_mem_alloc.h` SHA256 `90ce12fc4a2466235a09ae02905dd0c13aee80c1bbf11b331ab61230c2ceb112`, `VmaBlockVector::CreateBlock` (11817) and `VkMemoryPriorityAllocateInfoEXT` pNext (11835, 13706), `vmaSetAllocationName` (15960). Actual compatible block policy and attribution names. | `context.rs::allocate_memory`, `priority.rs`, `ledger.rs` unique physical reservation and resource links; pool checkout names/generation, parent block/offset, retained/retired distinction. |
| [IREE](https://github.com/iree-org/iree/tree/07c56e2c0c88bc93d6a7b182413cd7cb2501d98b), Apache-2.0 WITH LLVM-exception | `runtime/src/iree/hal/command_buffer.h`, SHA256 `809f9bad3783b7efefccd2d281098d43454fee58502e4c0a60b70405f5c895d4`, `iree_hal_buffer_binding_table_t` (692), `iree_hal_buffer_binding_table_resolve_ref` (723), `iree_hal_command_buffer_profile_id` (849), retained profile metadata (1210). | `context.rs::record_reusable`, `backend/recorded_address.rs` native reusable command/fence and late-bound source+destination GPU addresses, no payload copy. Only XOR operation, not a general graph or decoder capture. |

## Driver cache

The opt-in API must be configured before ordinary pipeline creation. It creates
an actual `VkPipelineCache`. Pipeline creation and snapshot access are mutually
exclusive under the session cache mutex. The compatibility envelope binds all
bundled shader bytes, descriptor/push signature, physical device UUID, vendor,
device, driver/API version, queue, enabled feature bits, and
`pipelineCacheUUID`. SHA256 covers payload integrity, not authenticity;
cache files must come from a trusted producer. Native header checks are
performed before an opaque payload can reach `vkCreatePipelineCache`.
Size is queried and capped before allocating the output vector, and malformed,
foreign, truncated, oversize and corrupt files fail explicitly. Publication
uses a complete flushed temporary sibling file and atomic no-clobber hard link.
Existing cache generations are never overwritten. A filesystem without hard
link support reports an error. The platform driver remains responsible for
the contents and effectiveness of its cache.

## Compute timestamps

The opt-in session profile stores a bounded ring of records. Native timestamp
queries use the reported queue-family valid bits and device timestamp period.
The same two-query pool is reset only after the prior completion fence and
query result. A serial guard gives each profiled ordinary/typed synchronous
dispatch a monotonically allocated ID within a unique capture epoch, its
kernel and grid shape, device/session/driver identity, host monotonic interval,
wall-clock epoch and separate native elapsed interval. The elapsed counter
difference is modular for the exact reported width; host intervals that may
span a complete wrap are rejected. Unsupported query capabilities are explicit.
The native interval spans TOP/BOTTOM and visibility barriers, not exclusively
shader arithmetic; timestamp clocks are not calibrated to the host clock.
A bounded ring reports exact issued/evicted/failed counts. A profile failure
is visible even if the operation's submission already completed. Asynchronous
fence paths and arbitrary external commands do not claim this profile coverage.

## Allocation inventory and priority

Native VkDeviceMemory reservation IDs are monotonic within the session,
including pending, live and unknown-completion retained states. Inventory
exposes per-category and per-heap/type metadata and the exact aggregate ledger
snapshot. Shared blocks are separate from linked VkBuffer ranges and never
double-counted. Resource identities link native backing ID, offset, logical
bytes and reserved size; aliases share one resource ID. Recycled buffers clear
custom names, advance checkout generation and distinguish checked-out vs idle
cached state. A retired shared block is not automatically leaked or freed:
its backing remains until all active leases drop. Device-loss unknown-completion
retention is separate. Mixed resource arena registers source/image/destination
ranges independently. Caller names are 1–128 UTF-8 bytes without control
characters. Native async operations retain the same resource lease; actively
owned includes pending work, and does not claim that each individual fence's
reference count is separately exposed.

The immutable session memory-priority policy validates three finite values in
[0,1]. It negotiates and enables `VK_EXT_memory_priority` plus the actual
`memoryPriority` feature. Every physical allocation through the native
allocation entry point adds the matching priority pNext without replacing
existing dedicated, external-memory or address chains. Shared blocks already
group by category, so a block does not mix incompatible category priorities.
No unsupported driver fallback is used. Priority is a driver hint, not proof
of eviction or residency guarantee.

## Reusable late-bound address command

A fixed dispatch capacity records one actual reusable VkCommandBuffer and
one fence. Each synchronous replay writes only a 24-byte private native
address table (source + fresh output addresses, checked count and mask).
The independently resident input and fresh independently owned output require
no payload staging or copying in this replay path. The shader uses native
physical storage buffer references; callers cannot supply raw unchecked
addresses. Bounds, foreign-session ownership, feature support and maximum grid
are checked. Output from earlier executions remains valid and immutable.
The original recording and descriptor bindings never change; only the bounded
table contents change after completion. Each invocation reuses the same
recording and fence, not a freshly recorded command. Inputs and output ownership
are retained through the completion fence; unknown completion follows the
native context's resource-retention policy. Native device-address capability
is mandatory. General multi-dispatch/decoder capture remains open.

## Reproduction

```sh
cargo test -p aixr-vulkan
cargo clippy -p aixr-vulkan --all-targets -- -D warnings
# Set actual adapter UUID/index and software policy explicitly when using Mesa.
cargo test -p aixr-vulkan --test vulkan_profile_cache -- --ignored --nocapture --test-threads=1
```

Native device validation results are reported separately from the independent
arithmetic/reference and hostile input corpora. No physical Intel Arc B580
qualification, GPU acceleration claim, or cross-vendor performance claim.

## Verified bounded acceptance

The original independent reference sources above motivate the same categories
of functionality; they are source-level comparisons, not claims of executing
wgpu/VMA/IREE against the same tensors. Arithmetic and ownership assertions
were run against the actual native backend and independently expected data.

- **X08:** actual compute profiling for ordinary F32, typed integer and
  direct address synchronous dispatch. Four concurrent clones ran 56 native
  dispatches with 22,680 exact product/negation results, retaining a bounded
  19-record ring (37 evictions, zero failures). Typed kernel: 32 actual queries,
  4,384 exact I32 outputs, 8 retained records. Selected driver counter:
  queue family 0, 64 valid bits, 1 ns period. Real shader results and modular
  counter arithmetic verified separately. Async event profiling remains outside
  this slice, so this is not full instrumentation of every backend entry point.
- **W19-MEM02:** 12,000 adversarial physical-ledger admission, commit,
  rollback, retention and release events, plus 12,000 separate resource
  offset/identity/name/checkout-generation oracle events. 512 actual native
  two-buffer/alias/recycle rounds on dedicated and shared backing; each checks
  parent ID/range bounds, names, cache generation and final empty inventory
  after purge. Retired shared backing stays linked to active resources.
- **W19-MEM03:** llvmpipe actually advertised and enabled memoryPriority.
  Requested tensor=0.75, parameter=1.0, staging=0.25; actual Vulkan allocation
  pNext accepted for both dedicated and shared backing. 11,340 exact scalar
  checks across separate policy sessions. No inference about driver eviction.
- **W19-MEM05:** independently opened native sessions, device/driver/cache
  UUID and full shader key agreement, 11,340 exact scalar outputs, actual
  `vkGetPipelineCacheData` returned **32 bytes**, i.e. this driver returned
  only its standard header and no compiled-kernel payload. Corruption and
  stale-key/truncation tests reject before driver import, all 1,656 possible
  single-bit flips of a 207-byte synthetic envelope are rejected. One observed
  same-path host exercise: cold 2.020 s versus reopened 2.203 s; no claim of
  acceleration or compiled cache reuse, only actual persisted driver state and
  correct reload. Physical vendor-driver cache effectiveness is not qualified.
- **X05 partial:** 1 native command recording, 48 actual replays, 1,152 bytes
  total native address-table updates, 0 payload-copy bytes in the replay path;
  13,768 output words, plus rereading each prior independently retained result,
  yielding 27,536 exact bitwise checks. Input preparation and explicit result
  readback are separate native transfers, not counted as replay transfer
  elimination. Foreign context and invalid ranges reject. General graph
  capture and actual decoder replay remain open.

All native tests use the real Mesa software ICD with the Khronos validation
layer and synchronization validation enabled; the software backend is not
physical B580 evidence.
