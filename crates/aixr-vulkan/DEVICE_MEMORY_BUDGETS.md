# Native Vulkan buffer memory budget and lifetime ledger

Open a native session with
`VulkanBackend::open_with_memory_budget(selector,policy,MemoryBudget)`.
The existing open/new methods use `MemoryBudget::UNLIMITED`, which still
enforces the native driver's device memory allocation count limit.
The explicit budget has four independent simultaneous ceilings:

- max_device_bytes: tensor/storage buffers plus temporary parameter buffers;
- max_staging_bytes: host-visible Vulkan staging allocations;
- max_total_bytes: all of the above together;
- max_allocations: live + pending VkDeviceMemory buffer allocations, also
  bounded by the device-reported maxMemoryAllocationCount.

These are **application-controlled limits on this context's own native buffer
allocations**, not a measured free-memory budget, physical VRAM size,
process RSS limit, or independent heap capacities. A host-visible staging
allocation on a UMA device may also be device-local; its accounting category
is determined by requested use, not hardware location. CPU vectors allocated
for staging, driver-internal resources, descriptor sets, pipeline objects,
command pools, other applications, and other logical contexts are outside
this ledger. The backend does not use VK_EXT_memory_budget to estimate
free memory and does not silently fall back to a different memory class.
No guarantee is made that allocations within a caller budget will succeed
at driver level. Each empty buffer still requires a small sentinel
VkBuffer and therefore consumes its actual native memory cost.

## Allocation admission and accounting

1. Create VkBuffer and query vkGetBufferMemoryRequirements.
2. Select the compatible memory type; reserve the driver's exact
   `VkMemoryRequirements::size` (the allocationSize passed to
   vkAllocateMemory, not the requested tensor bytes) in the shared ledger.
3. Under one small mutex check the category, total and allocation-count
   ceilings, including all outstanding reservations. A rejected reserve
   destroys the unbacked VkBuffer and returns a typed `Error::Limit`
   or checked overflow. No native allocation is attempted for a
   rejected reservation.
4. Reserve a token *before* vkAllocateMemory. If allocation fails,
   destroy the unbacked buffer and let the pending reservation roll back.
   If bind fails after memory allocation, free native memory and roll
   back the pending reservation. Successful binding commits the
   reservation to live accounting. Token drops are the rollback
   mechanism; there is no manual balance adjustment by the caller.
5. Each actual Allocation owns one token. GpuBuffer, GpuIndices, masks,
   compact and packed tensors share the actual Allocation via Arc;
   cloning never charges a new allocation. The final allocation owner
   destroys VkBuffer, frees VkDeviceMemory and drops its live token.
   Executor clones share the context and its ledger. Temporary staging
   and parameter allocations release their token on completion or error.

If the context previously encountered an extraordinary driver failure
where completion cannot be established, the existing conservative native
resource leak policy takes precedence over freeing possibly in-flight
memory. The allocation remains charged and is explicitly reflected in
the ledger's retained counters (a subset of live bytes/count). A
failed bind that cannot safely free allocated memory also takes this
path. The context rejects future work; this is not a mechanism for
reclaiming or reopening an unsafe device.

`memory_usage()` returns one consistent mutex-protected snapshot: total,
device aggregate, tensor, parameter and staging. Each category tracks
live/pending bytes and allocation count, simultaneous peak live/reserved
bytes/count, retained subset. Total and device peaks are recorded at
their own simultaneous high-water marks; they are not sums of
unrelated category peaks. Reserved means live + pending. Denied
reservations and rolled-back reservations are cumulative. The ledger
does not predict driver-internal overhead or free memory capacity.

All existing operations use these allocations, including explicit
native and staged transfers. In cross-context copies, destination
allocation admission occurs before the source readback. If a later
destination staging allocation fails, the prior completed source leg
remains recorded in transfer stats and destination temporary resources
are released. Separate contexts have independent policies even if
they share a driver-reported adapter UUID. No aggregate per-physical-GPU
cap or global memory allocator is implied.

## Source inspection and official specifications

Reference inspected (not copied): llama.cpp/ggml commit
[7b4e98e2c4df963fdcaed2dacd6cbd200a3d1ed1](https://github.com/ggml-org/llama.cpp/tree/7b4e98e2c4df963fdcaed2dacd6cbd200a3d1ed1),
MIT license, copyright 2023–2026 ggml authors.
[`ggml/src/ggml-vulkan/ggml-vulkan-buffers.cpp`](https://github.com/ggml-org/llama.cpp/blob/7b4e98e2c4df963fdcaed2dacd6cbd200a3d1ed1/ggml/src/ggml-vulkan/ggml-vulkan-buffers.cpp):
`ggml_vk_create_buffer` (lines 53–207) creates a buffer, queries
requirements, picks compatible memory types, allocates mem_req.size in
its ordinary path, binds the buffer and calls a memory logger with the
requested buffer size. `ggml_vk_create_buffer_device` (219 onward)
uses various requested/fallback memory properties; `ggml_vk_destroy_buffer`
(263 onward) calls the deallocation logger then resets the shared buffer
handle. AixrTensor independently uses the native requirement-size query,
compatible memory selection and shared-lifetime model, but this new
admission ledger charges the actual allocationSize before allocation,
separates pending/live and charges final ownership rather than a
per-call log. No source was copied, linked, or represented as a
performance comparison.

Official Vulkan documentation examined:

- [vkGetBufferMemoryRequirements](https://docs.vulkan.org/refpages/latest/refpages/source/vkGetBufferMemoryRequirements.html)
  and [VkMemoryRequirements](https://docs.vulkan.org/refpages/latest/refpages/source/VkMemoryRequirements.html):
  the returned required allocation size is distinct from a buffer's
  nominal payload size.
- [vkAllocateMemory](https://docs.vulkan.org/refpages/latest/refpages/source/vkAllocateMemory.html)
  and [VkPhysicalDeviceLimits](https://docs.vulkan.org/refpages/latest/refpages/source/VkPhysicalDeviceLimits.html):
  native memory allocation count is limited; a driver allocation can fail
  even if a nominal heap capacity seems sufficient.
- [vkFreeMemory](https://docs.vulkan.org/refpages/latest/refpages/source/vkFreeMemory.html):
  resources must no longer be used by pending device work before freeing.
- [VK_EXT_memory_budget](https://docs.vulkan.org/refpages/latest/refpages/source/VK_EXT_memory_budget.html):
  heap budget and usage values are dynamic estimates; they are not this
  explicit application reservation policy.

## Verification

`cargo test --test vulkan_memory_budget -- --ignored --test-threads=1 --nocapture`
requires a real selected Vulkan ICD. Actual native tests first discover
buffer and staging requirement sizes, then impose small limits to verify
admission, rejection and final clone release, temporary parameter/staging
accounting, concurrent reservations (2 admissions across 8 workers),
and partial cross-context host-staging failure and rollback. Unit tests
exercise the pending-token rollback, retained charge and checked count/
overflow state machine without forcing unsafe true driver OOM or binding
failures. The test evidence is software Vulkan correctness, not physical
GPU qualification or a VRAM capacity benchmark.

## Opt-in native device allocation reuse

`DevicePoolConfig` bounds idle allocation count and actual charged backing
bytes. The backend's allocation-pool constructor accepts this separately
from the host-visible staging limit. Tensor and parameter allocations
are reused only on exact compatible size, usage and ownership; live aliases
retain the allocation and cannot be reused until the last owner drops it.
Synchronous Vulkan commands must finish before the underlying lease goes
idle. Miss pressure can evict idle entries in the same device pool and retry
once; explicit purge discards cached (not in-use) entries. Reported usage
is native allocation backing, not logical tensor payload or physical free
VRAM. This is whole-buffer caching, not shared VkDeviceMemory suballocation,
asynchronous event DAG or real accelerator timing.
