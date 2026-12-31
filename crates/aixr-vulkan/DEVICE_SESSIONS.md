# Native adapter identity and reusable sessions

The ordinal returned by `enumerate_devices()` is a label within that
enumeration, not a permanent identifier. A caller retaining a selected
adapter should retain its nonzero `DeviceInfo.uuid` (Vulkan 1.1 deviceUUID).
Use either:

- `VulkanBackend::new_by_uuid(uuid, policy)`: match one native device by
  UUID even if enumeration order differs from the caller's earlier list.
- `VulkanBackend::new_expected_uuid(index, uuid, policy)`: require the
  ordinal and UUID to agree, failing closed if enumeration order changed.
- `VulkanBackend::new(index, policy)`: explicit current ordinal, no UUID
  identity assertion.
- `VulkanBackend::open(selector, policy)`: equivalent selector enum API.

Every method creates a Vulkan instance, enumerates physical devices,
obtains device properties for immutable handles, chooses the exact handle
and creates the logical device from that handle in the same instance. No
second enumeration or ordinal lookup intervenes after identity validation.
This avoids the ordinal re-enumeration window; it does not guarantee a
device will remain plugged in, available or healthy. Native creation and
submission failures are still reported. Device policy and capability checks
apply after matching; no replacement device or CPU fallback is selected.

UUID selectors reject zero (identity unavailable), unknown UUIDs, ambiguous
duplicates and expected-index mismatches with typed errors. These UUIDs
are reported by the driver, not hardware serial numbers or cryptographic
attestation. Device index is the actual current ordinal. Vulkan 1.0 adapters
remain enumerable with absent (zero) UUIDs and unsupported for execution.

## Session ownership

`VulkanBackend::clone()` shares the same native device/context, mutex-protected
queue and command pool, pipeline cache and cumulative execution counters.
Independent opens, even for the same physical UUID, create distinct logical
devices; crossing a buffer between them returns `ForeignBuffer`.
`same_session` distinguishes these cases with native context ownership.
The existing immutable buffers, packed weights and masks retain the underlying
context through reference counts, so dropping the originating executor does
not invalidate live native resources. Retain at least one executor clone
to reuse those resources for later work. Pipeline cache state is shared
until the final executor clone is dropped. Each native submission waits for
its fence, preserving the existing externally synchronized queue contract.

`check_health()` reports terminal context failures observed by the submission
mechanism rather than issuing a device probe. If completion is unknowable
after a driver failure, the existing conservative leak policy avoids
destroying possibly in-flight native resources; it is not a retry mechanism.
Reopening explicitly creates a new independent context, not automatic
recovery. Counters are cumulative shared observations, not transactionally
isolated per-clone metrics.

## Source and specification review

Reference inspected (not copied): llama.cpp/ggml at commit
[7b4e98e2c4df963fdcaed2dacd6cbd200a3d1ed1](https://github.com/ggml-org/llama.cpp/tree/7b4e98e2c4df963fdcaed2dacd6cbd200a3d1ed1),
MIT license, copyright 2023–2026 ggml authors. In
[`ggml/src/ggml-vulkan/ggml-vulkan.cpp`](https://github.com/ggml-org/llama.cpp/blob/7b4e98e2c4df963fdcaed2dacd6cbd200a3d1ed1/ggml/src/ggml-vulkan/ggml-vulkan.cpp),
`ggml_vk_instance_init` (7160 onward) enumerates adapters and uses
deviceUUID/LUID deduplication and driver priorities. `ggml_vk_get_device`
(5765 onward) serializes logical-device initialization with a mutex,
re-enumerates physical devices by a saved ordinal, and caches a shared
device object. Both libraries use device property queries and shared
logical-device lifetime; AixrTensor differs by explicit UUID selection
on the same physical-handle snapshot, rejecting duplicates rather than
applying implicit driver preference, and explicit session clones rather
than a global device-index cache. No ggml code or binary dependency was
introduced. This review is not a performance or compatibility comparison.

Official Vulkan API documentation reviewed:

- [vkEnumeratePhysicalDevices](https://docs.vulkan.org/refpages/latest/refpages/source/vkEnumeratePhysicalDevices.html):
  enumeration returns physical-device handles associated with an instance.
- [VkPhysicalDeviceIDProperties](https://docs.vulkan.org/refpages/latest/refpages/source/VkPhysicalDeviceIDProperties.html):
  deviceUUID identifies the device across implementations; it differs from
  pipeline cache identity and cannot be assumed collision-free.
- [vkCreateDevice](https://docs.vulkan.org/refpages/latest/refpages/source/vkCreateDevice.html):
  logical device creation uses the selected physical-device handle; multiple
  independent logical devices can represent the same physical device.
- [Fundamentals](https://docs.vulkan.org/spec/latest/chapters/fundamentals.html):
  native device objects are private to the device, and parent resources
  outlive children.
- [vkQueueSubmit](https://docs.vulkan.org/refpages/latest/refpages/source/vkQueueSubmit.html)
  and [vkDestroyDevice](https://docs.vulkan.org/refpages/latest/refpages/source/vkDestroyDevice.html):
  queue synchronization, submission completion and explicit child cleanup
  govern lifetime and safe reuse.

## Tests

Pure tests exercise reordered synthetic lists, duplicates, missing/zero UUID
and invalid ordinals. The ignored integration suite
`cargo test --test vulkan_session -- --ignored --test-threads=1 --nocapture`
requires a native ICD, validates UUID selection, mismatch rejection, shared
clone counters and resident buffers across concurrent workers and parent
executor drop, cross-session rejection, strict adapter policy, and exact
numerical output. Software Vulkan correctness does not establish physical
GPU support or speed.
