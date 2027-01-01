# W20 independently constructed native Vulkan runtime exchange

Baseline W19 `b60d4e3`, after native ABI port integration. Linux only.
This adds a bounded compatible external runtime bridge (G22), not a generic
DLPack GPU pointer adapter or physical-backend qualification (DL07 remains
open).

## Reference source and ownership model

Khronos Vulkan specification source at
[dad857284bf63d027ac9d6a97e9a1689831bab0d](https://github.com/KhronosGroup/Vulkan-Docs/tree/dad857284bf63d027ac9d6a97e9a1689831bab0d)
(tag v1.4.321), CC-BY-4.0 specification source per verified LICENSE.adoc
SHA256 `cdeff2d7b67d44a525faad65ddc6431217e775527191e72b468e4f4e54f6fead`.

- [chapters/memory.adoc, VkImportMemoryFdInfoKHR](https://github.com/KhronosGroup/Vulkan-Docs/blob/dad857284bf63d027ac9d6a97e9a1689831bab0d/chapters/memory.adoc#L2491)
  actual source SHA256 `c8d7a1d8e885ff79c0ca574434c94bd4e15a502ab31319c703ce8c94f667e795`.
  Lines 2491–2548 define same-device FD import, successful Vulkan import
  consumes the FD and independently retains the payload; each import
  creates distinct device memory object. Exact requirements and memory
  type must match opaque handle exporter.
- [chapters/synchronization.adoc, VK_QUEUE_FAMILY_EXTERNAL](https://github.com/KhronosGroup/Vulkan-Docs/blob/dad857284bf63d027ac9d6a97e9a1689831bab0d/chapters/synchronization.adoc#L7875)
  actual source SHA256 `5adf29d69c42713cbe4eb34847c4ffeba3aed61e41cb0eb80f743fa1504d36ed`.
  External ownership transfer between separate Vulkan devices requires
  compatible device/driver identity and explicit ordering. The implemented
  bridge deliberately uses completed native producer fence and external
  release/acquire barriers, not unverified async semaphore handles.

`aixr-vulkan/src/backend/external_native.rs`: new
`ForeignVulkanMemory` typed descriptor contains adapter/driver UUID,
exact element count/allocation bytes/memory type, native usage, handle
type, dedicated binding and completed-fence requirement.
`ExternalMemoryTicket::with_foreign_opaque_fd` retains exporting buffer
through consumer callback; unique FD ownership transferred to independent
runtime, caller guarantees completion even on error/unwind.
`VulkanBackend::import_foreign_opaque_fd` validates identity, format,
usage, dedicated allocation and completion contract, exact driver
requirements and actual capability. Uses existing actual special
allocation and acquire submission, leases imported memory through
subsequent operations. Invalid metadata rejects without host fallback.
The unsafe caller must truthfully supply producer's real metadata and
completion proof; the API cannot verify arbitrary untrusted OS handles
or infer completion from a claimed flag alone.

## Actual validation (software Vulkan)

`tests/foreign_runtime.rs` independently constructs raw Vulkan Entry,
instance, device, queue and command pool using ash (no Aixr backend
utility/session inside foreign runtime), selects matching real device
and driver UUID, executes actual vkAllocateMemory with OPAQUE_FD import,
queue-family external acquire, copy and fence wait. For opposite direction
the independent raw runtime allocates exportable dedicated memory and
uses native vkCmdFillBuffer to write original payload, records external
release, waits a real fence, obtains export FD. Aixr imports, acquires
and executes actual native add on the original imported memory. Both
directions leave producer/consumer payload transfer to native memory;
explicit final verification readback is not an interop staging copy.

Actual Mesa SoftwareCpu, lengths 1/63/65/513/1027/4097:
**17,298 exact scalars** (5,766 foreign native readback, 5,766 imported
original and 5,766 native doubled results), five format/UUID/fence/
allocation mismatches rejected. Native transfer reports show zero staged
interop bytes and unchanged upload/download counters across import; native
acquire contributes exactly one submission. Source drop after foreign or
native acquire and all leases retired (zero live bytes). Actual enabled
Vulkan validation + synchronization validation, no VUID/SYNC-HAZARD found.
Physical hardware, DMA-BUF, Windows native external handle types, GPU
DLPack raw pointer formats and asynchronous external semaphore interop
remain unsupported/unqualified in this bounded path.

```sh
AIXR_TEST_REQUIRE_SOFTWARE=1 cargo test --locked -p aixr-vulkan --test foreign_runtime -- --ignored --test-threads=1 --nocapture
```

## Native ABI follow-up

Retained backing can now be truly replaced with a different adopted
producer allocation (same dtype), not only dynamic geometry. Candidate
validated before swap; old deleter runs outside locks; shared version
advances, stale aliases reject, failed candidate independently released,
registry capacity checked against actual replacement extent. Actual native
C replacement test verifies three original producer callbacks plus
snapshot exact values; independent Rust test verifies clone version,
failure atomicity and last-owner callback.
