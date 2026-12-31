# Explicit native Vulkan buffer transfers

These APIs copy contiguous F32 buffer element ranges exactly, including raw
NaN encodings, signed zeros and subnormals. The destination is a new
immutable resident allocation; no in-place updates, aliasing or tensor
arithmetic are involved.

- `copy_device_buffer(input, range, budget)` operates only within the
  current logical device context (including executor clones). It records
  one native `vkCmdCopyBuffer`, followed by a transfer-write to
  compute-read/transfer-read buffer barrier, and waits for the submission
  fence. It does not issue a compute dispatch or host staging transfer.
  Earlier producers of the immutable source have completed with a barrier
  exposing writes to transfer readers; the same context's queue and
  command pool are externally synchronized.
- `destination.copy_host_staged_from(source, input, range, budget)`
  requires **distinct logical contexts**, including independent opens of
  the same adapter UUID. It allocates the destination first; then the
  source records a buffer copy into a host-visible staging allocation,
  transfer-to-host barrier and fence wait. The readback is copied into
  an ordinary host F32 vector, preserving bits. The destination uses its
  own staging upload, host-write to transfer-read barrier, buffer copy,
  destination visibility barrier and fence wait. The readback vector is
  retained until the destination transfer completes. Mapping flush and
  invalidate behavior is the existing noncoherent-safe allocation path.
  No peer-to-peer memory, device groups, external memory imports, host
  aliasing/zero-copy or cross-device semaphore mechanism is claimed.

Each successful path returns the new buffer and a `TransferReport`.
The report carries the exact operation path, source/destination driver
adapter index, UUID and kind, source/destination process-local session
IDs, copied range offset and length, payload bytes and completed
native-copy/host-download/host-upload/submission counts. Same-session
copy is counted once under destination_submissions (source_submissions=0).
A session ID is a monotonic process-local identifier shared by executor
clones, **not** a persistent adapter identifier, a security token or a
native Vulkan handle. Independent opens have different session IDs even
when their physical UUIDs agree. Context ownership is enforced by Arc
identity, not by the public number.

## Validation, budgets and accounting

A caller chooses `TransferBudget { max_payload_bytes }` or
`TransferBudget::UNLIMITED`. The limit applies to logical F32 payload
bytes per operation, not peak RSS, allocation alignment, staging
duplication or a measured free-memory budget. Range, element-to-byte
arithmetic, context ownership and destination size limits are checked
before traffic. The destination allocation is also attempted before
cross-context readback. A zero-size range returns an empty allocation
sentinel and performs no native transfer/dispatch. Ranges use Rust's
half-open [start,end) convention; end beyond input length or reversed
ranges fail explicitly. Calling the host-staged method with executor
clones from the same context returns `TransferPathMismatch`; passing
foreign source buffers returns `ForeignBuffer`.

The cumulative shared `ExecutionStats` includes:

- `device_copy_bytes`: actual completed explicit device-copy payload
  bytes, independent of host upload/download counters.
- `host_staged_download_bytes`: completed host-staged source readbacks,
  included in `download_bytes`.
- `host_staged_upload_bytes`: completed host-staged destination
  uploads, included in `tensor_upload_bytes`.

A nonempty same-context copy uses one native submission and no dispatch
or shader parameter upload. A nonempty host-staged copy uses one source
and one destination submission. The report counts that operation, rather
than subtracting cumulative snapshots that may include concurrent work.
If the source readback succeeds but the destination upload fails, the
source counters still record the completed leg; no successful report is
returned. A failed read/mapping after a completed queue submission is
not a successful host readback; submissions and completed-byte counters
have different semantics. Cross-context staging uses per-operation
allocations and never simultaneously holds two context queue locks,
allowing opposite-direction transfers without a dual-lock dependency.
Buffers and executor clones retain native parents until resources can
be released safely, using the existing synchronous lifetime contract.

## Reference inspection and official specifications

Reference inspected, not copied: llama.cpp/ggml at commit
[7b4e98e2c4df963fdcaed2dacd6cbd200a3d1ed1](https://github.com/ggml-org/llama.cpp/tree/7b4e98e2c4df963fdcaed2dacd6cbd200a3d1ed1),
MIT license, copyright 2023–2026 ggml authors.
[`ggml/src/ggml-vulkan/ggml-vulkan-buffers.cpp`](https://github.com/ggml-org/llama.cpp/blob/7b4e98e2c4df963fdcaed2dacd6cbd200a3d1ed1/ggml/src/ggml-vulkan/ggml-vulkan-buffers.cpp),
`ggml_vk_buffer_copy_async` and `ggml_vk_buffer_copy` (lines 760–792),
use same-device native buffer copying and, for distinct devices, a
source synchronized staging buffer and host write into the destination;
the shared staging lifetime uses two device mutexes. In
[`ggml-vulkan.cpp`](https://github.com/ggml-org/llama.cpp/blob/7b4e98e2c4df963fdcaed2dacd6cbd200a3d1ed1/ggml/src/ggml-vulkan/ggml-vulkan.cpp),
`ggml_backend_vk_cpy_tensor_async` (18057 onward) explicitly restricts
Vulkan-to-Vulkan async copy to the same device. AixrTensor's independent
baseline exposes the path choice as distinct APIs, uses fresh destination
allocations and a privately owned blocking host vector across contexts,
and records per-leg traffic. No ggml code or dependency was incorporated.
This is a semantic comparison, not a feature-parity or speed claim.

Official Vulkan documentation examined:

- [vkCmdCopyBuffer](https://docs.vulkan.org/refpages/latest/refpages/source/vkCmdCopyBuffer.html):
  source and destination must belong to the command buffer's device,
  with valid nonoverlapping in-bounds regions.
- [VkBufferMemoryBarrier](https://docs.vulkan.org/refpages/latest/refpages/source/VkBufferMemoryBarrier.html)
  and [Synchronization and Cache Control](https://docs.vulkan.org/spec/latest/chapters/synchronization.html):
  access scopes and dependencies establish visibility.
- [vkFlushMappedMemoryRanges](https://docs.vulkan.org/refpages/latest/refpages/source/vkFlushMappedMemoryRanges.html)
  and [vkInvalidateMappedMemoryRanges](https://docs.vulkan.org/refpages/latest/refpages/source/vkInvalidateMappedMemoryRanges.html):
  noncoherent host memory requires flush/invalidate and appropriate
  synchronization with device work.

## Testing

`cargo test --test vulkan_transfer -- --ignored --test-threads=1 --nocapture`
requires a genuine selected Vulkan ICD. Tests exercise same-context
shader-output-to-copy-to-shader visibility, exact raw-bit range copy,
explicit cross-context copy and round trip, session/UUID identity,
budget/range/foreign-context rejection with no traffic, empty copies,
and concurrent opposite-direction copies with retained resource lifetime.
Software Vulkan tests can establish logical device and transfer behavior,
not physical adapter-to-adapter performance or physical GPU qualification.
