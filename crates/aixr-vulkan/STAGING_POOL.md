# Opt-in native Vulkan staging allocation reuse

The existing session APIs remain compatible and default to
`StagingPoolConfig::DISABLED` (both limits zero): allocate temporary
host-visible VkBuffer memory for each transfer, complete the transfer,
then release it. To opt into reuse:

`VulkanBackend::open_with_staging_pool(selector, policy, memory_budget,
StagingPoolConfig { max_cached_bytes, max_cached_allocations })`

Both limits must be nonzero to enable caching. These limits bound
**idle** real Vulkan staging allocations by their actual driver
requirement-size charge. Active leases remain constrained by the W9
MemoryBudget (staging, total, allocation count). They are not promised
free VRAM, physical heap size, process RSS or async transfer capacity.

The pool belongs to executor clones for one native context, rather than
the Context object itself. It owns cached Allocations that retain the
Context; Context does not own the pool (no Arc ownership cycle). The
last executor/lease drops the pool and all idle allocations. Logical
devices opened separately never share a pool, even with equal physical
UUIDs. Public foreign-buffer checks precede staging acquisition.

## Reuse contract

For every nonempty required staged transfer, a unique lease obtains an
idle native allocation of compatible usage direction (TRANSFER_SRC vs
TRANSFER_DST) and capacity at least as large as requested. Choose the
smallest matching capacity. On a miss allocate a real host-visible
buffer through the existing W9 reservation and compatible-memory-type
selection path. The pool never changes memory type policy, maps a
device-local buffer instead, or substitutes a P2P/zero-copy route.

The mapping, cache flush/invalidate, native buffer copy/barrier and
synchronous queue/fence behavior are unchanged. Only the requested range
is written/read/copied, even if the staging allocation has greater
capacity; previous tail bytes are not included in new outputs.
A lease can return to the idle pool only after a **successful completed
fence and completion of required host mapping/unmapping**. Upload finishes
after the host write/unmap and native copy fence; readback finishes
after the copy fence and host read/unmap. Parameter, compact, packed,
indices and attention mask uploads use the same upload lease contract.
Host-staged cross-context transfers use independent source/destination
pools while retaining the ordinary host vector between the legs.

Any early error or uncompleted lease is discarded, not recycled. If a
native submission completion cannot be established, the existing W9
conservative retained-charge/resource lifetime policy applies, rather
than freeing memory possibly still in use. An allocation rejected by
W9 memory/count budgets does not enter the cache; native allocate/bind
errors obey the existing reservation rollback policy.

If an otherwise successful lease would exceed a cache ceiling or return
after an intervening purge, discard it (no implicit eviction of other
entries). Idle cache entries remain honestly charged in the memory
ledger and may therefore cause a later memory budget denial. There is no
automatic purge/retry on such a failure. The caller can explicitly purge
and reattempt. Default-disabled sessions retain the previous memory usage
and admission behavior.

## Accounting and purge

`staging_pool_usage()` returns one consistent mutex-protected pool
snapshot: config, idle cached actual bytes/count, unique checked-out
actual bytes/count and their peaks, cumulative hits/misses, successful
new allocations, failed allocation attempts, recycled/discarded leases,
unfinished discard subset, and removed bytes/count from purges.
Misses include allocation attempts that fail. Completed checkouts include
only successfully acquired allocations. Cache hits incur no native
allocation. Success counters for actual data transfers remain in
`ExecutionStats`; the amount of data copied and the command dependencies
do not shrink because an allocation was reused.

`purge_staging_pool()` detaches all idle allocations and returns removed
bytes/count. It advances the cache generation so outstanding leases
already acquired before purge are not recycled when they return.
Allocations checked out during purge remain valid; purge never destroys
a busy buffer. Concurrent new-generation work may repopulate the cache.
Native destruction and W9 ledger updates occur outside the pool lock.
The report counts cache entries removed; when a terminal driver failure
requires retention it does not claim that the underlying native memory
was freed. Pool and ledger snapshots are separately consistent, not one
atomic cross-structure transaction. At quiescence all cached and
checked-out staging bytes are included in the ledger, along with any
retained allocations.

## Source inspection and native specifications

Reference inspected, not copied: llama.cpp/ggml commit
[7b4e98e2c4df963fdcaed2dacd6cbd200a3d1ed1](https://github.com/ggml-org/llama.cpp/tree/7b4e98e2c4df963fdcaed2dacd6cbd200a3d1ed1),
MIT license, copyright 2023–2026 ggml authors.
[`ggml/src/ggml-vulkan/ggml-vulkan-buffers.cpp`](https://github.com/ggml-org/llama.cpp/blob/7b4e98e2c4df963fdcaed2dacd6cbd200a3d1ed1/ggml/src/ggml-vulkan/ggml-vulkan-buffers.cpp)
contains `ggml_vk_ensure_sync_staging_buffer` overloads (388–407)
which retain a shared staging buffer and resize on insufficient capacity;
`ggml_vk_submit_sync` (414–431) executes deferred input copies,
submits work, waits for a fence and collects deferred outputs;
`ggml_vk_buffer_copy` (771–792) holds both devices' mutexes across the
host-staging path. AixrTensor's independent synchronous baseline differs
by a bounded pool with unique checkouts, exact transfer-direction use,
best-fit capacity, explicit idle accounting and purge generation, and
independent host staging vectors across contexts without paired locks.
No ggml code is copied or linked; no throughput comparison is implied.

Official Vulkan specifications reviewed:
[vkMapMemory](https://docs.vulkan.org/refpages/latest/refpages/source/vkMapMemory.html)
requires application synchronization and completed previous device usage;
[vkWaitForFences](https://docs.vulkan.org/refpages/latest/refpages/source/vkWaitForFences.html)
and [Synchronization and Cache Control](https://docs.vulkan.org/spec/latest/chapters/synchronization.html)
describe host completion of submitted work;
[vkFlushMappedMemoryRanges](https://docs.vulkan.org/refpages/latest/refpages/source/vkFlushMappedMemoryRanges.html)
and [vkInvalidateMappedMemoryRanges](https://docs.vulkan.org/refpages/latest/refpages/source/vkInvalidateMappedMemoryRanges.html)
describe noncoherent visibility;
[vkFreeMemory](https://docs.vulkan.org/refpages/latest/refpages/source/vkFreeMemory.html)
requires that pending resource use has completed. This pool changes
allocation lifetime only, not those synchronization obligations.

## Actual native verification

`cargo test --test vulkan_staging_pool -- --ignored --test-threads=1 --nocapture`
requires a selected real ICD. The integration tests warm two allocations
with 257 F32 values, reuse larger capacity for exact shorter ranges
and native negation, validate cache/ledger/transfer counters, concurrency,
cache bounds and direction separation, explicit purge after budget
rejection, zero stale reads, foreign-context rejection, cross-context
reuse of each staging leg, and default-disabled behavior.

`cargo test --lib staging_pool_lifetime_tests -- --ignored --test-threads=1 --nocapture`
runs the native internal lease test: unfinished early-return allocations
never recycle, and a purge between an actual completed copy fence and
lease return invalidates the earlier generation. All mathematical
checks use native Vulkan readback. Software allocator correctness and
observed allocation reuse are not a throughput or physical hardware
qualification result.
