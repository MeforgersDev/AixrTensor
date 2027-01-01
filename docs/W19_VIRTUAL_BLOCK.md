# W19-MEM04: bounded virtual offset-only block

Additional acceptance entry W19-MEM04 (P1 / M=3), independent of the
frozen W15 catalog and GF09 native graph schedule.

Reference: [VulkanMemoryAllocator v3.3.0, commit
1d8f600fd424278486eade7ed3e877c99f0846b1](https://github.com/GPUOpen-LibrariesAndSDKs/VulkanMemoryAllocator/tree/1d8f600fd424278486eade7ed3e877c99f0846b1),
MIT, actual `include/vk_mem_alloc.h` file SHA256
`90ce12fc4a2466235a09ae02905dd0c13aee80c1bbf11b331ab61230c2ceb112`.
The `vmaCreateVirtualBlock` (16703), `vmaVirtualAllocate` (16755),
`vmaGetVirtualBlockStatistics` (16793) functions operate on offset
placement independently of backing Vulkan allocation. No upstream source
copied.

Aixr native `aixr-memory::virtual_block::VirtualBlock` is a standalone
safe Rust offset-space allocator. It does not own a host payload, device
buffer, address, mapping or GPU memory lease. It reserves bounded metadata
at creation (up to one million slots, maximal sorted free ranges at most
max_allocations+1); alloc/free never grow metadata vectors. Logical
capacity can be `u64::MAX`; no capacity-sized allocation is created. An
offset is an abstract coordinate, not a pointer or native address.

- Explicit deterministic first-fit or best-fit with checked power-of-two
  alignment and offset/extent overflow; optional exact offset placement
  without moving live handles.
- Unique per-block identity and monotonic slot generations. Stale and
  cross-block handles reject; generation exhaustion cannot duplicate an
  earlier handle. No raw buffer alias exposed.
- Coalesced sorted maximal free intervals, both-sided split/merge.
  All fallible checks before mutating placement state. Rejected requests
  update exact attempted/rejected/probe counters but not live placement;
  rejected frees never change state/counters.
- Exact live/available/largest interval and peak statistics, generation
  slot reuse, same slot/previous offset reuse, actual visited interval
  probes, interior split and coalescing counts. Metadata traversal is
  borrowed; payload backing bytes always zero. Reported metadata capacity
  is configured logical cap, not allocator RSS.
- No unsafe code, GPU allocation, Python or foreign engine.

Independent occupancy oracle enumerates actual abstract bytes for
both fit policies across 31/129/1,025-byte spaces: **24,000 randomized
allocate/fixed allocate/free episodes**, exact assigned offsets, free
ranges and all admission/reuse/probe/split/coalesced counters after
each, exact live generation descriptors and stale rejection.
Separate maximum-u64 address-space test confirms huge virtual range
without payload backing, checked end overflow, high alignment, full
coalescence and metadata denial. This is layout-only qualification;
actual backing allocation and use must be separately admitted by a
real memory/runtime API.

    cargo test --locked -p aixr-memory --test virtual_block -- --nocapture
    cargo test --locked -p aixr-memory
    cargo clippy --locked -p aixr-memory --all-targets -- -D warnings
