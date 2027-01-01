# W22 asynchronous generation-aware chunk cache

`aixr_memory::chunked::cache::AsyncChunkCache` provides a bounded native
worker pool with immutable content-addressed clean reads, concurrent in-flight
coalescing, cancellable reader waits, pin-aware LRU, opportunistic prefetch,
explicit invalidation, and private staged asynchronous writeback.

Manifest snapshots resolve content identity; cache keys use canonical store,
digest, exact size and element type. Identical verified content can be reused
across generations without making "latest" mutable or serving an unrelated
new generation's values to an old snapshot. No cache hit implies disk was
re-read. Direct read or explicit unpinned invalidation revalidates storage
against external corruption. A failed verified read is not retained and can
be retried. Fill is an independently owned caller result with no backend I/O,
bounded per payload; clean cache charges resident payload and expected
in-flight payload, not allocator metadata or temporary copy overhead.

Asynchronous native reads retain one actual work item per key. Tickets and
leases pin clean payload against eviction; cancelling one reader cannot
invalidate another reader's request. Admission rejects rather than overrun
byte/entry/in-flight caps. Cache ownership drains admitted work on drop,
including while retained read/write tickets live. Physical I/O stats count
successful verified local file chunk reads once, not each coalesced waiter.
They are backend file bytes, not claims about physical disk-sector reads.

Private staged transactions validate write geometry, aliases, dtype and byte
caps before retaining exact boxed payload. Overlay reads observe local patches
in stage order without changing clean cached data or base snapshot. Commit
admission is separately bounded by pending/running job count and staged bytes;
native worker executes real chunk writes and existing atomic manifest
publication. Generation CAS and immutable manifests reject competing writes.
A write cancellation before publication leaves the old generation authoritative;
after publication the completed generation is not silently rolled back. Only
completed transaction write calls contribute to write-I/O counters; a partially
failed operation may have safe orphan blobs handled by existing exclusive
recovery. No remote object store or Zarr compatibility claim.

## Local verification

* 6 real integration tests: 64 same-key asynchronous tickets, one cancelled
  wait and 63 full exact 2 MiB comparisons, one actual verified file read
  (2,097,152 bytes), 63 coalesced waiters in the measured run.
* 180 independent signed, permuted, repeated-axis and empty selections over
  two actual generations: 1,247 exact cells, 287 file chunk reads/5,740 bytes,
  284 bounded LRU evictions. Unchanged content reuses across snapshots;
  changed content and distinct stores remain separate.
* 24 competing writeback pairs: 24 actual manifest commits and 24 expected
  CAS conflicts, 860 physically new blob payload bytes in completed write
  calls in the measured run (concurrent winner may vary). Independent dense
  and reverse-stride read-your-writes checks, fresh and old snapshot checks.
* Pin pressure, partial prefetch, cancellation, cache invalidation, detected
  actual blob corruption, retried read, stage/admission budget rejection,
  cancellation/publish linearization and graceful worker shutdown.

```sh
cargo test --locked -p aixr-memory --test chunk_cache -- --nocapture
```

Comparison architecture reference: [TensorStore async cache](https://github.com/google/tensorstore/blob/d40d3996aba8e2d1e8235bc03e3b3a17ae7fa0f9/tensorstore/internal/cache/async_cache.h)
and [chunk cache](https://github.com/google/tensorstore/blob/d40d3996aba8e2d1e8235bc03e3b3a17ae7fa0f9/tensorstore/internal/cache/chunk_cache.h)
(Apache-2.0). Implementation is independent native Rust atop Aixr generation
manifests and verified local chunk storage.
