# Native generation-aware object and virtual-array storage

## Implemented entry points

`aixr_memory::kv::KvStore` is object-safe and independent of the chunk-array
implementation. The local backend uses immutable per-key generation records,
checked metadata, tombstones and atomic no-clobber hard links for CAS between
independently opened handles. Generation 1 starts at first publication and
deletion consumes a generation, eliminating delete/recreate ABA. Native reads
seek to the requested byte range; no whole-object allocation is required.
`AsyncStore` owns a fixed worker pool, bounded queue, admitted operation sizes,
deadline and per-job cancellation. A blocked remote read polls its cancellation
token; shutdown requests cancellation of queued/active operations.

`HttpStore` performs actual HTTP/1.1 requests against an explicitly supplied
numeric loopback address. It uses HEAD/stat, GET/Range/Content-Range, PUT and
DELETE with strong numeric ETag conditionals and a bounded sorted listing at
`/v1/objects?prefix=...`. Object responses carry X-Object-Size; listing is
tab-separated key/generation/size records. The adapter is a deliberately small
protocol, not a general web client or a cloud-vendor SDK. No redirect, DNS,
proxy, public network endpoint, authorization header, chunked encoding or TLS.
Nonconforming lengths/headers and stale conditions fail; writes interrupted
after transmission are reported as OutcomeUnknown, never retried silently.
The user must reconcile by checking object state.

`KvArray` composes either backend using immutable SHA-256-addressed chunks and
a transactional manifest object, preserving old snapshot references across
updates. Each changed manifest is a CAS publication. Reads fetch only touched
chunks and verify the full selected chunk against its digest. Failed CAS can
leave unreferenced chunks, not an overwritten manifest. Array handles reject
foreign snapshot identities. Namespace contents must be owned by the array;
arbitrary deletion/overwrite of chunk keys is rejected by generation or digest
validation on read, not repaired.

`CachedStore` resolves current generation before consulting range cache,
coalesces same-generation in-flight reads, uses an independent shared request
deadline, and LRU-evicts completed entries under entry, bytes and in-flight
bounds. Cancellation of a waiter does not cancel the shared read. Mutations
are write-through; no stale data survives the generation comparison. Cache
bounds account internal retained payload and pending range reservations, not
caller-returned copies or allocator metadata. Asynchronous read jobs can be
submitted via AsyncStore. There is no asynchronous writeback or speculative
prefetch scheduler.

`VirtualArray` is a read-only byte-level virtual selection spanning distinct
immutable snapshot handles and backend stores. Layer order specifies overlap
precedence (last wins), gaps return fill, positive/negative/zero stride is
validated, and selected indices are grouped by source chunk. Occluded layers
do not perform I/O. Writable stacks are explicitly rejected, as there is no
cross-store distributed transaction.

## Verification

`cargo test --locked -p aixr-memory --test kv_native -- --nocapture`

- Independent in-memory generation oracle: 180 operations each on actual local
  filesystem and actual loopback HTTP (360 total), including CAS, deletes,
  range reads, list, missing and ABA checks.
- Two independently opened local/HTTP handles, eight racing writers per
  backend: one winner and seven conflicts.
- HTTP range response body physically 33 bytes of an 8192-byte object;
  independent fixture counts payload bytes (not TCP/TLS/HTTP overhead).
- Identical content-addressed chunk array over local and HTTP: 64 actual writes,
  128 independent partial current/historical snapshot comparisons.
- Bounded async queue, queue overflow, eight actual asynchronous writes and
  reads, cancellation while actual socket is blocked, two real socket timeouts
  including uncertain mutation acknowledgement; inconsistent HTTP headers,
  range and response lengths rejected.
- Eight concurrent cache waiters, cancellation of one, seven exact outputs;
  one native backend read transfers 41 bytes total, 120 additional independent
  freshness/pressure cases and bounded eviction.
- 120 independent random strided virtual-stack selections combining local and
  HTTP snapshots; occluded remote interval makes no remote requests, and 10
  selected remote bytes fetch one 64-byte physical chunk instead of reading
  the full 512-byte source; source mutation does not alter retained snapshot.

No third-party runtime dependency was added. These are the bounded R22-ST01
acceptance implementation and substantial R22-ST03/ST04 slices. Scope does
not establish production remote cloud delivery, TLS/auth, cross-store mutable
transactions, speculative cache prefetch, asynchronous writeback, Zarr3 codec
interoperability, or global storage quota/garbage collection. Local directory
root must be trusted against uncoordinated filesystem mutation; generation and
key counts bound normal owned storage. Local key-directory creation serializes
admission with a process-independent create-new marker; crash during admission
can leave the marker, and new-key creation times out until explicit operator
recovery. Unix directories are synced after publication; platform-specific
crash-durability outside Unix is not claimed.
