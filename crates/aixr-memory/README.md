# aixr-memory

Native initialized **host byte storage**. This data plane is distinct from the
`aixr-plan` metadata scheduler: it actually owns and copies bytes. It does not
make GPU allocations, pin pages, issue DMA, or synchronize real devices.

## Examples

```rust
use aixr_memory::{BufferPool, PoolConfig, Request};

let pool = BufferPool::new(PoolConfig::bounded(4096))?;
let mut a = pool.from_bytes(&[1, 2, 3, 4], 64)?;
let snapshot = a.view(0, 4)?;
a.write(1, &[99])?;
assert_eq!(snapshot.as_slice(), &[1, 2, 3, 4]);
assert_eq!(a.as_slice(), &[1, 99, 3, 4]);

let event = pool.begin_event()?;
pool.hold_for_event(event, &a)?;
let source = pool.event_read(event, a.id())?;
drop(a);
let mut destination = pool.allocate(Request::new(4, 1))?;
destination.write(0, source.as_slice())?;
// In an actual backend, signal only after confirmed completion or cancellation.
pool.complete_event(event)?;
drop(source);
pool.validate_accounting()?;
# Ok::<(), aixr_memory::Error>(())
```

## Contract and limits

- Admission charges actual retained `Vec<u8>` capacity plus the estimated
  backing capacities of not-yet-materialized reservations. The mutex serializes
  admission/commit; unexpected allocator over-allocation is discarded before
  publication. The cap excludes allocator metadata and internal transient
  over-allocation, physical RAM page residency, process-wide overhead, and data
  owned by other systems.
- Size classes prefer power-of-two cache blocks; exact-size fallback avoids a
  class-rounding OOM when the raw padded allocation fits. Free cached capacity
  is purged on pressure. Cache placement uses a best-fit capacity class with a
  bounded waste ratio. Cached bytes are scrubbed prior to reuse, not claimed as
  secure forensic erasure.
- Nonempty returned byte slices have the requested power-of-two **host virtual
  address** alignment; the pool allocates padding and charges that capacity. It
  does not establish pinning, physical alignment, DMA capability or device
  visibility. Empty buffers have no dereferenceable address.
- Cloned buffers, immutable nested views and event readers share allocation
  ownership. Mutation requires `&mut Buffer`, copying bytes to an admitted
  allocation if the old bytes have any shared owners. Failed COW leaves the
  original intact. Failed or dropped reservation releases its charge.
- `begin_event` and `hold_for_event` retain allocation identity. They are
  ownership bookkeeping, not actual asynchronous submission. `complete_event`
  must be called only when an operation has completed or is provably cancelled.
  Dropping an event identifier does not complete the event. An immutable event
  reader may outlive completion and still prevents reuse until dropped.
- Descriptor limits bound materialized/cached/reserved buffer records, event
  records and event hold records independently of byte capacity. Handles on a
  single shared allocation are not charged repeatedly. The pool does not
  bound memory allocated by application code outside its own buffers.
- `PoolStats` reports live logical bytes, physical capacity, pending retirement,
  cache, reservation charge and peak accounting separately. It is not an OS RSS
  measurement. `validate_accounting` walks allocation and cache registries and
  event ownership as an independent consistency check.

No `unsafe` code or third-party dependencies. Use `cargo test -p aixr-memory`
when integrated into the workspace, or `cargo test --manifest-path Cargo.toml`
in the standalone package.
