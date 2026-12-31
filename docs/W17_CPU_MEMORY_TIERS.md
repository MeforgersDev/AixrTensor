# W17 explicit native CPU memory tiers

Frozen baseline: `d3cfb6ef3f5ed9d6a12bea2407b39f3d9de016d6`.
This is a real optional CPU tensor store, not GPU memory virtualization,
OS swapping, or a third-party allocator wrapper.

## Source review

- ONNX Runtime `f217402897f40ebba457e2421bc0a4702771968e` (MIT):
  `onnxruntime/core/framework/bfc_arena.cc:311,511,652,871`,
  `BFCArena::AllocateRawInternal/Shrink/FreeAndMaybeCoalesce`. Shrink
  checks entire regions for live chunks before releasing backing;
  coalescing respects stream ownership. Source fingerprint
  `cfd4aa6356b28f4c94f7d19def21a3589a10b1a367749fedfff5093ddb856fdb`.
- TVM `51f2ced92f55aff18992ccfbe8c76834e5c4aa4c` (Apache-2.0):
  `src/relax/transform/static_plan_block_memory.cc:206,300,889`,
  `TokenAllocatorMixed::Release/CheckForRelease` verifies zero references
  before storage becomes available. Source fingerprint
  `216b84364cd0725bc618078cbcb280f506404d1508a930d94bf75cd2446ad74d`.
  Native tier storage uses separate independently written reference/lease
  lifetimes and explicit bounded recomputation/disk policy. No vendor code
  copied, no claim those two reference APIs implement this exact disk tier.

## Native executable contracts

`aixr_memory::tier::TensorTier` owns immutable checked F32/F64/I32/I64/U8/
canonical Bool8 little-endian payloads with actual `Vec` capacity accounting,
rank/scalar/empty/overflow bounds and store-scoped handles. A tensor can
be pinned, explicitly disk-spillable or deterministic recipe-backed.
Idle LRU selection / explicit trim never releases externally leased or
pending-event buffers; all in-flight recipe inputs acquire immutable leases
during actual native computation. Pending CPU event tokens retain unique
inputs until explicit acknowledged completion. They are ownership tokens,
not simulated GPU fences or proof of native device queue completion.

Native F32 recipes execute fill, affine range, Add, Mul and ReLU with exact
shape/dtype admission, only earlier immutable dependencies, bounded
transitive work/depth and reference-safe removal. Recipes recompute after
actual resident allocation eviction. If the requisite immutable inputs
and output cannot coexist under the resident cap, the operation explicitly
fails; it does not silently route to another device or allocate oversized
scratch. This initial recipe set has no imported arbitrary code or callback.

Disk is optional and explicitly configured under an existing caller-provided
directory. A unique owned child directory is created (0700 on Unix).
Canonical file format: 8 magic bytes, dtype/rank/reserved, tensor identity,
payload length, exact shape, bytes and SHA-256. Readers check descriptor,
actual file extent, expected original stored digest and checksum before
publishing any resident data. Declared file counts never control allocation;
canonical Bool8 bytes are validated. The stored digest is integrity evidence
within the process, **not authenticated durable checkpoint storage**.
A changed saved copy fails even when a new checksum has been recomputed.

Spill writes to exclusive temporary path, checks exact native file length,
syncs file, atomically links without replacing an existing final path,
then removes its temporary name. This same-filesystem hard-link requirement
can fail explicitly on unsupported filesystems; memory remains resident.
Incomplete temp cleanup is accounted conservatively and retried, known owned
paths only are cleaned. No recursive user-directory deletion. The immutable
disk backup stays charged after reload, enabling repeat eviction with no
rewrite; actual full backup digest is revalidated before dropping resident
bytes. Corrupt backup or failed budget admission retains valid resident input.
Crash recovery/directory-fsync durability, filesystem allocation blocks,
external attacker-controlled directory races, and authenticated distribution
are outside this contract.

Stats report exact resident Vec payload capacity/logical bytes, free capacity
under configured cap, unique leased/pending capacity, actual owned encoded
file bytes and logical spilled payload, pending temporary reservation,
allocation/eviction/write/read/recompute counts and high-water values.
These are not physical RSS, page residency, filesystem free space or actual
disk sectors allocated. Resident and disk copies can coexist and are
separately charged. User input/metadata/bookkeeping allocations are not
represented as resident tensor capacity.

## Actual verification

- Disk budget/atomic no-clobber/temp failure, immutable lease and duplicate
  pending event retention, actual 2×16-byte payload spills (2×88-byte real
  file lengths), reload exact I64_MIN and 2^53+1, shape/extent/canonical
  encoding/overflow rejection.
- Corrupt header/length/payload and tampered checksum rejected; full original
  memory-side digest checked; corrupted backup cannot replace valid resident.
- Real F32 DAG: 30 executions including explicit eviction/replay, 24 exact
  independently calculated results. Explicit trim/pressure, zero/scalar
  metadata, dependency and work/depth caps, concurrent retention tested.
- User example executes native output [2,4,6,8], evicts resident 48 bytes to
  actual zero, then replays output exactly. Optional disk case writes an
  actual 88-byte encoded file for 16-byte source, reads it back and executes
  two recipes; directory owned files removed after use.

Reproduce:

```sh
cargo test --locked -p aixr-memory
cargo clippy --locked -p aixr-memory --all-targets -- -D warnings
cargo test --locked --release -p aixr-memory
cargo run -p aixr-memory --example tier_demo
mkdir -p /tmp/aixr-tier-demo-parent
cargo run -p aixr-memory --example tier_demo -- /tmp/aixr-tier-demo-parent
```

Frozen G26 acceptance is implemented for native bounded CPU tensor storage:
budgeted idle eviction/recompute, optional real disk tier, checked
serialization, capacity/ownership accounting and atomic failure semantics.
The cross-provider common Runtime host/device planner, native Vulkan
spill/restore using real device events or physical GPU RAM and integration
with arbitrary graph operators remain separate unqualified scope.
