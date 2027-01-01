# Native chunked storage (W20)

`aixr_memory::chunked` implements local out-of-core typed N-D arrays without a
third-party tensor or storage runtime. Its independent format (AIXRCH01) stores
only metadata and non-fill chunk objects, not a dense backing allocation. The
public API includes `Schema::typed`, `ChunkStore::{create,open,latest,snapshot}`,
`Selection::{full,compose}`, typed `Snapshot::read_values`,
`Transaction::{read_values,write_values,resize,abort,commit}`, and explicit
offline recovery. It supports rank 0–16, empty axes, signed affine permutations
and strides, repeated read, and injective writes. No silent type conversion:
13 representations include native integer and float types, exact half/BF16
bits and canonical Boolean bytes. All payloads are little-endian.

Storage uses immutable SHA-256 addressed fixed-size chunks. Missing chunks
are synthesized from the exact per-element fill. Dirty edge chunks are cleared
on shrink and all-fill chunks are dropped from the new manifest, so subsequent
growth never exposes deleted cells. Snapshot handles refer to immutable generation
manifests and survive resize/write. Physical files referenced by older snapshots
remain retained. Per-request limits bind touched chunks/bytes, rank, result
elements, metadata, manifest bytes and directory scanning. Reads touch only
selected chunks, not full arrays. Write may also read a previously existing
identical blob to validate its content; cumulative native I/O counters report
these actual bytes. Cancellation is checked before/within coordinate enumeration,
between chunk operations, during resize and immediately before publication;
an individual synchronous filesystem call cannot be cancelled once issued.
Cancellation/failure discards the uncommitted working index of that operation;
immutable staged blobs may remain for offline recovery.

Publication protocol: write temporary file with create-new, fsync file, create
authoritative immutable link with same-directory hard_link (no replacement),
sync directory on Unix. Before publishing a generation, sync chunk directory
as well, including links created by concurrent blob publishers. Exact generation
name is a compare-and-create commit slot. Each manifest stores the preceding
manifest's digest and a checksum; readers verify the entire published ancestry.
Concurrent transactions based on the same generation have exactly one winner.
Reopening either sees the old complete generation or the new complete generation,
never a partially updated index. If directory sync fails after publication,
caller receives PublishedNotSynced, not a false rollback. Archive/cleanup is
explicitly **offline exclusive**; it retains every published manifest and all
referenced objects, removes only recognized temporary/unreferenced blobs under
bounded scan/removal limits. No automatic online garbage collection, remote
backend, compression, OS crash/power-loss simulation, or Windows directory
durability guarantee. The store must be exclusively managed by the library,
not concurrently modified by arbitrary external processes. Local filesystem
must support atomic same-directory hard links. Logical bytes and physical file
lengths are distinct; accounting does not claim actual disk sector allocation.
Manifest history verification currently scans all generations (bounded by limits).

## Reference source audit

Pinned TensorStore `d40d3996aba8e2d1e8235bc03e3b3a17ae7fa0f9`, Apache-2.0
project license, LICENSE SHA-256
`628786ec1554437a196542bac39a41bcd76c8a6752f0d9b45c4017555c1d6926`.
Inspected exact source:

- `tensorstore/driver/driver.h` lines 189/211 `Driver::Read/Write`;
  231 `ResolveBounds`, 260 `Resize`, 272 `GetStorageStatistics`;
  SHA-256 `634373f3c7756312a2163aa81aafa04c2704d5e1c931dbb50f1ec0de9ba71276`.
- `tensorstore/index_space/index_transform.h` line 98 `ComposeTransforms`;
  SHA-256 `4afaab98c3e97a8f0e3c9c9a8d859f6f93b6ad92fe8d2bd9f8665b5d10fbb59b`.
- `tensorstore/transaction.h` lines 218/235 `Abort/CommitAsync`;
  SHA-256 `2b5b1caa31ed4ca78949654a1179390ad39ac920b618cffd17a68a708fe79cc4`.

These are behavioral references; the implementation and format are original
Rust, not copied source or bindings. TensorStore runtime was not executed;
the comparisons use independently enumerated dense coordinate/storage oracles.

## Native conformance

```sh
cargo test --locked -p aixr-memory --test chunked -- --nocapture
cargo test --locked -p aixr-memory
cargo clippy --locked -p aixr-memory --all-targets -- -D warnings
```

Nine conformance tests, plus 33 preexisting memory tests, pass under Linux.
Independent deterministic dense reference: 904 selection/resize operations,
514 written scalars, 27,833 exact scalar reads, 144 committed generations
across rank 0 through 5, with permuted signed strides and snapshots read again
after reopen. Eight simultaneously competing writers resulted in exactly one
commit and seven generation conflict errors; cleanup in batches of two removed
exactly seven abandoned blobs without touching retained snapshot data.
Fault injection before/after publication and two real subprocess exits
(exit 71, before/after commit) retain exact old/new 16-element arrays and
reopen correctly; cleanup removed exactly two unreferenced objects.
Actual sparse 10^9 × 10^9 I32 logical array (4×10^18 logical bytes) wrote and
read nine values in a single 1024-byte chunk, with no dense allocation; resize
and regrow yielded fill while an older snapshot retained all nine values.
All 13 physical encodings, repeated reads, strict aliasing/type rejection and
all 65,536 binary16 payloads execute natively. Corrupt chunk checksums and
manifest checksums, cancellation, selection and chunk I/O limits reject explicitly.

Expanded acceptance: X12 (20), X13 (20), X14 (8) close the defined local
filesystem, bounded engineering scope, not general TensorStore parity.

## Extended crash and integrity conformance

The native publication path exposes synchronous observation of six **actual**
boundaries: temporary created, payload written, file synced, authoritative hard
link visible, directory synced, temporary removed. A real subprocess exited
without Rust destruction at each boundary, with a nine-chunk manifest update.
First three exits reopen the complete previous generation; last three reopen
the complete new generation. All historical snapshots remain exact; bounded
offline recovery removes abandoned temporary links/objects and verification
passes before/after cleanup. This tests process loss, not OS power interruption.

Six independent OS processes prepared transactions against generation zero,
then released from an external barrier; exactly one complete generation, five
conflicts. All 63 selected values are from the single selected winner. The
historical manifest audit compared 72 physical scalars / 288 actual bytes,
12 chunk records / two deduplicated live blobs. Ten abandoned objects were
recovered. The integrity audit reads all referenced historical payloads (bounded
record/unique object/byte/scalar budget) and checks checksums, canonical type,
non-fill sparse representation and edge padding. A changed historical blob
is caught although latest snapshot contains no reference; an adversarial
checksum-consistent manifest/blob chain with invalid edge padding is also
rejected. Snapshot integrity is not an authenticity guarantee.

Native selective I/O profile: a 256×256×4 U32 array, four real chunks, 4,096
same-input exact scalar reads per trial, seven timing samples. Actual per-trial
read/write payload: 16,384 bytes versus 1,048,576 logical dense bytes (64×
fewer storage bytes). File metadata independently totals exactly 16,384 bytes.
Observed median in this contended Linux debug run: 25,520 μs. Not a speedup
claim or a physical sector I/O measurement. Extended conformance: 15 new
native tests PASS and strict aixr-memory Clippy PASS.
