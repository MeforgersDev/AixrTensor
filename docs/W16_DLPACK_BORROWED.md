# W16 DLPack read-only foreign backing

G21 / DL06: native CPU0 versioned copy negotiation, preserving the existing
default explicit independent copy. Opt-in modes are Copy (0), PreferNoCopy
(1), RequireNoCopy (2). Required mode rejects writable producer descriptors
and IS_COPIED producers; preferred mode can copy writable data or retain an
already-produced read-only allocation. Unsupported ABI/device/type/flags,
metadata, signed offset/stride span and noncanonical BOOL8 fail strictly.

BorrowedTensor retains the producer managed ownership in an Arc and copies
only descriptor metadata at admission. Exact F32/F64/I32/I64/U8/BOOL8 scalar
read access does not allocate/copy data. Explicit bulk read and materialization
copy logical values; native computational Tensor remains owned storage.
Negative/gapped/zero strides, unaligned offsets, scalars and empty tensors
use the same checked signed-range plan as the existing copies. Bounds are
relative to caller-supplied access extent; pointer provenance and actual
allocation ownership cannot be portably proved. BOOL8 is verified as bytes.

The unsafe opt-in caller contract requires immutable, readable initialized
backing until final native/export reference release and a producer deleter
callable on any thread. No aliased writer is permitted. The internal Arc guard
is Send/Sync under that explicit contract; there is no assumption that a flag
alone proves thread safety. Last reference calls the original deleter once,
also on re-imported aliases and cross-thread release. C handles remain
monotonic and stale/discard semantics unchanged; producer callbacks occur
outside the registry lock. Registry quota uses max(logical bytes, provided
backing extent) for retained views, not an RSS claim; external owned export
lifetimes are outside registry handle accounting.

Versioned negotiated export can return a new read-only managed descriptor
retaining the identical foreign data pointer, byte offset and strides, with
separate owned shape/stride metadata and READ_ONLY (no additional IS_COPIED).
Required no-copy export of an owned native Rust tensor is rejected: it never
exposes that storage as a mutable external pointer. Legacy export and default
versioned export remain independent writable copies; modifying them cannot
affect retained foreign data. Consumer must honor READ_ONLY and release
exactly once; using a duplicate dangling token is outside the ABI contract.

Native C additions: aixr_dlpack_import_versioned, aixr_dlpack_export_versioned,
aixr_dlpack_tensor_is_borrowed, AIXR_DL_COPY_REQUIRED. Existing C symbols and
layout/version preserved. Test command: set DLPACK_INCLUDE to pinned official
DLPack 1.4 header include parent, and run
crates/aixr-dlpack/tests/run_c_harness.sh debug or release. Reference header
pin 6eca9e643fcf7e870b7a1c99ee7fb166c5c2c459, READ_ONLY/IS_COPIED and managed
deleter contract. The actual C harness compiles against official ABI header,
asserts producer pointer identity, independent signed-stride read, copy flag
and mutated-copy isolation, callback once through alias chain and exact
I64 above 2^53. Native Rust tests additionally check all six dtypes, NaN
payload bits, signed zeros, zero/broadcast/scalar offsets, unsupported modes,
true cross-thread owner release and reentrant producer callback.

Scope: CPU read-only foreign interop and explicit ownership negotiation. No
arbitrary writable zero-copy alias to native Tensor, no automatic GPU pointer
interop, no legacy no-copy (legacy lacks a read-only flag), no claimed native
F16/BF16 or other unsupported storage widths (DL05 open), no Python runtime.
