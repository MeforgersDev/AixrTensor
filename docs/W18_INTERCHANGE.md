# W18: native scalar interchange, proven CPU backing and exchange discovery

## Scope and compared source

The managed descriptor and official allocator callback ABI use DLPack v1.4
commit `6eca9e643fcf7e870b7a1c99ee7fb166c5c2c459` (Apache-2.0).
The actual official header used by the C11 callers has SHA-256
`61d04d0898d4eda1b7fca6a63d8076892c24d04d2dd44aca16452b13acef0ef2`.
The source-level comparator is PyTorch ATen `aten/src/ATen/DLConvertor.cpp`
at `ba56102387ef21a3b04b357e5b183d48f0afefc7` (BSD-style license),
particularly `toScalarType`, `toDLPack`, and `fromDLPack`.
See [pinned source and licensing](../crates/aixr-dlpack/REFERENCE_DLPACK.md)
for exact source hashes, line ranges and differences. ATen is a source
reference, not an execution wrapper or a measured ATen runtime benchmark.

DLPack v1.4 supports complex F16 (code 5, bits 32) and paired BF16
(code 18, bits 32); the latter is distinct from ordinary complex and is
not silently interpreted as F16. Subbyte, FP8/FP6/FP4, quantized, opaque,
vector-lane and non-CPU device encodings remain explicit rejections.

## Native implementation

| Area | Implementation and real behavior |
| --- | --- |
| Exact integer widths | `aixr-integer/src/tensor.rs`, `math.rs`: sealed I8/I16/I32/I64 and U8/U16/U32/U64 storage, real exact integer arithmetic, policy-controlled ordered reductions and matmul. U64 multiplication that overflows i128 has an explicit modular low-word/overflow/saturating decision; it never traps in debug or silently overflows an intermediate. |
| Packed compact floats | `aixr-dlpack/src/native.rs`, `import.rs`, `export.rs`, `borrowed.rs`: actual shared `aixr-precision::CompactTensor` backing holds native u16 words (2 B/scalar), preserving every IEEE payload. Native mixed F16/BF16 matmul evaluates directly from compact words and uses ordered FP32 accumulation, no full dense operand materialization. |
| Complex | `complex.rs`: native complex F16/BF16 pair, complex64 and complex128 storage. Exact native-endian pair payloads with no extra lane or conversion. Native addition, subtraction and multiplication of matching shapes/scalars; compact components explicitly round back to storage precision. Compact conjugation flips only the imaginary sign bit. |
| Checked local computation | `ops.rs` and `c_api.rs`: real native integer/complex/compact computations via Rust and C, shape/output limits checked before computation; explicit matrix MAC cap, native results in a separate owning handle. |
| Backing extents | `backed.rs`: safe checked logical CPU descriptor over actual initialized Rust slice, including a live read-only mmap. Every addressed scalar range validated independently of foreign claims. `export.rs`: versioned owned native producer tracks actual logical extent, exact metadata addresses/maximum rank and original manager; known-only C import has no caller extent argument and rejects unregistered pointers without reading them. Changed metadata pointers, dtype, device, manager or rank fail before data reads; an overclaim by the ordinary importer also fails for tracked allocations. |
| Ownership | Fresh allocation uses zero-initialized writable aligned blocks with flags zero; independent copies use IS_COPIED; no-copy readonly foreign re-exports retain their original owner, preserve data identity and signed strides. Own versioned producer reclaim uses its original manager after a rejected modified descriptor, rather than trusting changed C fields. Numeric handle generations are not recycled; DLPack namespace bits avoid ordinary low sequence collisions. Distinct unrelated registries are not globally namespaced. |
| Quotas | At most 4096 active consumer handles/512 MiB charged backing or logical payload. Additionally, owned versioned producer map caps active managed allocations at 4096 and 512 MiB charged aligned blocks, known metadata and descriptor/manager sizes. These are retained capacity/accounting limits, not process RSS or peak transient allocator quotas. Raw foreign pointers still require unique live ownership and truthful backing provenance. |
| Native exchange | `exchange.rs`: real static versioned **native-only** discovery table, structure size/capability checks, exact official DLPack allocator callback signature, CPU NULL stream, dtype support, versioned import/export/release and known extent import. Invalid prototype only reads admitted metadata, returns -1 and invokes supplied error callback exactly once. Discovery rejects GPU/Python capability requests, wrong version or table size. It is not the official Python-specific DLPackExchangeAPI; no PyObject functions or capsule are claimed. |

The raw DLPack protocol has no byte-length or globally unique token
generation field. No implementation can verify arbitrary foreign addresses,
or accept duplicate raw pointers after release. The raw foreign import
route requires pointer validity and the actual extent from its producer.
The explicit known-only route establishes provenance for allocations from
this versioned native producer without inventing it for external pointers.

## Independent numerical / ABI conformance

Executed against Rust 1.101.0, x86_64 Linux:

- 62 passing tests across `aixr-integer` and `aixr-dlpack`, including all
  previous W17 tests. Strict Clippy (all targets, these crates) passed.
- 437,514 independent width/policy candidates (I8/I16/U16/U32/U64),
  comparing native ordered arithmetic to widened signed i128 and unsigned
  u128 reference cases, including extrema and zero divisors/remainder,
  checked rejection, wrap and saturation. Additional U64 matmul,
  reductions, strided broadcast and conversions check exact values
  beyond 2^53.
- 26,112 actual backed-slice metadata cases across all 17 encodings:
  20,309 admitted, 5,803 rejected, 69,453 independent exact native scalar
  comparisons through signed/zero strides, byte offsets and real allocation
  extents. Actual OS read-only mmap tests exercise the other sixteen
  non-Boolean encodings, with accepted views and both lower/upper boundary
  rejections. BOOL8 canonical byte behavior is separately tested.
- All 65,536 F16 and 65,536 BF16 words roundtrip without conversion or
  canonicalization. Both compact complex encodings exhaustively check every
  16-bit raw real/imaginary component (paired with complement); exact
  conjugation preserves NaN payload bits. Example actual mixed-compact
  matmul uses independent input matrices `[[1,2],[-3,4]]` and
  `[[1,2],[3,4]]` yielding exact FP32 `[[7,10],[9,10]]`. Complex
  multiplication `(2+3i)(4-5i)=23+2i` checks full32 and both compact pair
  formats in C or Rust. Compact payload is exactly 2 B/scalar or 4 B/pair,
  compared with 4 B/F32 or 8 B/full32 complex pair.
- Actual official-header Linux C consumer (GCC, release): legacy harness
  complete and W18 harness complete, 525,089 exact scalar comparisons.
  8,192 bounded, independent managed FFI descriptor cases (284 accepted,
  7,908 deliberately malformed/bounds states rejected), exactly 8,192
  producer deleters, with output unchanged on rejection. Additional
  known-producer malformed-pointer checks use real differently owned
  backing arrays and check original manager reclamation; a different
  producer remains unconsumed. ABI layout: DLTensor 48 bytes, legacy 64,
  versioned 80, relevant field offsets and alignment agree with the
  official header. Actual native allocator signature discovered through
  the table and invoked by C; version/capability failures and supported
  known producer import verified.
- Native Rust ASan instrumentation (all 62 tests) and separate Linux
  C ASan+UBSan consumers (both harnesses, identical independent corpus)
  passed. Initial LSan invocation was unavailable because the sandbox
  denies ptrace; rerun explicitly disabled LSan while keeping ASan/UBSan
  enabled. LSan qualification is NOT_RUN, not passed.
- Actual Windows CPU/C caller and sanitizer are separate gates. Native
  Windows PowerShell runner included, using installed MSVC SDK/LLVM
  clang MSVC target and the same exact header/hash. Local Linux work does
  not establish Windows execution. No actual physical GPU/device/stream
  transfer, non-CPU DLPack import, PyTorch runtime parity, Python capsule
  or full official DLPackExchangeAPI equivalence claimed.

### Acceptance scope

- **DL01** satisfied for native CPU scalar I8/I16/I32/I64,
  U8/U16/U32/U64 and BOOL8, actual native operations and exact C ABI,
  unsupported aliases explicitly rejected.
- **DL03** satisfied for supported native CPU backings: safe slice/actual
  read-only mmap and registry-proven versioned native producer extents,
  signed strides and exact byte offsets, known-only rejection of
  unverifiable backing, foreign extent remains explicit caller obligation.
- **DL05** satisfied for supported scalar formats: actual F16/BF16 words,
  complex F16/BF16 and complex64/128, broader native integers, exact bit
  payloads and dedicated computation tests. Other subbyte/vector/FP8
  formats remain unsupported rather than falsely aliased.
- **DL04/G28** partial: scoped monotonic generation, real deleter/copy
  error/alias semantics, bounded C/Rust corpus and Linux sanitizers verified.
  Full cross-registry globally disjoint namespaces and Windows C/sanitizer
  have not been established by this lane.
- **DL08** partial: actual native-only version/capability discovery and
  direct C consumer, official managed allocator signature; not the
  official exchange table with mandatory Python callbacks.
- DL07/G22 device interop remain open; no GPU or stream ownership claim.

## Reproduction

```sh
cargo fmt --all -- --check
cargo test --locked -p aixr-integer -p aixr-dlpack -- --nocapture
cargo clippy --locked -p aixr-integer -p aixr-dlpack --all-targets -- -D warnings
DLPACK_INCLUDE=/path/to/pinned/dlpack/include \
    bash crates/aixr-dlpack/tests/run_c_harness.sh release
DLPACK_INCLUDE=/path/to/pinned/dlpack/include \
    bash crates/aixr-dlpack/tests/run_sanitizers.sh
# Explicitly report LSan NOT_RUN when unavailable:
# AIXR_SANITIZER_DETECT_LEAKS=0 DLPACK_INCLUDE=... bash .../run_sanitizers.sh
```
