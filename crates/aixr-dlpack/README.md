# aixr-dlpack

Native CPU DLPack import/export for F32, F64, I32, I64, U8 and BOOL8 AixrTensor values. This package
implements **explicit independent copies only**. The current native core owns
immutable typed Vec storage, so it cannot safely advertise zero-copy imported
foreign allocations or mutable aliases of original native storage.

## Usage

```rust
use aixr_core::Tensor;
use aixr_dlpack::{export_versioned_copy, import_versioned_copy, ImportLimits};

let source = Tensor::from_f32(vec![1., 2., 3., 4.], &[2, 2])?;
let export = export_versioned_copy(&source, ImportLimits::default())?;
let raw = export.into_raw(); // explicit ownership handoff
// SAFETY: this is our own produced compact copy; the accessible byte extent
// covers exactly the four stored F32 values, and no other thread mutates it.
let imported = unsafe { import_versioned_copy(raw, 16, ImportLimits::default())? };
assert_eq!(imported.to_vec_f32()?, vec![1., 2., 3., 4.]);
# Ok::<(), Box<dyn std::error::Error>>(())
```

For native integer or Boolean storage use the additive typed functions:

```rust
use aixr_integer::I64Tensor;
use aixr_dlpack::{
    export_versioned_native_copy, import_versioned_native_copy, ImportLimits, NativeTensor,
};
let source = NativeTensor::from(I64Tensor::from_vec(
    vec![i64::MIN, 9_007_199_254_740_993, i64::MAX],
    &[3],
)?);
let raw = export_versioned_native_copy(&source, ImportLimits::default())?.into_raw();
// SAFETY: this compact copy has 24 available bytes and unique live ownership.
let result = unsafe { import_versioned_native_copy(raw, 24, ImportLimits::default())? };
let NativeTensor::I64(value) = result else { unreachable!() };
assert_eq!(value.to_vec()?, vec![i64::MIN, 9_007_199_254_740_993, i64::MAX]);
# Ok::<(), Box<dyn std::error::Error>>(())
```

Existing floating Rust functions remain float-only; typed descriptor planning
and typed copy methods are explicit alternatives. C import/export handles
can now own any of the six dtypes. Integer/BOOL C reader functions require
the exact dtype; no implicit float conversion or Boolean/U8 reinterpretation.

C callers use `include/aixr_dlpack.h` with the official DLPack header. Its
standalone opaque interop handle is a distinct struct type, not an
aixr-capi context/tensor handle. Import accepts a producer-managed source
slot and a **truthful available byte extent** from `DLTensor.data`; it
returns an owning interop token that can be read, released, or exported into
legacy/versioned DLPack. Output objects are unchanged after failure; do not
use a writable out slot to overwrite another still-owned token.

## Ownership contract and limits

- Once a source's managed ownership prefix can safely be acquired, the C API
  sets its source slot to NULL before later validation or copying. Every acquired
  non-NULL producer deleter runs exactly once on success or error. If the source
  cannot be acquired (null or misaligned source descriptor, invalid output slot),
  the ownership token remains with the caller. A NULL deleter is allowed by
  DLPack; no callback is attempted for it.
- A versioned tensor with an unsupported ABI major is consumed using only the
  stable version/deleter prefix. Its flags, tensor metadata and data are not
  read. Version 1.0–1.4 is accepted for this restricted subset; future minor
  versions and unsupported flags are rejected conservatively.
- Only CPU device type `kDLCPU`, device ID 0, native-endian scalar
  `kDLFloat` 32/64 bits, `kDLInt` 32/64 bits, `kDLUInt` 8 bits, and
  `kDLBool` 8 bits (canonical bytes 0/1) with one lane are supported.
  Noncanonical Boolean bytes fail before constructing Rust Boolean values.
  GPU, pinned/managed
  devices, quantized/packed types, other devices, and synchronization streams
  are not implemented or claimed.
- DLPack uses signed element strides and a byte offset. A checked i128 span
  calculation validates minimum and maximum addresses and every logical element
  is copied in row-major order. Positive, zero (broadcast), and negative
  (reverse) strides work when all touched addresses fall within the supplied
  accessible extent. Negative/out-of-bounds dimensions, strides whose reachable
  offsets overflow or escape the allocation, and invalid rank/version/dtype
  are rejected. NULL strides are accepted only for legacy or versioned
  1.0/1.1, or rank zero; the v1.2+ header requires explicit strides for rank > 0.
- Scalar rank zero and tensors containing an empty dimension are supported.
  Empty exports have NULL data and explicit strides for nonzero rank; no
  elements are read. CPU imports use unaligned native-endian scalar reads and
  do not require a producer's address to meet the 256-byte recommendation.
- Foreign metadata/data pointer validity, initialization, non-overlap of mutable
  C output slots, allocation provenance, truthful accessible extent and
  lifetime are **caller obligations**. DLPack provides no allocation byte-size
  field. Null/alignment/address arithmetic and all reachable span bounds are
  checked; this does not prove an arbitrary non-null pointer is valid or safe
  to dereference. Producer deleters must be valid non-unwinding callbacks.
- Exports own an independent **writable** buffer, allocated in 256-byte-aligned
  blocks, plus owned shape/stride metadata. The nonempty address alignment is
  checked. Versioned exports use version 1.4 and IS_COPIED, byte_offset zero,
  compact explicit strides. Legacy DLPack has no copy flag but also receives a
  copy. The original native tensor can be dropped or changed independently.
  Dropping a Rust export RAII wrapper calls its deleter; `into_raw` hands off
  ownership so the consumer must call the standard deleter exactly once.
- Release helpers clear the caller's managed slot before invoking its deleter;
  repeating release on that same cleared slot is safe. Calling a raw deleter
  twice via duplicate dangling pointer values is a violation of DLPack's
  ownership contract, not a supported operation.
- Default Rust import/export limits: rank <= native core MAX_RANK, 16,777,216
  logical elements, 128 MiB logical bytes, 1 GiB touched span. C handle
  registry adds a 4096-live-handle and 512 MiB cumulative logical quota.
  These quotas are not actual process RSS, allocator overhead, or total
  temporary-memory guarantees. The foreign allocation may already exist
  independently of this library.
- The crate has no Python capsule, stream synchronization, DLPack fast Python
  C exchange protocol, GPU buffer, zero-copy, training pointer sharing, or
  application-wide allocation validation claims. The C error boundary catches
  Rust unwinds; abort-mode builds, process OOM abort and invalid foreign memory
  accesses cannot be recovered.

## Build / native verification

```sh
cargo test -p aixr-dlpack
cargo test -p aixr-dlpack --release
cargo clippy -p aixr-dlpack --all-targets -- -D warnings

# Exact header reference for the Linux C11 harness.
git clone --depth 1 --branch v1.4 https://github.com/dmlc/dlpack.git /tmp/dlpack-reference
git -C /tmp/dlpack-reference rev-parse HEAD
# 6eca9e643fcf7e870b7a1c99ee7fb166c5c2c459
DLPACK_INCLUDE=/tmp/dlpack-reference/include crates/aixr-dlpack/tests/run_c_harness.sh debug
DLPACK_INCLUDE=/tmp/dlpack-reference/include crates/aixr-dlpack/tests/run_c_harness.sh release
```

The C harness compiles against the actual upstream header, asserts sizeof,
alignment and every relevant field offset against Rust's repr(C) report, and
constructs real foreign-owned managed tensors with producer callbacks. It tests
negative strides, independent writable export storage, source lifetime,
failed-import cleanup and unknown-major stable-prefix-only producers. The
Rust suite additionally tests native bits, zero strides, bounds, empty/scalar,
and version-specific null-stride semantics. The typed Rust and C fixtures
exercise exact I64 extrema and values beyond 2^53, I32 extrema, U8 broadcast,
canonical BOOL8 bytes, invalid-byte cleanup and copy independence.
