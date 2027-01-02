# aixr-dlpack

Native CPU DLPack import/export for 17 scalar encodings: signed and unsigned
8/16/32/64-bit integers, BOOL8, F16/BF16/F32/F64, complex F16 and BF16 pairs,
complex64 and complex128. Independent copies are the default. Versioned
read-only foreign storage can be retained explicitly under the producer
lifetime/immutability contract. Immutable owned native tensors never export
writable aliases of their backing storage.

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
can own any of the supported scalar dtypes. Integer/BOOL C reader functions require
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
  `kDLFloat` 16/32/64 bits, `kDLBfloat` 16 bits, `kDLInt`/`kDLUInt`
  8/16/32/64 bits, `kDLComplex` 32/64/128 bits, `kDLBcomplex` 32 bits
  and `kDLBool` 8 bits (canonical bytes 0/1) with one lane are supported.
  Compact floats and complex pairs retain exact raw payload bits. Arithmetic
  applies the specified native accumulation/overflow policy; unsupported
  quantized/subbyte/vector-lane/FP8 formats are rejected, as are all GPU,
  pinned/managed and non-CPU devices.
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
- For known allocation bounds without raw pointer trust, construct
  `CpuBackedView` from an actual Rust slice (including a live read-only file
  mapping). Its signed-stride offsets and exact scalar-byte ranges are checked
  against the real slice length. A versioned copy/allocator-produced managed
  object can also be imported through `aixr_dlpack_import_self_allocated`:
  no caller extent is needed, unknown descriptors are rejected without
  dereferencing them, and changed data/metadata pointers, dtype, device or
  metadata rank beyond the actual allocation are rejected before data reads.
  For owned registered objects, even the ordinary caller-extent route refuses
  an extent larger than the known allocation. Under the unique-token contract,
  a rejected owned descriptor still reclaims the original producer manager.
- Copy exports own an independent **writable** buffer, allocated in 256-byte-aligned
  blocks, plus owned shape/stride metadata. The nonempty address alignment is
  checked. Versioned exports use version 1.4 and IS_COPIED, byte_offset zero,
  compact explicit strides. The separate fresh allocation API produces
  zero-initialized writable storage with flags zero (not a copy). Legacy
  DLPack has no copy flag but also receives a copy. The original native tensor can be dropped or changed independently.
  Dropping a Rust export RAII wrapper calls its deleter; `into_raw` hands off
  ownership so the consumer must call the standard deleter exactly once.
- Release helpers clear the caller's managed slot before invoking its deleter;
  repeating release on that same cleared slot is safe. Calling a raw deleter
  twice via duplicate dangling pointer values is a violation of DLPack's
  ownership contract, not a supported operation.
- Default Rust import/export limits: rank <= native core MAX_RANK, 16,777,216
  logical elements, 128 MiB logical bytes, 1 GiB touched span. C handle
  registry adds a 4096-live-handle and 512 MiB cumulative logical quota.
  Additionally the versioned producer registry retains at most 4096
  live managed allocations and 512 MiB charged aligned payload + metadata.
  These quotas are not actual process RSS, allocator overhead, or total
  temporary-memory guarantees. The foreign allocation may already exist
  independently of this library.
- The crate has no Python capsule, official DLPack fast **Python** C exchange
  table, GPU buffer or stream synchronization, mutable owned-native aliases,
  training pointer sharing, or application-wide allocation validation claims.
  The native-only exchange discovery table is a separate ABI, not a
  `DLPackExchangeAPI` object. It exposes the official
  `DLPackManagedTensorAllocator` signature, versioned lifetime/copy/known
  extent functions, explicit CPU identity and capability lookup. A CPU
  current-work-stream query returns NULL. No Python runtime is required. The C error boundary catches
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

## Native typed computation and discovery

`NativeTensor::integer_binary`, `integer_reduce` and `integer_matmul`
perform actual typed Rust integer operations (same dtype, explicit checked,
wrapping or saturating policy). U64 multiplication above i128::MAX preserves
the exact low word for wrapping and correctly rejects/saturates otherwise.
Matrix work and allocation are separately bounded. Compact F16/BF16 matmul
uses native 16-bit storage and ordered F32 accumulation directly; complex
arithmetic supports equal-shape/scalar operations, with compact-pair
arithmetic decoding to F32 and rounding the result components explicitly.
All these execution paths are also available through the native C ABI.

`aixr_dlpack_native_exchange(1, 0, sizeof(table), required_caps)` returns
an immutable process/library-lifetime function table or NULL on incompatible
major/minimum minor, structure size or capability request. The native ABI
does not claim official Python-specific function-table support.

The C harness compiles against the actual upstream header, asserts sizeof,
alignment and every relevant field offset against Rust's repr(C) report, and
constructs real foreign-owned managed tensors with producer callbacks. It tests
negative strides, independent writable export storage, source lifetime,
failed-import cleanup and unknown-major stable-prefix-only producers. The
Rust suite additionally tests native bits, zero strides, bounds, empty/scalar,
and version-specific null-stride semantics. The typed Rust and C fixtures
exercise exact I64 extrema and values beyond 2^53, I32 extrema, U8 broadcast,
canonical BOOL8 bytes, invalid-byte cleanup and copy independence.


On Windows (native MSVC Rust DLL and clang MSVC-target C caller), set
`DLPACK_INCLUDE` to the exact same official include directory and run
`./crates/aixr-dlpack/tests/run_c_harness.ps1 release`. Linux sanitizer
verification uses `tests/run_sanitizers.sh`: Rust ASan tests and a separately
instrumented C ASan/UBSan consumer. Set `AIXR_SANITIZER_DETECT_LEAKS=0`
only if LeakSanitizer cannot run in the environment, and report that gate
separately rather than claiming leak sanitization.

## Optional CUDA device interchange

The `cuda` Cargo feature adds bounded scalar F32 CUDA device interchange
through the native `aixr-cuda` Driver API backend. GPU device pointers
are never dereferenced as host addresses. The default CPU APIs and their
managed ABI are unchanged.

* `plan_cuda_f32_descriptor` validates host-readable metadata only:
  CUDA device ordinal (kDLCUDA = 2), scalar F32, bounded shape/extent,
  compact row-major strides (singleton axes exempt), aligned byte offsets
  and numeric address overflow. It does not prove device ownership.
* `with_cuda_f32_descriptor` borrows the actual owning CUDA buffer on
  the producer thread, checks context identity and exact logical shape,
  synchronizes the producer context, and lends versioned READ_ONLY
  descriptor metadata to a synchronous callback. A final synchronization
  is attempted after callback return or unwind. There is no payload copy,
  no transferred managed token, and no cross-thread deleter. The native
  CUDA context and buffer are intentionally thread-affine; foreign
  consumers must not retain, free, write, or asynchronously access that
  loan after return. This is not a general managed GPU export.
* `import_versioned_cuda_copy` consumes a live foreign versioned CUDA
  token with same-thread producer callback and caller-provided truthful
  backing extent/completion. The selected CUDA context checks actual
  pointer context and allocated range through driver queries, then makes
  a synchronized device-to-device copy. The original producer's deleter
  runs on every acquired-token outcome. This is a real device copy, not
  zero-copy import or hidden host staging. A different context is rejected;
  empty tensors perform no payload read. Source lifetime/stream completion
  remain the unsafe caller's responsibility.

Supported GPU scope is contiguous F32 only; generic Vulkan raw pointers,
CUDA external contexts and arbitrary striding are not claimed. CPU metadata
fixtures test range, device, stride, dtype and empty/scalar validation without
hardware. The ignored `cuda_scoped_loan_and_same_context_d2d_copy` fixture
requires a physical NVIDIA CUDA device to validate actual driver exchange:

```sh
cargo test --locked -p aixr-dlpack --features cuda --test cuda_descriptor
cargo test --locked -p aixr-dlpack --features cuda --test cuda_descriptor -- --ignored
```
