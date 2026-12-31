# Native typed Vulkan arithmetic and resident tensors

`GpuTypedTensor` has private resident storage and a checked contiguous shape.
Only I32, U8, Bool are accepted by `TypedHostData`; passing a typed tensor
to floating kernels is not possible. I32 uses its exact raw bits; U8 and
Bool use canonical widened u32 words (four bytes resident per item), so
`logical_bytes`, `resident_bytes`, and `allocation_bytes` differ. No
native byte-packing or shaderInt64 support is implied.

```rust
use aixr_vulkan::{
    AdapterPolicy, TypedArithmetic, TypedHostData, TypedOverflow, TypedValues, VulkanBackend,
};
let gpu = VulkanBackend::new(0, AdapterPolicy::PhysicalGpuOnly)?;
let a = gpu.upload_typed(TypedHostData::I32(&[16777217, -16777217]), &[2,1])?;
let b = gpu.upload_typed(TypedHostData::I32(&[2, 0, -2]), &[1,3])?;
let r = gpu.typed_arithmetic(TypedArithmetic::Add, TypedOverflow::Checked, &a, &b)?;
assert_eq!(r.shape(), &[2,3]);
assert_eq!(gpu.download_typed(&r)?, TypedValues::I32(vec![
    16777219,16777217,16777215,-16777215,-16777217,-16777219,
]));
# Ok::<(),aixr_vulkan::Error>(())
```

## Operation contract

- Integer binary Add/Sub/Mul/Div/Rem/Min/Max, unary Neg/Abs, checked,
  saturating and wrapping policies. Division and remainder truncate toward
  zero. Division INT_MIN/-1 is checked-overflow, saturated INT_MAX or
  wrapped INT_MIN; corresponding remainder is zero under every policy.
  U8 negate checks/ saturates to 0/ wraps modulo 256. Zero denominator
  fails under every policy; if a dispatch contains both overflow and
  zero-denominator errors, zero denominator wins deterministically.
- I32 signed and U8 unsigned Eq/Ne/Lt/Le/Gt/Ge return immutable typed Bool;
  Bool only Eq/Ne. Bool And/Or/Xor/Not operate on canonical words.
- All binary operations obey right-aligned N-D broadcast without
  repeated input payload allocation. Reshape is a checked contiguous alias;
  explicit broadcast materializes through the native shader. No general
  strided typed views, casts, matmul or gather/scatter yet.
- Shape metadata has at most 16 dimensions and uses checked uint
  address/stride products even for empty tensors. Vulkan storage-range,
  descriptor count (five), launch bounds, context ownership and real
  memory ledger are checked. Empty outputs perform no dispatch.
- Inputs/outputs are independent immutable tensor handles. Device-local
  status receives native fill then per-workgroup atomic OR on failure; only
  a 4-byte status word is downloaded for operations that can fail. No
  error exposes a partial result or triggers CPU fallback. Fence-backed
  synchronous ownership allows output/temporary leases to drop safely.

## Evidence boundaries

Actual software Vulkan tests require an ICD and explicit software policy.
Independent i128 integer arithmetic and coordinate broadcast oracles test
signed extrema, high bits beyond F32 precision, all U8 input pairs,
all overflow policies, zero-divisor rejection and exact output payloads.
GPU results are not computed by the CPU reference; it is test-only.
Native graph and CLI additionally test unsupported preflight and no
intermediate tensor downloads. Physical GPU and reference-runtime typed
performance/ABI equivalence are **NOT_RUN**.

## Deterministic native reductions

`typed_reduce` selects one or all axes; `typed_reduce_axes` accepts an
arbitrary validated axis set and optional retained singleton dimensions.
I32/U8 Sum/Product/Min/Max and Bool All/Any execute entirely on the
selected Vulkan device. Each invocation owns an output lane and visits
the selected input coordinates in increasing original row-major order,
independent of the order in which axes were requested. Checked and
saturating accumulation cannot be reassociated. Checked overflow at any
intermediate step fails even if a later term could yield an in-range
mathematical final value. Explicit `TypedReductionLimits` default to
65,536 terms per lane and 16,777,216 total terms; a long serial lane is
not silently sent to a CPU or reordered into a tree reduction.

Empty axis set is a pure immutable alias, empty selected lanes use sum/any
zero and product/all one, and min/max with a nonempty output reject an
empty lane. Empty outputs execute no shader. Duplicate/out-of-range axes
and work limits are rejected before output allocation or transfer.
The shader reuses the same explicitly checked integer helpers and native
status protocol; only checked sum/product request scalar status readback.
