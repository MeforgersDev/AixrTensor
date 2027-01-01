# Native typed Vulkan arithmetic and resident tensors

`GpuTypedTensor` has private resident storage and a checked contiguous shape.
I8/U8/Bool and I16/U16 pack four or two logical scalars into an aligned
u32 word. I32/U32/F32 bits occupy one word; I64/U64/F64 bits occupy two words
and require the selected adapter's advertised/enabled shaderInt64 feature.
Typed floating storage is used for explicit bitwise IEEE casts and layouts,
not a general typed float arithmetic backend. Logical element bytes, actual
resident rounded word bytes and driver allocation bytes are separate metrics.
No float round-trip for integer data; unsupported operations never fall back.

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
- I8/I16/I32/I64 signed plus U8/U16/U32/U64 unsigned Eq/Ne/Lt/Le/Gt/Ge return immutable typed Bool;
  Bool only Eq/Ne. Bool And/Or/Xor/Not operate on canonical packed bytes.
- All binary operations obey right-aligned N-D broadcast without
  repeated input payload allocation. Reshape is a checked contiguous alias;
  explicit broadcast materializes through the native shader. Checked permutation and positive-step slice materialize a native contiguous
  result. Explicit integer/Bool casts, ordered arithmetic, matrix contracts, and
  I64-indexed gathers are native. Deterministic integer/Bool scatter and explicit exact/round floating casts are
  now supported. General mutable strided aliases and typed float arithmetic
  remain unsupported.
- Shape metadata has at most 16 dimensions and uses checked uint
  address/stride products even for empty tensors. Vulkan storage-range,
  descriptor count (five; six for scatter), launch bounds, context ownership and real
  memory ledger are checked. Empty outputs perform no ordinary arithmetic
  dispatch; gather/scatter validate supplied indices on device even for empty
  data when the host contract requires it.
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

## Deterministic native reductions and policy-safe workgroup trees

`typed_reduce` selects one or all axes; `typed_reduce_axes` accepts an
arbitrary validated axis set and optional retained singleton dimensions.
I8/I16/I32/I64/U8/U16/U32/U64 Sum/Product/Min/Max and Bool All/Any execute entirely on the
selected Vulkan device. The ordered kernel owns an output lane and visits
the selected input coordinates in increasing original row-major order,
independent of the order in which axes were requested. Checked sum/product
and signed saturating arithmetic cannot be reassociated. Checked overflow at any
intermediate step fails even if a later term could yield an in-range
mathematical final value. Explicit `TypedReductionLimits` default to
65,536 terms per lane and 16,777,216 total terms; a long serial lane is
not silently sent to a CPU. A capability-gated 64-thread shared tree is
selected for 128+ terms per lane only for wrapping arithmetic, unsigned
saturating arithmetic and min/max/all/any (exact regrouping equivalence).
The explicit preference API selects ordered or requires parallel dispatch;
an invalid policy/adapter rejects required parallel execution.

Empty axis set is a pure immutable alias, empty selected lanes use sum/any
zero and product/all one, and min/max with a nonempty output reject an
empty lane. Empty outputs execute no shader. Duplicate/out-of-range axes
and work limits are rejected before output allocation or transfer.
The shader reuses the same explicitly checked integer helpers and native
status protocol; only checked sum/product request scalar status readback.

## W16 native typed execution extensions

- `typed_matmul` implements rank-one vector and matrix contraction, arbitrary
  right-aligned batch broadcasting and checked K-order product/add narrowing.
  Eligible integer matrices use a shared-memory 8x8 native tile with bounded
  tails; other shapes use a scalar lane kernel. I64/U64 feature-gated
  native tiled and scalar paths also support explicit <=32-bit input→64-bit
  accumulator/result via the accumulator API. `validate_typed_matmul` constrains address products,
  dispatch dimensions, per-lane and total scalar term visits before transfer.
  Not a tensor-core or physical GPU performance claim.
- `typed_cast_integer` and `typed_truthy` implement I32/U8/I64 explicit
  checked, saturating, wrapping conversions, exact Bool to integer and integer
  truthiness. U8 widening to I32 now actually unpacks on device. Integer
  narrowing uses exact status checks. W17 added native width-specific
  integer conversion and IEEE exact/round bit semantics.
- `typed_permute` and `typed_slice` check logical and physical address bounds,
  materialize only on-device and preserve identity aliases.
- `typed_gather`, `typed_gather_axis`, `typed_gather_nd` perform same-rank,
  index-axis and batched coordinate gather using I64 index storage. Negative
  and out-of-range indices are checked on device; a single 4-byte status is
  read, never an index payload. Even an empty output with nonempty axis/ND
  indices executes bounded device validation lanes to honor exact CPU behavior.
  W17 implements bounded native integer/Bool scatter. Joins are not silently emulated.
- I64 is feature-gated through the exact adapter selected while creating the
  logical device. The default 32-bit shader remains separate, requiring no
  shaderInt64 capability. I64 shader uses unsigned modular operations and
  magnitude/division checks to avoid signed overflow and preserve exact policy.
  The independent i128 oracle remains test-only. The qualification target was
  real llvmpipe software Vulkan, **not physical B580 hardware**.

## Common asynchronous Runtime
Use `Runtime::open_typed_session_with_device_budget(device, graph, limits,
config, max_resident_word_bytes)` on an explicitly registered Vulkan device.
The common bounded FIFO dispatcher schedules typed and floating jobs with the
same persistent native context pool and physical allocation ledger. The cap
conservatively sums resident tensor word payloads (not driver allocation peak,
plus separate physical and host limits); queued/reserved jobs share per-device
inflight admission. Typed device jobs add no CPU compute pool. Existing
reserve/submit/enqueue/wait/cancel/take/release calls apply; cancellation is
cooperative between completed Vulkan operations, not active command
preemption. Unsupported graph nodes (even dead ones) reject before upload.
Returned reports include actual adapter identity, context job sequence and
measured upload/download/validation/submission/dispatch counter deltas.
C ABI adds explicit typed Vulkan runtime registration/open and a result trace
query, preserving existing CPU layout and handles. Build
`aixr-runtime-capi --features vulkan`. The typed result remains readable
after runtime teardown. See `tests/run_typed_vulkan_c.sh` with the exact
software adapter UUID; no physical hardware results are implied.

## W17: packed widths, casts, descriptor and duplicate update policy

- U8/Bool/I8 use ceil(n/4)*4 bytes, I16/U16 ceil(n/2)*4, and U32 exact
  n*4. U64 uses n*8. Native lane atomics merge disjoint bit ranges only
  after a device-local zero fill/barrier. One-word-owner specialization
  packs an entire word per invocation and is selectable independently.
- Consuming arithmetic can reuse a unique owned lease only for exact
  destination shape, infallible value policy, and no retained alias or
  in-flight owner. Any retained view/clone, broadcast destination or
  checked-fallible policy selects a distinct output.
- Typed integer arithmetic, policy-aware reduction, matmul and compare cover
  the new direct native dtype paths; the six-dtype graph schema remains
  unchanged. Cross-width casts involving new widths and IEEE conversion
  use native shaderInt64; the small-width normal arithmetic module does
  not require shaderInt64. IEEE round conversion explicitly implements
  round-to-nearest-even including gradual underflow and signed zero; a
  changing-width NaN is quiet canonicalized, preserving its sign. Exact
  float/integer casts reject nonfinite, fractional, out-of-range or
  imprecisely representable values via native scalar failure flag.
- Owned checked GPU view descriptors retain the actual immutable storage
  lease, dtype and selected device/context. Affine padded/broadcast and
  one-axis blocked layouts validate the complete reachable scalar/byte
  span, including the preceding complete tile when its span may exceed
  a partial tail. Assembling a view is metadata only; materialization
  is an explicit native dispatch (complete dense alias is metadata).
- Integer/Bool scatter set and integer scatter add support same-rank
  I64 indices or batched coordinate tuples. Last logical update wins
  for set; add narrows after every encountered update, checked/saturated/
  wrapped as specified. Per-output owner scans updates in logical order,
  bounded by terms and total work admission. Exact physical index bounds
  and overflow flags are read separately from output. Packed writes only
  merge disjoint output bits; no numeric atomic reassociation.
- Software Vulkan is actually executed and validated; physical B580,
  other device providers and external typed performance equivalence
  remain separate NOT_RUN gates.
