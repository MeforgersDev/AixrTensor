# Aixr integer

Native typed immutable integer and Boolean tensor storage: I32Tensor,
I64Tensor, U8Tensor, BoolTensor (aliases of a sealed generic TypedTensor).
Separate from the floating-point core Tensor; no implicit casts and no
pretending these tensors are supported by existing F32/F64 graph operators.
Reuses core's validated Layout for rank, shape, stride, storage-bound and
overflow checks. Shared immutable Arc storage, logical view reads, permute,
positive-step slice, broadcast, and reshape (shares contiguous storage,
materializes noncontiguous views). Boolean storage uses Rust bool elements,
not a compressed bitset.

## Numerical contracts
- Add/sub/mul/div/rem/min/max and unary negate/absolute for integers.
  Every arithmetic operation explicitly selects Checked (range error),
  Saturating (clamp), or Wrapping (modular two's-complement/native width).
  Exact i128 intermediates suffice for a single operation on all supported
  input types, including i64 multiplication. Division truncates toward zero;
  remainder follows dividend sign. Division/remainder by zero always errors.
  MIN/-1 division follows policy; mathematical remainder MIN%-1 is zero
  in every policy (distinct from Rust checked_rem's machine-overflow case).
- Same-dtype trailing broadcast only (singleton-to-zero axis permitted).
  Comparisons return true bool, not a numeric stand-in. Logical and/or/xor/not
  and all/any operate only on Boolean tensors.
- Reduce all axes or one explicit axis (axis removed). Sum/product use the
  chosen policy per logical accumulation step, not a single final cast.
  Empty sum/product identities 0/1; empty min/max fails if output lanes exist.
  Boolean all/any empty identities true/false.
- Gather/scatter require same-rank I64 indices with equal non-axis dimensions,
  reject negatives and out-of-bounds; output gather shape is index shape.
  Immutable scatter set uses last logical source for duplicate destinations;
  scatter-add applies arithmetic overflow policy per update in row-major
  source order. Failure never mutates the original tensor.
- Explicit integral cast uses overflow policy. Truthiness maps nonzero to
  true; bool-to-int exact 0/1. Exact float conversion rejects nonrepresentable
  integers in F32/F64, and rejects nonfinite/fractional/out-of-range float
  inputs. E.g. i64::MAX cannot round-trip via F64; ±0 become integer zero.
- No implicit dtype promotion, signed index wraparound, in-place aliasing,
  SIMD, GPU, Python, dynamic dispatch into existing float graph, or speed
  claim. Arc allocation follows standard allocator OOM behavior.

## Verification
`cargo test --offline`, release: 11 tests each. Clippy all targets with
-D warnings passes. 9,000 deterministic random pairs in three dtypes compared
to independent native Rust checked/saturating/wrapping arithmetic intrinsics.
Tests include integer extrema, div/rem zero and overflow cases, narrowing and
float conversion boundaries, noncontiguous/broadcast/scalar/empty views,
duplicate scatter order, Boolean operators and reduction identities, shape,
index and overflow validation; 90 random strided matrix shapes tested against independent host gather, scatter, and reduction loops. No production operators used to generate the
independent scalar oracle.

## External reference inspection
Candle commit
[e3e84bdddd7166561f862054a54a82fa49bde1b8](https://github.com/huggingface/candle/tree/e3e84bdddd7166561f862054a54a82fa49bde1b8),
MIT OR Apache-2.0 (upstream LICENSE-MIT, LICENSE-APACHE).
Inspected `candle-core/src/op.rs` (`bin_op!`, Add/Sub/Mul/Div/Minimum/Maximum,
native U8/I32/I64 scalar methods), `candle-core/src/cpu_backend/mod.rs`
(`binary_impl`, `gather`, `scatter_set`, `scatter_add_set`), and
`candle-core/src/tensor.rs` public gather/scatter_add and broadcast methods.
Candle uses direct native scalar arithmetic for integer binary ops, rather
than our explicit policy with widened intermediates; comparison restricted to
in-range cases, not a claim of matching overflow behavior. Our layout-aware
indexing and policy implementations written independently; no vendor source
copied into this crate.

Optional standalone `reference/candle_compare.rs` can be used as main.rs in
a separate Cargo package with path dependencies on this crate and the pinned
candle-core source. The production manifest has no Candle dependency.

### Executed same-input comparison
Using a separate package in `wave6/compare-integer-candle` with the pinned
Candle path dependency, the exact source in `reference/candle_compare.rs`
was executed in release mode. **9 operation cases, 243 integer/Boolean-result
values, exact equality in every case**. Cases: I64 broadcast add/sub/mul/div,
greater-than mask, gather and duplicate scatter-add; I32 and U8 multiply.
Bool comparison output was explicitly converted to U8 for comparison only.
No arithmetic overflow cases were sent to Candle; independent Rust host
oracle covers the overflow contracts instead. No performance claim.

Reproduction: create standalone Cargo project, copy reference source to
`src/main.rs`, set path dependencies `aixr-integer` and `candle-core` to
their respective checkouts, then run `cargo run --offline --release` with
dependencies cached (otherwise omit --offline).

Native batch/vector integer matmul, multi-axis reductions and typed joins:
see [ND.md](ND.md).

Native coordinate index_select/gather_axis/gather_nd/scatter_nd:
see [INDEXING.md](INDEXING.md).
