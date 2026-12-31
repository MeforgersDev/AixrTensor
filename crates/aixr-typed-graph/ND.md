# W12 typed n-D graph extension

Additive version-1 operation variants. Existing typed graph input/output
schema, TypedSession and C ABI signatures remain unchanged. Native dispatch
uses Aixr core and the new aixr-integer n-D module, no integral-to-float
coercion or execution fallback.

| Operation kind | Parameters | Dtypes |
|---|---|---|
| integer_matmul | overflow | I32/I64/U8, same dtype |
| float_matmul (expanded) | none | F32/F64, same dtype; vector/batch supported |
| integer_reduce_axes | op, axes, keepdim, overflow | integers |
| float_reduce_axes | op, axes, keepdim | floats |
| bool_reduce_axes | op, axes, keepdim | Bool |
| concat | axis | all, nonempty variadic inputs same dtype |
| stack | axis | all, nonempty variadic inputs same dtype |
| slice | axis,start,end,step | all, positive step |
| compare (expanded) | eq/ne for Bool | same dtype Bool broadcast |

Matmul: rank>=1, trailing batch broadcast, rank-one dot/matrix-vector
squeeze, checked output shape and contraction dimension. Integer arithmetic
policy applies to every product and every ascending-K addition separately;
checked overflow errors even if a later term would cancel it. Saturation
is per step; wrapping is native width. No widened final accumulator.
Selected axes: duplicate or out-of-range axes rejected, empty axes identity,
keepdim retains reduced axes as size 1. Reduced lanes in logical row-major
order; zero-length extrema error if output lane exists; sum/product/all/any
identities inherited. Existing single-axis/all-axis variants unchanged.

Concat checks non-axis dimensions and summed extent; stack inserts new axis
and requires identical shapes. View logical order honored, empty outputs
skip numeric reads. Slice uses half-open bounds, positive step; actual core
or typed layout handles checked strides. Boolean comparison Eq/Ne is native
logical XOR/not, no conversion to numeric tensor.

No GPU, quantized matmul, Bool arithmetic matmul, negative slicing, fusion,
or actual allocator/RSS budget change. Existing session's logical admission
and cancellation semantics apply unchanged.

## Verification
Native integer crate 17 debug/release tests, strict Clippy. Six additional
n-D tests with 56 randomized batched matmul/axis reductions against
independent host loops; signed extrema, saturation order, wrapping,
vector/matrix forms, views, empty shapes, concat/stack and Bool reductions.
Typed graph adds six n-D tests: actual persistent session execution, 30
random integer matmul/reduction graphs against independent scalar oracle,
Float vector/batch matmul and joins, Bool stack/concat/slice/comparison,
checked overflow, invalid axes and variadic arity, zero K/empty extrema.
Run the fixture from crate directory with:
cargo run --offline -p aixr-typed-graph -- run fixtures/nd.json

Existing typed C ABI works through unchanged schema/dispatch/owned result
interfaces. Isolated copy compatibility test reads exact I64 result above
2^53 and Bool mask of a graph using new integer_matmul, stack and
integer_reduce_axes variants via existing exported C ABI calls.

## Reference source inspection
Candle pinned commit
[e3e84bdddd7166561f862054a54a82fa49bde1b8](https://github.com/huggingface/candle/tree/e3e84bdddd7166561f862054a54a82fa49bde1b8)
(MIT OR Apache-2.0). Actual checkout inspected:
candle-core/src/tensor.rs sum_keepdim (1026), matmul (1499;
requires equal rank >=2 and matching batching), stack (2676; unsqueeze
then cat), tensor_cat.rs cat (21), and
cpu_backend/mod.rs MatMul native fallback (1453–1459; gate admits
F16/F32/F64, not integer). Aixr integer matmul is an independent native
implementation with explicit overflow contract and vector/batch broadcasting.
No external execution or performance claim for this wave; source-only
comparison and independent mathematical tests.

Actual isolated existing typed-graph C ABI crate: 8/8 debug tests pass
(7 existing, 1 new n-D). Exact result 18014398509481986 and four true Bool
values read via existing output_read ABI. No C ABI header or source edits.
Actual ND CLI fixture completed five nodes, 510 declared logical bytes,
no fallback, output matrix shape [2,3,2,2] and Bool result [true,true].
