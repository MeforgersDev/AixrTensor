# W12 native integer and Boolean n-D kernels

TypedTensor<T: Int>::matmul supports rank-one vector and rank>=2 matrices,
with trailing batch broadcast and squeezed vector axes. Each multiplication
is narrowed to the native dtype under the explicit Checked/Saturating/
Wrapping policy, followed by sequential K-ordered addition under that same
policy. No implicit float or widened accumulation. Zero contraction returns
zeros; zero output returns empty without reading operands. Logical views
materialized only when needed for nonempty multiplication.

TypedTensor<T: Element>::concat and stack accept any existing native
integer/Boolean type, same-dtype by construction. Concat validates rank and
non-axis extents, checked axis sum; stack checks identical shapes, inserts
axis including scalar stacks. Logical row-major data copied by outer/inner
blocks. Empty output avoids input data materialization. Public shape helpers
(matmul_shape, concat_shape, stack_shape, reduce_shape) are usable
for typed graph static inference and reject invalid rank/shape/overflow.

reduce_axes(axes,keepdim,reduction,policy) supports unique selected axes
in any order, original logical row-major accumulation order. Empty axes
identity; selected dimensions removed or retained as one; empty extrema
error only when an output lane exists. all_axes, any_axes provide
native Boolean identities and reductions. Existing one-axis APIs unchanged.

Debug/release 17 tests and strict all-target Clippy pass. New n-D tests:
56 random batched matmul and reduction workloads against independent host
scalar loops; I64 min/max and per-step product/add overflow policy, U8
overflow, matrix/vector squeeze, logical noncontiguous views, joins/empty
dimensions/zero K, Boolean and selected-axis reductions. No performance
claim. Pinned Candle e3e84bdddd7166561f862054a54a82fa49bde1b8 (MIT OR
Apache-2.0), source-only inspection tensor.rs stack/matmul/sum_keepdim,
tensor_cat.rs cat, cpu_backend/mod.rs MatMul dtype gate F16/F32/F64.
No vendor code copied or linked.
