# Native Vulkan pairwise extrema, masks, SiLU and clamp

The new operations use the existing contiguous equal-length F32 Vulkan
SSBO executor. No host fallback, broadcasting, arbitrary strides or
dtype promotion is introduced. The native output remains an immutable
resident F32 buffer, including numeric comparison masks (F32 0 or 1).

Existing public ABI enum discriminants are unchanged. Binary additions:
`Maximum=4`, `Minimum=5`, `Equal=6`, `Greater=7`. Unary addition:
`Silu=8`. Clamp uses the explicit method
`clamp_buffer(input, lo:f64, hi:f64)` or host convenience
`clamp(&[f32],lo,hi)`; its internal shader operation tag is 9,
with the two F32 bound bit patterns in the remaining parameter words.
The F64 bounds are checked for NaN and reversed interval **before**
casting to F32, matching aixr-core's bounds validation order.
Infinity endpoints are allowed, as are equal and signed-zero endpoints.
Even empty inputs and bounds that collapse to equal F32 values undergo
the original F64 comparison. The explicit host wrapper validates before
uploading values.

## Numerical contract

The core extrema operations are NaN-contagious and define a consistent
signed-zero order. Maximum/minimum choose +0/-0 for mixed zeros;
both NaN inputs or either NaN yields canonical quiet NaN. Equal and
greater are ordered comparisons: either NaN produces F32 zero;
+0 and -0 compare equal, neither is greater than the other.
Finite values, infinities, and subnormals are compared by monotonic raw
IEEE encodings, not GPU float comparisons that may flush denormals.
Copies through extrema/clamp preserve the selected input bit pattern.
Clamp implements min(max(x,lo),hi) using the same rules.

SiLU follows aixr-core's stable x * sigmoid(x) definition with nonfinite
special cases. Negative infinity produces -0, positive infinity produces
positive infinity, NaN remains NaN (canonical quiet NaN), and signed
zeros retain their signs. For magnitudes below twice the smallest
normal F32, sigmoid rounds to exactly 0.5 in F32; a raw significand
shift with round-to-nearest-even computes that product without optional
denormal flushing. Other finite SiLU uses native F32 stable sigmoid
and multiplication (no exact transcendental performance/accuracy
promise across drivers). Underflow outside the special tiny-input
branch may vary with Vulkan float controls. ReLU now also applies the
core's bitwise NaN/zero extrema rule: NaN propagates canonically,
-0 gets normalized to +0, positive subnormal input is preserved.

Numeric IDs 0–3 binary arithmetic and 0–7 unary operations retain
their existing contracts and parameter shape; ReLU special-value
behavior is aligned with the CPU core as described above. No
changes to unrelated Vulkan shader ABI or dependencies are needed.

## Verification and scope

`cargo test --test vulkan_elementwise -- --ignored --test-threads=1 --nocapture`
requires a selected real Vulkan ICD. Tests compare complete edge-value
cross products (including NaN encodings, signed zeros, infinities and
subnormals) against actual aixr-core F32 operations, compare SiLU
ordinary finite values with tolerance and tiny/nonfinite values by
bit/category, test F64 bounds conversion/infinity/reversed/NaN cases,
and verify a fully resident extrema→clamp→comparison→SiLU chain
without intermediate host transfers. This is native software Vulkan
correctness evidence, not physical GPU qualification or a performance
benchmark.
