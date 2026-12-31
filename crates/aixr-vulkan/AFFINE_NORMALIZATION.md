# Stable native logsumexp and affine normalization

## LogSumExp

`RowReduction::LogSumExp=4` extends the existing row reduction operation
without changing Sum/Mean/Max/Min discriminants. The convenience method
`logsumexp_rows_buffer(input,rows,cols)` produces a contiguous resident
F32 vector of length rows. A row represents one flattened trailing axis
set; the caller validates logical shape and chooses whether to restore
keepdim metadata. No general axis transposition, broadcasts or strided
layout are implied.

One native 64-lane workgroup finds the row maximum using raw-bit IEEE
ordering, with contagious NaN. For finite maximum m it computes a
compensated sum of exp(x-m) using a fixed tree reduction, then m + log(sum).
Exponentiation of a huge negative difference is handled without
overflowing the subtraction. No unshifted exp(x) or intermediate
probability matrix is built. A denominator of exactly one retains the
maximum's raw bits (other than -0 + +0, which produces +0), including
singleton subnormal values. A row containing any NaN yields canonical
quiet NaN, even if it also contains +Inf. A row with +Inf and no NaN
yields +Inf, all -Inf yields -Inf, and an empty row yields -Inf. Zero
rows produce an empty output without dispatch. This matches aixr-core's
last-axis logsumexp special-value policy. Parallel F32 summation order
may differ from serial CPU F32; cross-driver denormal preservation and
bitwise transcendental equality are not claimed.

## Affine normalization

`layer_norm_rows_affine_buffer(input,rows,cols,epsilon,scale,bias)`
implements layer normalization with optional immutable resident F32
scale and bias. `rms_norm_rows_affine_buffer(input,rows,cols,epsilon,scale)`
implements RMS normalization with optional scale and no bias. The
result is contiguous F32 [rows,cols]. Scale/bias when present must
each have exactly cols elements. A caller may flatten equal contiguous
normalized trailing dimensions to cols after validating the full
logical suffix shape. No implicit broadcasting of mismatched shapes,
F64 promotion or host fallback is performed.

The previous unweighted `layer_norm_rows_buffer` and
`rms_norm_rows_buffer` APIs and four-descriptor parameter ABI are
unchanged. The common normalized-row body is shared between the
unweighted and new affine shaders: scaled magnitudes, centered
Welford/Chan merge for LayerNorm, scaled compensated squared sum for
RMSNorm, and a hypot-style combination of the variance root with
scaled sqrt(epsilon). Affine multiplication and then addition are
performed directly in the same invocation before writing output,
not in a separate intermediate tensor or on the host. Five native
storage descriptors (input, optional scale, optional bias, output,
parameter buffer) are checked against native limits. Unused bindings
alias read-only input and are not accessed. Eight u32 parameter
words are [rows,cols,rms,epsilon_bits,affine_flags,0,0,0], flag
bits 0/1 select scale/bias. Largest shared workgroup scratch remains
1280 bytes.

Epsilon must be positive normal F32, preserving the original native
normalization domain; subnormal, infinity, NaN or reversed/nonpositive
epsilon is rejected even for empty inputs. An input row containing
any NaN/Inf produces canonical NaN in all normalized outputs; affine
parameters are not applied to such a row, matching aixr-core. On a
finite row the explicit raw-bit F32 product/add helpers propagate NaN,
handle infinity×zero and opposite infinities, and preserve relevant
signed zero rules. Constant layers use the core's zero-numerator guard
if the scaled denominator underflows to zero. The new affine RMS
path preserves the input zero sign when dividing by a positive
denominator. The prior unweighted shader retains its earlier
zero-output behavior. F32 finite arithmetic uses native operations
and may differ slightly from serial CPU or direct F64 arithmetic;
subnormal preservation across devices is not claimed. Empty rows
with positive row count are invalid for normalization, while zero
rows skip dispatch; optional affine lengths and ownership are still
validated.

An ordinary nonempty LogSumExp operation dispatches once with 16
parameter bytes. Nonempty affine normalization dispatches once
with 32 parameter bytes. Existing memory budgets, native context
ownership and dispatch/storage limits apply. There are no implicit
intermediate downloads or tensor reuploads.

## Verification

`cargo test --test vulkan_affine -- --ignored --test-threads=1 --nocapture`
requires a real selected Vulkan ICD. Tests compare LSE against
independent F64 max-shift and actual aixr-core reductions across
row widths, extreme finite/nonfinite logits and zero/empty cases.
Affine normalization is compared against independent two-pass F64
normalization and actual core F32 for all optional scale/bias
combinations, nonfinite input/affine values, signed zeros and
large constant inputs. A resident affine→LSE chain demonstrates
two dispatches, 48 parameter bytes and no intermediate tensor
readback. Existing row reduction and native integration regressions
also run. Software Vulkan evidence does not qualify a physical
GPU or constitute a performance benchmark.
