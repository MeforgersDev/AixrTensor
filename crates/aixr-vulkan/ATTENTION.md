# Native Vulkan batched matmul and streaming attention

## APIs and layout

The Vulkan executor provides these contiguous, row-major F32 operations:

    batched_matmul_buffers(a, b, batches, rows, inner, cols)
    scaled_dot_product_attention_buffers(q, k, v, AttentionShape, AttentionOptions)
    upload_attention_mask(&[bool])

Batched matmul takes A[batches,rows,inner], B[batches,inner,cols] and returns
[batches,rows,cols]. Batches must be equal; contiguous equal leading
dimensions can be flattened into batches. A zero inner dimension produces
zeros via actual dispatch for nonempty outputs. Empty output shapes do not
dispatch. No arbitrary strides, implicit broadcast or batch expansion.

Attention shape fields:

- batches: flattened equal batch/head dimensions
- query_rows: Q sequence length
- key_rows: K and V sequence length
- head_width: positive Q/K feature dimension
- value_width: V feature dimension

The result is [batches,query_rows,value_width]. Every buffer has its exact
logical element count checked before allocation and dispatch; matrix products,
byte counts, descriptor limits and workgroup dimensions are checked. F32
scale defaults to 1/sqrt(head_width). Explicit scale may be zero or positive
normal finite F32; negative, nonfinite and subnormal scale are rejected.

AttentionOptions offers top-left causal alignment (key index <= query index)
and an optional immutable GpuMask. An explicit mask is uploaded as u32 words
0/1 and may be Shared [query_rows,key_rows] or PerBatch
[batches,query_rows,key_rows]. It is ANDed with causal masking. Masked keys/
values are not read. No mask is allocated for causal-only or unmasked calls.
Supplying an explicit dense mask intentionally requires its own storage;
this is distinct from creating a score tensor. A decode-offset causal rule
can be represented by a caller-supplied explicit allow-mask.

## Algorithm and actual memory behavior

Each group computes one query and one batch/head with one 64-column V tile.
For each allowed key, a 64-lane F32 dot-product tree computes the scaled
score. The online normalization tracks a running maximum and relative mass.
For a new finite score s and current max m, update:

    m' = max(m, s)
    old_mass = mass * exp(m - m')
    new_mass = exp(s - m')
    next_mass = old_mass + new_mass
    average' = (old_mass / next_mass) * average + (new_mass / next_mass) * V

The implementation retains the normalized weighted average instead of an
unnormalized numerator, and uses a scaled convex blend for finite V values
to avoid intermediate overflow. Shifts use stable exp of nonpositive
differences. The memory cost excluding input/optional mask, output and
driver overhead is constant per workgroup: two shared 64-element arrays
(512 bytes) and scalar state per lane. The host allocates a new output buffer
and a 32-byte device parameter buffer, with explicit staging transfer. No
intermediate score/probability storage buffer or host readback is allocated.
Output tiles beyond the first recompute scores, trading additional compute
for bounded scratch memory. This is a correctness-first streaming kernel,
not an implementation or performance claim for FlashAttention.

Batched matmul uses independent 8×8 shared-memory tiles, one dispatch with z
equal to batch count, and checked row-major byte/index extents.

## Nonfinite and empty behavior

- No allowed keys (including empty key sequence) gives +0. A masked key/value
  with NaN does not affect the row, because no read occurs.
- Any allowed NaN score contaminates the row; all allowed scores of -Inf give
  NaN. If there are +Inf scores, they share the weight equally; finite and
  -Inf scores have zero weight after a positive infinity.
- A V value at exactly zero weight is not read/contributed. At nonzero weight,
  NaN propagates and opposite-sign infinities give NaN. A new weight of one
  replaces the earlier average without evaluating 0×NaN.
- Nonfinite products and score classifications use raw float bits. F32 dot
  reductions can overflow on extreme finite inputs, and overflow cancellation
  is not a promised F64-equivalent operation. Extremely negative score
  differences can underflow to zero contribution. Subnormal and strict
  IEEE bitwise cross-device conformance are not claimed.
- Empty output shapes allocate only the ordinary zero-length sentinel and do
  not dispatch; zero head_width is invalid even for an empty batch.

## Verification and limits

Nine bundled shader binaries are validated with spirv-val for Vulkan 1.1
and tracked by a source/binary checksum manifest. Native Rust tests:

    cargo test --lib
    cargo test --test vulkan_attention -- --ignored --test-threads=1 --nocapture

The latter requires a selected Vulkan ICD, compares varied dimensions
against an independent dense F64 oracle, checks explicit/causal masks,
exceptional values, empty shapes and transfer counters. Set
AIXR_TEST_REQUIRE_SOFTWARE=1 for software ICD validation or
AIXR_REQUIRE_PHYSICAL_GPU=1 for an actual physical-adapter qualification.

Attention requires six storage-buffer descriptors per compute stage and
descriptor set. Unsupported limits fail before dispatch. Dispatch dimensions
are [query_rows,batches,ceil(value_width/64)] and must fit reported limits.
Neither arbitrary stride nor a general mask-broadcasting API is implemented.
The shader is synchronous per submission as in the preceding wave; no GPU
time/physical performance claim follows from host fence timing.
