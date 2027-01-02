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

## Bounded native attention backward

`VulkanBackend::attention_backward_buffers` consumes Q/K/V as resident
`GpuCompactOperand` (dense F32 or canonical F16/BF16 packed words), a
resident F32 upstream gradient, the forward `AttentionShape`, a positive
KV group count dividing query groups, the ordinary forward options and
`AttentionBackwardLimits`. Compact shape metadata uses flattened rank-two
rows, exactly as compact forward. The result holds independent resident
F32 dQ/dK/dV buffers, the exact row-summary scratch bytes and a conservative
work charge. The gradient is for scaled softmax attention on the decoded
inputs; it is not differentiation through the precision codec.

The row pass serially accumulates maximum, softmax mass and the normalized
weighted average of dP = dot(dO,V), using stable online max shifts.
Derivative passes then recompute the needed score/probability and calculate
dS = scale * P * (dP - E_P[dP]), dQ = sum(dS*K), dK = sum(dS*Q) and
dV = sum(P*dO). Every destination scalar has one shader invocation; GQA KV
gradients reduce adjacent query groups in ascending group/row order, without
atomics or write races. Excluded keys are skipped before accessing their
scores, including top-left causal and explicit shared/per-query masks.
Fully masked rows contribute no gradient. No Q×K array is allocated.
The 3 F32 row statistics occupy 12 bytes per query. This reference route
recomputes scalar dots repeatedly, so it requires an explicit work cap.

Finiteness is a strict admission contract for all dense inputs and upstream
gradient, and row stats/outputs are checked by native flag scans. Only
4-byte validation flags reach the host; no tensor payload leaves the device
inside the operation. Compact upload/packing uses the existing finite domain.
Intermediate overflow/nonfinite values reject rather than publish gradients.
Successful admitted F32 arithmetic uses a deterministic serial accumulation
order in each scalar; cross-driver bitwise equivalence and matching the
forward tree reduction's exact rounding are not asserted. No dropout, fused
training tensor-core optimization or physical-device performance claim.
The native operation requires up to eight storage descriptors and positive
head/value depths. Empty query/key sequences are handled.

The dense independent F64 derivative fixture in tests/compact_attention.rs
covers mixed/packed/dense operands, grouped heads, per-query/causal masks,
fully masked rows and empty sequence edges; the same fixture checks byte
accounting, scratch limits and no host tensor transfer. New SPIR-V modules
were generated with glslang 15.2.0 and checked with SPIRV-Tools 2025.1.
The fixture has been compiled; final device execution is separate.

## Packed ragged token-major native F32 attention

`VulkanBackend::ragged_attention_buffers` accepts contiguous resident Q
[totalQ,Hq,D], K [totalK,Hkv,D], V [totalK,Hkv,Dv], independent monotonic
query/key prefixes (including repeated offsets for empty sequences), and
explicit absolute query/key starts. Head counts require positive integral
grouping; adjacent query heads share their KV head. Output is contiguous
resident F32 [totalQ,Hq,Dv]. All positions, prefix/shape products and shader
metadata indices use admitted u32 geometry; absolute position overflow rejects.

The F32 shader binary searches the packed query prefix, isolates that
sequence's K/V range, and computes inclusive causal and/or left-right window
bounds in exact unsigned position arithmetic. With optional CSR block
metadata, rows represent query blocks concatenated across sequences and
sorted unique key-block IDs local to each sequence. The workgroup visits
only selected block intervals intersecting the window, never materializes
a dense mask or scans unselected blocks. Empty CSR rows and empty key
sequences produce zero. Each workgroup streams one query/head/value tile
with shared dot reduction and stable online weighted average. Optional
finite ALiBi slopes contribute slope*(keyPosition-queryPosition) in F32
after scaling; optional positive normal softcap applies cap*tanh(score/cap).
Absolute positional mask decisions remain integer-exact, while conversion
of ALiBi position differences to F32 is ordinary rounded arithmetic.

Host preflight budgets only structural metadata (offsets, starts, sparse
rows/IDs and slopes); no numeric score or probability calculation is on
host. The score-pair charge counts all selected CSR key rows for each query
row before window/causal filtering, conservatively bounding native work
including head/value-tile replication and finite scans. Six descriptors,
workgroup dimensions, tensor extents, metadata byte budget and work budget
are checked. The only numeric validation readback is the existing scalar
finite flag; invalid/nonfinite inputs or nonfinite arithmetic reject.
This forward route is F32, finite-input, not packed half, backward, dropout
or physically benchmarked. The independent dense F64 fixture covers
ragged independent lengths/empty sequences, GQA, windows and absolute
positions near u32 max, block skipping, ALiBi and softcap. Final device tests
remain separate; shader SPIR-V and fixture were compiled and validated.

### Ragged score policy extensions and derivatives

`RaggedAttentionOptions::alibi_distance` explicitly selects signed
slope*(keyPos-queryPos) (default) or absolute -slope*abs(keyPos-queryPos).
The signed and absolute modes coincide for causal nonnegative slopes, but
are not interchangeable for noncausal masks. Optional `key_bias` is a finite
array indexed by global packed key token, shared across query heads.
The combined scaled score, ALiBi and key bias are transformed by optional
positive softcap. Optional per-query-head `sink_logits` are finite final
logits for a virtual zero-value item. They enter softmax normalization
after the score transform; they do not add physical K/V data. All-excluded
rows still return zero. Metadata parameters are 22 u32 words (88 bytes).
Per-query CSR can be represented by query_block_size=1, with rows grouped
by sequence and sorted unique local key-block IDs.

`ragged_attention_backward_buffers` shares the forward structural admission,
including exact prefix geometry, windows and all score policies. Q/K/V and
upstream/result gradients are resident F32. A deterministic row pass stores
maximum, mass and E_p[dP] (12 bytes per Q token/head), then independent
scalar owners recompute scaled scores, derivative of softcap, probabilities
and dP. dQ/dK include the local scale/softcap gain. dV is the weighted
upstream gradient. The virtual sink contributes zero dP but participates in
the normalization mass, so real-token gradients include its effect. ALiBi,
bias, sink and cap are treated as constant metadata (no policy gradients).
No dense score/probability array, atomics, host numerical fallback or
cross-sequence access. Backward loops candidate token pairs in each
sequence and skips excluded CSR blocks by validated binary search; its work
budget deliberately charges the dense membership probes and only selected
numerical pair work. That correctness-first route may be slower than a
transpose-CSR/fused GPU derivative. Eight descriptors, exact resident
gradient lengths, explicit summary scratch cap and checked work cap are
required; finite input/output/row-summary checks read only scalar flags.

The backward fixture compares resident gradients to independent dense F64
forward finite differences with actual F32 perturbation distances. It
covers causal CSR, signed/absolute ALiBi, key bias, sink, softcap and empty
sequences. The source fixture compiles; generated SPIR-V is validated.
Native device execution remains deferred to final qualification.
