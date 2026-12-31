# W13 native coordinate indexing

The existing same-rank gather and scatter_add remain unchanged. This
extension adds exact N-D coordinate plans and executes native typed storage
without floating conversion.

- index_select(axis, ids) requires rank-one native I64 index tensor. Logical
  source and index strides are respected. Arbitrary-rank gather_axis(axis,
  ids) replaces the selected axis with the entire index tensor shape; an
  index scalar removes that axis. Empty index dimensions are supported.
- gather_nd(ids,batch_dims): indices have shape [...,k], with tuple length
  1 <= k <= data.rank - batch_dims. Matching batch prefix is preserved.
  Output shape = indices.shape[..last] followed by data suffix after the
  batch prefix and k coordinate axes. A tuple can select a whole suffix
  block or one scalar.
- scatter_nd_set and scatter_nd_add use the same coordinate plan; update
  shape must exactly equal coordinate gather output. No implicit update
  broadcast or reshape. Duplicate coordinates use logical tuple order
  (last source wins for set). For add, each addition applies Checked,
  Saturating or Wrapping policy immediately, even if later additions
  cancel earlier overflow. Bool supports gather/index/select and immutable
  set; Bool arithmetic add is not defined. Source and aliased views remain
  unchanged even on failure.
- All indices exact signed I64, negatives/unrepresentable/out-of-bounds
  rejected, no sentinel interpretation, no silent normalization.
  Supplied coordinates are validated even when untouched dimensions make
  output empty. Zero query count with valid tuple width is an empty gather
  or no-op scatter. Zero tuple width explicitly rejected. Shapes, rank,
  checked arithmetic and allocation lengths validated.

IndexPlan owns validated source/output shapes and one checked logical block
start per tuple (plus axis prefix repetitions). It does not densify source or
convert indices to FloatTensor. For an empty output, coordinate validation
does not allocate starts. Integer/Bool gathers read logical offsets directly;
scatter makes a new logical destination vector. Optional checked flat_indices
materializes one host usize per result element for existing float kernels.
This plan metadata is not a physical-memory budget or speed claim.

## Tests
24/24 debug/release tests pass, strict all-target Clippy passes.
Seven new tests cover exact I64 >2^53, strided indices/source/updates,
scalar and batch-prefix coordinate selection, Bool set duplicates,
checked/saturating/wrapping duplicate order, negative/tuple/batch errors,
zero shapes and invalid coordinates on empty output, same-rank regression,
and 72 random batched gather/scatter configurations against independent
host scalar loops.

## Reference source inspection (source-only)
Candle pinned commit
[e3e84bdddd7166561f862054a54a82fa49bde1b8](https://github.com/huggingface/candle/tree/e3e84bdddd7166561f862054a54a82fa49bde1b8),
MIT OR Apache-2.0. Actual checkout inspected:
candle-core/src/cpu_backend/mod.rs Gather (661), IndexSelect (719),
Scatter (796,814), dispatch functions (2952–3003).
Their IndexSelect/Scatter contiguous paths have special maximum-index
sentinel behavior; our checked coordinate paths have no such sentinel.
candle-onnx/src/eval.rs Gather (655) normalizes negative indices and
handles only some index ranks via reshape/stack; ScatterND (2423) computes
flat logical coordinates, may reshape/broadcast updates. Our native
coordinate plans support arbitrary rank and batch prefix with strict
shape equality and explicit overflow policies. No vendor code copied,
no external library dependency and no external runtime execution or
performance comparison this wave.
