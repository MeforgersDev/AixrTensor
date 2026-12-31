# Device-resident indexing and memory copies

These operations consume immutable contiguous Vulkan F32 buffers and
immutable resident integer indices. They never copy a tensor or index
array to the host to implement the numerical operation. Outputs are new
resident buffers rather than in-place mutations or host materializations.

## Shape contract

`AxisShape { outer, axis, inner }` explicitly flattens a contiguous
logical shape into a prefix product, selected axis extent and suffix
product. For example [B,H,T,D] along T maps to [B*H,T,D]. The caller must
establish equality of actual orthogonal logical dimensions before
flattening; the raw buffer backend knows only the explicit extents and
element counts, not the original multidimensional shapes. The native
executor validates all extents, u32 index products, buffer byte ranges,
exact buffer lengths, native context identity and dispatch limits.

`upload_indices(&[usize])` checks exact conversion to u32 and uploads
one word per index. The immutable `GpuIndices` can be cloned/reused
across session clones but not across independent logical devices. Index
values are unsigned (no implicit negative indexing or float conversion).

- `gather_buffers(input,indices,source,index_axis)`: indices and output
  shape [outer,index_axis,inner], input shape [outer,axis,inner].
- `index_select_buffers(input,indices,source)`: one shared rank-one
  list selecting complete slices along the axis. Output shape
  [outer,indices.len(),inner], including duplicate indices.
- `scatter_add_buffers(base,indices,updates,destination,index_axis)`:
  indices and updates [outer,index_axis,inner], output retains base
  shape [outer,axis,inner].
- `concat_axis_buffers(left,right,left_shape,right_axis)`: two inputs
  share outer/inner; output axis extent is left_axis + right_axis.
- `slice_axis_buffer(input,source,start,end,step)`: bounded half-open
  axis slice with positive step, producing a contiguous result.
- `transpose_matrix_buffer(input,rows,cols)`: physically materialized
  row-major [cols,rows] output, no arbitrary stride/view support.

No arbitrary rank strides, negative indexing or broadcast is implied by
these raw APIs. Empty outputs do not dispatch the copy/product shader.
Index bounds are still validated on nonempty index lists even if no
output element would be accessed (e.g. index_select with outer=0).
Empty update lists leave scatter base bits unchanged.

## Native kernels and validation

A dedicated one-workgroup, 64-lane check scans the device index words
against the operation's axis extent, reduces one scalar F32 error flag
and reads back just four bytes. Invalid indices return
`Error::IndexOutOfBounds { extent }` before any indexed data access.
The indexed copy also guards every selected index. No unvalidated
index or out-of-range shader access is used as a sentinel.

One 64-lane copy kernel implements gather, index_select, two-input concat,
positive-step slice and rank-2 transpose, storing raw uint bits so
signed zeros, subnormals and NaN payloads survive copies exactly.
Scatter-add uses a native 64-lane workgroup with **one writer per output
element**, scanning the corresponding update-axis lane in increasing
order. F32 additions occur sequentially in the same per-destination
order as a row-major CPU scatter-add. No atomics (including unsupported
float atomics), races, relayout host code or global intermediate
allocation are involved. Untouched destination elements retain their
raw bits. Touched floating-point arithmetic uses native F32 semantics;
strict cross-driver denormal/special-value preservation is not implied.

This deterministic scatter algorithm trades work for order: worst-case
O(outer × axis × inner × index_axis). It is a correctness-first baseline
and does not claim sorted-index or hardware-accelerated atomic performance.
Copy kernels are one-dimensional dispatches bounded by the device's
maxComputeWorkGroupCount[0]; oversized requests explicitly fail.

Each nonempty index validation contributes one compute dispatch, 16
parameter bytes and four validation download bytes. Gather/index_select
then contribute one copy dispatch and 32 parameter bytes when output
is nonempty. Scatter contributes a compute dispatch and 16 parameter
bytes if the destination is nonempty. Concat/slice/transpose copy
kernels each use 32 parameter bytes and no intermediate download.
Index uploads count in tensor_upload_bytes; the flags are included in
download_bytes and validation_download_bytes. The same index allocation
can be reused without reupload, though each operation revalidates its
own extent.

## Reference implementation inspection

Reference inspected, not copied: llama.cpp/ggml at commit
[7b4e98e2c4df963fdcaed2dacd6cbd200a3d1ed1](https://github.com/ggml-org/llama.cpp/tree/7b4e98e2c4df963fdcaed2dacd6cbd200a3d1ed1),
MIT license, copyright 2023–2026 ggml authors. Relevant native GLSL:
[`get_rows.comp`](https://github.com/ggml-org/llama.cpp/blob/7b4e98e2c4df963fdcaed2dacd6cbd200a3d1ed1/ggml/src/ggml-vulkan/vulkan-shaders/get_rows.comp)
(`main`: index-driven rows and optional vec4 copies),
[`get_rows_back.comp`](https://github.com/ggml-org/llama.cpp/blob/7b4e98e2c4df963fdcaed2dacd6cbd200a3d1ed1/ggml/src/ggml-vulkan/vulkan-shaders/get_rows_back.comp)
(`main`: per-destination row/column scan of indices and sequential
add from zero),
[`concat.comp`](https://github.com/ggml-org/llama.cpp/blob/7b4e98e2c4df963fdcaed2dacd6cbd200a3d1ed1/ggml/src/ggml-vulkan/vulkan-shaders/concat.comp)
(`main`: coordinate-driven selection of input and stride offsets), and
[`copy_transpose.comp`](https://github.com/ggml-org/llama.cpp/blob/7b4e98e2c4df963fdcaed2dacd6cbd200a3d1ed1/ggml/src/ggml-vulkan/vulkan-shaders/copy_transpose.comp)
(`iter`, `main`: 32×32 shared tile with padded stride, vector of
workgroup coordinates and barriers).

Both systems execute copies and duplicate row accumulation on device.
AixrTensor's independent baseline differs in per-element gather/scatter
with flattened axis contract, explicit GPU bounds validation, base-copy
scatter-add (not row-gradient accumulation from zero), raw bit copy,
and simple untiled transpose. ggml provides broader stride/type/vector
specialization in those kernels. No ggml code is copied or linked; these
observations are not performance or feature-parity claims.

## Verification

`cargo test --test vulkan_indexing -- --ignored --test-threads=1 --nocapture`
requires a native ICD. Tests compare actual readbacks with independent
coordinate loops and aixr-core gather/scatter/transpose, include odd
shapes, repeated indices and nonassociative duplicate additions,
raw-bit copy/untouched NaN and signed zero, shape/context/bounds errors,
empty axes, and a fully resident gather/scatter/transpose chain with
measured scalar validation transfer accounting. Software Vulkan
correctness does not qualify a physical GPU.
