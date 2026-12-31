# AixrTensor graph runner v1

A bounded native graph format and real CPU execution through aixr-core. No Python
or external tensor runtime is required. Optional Vulkan executes a deliberately
small F32 contiguous subset with actual Vulkan buffers and dispatch. The default
build does not depend on the Vulkan crate.

## Run

From the workspace root:

~~~sh
cargo run -p aixr-graph -- devices --json
cargo run -p aixr-graph -- inspect crates/aixr-graph/fixtures/matmul_bias_relu.axt.json
cargo run -p aixr-graph -- run crates/aixr-graph/fixtures/matmul_bias_relu.axt.json --strict-device --device cpu
cargo run -p aixr-graph -- verify crates/aixr-graph/fixtures/matmul_bias_relu.axt.json --reference cpu-f64 --candidate cpu
cargo run -p aixr-graph -- bench matmul --m 64 --n 64 --k 64 --dtype f32 --warmup 3 --iterations 10
cargo run -p aixr-graph -- run crates/aixr-graph/fixtures/external_inputs.axt.json --inputs crates/aixr-graph/fixtures/external_inputs.json
~~~

Expected golden output: shape [2,2], data [1,4,0,0]. The graph reader rejects
missing inputs, duplicated identifiers, cycles, unsupported operations, stray
attributes, invalid shapes, and bounded resource violations before dispatch.
Nodes may appear out of order: the verifier uses deterministic topological order.

An external JSON input file is a mapping from declared input id to an object
containing shape, dtype, and row-major data. Inline values and an external value
for the same input are rejected. Non-finite values use explicit JSON strings
"nan", "+inf", "-inf", never null. F32 finite inputs outside F32 range are
rejected rather than silently overflowing during input construction. File
extension .safetensors selects the native dense F32/F64 SafeTensors reader.
Malformed headers, duplicate keys, invalid ranges, overlaps, gaps, and
unsupported dtypes are rejected. Output files are created exclusively;
existing files are never replaced.

## Schema v1

Graph object: version (1), inputs array, nodes array, outputs array.
Input: id, shape, dtype ("f32" or "f64"), optional inline data.
Node: id, op, inputs, optional attrs object.
Identifiers are 1–128 ASCII alphanumeric / underscore / dash / dot, beginning
with an ASCII letter or underscore. Scalar shape [] has one element; a zero
axis gives an empty tensor.

CPU operation/attribute matrix:

| Operations | Required attributes | Optional attributes |
| --- | --- | --- |
| add, sub, mul, div, matmul | none | none |
| neg, abs, exp, log, sqrt, relu, sigmoid, tanh, contiguous | none | none |
| sum, mean, max, min | axes | keepdim (default false) |
| softmax | axis | none |
| reshape, broadcast_to | shape | none |
| permute, transpose | axes | none |
| slice | axis, start, end | step (default 1) |
| cast | dtype | none |

Reduction axes must be explicit: [] is identity, all axes is [0,...,rank-1].
Empty sum is zero, empty mean NaN, empty max/min with nonempty output lanes
is rejected. Softmax along a valid axis of an empty tensor returns an empty
tensor. Reshape of a noncontiguous view requires an explicit contiguous node.
Arithmetic with mixed F32/F64 promotes to F64; F64 oracle verification observes
input precision, performs high-precision arithmetic independently of CPU kernels,
and honors explicit casts. F32 arithmetic loss can cause verification failure,
which is intentionally surfaced rather than adjusted away. Default tolerances:
F32 atol=1e-5, rtol=1e-4; F64 atol=1e-10, rtol=1e-10. Both can be overridden
explicitly together. Non-finite classifications/signs are compared.

## Optional Vulkan execution

~~~sh
cargo run -p aixr-graph --features vulkan -- devices --json
cargo run -p aixr-graph --features vulkan -- run crates/aixr-graph/fixtures/matmul_bias_relu.axt.json --device vulkan:0 --strict-device
cargo run -p aixr-graph --features vulkan -- verify crates/aixr-graph/fixtures/matmul_bias_relu.axt.json --candidate vulkan:0 --reference cpu-f64
~~~

Use the adapter index reported by devices. By default, only physical integrated
or discrete GPU adapters are allowed. For Mesa Lavapipe or another software
Vulkan adapter, append --allow-software-vulkan explicitly. A software adapter
is NOT physical GPU qualification or performance evidence. Vulkan supports
F32 contiguous values, rank-2 and equal-batch matmul, equal-shape binary ops,
matrix+bias add, unary ops, last-axis reductions and softmax, unweighted
trailing-axis normalization, and exact-batch streaming attention. Other graph
operations fail before device creation; no CPU fallback.

The run report includes actual adapter identity/type/UUID, dispatch count,
tensor/parameter upload and output download bytes, submissions, host queue
wait timing, and per-op elapsed host wall time. Host wall time is not a
hardware timestamp. The golden three-node Vulkan fixture keeps intermediate
buffers resident (56 input bytes, 16 output bytes, three compute dispatches).
Reproduction requires a working Vulkan loader/driver; run the explicitly
ignored integration test only against a configured adapter:

~~~sh
AIXR_VULKAN_TEST_DEVICE=0 AIXR_VULKAN_TEST_ALLOW_SOFTWARE=1 cargo test -p aixr-graph --features vulkan --test vulkan_cli -- --ignored --nocapture
~~~

## Bounds and report interpretation

The default library limits cap graph JSON at 4 MiB, inputs at 64 MiB, SafeTensors
header at 1 MiB, 4096 nodes, rank 8, 4,194,304 logical elements per tensor,
16,777,216 aggregate logical elements, and 1,000,000,000 estimated scalar
operations. Benchmark repeats are separately bounded, with verification before
timing. These are conservative graph resource admission limits, not exact
peak allocator accounting. The trace reports timed real operations and static
logical sizes; it does not claim measured physical GPU memory use. CPU and
Vulkan execution release values at their last graph consumer while preserving
requested outputs. Exit code 0 = successful, 2 = invalid/unsupported/runtime
error, 3 = independent verification mismatch.

## Expanded native CPU graph operators

The version-1 graph schema additionally accepts:

| Operator | Inputs | Attributes |
| --- | --- | --- |
| maximum, minimum, equal, greater | two | none; comparison returns numeric float masks |
| silu | one | none |
| clamp | one | lo, hi (number or explicit infinity) |
| log_softmax | one | axis |
| logsumexp | one | axes; optional keepdim |
| concat, stack | one or more | axis; non-concatenated dimensions/equal shapes required |
| index_select | one | axis, integer indices |
| gather | one | axis, integer indices, index_shape |
| scatter_add | base, updates | axis, integer indices (updates-shaped) |
| layer_norm | input, optional scale, optional bias | trailing_axes, epsilon |
| rms_norm | input, optional scale | trailing_axes, epsilon |
| conv2d | NCHW input, OIHW weights, optional bias | optional stride, dilation, padding, groups |
| max_pool2d | NCHW input | kernel; optional stride, dilation, padding |
| avg_pool2d | NCHW input | kernel; optional stride, dilation, padding, count_include_pad |
| attention | query, key, value | optional causal, scale, mask |

Spatial stride/dilation [height,width], padding [[top,bottom],[left,right]].
Convolution defaults stride and dilation [1,1], groups=1, zero padding.
Pooling defaults stride [2,2], dilation [1,1], zero padding; kernel required.
Attention mask is {"shape":[...],"values":[true,false,...]} in row-major order
broadcastable to batch + [query length,key length]. Causal masking is top-left
aligned; omitted scale uses 1/sqrt(query depth). All-masked output rows are
zero. Each new CPU operator has an independently structured scalar F64 oracle
and golden/shape validation tests.

The optional Vulkan subset also executes last-axis sum/mean/max/min, softmax
and log_softmax, and unweighted layer_norm/rms_norm over a trailing suffix
(flattened to rows). It rejects arbitrary reduction axes, affine GPU norm,
and unsupported operations before creating the device. Example:

~~~sh
cargo run -p aixr-graph --features vulkan -- verify crates/aixr-graph/fixtures/row_ops.axt.json --candidate vulkan:0 --allow-software-vulkan
cargo run -p aixr-graph --features vulkan -- bench matmul --m 64 --n 64 --k 64 --device vulkan:0 --allow-software-vulkan --warmup 3 --iterations 10
~~~

For Vulkan benchmarking, input tensors are uploaded once; cold dispatch and
first readback are timed separately, and both first and last output are
independently verified. The repeated measurements require zero tensor upload
and zero download bytes; backend parameter uploads remain separately accounted.
Host operator wall time includes allocation, queue submission and fence,
not GPU timestamps. A software Vulkan adapter is explicitly marked correctness
only and receives no physical GPU throughput figure.

### Native batched matmul and streaming attention

With the Vulkan feature, matmul supports contiguous F32 operands of rank 2
or higher with *identical* leading dimensions. Rank-1 vector cases and batch
broadcast remain CPU-only. Equal batch/head dimensions flatten to the native
batched shader without host reconstruction.

Attention requires contiguous F32 Q/K/V with equal leading batch/head
dimensions, positive query/key head width, matching key/value sequence
length, and nonnegative normal F32 scale or zero (omitted defaults to
1/sqrt(head width)). The GPU supports top-left causal masking and exact
shared `[query_rows,key_rows]` or exact full
`[...batch_dimensions,query_rows,key_rows]` boolean masks. Other mask
broadcasting and batch broadcasting remain CPU-only and are rejected
before device initialization. All-masked rows and empty key sequences
yield zeros. The native streaming kernel avoids allocating a dense
score/probability matrix; it recomputes scores per 64-column output tile,
and the graph preflight includes additional score work in its budget.

Explicit masks are uploaded as u32 words. The report's
`vulkan.mask_upload_bytes` is a **subset** of `tensor_upload_bytes`,
not extra traffic to be summed with it. Unmasked causal attention does
not upload a dense mask. Device buffers produced by batched matmul stay
resident for downstream attention. Software Vulkan correctness tests
do not certify physical GPU performance.

~~~sh
cargo run -p aixr-graph --features vulkan -- verify crates/aixr-graph/fixtures/batched_attention.axt.json --candidate vulkan:0 --reference cpu-f64 --allow-software-vulkan
~~~
