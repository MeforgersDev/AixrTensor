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
F32 contiguous values, rank-2 matmul, equal-shape binary ops, a real matrix+bias
add shader, and unary ops only. All other graphs fail before device creation;
there is no CPU fallback.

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
