# Native Vulkan direct NCHW convolution and pooling

`conv2d_buffers(input, weights, input_shape, weight_shape, bias, options,
work_limit)` consumes contiguous F32 NCHW input, OIHW weights and optional
F32 bias of length out_channels. It returns (resident F32 buffer, checked
NCHW output shape). `Conv2dOptions` is the existing aixr-core option
type: stride and dilation [height,width], padding [[top,bottom],[left,right]],
groups. The operation is deep-learning cross-correlation (not flipped
mathematical convolution). Grouped/depthwise channel mapping requires
positive input/output channel counts divisible by groups and weight
input-channel extent equal to input_channels/groups. All buffer lengths
and context identity are checked.

`pool2d_buffer(input, shape, options, kind, work_limit)` consumes contiguous
NCHW F32 storage using existing aixr-core `Pool2dOptions` and
`PoolKind::{Maximum,Average}`. It returns the checked NCHW shape and
resident F32 output. Positive per-axis kernel/stride/dilation, arbitrary
explicit asymmetric nonnegative padding, floor output extents, and
count_include_pad for average pooling are supported. No implicit auto
padding, ceil mode, returned max indices, transposed convolution,
strided views, dtype promotion, filter preprocessing, or external
backend fallback is offered.

For each axis, effective kernel is (kernel-1)*dilation+1; padded input
is input+before+after; output is zero if padded<effective, otherwise
floor((padded-effective)/stride)+1. Shape, coordinate and suffix product
calculations use checked u32 arithmetic. The largest sample coordinate
before subtracting pad is bounded by padded-1, making the shader's
unsigned coordinate calculations representable. Some extremely large
empty shapes are deliberately rejected if suffix/coordinate arithmetic
would overflow. Input/out shapes with valid zero extents are supported;
if output is empty the product dispatch is omitted.

## Bounded direct computation

The implementation is a correctness-first direct spatial kernel:
64-lane 1-D workgroups; each invocation owns a single NCHW output cell.
Convolution reads only valid source/weight pairs in increasing
input-channel/kernel-row/kernel-column order, applies F32 multiply
and addition and then optional bias. Pooling scans window positions
in row/column order. No im2col, dense intermediate, reduction workspace,
CPU arithmetic, host materialization or implicit transfer is used.

`SpatialWorkLimit::DEFAULT` caps the conservative total number of window
taps at 100,000,000. Callers can choose another explicit
`SpatialWorkLimit { max_taps }`. A fixed cap of 1,048,576 taps per output
invocation also applies. Tap count includes all potentially padded
positions, multiplied by group input channels for convolution. All
limits and buffer counts are checked before output allocation/dispatch;
empty output has zero taps. Maximum storage range, descriptor count,
memory budget and 1-D dispatch workgroup count are enforced by the
backend. These are admission policies, not predicted execution times.
No speed, memory bandwidth or physical-device performance claim follows
from successful dispatch on software Vulkan.

## Numerical and padding contract

The native kernels use raw F32 bit classification for NaN, infinity,
signed zero and inf × zero, and separate precise F32 multiply/add for
finite arithmetic. Convolution omits out-of-image positions *before*
reading input/weight, matching aixr-core even when a padded weight is
NaN or infinite. Valid NaNs and invalid nonfinite arithmetic propagate
NaN. Opposite infinities in a sum produce NaN; zero product sign is
retained. All-padded convolution windows produce +0 followed by optional
bias. Finite arithmetic underflow/rounding across drivers is not claimed
to be bitwise IEEE identical; this is the native F32 baseline.

Maximum pooling compares raw ordered bits with contagious NaN and
signed-zero ordering, initializing to -Inf; entirely padded windows
therefore produce -Inf. Average pooling accumulates valid input values
and divides by either the full kernel count (include_pad=true) or
valid sample count (false). Fully padded windows yield +0 or NaN
respectively. Neither mode performs a conceptual multiplication of
padding with nonfinite data. See the tests for bit/category checks.

Convolution uses five storage descriptors (input, weights, optional
bias alias, output, 20 u32 parameter words = 80 bytes). Pooling uses
four (input, unused alias, output, 16 u32 words = 64 bytes). Each
nonempty operation issues one compute dispatch with its parameters and
no intermediate host readback. Buffers remain subject to shared native
session memory budgets. The result shape is metadata calculated from
checked host integers, not output samples.

## Reference specifications and inspected implementations

Official ONNX operator documentation reviewed:
[Conv](https://onnx.ai/onnx/operators/onnx__Conv.html),
[MaxPool](https://onnx.ai/onnx/operators/onnx__MaxPool.html), and
[AveragePool](https://onnx.ai/onnx/operators/onnx__AveragePool.html).
The NCHW/OIHW group contract and explicit pads/stride/dilation floor
extents agree with the supported subset. The present API uses
aixr-core's exact empty-window and NaN behavior; it does not implement
the entire ONNX attribute set or claim ONNX conformance for unsupported
ceil/auto-pad/indices variants.

Reference inspected, not copied: llama.cpp/ggml at commit
[7b4e98e2c4df963fdcaed2dacd6cbd200a3d1ed1](https://github.com/ggml-org/llama.cpp/tree/7b4e98e2c4df963fdcaed2dacd6cbd200a3d1ed1),
MIT license, copyright 2023–2026 ggml authors.
[`ggml/src/ggml-vulkan/vulkan-shaders/im2col.comp`](https://github.com/ggml-org/llama.cpp/blob/7b4e98e2c4df963fdcaed2dacd6cbd200a3d1ed1/ggml/src/ggml-vulkan/vulkan-shaders/im2col.comp)
(`im2col`): constructs window storage in destination rows using
explicit stride/padding/dilation coordinates and optional device
addresses. [`pool2d.comp`](https://github.com/ggml-org/llama.cpp/blob/7b4e98e2c4df963fdcaed2dacd6cbd200a3d1ed1/ggml/src/ggml-vulkan/vulkan-shaders/pool2d.comp)
(`main`): clips spatial window ranges, supports optional subgroup
reduction, scales average by full kernel area and initializes max
to negative maximum finite. AixrTensor independently implements
direct convolution without im2col or subgroup/16-bit requirements,
and pooling with explicit dilation, count_include_pad and core
negative-infinity/NaN policy. No ggml source is copied or linked.
These differences are functional observations, not speed comparisons.

## Verification

`cargo test --test vulkan_spatial -- --ignored --test-threads=1 --nocapture`
requires a selected real Vulkan ICD. Actual results are compared against
independent signed-coordinate F64 convolution/window oracles and
aixr-core native F32 outputs. Fixtures include multi-batch grouped,
depthwise, asymmetric/strided/dilated cases, count_include_pad, nonfinite
weights omitted by padding, valid infinities, all-padded/empty outputs,
shape/context/work-limit errors, and a resident convolution→pool chain
with measured dispatch/parameter/transfer counters. The test evidence
from software Vulkan establishes correctness on that ICD, not
physical GPU qualification.
