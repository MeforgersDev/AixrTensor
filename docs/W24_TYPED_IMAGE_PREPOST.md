# Image preprocessing and typed model ports (R22-DEP03)

Comparative source: OpenVINO's PrePostProcessor at pinned
[84287e3261e297c55e762254f625b16387c482fc](https://github.com/openvinotoolkit/openvino/tree/84287e3261e297c55e762254f625b16387c482fc/src/core/src/preprocess)
(Apache-2.0). It integrates explicit tensor/model layouts, input transformation
and output transformation into a model graph. AixrTensor independently
constructs an ordinary validated typed DAG; this is not vendor code or
OpenVINO-wide parity.

`aixr_pipeline_runtime::prepost::wrap_model` accepts a named nonconstant F32
model port, source dimensions, destination dimensions, raw U8 byte port,
source format, explicit physical row strides, output NCHW/NHWC semantic
layout and RGB per-channel mean/scale. It accepts RGB and BGR packed bytes
with padding, or separate Y / interleaved UV payload regions in NV12 with
odd widths/heights/strides, using ceil chroma dimensions. Nearest resize
uses asymmetric floor coordinates. NV12 conversion uses limited-range
BT.601 float coefficients, clipping to [0,255], then all layouts use
(pixel - mean) / scale. The graph includes raw byte index-select, exact
U8 to F32 conversion, arithmetic, finite one-hot row assembly, reshape and optional permutation;
these are normal typed graph nodes, not an opaque host-only callback.
Existing model nodes execute with their original IDs and the preprocessed
port references are rewritten. Explicit selected output affine transform
publishes a named new F32 output without changing the model's original
output arithmetic.

The compiler checks port shape/dtype, name collision, finite normalization
parameters, zero scales, padded extent overflow, raw and index budgets,
then validates the complete DAG and its work/shape limits. The external
raw shape must match the full physical extent including row padding.
Bilinear/cubic resize, decoded JPEG/PNG, limited-range variants other than
BT.601, arbitrary input layout and generalized output processing remain
future work. No claim of hardware-specific performance.

Focused native verification:
- 54 CPU model executions: all RGB/BGR/NV12 and both layouts, 3 source
  geometries and 3 destination geometries (including odd dimensions, odd
  strides, upscale/downscale and singleton). 1,458 independent F64 scalars.
  Maximum absolute error 1.0899135034492247e-6.
- Six actual software Vulkan graphs (Mesa llvmpipe), no CPU fallback; 702
  native submissions, 216 independent F64 expected scalars and 216 CPU
  comparisons with the same maximum absolute error. Both layouts, all
  three color formats and genuine model/post operations.
- Checked negative contract cases: wrong raw shape, ID collisions,
  zero scale, insufficient RGB/NV12 stride, wrong model shape, budget.
- Scoped `cargo test -p aixr-pipeline-runtime --features vulkan --test prepost`
  (two CPU tests), then explicitly selected ignored software GPU test
  both passed. Physical GPU and external OpenVINO execution NOT_RUN.
