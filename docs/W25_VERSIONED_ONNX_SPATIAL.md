# W25 bounded typed ONNX opset 18/19 and native spatial device route

This slice extends the native typed importer; no dependency on a vendor runtime
for execution. Runtime reference tests use official ONNX Runtime 1.22.0 CPU,
commit f217402897f40ebba457e2421bc0a4702771968e (MIT), via the existing independent
C runner. Operator schemas are from ONNX v1.16.2 (Apache-2.0),
[onnx/defs/tensor/defs.cc](https://github.com/onnx/onnx/blob/v1.16.2/onnx/defs/tensor/defs.cc)
and [onnx/defs/reduction/defs.cc](https://github.com/onnx/onnx/blob/v1.16.2/onnx/defs/reduction/defs.cc);
reference implementation sources include ONNX Runtime
[resize.cc](https://github.com/microsoft/onnxruntime/blob/f217402897f40ebba457e2421bc0a4702771968e/onnxruntime/core/providers/cpu/tensor/resize.cc).
No upstream production code copied.

- Typed default-domain import admits 13..19, with explicit operators and attrs.
  Split-18 requires exactly one of runtime split lengths and num_outputs.
  The latter selects ceil-size chunks with a checked last remainder; duplicate
  names and mismatches reject. Reductions Mean/Min/Max/Prod take the actual
  opset18 axes input and honor noop_with_empty_axes; exact metadata value
  cache key retained. Shape15 start/end clipping, Reshape14 allowzero are
  separately defined. New schema does not imply unrestricted opset compatibility.
- Resize18 accepts ordered subset axes, size policy stretch/not_larger/
  not_smaller, dynamic scale metadata (exact cache), finite stencils and
  normalized widened antialias linear/cubic filters when downsampling.
  Max filter radius is bounded before allocation. Resize19 half_pixel_symmetric
  uses fractional proposed dimensions and adjustment. Unsupported nearest
  antialias and crop+antialias explicitly reject. Existing explicit ROI
  discrepancies are not hidden.
- ConvTranspose CPU rank1/2/3 grouped, dilation, stride, asymmetric pads,
  bias and output padding: expanded independent scatter and same-file actual
  ORT references. Native domain definition includes legal output-padding
  less than stride or dilation, with separate noted external-device
  discrepancies where applicable.
- TypedOnnxModel::run_spatial_vulkan (feature vulkan-coverage) is an explicit
  strict F32 NCHW single-node/one-output path. No CPU forward is executed;
  existing native compiler checks schema, dimensions, declared output and
  bounds, then a bounded direct native Vulkan dispatch/readback. Unsupported
  general multi-node graph, non-F32, dynamic sizes, non-NCHW, cubic,
  antialias, ROI, automatic padding etc reject (no hidden host fallback).
  Actual native software adapter only; physical qualification separate.

Focused test builds:
AIXR_TYPED_DYNAMIC_ORT=<existing pinned C runner> cargo test --locked -p aixr-onnx --test typed_dynamic w25_ -- --nocapture
AIXR_TYPED_DYNAMIC_ORT=<runner> cargo test --locked -p aixr-onnx --features vulkan-coverage --test typed_dynamic w25_native_spatial_vulkan_same_file -- --ignored --nocapture
Use the actual Mesa software ICD and validation layers for device scope.

Actual scoped evidence to date: 36 Split/Reduce opset18/19 models and
368 exact independent/actual ORT values; 36 antialiased Resize linear/cubic
models,144 independent values, max actual ORT error 5.0664e-7; 24 rank1/2/3
grouped/dilated ConvTranspose models,11,700 exact independent scatter and ORT
values. Strict standalone typed Vulkan path: 40 same-file models (24 Resize,
12 GridSample,4 ConvTranspose), 1,158 F32 outputs compared with both actual
ORT and native typed CPU, 112 actual native dispatches (includes native
validation scans), max absolute error 1.1921e-7. Unsupported cubic rejected
before GPU upload or dispatch. Source-only feature check passed.
Additional exact checks: Resize18/19 subset axes/aspect policy 14 independent
native cases/560 coordinate values, 12 actual same-file ORT cases. Negative
axis fixture caused the pinned ORT binary process to terminate without stderr;
its equivalent positive axis was separately compared and counted, while both
negative-axis native cases passed the independent oracle. Resize19
half_pixel_symmetric: nine NCHW fixtures/52 independent values and actual ORT,
max error 1.1921e-7. ORT rank-one linear Resize was explicitly unsupported in
the initial upstream probe, so no rank-one external pass is claimed.
Shape15 and Reshape14: 17 actual same-file cases and 18 exact shape scalars,
including empty reshapes.

Scoped acceptance: bounded ONX01 versioned SSA, ONX02 imported CPU resize
and strict native NCHW device slice, ONX03 bounded NCHW grid sample and
strict device route, ONX04 CPU rank1..3 forward/earlier independent adjoints
and strict native rank2 device slice. These are not generic native support
for every operator, rank, dtype, attributes or backend. Existing ORT ROI
and independently confirmed ConvTranspose output-padding discrepancies
remain explicitly outside reference equivalence.
