# W21 native GridSample and Resize2D

## Source-backed operator gap

Prior native spatial path supported convolution, pooling, unfold and
recurrent math; it lacked general normalized-coordinate resampling and
analytic input/grid adjoints. These are new distinct bounded operator
coverage entries, not retroactive closure of the original frozen
competitive catalog.

- **W21-SPATIAL01:** native NCHW 2D GridSample, bilinear/nearest, zeros,
  border, reflection, aligned/nonaligned coordinate conventions, explicit
  nearest reflected half-tie policy, checked native F32/F64 forward and
  analytic input/grid adjoints. Native independent reference math and
  actual same-model ORT forward comparisons.
- **W21-SPATIAL02:** native NCHW 2D Resize with explicit output sizes,
  linear/nearest, four nearest rounding modes, half-pixel,
  PyTorch-half-pixel, align-corners, asymmetric, and TF half-pixel
  nearest-only coordinate modes. Exact independent oracle and analytic
  input adjoint, actual same-model ORT forward comparisons.

Actual references:
- ONNX Runtime MIT `f217402897f40ebba457e2421bc0a4702771968e`,
  `onnxruntime/core/providers/cpu/tensor/grid_sample.cc` SHA-256
  `d96add026636bda1bb10edfbe03f60d7594a7601e1631828e63b9abd67299a77`,
  denormalization (48), reflection (60), `PixelAtGrid` (112),
  `GridSample<T>::Compute` (163), nearest/linear routes (227–258).
  `upsample.cc` SHA-256
  `0a5d430c05e0bac308c3de62354e32078f010df94db17ed27f31ccb1bcb79dbf`,
  native nearest setup/map (105,138,185) and native compute (1151).
  MIT LICENSE SHA-256
  `2f07c72751aed99790b8a4869cf2311df85a860b22ded05fa22803587a48922c`.
- PyTorch BSD-style `ba56102387ef21a3b04b357e5b183d48f0afefc7`,
  `aten/src/ATen/native/GridSampler.h` SHA-256
  `b3dcbe6b9f508552cae5436e27a5eecb5a9e52e8a7291fa9dd9f8148ed166265`,
  clipped gradient convention (65), reflection (88,111),
  `grid_sampler_compute_source_index` and its gradient (163,178).
  `GridSampler.cpp` SHA-256
  `c67e6764577609ba37b07715cb194c1a95519d23f6b2d0eeb02245de762a10e5`,
  CPU fallback forward (557), backward (712), actual CPU dispatch (918,976).
  LICENSE SHA-256
  `a8a2c6b67cf8a597ffaa5c82380a6bd1b82629c0417e00673d8013d662eb500a`.
  Source behavior comparison only, PyTorch binary runtime was not run.

## Native implementation and limits

Independent Rust `aixr-spatial-sequence::ResamplePlan2d` prepares bounded
native interpolation stencils from logical Tensor geometry/grid (including
noncontiguous native views). Forward and backward reuse the plan without
retaining input pointers. Grid coordinates are normalized x/y, bilinear
weighted native CPU accumulation and analytic deterministic input scatter
plus normalized grid chain rule for every channel. F64 accumulation for
both dtypes; finite output and representability verified before publishing.
Zeros padding leaves out-of-bounds taps absent; border uses clamped
coordinates; reflection uses period-folded coordinates with half-pixel
or aligned boundaries and chain derivative. Nearest input scatter is
one selected pixel; grid derivative is zero. Boundary subgradient defined
explicitly (bilinear integer cell right derivative, clamp/reflection
cusps zero). At reflected nearest half ties, `GridNearestConvention`
selects PyTorch pad-then-round versus ORT round-then-pad; nearest F32
uses matching native F32 coordinate arithmetic. No fuzzy tie heuristic.

Resize fixed explicit sizes computes independent per-axis coordinates
and border extension; linear interpolation uses four weighted taps,
nearest supports round-prefer-floor/ceil, floor and ceil. Adjoint scatter
returns input gradient only. Positive input geometry and finite input,
grid and upstream required. Empty GridSample output allowed; all shape,
work, stencil storage and execution temporary allocation caps preflight;
F32 finite-cast overflow rejects. Resize zero output shape rejects. No
cubic, antialias, ROI crop/extrapolation, arbitrary supplied scales,
3D grids, quantized dtype, CUDA/Vulkan path, or full ONNX importer claim.

## Actual verification

- Independent F64 recursive/triangular spatial oracle: 1,620 GridSample
  values, zero max absolute error, all interpolation/padding/align modes
  and singleton input axes. Reused plan on separate input exactly.
- 432 independent central finite-difference comparisons for input/grid
  gradients (all modes), maximum absolute error
  6.732978619083951e-10; nearest derivative zero away from ties.
- 2,592 Resize forward scalar comparisons across supported coordinate,
  interpolation, output singleton/down/up/same sizes; 2,304 independent
  finite-difference input gradients, maximum absolute error
  1.7833003962408611e-9.
- Explicit reflection half-tie fixture distinguishes actual conventions,
  noncontiguous F32 native input/grid/upstream parity, empty grid output
  and gradient, malformed dtype/shape, finite/value/work/memory rejection.
- Actual official native ONNX Runtime CPU 1.22.0 C consumer (no Python,
  graph optimization disabled) loads the same Rust-serialized ONNX
  GridSample opset16 and Resize opset13 models. 52 real F32 models and
  3,600 values across 12 GridSample and 40 Resize cases, maximum absolute
  error 1.07288360596e-6. Four standard Resize coordinate modes;
  TF-nearest-only independently verified. 12 F64 GridSample probes in
  the actual pinned binary explicitly reject missing native kernel
  implementation, therefore F64 external runtime parity is NOT_RUN
  unsupported; independent F64 math above remains valid.

```sh
cargo test --locked -p aixr-spatial-sequence
ORT_HOME=<official-ORT-1.22.0-CPU-release> \
  bash crates/aixr-spatial-sequence/tests/reference/run_resample_ort.sh
```
No imported external implementation or generated source filler.
