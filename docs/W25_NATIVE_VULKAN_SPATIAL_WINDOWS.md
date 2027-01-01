# W25 native Vulkan Resize / GridSample / ConvTranspose
Strict resident NCHW F32 API, actual software Vulkan execution. All output
addresses, dimension suffix products, checked work/descriptor/dispatch
caps and input lengths are validated before dispatch. No CPU tensor
calculation or transfer fallback. Dimension cap 16,384; GridSample
normalized coordinate envelope [-16,16]. The two resampling kernels
actually use a shared native kernel with an explicit mode selector.
Finite input and output validation each read one scalar flag (8 B total);
no model or grid tensor payload is copied during operations. ConvTranspose
actually uses one native dispatch with no scratch; the input contributor
is evaluated by integer divisibility in the output gather, explicit
padding, group mapping, skip absent contributions, stride/dilation and
output padding. Weight layout is the ONNX [C_in,C_out/group,K_h,K_w].
The native shader uses the existing explicit IEEE nonfinite arithmetic
helpers.

Extent-derived Resize nearest uses a checked exact signed rational
coordinate; floor, ceil, round-prefer-floor, round-prefer-ceil and five
coordinate transforms. Linear uses F32 bilinear with border clipping.
No arbitrary provided scales, ND cubic/ROI/antialias, implicit nearest
conversion or gradient device claim in this raw route. GridSample covers
bilinear and nearest tie-to-even, explicit padding (zeros/border/reflection)
and align corners; ONNX RoundThenPad and alternate PadThenRound are separate
options. Nonfinite or outside supported grid coordinates reject the
candidate rather than publish it. F32 rounding at arbitrary large
coordinates is not claimed universally equivalent.

Actual Mesa software Vulkan validation layers and official ORT 1.22.0
CPU distribution, f217402897f40ebba457e2421bc0a4702771968e (MIT,
Resize/GridSample/ConvTranspose source pins in existing audit):
- Resize: 120 native cases, 5,544 independent F64 scalar comparisons,
  max abs 3.293e-7; 80 actual same-file ORT cases/3,220 values,
  max abs 7.749e-7. Independent exact rational coverage includes deprecated
  tf_half_pixel_for_nn and identity cases not credited as ORT parity.
- GridSample: 72 native cases/3,150 independent F64 values exact;
  48 same-file actual ORT cases/2,100 exact. Nonfinite/out-of-envelope
  rejection verified. Both nearest conventions are tested independently,
  only matching ONNX convention runs count as ORT parity.
- ConvTranspose: 24 native grouped/depthwise/dilated cases/5,438 independent
  F64 scatter values, max abs 7.840e-7; 16 actual same-file ORT cases/3,596
  values max abs 9.537e-7 with output_padding < stride.
  Separate eight valid mathematical cases with output_padding >= stride
  and < dilation: selected geometry yields 1,644 of 1,842 ORT scalar
  differences. Native values still pass the independent scatter oracle;
  these eight **are not parity passes**. No alteration to native formula
  to mask this observed pinned ORT behavior.

Reproduction:
`ORT_HOME=/path/to/onnxruntime-linux-x64-1.22.0 crates/aixr-vulkan/tests/reference/run_spatial_windows_ort.sh`
with actual software Mesa ICD and AIXR_TEST_REQUIRE_SOFTWARE=1 (or
separate explicitly authorized physical adapter). The existing CPU
reference resampling and ConvTranspose input/weight/bias adjoint tests
are preserved independently. No physical hardware qualification or GPU
performance claim.
