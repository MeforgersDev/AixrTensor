# W22: typed ONNX multi-output and native spatial operators

The typed ONNX path now parses and specializes the admitted default-domain
opset 13–17 profile. The older static floating importer and restricted
single-output control profile remain separate, unchanged in their accepted
opset. No external runtime is used to implement any imported operator.

- Multi-output SSA: ordered named results, duplicate name/declaration checks,
  optional empty Dropout mask, bounded output arity, independent downstream
  consumers and validated shape/dtype, native graph liveness.
- Split-13: equal splits or guarded I64 lengths, including zero-length
  slices. Inference Dropout: true mask, explicit rejection of training mode.
- Tensor-axis TopK: guarded dynamic K, negative axes, paired values/I64
  indices, stable lower-index tie rule; sorted=0 returns an admissible
  sorted set. F32/F64/I32/I64/U8. Explicit deterministic local NaN-after-
  ordered-values policy (ONNX does not require NaN ordering), exact signed
  zero/Inf payloads. Native masked reduction/gather work is O(K * elements);
  generated node/edge/byte budget limits admission. No strict Vulkan TopK
  yet, and no full general opset/schema or arbitrary RNN tuple support.
- Resize: arbitrary nonempty rank, nearest and floating separable linear/
  cubic, sizes or exact F32 scales specialization, nearest rounding modes,
  half-pixel/pytorch-half-pixel/align-corners/asymmetric and floating
  tf_crop_and_resize with ROI/extrapolation, cubic coefficient and
  exclude_outside. Explicit F32 metadata cache keys use raw bits; invalid
  plans are not published. Antialias and opset >=18 axes/keep_aspect_ratio
  extensions are not admitted. Strict Vulkan covers nearest gather route;
  floating Select/compare for interpolated versions is not silently
  redirected to CPU.
- GridSample: rank-four NCHW F32/F64 matching dynamic grid; finite checks,
  align_corners, zeros/border/reflection, bilinear/nearest. Dynamic bounded
  coordinate comparisons and native I64 floor, four native GatherNd taps,
  typed graph execution. Reflection uses native period decomposition with
  explicit 2^48-period admissible bound. Nearest-even reflection preserves
  discrete pre-padding tie parity, including nonaligned half-edge inversion;
  linear uses continuous triangle-wave reflection. Bicubic, arbitrary
  spatial rank and strict Vulkan lowering are not admitted. The W21 native
  spatial input/grid adjoint implementation and independent finite-difference
  verification remain intact, not claimed as a new imported-graph backward.

## Validation

Independent scalar mathematics and exact same serialized ONNX file through
the official external ORT CPU 1.22.0 C runner (source revision
`f217402897f40ebba457e2421bc0a4702771968e`) are separate checks.

| Executed slice | Native cases | Independent scalar comparison | Actual ORT matches |
|---|---:|---:|---:|
| TopK stable dynamic axis/K | 210 | 5,660 exact values/indices | 84 |
| TopK sorted=0 | 2 finite unordered pair sets + 2 nonfinite policy cases | exact pair membership and bit payloads | 2 finite |
| Resize nearest/linear | 120 | 1,840, max abs <= 9.537e-7 incl. external | 60 |
| Resize cubic/ROI | 108 | 1,272, max abs <= 1.669e-6 incl. external | 48 |
| F32 runtime scale keys | 3 replay, 5 invalid guards | exact | 3 |
| GridSample zeros/border | 48 | 1,728 exact | 24 |
| GridSample reflection | 24 | 320 exact | 12 |
| Split and inference Dropout | 1 graph (shared downstream consumers, empty slot) | exact | 1 |
| Software Vulkan nearest and Split | 17 | 572 exact values, 34 actual dispatches | 17 |

The six F32 tf_crop_and_resize fixtures where a cropped axis retains
its original size diverged from ORT 1.22.0. They passed the independently
evaluated explicit ROI-coordinate formula. They are logged as separate
reference divergences, not counted among the 48 ORT cubic/ROI matches.
No extrapolation from these results to every ORT provider or model.

The Vulkan test selects an actual software adapter UUID, uses strict typed
native dispatch, verifies no fallback, and checks unsupported linear lowering
fails before upload/dispatch. No physical GPU claim. Normal and ignored tests
remain independently runnable.

Primary source comparison: [ORT grid_sample.cc](https://github.com/microsoft/onnxruntime/blob/f217402897f40ebba457e2421bc0a4702771968e/onnxruntime/core/providers/cpu/tensor/grid_sample.cc), [ORT TopK](https://github.com/microsoft/onnxruntime/blob/f217402897f40ebba457e2421bc0a4702771968e/onnxruntime/core/providers/cpu/math/top_k.cc), [ORT resize](https://github.com/microsoft/onnxruntime/blob/f217402897f40ebba457e2421bc0a4702771968e/onnxruntime/core/providers/cpu/tensor/resize.cc), and [ONNX Resize specification](https://onnx.ai/onnx/operators/onnx__Resize.html). External C runner is a verifier only.

Commands (repository root):

```sh
AIXR_TYPED_DYNAMIC_ORT=/absolute/path/to/pinned/c/runner cargo test --locked -p aixr-onnx --test typed_dynamic w22_ -- --nocapture
AIXR_TYPED_DYNAMIC_ORT=/absolute/path/to/pinned/c/runner cargo test --locked -p aixr-onnx --features vulkan-coverage --test typed_dynamic w22_native_software -- --ignored --nocapture
cargo clippy --locked -p aixr-onnx --all-targets --all-features -- -D warnings
```
