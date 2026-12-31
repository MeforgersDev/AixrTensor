# Vulkan contiguous row operations

The native Rust Vulkan backend now supports last-dimension operations over
a rank-2 row-major F32 matrix. The caller supplies a device-resident GpuBuffer
and logical rows/columns. The buffer must have exactly rows*cols elements;
the raw buffer API has no stride descriptor and does not implement transposed
or arbitrary-axis reductions. Materialization and layout decisions belong to
the caller and must be explicit; no CPU fallback is performed.

| Native method | Result shape | Execution |
|---|---|---|
| reduce_rows_buffer(input, rows, cols, RowReduction::Sum/Mean/Max/Min) | rows | One 64-lane workgroup per row, fixed parallel tree |
| softmax_rows_buffer(input, rows, cols) | rows × cols | Maximum then compensated exp accumulation, normalized probabilities |
| log_softmax_rows_buffer(input, rows, cols) | rows × cols | Shifted logits minus log denominator, not log(softmax) |
| layer_norm_rows_buffer(input, rows, cols, epsilon) | rows × cols | Scaled, anchor-based Welford and Chan merge, population variance |
| rms_norm_rows_buffer(input, rows, cols, epsilon) | rows × cols | Scaled squared values and tree mean |

Layer/RMS normalization are unweighted primitives; optional affine scale and
bias are not built into these new methods. Epsilon must be positive, finite
and normal F32. Subnormal epsilon is rejected explicitly because Vulkan
floating-point controls are not uniformly established. Normalization uses
sqrt(variance + epsilon) or sqrt(mean_square + epsilon), respectively, and
scaled hypot-style combination to minimize overflow/underflow.

## Exceptional-value and empty-lane contract

- NaN anywhere in a sum/mean/max/min row yields a canonical quiet NaN.
- Sum/mean with +Inf and -Inf yields NaN; with only one infinity sign yields
  that sign. Finite sum accumulation is scale-normalized, compensated per
  lane and reduced with a fixed tree. True overflow is Inf; tiny residuals
  after large cancellation may be lost in F32.
- Max/min order finite signed zero as -0 < +0 and correctly select infinity
  values. NaNs propagate; original NaN payloads are not preserved.
- A nonzero number of rows with width zero: sum writes +0 per row, mean
  writes NaN per row; max/min reject. Layer/RMS norm reject empty lanes.
  Softmax/log-softmax return an empty tensor without dispatch. A zero-row
  matrix yields no output and no compute dispatch for all operations.
- Softmax: NaN contaminates the row; all -Inf yields NaN; if any +Inf is
  present, +Inf entries share the entire probability uniformly and the others
  are zero. Log-softmax returns -log(count) for +Inf entries and -Inf for the
  others. Negative infinity entries in an otherwise finite row contribute
  zero probability and -Inf log-probability.
- For finite rows the maximum is subtracted before exp. Extreme negative
  shifts that exceed F32 range become -Inf in log-softmax; finite negative
  logits remain finite in log-softmax even if their probability underflows.
  Subnormal handling is not qualified across devices.
- Any NaN or infinity in an input normalization row yields quiet NaN for
  every output element. Constant finite layer-normalization rows yield zero.
  RMS of an all-zero row yields zero (canonical positive zero). F32 rounding,
  underflow and driver-specific floating-point behavior limit strict parity;
  no bitwise cross-device floating-point guarantee is claimed.

A GPU buffer remains resident across row operations. Binding/input lifetimes
are protected by the existing synchronous Vulkan fences. Parameter buffers
contain four u32 words and are explicitly transferred. ExecutionStats records
completed dispatches, actual input/parameter/readback bytes and host
submit+wait time (not a GPU timestamp). The maximum number of rows in a
single dispatch is the device's reported x workgroup-count limit. Unsupported
sizes fail before allocating output or dispatching.

## Verification

CPU-only unit tests and actual Vulkan integration tests are separate.
Run native Rust commands:

    cargo test --lib
    cargo test --test vulkan_execution -- --ignored --test-threads=1 --nocapture
    cargo test --test vulkan_rows -- --ignored --test-threads=1 --nocapture

The second and third commands require a real Vulkan ICD. Set
AIXR_TEST_REQUIRE_SOFTWARE=1 in an explicitly selected software-ICD job, or
AIXR_REQUIRE_PHYSICAL_GPU=1 for genuine physical adapter qualification. The
optional AIXR_VULKAN_DEVICE integer selects an enumerated adapter. Software
Vulkan validates actual Vulkan submission, shader dispatch and readback, not
physical GPU performance. The row tests compare varied widths and nonfinite
contracts to independent F64 arithmetic and assert a device-resident pipeline
performs no hidden intermediate host readback.
