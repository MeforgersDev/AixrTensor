# W24 resident packed Vulkan optimizer and external convolution parity
The bounded F32 optimizer stores parameter, first-moment and second-moment
planes in two actual native Vulkan buffers. One heterogeneous compute
dispatch applies every active AdamW or SGD (momentum and Nesterov) slot,
including per-slot bias correction, in a single launch. Slot end offsets
are searched using an upper-bound over checked monotonic metadata. Empty,
missing and explicitly zero gradients have distinct semantics. Metadata
and a finite positive caller unscale/clip multiplier are uploaded; no
model/gradient payload is staged by the update. A second actual native
finite scan reads a single four-byte flag. Only if all candidate values are
finite are the two resident arenas swapped and counters committed. Both
nonfinite gradient and finite-input variance overflow preserve all original
parameters, moments and counters. Immutable parameter snapshots are separate
native device copies, never aliases into a reusable candidate allocation.

The actual Mesa software Vulkan test (with validation layers) used 257
ragged slots, 4,627 elements and 19 updates, 263,739 independent F64
parameter/moment comparisons, max absolute error 9.06318e-7. There were 19
candidate dispatches and 19 validation dispatches, 76 bytes of scalar
readback during the successful updates, no tensor payload upload during
updates, constant 111,048 bytes of logical persistent state/candidate
arena storage (driver allocation bytes checked for constancy separately).
Cap, empty slots, skipped updates, immutable snapshot and late rejection
tested. No claim of physical device throughput, general GPU optimizer
integration, distributed global clipping or checkpoint portability.
TRX10 bounded launch/memory requirement has actual CPU and software-device
evidence. Reference source: PyTorch v2.8.0
[adamw.cpp](https://github.com/pytorch/pytorch/blob/ba56102387ef21a3b04b357e5b183d48f0afefc7/torch/csrc/api/src/optim/adamw.cpp)
and [adam.py](https://github.com/pytorch/pytorch/blob/ba56102387ef21a3b04b357e5b183d48f0afefc7/torch/optim/adam.py);
BSD-style, architectural comparison, independent native implementation,
not PyTorch runtime parity.

KX06: native W23 implicit GEMM grouped/depthwise convolution was compared
against official ONNX Runtime 1.22.0 CPU distribution
f217402897f40ebba457e2421bc0a4702771968e (MIT). Twenty-four actual ONNX
opset-13 Conv models with identical NCHW inputs, grouped/depthwise weights,
optional bias, asymmetric explicit pads, dilation and stride ran in ORT
with graph optimization disabled. 10,972 F32 outputs, max absolute
difference 9.5367431640625e-7; actual native GPU route each one dispatch,
no payload upload/download during dispatch and no im2col storage.
The existing 48 independent F64 and direct-kernel cases remain separate.
No physical speed claims.

Reproduction:
- `cargo test --locked -p aixr-vulkan --test packed_optimizer -- --ignored --nocapture`
- Set `ORT_HOME` to exact official ORT distribution, run
  `crates/aixr-vulkan/tests/reference/run_implicit_gemm_ort.sh`.
- Set the actual software ICD and `AIXR_TEST_REQUIRE_SOFTWARE=1` for
  reproducible software qualification; physical adapter is a separate gate.

Native packed optimizer checkpoint extension: checked versioned little-endian
wire with exact state bits, slot shape/coefficients, counters and SHA-256.
Restores use a caller-specified exact slot contract and independently allocated
arenas, validate caps, digest, step/moment invariants and finite payload before
any device upload; integrity hash is not an authentication mechanism. Actual
588-byte checkpoint, 14 subsequent native updates/1,302 bit-exact continuation
scalars and exact counters. Corrupt header, forged hash with invalid moments
or empty-slot counters, wrong slot geometry, cap rejection before transfer.
Both focused native tests passed.
