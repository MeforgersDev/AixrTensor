# Runtime architecture

AixrTensor separates tensor semantics from actual device execution. The initial
native implementation is deliberately small. Supported operations must return
computed values, not plans or approximations presented as verified results.

## Core boundaries

- **aixr-core** owns typed CPU tensors, checked shape/stride semantics, and
  native arithmetic. Views share immutable storage and expose logical order.
- **aixr-graph** parses and validates a bounded graph and executes supported
  operators through the core. User-facing execution reports its actual device.
- **aixr-autograd** records per-tape dependencies and accumulates mathematical
  vector-Jacobian products. Shape reduction is necessary for broadcast operands.
- **aixr-plan** contains checked placement, reservation, and topology-cost
  calculations. Cost-model unit tests are not physical-device measurements.
- **aixr-vulkan** is an independent native compute backend. Capability discovery,
  supported dtype and layouts, buffer lifetimes, explicit synchronization,
  dispatch and readback must be qualified separately for each driver/device.
- **aixr-formula** evaluates restricted pointwise formulas through native tensor
  operators and computes forward directional derivatives (JVP).
- **aixr-bench** provides reproducible execution benchmarks and reference checks.
- **aixr-memory** implements the real bounded host storage pool; planner
  decisions and physical allocation are not interchangeable.
- **aixr-quant** owns compact weight formats and fused CPU multiplication.
- **aixr-opt** verifies and transforms a functional graph, preserving named
  inputs/outputs and validating the transformed program.
- **aixr-nn** binds typed native parameters, module training and checkpoint
  state to the reverse-mode tape.
- **aixr-cpu-opt** contains explicit CPU blocked and SIMD matrix execution
  policies, separate from the scalar reference path.
- **aixr-precision** implements compact floating-point codecs and execution.
- **aixr-runtime** manages bounded native CPU sessions, request queues and
  actual host staging; computed intermediate-memory reservations are estimates.
- **aixr-onnx** validates and lowers a static protobuf operator subset into
  the native graph rather than delegating its execution.
- **aixr-transformer** implements differentiable CPU attention and transformer
  building blocks without a pretrained-model execution claim.
- **aixr-opt-cli** executes and verifies both graph variants before creating
  an optimized artifact.

The first CPU implementation does not depend on another tensor framework.
GPU and CPU backends use different native execution mechanisms. A software
Vulkan driver may execute valid Vulkan compute commands on a CPU; it is not
evidence of physical GPU acceleration.

## Planned integration sequence

1. CPU graph execution with deterministic tensor and operator conformance.
2. Genuine Vulkan execution and independent reference parity.
3. Reverse-mode derivatives and tested native optimization steps.
4. Unified runtime device dispatch with explicit queue/event scheduling.
5. Graph optimization, memory liveness and safe allocation reuse.
6. Measured data residency, cross-device routes and adaptive placement.
7. Quantized kernels, advanced mathematical operators and formula experiments.
8. Native model interop, benchmark adapters, fuzzing and release qualification.

The current README and source/tests define the implemented surface rather
than this sequence. Every new operator requires a mathematical specification,
error conditions, supported dtype/layout matrix, and reference tests.

## Sparse, spectral, factorization and device execution extensions

The native sparse crate normalizes COO into canonical CSR and executes sparse
products without dense materialization of sparse-sparse results. The signal
crate uses separable complex F64 transforms (radix-2 FFT and direct DFT for
other lengths), with bounded work and checked linear convolution/correlation.
The linear algebra crate implements checked F64 pivoted LU, SPD Cholesky,
thin Householder QR and full-column-rank least squares; it does not claim
SVD, eigensystems or rank-revealing QR.

Vulkan packed Q4 and Q8 operations upload canonical payload and scale buffers,
then decode directly during matrix products. Explicit finite-check dispatches
and flag readbacks are included in measured transfer counters. The graph
executor retains intermediate tensors on the selected device and uses
explicit transfer accounting for attention masks. Runtime sessions may admit
Vulkan jobs with explicit adapter identity and software opt-in; context bounds
are per registered adapter, and each job creates its own context. Host
staging reservations do not measure or cap physical GPU allocations. Device
identity checks and software correctness are not proof of physical hardware
qualification.
