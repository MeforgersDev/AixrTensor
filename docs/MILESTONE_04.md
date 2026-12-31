# Sparse and spectral mathematics, compact device execution

## Numerical conformance

* Canonical CSR/COO matrices: independent dense references across 143 seeded
  shape variants; duplicate handling, sparse-dense products and sparse-sparse
  products including a two-nonzero result with a two-billion-column extent.
  No dense materialization of sparse-sparse matrices.
* Complex F64: radix-2 FFT and arbitrary-size direct DFT, checked axes and
  inverse normalization. 387 seeded transform fixtures compare results to
  independent scalar formulas; Parseval and round-trip identities are tested.
  6,138 linear convolution and correlation outputs compare against direct
  nested loops. Non-power-of-two transforms are quadratic, not Bluestein FFT.
* Native F64 LU, Cholesky and thin Householder QR: independently checked
  reconstruction, solutions and residuals. For Hilbert(8), the measured
  normwise backward error for LU and Cholesky was 3.31e-17, and for QR
  6.62e-17 (the corresponding forward errors were about 1e-7 to 2.1e-7).
  This does not establish universal matrix conditioning or general rank estimation.
* Spatial and recurrent: grouped/dilated convolution, pooling, GRU and LSTM
  gradients compare to independent calculations and finite differences.
  Native synthetic kernel identification reduced loss from 14.649722222222222
  to 1.4815615726533816e-12 (600 steps), and a tiny two-example context GRU
  reduced loss from 0.7754117103963214 to 0.00016363505258262454 (150 steps,
  two of two correct). These are synthetic fixtures, not model benchmarks.

## Actual software Vulkan

The integrated backend, graph and runtime ran 26 + 5 + 4 explicit native
Vulkan tests on Mesa llvmpipe, with validation and all 11 committed SPIR-V
modules validated. The software adapter is not a physical GPU.

* Resident compact Q4/Q8 products have an explicit finite-value contract.
  A Q4 13-by-65 packed fixture used 1,004 bytes of padded payload and scale
  storage compared with 3,380 bytes of dense F32 data. Two repeated resident
  products required no tensor re-upload; six dispatches included four
  finite validation scans and 16 bytes of flag readback. This is a storage
  and execution measurement, not a throughput benchmark.
* Resident batched-attention graph fixture: six dispatches, 320 tensor input
  bytes plus 120 mask bytes (440 total), 144 parameter bytes, 256 requested
  output bytes. Intermediate Q and intermediate sum remain on the device.
  The output matches an independent F64 oracle.
* A strict Vulkan runtime session produced [0, 29, 19, 65] matching the
  native CPU F64 fixture; three dispatches, 56 tensor upload bytes, 48
  parameter bytes, 16 output bytes. Wrong identities and unsupported graphs
  fail without CPU fallback. The runtime bounds per-job context creation,
  not concurrent GPU queue overlap or physical VRAM.

Physical Intel Arc or NVIDIA performance, cross-device transfers, full model
training, persistent GPU contexts, and general quantized graph execution
are still separate qualification or implementation work.
