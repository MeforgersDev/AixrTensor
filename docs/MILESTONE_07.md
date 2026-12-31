# Native compact model execution and infrastructure gates

This milestone extends the low-level runtime with an optional packed CPU
microkernel, direct compact GGUF linear products, a compact decoder, actual
host arena execution with slot reuse, second-order formula derivatives,
native Vulkan resident indexing, and a CPU DLPack bridge.

## Independent and actual reference evidence

- Packed AVX2 CPU microkernels use checked scratch accounting, explicit kernel
  policy and no change to the default direct path. Strict bit parity and
  independent math are tested. In controlled single-worker direct vs packed
  strict cases, F32 192³ improved from 0.3856 to 0.2941 ms, F32 odd rectangle
  from 1.3159 to 0.9938 ms; F64 192³ from 0.8307 to 0.5965 ms.
  Measurements are workload-specific. Some FMA workloads regress, and
  actual Candle remains faster in most tested fixtures; packed remains opt-in.
- Direct borrowed GGUF matrices operate on Q4_0/Q8_0/F16/BF16/F32 without
  full dense expansion. Actual compiled upstream ggml generic kernel outputs
  match 12/12 exact-grid F32 bits. Off-grid input shows the distinct upstream
  Q8 activation quantization behavior. 180 independent scalar F64 cases verify
  native direct products.
- Compact decoder uses direct borrowed matrix products and an explicit KV
  cache. Twelve mixed-format GGUF model inputs, 360 logits exactly match the
  native dense loader. One actual fixture uses 57,096 B borrowed matrix
  payload plus 1,280 B owned norms; all weights would require 151,296 B as
  dense F32. Live KV payload is 1,536 B. The input file remains in memory:
  these are reported payload/storage sizes, not process RSS, speed, or a
  general Llama checkpoint claim.
- Real reusable host arena: actual identical kernels executed with distinct
  vs reused buffer allocations. In the selected graph, retained physical
  allocation capacity 240→112 B and eight→four allocations, with four actual
  slot reassignments. Separate ONNX Runtime CPU model outputs match
  [1,4,0,0]; no ORT allocator performance comparison.
- Native F64 second directional dual, HVP and dense Hessian basis assembly.
  Independent central finite differences at 100 points measured 2.480e-11
  max absolute HVP error. Nonsmooth domains are rejected conservatively.
- Native Vulkan resident gather, deterministic scatter-add, index select,
  concat, positive-stride slice and matrix transpose. The actual resident
  chain [1,3,15,4,8,6] used five dispatches including two bounds scans,
  eight scalar validation bytes and 24 final output bytes; no host tensor
  materialization. Scatter duplicates follow input-axis order, not
  nondeterministic float atomics. Mesa llvmpipe is a software CPU adapter.
- CPU copy-only DLPack bridge tests against the actual pinned v1.4 official
  header and exactly-once managed producer callbacks. Linux C structure
  sizes 48/64/80 bytes and every relevant field offset match. No GPU/zero-
  copy/Python capsule or Windows native C harness claim.

See [REFERENCE_PARITY.md](REFERENCE_PARITY.md), all module reports and
the explicit external harnesses for source commits, licence information
and scope. The optional external references are never called by the native
runtime. Physical GPU validation and general persistent graph contexts,
asynchronous multi-device transfers and model compatibility remain
separate infrastructure gates.

Integrated conformance: 510 default-configuration tests and 526 regular
all-feature tests passed; 49 separately executed native software Vulkan
tests passed (38 backend, seven graph and four runtime). All 15 SPIR-V
modules were validated and hash-checked; no validation errors were
reported in the actual software adapter logs. Strict Clippy passed in
both default and all-feature configurations.
