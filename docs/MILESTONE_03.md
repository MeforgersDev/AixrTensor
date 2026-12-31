# Native execution and interoperability

The third milestone adds independent native implementations, not bindings to a
Python tensor runtime. The supported subsets are documented in each crate.

## Verification

The integrated workspace passed 328 regular tests with all features enabled.
Twenty-three additional device tests ran explicitly with Mesa llvmpipe,
including actual shader submission, synchronization, and readback. No physical
GPU was available. These are software Vulkan correctness results, not B580
performance or hardware qualification.

* CPU: AVX2/FMA dispatch with scalar fallback and multithreaded matrix products.
  Strict-mode comparisons check bitwise equality to the scalar path. One
  local shared-host, single-worker F32 comparison at 192³ measured median
  6.672 ms for the original core path and 0.536 ms for the optimized path
  (nine samples, two warmups). This is a configuration-specific measurement,
  not a general speedup guarantee; smaller multithreaded cases can be slower.
* Compact precision: all 65,536 bit patterns each of binary16 and bfloat16,
  rounding boundaries, randomized conversion and 1,024 compact matrix products
  are checked against independent scalar calculations. Compact storage is
  decoded within the operation rather than expanded into a full dense copy.
* Runtime: native CPU graph sessions, pooled host tensors, resource admission,
  bounded job queues and cooperative cancellation. The temporary graph-memory
  estimate is conservative accounting, not a measurement of process RSS.
* Transformer: causal/masked attention, native reverse-mode training and
  finite-difference checks for projection, normalization, embedding and loss.
  The deterministic two-example context-sensitive training fixture reduced
  loss from 1.812105055676906 to 0.0000055249141600620375 over 180 steps
  (two of two correct); this is a tiny synthetic fixture, not LLM training.
* ONNX: native bounded protobuf parsing for a documented static F32/F64,
  default-domain IR 7–10/opset 13 subset; unsupported or malformed input fails
  explicitly. No ONNX Runtime or Python dependency is required.
* Graph optimization: CLI compares the optimized and original graph against
  the separate reference oracle and writes output only after validation.
* Vulkan: resident batched matrix multiplication and streaming scaled dot
  product attention with causal, shared or per-batch masks. Device tests
  compare outputs against an independent F64 calculation; no dense score
  matrix is materialized. Shaders are checked against their committed hashes
  and validated for Vulkan 1.1.

Run `cargo test --locked --workspace --all-features` and the explicit software
Vulkan conformance commands in the workflow to reproduce the integrated tests.
