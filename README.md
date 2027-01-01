# AixrTensor

A native Rust tensor execution library and experimental numerical runtime.

The Rust implementation replaces the early Python prototype. The historical
prototype remains available in Git history. The current runtime does not require
Python, NumPy, PyTorch or another tensor execution framework.

## Implementation

- Checked F32/F64 CPU tensor storage, scalar and empty shapes, strided views,
  slicing, permutation, broadcasting, reshaping and explicit dtype conversion.
- Native CPU elementwise mathematics, reductions, matrix products, normalization,
  indexing and selected neural-network primitives.
- Validated graphs with CPU execution, independent scalar reference checking,
  and native JSON / F32-F64 SafeTensors data I/O.
- Reverse-mode differentiation for the documented operator subset, gradient
  accumulation and native optimizer updates.
- Restricted tensor formulas with forward-mode directional derivatives.
- Native Q4/Q8 packed weights and fused CPU matrix products, with numerical
  error auditing and explicit storage accounting.
- Real bounded host byte-buffer allocation, immutable aliases, copy-on-write,
  and event-gated reuse; this is not pinned or device-local GPU memory.
- Native sequential dense/activation/dropout training, SGD/AdamW, and bounded
  data-only training checkpoints.
- Verified functional graph optimization with conservative constant folding,
  common-subexpression elimination and liveness analysis.
- Native blocked SIMD CPU matrix products, with explicit portable/AVX2/FMA
  execution policies and reference-tested numerical behavior.
- F16/BF16 compact storage, native decoding and FP32-accumulating products,
  with local tolerance calibration rather than model-wide accuracy guarantees.
- Bounded native CPU and optional Vulkan graph execution sessions, device
  admission, context limits, job queue and actual pooled host staging.
- Static ONNX subset import into the validated native graph (not ONNX
  Runtime), with explicitly unsupported model features rejected.
- Native differentiable CPU attention, multi-head projections, embeddings,
  transformer normalization, feed-forward blocks and synthetic training.
- Executable graph optimization with fixture-specific original/optimized
  output parity and independent mathematical reference comparison.
- Measured-topology scheduling and budgeted arena/placement primitives;
  the cost-model tests are not physical multi-GPU performance evidence.
- Native Vulkan compute backend targeting a tested F32 operator subset, with
  explicit staging, shader dispatch, stable row reductions/normalization,
  batched matmul, streaming scaled-dot-product attention, and readback;
  driver support is checked.
- Canonical native CSR/COO sparse matrices and sparse-dense/sparse-sparse products.
- Native complex F64 radix-2 FFT, direct arbitrary-size DFT and convolution.
- Native F64 LU, Cholesky, Householder QR, linear solves and least squares.
- Native differentiable grouped/dilated convolution, pooling, GRU and LSTM
  with explicit work bounds and first-order CPU gradients.
- Resident Vulkan Q4/Q8 weight products with compact storage, finite-value
  validation and explicit transfer accounting; no dense decompression buffer.
- Bounded native GGUF metadata/tensor reader with F32/F16/BF16 and Q4_0/Q8_0 decoding.
- Native symmetric F64 Jacobi eigensolver and dense/CSR conjugate gradient.
- Native packed graph dialect with actual CPU and optional Vulkan execution.
- Atomic Vulkan expected-UUID selection and reusable resident backend sessions.
- Native typed formula compiler with ordered CSE, bounded domains, pointwise
  execution and first-order JVP/VJP; independent numerical conformance.
- Native C ABI with 41 exports, checked handle namespaces and independent C caller tests.
- Native single-sequence decoder with RoPE, grouped-query attention, RMSNorm,
  SwiGLU and causal KV cache; checked synthetic GGUF model loader for the
  explicitly supported Aixr dialect.
- Native integer and boolean tensors with explicit arithmetic overflow policies.
- Bounded symbolic/dynamic graph specialization and actual native execution.
- Compact native Vulkan FP16/BF16 and mixed F32 products with explicit transfer
  accounting and no full dense compact-input expansion.
- Opt-in packed AVX2 CPU microkernel path with checked scratch budget.
- Native direct GGUF compact matrix operations and decoder inference without
  dense weight expansion for the checked Aixr GGUF dialect.
- Actual bounded host arena liveness execution and native slot reuse.
- Native F64 second-order directional derivatives and Hessian-vector products.
- Native Vulkan gather, deterministic scatter-add, indexing, concat, slice
  and transpose with device-side bounds validation.
- DLPack v1.4 CPU copy-only managed-tensor import/export with native C ABI
  and exactly-once ownership/deleter tests.
- Native CPU persistent tile worker pool with explicit admission, cancellation
  and deterministic results; actual native F32/F64 matrix and reduction work.
- Native bounded byte/BPE tokenizer for the explicit supported GGUF dialect.
- Native activation checkpoint/replay and second-path gradient checks.
- Explicit Vulkan same-context device copy and cross-context staged transfer
  with real route, identity and byte accounting, not peer-to-peer.
- Persistent strict Vulkan graph session with bounded bit-exact inline constant
  cache, exclusive per-job counter deltas and cooperative cancellation.
- Native CPU graph C ABI with bounded JSON/SafeTensors input, owned results,
  explicit tensor reads and real operator trace.
- Native runtime integration: persistent Vulkan graph contexts, optional prepared
  CPU arena and reusable worker backend, per-context native allocation ledger,
  async C ABI, same-file checked GGUF tokenizer+compact inference and deterministic
  training checkpoint/resume.
- Native six-dtype typed CPU graph and reusable typed job sessions, exact
  I64/BOOL results and typed tensor/graph C ABI.
- Native six-dtype N-D coordinate gather/scatter with exact indices and explicit
  deterministic integer overflow; typed CPU jobs share the existing Runtime
  session and admission lifecycle.
- Native reusable Vulkan host-visible staging allocations (opt-in), exact
  fence-safe recycling/accounting and purge; general vector/batch matmul is
  shape-checked and lowered through resident integer maps.
- Opt-in aligned shared VkDeviceMemory backing for distinct native VkBuffers,
  with compatible type/category, exact range and backing accounting, dedicated
  allocation requirements and completion-safe immutable leases.
- A strict native I32/U8/Bool Vulkan graph subset, with integer-only arithmetic,
  comparison, logical operators, ordered multi-axis reductions, explicit
  overflow and native scalar status.
- Explicit reusable packed-RHS native CPU graph route with bounded retained
  constant weights and actual AVX2/portable kernels; no default route change.
- Actual conformance-gated CPU kernel observations consumed by the topology
  planner's measured-only profile policy.
- Native checked formula expressions lowered into reusable typed graph Runtime
  sessions, with explicit unsupported-op errors and observable domains.
- Native weighted microbatch graph gradient accumulation, global clipping,
  AdamW/SGD updates and bounded deterministic optimizer checkpoints.
- Explicit opt-in standard Llama-family GGUF token-ID subset with shared native
  dense/compact geometry and tied-output support; not a general tokenizer or
  arbitrary pretrained-model compatibility claim.
- Opt-in completion-safe reuse of whole native device-local tensor and
  parameter allocations, with a physical allocation ledger and explicit purge.
- Native typed graph checked cumulative scalar-work admission, including
  broadcast matmul contractions and duplicate indexing/scatter updates.
- Native reverse-mode affine LayerNorm/RMSNorm and elementwise
  extrema/clamp with explicit boundary conventions and independent derivatives.
- Cooperative native multi-sequence text scheduler with FIFO token steps,
  independent KV/RNG state, checked reservations and replayable checkpoints.
- Native asynchronous heterogeneous pipeline C ABI with scoped monotonic
  handles, bounded owned result copies and concurrent wait/cancel.
- Native N-dimensional I32/I64/U8 matmul with explicit overflow policy, axis
  reductions, logical concatenation/stack, and exact typed graph/C API execution.
- Native CPU graph Conv2D, pooling and masked attention reverse mode with
  independent finite differences and bit-exact training checkpoint resume.
- Native C text generation ABI with bounded model workers, persistent KV
  sessions, copied token/logit results, and model-fingerprinted replay.
- Bounded asynchronous pipeline dispatcher and concurrent typed graph C calls;
  cancellation is cooperative and native device work is not hard-interrupted.
- Native Vulkan stable LogSumExp and resident affine layer/RMS normalization;
  all 44 static schema operation names have shape-constrained Vulkan lowering.
- Explicit heterogeneous CPU/Vulkan stage DAG and capability-based partition
  policy, with real stage execution and host-staged boundary accounting.
- Native strict static graph reverse-mode training lowering and data-only resume.
- Native resumable text sessions with greedy or explicit deterministic
  temperature/top-k/top-p sampling.
- Native Vulkan grouped Conv2D, max/average pooling and extended elementwise
  graph lowering with checked shape/work admission.
- Deterministic input benchmarks, numerical checks and measured timing.

The project is in early development. In particular, a physical Intel Arc or
NVIDIA qualification, full model training/inference coverage, fused graphs,
general accelerator operator coverage and distributed execution should not be inferred
from this list. See [architecture](docs/ARCHITECTURE.md) and
[validation](docs/VALIDATION.md).
See [source-level comparison and actual external execution evidence](docs/REFERENCE_PARITY.md).
The optional [Candle](comparisons/candle/README.md),
[ONNX Runtime](comparisons/ort/README.md) and [GGML](comparisons/ggml/README.md)
comparators are not runtime dependencies.
See [infrastructure acceptance and remaining integration gates](docs/INFRASTRUCTURE_MATRIX.md).
See the [competitive source audit and individually ranked gap catalog](docs/COMPETITOR_GAPS.md).

## Build and verify

Install the pinned Rust toolchain using rustup. No Python environment is required.

```sh
cargo test --locked
cargo build --release --locked
cargo run -p aixr-graph --bin aixr -- devices --json
cargo run -p aixr-graph --bin aixr -- run crates/aixr-graph/fixtures/matmul_bias_relu.axt.json --device cpu --strict-device
cargo run -p aixr-graph --bin aixr -- verify crates/aixr-graph/fixtures/matmul_bias_relu.axt.json --candidate cpu --reference cpu-f64
cargo run -p aixr-formula -- 'x/(1+abs(x))' x=-2,-1,0,1,2 --direction x=1,1,1,1,1
```

The last example evaluates the known softsign function and its directional
derivative through AixrTensor CPU tensor operations. Its expected values are
[-2/3, -1/2, 0, 1/2, 2/3], and its derivative for a unit direction is
[1/9, 1/4, 1, 1/4, 1/9].

Other examples:

```sh
cargo run --release -p aixr-quant --example quant_audit
cargo run -p aixr-memory --example host_pool
cargo run --release -p aixr-nn --example train_xor -- ./xor.axnn
cargo run --release -p aixr-transformer --example train_context
cargo run --release -p aixr-spatial-sequence --example train_spatial_sequence
cargo run -p aixr-graph --bin aixr-quant-graph -- verify crates/aixr-graph/fixtures/packed_graph.axtq.json
cargo run -p aixr-opt-cli --bin aixr-optimize -- crates/aixr-graph/fixtures/matmul_bias_relu.axt.json --output optimized.axt.json
```

The training example uses a tiny synthetic XOR data set, not a benchmark of
large model training. The packed-weight audit measures storage and numerical
errors; it does not claim a speedup.

The Vulkan crate uses a real Vulkan loader and embedded validated compute
shaders. Its build and software-adapter validation are separate from physical
hardware qualification.

```sh
cargo test --locked -p aixr-vulkan
cargo run -p aixr-graph --features vulkan --bin aixr -- devices --json
cargo run -p aixr-graph --features vulkan --bin aixr -- run crates/aixr-graph/fixtures/matmul_bias_relu.axt.json --device vulkan:0 --strict-device
```

Use `--allow-software-vulkan` only when explicitly testing a software adapter,
such as Mesa Lavapipe. The expected graph output is a 2×2 tensor with elements
`[1, 4, 0, 0]`. Software adapter execution does not establish the performance
of a physical GPU.

See [development instructions](docs/DEVELOPMENT.md) for contribution and validation
requirements. Vulkan shader sources and regeneration instructions are included
in the backend crate.

## W16 native conformance

W16 adds native asynchronous Vulkan event graphs, common typed GPU Runtime
admission and exact signed I64, mapped staging and memory pressure, prepared
CPU tuning and fusion, standard tokenizer and Qwen2 compact execution,
rank-revealing native linear algebra, bounded managed training and CPU rank
collectives, checked formula/ONNX operators, and read-only foreign CPU
DLPack no-copy interop. See the [W16 milestone](docs/MILESTONE_16.md) and
[frozen acceptance record](docs/competitive-audit/qualification.json) for
exact verified scopes rather than full-framework or physical GPU claims.

## W17 native conformance

W17 extends the actual Runtime/C fence route, packed typed GPU storage,
dynamic mixed CPU execution, model families and K-block formats, bounded
paged prefix cache and ragged batch, typed/dynamic/control-flow ONNX, native
derivative/sparse graphs, compact CPU training, rank TCP loopback and
explicit CPU disk/recompute tiers. See [W17 milestone](docs/MILESTONE_17.md)
and [frozen acceptance record](docs/competitive-audit/qualification.json)
for native proof and remaining capability-specific gates.

## W18 native conformance

W18 extends native typed graph compilation, guarded optimization and
owned storage effects, shared CPU primitives and hierarchical kernels,
Vulkan integer/sparse execution and adaptive memory pools, dynamic ONNX,
calibrated GGUF conversion, mapped SafeTensors model loading, constrained
sampling and DLPack scalar/ownership interoperability. The integrated
native gates and 97/131 baseline-open acceptance entries are documented in
[W18 milestone](docs/MILESTONE_18.md) and the
[frozen acceptance record](docs/competitive-audit/qualification.json).
The bounded weighted engineering milestone exceeds half of the W15 open
index (857/1,354); physical accelerator and full production qualification
remain independent.

## W19 native conformance

W19 adds common typed CPU/Vulkan layout and provider regions, native
windowed device execution, vmap and shared parameter preprocessing,
native resource relocation/external memory, advanced model geometry and
low-bit formats, resident Vulkan models and training, and official
DLPack exchange with cross-ABI ownership. See
[W19 milestone](docs/MILESTONE_19.md),
[frozen acceptance record](docs/competitive-audit/qualification.json)
and the [separate expanded source audit](docs/competitive-audit/expanded-qualification-w19.json).
The original bounded weighted index is 1,116/1,354 (82.4%);
physical hardware and broader competitor scope remain independent.

## W20 actual native execution

W20 verifies actual pretrained model files, seven additional IQ formats, real vocabulary and chat framing, hybrid recurrent/attention state, continuous ragged inference, native expert placement, native typed F32 Vulkan and reverse-mode transformations, durable chunked storage and tuning, device profiling and independent Vulkan/ABI ownership. See [W20 milestone](docs/MILESTONE_20.md) and [expanded qualification](docs/competitive-audit/expanded-qualification-w20.json). Original initial-open weighted index: 1184/1,354 (87.4%); physical qualification remains separate.

## W21 broader native execution

[W21 milestone](docs/MILESTONE_21.md) includes native external provider ABI and mixed execution, native generated/recorded whole-model inference, real pretrained vision/prompt and learned predictor, grouped resident adapters, native F64 Vulkan, actual AVX512 compact dots, region bufferization and masked batching, native rank-group collectives and differentiable spatial resampling. First frozen index 1195/1,354 (88.3%), expanded 39/41; actual physical and remaining platform gates separate. [Additional ONNX audit](docs/competitive-audit/onnx-extension-w21.json).

## License

MIT. See [LICENSE](LICENSE).
