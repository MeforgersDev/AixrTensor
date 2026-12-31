# Typed native graphs, explicit device partition and broader Vulkan dispatch

The float graph capability registry now exposes native/lowered F32 support at
the shape level for 43 of 44 schema operations. LogSumExp remains explicitly
unsupported until a stable native device kernel is integrated. Supported
rows still have shape/work/adapter constraints (for example equal leading
dimensions for matmul, no affine device normalization yet). This is a
strict graph preflight catalog, not universal hardware qualification.

A separate typed native CPU graph now dispatches actual F32/F64/I32/I64/U8/
Bool storage with explicit casts and integer overflow policy. A validated
immutable graph can be retained and repeatedly invoked using a persistent
bounded worker session. Exact I64 values beyond 2^53 and Bool outputs
remain typed through JSON/CLI and separate native C ABI. Queue and logical
payload bounds are enforced; cancelled or failed jobs return no outputs.
Native typed graph and tensor C harnesses use exact owned handles and output
arrays, and actual ORT external fixtures matched six dtype representations
(24 values) and typed graph Add/Greater (eight values). These are actual
native interoperability scopes, not broad ORT operator equivalence.

Explicit heterogeneous pipelines partition a validated static graph under
CPU-only, strict Vulkan, or user-authorized CPU/Vulkan placement policies.
Topological order, bindings, requested values and logical host boundaries
remain explicit; stage execution uses real native CPU and persistent
Vulkan session APIs. The actual unsplit-to-partitioned CPU→Vulkan→CPU
fixture matches independent F64 outputs; boundary estimate32 B equals
logical staged bindings, first24 B GPU upload, second16 B, and 16 B actual
GPU readback each. No hidden fallback or peer-to-peer transport claim.
A failed late stage does not publish partial final results.

The Vulkan backend now executes Maximum, Minimum, Equal, Greater, SiLU,
Clamp, grouped/depthwise Conv2D, MaxPool and AvgPool directly on resident
software Vulkan buffers. Extensive raw F32 edge cross-products, independent
F64/CPU spatial math, padding/dilation/stride and actual shader dispatch
are tested. Native graph lowering runs these kernels with bounded
coordinate/tap preflight and exact output shape checks. Shader integrity
and driver-specific work/storage limits remain separate gates.

Graph reverse mode now lowers 33 admitted operations directly into native
Tape, with independent fanout/broadcast/matmul finite differences and
exact optimizer checkpoint resume. The native regression training example
achieved MSE 11 → 4.149520576926e-20 over 100 SGD steps; this is a small
native synthetic model, not general model training.

The text session serializes versioned data-only model-fingerprinted token
history plus optional explicit sampler configuration and RNG state. At
restore it replays/validates tokens and reconstructs native KV state.
Greedy v1 bytes remain compatible; deterministic native temperature/top-k/
top-p uses SplitMix64, 1,000 independent categorical draws matched exactly,
and separate-process sampled checkpoint/resume matches uninterrupted
generation. This is not an external KV serialization format or broad
Llama tokenizer/model/sampler equivalence.

See [REFERENCE_PARITY.md](REFERENCE_PARITY.md) and per-module verified
source/test reports. Physical GPU, native asynchronous device submission,
arbitrary graph/provider/model operators and performance parity remain
separate qualification targets. No native engine depends on external
framework runtime code.

W11 CI harnesses invoke Bash explicitly and resolve their default output
from the workspace target. The pipeline gate discovers and requires the
actual software adapter UUID before dispatch.

## Integrated qualification

On the Linux build host, default tests passed 639/639, all-feature tests
passed 666/666 (86 explicit Vulkan cases excluded from this count).
The explicit Mesa llvmpipe software-device gates passed 86/86: backend 55,
graph 17, runtime 8, heterogeneous pipeline 6. Seventeen SPIR-V modules
passed hash and Vulkan 1.1 validation. Full workspace all-feature release
build, strict default/all-feature Clippy, rustfmt, and two actual native
typed C release harnesses passed. Physical GPU qualification is NOT_RUN.

Inventory: 92,244 Rust/GLSL lines (61,496 source/non-test, 30,748 test-file
lines; approximately 87,653 excluding blanks/comment-prefixes), plus 1,658
C/header lines. These are engineering inventory, not completion evidence.
