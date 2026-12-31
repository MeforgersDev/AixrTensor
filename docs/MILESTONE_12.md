# Extended native math and asynchronous execution

This milestone extends the existing Rust workspace rather than creating
separate wrappers. Integer matmul handles vector and broadcast batch forms
using explicit per-product and ordered accumulation overflow semantics.
Selected-axis reductions, logical concatenation and stack, Bool comparisons
and slicing execute through the typed graph/session and native C interface.
A C ABI test keeps an I64 value above the exact F64 integer range intact.

Native Vulkan now provides stable last-axis LogSumExp and optional resident
affine LayerNorm/RMSNorm. All 44 static graph operation names have some
strict Vulkan lowering; the static catalog remains shape-, layout-, dtype-
and capability-constrained. This is not arbitrary graph compatibility.
Four-dispatch affine graph output is compared against independent CPU math
with 96 bytes of input/weight upload. Physical GPU NOT_RUN.

The explicit placement runtime now admits bounded pipeline jobs into a
persistent dispatcher, retains completed results under a budget, and exposes
cancel/wait/release, with queued cancellation and actual running completion
accounting. Cancellation is cooperative, not device interruption.
The persistent typed CPU C interface similarly permits concurrent callers
without retaining the global registry lock during execution.

Native graph differentiation lowers 37 static operations through the existing
Tape, including grouped/dilated convolution, pooling and masked batched
attention. Independent finite differences and exact training replay are
tested on small native fixtures, not broad external-model training.

The native text C ABI owns model bytes, scopes sessions to persistent
model workers and exposes copied logits/tokens and data-only replay
checkpoints. This does not claim binary compatibility with external model
state or external sequence equivalence.

## Integrated qualification

Linux workspace default tests: 673/673. All-feature ordinary tests: 701/701,
with 94 explicit Vulkan cases separately executed on Mesa llvmpipe
(60 backend, 18 graph, 8 runtime and 8 pipeline). All 94 passed. Shader
hashes and all 18 SPIR-V modules validated for Vulkan 1.1. Full all-feature
release build and strict default/all-feature Clippy passed. Format check,
native typed graph C/pthread and native text C ABI release harnesses
passed; the text harness compares all 259 logits bit-for-bit.
Physical accelerator execution remains NOT_RUN.

Inventory: 97,597 raw Rust/GLSL lines (64,316 source/non-test and 33,281
test-file lines), approximately 92,866 excluding blanks/comment-prefixes,
plus 1,850 C/header lines. There are 48 workspace crates. No generated
binary or third-party source contributes to these source-line counts.
