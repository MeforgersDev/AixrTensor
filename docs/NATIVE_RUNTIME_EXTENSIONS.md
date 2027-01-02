# Native runtime extensions

## Device execution
Typed stable TopK produces paired value and index tensors directly on Vulkan
for ten numeric data types. Dynamic ONNX K is checked before dispatch.
General compiled ONNX GPU graphs now support pairwise Einsum contractions via
native batched matrix multiplication, reshaping, permutation and broadcasting;
diagonal cases use native indexing. Unsupported operations reject explicitly.
Software Vulkan validation: 180 TopK cases (7,960 value/index scalars);
60 ONNX TopK cases (2,420 scalars); eight compiled Einsum cases.

A shared packed KV arena provides generation-checked page leases, immutable
shared pages, device-side page-table attention and reusable bounded storage.
630 independent F64 comparison values cover Q4/Q8 and widths 7, 33 and 65.
The arena is an explicit backend API; automatic model scheduler placement
is not yet provided by this API.

The layer tiering API stages linear-layer weights from bounded host/disk
storage to Vulkan, preserving intermediate device activations. Six layers
and three passes were compared against independent F64 outputs, with real
disk traffic and bounded device weight residency. Transformer-specific
integration remains separate.

## Training
The distributed device trainer stores trainable parameter and Adam moments
as local rank shards, allgathers a temporary model for native graph execution,
and uses sample-weighted reduce-scatter and transactional optimizer steps.
Two- and four-process software Vulkan fixtures checked 162 independent
parameter/moment values. Transfers use host staging; per-layer sharding and
physical peer-to-peer hardware qualification are not implied.

## Storage and import
Zarr v3 supports bounded native Rust zstd decoding and explicit level-one
encoding. Forty independent zstd CLI comparisons covered 3,179,360 bytes
with exact agreement. Other encoding levels are rejected, not silently
substituted. Cross-store bundle publication uses immutable objects and a
single coordinator compare-and-swap, supporting prepared recovery and
generation-bound snapshots. Sixteen actual mixed local/HTTP publication
generations were verified. Ordinary independently accessed object stores
do not acquire global transactions through this API.

The Windows external-weight reader uses handle-relative component opens,
rejects reparse points and hard links, and validates fixed local NTFS roots
and file identity. Windows compilation and test compilation passed; actual
Windows execution remains to be qualified. Existing Linux secure-reader
tests passed (4/4). The pipeline transport now explicitly normalizes accepted
and connected sockets to blocking mode; three Linux targeted tests passed.
The previous hosted Windows pipeline run failed with socket error 10054,
and this correction has not yet been verified on Windows.

## Qualification boundary
These are targeted feature-level tests, not a new full-workspace release
qualification. No physical-GPU performance claim follows from software
Vulkan tests. General graph fusion and dynamic loops, additional ONNX
operators, model-integrated global KV and offload, per-layer distributed
training, and full multimodal reference parity require further work.

## Compiled conditional and recurrent execution

The device graph executor now admits strict typed Select/Where,
concatenation and stack, and IEEE floating comparisons. Conditions are
packed Bool; branches retain exact raw values (including signed zeros and
NaN payloads). Shape and temporary allocation bounds are admitted before
dispatch. F64 elementary functions use bounded double-precision range
reduction and polynomial/series evaluation; no F32 conversion is used.

Actual software Vulkan: 4,114 independent IEEE comparison, selection and
join scalar checks, including packed-byte odd tails; 11,045 F64 elementary
function checks against Rust, maximum normal relative error 3.62e-16.
The strict compiled ONNX path ran 60 cubic/linear antialias Resize and
GRU/LSTM cases, 436 independent outputs, maximum absolute error 1.01e-7.
These are bounded same-input mathematical checks, not full ONNX parity.

## Shared model cache arena

Model sessions, grouped requests and the continuous scheduler can use a
caller-admitted shared packed KV arena. Page leases are immutable and
generation-bound; full prefix pages are shared, tail updates are
copy-on-write, and allocation failure leaves committed request state
unchanged. Session allocation charges refer to leased fixed slots;
arena statistics report the globally reserved backing separately.
Packed snapshots are interoperable with the ordinary paged-cache path,
and preserve exact encoded bytes. The explicit arena is bounded; tail
copies remain device-side rather than using a physical peer-to-peer or
in-place append claim.

Actual software Vulkan Q4/Q8 model validation: 702 independent and grouped
logit comparisons, maximum absolute error 1.54e-7, exact snapshot/replay,
allocation exhaustion rollback and slot reclamation. An additional two
independent greedy requests per format ran through continuous scheduling,
with independent F64 token oracles and all page leases reclaimed.

## Pointwise region compilation and native control flow

An opt-in strict F32 GPU region compiler lowers connected pointwise SSA
subgraphs (up to 16 operations and three broadcast inputs) to a single
native register-based shader. Exported or externally consumed
intermediates are never eliminated; unsupported patterns retain ordinary
native Vulkan dispatches. All shape/SSA/descriptor/budget admission
occurs before execution. 2,144 independent scalar checks matched the
unfused native path exactly, and 57 actual dispatches were avoided.
The ONNX entry point additionally verified a four-node graph using one
dispatch with exact unfused result parity.

The bounded ONNX opset-13 regional If/Loop execution path now accepts
device tensors directly. Both branches and loop bodies are preflighted,
numerical carries stay resident, and only scalar conditions/trip counts
and checked arithmetic statuses return to host. Forty-eight dynamic
nested paths gave 96 exact I64 values including values above 2^53;
12 F32 dynamic loop cases gave 204 exact carry scalars. This is the
existing single-carried-state regional profile, not arbitrary ONNX
multi-output control-flow coverage.

## Transformer weight tiering

The model can be uploaded with all transformer-layer projections held
in a bounded host/disk tier as their canonical encoded matrix bytes.
The embedding, output head, small bias/norm vectors and rotary tables
remain resident; a serialized staging lease acquires exactly one
projection at a time, runs the original native matrix kernel, and
releases it before another projection is acquired. Grouped requests use
the same path. Both the configured logical staging bound and the
observed native allocation size are checked. This is projection-granular
tiering, not device-direct storage or asynchronous DMA.

Two small actual software Vulkan transformer fixtures (dense and mixed
F32/F16/BF16) verified 234 independent F64 outputs, max absolute error
1.83e-7, exact ordinary native output parity for single requests and
actual grouped execution. Measured persistent model device allocation
was 1,056/4,896 bytes and 912/4,432 bytes respectively compared with
fully resident models. Each fixture recorded 140 real disk reads and
384-byte peak staged projection allocation. These measurements are
fixture-specific, not large-model memory or throughput claims.

## Image profile and Idefics3 image-island template

The native preprocessing library now provides separable linear, cubic
and Lanczos-3 antialias resizing with 22-bit normalized coefficients,
horizontal-then-vertical RGB u8 rounding and checked working-memory
limits. The older clamped bilinear API remains unchanged. Thirty-six
independent Pillow 13.0.0 explicit two-pass fixtures matched all 14,499
RGB output bytes exactly; constant-colour tiling and budget rejection
were tested. The two-pass reference is intentional: recent Pillow
one-call resize can choose vertical-first, unlike the pinned MTMD
profile (llama.cpp 7b4e98e2c4df963fdcaed2dacd6cbd200a3d1ed1,
tools/mtmd/mtmd-image.cpp).

The Idefics3 template resolves actual GPT2 GGUF special-label and
newline token IDs, checks all grid positions, orders local row-major
tiles before the overview, and builds exact media marker runs.
The same pinned SmolVLM-256M-Instruct-Q8_0 text checkpoint and actual
independent MTMD output verified 134 image-island token/marker items
exactly, including 128 projected-vector positions. This closes the
tested token-ordering contract, not the previously rejected independent
pretrained image projection and decoder numerical gates.

## Numcodecs LZ4 extension

The Zarr v3 metadata parser now supports the registered
`numcodecs.lz4` bytes codec with explicit acceleration. Native Rust
encodes and decodes the size-prefixed raw LZ4 block format with checked
literal lengths, backward offsets, terminal sequences and exact declared
output extent. No system compression library is needed by the runtime.
The independent optional C reference uses the actual system liblz4.
Thirty-six bidirectional cases across compressible, mixed and random
inputs matched all 2,411,736 bytes, including lengths around the 64 KiB
offset window and 128 KiB chunk boundary. Malformed/truncated metadata
and blocks are rejected.

Wire references: [Numcodecs LZ4 size prefix](https://numcodecs.readthedocs.io/en/v0.13.0/lz4.html),
[Zarr v3 registration](https://zarr.readthedocs.io/en/latest/user-guide/config/),
[LZ4 block specification](https://github.com/lz4/lz4/blob/v1.9.4/doc/lz4_Block_format.md).

## Layer-granular distributed GPU training

The compiled GPU trainer exposes explicit seeded vector-Jacobian
products with ordered resident input adjoints. A layered sharded trainer
accepts a sequence of compatible single-input compiled graphs. Each
rank gathers only one layer during forward, releases it, independently
regathers during reverse-mode differentiation and reduce-scatters
parameter gradients immediately. Intermediate activations and input
adjoints stay on the selected device. Optimizer state is owned by the
rank's local shard; sample-weighted global clipping and all-layer
candidate consensus precede transaction publication. Host staging is
explicit; this is not direct GPU peer-to-peer transport or arbitrary
cross-layer graph scheduling.

Actual two- and four-OS-process software Vulkan training of two
different compiled layers checked 306 independent F64 parameter and
moment values over three steps per world. The inactive last rank
participated in communication; a malformed rank input globally rejected
the step without mutation. Four layer gathers and two reductions were
observed per successful step, with only one gathered layer at a time.

## Additional typed ONNX operators

Gemm with transpose/scaling/broadcast bias, stable Softmax/LogSoftmax,
F32 opset-17+ LayerNormalization (including optional mean/inverse
standard deviation outputs), and runtime scalar Clip bounds are
explicitly lowered into native typed graph operations. Nine actual
software Vulkan fixtures gave 216 independent oracle values and 216
same-file official ONNX Runtime 1.22.0 comparison values, maximum
absolute error 3.22e-7. LayerNormalization other stash types and
unrestricted operator/opset parity are not implied.

## Forward spatial and channel operators

The typed ONNX importer now lowers grouped rank-1/2/3 Conv to native
per-group im2col gathers and matrix multiplication, sharing patches across
output channels. Explicit and SAME/VALID padding, strides, dilation and
runtime weights/bias are admitted with checked workspace. AveragePool,
MaxPool (row-major stable argmax), GlobalAveragePool and GlobalMaxPool,
and dynamic Pad (constant, edge, reflect, wrap; axis subset and signed crops)
also execute on the selected strict native Vulkan device. BatchNormalization
inference and opset-15+ training, including updated running statistics, and
InstanceNormalization use native two-pass population statistics. Current
profiles require nonempty spatial dimensions, equal floating parameter
dtype for normalization, and row-major MaxPool storage order. Pad admits
I64 metadata and nonempty cropped extents. No CPU numerical fallback.

Compared on Mesa software Vulkan to independent Rust/F64 references:
5,632 Conv/pooling outputs across 51 cases, 117 exact dynamic Pad I64
outputs, 168 MaxPool/GlobalPool values and indices, and 414 channel
normalization scalars. ONNX Runtime 1.22.0 independently checked 5,072
same-schema Conv/pooling outputs, plus 560 equivalent explicit-padding
outputs: it rejects the original dilated SAME operator profile, so these
560 are not same-schema parity. Pad 117, pool indices/global 168 and
normalization 414 same-schema outputs matched. Max error in floating spatial
comparison 6.30e-8 and normalization 4.77e-7. Schema references:
[Conv](https://onnx.ai/onnx/operators/onnx__Conv.html),
[AveragePool](https://onnx.ai/onnx/operators/onnx__AveragePool.html),
[Pad](https://onnx.ai/onnx/operators/onnx__Pad.html),
[BatchNormalization](https://onnx.ai/onnx/operators/onnx__BatchNormalization.html).
These are software-device results, not a physical GPU performance claim.

## Explicit packed activation and layer-major prefill

Q8_0 × Q8_0 projection uses independent 32-element activation blocks,
binary16 scales and signed integer dot products. The selectable scalar
nearest-away policy does not change the default F32 activation path.
27 independent batch/matrix geometries, 540 F64 mathematical values and
540 actual same-input pinned GGML graph values passed (6.13e-5 maximum
absolute difference); activation tile partitioning is exactly invariant.

`Session::append_positioned_layer_major` stages a causal same-sequence
text/media chunk, projects all its rows per layer, and only exposes earlier
KV positions to each query. Atomic COW publication preserves prior pages
on failure/cancellation. 2,808 exact old sequential outputs, exact KV
snapshots, continuation parity and rollback on quota/invalid input/late
cancellation passed. On the actual pretrained 138-position SmolVLM prepared
input, five chunk calls ran 211 weight projections each versus 211 per
token in standard sequential execution. This is a dispatch-geometry
comparison, not wall-clock benchmark or external numerical acceptance.

Optional vision Q8_0 activation and binary16 intermediate policies preserve
the original F32 default. The actual same-file external original-image
projection remains partial: Q8 alone max 1.40421/relative L2 .0316415;
Q8+binary16 patch/KV/GELU max 1.33601/.0310242, both exceed the unchanged
1.25 maximum limit. Independent actual external traces showed half patch
inputs improve first patch max error from 2.16849e-4 to 1.43051e-6;
relative first-layer output from .004986 to .0007973. The difference
accumulates across quantized layers. External upstream vision flash-enabled
versus disabled on identical image itself differs by max 1.27307/relative
L2 .032331, a separate precision profile. Layer-major Q8 external-fed
decoder logits remain rejected (max .93214029/relative L2 .07183578 vs
unchanged .75/.04). No full external vision/text parity is claimed.

## Blosc container

Zarr v3 Blosc version-2 supports plain copies, byte-shuffle and bit-shuffle,
split and non-split LZ4/LZ4HC/Zstandard reading, including out-of-order
physical block offsets produced by threaded encoders. Writer supports level
0 memcpy for these formats and level 1 LZ4/Zstd; other writer levels and
LZ4HC encoding reject explicitly. Rust validates exact physical block
coverage, declared size, shuffle and compressor, and bounded allocation.
The native codec links no C runtime. Actual independent C-Blosc 1.21.5:
324 encoding/decoding directions and 16,267,635 exact bytes, including 81
genuinely compressed external chunks, across byte/bit/no shuffle and three
typesizes. Reference: [Zarr v3 Blosc](https://zarr-specs.readthedocs.io/en/latest/v3/codecs/blosc/),
[C-Blosc 1.21.6 format implementation](https://github.com/Blosc/c-blosc/tree/v1.21.6).

### Fused eight-lane Q8 activation precision

The packed activation API also exposes nearest-even rounding with a fixed
eight-lane FMA accumulation and horizontal reduction. The portable form
and the AVX2/FMA form have the same numerical operation order; selection
is based on runtime host features, with an explicit portable option.
The independent signed four-product test exercises 32,768 lane updates
with exact matching binary32 bits. On the pinned actual AVX2 GGML direct
quantize/dot entry points, 540 same-input results matched bit for bit
across 27 matrix/batch geometries. This is a kernel-level equivalence
result, not full-model equivalence.

On this cloud CPU, an isolated 524,288-update microbenchmark with five
alternating measurements gave median 17.184 ms portable and 2.669 ms
AVX2/FMA, identical final bits. This approximately 6.4× ratio is specific
to the lane-update microbenchmark, not a model throughput or physical
accelerator claim. The original 138-position external-fed text
comparison with the fused Q8 policy remains rejected
(max .95672870, relative L2 .06617674), despite bit-exact direct dots.

With the fused Q8 policy, binary16 intermediate vision path and the actual
same-file image checkpoint, the first 36,864 external-original projection
values gave max error 1.32992935 and relative L2 .02916817. The unchanged
1.25 maximum-absolute tolerance still rejects this result. Neither the
fused arithmetic nor the optional intermediate precision establishes
full external model equivalence.

### Native linear Resize compatibility

The original opset-13 nearest Resize/Split conformance gate now also
checks the previously rejected linear Resize geometry (3×4→5×7).
On the real software Vulkan adapter, 17 nearest/Split reference cases
produced 572 exact values. The 35 linear values also agreed with
ONNX Runtime 1.22.0 and the independent clamped half-pixel formula
within 2e-6; the combined execution recorded 58 native dispatches and
no fallback. A separate supported Add followed by unsupported F64
Sin still rejects before any device traffic, while CPU and ORT produce
identical outputs. This retains the strict preflight contract.

Previously unsupported typed graph Select and Concat cases are now
positive strict-native regressions: six independently expected I32
Select values and twelve exact I32 Concat values (including values
outside exact F32 integer range). The original F64 Tanh/Sigmoid
test also compares ten outputs to independent scalar formulas,
with 2e-14 absolute tolerance on devices advertising the required
capabilities. The separate unsupported Sin/dead-node, CPU-only
formula, capability and memory-budget preflight gates remain enforced.

The same Concat admission is tested through the asynchronous runtime:
twelve exact I32 outputs, five actual native dispatches, no fallback.
The cancellation, retry, context accounting and dead unsupported Sin
preflight checks remain in the original runtime regression.

## Integrated native conformance

The implementation above was tested with Rust 1.101.0 and Mesa
25.0.7 llvmpipe (software CPU Vulkan, not physical GPU certification).
The all-feature workspace suite passed 1,411 regular tests; subsequent
changes were confined to ignored Vulkan regression tests and this
report. The default workspace passed 1,394 regular tests. The
all-feature release build, all-feature all-target Clippy on the
implementation and targeted Clippy for the revised test crates passed.

Dedicated native test gates:

- Vulkan backend: 200/200.
- Typed Vulkan graph: 22/22; ONNX typed GPU: 13/13.
- Spatial/affine/broadcast/async/fence/views/session/identity graphs:
  22/22; quantized graph suite: 6/6 (includes regular tests).
- Runtime: 17 distinct native tests, with the original Concat
  unsupported expectation replaced by the positive regression above
  and the genuinely unsupported preflight retained.
- Resident model and layer offload: 14/14; recorded decoder: 1/1.
- Distributed sharded-device parent tests: 2/2, launching the
  actual isolated child rank processes; direct child entry points
  require the parent-provided environment, so the command filters
  on `actual_gpu`. Resident Vulkan training: 5/5.
- Pipeline suite: 87/87 including regular tests and separate native
  software Vulkan/provider cases; the optional actual ORT provider
  comparison is run separately.
- Eight native C ABI harnesses and three additional Vulkan C
  harness entry points passed, including typed I64 and fence
  callbacks. Shader checksums and 53 embedded SPIR-V module
  validations passed.

No physical GPU throughput, Windows final qualification, or full
multimodal reference equivalence is asserted here. The independent
pretrained multimodal threshold remains unmet as documented above.

The separately executed pinned ONNX Runtime 1.22.0 provider comparison
also passed: twelve mixed-provider runs, 228 exact scalar outputs.

### Explicit RMS reduction arithmetic

The compact decoder now exposes `RmsReduction::RoundedSquaresF64` for
native affine RMS normalization and layer-major prefill. F32 products
are rounded before summation in F64; the mean is rounded to F32 before
epsilon, square root, and the affine multiplication. The existing
sequential F32 policy remains the default. Input geometry, epsilon,
nonfinite intermediates and output are checked.

The independent GGML CPU graph runner at pinned llama.cpp
`7b4e98e2c4df963fdcaed2dacd6cbd200a3d1ed1` uses actual
`ggml_rms_norm` and `ggml_mul`. Across 168 cases (14 widths, three
epsilon values, four input distributions), all 29,100 wide-mode F32
outputs match bit for bit; the sequential policy matches 7,716 of
these bits. The independent runner and exact comparison test are in
`crates/aixr-compact-decoder/tests/reference/run_rms_reference.sh`.
The native layer-major test additionally checks wide-policy causal
partition invariance and exact cache snapshots without changing the
existing default-policy golden results.

The full original pretrained text comparison is still not qualified:
a wide-sum diagnostic with the fused Q8 policy gave max error
1.14932919 and relative L2 .07586166 (unchanged caps .75/.04).
An external callback trace reproduced the original reference artifact
byte for byte. In its first two text positions, two of 1,152 initial
normalized activation quantization codes differed before projection;
the first 64 media positions had zero changed codes and exact first
Q/K/V projection bits. Later normalized and projected values diverged.
Using the actual external dot/softmax/SwiGLU routines in an isolated
diagnostic, with a rotary recurrence and wide RMS, still yielded max
.95704818 and relative L2 .06351971. No external runtime dependency or
threshold adjustment was introduced.

### Platform conformance

A hosted Windows run passed 1,351 regular CPU tests before encountering
platform-specific lint. The separate Unix/non-Unix checkpoint directory
sync and activation-directory creation paths retain their original
semantics and pass strict Windows-target workspace lint. Non-Unix
durable directory sync remains explicitly unqualified. A subsequent
Windows run exposed an intermittent HTTP test-fixture socket mode:
the accepted connection must be explicitly blocking before installing
blocking read/write timeouts. A forced-inherited-nonblocking regression
reproduced `WouldBlock` before this correction and passes afterwards.
All eleven KV tests and twenty repetitions of actual HTTP cache
coalescing passed on Linux; the Windows-target strict lint passed.
Final hosted Windows completion remains a separate gate.

### Fixed FMA reference profile and exact sequential multimodal decoder

The compact decoder now offers explicit recurrent F32 angle arithmetic
with fused rotary products and a bounded scalar Rust fixed-FMA CPU
profile. It uses 32 independent FMA accumulation lanes with a defined
reduction tree, 256-position padded causal probability rows, a binary32
range-reduced exponential approximation, F64 summation of eight-lane
probability groups, and native SwiGLU. The profile rejects incompatible
head/feed-forward geometry and accounts for **padded** value dot work
and temporary rows in its admission budgets; ordinary execution is
unchanged. The Rust implementation does not link GGML or llama.cpp.
The compatibility coefficients and source attribution retain the
upstream MIT notice in `crates/aixr-compact-decoder/LICENSE-GGML-REFERENCE`.

Independent reference tests at the same pinned llama.cpp revision use
its actual CPU AVX2/FMA routines, not an AixrTensor-generated oracle:
84 cases, 28 exact dot results, 10,496 exact softmax values, and 10,496
exact SwiGLU values. The actual SmolVLM rotary trace and a separate
synthetic GGML RoPE graph fixture each matched 105,984 F32 outputs
bit for bit. The rotary and RMS profile can also be selected separately.
Reference fixture command:
`crates/aixr-compact-decoder/tests/reference/run_fma32_reference.sh`.

On the earlier original 512×512 image fixture, the prepared external
reference artifact (SHA-256
`092364b59753f889218dc8a88f679c089481ab627ebaf18b90222c7385eeb917`)
was reproduced byte for byte with the text callback instrumentation.
The actual external sequential decoder reference preserves the same
128 image vectors and 138 total positions; the regenerated sequential
artifact SHA-256 is
`41499435090126c3559f92517d24d16b8aa31ff5df734e7f34e62b7b8312baad`.
The new native reference arithmetic yields all 49,280 logits with zero
maximum absolute error and zero relative L2 error against the actual
one-position-at-a-time external F32-KV/no-flash decoder. The strict
sequential example also checks exact F32 bits, distinct from the
existing tolerance-based batched comparison. Reproduce with
`crates/aixr-compact-decoder/tests/reference/run_mtmd_sequential_reference.sh`.

This result qualifies the original external **prepared embedding →
native causal decoder** path against the explicit sequential reference.
The external reference itself changes logits when executing the same
prepared positions in its batched profile (max difference 1.01792789,
relative L2 .07578875). The original batched reference gate and the
independently native original-image vision projection gate remain open;
neither is relabeled as a passing exact sequential comparison.

Final exact native sequential gate: **49,280/49,280 binary32 logits**
matched; the executable's dynamic linkage contains only the standard
system libraries, not GGML or llama.cpp. The revised compact decoder
all-feature test suite passed 74 regular tests, with independent
reference-math gates passed separately. Strict Clippy passed on Linux
and the Windows MSVC target; the fixed-profile prefill regression also
checks exact one-position partition parity, cache snapshots, padded
dot-term accounting and transactional quota rejection.

## Public Rust entry point and spectral linear algebra

The `aixr-tensor` crate exposes the original native tensor types and
feature-selected subsystems through a single dependency. Its default math
profile includes linear algebra, signal, sparse, formula, quantization,
precision and CPU kernels; graph, runtime, model, training, and Vulkan
families are independently selectable. The compile-time feature report is
not a runtime device probe.

Real symmetric F64 eigendecomposition uses bounded cyclic Jacobi similarity
rotations on a scaled matrix. Batched trailing square matrices retain their
leading shape and support explicit total work, matrix and element budgets.
The SVD implementation materializes the tolerance-truncated pseudoinverse
without normal equations. Spectral reconstruction, PSD square root and
strict SPD inverse square root use the computed eigenbasis. These are native
dense CPU algorithms; no nonsymmetric eigensolver, sparse factorization,
GPU acceleration or uniform relative accuracy for near-zero eigenvalues is
asserted.

## Explicit vision arithmetic

SigLIP vision execution supports opt-in rounded-F32, fixed-eight-lane
normalization and a fixed-FMA bidirectional attention profile. The former
rounds the wide mean sum, centered values and squared group reductions at
specified F32 boundaries; the latter uses fixed 32-lane dot products and
padded masked softmax with real value-column products. Attention padding is
admitted in the aggregate work bound and unsupported head widths reject
before image projection. Defaults are unchanged. The fixed attention path
also checks cancellation between query rows.

These arithmetic options are independently selectable, including with the
existing binary16 intermediate and packed activation policies. The
normalization rounding contract was derived from the contiguous F32 norm
and AVX2 centered variance in pinned GGML
`7b4e98e2c4df963fdcaed2dacd6cbd200a3d1ed1`. The fixed attention profile is
not a claim of parity with the external flash-attention implementation.
The original full-image and batched-logit comparison thresholds remain
unchanged. The new explicit example modes
`--vision-only-q8-fused-f16-rounded-norm` and
`--vision-only-q8-fused-f16-fixed-attention` expose the candidates to the
same original-image reference gate.

## Native prefix scans and triangular masks

The CPU tensor API exposes `ops::cumulative_sum` and `ops::triangular` for
F32/F64, and integer tensors expose cumulative sums with checked, wrapping,
or saturating arithmetic. Triangular masks also support typed Boolean
and integer values. Produced tensors retain logical view order; excluded
float lanes use positive zero and retained lanes preserve their bit patterns.
Scans run in linear logical element work, including reverse and exclusive
directions. Exclusive checked scans do not evaluate an unused final sum.

The typed graph and ONNX importer admit dynamic scalar `CumSum` axes
(I32/I64, including negative axes) and `Trilu` I64 diagonal offsets
(opset 14+, default upper/main diagonal). The data shape remains unchanged;
dynamic scalar values do not require a new compiled plan. Strict Vulkan
executes both operators through native device shaders. Triangular
masking preserves packed integer and IEEE payload bits. Cumulative sums use
a sequential recurrence per independent axis lane, with the scalar axis
consumed on-device and a four-byte validation status readback. Integer
overflow policies are explicit; floating arithmetic uses native F32/F64,
with F64 requiring shaderFloat64. Empty scans still validate the axis on-device
using one scratch word. Nonempty scan lanes are bounded to 65,536 elements;
unsupported profiles reject before upload. Graph vmap supports shared scalar
axes and
diagonal offsets, preserving all leading mapped dimensions and rejecting
per-lane scalar parameters. No implicit device fallback is introduced.

## Native categorical encoding

One-hot encoding is available as the bounded `aixr_core::ops::one_hot` /
`one_hot_values` API, as a typed integer/Boolean payload operation, and as
`Op::OneHot` in typed graphs. The inserted class axis may be at any output
position; a scalar index, empty index tensor, negative index within the
class range, and an arbitrary out-of-range index have defined semantics.
Values are copied from the two-element [off, on] payload without conversion.
The positive depth and allocation size are checked before allocating.
Mapped graphs support a shared payload with the class axis shifted past
the leading mapped dimension.

ONNX OneHot accepts I32/I64/U8 index tensors and scalar or one-element I32/I64
depth (including an external runtime depth). The depth participates in the
shape-plan key; a stale shape-only specialization cannot be exported from a
value-dependent model. Supported payloads are F32/F64, I32/I64, U8 and Bool.
Other ONNX numeric index/depth types and string/complex payloads are not
admitted by this profile. Strict Vulkan runs one native dispatch with
resident indices and payload, bounded address geometry, and exact payload
bit selection; there is no CPU mask or host tensor readback.

## Native scalar range generation

The bounded signed integer Range profile computes the element count in
wide integer arithmetic, including opposite I64 extrema and a minimum
negative step. It generates I32/I64 values without intermediate overflow.
The typed graph checks the actual scalar-derived length against the
specialized output. Native Vulkan independently validates the length using
two-word distance and product arithmetic before writing resident values.
Zero-length ranges still issue a small device validation dispatch.

The finite F32/F64 profile uses source-precision subtraction, widened
shape division, and ordered source-precision additions matching the
ONNX Runtime 1.22 CPU reference profile. Nonfinite endpoints, zero delta,
unrepresentable counts, and over-budget output are rejected before
allocation. All three scalar bit patterns guard shape specialization in
both native CPU and Vulkan execution. The device implementation uses a
bounded serial recurrence (up to 65,536 elements); binary64 requires
advertised shaderFloat64. It uses the device scalar values after validating
their exact bits, without host tensor generation. The reference arithmetic
is intentionally not a parallel approximate range kernel.

ONNX Range supports scalar I32/I64/F32/F64 inputs in this typed dialect,
and caches plans by the scalar metadata, not solely their shapes. Shared
scalar Range can be broadcast through vmap without per-sample graph
execution. ONNX I16 Range is not admitted by this typed graph dialect.

### Runtime-sized ONNX selection

The native CPU typed session admits `NonZero` and `Compress` using
the actual input cardinality, with exact-size output and no padded values.
Graphs containing these operators can continue through supported typed
operators at their concrete runtime output shapes. The session revalidates
declared dimensions and cumulative byte, node, edge and scalar-work limits;
it does not export an unguarded static graph or retain stale plans.
Binary identity/selection preserves the six represented dtype payloads,
including IEEE signed zeros and NaN bits. Scalar NonZero follows ONNX's
`[0, count]` shape rather than ONNX Runtime 1.22's scalar-specific
`[1, count]` implementation. ONNX Runtime 1.22 does not register F64
NonZero, so F64 uses independent coordinate checks instead.

The strict native Vulkan backend provides resident `typed_nonzero` and
`typed_compress`, with one device count dispatch, a four-byte cardinality
readback and a separate device output dispatch (omitted for empty output).
The count and ordered gather profile is bounded to 65,536 elements;
no CPU tensor scan or fallback is used. The ONNX
`run_selection_vulkan_binary` route now accepts composed graphs with
explicit resident-byte limits. Dynamic results remain native; subsequent
supported ordinary nodes lower against the concrete device shapes and run
through `execute_vulkan_resident`. Exact binary I/O occurs at explicit
boundaries only, and last-use retirement releases intermediate leases.
Dynamic metadata is admitted from initial inputs, initializers, and
compiler-known Shape values; arbitrary computed shape tensors are rejected
rather than downloaded implicitly. The static graph route still rejects
data-dependent selection, since static admission cannot predict cardinality.
These are bounded device functionality profiles, not throughput or
physical GPU qualification claims.


### Packed CPU panels and compact batch execution

The core matmul now selects bounded two-level packed A/B cache panels for
substantial SIMD-suitable contractions, in addition to the earlier direct
register tiles. It borrows checked physical views (including transposed,
sliced, and stride-zero batch axes) without full dense materialization,
packs only active cache panels, and preserves ascending K order with
separate native multiply/add. AVX2/AVX-512 partial rows/columns use
initialized padding and bounded output copies. Scratch failure selects the
ordered direct path. The previous small/contiguous entry remains available.
The shape threshold is an initial routing heuristic, not a measured
performance guarantee.

Compact GGUF default F32 projection now reuses a bounded transposed batch
activation panel across decoded weight rows, preserving exact scalar
rounding, with a 2 MiB scratch cap and direct fallback. Explicit Q8
activation policies also support Q4_0 signed weights; the optimized integer
dot widens signed bytes before accumulation, without saturating pairwise
products. Existing model policy selection is unchanged. Full comparative
performance and physical hardware validation are separate from feature
implementation.
