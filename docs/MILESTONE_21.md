# W21 — expanded native execution and actual external qualification

Base commit `cc8bb6fc72c8fa7409595186a924d66cca1e2663` (W20).
All changes are original native Rust/C/GLSL implementations and bounded
tests. Actual external runtimes and pinned licensed model assets are
optional reproducible reference inputs, not vendored runtime code or
weights. No Python build, runtime or validation dependency.

## Native capabilities and actual evidence

| Capability | W21 results and separate boundaries | Evidence |
|---|---|---|
| External providers and layout | Versioned explicit native C plugin registration, shape/capability requery, factory lease/unload guards, actual independent 8,568 plugin scalars; CPU/Vulkan NHWC rewrite and second pass, 14,780 nested layout oracle cases/273 actual remap values, 78 integer +78 scaled native ancillary checks. Actual fresh-process graph/heterogeneous plugin→device→CPU→plugin partition; 16 fanout cases 366 exact, 4,392 host boundary B, 2,928 actual GPU upload/readback, no retry on runtime failure. Software telemetry with actual counter provenance, old-context lease invalidation; physical sensors not qualified. | [Providers](W21_NATIVE_PROVIDERS.md), [mixed regions](W21_MIXED_NATIVE_PROVIDERS.md) |
| Native compiler | Explicit masked transformed DAG and selected lazy branch groups, actual CPU and software GPU per-lane error tensors; actual same-file original generated/native ONNX importer and ORT 24 cases/1,935 exact scalars each. Global alias-sensitive region bufferization, 400 randomized native version DAGs/27,952 exact values, 7,200 native adds, selective inherited copy 180,400 B vs full-copy 957,888 B, actual allocation identity and call-context effects; 126 additional signed-stride affine fixtures. Cycle-safe block search and native merged/partial execution with verified independent output. | [Functional/memory compiler](W21_FUNCTIONAL_MEMORY_COMPILER.md) |
| Generated native executable | Actual generated typed GLSL→SPIR-V compiler, actual separate process cached artifact/reopen and version/device/corruption checks. Recorded whole native F32 Llama decoder with late token/position/KV native addresses, transactional native state, checked finite scalar guard, actual pretrained TinyStories 260K 6,144 comparisons against actual llama.cpp plus 3,072 native CPU, exact argmax. 93 stages, six actual replays, 7,488 metadata B +24 finite validation B; graph range coloring 22→3 slots, actual peak backing 1,704,120→458,936 B, 131,072 exact scalars. Empty native cache driver response treated distinctly from invalid short nonempty data; W20 hosted driver failure requires fresh hosted check. | [Generated recorded execution](W21_GENERATED_RECORDED_EXECUTION.md) |
| Actual model and media | Real SmolVLM 256M SigLIP vision checkpoint 12 layers + connector, 93.51M borrowed weights and actual matching language model. Strict logical decoded same-file actual GGML 12,864 vision values, actual language 147,840 logits max 9.2983e-5, relative L2 5.5275e-6, exact argmax. Separate same-packed activation comparison rel4.252% is OUTSIDE_BUDGET, not counted as a passing claim. Cross-layer KV architecture sidecar on actual TinyStories with independent expanded F64 oracle 12,288 logits, actual backing 20,480→4,096 B. Actual learned predictor trained from real teacher 312 SGD updates CE6.238→1.128, 179,648 B native GGUF checkpoint and 8,704 exact target-state logits; native stochastic acceptance distribution, sample and rewind/ownership proof. Official full SmolVLM preprocessing, upstream Gemma4/Qwen MTP architecture compatibility unclaimed. | [Native prompts and prediction](W21_NATIVE_PROMPTS_AND_PREDICTION.md) |
| Native adapter and training | Model-wide native request-scoped LRU/leases and standard GGUF/PEFT SafeTensors import; actual llama.cpp same-file rank1/2/3 native comparisons. Native F16/BF16 optimizer masters, optional compact moment/storage policies, loss scale, transactional cross-context state migration. Actual grouped 8 ragged mixed-rank requests: 270 F64 oracle logits and bit-exact isolated native parity; base projection225→45, adapter matmuls360→240, dense dispatch2,988→1,563 and submissions6,906→3,993. Extra native device copy traffic 2,880→51,800 B and explicit uploads0→968 B: no generalized speed claim. | [Native adapter and mixed training](W21_NATIVE_ADAPTER_MIXED.md) |
| Real native CPU compact dots | VNNI U8/I8 exact widened dot, BF16 pair F32, affine per-row/per-channel compensation, Q4/Q8 scaled blockwise retained packs, explicit native/independent scalar route. Actual linked oneDNN 3.7.2 28 matched cases: 3,448 exact integers, 1,724 exact dyadic BF16, 127 exact affine accumulators; 24 more actual block GEMMs /294 exact scaled outputs. Actual AVX512 capabilities and independent math, strict limits/no silent fallback. Not AMX/SVE/NEON hardware qualification. | [Compact ISA](W21_COMPACT_ISA.md) |
| Native ABI and actual Windows prior qualification | Prior W20 exact hosted Windows job actually passed MSVC-target native C, 8 DLLs and 276 PE exports, 1,128 namespace rejection checks, actual Windows C ASan and 16 LoadLibrary/FreeLibrary epochs. W21 atomic managed import/release, 8,192 independent metadata geometry cases /38,330 exact values, actual C 1,024 batches, mixed 17 dtype payloads. Actual native external resident stream and forced mapped memory tests. | [Platform](W21_PLATFORM_QUALIFICATION.md), [native ABI and memory](W21_NATIVE_ABI_STREAM_MEMORY.md) |
| Native rank groups | Actual two/three logical Vulkan contexts, 48 workloads /31,872 exact results, 88 actual device add dispatches, 127,488 directed payload bytes, external FD or explicitly labeled host-staged route; no host arithmetic masquerading as device compute. Physical multi-accelerator/queue/collective gates remain. | [Native rank collectives](W21_NATIVE_RANK_COLLECTIVES.md) |
| Differentiable spatial operators | Actual GridSample/Resize2D native CPU, 1,620 GridSample and 2,592 resize independent values, 432+2,304 finite-difference gradients; 52 actual serialized ORT1.22 F32 models /3,600 values max1.073e-6. F64 independent math verified, F64 GridSample actual ORT distribution unavailable. Broader native ONNX importer/spatial device lowering separate. | [Native resampling](W21_NATIVE_RESAMPLE.md), [additional audited ONNX scope](competitive-audit/onnx-extension-w21.json) |

Additional actual native software Vulkan Float64: shaderFloat64 capability checked/enabled, 1,600 IEEE binary/unary, 480 reduction and 498 matmul comparisons, 16 strict resident graph outputs. Actual same-file ORT 141 native cases /1,570 exact values, including 30 newly supported F64 cases /306 exact; three unsupported F64 Sin cases reject before device traffic. Migrated mixed-provider test retains actual unsupported F64 operation, not a silent fallback. See [native Float64](W21_NATIVE_F64.md). GF14 remains open for broader physical hardware.

## Integrated native validation

- **1,151 default and 1,204 all-feature regular tests; 268 actual software Vulkan tests** (168 backend, 28 graph, 21 typed graph, 17 runtime, 23 pipeline, 5 model, 1 recorded model, 5 training); 31 static SPIR-V modules.
- 77 distinct integrated gates passed, strict format/default/all/Windows GNU and AArch64 CPU-cross Clippy, full release, actual native ORT/oneDNN/GGML/llama.cpp/LAPACK/DLPack and all eight native C ABI callers. Dynamic shader artifacts are actual optional runtime-generated, not checked-in padded source.
- 72 actual instrumented Rust ASan tests + actual C ASan/UBSan passed separately; LSan NOT_RUN. W20 actual Windows native PE/C/ASan proof passed; W21 hosted remains pending. Physical GPU NOT_RUN.
- 260,177 raw Rust/GLSL native lines (169,897 non-test-file and 90,280 test-file), approximately 248,397 nonblank/noncomment-prefix lines; 6,562 additional C/header. Net raw +26,336 vs W20. Docs, external fixtures, numeric wire constants and generated artifacts excluded. No Python files required.

## Competitive acceptance accounting

The frozen W15 index of 131 initially open rows /1,354 points remains
unchanged. The W19 separately expanded 41-row/553-point index is also
unchanged. Values describe relative selected engineering scope, not a
percentage of all competing frameworks or person-hours.

**First index:** W21 closes the actual Windows-native G28/DL04 gate, 2 rows/11 points, cumulative 121/131; 1195/1,354 (88.26%). Remaining 10 rows /159 points: G11, G12, G27, C07, D03, D10, D12, D17, GF14, DL07. [Frozen qualification](competitive-audit/qualification.json).

**Second index:** W21 closes 13 rows/212 points; cumulative 39/41 and525/553; 2 remaining/28 points: PVD01, PVD04. Both partial only; actual Windows external provider and physical sensor readings still outstanding. [Expanded qualification](competitive-audit/expanded-qualification-w21.json).

Combined previous two indexes have 12 open entries; 10 additional newly audited ONNX entries are separate (two partial native CPU slices). Minimum native meaningful-line goal still needs 51,603 lines of actual functionality/tests, not padding.

The third audit [ONNX extension W21](competitive-audit/onnx-extension-w21.json)
adds ten independently source-inspected missing operator/importer gates
(164 points); no retroactive denominator changes. Native CPU GridSample
and Resize2D are verified bounded slices of two of those rows, but the
broader importer/device/coordinate coverage remains open, so no full-row
credit is granted in that new index. Continue these actual gaps rather
than manufacturing line-count filler.

No physical device/server access was authorized or performed.
