# W19: common provider ABI, native model execution and live resources

Baseline `0be0825eabaac7ba0643b659b752cfea257c2274` (W18). The native
workspace contains 214,803 raw Rust/GLSL lines (+21,771), 139,535
non-test-file and 75,268 test-file lines, approximately 204,848
nonblank/noncomment-prefix lines, plus 5,382 C/header lines. Documentation,
external source, generated SPIR-V and private artifacts are excluded.
No Python build/runtime/test dependency.

## Native execution and source-backed acceptance

| Path | Bounded actual evidence and remaining scope |
|---|---|
| [Common owned layout and typed provider](W19_TYPED_PROVIDER.md) | One common signed/blocked/padded owned storage descriptor, strict capability registry, multi-op CPU/Vulkan native regions with explicit materializations/transfers and leased plan specialization. 8,192 independent layout cases, 748 native remaps, 608 mixed-provider outputs, 144 IEEE/alias payloads, 228 actual same-file ORT outputs. Full hardware/type codegen separate. |
| [Native vmap](W19_VMAP_NATIVE.md) | Actual graph-wide batch transform for admitted operators, arbitrary mapped/unmapped and nested axes, 175 exact outputs, 20 native primal/JVP and finite-difference maximum 6.857e-11. Native software Vulkan batch vs loop 10/40 dispatches, 204/512 upload B, peak804/160 B. X01 remains partial (broader reverse-mode/unmapped output invariance). |
| [Native lifetime/PRE/coverage](W19_NATIVE_LIFETIME_PRE_COVERAGE.md) | Real signed-window native fence and shared allocation retirement, 12,288 exact values, same 64 KiB cap complete issue rejected vs native window 40,960–57,416 B, 1,536 actual Runtime outputs and native C callbacks. Hidden checks and cancellation drain/replay; device-loss handler injection diagnosed in actual idle context, physical loss NOT_RUN. Actual ONNX regional PRE 96 same-file/3,840 outputs, stages 768→528; typed coverage 99 native Vulkan/ORT cases, 1,108 exact scalars and 18 unsupported-native preflight cases. |
| [Parameter stage](../crates/aixr-opt/PARAMETER_STAGE.md) | Actual shared native parameter-only transform preprocessing and version/cache/lease admission across independently named entries; 3,240 exact scalar outputs, six→three transform nodes, eight concurrent callers one preparation/seven hits. Same-input measured native host profile with preparation cost, retained output memory and no general speed claim. Separate new NX-COMP-01 bounded acceptance. |
| [Device resources and ISA](W19_DEVICE_RESOURCES.md) | Native mixed buffer/image shared backing and physical granularity, 30,264 exact words; actual native relocation 24,576→8,192 backing, 6,144 device copy bytes without payload host staging; actual opaque FD across compatible native contexts 11,532 exact native scalars and shader device-address path 14,526 exact words. Actual native transfer timestamps and real host AVX512F/FMA, 74,250 exact outputs. Ranked heap policy with only one eligible software type, noncoherent/type diversity and physical hardware remain open. [Virtual offset allocator](W19_VIRTUAL_BLOCK.md) 24,000 independent occupancy cases without native backing. |
| [Advanced model geometry](W19_ADVANCED_MODELS.md) and [Gemma2 windows](W19_GEMMA2_WINDOWS.md) | Native Llama optional packed QKV/bias/routed experts, Qwen2MoE shared expert, Qwen3, heterogeneous Deci, Phi3, actual linear/YaRN/direct/LongRoPE and context-boundary matching reference. Native Gemma2 pre/post norms, partial/split-half, explicit global/SWA patterns; 4,928 combined actual same-file logits max 4.47e-8, 2,304 actual dot terms avoided in one SWA fixture, full KV retained for rewind. Compact mixed per-layer typed paged prefix COW ownership. Native TQ1/TQ2/PTQ1/IQ4_NL/IQ4_XS, 118,784 exact GGML decoded bits and 240 F64 products; remaining IQ grids, arbitrary production checkpoint and tokenizer family breadth open. |
| [Resident Vulkan models and training](W19_NATIVE_MODEL_TRAINING.md) | True native GPU forward/step/fork/rewind, resident KV/weights (dense, half and eight packed GGML formats), actual 83,200 packed values and 18,432 actual external exact decoded bits, actual pinned llama.cpp 1,872 strict dense/logical-decoded comparisons max 2.3842e-7. Separate same-packed upstream activation comparison differs (max 6.519e-4), no hidden CPU fallback. Native reverse-mode+AdamW, 24 updates/996 independent checks and FD, actual decoder head LoRA 12 updates and merged-vs-unmerged logits, frozen identity and checkpoint. Physical and general model-wide training/adapter coverage separate. |
| [ABI and official exchange](W19_ABI_EXCHANGE.md) | Eight actual native ABI shared libraries, disjoint generational namespace tokens, 1,128 cross-namespace rejections and 21 stale releases; 259 declared function export check. Actual official DLPack table consumer 8,483 exact payloads, 622 foreign alloc/deleters, 609 stream calls, 8,192 header-chain cases. Checked scoped writable native output including 17 dtypes, exact occupancy and mmap. Native 65 ASan and C ASan/UBSan, LSan NOT_RUN; corrected Windows official header exact bytes, actual hosted Windows C pending. Foreign physical GPU/stream interop separate. |

## Integrated qualification

- 1,044 default regular and 1,091 all-feature regular tests (overlap).
- 224 actual software Vulkan tests: 143 backend, 28 graph, 17 typed graph,
  17 Runtime, 14 pipeline, 3 model, 2 training. Separately exercised
  actual external provider and typed GPU reference tests.
- 56 distinct integrated command/reference gates passed (58 runs because
  the model and training native suites were each repeated); full workspace
  release, native C and actual ORT/llama.cpp/GGML/LAPACK/DLPack.
- 28 embedded SPIR-V modules with exact hashes and Vulkan1.1 validation.
- Strict default/all-feature Clippy and Windows GNU cross-target lint,
  native 65-test Rust ASan and actual official C ASan/UBSan.
- Physical GPU/B580, physical multi-device/topology/ISA and actual hosted
  Windows C remain separately qualified or NOT_RUN; no framework-wide parity.

## Frozen W15 and extended W19 scope

The original [qualification record](competitive-audit/qualification.json)
keeps its 150-entry catalog, original criteria and intensity index.
18 additional bounded rows / 259 points result in 115/131 baseline-open
rows, 1,116/1,354 points (82.4%), 16 rows / 238 points still open.

The [expanded W19 index](competitive-audit/expanded-qualification-w19.json)
separately consolidates source-based gaps from seven added upstream
repositories plus exact source-based deeper references, avoiding
duplicate proposals. 41 distinct additional entries / 553 points:
3 bounded new entries / 26 points satisfied; 38 rows / 527 points remain
(including partial native vmap and compute profiling). The new index
does not change the earlier interim target or infer exhaustive competitor
equivalence. See [expanded audit](competitive-audit/EXPANSION_W19.md)
and linked source-specific technical evidence for explicit acceptance.
