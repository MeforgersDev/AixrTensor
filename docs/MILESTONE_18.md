# W18: native compiler, integer/sparse device execution and model formats

Baseline `8a1a74aa82c69b261fa5247174ffdac3a876eba6` (W17). The native
workspace contains 193,032 raw Rust/GLSL lines (+21,040): 124,883
non-test-file and 68,149 test-file lines, approximately 183,915
nonblank/noncomment-prefix lines, plus 4,731 C/header lines. Documentation,
vendor sources, generated SPIR-V and private artifacts are excluded.
No Python build/runtime/test dependency.

## Native execution and independent evidence

| Path | Actual qualification and limits |
|---|---|
| [Compiled CPU runtime](W18_COMPILED_HOST.md) | One immutable RHS pack and common typed primitive/cache/arena/scratch admission across bound sessions, actual two-level K/N panels and pinned workers; 126,480 independent exact F32/F64 outputs, 546 ORT shared-pack graph values and 5,396 other ORT outputs. New 33×513×129 native path 111.648 us vs prior 134.363 us median, ORT 61.833 us, no general advantage. |
| [Typed compiler](W18_TYPED_COMPILER.md) | Structural CSE, bounded native DCE/folding preserving quantization and checked errors, dispatcher-observed early rejection, 30 real ORT runs / 10,524 exact QDQ output scalars. Native ordered unary fusion 7→1 dispatches, F32 result backing 114,688→16,384 B, no measured speedup in the lane's host sample. Exact layout/limits specialization and leased bounded plan reuse. CPU-only, strict Vulkan rejection for unsupported variants. |
| [Effect regions](W18_EFFECT_REGIONS.md) | Native CPU owned regional effects, exact signed affine occupancy, buffer revision checks and read alias CSE; 192 paired native programs / 18,432 exact snapshot scalars, 768 independent address-occupancy cases and 4,428 exact result lanes. Conflicting stale reads reject, disjoint reaching versions preserved. No generalized mutable GPU or concurrency proof. |
| [Native integer/sparse and allocator](W18_NATIVE_INTEGER_SPARSE_ALLOCATOR.md) | Actual policy-aware integer reductions and tiled widened matmul, 2,188 + 87,914 independent exact outputs; checked overflow rejects. Actual CSR/BSR and I8 sparse native kernels, 9,992 exact values, peak 18,180 B vs dense 196,608 B in one matching fixture, resident three-layer chain without intermediate readback. Indexed best-fit and adaptive native pools: 7,500 independent range events; same pattern 1,025,000→1,000 metadata candidate scans, measured allocation tradeoffs; native pipeline C stats and purge. Software Vulkan only; physical hardware not run. |
| [ONNX](W18_ONNX_REDUCTIONS.md) | Native dynamic ReduceSum/Max/Min, exact metadata-specialized cache, typed scatter and negative Slice; 334+192+36+40 actual same-file ORT invocations exact, 98 acknowledged empty-edge differences checked independently against ONNX semantics. Bounded native region SSA and lazy branch pruning, stage count 410→250, exact control behavior; no speculative checked-domain execution. |
| [Native conversion and sampling](W18_CONVERSION_SAMPLING.md) | Own calibrated GGUF writer and independent half/Q4/Q8/K-block encoders; 94,208 exact GGML decoded bits, ten converted logical model fixtures and actual strict decoded-file logits max 1.49e-8; different packed activation arithmetic and BF16 strict failure explicitly separated. Native DFA and exact p/q speculative rejection law, 96 actual upstream sampler cases, 542 candidate IDs identical and 7.18e-8 probability max error. No speculative acceleration claim. |
| [SafeTensors](W18_SAFETENSORS.md) | Strict native bounded single-file/sharded HF Llama mapping, immutable borrowed mmap storage, actual split-half RoPE and native GGUF export, 693 byte mutations, 306 exact native logits, actual upstream execution of exported logical weights max 5.96e-8. No upstream direct SafeTensors file execution or arbitrary architecture claim. |
| [DLPack ABI](W18_INTERCHANGE.md) | Actual 17 scalar representations and owned extent/provenance, mapped bounds and generation-safe ownership; official C header 525,089 exact comparisons, 8,192 managed cases/deleter calls, 437,514 independent width-policy candidates. Native ASan and separate C ASan/UBSan; LSan disabled explicitly in this environment. Native Windows C runner added, hosted Windows execution pending. Native discovery is not the full official DLPack exchange table. |

## Integrated acceptance

- 1,008 default regular and 1,051 all-feature regular tests (overlapping
  suites, not additive).
- 200 additional actual software Vulkan tests: 131 backend, 28 graph,
  15 typed graph, 16 Runtime, 10 pipeline; synchronization validation.
- 26 embedded SPIR-V modules with hashes and Vulkan 1.1 validation;
  strict default/all-feature Clippy and formatting, Windows GNU
  cross-target strict Clippy. W17 hosted Windows lint regression repaired;
  W18 actual hosted Windows build/C caller qualification is separate.
- Integrated native C and official reference comparisons and full release
  build results are recorded in the qualification record.
- Native DLPack/integer ASan 62 tests and actual C ASan/UBSan passed;
  LeakSanitizer NOT_RUN under explicit host ptrace restriction.
- Physical GPU/B580, general cross-provider native device interop,
  actual physical collective/accelerator training and production model
  qualification remain NOT_RUN or unsupported as documented.

[Qualification record](competitive-audit/qualification.json): W18
adds 28 bounded verified entries / 227 index points, cumulative 97 rows
and 857 out of the original 1,354 open points (63.3%). The interim
half-index milestone of 677 points is exceeded by 180 points.
34 rows / 497 points remain. The frozen baseline and original criteria
are unchanged. This index is not hours, physical GPU qualification or
total competitor feature equivalence.
