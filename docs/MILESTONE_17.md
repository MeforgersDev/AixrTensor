# W17: native execution, storage, model and training integration

Baseline `d3cfb6ef3f5ed9d6a12bea2407b39f3d9de016d6` (W16). The native
workspace contains 171,992 raw Rust/GLSL lines (+28,223): 112,110
non-test-file and 59,882 test-file lines, approximately 163,870
nonblank/noncomment-prefix lines, plus 4,017 C/header lines. Documentation,
vendor sources, generated SPIR-V and private artifacts are excluded. No
Python build/runtime/test dependency.

## Actual native execution and independent evidence

| Path | Qualification and limits |
|---|---|
| [Native fence Runtime](W17_NATIVE_FENCE_RUNTIME.md) | Common Runtime/C native F32 and signed I32/I64 actual asynchronous fence queues, one-shot completion/callback and cancellation, lease-safe event branches. 3,192 exact signed outputs and 250 exact native matmul/reduction values. Native F32 windowed graph 1,024 exact values; 53 submissions, 50 dispatches, 50 retired during issue. Four native backing blocks/98 reused ranges, 36,896 B peak; complete issuance rejected under same cap with 73,920 B peak. Other typed ops/dtypes and general effect planner remain open. |
| [Typed storage/layout](W17_TYPED_STORAGE_LAYOUT.md) | Actual packed U8/Bool/I8/I16/U16, native U32/U64 feature selection, exact/round IEEE conversions (51,212), 29,316 U64 and 38,724 other integer candidate checks, deterministic scatter and checked block/stride views. Actual unique reuse avoided one 65,540 B native allocation; distinct 196,624 B vs consuming 131,084 B. Common CPU/device layout and physical GPU throughput still open. |
| [Mixed CPU](W17_CPU_MIXED_RUNTIME.md) | Real mixed F32/F64, compact and Q block prepared graph, affine per-channel quant, generation-safe sharing, bounded dynamic arena and actual worker affinity. 4,980 exact affine outputs, 432 mixed graph, 180 signed views and 266 half checks. Actual official ORT1.22 same-process 2,145 exact values, retained affine 9,648 B vs 33,540 B dense decoded weights; affine slower (98.639 us vs 11.878 us median) in this workload. |
| [CPU memory tiers](W17_CPU_MEMORY_TIERS.md) | Explicit resident/pending/free leases and capacity, native checksum-verified disk publication/reload and deterministic recompute; actual 88-byte file for 16-byte payload, exact output, no silent GPU/CPU fallback. Common device spill and physical disk allocation granularity not claimed. |
| [Models](W17_MODELS.md) | Actual Qwen3 and Gemma1 (native accurate F32 default, explicit reference half-rounded GEGLU compatibility). Actual pinned llama.cpp strict references and six K-block formats, 32,256 exact GGML dequantized bits and 126 independent F64 products. Q2_K–Q6_K same-file packed comparison has explicit different activation quantization tolerance, not equal model behavior; K8 exact native. Native immutable mmap and verified sharded GGUF, ref-counted pages/CPU prefix RAM+disk and true ragged packed projection/attention. 8 sessions/44 tokens, same-output Q4K batch 126.516 ms vs 471.105 ms solo (7 alternated samples, measured host only). |
| [Graph/ONNX/sparse](W17_GRAPH_ONNX_SPARSE.md) | Actual typed dynamic shape-specialized native ONNX and bounded If/Loop, official ORT 1.22.0 exactly 1,026+12 outputs, binary six-dtype IEEE bit-preserving native C, actual differentiable graph JVP/VJP and checkpoint; 35 FD maximum 1.130278e-9. Native BSR/CSR batched sparse graph and pattern-preserving gradient, no silent densification. |
| [Training/distributed CPU](W17_TRAINING_DISTRIBUTED.md) | Incremental weighted windows, per-ID grouped momentum/AMSGrad, freeze/optimizer and dataset checkpoint, actual compact F16/BF16 activation and adjoint backing with F32 master and scalar arithmetic; 40 updates, exact overflow/rollback/replay. Real DAG rematerialization retained unique backing 92,200→9,240 B. Actual independent OS child ranks via bounded TCP IPv4 loopback, 67 collective generations and exact replica state, 13,200 B received/25,280 B sent. No inter-machine/physical accelerator qualification. |

## Integrated acceptance

- 936 default regular and 975 all-feature regular tests (overlapping
  suites, not additive).
- 189 additional actual software Vulkan tests: 121 backend, 28 graph,
  15 typed graph, 15 Runtime, 10 pipeline; real synchronization validation.
- 22 embedded SPIR-V modules with SHA and Vulkan 1.1 validation;
  strict default/all-feature Clippy and formatting.
- Full workspace release, native C and actual external reference gates.
- Physical GPU/B580, real inter-machine collective throughput, platform
  hardware qualification and general production model compatibility
  remain NOT_RUN or unsupported precisely as documented.

[Qualification record](competitive-audit/qualification.json): W17 adds
36 verified bounded rows / 424 relative points, cumulative 69 rows and 630
of the original 1,354 remaining index points (46.5%). Remaining 62 rows
/ 724 points; 47 additional weight points to interim half milestone.
The frozen W15 denominator and original acceptance gates are retained;
overlapping weights are not hours or overall framework equivalence.
