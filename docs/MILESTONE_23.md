# AixrTensor W23 development checkpoint

This is an integrated **development** candidate built on the exact W22 tree;
the comprehensive test sweep and external model/operator reference
qualification are intentionally deferred to the final frozen candidate.
The previous verified remote baseline is W21. No remote publication,
physical GPU result, or whole-ecosystem parity claim is made here.

## Implemented and scoped evidence

- Native device paths: actual mapped redzone diagnostics (6 cases, 425,976
  exact neighbor bytes); 48 grouped/depthwise implicit GEMM cases/10,968
  direct and F64 values; dense partitioned attention (68 cases/12,652 F64)
  and dense GQA (18 cases/20,520 F64 per single/two-query tile); actual
  persistent Stream-K (25 cases/1,815 F64 and exact static Split-K). Software
  Vulkan only. See [device kernels](W23_NATIVE_GPU_KERNELS.md).
- Native compiler: mesh SPMD subgroup collectives 75 plans/57,600 exact;
  higher-order recorded normalization 256 FD and analytic third order;
  eager capture and replay 702 exact, 67 hits/5 captures/36 effects.
- Native distributed training: shard-only FSDP layer parameter and moment
  state, streamed checkpoint world-size reshard, real host/file optimizer
  offload, gradient-ready CPU process buckets, packed multi-tensor optimizer
  137 tensors/15 updates/103,995 independent comparisons. Device and full
  distributed model qualifications remain separate.
- Native ONNX: ConvTranspose plus direct gradient, Einsum, data-dependent
  standalone NMS, GRU/LSTM multi-output, Linux secure external tensor files,
  FunctionProto specialization and explicit caller-owned trusted graph rules.
  Bounded schema/operator profiles; full same-file ORT/GPU sweep deferred.
- Native model execution: recursive CFG/GBNF and bounded typed JSON schema,
  Unigram/WordPiece, CPU context shift with RoPE rephase and COW, beam
  search, actual pinned pretrained BERT encoder and WordPiece text integration.
  BERT 12,072 synthetic plus 2,948 real pretrained F64 comparisons, max
  error 3.60048407e-6, numerical retrieval ranking only. No weights committed.
- Native deployment: bounded loopback HTTP/SSE and authenticated API; native
  compatible graph deadline batching with actual 100-request CPU comparison
  and four-request strict software GPU execution in one dispatch.
- Storage: writable virtual arrays, source preflight, immutable staging,
  ordered per-source CAS with explicit partial/unknown result; no false
  distributed atomicity.

Detailed per-lane documents in `docs/W23_*.md` contain exact provenance,
acceptance tests and residuals. Original hardware/ABI index is unchanged;
the expanded W22 prior index has 40/41 bounded rows; the W23 ONNX index
has 1/10, and the separate W23 deep index has 25/51 (339/751 effort
points) with implemented partial work tracked separately. Relative points
are engineering intensity, not library parity or elapsed hours. Across the
73 formerly open rows, 27 have bounded scoped acceptance evidence and
46 remain open/partial. Full integrated acceptance remains pending.

## First-party source accounting

Same accounting as W21/W22 (tracked crate Rust/GLSL, excludes comparison
adapters, docs, generated binaries and fixtures): **301,030 raw lines**,
196,327 non-test-file and 104,703 test-file; approximately **287,669**
nonblank/noncomment-prefix lines; plus 6,562 C/header. Net from W22
+17,117 raw / +16,573 approximated meaningful lines. The 300,000 raw
threshold is reached; 12,331 meaningful lines remain to the meaningful
lower goal. Coverage, execution and mathematical verification matter more
than line counts.

## Remaining priority

Continue implementing remaining software gaps before the frozen end-to-end
test sweep: first-class ONNX sequences and generic dynamic graph results,
full functionalization/activation offload/kernel-local compiler legality and
tiling, tensor/pipeline distributed training, durable multi-rank recovery,
MLA/encoder-decoder/multimodal/disaggregated model paths, deployment
pre/postprocess and external provider properties. The original hardware
qualifications require actual authorized adapters and driver evidence.

Integrated source-only check: `cargo check --locked --workspace --all-features`
completed successfully on the exact integrated Rust source (pinned Rust
1.101.0); docs-only catalog/milestone changes followed. This is not a test
sweep. The final comprehensive runner must re-run all normal and actual
native hardware-specific gates on its eventual frozen source.
