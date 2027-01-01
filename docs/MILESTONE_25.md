# Milestone 25 — remaining native software depth
This is a development checkpoint, not a published release. All numerical
evidence below is actual scoped native or external execution. Full integrated
workspace test/lint/release/sanitizer/hosted CI gates are deferred until the
development candidate is finished. No physical GPU or broad unrestricted
upstream-equivalence claim.

## Actual native software evidence
- **MLA/MoE:** Full actual pinned Apache-2.0 pretrained 17,053,140-parameter
  DeepSeek-style tiny model, six decoder layers (one dense, five routed).
  251,285 independently expanded F64 full-vocabulary logit comparisons,
  max abs 2.761e-6, expert IDs, argmax and fork exact, latent payload 1,920
  versus expanded 10,240 bytes/layer at five tokens. Separate actual random
  V2 fixture 6,487,936 weights/400,008 logits max6.17e-8, not pretrained.
- **Grammar:** Native Unicode scalar GBNF, repetition, grouped recursive
  rules, canonical JSON and bounded UTF-8; 4,200 scalar oracle cases and
  prior 4,095 Dyck cases. Actual pinned llama.cpp grammar translation unit
  3,044 token-piece mask/accept checks exact in explicit conservative mode.
  Mathematical default has 2,970 exact and 74 documented conservative
  negated UTF-8 prefix differences; no blanket parity claim.
- **Vision:** Pinned native Rust JPEG; five original fixtures independently
  decoded through libjpeg, 2,985 channels max2/255. Eight paired synthetic
  native SigLIP vision-text paths plus 576 independent F64 logits
  max1.291e-7. Actual matching SmolVLM-256M Q8 image+text weights:
  64x64 original crop, 12-layer vision and 30-layer text, real marker
  token49190, 197,120 bit-exact logits vs explicit native embedding
  injection, native greedy ID49189. Full 512 original image and external
  pretrained runtime logits still open (MODEL-X07 partial).
- **Compiler:** custom recorded pointwise derivative native higher-order
  composition, VJP/JVP/Hessian/HVP/third-order, 1,584 independent analytic
  scalar checks, 9 F32 vector Hessian and three finite differences;
  FunctionProto 120 independently generated actual same-file ORT models,
  3,465 exact I64 values and shapes, version/recursion/SSA/attr guards.
- **Training:** actual 9 OS rank processes native four-layer FSDP
  forward/recompute backward/AdamW, 3,168 independent parameter/moment
  finite-difference comparisons and 54 tied-owner checks. Actual prefetch,
  worker gradient reduce-scatter and file-backed candidate staging:
  144 writes/27,648 B and same readback, 481 collective generations/world,
  rank-wide overflow or failed file cap rollback. Durable multi-layer
  optimizer/scaler/sampler checkpoint: 13 processes, actual pre/postcommit
  abrupt failure, 2→3→4→1 world reshard, 132 state checks at 1e-12.
  Local shards materialized during steps; actual NVMe/DMA and general
  arbitrary model/autograd integration not claimed.
- **Runtime provider:** seven actual identical serialized custom-domain
  ONNX models, 494 exact F32 values each against actual loaded native C
  provider and official ORT custom C kernel, caller-only registry and
  stale/unknown safety checks. 240 CPU ragged requests/60 waves/672 exact,
  actual measured 5,376 logical gather/scatter bytes and total wave wall
  90.776 ms (not benchmark). Actual software Vulkan routed 60 requests,
  15 dispatches, 1,700 exact, 6,800 B each upload/download. Independent
  cancellation/deadline/fairness, worker generation 1→4→2, 48 jobs,
  393,216 exact, four actual workers and atomic reconfiguration.
- **ONNX:** bounded versioned multi-output SSA opsets13–19, dynamic axes,
  Split18 unequal output count, Shape15, Reshape14. Actual 36 ORT
  Split/Reduce cases 368 exact and 17 Shape/Reshape cases18 exact.
  Resize subset/aspect/antialias and half-pixel symmetric; actual 36 ORT
  antialias cases144 values, max5.07e-7; nine NCHW half-pixel-symmetric
  52 values max1.192e-7. CPU rank1–3 grouped transposed conv 24 same-file
  ORT models11,700 exact. Strict standalone ONNX spatial GPU entrypoint,
  actual 40 same-file models/1,158 outputs, 112 actual software Vulkan
  dispatches, max1.192e-7; unsupported cubic rejects with zero dispatch.
- **Raw Vulkan spatial:** actual Resize120 native/5,544 independent F64,
  80 ORT/3,220; GridSample72 native/3,150 independent exact, 48 ORT/2,100
  exact; ConvTranspose24 native/5,438 independent, 16 ORT/3,596 max9.54e-7.
  Separate eight legal output_padding >= stride < dilation cases show
  1,644/1,842 scalar differences in pinned ORT, native independent
  scatter formula remains correct and these are not counted as parity.
  Earlier ROI/same-size, negative-axis ORT crash, broad GPU cubic and
  automatic pads/full general graph GPU are explicitly not claimed.

Detailed technical documentation and pinned reference sources are in
individual W25 documents plus `docs/competitive-audit/deep-qualification-w25.json`
and `onnx-extension-w25.json`. Original denominator retained.

## Frozen development checkpoint
- Native tracked source/test 324,432 Rust/GLSL raw lines, approximately
  310,437 nonblank/noncomment-leading. 209,228 non-test-file and 115,204
  test-file lines; 7,106 separate C/header and 97 C++ reference lines.
  51 crates and zero tracked Python files. Source count not a performance
  or quality metric.
- Scoped acceptance: 50/51 deep rows (731/751 points), 10/10 ONNX extension
  (164/164), prior original121/131 and expanded40/41 unchanged; among 73
  outstanding baseline rows, 61 scoped accepted, 12 remain: one software
  (MODEL-X07 external full-image pretrained reference) and 11 separate
  physical/platform gates. No complete-platform or unrestricted parity claim.
- Combined source-only `cargo check --locked --workspace --all-features`
  PASS on Rust 1.101.0, fmt/diff check clean. Scoped lane actual tests and
  focused Clippy where reported, full integrated tests explicitly NOT_RUN.
