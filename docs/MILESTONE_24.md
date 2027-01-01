# Milestone 24 — native runtime depth and numerical evidence

This is a development checkpoint. The expensive full integrated test,
release, sanitizer and hosted CI gates are deferred until the development
candidate is finished. Scoped checks exercise actual native code, not
API-only stubs. No physical accelerator qualification or upstream-wide
equivalence is claimed. No new remote branch publication.

## Native execution and training

- Resident Vulkan heterogeneous AdamW/SGD/Nesterov packed optimizer:
  257 ragged slots, 4,627 values, 263,739 F64 checks, 38 successful native
  dispatches (candidate and finite scan), 76 bytes total scalar validation
  readback, all-or-none publication. Checkpoint 588 bytes, 1,302 exact
  continuation scalars. Actual grouped/depthwise implicit GEMM additionally
  matched 24 same-file ONNX Runtime runs/10,972 values.
- Native 2–4-rank tensor/sequence parallel MLP, actual compiler SPMD
  placement and rank-local ownership, 4,815 scalar process-training checks
  and 198 compiler comparisons. Actual TCP 1F1B pipeline, 2,736 scalar
  comparisons and 3,312 activation/adjoint elements each direction. Actual
  rank failure plus durable checkpoint/resume (19 processes, seven groups,
  three abrupt exits, 741 exact state comparisons).
- Native eager alias functionalization: 3,699 exact scalar values. Actual
  RAM/disk activation leases: 90 independent finite-difference gradients
  and 486 bit-exact noncontiguous F32 adjoints; cleanup, limits, corruption.
- Kernel-local typed F32 SROA/SSA: 14 native software Vulkan dispatches and
  2,728 exact outputs. Native structured SIMT uniformity/barrier preflight:
  14 native dispatches and 2,756 independent exact values. Illegal barrier
  rejected before shader or native queue submission.

## Model execution and deployment

- Actual official pretrained T5-small with 6 encoder +6 decoder layers:
  3,584 independent encoder and 96,384 full-vocabulary logit comparisons,
  maximum logit absolute error 5.7161e-5. Native cross-attention, self/cross
  KV and exact fork; synthetic 740 values and 12,800 bucket comparisons.
- Native DeepSeek MLA compressed latent attention, absorbed query,
  RoPE keys, fork and rewind, full synthetic dense decoder: 5,712+527 F64
  checks; actual pinned random HF attention fixture 2,624 comparisons,
  max abs 6.27e-9. 41-token payload 15,744 rather than 83,968 bytes.
  Not a full pretrained MoE or GPU decoder result.
- Actual official T5 and multilingual mT5 SentencePiece models:
  2,414 texts, 10,489 token IDs, 20,978 original UTF-8 byte endpoints and
  2,414 decoded texts exactly equal to official SentencePiece 0.2.0.
- Native authenticated disaggregated KV lease across eight actual worker
  processes, 8,372 transferred KV bytes and 2,072 exact logits plus PRNG,
  token IDs, state hash; no prefix replay. Native RGB/BGR/NV12 pre/post
  graph: 54 CPU graphs, six strict software Vulkan graphs, 702 dispatches,
  1,458 CPU and 216 GPU independent F64 values, max abs 1.09e-6.
- Native optional typed external C provider configuration: four actual
  loaded libraries, atomic CAS/revision and quarantine, 34 generations,
  528 kernel and 192 compiled graph exact values. Dynamic worker replacement
  and physical/Windows qualification remain separate.

## Native ONNX sequence and versioned execution

First-class owned ragged tensor sequences, construct/length/at/insert/
erase/split/concat and dynamic composition: 18 real ORT runs/558 exact,
256 ownership cases, 32 independent coordinate oracles, six dtypes,
invalid indices. Same-file W23 follow-up exposed and corrected unequal
Einsum ellipsis width handling and actual ORT LSTM layout1 rejection;
5 same-file focused tests passed with correct scope. Native parameterized
recurrent activations: 44 GRU/2 LSTM independent, 23 actual ORT cases.
Native NMS: 55 actual ORT geometry cases/834 exact selected index values,
including ties, omitted threshold and negative cap, both box encodings.

See individual W24 docs and the bounded acceptance catalog in
`docs/competitive-audit/deep-qualification-w24.json` and
`docs/competitive-audit/onnx-extension-w24.json`. The original and
expanded denominators are unchanged. Physical and broad software gaps
must remain open until they have appropriate evidence.

Further scoped completion:
- A-C11 bounded native rank2 affine tile compiler, vec1/2/4 producer,
  halo/scratch and ragged masking: 99 CPU cases/2,970 exact; 18 native GPU
  dispatches/4,614 exact; six actual official ORT same serialized
  Gather/Mul/Add/Reshape/Conv models/1,538 bit-exact values with six more
  native dispatches. General arbitrary loop IR is outside this scope.
- Native PNG/RFC1950/Adam7: 51 original PngSuite files decoded independently
  using actual libpng 1.6.50, 156,672 RGB channels exact; 25,500 independent
  synthetic channels. Actual pinned SmolVLM Q8 SigLIP pretrained 12-layer
  64x64 original PNG crop produced 12,288 finite features and 576 projected
  nonzero embeddings. Full tiles, JPEG and full image-to-text parity remain.
- Explicit Linux external ONNX secure loading checked same opened descriptor,
  optional full-file SHA1 and bounded work, 12 actual same-model ORT
  36 exact I64 output values, invalid paths/hash/length/caps rejected.
  Unsupported OS and zero-copy mapping are not claimed.

## Frozen development checkpoint

- 316,317 tracked native Rust/GLSL lines; 302,542 approximate nonblank,
  noncomment lines (count rule excludes blank and comment-leading lines).
  205,396 non-test-file and 110,921 test-file lines; 7,058 separate C/header
  lines, 23 separate C++ reference-adapter lines, 51 crates, zero tracked
  Python files. These counts do not measure quality or runtime parity.
- 39/51 deep bounded criteria (547/751 relative effort points) and 6/10
  ONNX extension (84/164 points). Among the 73 initially outstanding
  entries, 46 have scoped acceptance, 27 remain (16 software partial and
  11 physical/platform constraints); no denominator rewrite. Original
  121/131 and expanded 40/41 remain unchanged.
- Actual final combined `cargo check --locked --workspace --all-features`
  PASS on Rust 1.101.0, source-only compile. Scoped original and newly
  recorded tests as described; **full integrated tests deferred**
  (not run for this checkpoint), no remote CI run or physical GPU claim.
