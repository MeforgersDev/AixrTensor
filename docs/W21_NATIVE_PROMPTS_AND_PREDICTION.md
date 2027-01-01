# Native multimodal crop, shared-layer cache and learned next-N (W21)

Three bounded CPU implementations are independently native. They are not
claims of arbitrary model-family compatibility or physical GPU qualification.

## Pinned primary source and fixture evidence

Actual source checkout: [llama.cpp 7b4e98e2](https://github.com/ggml-org/llama.cpp/tree/7b4e98e2c4df963fdcaed2dacd6cbd200a3d1ed1),
MIT LICENSE SHA-256 `94f29bbed6a22c35b992c5c6ebf0e7c92f13b836b90f36f461c9cf2f0f1d010d`.
No upstream implementation code is included. Independent native C test
programs call its public GGML and llama APIs.

| Source path/symbol | SHA-256 at pinned revision |
|---|---|
| tools/mtmd/models/siglip.cpp, build_vit + Idefics3 merge and mm projection | e1eca55823962aaa9e8d4a691e2afd41dfbc36bb07c0dacfddafdec3394d9c73 |
| tools/mtmd/mtmd-graph.cpp, build_vit (107), build_inp (342), build_patch_merge_permute (722) | e7636ac23c6b467946b47d188e69414033839da68905e87646604eaddf56195b |
| tools/mtmd/mtmd-model.cpp, Idefics3 profile, legacy swapped FFN names (1900), projector tensor (2584) | aba29a5073b916a157da5792ac265fdb7361a8193ecbda14148a20fcd40a7d6e |
| tools/mtmd/mtmd.cpp, mtmd_tokenize/mtmd_encode_chunk | 736d6df48355ba47750acb0a9613066fdae8e22a94218c40c883869aa2c631aa |
| src/models/qwen2vl.cpp, multiple position axes | cd1ff1066432f32971a235dc8dd8b7542b8efd9a9e9e22937f0e660a0b3d65ed |
| src/models/gemma4.cpp, kv_source_impl (17) | 0187776db1ef926b3dbc0bf0f7884ea98c45d627e85e7cba384fd21a657c2eda |
| src/models/gemma3n.cpp, shared KV architecture | 298a3ddca921fb1337430758c304d7a267714029eecedc2e5c6b7d2e7c9a01cc |
| src/models/qwen35moe.cpp, graph_mtp (597), separate token/hidden norms, concatenation and eh_proj | 5407256bac3c5bf76b362c0df550d0dab0aa7773918a3c80d098667557ae0b3f |

The actual vision/decoder pair is
[ggml-org/SmolVLM-256M-Instruct-GGUF at b9e4379657e1450d04d02eec8e345667265b0a00](https://huggingface.co/ggml-org/SmolVLM-256M-Instruct-GGUF/tree/b9e4379657e1450d04d02eec8e345667265b0a00),
model card Apache-2.0, base [HuggingFaceTB/SmolVLM-256M-Instruct](https://huggingface.co/HuggingFaceTB/SmolVLM-256M-Instruct).
Pinned card SHA-256 e66c089f9f557649bca04d15a95b92c6990783458e07bc26e5240f8481053312.
Q8_0 mmproj 103,769,856 bytes SHA-256
`7e943f7c53f0382a6fc41b6ee0c2def63ba4fded9ab8ed039cc9e2ab905e0edd`;
Q8_0 language 175,054,528 bytes SHA-256
`2a31195d3769c0b0fd0a4906201666108834848db768af11de1d2cef7cd35e65`.
The actual TinyStories 260K teacher/trunk is the unmodified pinned MIT-origin
checkpoint previously documented in [W20](W20_NATIVE_IQ_PRETRAINED.md),
revision `499bc8821c6b12b4e53c5bffcb21ec206f212d81`,
SHA-256 `270cba1bd5109f42d03350f60406024560464db173c0e387d91f0426d3bd256d`.
All public weights are fetched and checksum verified as optional reference
inputs; no model weights are added to this repo.

## MX01 — actual native vision crop and ragged media/text prompt

- `native_prompt::Projector`: explicit checked RGB patch-MLP GGUF profile,
  channel normalization, row strides, patch geometry, learned matrices,
  GELU and projected embeddings. Independent F64 on generated fixture:
  32 projector values max 9.85105e-8, native prompt decoder 63 logits max
  1.34680e-7.
- `native_prompt::siglip::VisionModel`: actual Idefics3 legacy GGUF profile,
  198 active tensors, patch convolution (CHW within patch), learned position
  table, 12 bidirectional transformer layers, six borrowed native compact
  projections per layer, layer norm/residual/GELU, post norm, edge-padded
  pixel unshuffle and trained connector. Type, dimensions, metadata,
  work/pixel/file/weight bounds, crop positions and cancel gates are checked.
  Legacy reversed FFN naming is resolved by exact validated tensor shapes.
  No float unpack of the borrowed matrix set.
- Actual checksum-pinned model, 64×64 RGB crop with 5 padding bytes per
  input row, learned position-grid origin [2,3], 16 patches into one
  576-channel media vector. 93,510,912 scalar weights in 103,756,800
  encoded payload bytes; 74 native linear calls/1,375,469,568 scalar
  multiply-add terms and 36,864 attention scores. Native output compared
  against independent same-file GGML F32 products (actual decoded Q8
  logical weights) and independent reference layer attention/norm:
  12,288 final feature values max absolute 2.57492e-5, relative L2
  6.57916e-6; 576 trained connector values max absolute 1.33514e-4,
  relative L2 3.98601e-6.
- `PromptSession` and common native decoder input path: ragged text/media
  spans, explicitly declared axis-interleaved rotary positions, text
  advances after max occupied axis; complete-span rewind, fork and
  transactional invalid/cancel handling. Native scalar axes can be
  selected for conventional Llama. The actual pinned SmolVLM language
  weights accept the real vision media vector between two text tokens
  in native execution. Upstream public llama C mixed token/embedding
  interface consumes exactly the same vector and scalar positions.
  Strict logical F32 decoded equivalent reference: **147,840** logits,
  max absolute 9.29832e-5, relative L2 5.52748e-6, exact argmax 3/3.
  Separate original same-packed Q8 reference (upstream activation
  quantization versus Aixr F32 accumulation): relative L2 4.25206%,
  max abs 0.761047, exact argmax 3/3, **outside predeclared 4% budget**;
  this is diagnostic, not the strict acceptance. Temporary decoded
  reference weights are generated in native Rust, then removed.
- Actual pinned unmodified TinyStories mixed token/projected synthetic
  RGB embeddings also pass 3,072 actual llama.cpp logits, max 1.28746e-5,
  relative L2 3.81849e-7, exact argmax. Standard GGUF informational
  provenance metadata gained a strict bounded typed indexed schema
  (actual model and dataset records, tags/languages; unknown fields
  still reject), not interpreted or fetched.

Qualification: bounded original native multimodal patch/projector and
media prompt execution with actual matching pretrained model files and
independent numerical evidence. Not upstream official SmolVLM image resizing,
tiling, chat template, visual special-token protocol or arbitrary Qwen2VL
mRoPE. Native raw RGB crop and explicitly supplied positions only.
Canonical 512×512 execution is shaped but not measured; unsupported
modalities rejected by typed API. No model-wide performance claim.

## MX03 — architecture-declared shared KV

`SharedKv::load_plan` validates a GGUF metadata-only sidecar bound to the
exact native trunk hash, explicit uniform causal profile, and one self-or-
earlier source layer per consumer. The existing standard-family trunk
provides uniform head/KV dimensions and one rotary/window profile; a
nonuniform/window declaration rejects. Transitive aliases resolve to one
cache slot. Read-only consumers do not execute K/V projections or allocate
resident pages; only source owners append. COW forks and rewind preserve
source ownership, snapshots serialize only unique resident payloads, with
source map/model identity/checksum/size/budget checks.

Actual pinned TinyStories 260K pretrained weights, explicit derived
architecture sidecars (not claimed to be the base model authors' native
KV-sharing declaration), three source layouts over eight tokens. Independent
F64 layer-major reference decodes actual checkpoint and physically duplicates
source payload for each consumer. 12,288 true native logits, max abs
1.16146e-5, max rel L2 2.20809e-7. All self map resident payload 10,240 B
and physical backing 20,480 B. Five-layer shared map [0,0,0,0,0] retains
2,048 B logical unique payload and 4,096 B actual backing, 80% reduction
in both actual cache and unique payload, no stale alias on fork/rewind.
Mixed map [0,0,2,2,4] retains 6,144 B unique payload/12,288 B physical backing.
Independent generated fixtures also pass 432 logits, max abs 1.39148e-7;
mutating unowned consumer K/V matrices leaves shared output bit-identical,
while standard distinct-KV output changes. Invalid direction/foreign model,
unsupported profile, capacity and corruption reject.

Qualification: explicit bounded uniform shared-KV architecture with actual
licensed pinned trunk plus source sidecars and independent expanded native
reference. No claim of full Gemma4/Gemma3n architecture loader or per-layer
mixed SWA/rope type support.

## MX04 — actual learned predictor block and target verification

`Predictor` accepts independently validated `aixr-nextn-v1` GGUF:
separate embedding/hidden norm, concatenated learned projection, gated
residual MLP and vocabulary head. Exact trunk hash and active tensor set,
shape/finite/budget checks; frozen trunk and predictor intermediate weights
during bounded native teacher-label cross-entropy SGD training of the
classifier. Actual export/reload of learned predictor weights. No supplied
draft distributions: proposals generated by this actual block.

Actual pinned TinyStories pretrained teacher, 26 examples in four histories,
312 native classifier SGD updates: initial CE 6.2381133 → 1.1281634,
teacher argmax matches 0→22. Trained 179,648-byte GGUF reloaded and
verified: 17 committed target tokens (two accepted drafts, rest rejected
and corrected), 8,704 bit-exact target logits against independent solo
native trunk, no stale cache. No claim of speed increase or generalization;
training and validation sample small. Separate synthetic F64 block
state/logit max absolute 6.1950e-7/3.2798e-6 and exact native verifier.

Greedy and stochastic correction paths. Native actual learned q and target
p normalized in f64; acceptance min(1,p/q), rejection sample from
positive p−q, no bonus token. Actual 1,024 seeded sampling sessions,
176 accepted proposals, first-token marginal max absolute empirical error
0.0373243, independent mathematical marginal identity and normalized p/q
at every tested position; actual target logits replay exactly. RNG
and session publish only at success, native checkpoint/fork/reload retains
target KV and predictor-bound last token/hidden/logit state, corruption and
foreign predictor rejected. No claim of direct Qwen3.5/DeepSeek next-N
attention/MoE checkpoint compatibility; this is a separately defined
native learned predictor with trained fixture.

## Reproduction

No Python runtime or vendor build is required. The reference scripts
fetch immutable public files only when absent, validate hashes, and
call pinned actual native libraries. Existing native model regression
commands remain valid.

```sh
cargo test --locked -p aixr-compact-decoder --test native_prompt -- --nocapture
cargo test --locked -p aixr-compact-decoder -p aixr-model-loader
cargo clippy --locked -p aixr-compact-decoder -p aixr-model-loader --all-features --all-targets -- -D warnings
LLAMA_SOURCE=<pinned-source> LLAMA_LIB_DIR=<native-bin-dir> \
  bash crates/aixr-compact-decoder/tests/reference/run_native_prompt_reference.sh
LLAMA_SOURCE=<pinned-source> LLAMA_LIB_DIR=<native-bin-dir> \
  bash crates/aixr-compact-decoder/tests/reference/run_siglip_crop_reference.sh
```

For the optional real SmolVLM reference, allow approximately 1 GiB temporary
disk for model files and decoded reference; use `AIXR_VISION_ASSETS` and
`AIXR_PRETRAINED_ASSETS` for verified already-fetched assets. The actual
software-only CPU comparison is not physical accelerator qualification.
