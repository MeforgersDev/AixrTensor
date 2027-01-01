# Native encoder-only BERT + WordPiece embedding (MODEL-X10)

Native Rust CPU BERT model accepts explicit checked architecture and
validated HF SafeTensors bytes (bare or bert-prefixed names) without
materializing dense weight matrices. Native F32 projections directly borrow
F32/F16/BF16 payloads; embeddings, token type and absolute position, key mask,
bidirectional multihead attention, residual affine LayerNorm and erf-GELU
feed-forward are implemented. CLS, mask-aware mean and optional standard
dense+tanh pooler are separately selectable; explicit L2 normalization.
Geometry, nonfinite weight/activation, aggregate weight, work and activation
limits checked. Explicit unused task-head policy; no silent missing weights.
The text runtime composes actual WordPiece with checked CLS/SEP and token
types, input offsets and strict length cap (no silent truncation).

## Scoped evidence

* Deterministic original synthetic SafeTensors 2-layer BERT: independent F64
  scalar dense math and Simpson-quadrature GELU, 12,072 comparisons across
  mask/pooling/normalization combinations, max absolute 2.38046265e-7.
  Future token influence and masked-token invariance each verified.
* Actual official pretrained [Google BERT tiny](https://huggingface.co/google/bert_uncased_L-2_H-128_A-2/tree/30b0a37ccaaa32f332884b96992754e246e48c5f),
  Apache-2.0 metadata, exact pinned revision
  `30b0a37ccaaa32f332884b96992754e246e48c5f`. Native encoder loads
  17,543,680 encoded model bytes, explicitly excludes 7 task-head tensors.
  2,948 independent F64 same-file comparisons, max absolute 3.60048407e-6.
  Cosine numerical retrieval ranking [0,1,2,3] matches independent oracle;
  this is not semantic retrieval benchmark accuracy.
* Actual pinned WordPiece vocabulary: known IDs for "Hello WORLD!" and
  text-pair segments, native text embedding bit-exact to direct token API.
* Both normal focused tests and both actual ignored pretrained gates pass.
  No external inference framework, no full workspace sweep. Native CPU
  numerical acceptance only; GPU deployment and broader SentenceTransformer
  architecture/normalization compatibility not claimed.

## Fixture provenance (do not commit weights)

Download `model.safetensors` and `vocab.txt` from the exact linked revision.
SHA256:
- model.safetensors: `7fb69ad9f6866d8983183c930e33828f326470bf6ad8bbb2ad4ed957a92e9414`
- vocab.txt: `07eced375cec144d27c900241f3e339478dec958f92fddbc551f295c992038a3`
- config.json: `508e1f01aae55d73355cbdd82609be2f43ba5a0d3428837adbe56cf8391f8b39`

Set absolute `AIXR_BERT_TINY` and `AIXR_BERT_VOCAB` paths. Run:
```sh
cargo test --locked -p aixr-compact-decoder --test bert_encoder
cargo test --locked -p aixr-compact-decoder -p aixr-text-runtime --test bert_encoder --test bert_text -- --ignored --nocapture
```
