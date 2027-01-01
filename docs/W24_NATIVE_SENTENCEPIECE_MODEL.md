# Native SentencePiece Unigram ModelProto import (MODEL-X05)

New `aixr-tokenizer::sentencepiece_model::SentencePieceModel` reads original SentencePiece binary ModelProto files without protobuf libraries, external runtime, Python or reserialized vocabulary. Strict bounded varints, fields, wire types, duplicate singleton fields, UTF-8, finite scores, valid types, control IDs, complete byte fallback and vocabulary caps. Unknown trainer metadata does not affect inference. Unsupported model types and denormalizer reject explicitly. Native vocabulary trie handles normal and user-defined pieces, byte fallback consumes Unicode UTF-8, adjacent unknown spans merge. Viterbi scores and tie precedence follow actual upstream deterministic Unigram path. No implicit BOS/EOS injection.

The normalizer consumes the file's actual embedded Darts double-array normalization trie and NUL-terminated output table with checked addresses, UTF-8 and structural validation: longest-prefix substitution, Unicode compatibility folding from the model, dummy whitespace prefix or suffix, escaped whitespace and optional trim. User symbols are matched before normalization. `encode_with_offsets` preserves original UTF-8 byte spans through normalization expansion/contraction, adjacent unknown fusion, and zero-width spans. Byte fallback assigns the original character span to its last byte token. `decode` is canonical normalized reconstruction (control skipped, unknown surface), not lossless original-text reproduction. Invalid UTF-8 byte-token output rejects; no custom denormalizer, BPE ModelProto, sampling/n-best, or general HF added-token or tokenizer.json import claimed. Other BPE and WordPiece pathways remain separately implemented in existing project.

Reference source Apache-2.0 SentencePiece v0.2.0 exact [17d7580d](https://github.com/google/sentencepiece/tree/17d7580d6407802f85855d2cc9190634e2c95624): `src/sentencepiece_model.proto`, `src/normalizer.cc` Normalize/NormalizePrefix/DecodePrecompiledCharsMap, `src/unigram_model.cc` EncodeOptimized, `src/sentencepiece_processor.cc` PopulateSentencePieceText. Model-driven normalization means no generic Unicode NFKC approximation. Imported no upstream source code.

Actual independent official SentencePiece **0.2.0** executables `spm_encode`, `spm_decode` and official C++ `EncodeAsImmutableProto` byte offsets via small standalone `tests/reference/sentencepiece_offsets.cc` adapter. Debian distribution packages sentencepiece_0.2.0-1+b3_amd64.deb SHA256 5c28ca5c005560607cc7073ecff7c71243159b849eca4bd3d3efc2f92e82b175; libsentencepiece0_0.2.0-1+b3_amd64.deb SHA256 027d07122d3380391b50ce938c8fa7dccd001a007480454efad8997bbcb1d59e. No dependency at runtime or fixture checked in.

Official Apache-2.0 model assets:
- google-t5/t5-small, revision df1b051c49625cf57a3d0d8d3863ed4d13564fe4, spiece.model SHA256 d60acb128cf7b7f2536e8f38a5b18a05535c9e14c7a355904270e15b0945ea86, 32,000 model pieces, nmt_nfkc, unknown ID2, eos1, pad0, no BOS, no byte fallback.
- google/mt5-small, revision 73fb5dbe4756edadc8fbe8c769b0a109493acf7a, spiece.model SHA256 ef78f86560d809067d12bac6c09f19a462cb3af3f54d2b8acbba26e1433125d6; nmt_nfkc, same control IDs, **byte fallback enabled**.

Corpus 1,207 inputs per asset: English, Turkish, composed/decomposed accents, Chinese/Japanese/Korean, Arabic, Cyrillic, compatibility ligatures/numerals, emoji and ZWJ, NBSP and narrow spaces, control character, empty and whitespace, repeated paired combinations. Exact ID, canonical decode, and original offset comparisons are separate. Synthetic non-fixture tests verify malformed protobuf, strict unsupported denormalizer/duplicate trainer, truncated fields, unknown fusion, byte fallback, control skip, user-defined token and work-limit rejection.

Reproduce with official matching CLI and development headers:
```sh
g++ -std=c++17 -O2 -Wall -Wextra -Werror crates/aixr-tokenizer/tests/reference/sentencepiece_offsets.cc -lsentencepiece -o /tmp/spm_offsets
export AIXR_SPM_ENCODE="$(command -v spm_encode)"
export AIXR_SPM_DECODE="$(command -v spm_decode)"
export AIXR_SPM_OFFSETS=/tmp/spm_offsets
curl -fL https://huggingface.co/google-t5/t5-small/resolve/df1b051c49625cf57a3d0d8d3863ed4d13564fe4/spiece.model -o /tmp/t5-spiece.model
curl -fL https://huggingface.co/google/mt5-small/resolve/73fb5dbe4756edadc8fbe8c769b0a109493acf7a/spiece.model -o /tmp/mt5-spiece.model
for m in t5 mt5; do AIXR_SPM_MODEL=/tmp/$m-spiece.model cargo test --locked -p aixr-tokenizer --test sentencepiece_model -- --ignored --nocapture; done
```

T5 actual PASS: 1,207 inputs 5,835 exact token IDs, 11,670 exact original byte offset endpoints, 1,207 decoded strings exact.
mT5 actual PASS: 1,207 inputs, 4,654 exact token IDs, 9,308 exact original byte offset endpoints, 1,207 decoded strings exact. Combined 2,414 inputs, 10,489 IDs, 20,978 endpoints, 2,414 outputs. Bounded MODEL-X05 acceptance complemented by W23 native WordPiece normalization and offset tests, this is actual official SentencePiece runtime parity for these two multilingual models, not unrestricted tokenizer equivalence.
