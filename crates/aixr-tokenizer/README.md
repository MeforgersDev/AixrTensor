# aixr-tokenizer

Native deterministic byte-level BPE. Explicit merge pairs ordered by rank,
initial symbols are the 256 raw byte tokens, and lowest rank then leftmost
position wins. A priority heap and linked symbol indices avoid rescanning
the whole sequence after every merge. Candidate generations and adjacency
checks discard stale heap entries. Every merge must concatenate its left
and right payload exactly, use previously constructible inputs, and have
a distinct pair; all ordinary tokens must be reachable. Vocabulary byte
payloads and special labels are individually unique. Every raw byte must
have a token, including zero and invalid UTF-8 bytes.

No Unicode normalization, case folding, regex pre-tokenization, whitespace
rewrite, BOS/EOS insertion, language-specific rules, unknown token fallback,
SentencePiece, Unigram, GPT or Llama/Gemma compatibility claim. Token IDs are
the explicit indices in the supplied vocabulary, not automatically inferred
from rank. Empty input returns empty output.

Special encoding policy:
- Literal: never emits special IDs, treats all input as ordinary bytes.
- Reject: reject any special-label occurrence.
- Recognize: greedy longest matching label at current byte position; labels
  are separated from ordinary BPE segments and merges cannot cross them.
  Duplicate labels are rejected, making ties impossible.

Decode policy: Render includes the UTF-8 special label; Skip removes it;
Reject errors. decode_bytes preserves arbitrary byte sequences; decode
requires the concatenated output to be valid UTF-8 (no replacement).

Limits bound vocabulary count/bytes, piece length, merge count, input bytes,
output token count, decoded bytes and logical encoding work. Work charges
segment bytes, candidate checks, heap inserts/pops and special-trie byte
inspections. It is not a wall-time or allocator/RSS guarantee. Parser
limits should also be set when parsing the enclosing GGUF.

## Explicit GGUF metadata dialect

Use aixr_gguf::parse first, then aixr_tokenizer::from_gguf. The following
keys are mandatory; unknown aixr.tokenizer.* keys reject. Non-tokenizer
metadata is ignored. This is tokenizer-only metadata support; the current
strict decoder loader does not yet accept extra tokenizer metadata in the
same model file.

| Key | Type |
|---|---|
| aixr.tokenizer.model | STRING exactly aixr-byte-bpe-v1 |
| aixr.tokenizer.pieces_hex | ARRAY of STRING; canonical lowercase hex for ordinary bytes, empty string at special IDs |
| aixr.tokenizer.special_ids | ARRAY of U32; parallel to labels |
| aixr.tokenizer.special_labels | ARRAY of STRING |
| aixr.tokenizer.merges | ARRAY of U32; consecutive left,right,result triples, ordered from lowest rank to highest |

Special arrays can be empty. Both raw-byte tokens and composed byte pieces
are stored as byte payloads, not UTF-8 token spellings.

## Validation

- Golden overlap/rank/tie cases and special-label policy.
- Exhaustive 16,383 binary inputs of length 0 through 13 against a separate
  slow global pair-search implementation, comparing exact token IDs and
  byte roundtrips.
- 200 seeded arbitrary raw byte inputs against the slow oracle, Turkish,
  Chinese, emoji, combining marks, NUL, whitespace, invalid UTF-8.
- Real serialized synthetic GGUF vocabulary metadata parsing and tokenization;
  complete truncation-prefix rejection and malformed schema/hex/merge/limit tests.

## Source comparison

Actual source checkout https://github.com/ggml-org/llama.cpp pinned
7b4e98e2c4df963fdcaed2dacd6cbd200a3d1ed1, MIT (repository LICENSE).
No source copied.

- src/llama-vocab.cpp, llm_tokenizer_bpe_session::tokenize (972 onward):
  uses regex/preprocessing and UTF-8 symbol segmentation then a ranked bigram
  queue, removes merged right symbols and inserts neighboring candidates.
  This implementation instead initializes raw 1-byte symbols and omits all
  pre-tokenization, with explicit generation-based invalidation.
- src/llama-vocab.cpp, llm_tokenizer_bpe_session::add_new_bigram (1159),
  llama_vocab::impl::load_bpe_ranks (2585), llama_vocab::find_bpe_rank (4933):
  pair ranks and rank-ordered merge processing. This metadata explicitly
  supplies left/right/result token IDs.
- src/llama-vocab.cpp, llm_tokenizer_bpe_session::tokenize output path
  (1100 onward) falls back to byte spelling when a symbol is not a token.
  Native requires every byte token from the outset and preserves arbitrary
  raw bytes in decode.
- src/llama-vocab.cpp, llama_vocab::impl::token_to_piece (4389) renders
  optional special tokens. Native policy is explicit Render/Skip/Reject.

Full llama.cpp same-input tokenizer execution **NOT_RUN**; custom metadata
and no pre-tokenizer deliberately differ from its supported model dialects.

### Executed external native BPE reference

Actual OpenAI tiktoken Rust source checkout
https://github.com/openai/tiktoken at commit
79dc2c0533685b893616c78160b5d9e40876e724, MIT (LICENSE).
Built native Rust with default features disabled, no Python feature/runtime.
src/lib.rs::_byte_pair_merge (140), _byte_pair_merge_large (47),
byte_pair_encode (200), and CoreBPE::encode_ordinary (360) implement ranking,
leftmost tie-breaking and byte-level merges, with the latter using a
regex segmentation and direct vocabulary lookup.

A separate harness used the same 256 byte IDs and composed token IDs
256:ab, 257:ba, 258:aba, 259:abab, 260:UTF-8 é, 261:aa, no special tokens,
and a regex (?s).+ to treat each nonempty string as one piece. Its real
encode_ordinary output matched all 11 compatible input fixtures:
overlapping merges, repeated aa, Turkish text, Chinese/emoji, combining
accent, NUL/newline, and a 140-byte repetitive input (large BPE path).
Captured actual outputs are in tests/tiktoken-observed.txt and asserted
by the conformance test. tiktoken ranks concatenated byte payloads,
whereas this crate requires explicit pair rules; alternative derivations
can therefore differ outside these fixtures. No general tiktoken model
or tokenizer compatibility claim. No external crate dependency in runtime.

## Strict standard GGUF tokenizers (native)
The explicit `from_llama_gguf` path implements scored Llama/SentencePiece-BPE
merges over UTF-8 symbols, metaspace, complete 256-byte fallback, and typed
BOS/EOS/UNK/PAD/EOT/EOM metadata. `from_gpt2_gguf` implements the reversible
GPT-2 byte alphabet, ranked native heap merges and Unicode-category lexeme
scanning for named GPT-2 (`gpt-2`), Llama3 and Qwen2 pretokenizers. It uses the
pinned Rust Unicode category table (1.1.0), not another tensor/tokenizer runtime.
Llama3's whole-lexeme token lookup is explicit. These paths use strict bounded
metadata, vocabulary and work limits. The custom BPE constructor remains
unchanged in behavior. `encode` never injects tokens; explicit
`encode_with_model_specials` applies metadata flags. `DecodeSpecial` governs
raw rendering, skipping or rejection. `detokenize` can strip the artificial
initial SPM prefix. Split UTF-8 is returned as bytes, not silently replaced.
Unknown normalization, user-defined/unused token types, unsupported pretokenizer
patterns, malformed maps/ranks and missing byte fallback are rejected.
Chat templates are metadata only, never executed. This is a strict supported
subset, not production vocabulary compatibility in general. The optional
`tests/reference/run_llama_spm.sh` uses actual pinned llama.cpp with five
independently generated GGUF fixtures; no upstream implementation is embedded.
