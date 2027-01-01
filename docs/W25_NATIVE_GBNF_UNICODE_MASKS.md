# Native Unicode GBNF and upstream-conservative piece masks

The Earley grammar remains a byte recognizer with transactional candidate
advancement and separate work/chart/input limits. GBNF now lowers Unicode
scalar classes, ranges, complements and dot into bounded unions of
lexicographic UTF-8 byte intervals, split at byte-width and surrogate
boundaries. The compiler supports scalar x/u/U escapes, grouped and
alternative continuation lines with comments, and bounded {n}, {n,m},
{n,} repetition with a 2,000 repetition cap plus existing rule/production/
symbol budgets. Invalid scalars, malformed groups and bounds reject.
The typed JSON schema compiler now emits a Unicode-scalar terminal for
non-ASCII strings; no implicit byte/Unicode ambiguity.

Default ExactPrefix admits mathematically viable UTF-8 prefixes. Optional
`CfgMaskMode::LlamaConservativeNegation`, selected via
`CfgGrammar::start_with_mask_mode` or `CfgSession::new_with_mask_mode`,
preserves exact full scalar recognition but uses llama.cpp's conservative
negated-class prefix rule at token-piece boundaries. This prunes only
active incomplete negative-class Earley items whose scalar interval
overlaps any forbidden scalar; alternative positive paths remain live.
All comparisons are charged against candidate work; native model RNG and
state are not changed by rejected candidates.

Pinned MIT llama.cpp commit
[7b4e98e2c4df963fdcaed2dacd6cbd200a3d1ed1](https://github.com/ggml-org/llama.cpp/blob/7b4e98e2c4df963fdcaed2dacd6cbd200a3d1ed1/src/llama-grammar.cpp),
source SHA256 f34521c32270f435d4c67ffad88b410ea6211738b40e77f5d4de0ff52de38217.
Actual upstream `llama_grammar_init_impl`, `llama_grammar_decode_utf8`,
`llama_grammar_reject_candidates_for_stack`, `llama_grammar_accept_token`
are compiled from this unmodified file and executed by the null-vocab
piece adapter, following upstream test-grammar-integration.cpp. Adapter
link shims only supply diagnostics and a fail-fast vocabulary callback
which is unreachable with a null vocabulary. No external model inference
or full tokenizer-ID mapping is claimed.

Same inputs include right-recursive nullable language, scalar ranges and
complement, split UTF-8 pieces, grouped multiline bounded repetitions,
recursive structured arrays and a canonical typed JSON object schema.
ExactPrefix intentionally differs in conservative negative-class masking:
for [^é😀], partial C3 has allowed completions (e.g. è) and blocked ones
(é); upstream rejects the incomplete piece, while ExactPrefix admits it.
The compatible mode is explicit rather than weakening default recognition.
The upstream parser does not support left recursion, already tested
independently in the native Earley path; unsupported token-ID grammar /
lazy trigger syntax and arbitrary JSON Schema remain outside this scope.

## Scoped results

7/7 native focused tests passed (4,095 independent Dyck words,
4,200 independent scalar interval comparisons plus strict UTF-8 and
model mask/session checks). Actual upstream same-input adapter test:
3,044 piece mask+accept comparisons per mode, including 1,522 fragmented
prefix cases. ExactPrefix 2,970 exact and 74 explicitly checked documented
negative-class divergence cases; LlamaConservativeNegation 3,044/3,044
exact with no divergence. Reproduce with
`LLAMA_SOURCE=... crates/aixr-text-session/tests/reference/run_grammar_reference.sh`.
No broad upstream or physical-device equivalence implied.
