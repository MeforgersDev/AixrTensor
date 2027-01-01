# Native recursive grammar and tokenization

## MODEL-X04: bounded recursive decoding

`aixr_text_session::CfgGrammar` compiles a productive byte context-free grammar.
Incremental Earley charts recognize arbitrary left/right recursion, epsilon
rules and ambiguity without recursive backtracking. Productivity pruning
rejects nonterminating dead alternatives; closure deduplicates items and
handles nullable completion independent of discovery order. Construction,
chart items, input bytes and work are separately bounded. Candidate
transactions preserve the current chart on rejection or resource error.

`CfgGrammar::from_gbnf` accepts one named rule per physical line, rule
references, alternatives, UTF-8 literals, byte classes/ranges, groups and
postfix ?, * and +. Escapes include byte hex and common control characters.
Unsupported syntax (including arbitrary Unicode scalar classes, multiline
rule continuations and bounded-repeat braces) is explicitly rejected.

`CfgGrammar::from_json_schema` compiles a typed schema subset for recursive
JSON, strings and string enumerations, booleans/null, integer/number, finite
bounded arrays, required canonical-order objects with no extra properties
and AnyOf. It is deliberately **not** an arbitrary JSON Schema document
parser; optional properties, arbitrary order, numeric bounds, references,
unique items and exclusive OneOf are not claimed. JSON string raw UTF-8
requires valid Unicode scalar sequences; JSON escape syntax is accepted.

`CfgSession` uses the real native Session and tokenizer. Each candidate
piece advances a temporary chart, EOS is admitted only when accepted, and
masking precedes sampler/RNG/model mutation. Explicit budgets are enforced;
the existing DFA and speculative wrapper are unchanged. CFG speculation,
full GBNF compatibility and arbitrary JSON Schema remain open.

### Scoped evidence

- Exhaustively compared 4,095 parenthesis words of length 0..11 against an
  independent depth-counter oracle with left recursion and epsilon.
- Recursive nested JSON-like expressions, UTF-8 bytes split across pieces,
  quantifiers, dead language pruning, malformed grammar and transactional
  limits.
- Canonical typed JSON object/array restrictions and strict UTF-8 rejection.
- Actual small native model fixture: ordinary token and multi-byte merge
  candidate mask, inadmissible control/EOS, exact generated token, EOS, and
  failure before model history mutation.

Five dedicated tests passed; no upstream llama.cpp parity claim.

## MODEL-X05: weighted Unigram and WordPiece

`Tokenizer::new_unigram` extends the actual native Tokenizer encode/decode
entry points using a weighted byte trie and reverse Viterbi dynamic program.
Each byte has a lossless fallback; finite token log scores maximize total
path score, with lowest token ID as deterministic lexicographic tie-break.
Existing special-recognition policies and bounded work/outputs are reused.
No SentencePiece normalization, protobuf/GGUF Unigram loader or upstream
model parity is claimed.

`WordPieceTokenizer` implements greedy longest-prefix and continuation
matching, whole-word unknown fallback, Unicode lowercase, explicit
combining-mark removal, punctuation/CJK splitting, control/whitespace
cleaning, and original UTF-8 byte ranges through normalization. The
canonical decoder is intentionally not lossless. Full NFD/NFKC, arbitrary
pretokenizer configuration and standard model import remain separate.

Three dedicated tests passed: 1,023 exhaustive weighted segmentation/path
oracles with exact byte roundtrip; UTF-8 and special policy; invalid scores
and work budgets; multilingual WordPiece case/offset/continuation and
whole-word unknown checks. These are scoped native tests, not the full
workspace test sweep or external tokenizer parity.
