# Native CPU context shift and beam search

## MODEL-X06 — bounded native F32 context shift

`aixr_compact_decoder::Session::shift_context(keep, discard, max_rebuilt_page_bytes)`
keeps the prefix, removes the specified interval, and compacts the retained
suffix to contiguous native positions. Retained values are preserved exactly;
keys are rephased by the difference between their old and new rotary angles,
using the actual adjacent-pair or split-half frequency layout. Native decoding
continues from the shortened position without hidden-state replay.

Full prefix Arc pages retain their existing backing. A partial kept page and
surviving suffix pages are built transactionally before publication. Bad
geometry, work/capacity overrun, or nonfinite rotation leaves the original
session untouched. The report exposes logical payload, new page capacity,
retained complete prefix page count and rephased tokens. No-op and pure
suffix truncation do not rebuild pages. Existing F32 snapshots retain the
compacted cache exactly.

This is cache eviction/rephasing, **not equivalent to replaying only the
remaining original token IDs**, because retained K/V already encode their
historical hidden states. Advanced quantized/hybrid/multi-axis and GPU
resident context shifts are not claimed.

Scoped tests: actual Llama adjacent-pair and Qwen3 split-half native sessions,
20 shift scenarios across a 35-token cache, independent analytic reference
rotation plus direct native continuation from separately constructed
reference snapshot; 11,740 scalar comparisons, maximum cache difference
6.258487701416016e-7. Fork prefix backing sharing, untouched original
snapshot, no-op, suffix truncation and preflight cap failures checked.

## MODEL-X12 — native deterministic beam search

`aixr_text_session::Engine::beam_search_tokens` operates on actual native
decoder sessions, not a separate surrogate. At each iteration it scores
eligible tokens with raw-logit log-softmax and cumulative log probability,
ranks by length-normalized score and lexicographic token sequence tie-break,
retains terminal EOS paths without forwarding EOS into native KV, and
continues the selected running paths until none remain.

A configurable explicit allowlist, ordinary control mask, byte budget,
candidate score work cap, width cap and aggregate logical old-plus-new cache
cap bound search. Each selected candidate forks native Arc pages and commits
its chosen token. The stats report real decoder forks/decodes, logical
cache high-water accounting and observed shared page count. The cap is
logical, not an absolute allocator-level physical memory quota. This API
does not implement GPU beam batching, speculative beam or upstream scoring
convention parity.

Scoped tests: actual native model fixture exhaustively enumerated independent
three-choice, three-step branches (15 final hypotheses each for three
length-penalty values), independently computed probability/ranking oracle,
EOS and token-limit semantics. 25 native forks, 14 native decodes and a
shared page observed in each search. Width one matched native greedy
tokens/bytes with sufficient byte budget. Invalid work/cache/allowlist
rejected; no fitting ordinary piece terminates at ByteLimit without a native
decode. Four dedicated tests passed; full workspace sweep deferred.
