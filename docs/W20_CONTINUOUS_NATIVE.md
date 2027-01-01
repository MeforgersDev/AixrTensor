# Continuous native CPU generation and partial-prefix residency

## Actual execution path

`aixr-text-session::ContinuousScheduler::tick` selects requests from a
persistent FIFO. Each request maintains its own prompt, emitted token history,
output bytes, sampler state and actual optional compact decoder. A chunk is
bounded by the common batch output/workspace/dot/token limits, the request's
cumulative dot-term budget (including recomputation), and page-backed residency.
Arrivals can occur between ticks, including while earlier requests are decoding.
A tick invokes one native `aixr_compact_decoder::Model::append_batch` on disjoint
mutable decoder sessions with ragged token slices, not a loop of solo calls.
The native implementation shares packed weight projections in each round and
uses per-sequence attention score segments. Generated EOS never enters KV;
byte-limit rejection does not mutate sampler state; stream events are emitted
only after a committed native result. A failure from the transactional native
batch terminates its participating requests with explicit error status.

A request may be queued without allocating its entire context. Its maximum
context must fit by itself; aggregate reservation is based on the next
scheduled position, rounded to existing decoder page geometry. Cache capacity
includes actual key/value vector capacities, rather than just currently visible
tokens. A head request keeps priority until it has made forward progress
through prefill/replay and generated a token, avoiding recomputation livelock
when one context fits. Finished/cancelled requests release decoder ownership
but retain their readable result; release removes that result. Logical tick
deadlines produce deterministic timeout; cancellation is between ticks, not
in-flight kernel abortion. Under pressure the newest non-selected ready
requests are deterministically evicted. Reconstruction uses committed prompt
and generated history, preserving samplers, token identities and previously
committed next-token logits during incomplete replay.

Optional `ContinuousPrefixConfig` enables a native model-scoped cache with
full token-vector keys, partial-tail identity and actual COW page forks,
populated only by committed decoder execution. Admission chooses the longest
matching exact prefix subject to available charge. Existing live requests
cannot be altered by cache eviction or invalidation. Cap accounting charges
request and prefix references conservatively (shared pages may be charged
more than once), and includes prefix token/logit vectors. This is not process
RSS. LRU eviction moves to a low watermark during insertion pressure;
scheduler pressure removes cached entries before preempting live requests.
Stats expose hits, reused tokens, partial inserts, entries, charged/evicted
bytes and invalidation. PrefixStored stream events identify the originating
request, token boundary and charge. Request page reports expose actual shared
page counts. Preempt events report capacities released from request ownership;
shared cache pages can remain physically allocated. There is no untrusted
external KV import on this path. Existing disk-prefix checksum/corruption
tests remain separate; this cache is in-memory only.

CLI:
```sh
cargo run --release --locked -p aixr-text-session -- continuous model.gguf 32 8 67108864 200 "first prompt" "second prompt"
```
The CLI emits per-request stream events and final status, tokens, bytes,
native projection statistics and resident backing bytes. Incomplete or failed
requests cause a nonzero exit. The CLI uses the existing custom GGUF text
engine; Rust callers can select its supported standard GGUF families.

## Reference-source comparison (not upstream runtime parity)

Read source and top-level license from vLLM
[`3a5cc38a7b0b9ef7c17dc670ca186c3c651c1373`](https://github.com/vllm-project/vllm/tree/3a5cc38a7b0b9ef7c17dc670ca186c3c651c1373),
Apache-2.0 (license SHA-256 `c71d239df91726fc519c6eb72d318ec65820627232b2f796219e87dcf35d0ab4`).
No source code was copied into AixrTensor.

| Reference file/symbol | Observed capability | Independent native counterpart |
|---|---|---|
| `vllm/v1/core/sched/scheduler.py:804 Scheduler.schedule`, SHA-256 `5e4f5a97e7066df17d6147b85f963f171aa37b7d7fe6e8e0cb09fb07e809d6b7` | Allocate bounded tokens according to computed versus total request tokens; chunked prefill and decode in common scheduler | `ContinuousScheduler::tick`, `Model::append_batch`; actual native CPU packed matrices and ragged attention |
| Same file `Scheduler._preempt_request:2102` | Free request blocks, reset computed position, queue preempted request while preserving output history | Native CPU page-owner release and bounded history replay |
| `vllm/v1/core/kv_cache_manager.py:597 KVCacheManager.allocate_slots`, SHA-256 `997d5a024d7ccdca834ce3e6693405fcf3f8bf641023c24f7fd2d210eb91998c` | New computation and prefix-hit allocation accounting | Checked next-position capacity, aggregate pressure and actual page report |
| `vllm/v1/core/block_pool.py:421 cache_partial_block`, SHA-256 `cdee06bbc79f6bf66c7d6a86053963f961eb10e41d88d4dc0eeaed5a63d47d62` | Lookup metadata reaches an existing partially filled block by prefix boundary; eviction removes aliases | Model-scoped exact token vector identity, COW partial-tail forks, LRU eviction and invalidation |

The second source check was llama.cpp
[`7b4e98e2c4df963fdcaed2dacd6cbd200a3d1ed1`](https://github.com/ggml-org/llama.cpp/tree/7b4e98e2c4df963fdcaed2dacd6cbd200a3d1ed1),
MIT license (SHA-256 `94f29bbed6a22c35b992c5c6ebf0e7c92f13b836b90f36f461c9cf2f0f1d010d`).
In `tools/server/server-context.cpp` (SHA-256 `f05fd0f1014c6bbd50cb0340919d25776aa2279642848d2d856af3cd7b0dc84d`),
`update_slots:3890` drives shared pre-decode/batch/post-decode,
`pre_decode:4111` fills bounded continuous batches with preempted-history replay
at line 4385 and prompt chunks at line 4840. Our independent CPU scheduler
implements the same bounded request lifecycle, not their server protocol.

Tests compare actual native execution of the same concrete nonzero packed
fixture to the independent solo decoder route, not to a simulated scheduler.
No vLLM executable or general GPU throughput parity is asserted.

## Reproduction

```sh
cargo test --locked -p aixr-text-session -- --nocapture
cargo clippy --locked -p aixr-text-session --all-targets -- -D warnings
cargo test --locked -p aixr-text-session --release --test continuous independent_same_input_projection_measurement -- --nocapture
```

The new integration suite checks actual CLI success/tick-limit failure,
late arrivals, mixed prompt/decode, deterministic sampled IDs, byte-limit
noncommit, EOS semantics through the existing sampler, zero token budget,
physical KV page capacity with one and multiple page boundaries, reclaimed
request backing, work exhaustion, logical timeout and cancellation,
shared partial-tail identities, divergent COW branches, cache invalidation,
eviction precedence, and invalid token refusal with unmodified cache state.

The strongest randomized pressure comparison checked 72 concrete request
histories across 24 deterministic seeds/configurations, 140 exact emitted
tokens and 54,908 exact logit values at emitted-token and terminal boundaries.
31 real page evictions and 137 actually recomputed tokens were observed.
The fixed pressure test under a 2,048-byte page allowance checked 54 ticks,
9 evictions releasing 18,432 actual request backing bytes, 36 replayed tokens,
exact final logits/IDs/bytes/RNG. The multi-page 40-token model context test
observed an 8,192 B planned backing peak and 24,576 B cumulative released
capacity in 20 ticks. The late-arrival mixed test ran 28 actual rows with 96
native projection dispatches and 185,472 scalar weight decodes in 9 ticks,
including 3 mixed prefill/decode ticks. Four final outputs matched solo
bit-for-bit. Partial-prefix branches each reused two tokens with actual
shared-page identity; all divergent outputs matched independent solo runs.
Four partial inserts, two hits, four reused tokens, two evictions (6,192
charged bytes) and 6,196 remaining charged bytes were observed before
invalidation. A dedicated pressure test evicted one cached entry (3,088 charged bytes) before any live-request preemption, while all three requests matched solo.

Same-input single-lane vs eight-lane execution on 8 concrete requests,
48 actual rows, exact resulting tokens/logits/RNG: 384 to 48 projection
dispatches and 741,888 to 92,736 actual scalar weight decodes. Debug elapsed
171.178 ms vs 63.800 ms in a single observation (the full suite while other
tests ran measured 405.737 vs 106.586 ms). Timing is environment-specific;
dispatch and decode counters are actual native execution counters, not
hypothetical estimates.

## Acceptance scope

- **X09 bounded native CPU completion:** actual mixed ragged scheduling, per
  request generation/events, exact solo parity, measured native work/latency.
- **X10 bounded native CPU completion:** dynamic page pressure, recomputation,
  ownership release, bounded replay, logical timeouts/cancellation and
  no-preemption exact parity.
- **X11 bounded native CPU/in-memory completion:** actual partial-tail COW,
  exact prefix identity with model-scoped ownership, LRU/watermark pressure
  priority, invalidation, invalid identity rejection, shared-page and
  charge lifecycle observations. The prior native disk prefix parser is
  independently exercised with corrupt payloads; this path does not accept
  serialized mutable KV.

Async GPU command batching, heterogeneous model instances in one scheduler,
host wall-clock service deadlines, GPU KV page allocators, cross-device
migration and vLLM executable comparisons remain outside this qualification.
