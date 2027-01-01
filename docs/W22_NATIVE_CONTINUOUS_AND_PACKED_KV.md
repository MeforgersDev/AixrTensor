# Native continuous requests and packed head caches (W22)

The native Vulkan model now exposes opt-in per-token/head symmetric Q8 and
Q4 KV storage. The wire row is one positive normal F32 scale followed by
32-bit words of two's-complement codes, with zero-filled unused tail lanes.
Code bounds are [-127,127] and [-7,7], round-to-nearest ties-to-even. A zero
row stores scale 1. The tiny-scale floor and max-scale overflow adjustment
are explicit. This is Aixr's own format, not a claim of GGML Q4_0/Q8_0
wire compatibility.

- `VulkanModel::upload_for_cache` admits against selected resident cache
  geometry; default `upload` and F32 behavior remain.
- Native pack and native online-softmax GQA attention are separate actual
  SPIR-V kernels. The attention directly unpacks K/V in arithmetic.
  No dense K/V staging or host quantization occurs. The explicit decode
  API is for qualification / caller-requested conversion.
- Model sessions can mix F32, Q8 and Q4 caches within a grouped wave;
  packed caches retain independent 32-token native pages. A fork shares
  completed page allocations; an append copies only a partial tail page;
  rewind shares complete pages and copies only a truncated tail. Each page
  consumes packed K/V directly. Multi-page attention computes per-page
  (maximum, exponential mass, normalized average), then merges these
  summaries in a separate native kernel.
- A versioned, identity-bound, checksum-checked snapshot transfers raw
  packed bytes explicitly. It validates all metadata/geometry/codes before
  allocation; failed restore preserves prior committed state. SHA-256
  supplies integrity, not authentication.
- `ContinuousScheduler` operates native grouped waves, with dynamic
  admission, request-local deterministic greedy/temperature RNG,
  explicit deadlines, cancellation, token/work limits, bounded tracking,
  retained and transaction logical KV caps, and replay after cache eviction.
  Protected primary replay avoids starvation; unrelated request arrival or
  preemption does not consume another request's RNG. Only rows ready to
  sample transfer their logits. GPU backend memory cap remains independent.

**Scope:** the scheduler is a synchronous caller-driven tick engine rather
than a network server. Cache preemption replays history. F32 retains the
original contiguous cache path; Q4/Q8 use persistent packed row pages.
The page table is bounded host metadata of native handles, not a global
cross-request GPU-addressed allocator. Partitioned attention is validated
for finite all-visible GQA decode, not the full dense/masked/prefill/tiled
attention family or general arbitrary tensor graph serving. Actual device payload/driver
allocation/data-transfer counters are reported separately; no physical
GPU throughput claim is made.

## Qualification

Rust native test entrypoints (software Vulkan explicitly selected):

```sh
cargo test --locked -p aixr-vulkan --test packed_kv
cargo test --locked -p aixr-vulkan --test packed_kv -- --ignored --nocapture
cargo test --locked -p aixr-compact-decoder --features vulkan-model --lib continuous
cargo test --locked -p aixr-compact-decoder --features vulkan-model --test vulkan_model -- --ignored --nocapture
```

Mesa llvmpipe 25.0.7, validation enabled:

* 19,120 packed/dequantized/attention scalar comparisons against independent
  F64 references, six widths 1/4/7/33/65/129 and Q8/Q4, absolute attention
  error max ~1.133e-7; actual packed payload 6,104 vs dense 26,768 B, no
  native tensor payload upload during device pack/attention.
* 504 full packed model and mixed grouped row comparisons, independent
  layer-major F64 fixture reference, abs max ~1.481e-7, actual cache
  payload 1,152 vs dense 2,304 B; fork + rewind exact output replay.
* Native snapshot tests: 81 exact continuation logits, packed checkpoint
  payload 96 vs F32 192 B; identical serialized wire on restore,
  malformed checksum and recomputed nonfinite payload rejected before
  native writes. Empty snapshot reset verified.
* Native partitioned packed attention, 1,624 independent F64 outputs with
  absolute max ~5.945e-8, 130 page summaries merged, up to 513 key rows,
  width 65 and ragged tail pages. COW prior page handle identity, exact
  raw snapshot round trip, zero payload uploads, actual tail-only copy and
  summary-copy byte counters verified.
* Full model across the 32-row page boundary, 35 tokens per format:
  630 independent F64 logits, max abs ~1.537e-7; eight K/V page allocations,
  four full pages shared with the prior fork; native payload/backing
  1,120/1,120 B, zero prior-prefix copy at the new page boundary,
  tail-only copy accounting and exact snapshot/rewind replay.
* Continuous F32, Q8, Q4 same seeded solo trajectory after dynamic arrival:
  each 13 preemptions, 36 replay evaluations, maximum three rows per wave;
  5,268 / 5,752 / 5,752 actual native dispatches, 360 explicit sampled
  logit readback bytes per format. 27 generated token comparisons,
  deadline/cancel, logical caps, monotonic clock and zero retained KV
  after all requests finish. No physical GPU runs.

Reference design sources, independent implementation:
[vLLM scheduler/cache](https://github.com/vllm-project/vllm/tree/3a5cc38a7b0b9ef7c17dc670ca186c3c651c1373/vllm/v1),
[llama.cpp KV cache](https://github.com/ggml-org/llama.cpp/blob/7b4e98e2c4df963fdcaed2dacd6cbd200a3d1ed1/src/llama-kv-cache.cpp).
