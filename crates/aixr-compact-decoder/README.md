# aixr-compact-decoder

End-to-end compact-weight decoder-only inference for the strict original Aixr
GGUF dialect v1 described by aixr-model-loader. No general checkpoint claim.
Accepts file bytes and borrows encoded linear and embedding matrix payloads;
the lifetime of a model is bound to those bytes. F32, F16, BF16,
Q4_0 and Q8_0 matrices are supported; normalization vectors are floating
formats only and are decoded into owned F32 vectors.

Projection paths call aixr-gguf-matmul direct borrowed matvec, preserving
the activation F32 and increasing inner-index sum order of the dense
reference. No dense linear matrix is assembled, including output head.
Embedding lookup decodes only the selected row directly from packed bytes.
Native F32 RMSNorm, adjacent-pair full-head unscaled RoPE, grouped-query
causal attention, SwiGLU, residual connections and final logits follow the
same formulas as aixr-decoder. Per-layer F32 KV cache stores rotated keys
and unrotated values. Session append validates token IDs and aggregate work,
reserves cache, executes tokens causally, and rolls back logical cache
lengths/position on failure. Rewind and reset retain or discard prefixes.

Exact descriptor shapes and dialect metadata are checked; unknown
architecture, metadata, rotary conventions, unexpected/missing matrices,
unsupported types, invalid scales and nonfinite weights are rejected.
Uses the dense loader's shared expected-shape specification and decoder
configuration checks, **not** its dense model loading routine. Limits cover
file size, metadata/descriptor sizes, weight/cache elements, context,
layers, and aggregate projection plus attention dot terms per append.
These are logical bounds, not peak process memory or latency guarantees.

WeightReport separately records borrowed matrix payload, owned normalization
payload, total encoded weight payload, hypothetical fully dense F32 parameter
payload, and maximal KV payload. Entire original file remains caller-owned
and resident for borrowed access; owned vector/cache storage coexists with
it. Report excludes file headers/padding, metadata, allocator capacity and
temporary activations. It is not measured RSS or memory savings.
No quantized activation, quantized KV, batching, GPU, SIMD, mmap,
full pretrained checkpoint compatibility, training, generation/sampling
or performance superiority claim.

## Tested execution

The CLI accepts integer token IDs:
    cargo run -p aixr-compact-decoder -- FILE TOKEN [TOKEN...]

Actual original mixed-format synthetic checkpoint generated during test:
width 64, two layers, two query heads, one KV head, hidden 32, vocabulary 5,
context 8. The test writes a real temporary GGUF file and invokes the actual
CLI on IDs 0,3,1. Report and output observed:

    borrowed_matrix_bytes: 57096
    owned_norm_bytes: 1280
    encoded_weight_bytes: 57736
    dense_equivalent_bytes: 151296
    max_cache_bytes: 4096
    f32_matrices: 2, f16_matrices: 2, bf16_matrices: 2
    q4_matrices: 5, q8_matrices: 5
    position=0 token=0 logits=[-1.1075668, 0.5152707, -0.4776375, -0.00071163476, 0.9281313]
    position=1 token=3 logits=[-0.99229354, -0.066833645, 0.21277647, 0.0033050124, -0.02663237]
    position=2 token=1 logits=[-0.76928174, -0.22263199, 0.20714623, 0.1983324, 0.34184903]
    cache_payload_bytes=1536

Twelve independently seeded mixed-format two-layer checkpoints, six tokens
each, compare compact incremental vs dense loader layer-major full prefill
using exactly the same serialized bytes. All logits equal as native F32 values.
Test also compares rewind and reset, checks context dependence, analytic
zero-projection case with nonzero quantized embedding/output, finite
errors, rollback, malformed descriptor/dialect and budget rejection.
The earlier W6 actual tiny F16/BF16 checkpoint with five tokens was also
run through this CLI; all displayed logits matched the earlier dense run.

## Pinned source comparison

Actual upstream checkout https://github.com/ggml-org/llama.cpp commit
7b4e98e2c4df963fdcaed2dacd6cbd200a3d1ed1, MIT repository LICENSE.
No upstream code copied.

- src/models/llama.cpp, llama_model_llama::load_arch_tensors and
  build_arch_graph: explicit input/output and layer weight mapping,
  pre-RMS attention with rotary Q/K and residual, parallel gated SiLU
  feed-forward and residual, final normalization and output.
- src/llama-graph.cpp, llm_graph_context::build_norm/build_qkv/build_attn_mha/
  build_ffn: corresponding normalization, separate grouped projections,
  scaled attention and SwiGLU composition. Native implements a restricted
  bias-free, no-scaling, single-sequence subset.
- src/llama-kv-cache.cpp, llama_kv_cache::get_k/get_v and set_input_attn_mask:
  causal KV persistence and masks. Native uses an append-only prefix cache,
  not the upstream general slot management.
- ggml/src/ggml-quants.c, dequantize_row_q4_0/q8_0: packed representation;
  ggml/src/ggml-cpu/quants.c, ggml_vec_dot_q4_0_q8_0_generic and
  ggml_vec_dot_q8_0_q8_0_generic: integer Q8-activation dots with block scale
  aggregation. This bridge uses F32 activations rather than quantizing them;
  prior direct matrix crate verified exact-grid outputs and documented the
  real off-grid difference. No complete upstream tensor/runtime parity claim.

Full upstream same-checkpoint execution **NOT_RUN**: original fixture is
Aixr-specific dialect and not an upstream pretrained model. Actual comparison
is native compact inference vs native dense inference with identical bytes,
plus independent analytic case. No external inference engine in runtime.

## Opt-in standard Llama token-ID route

~~~sh
cargo run -p aixr-model-loader --example create_llama_fixture -- /tmp/aixr-llama.gguf tied
cargo run -p aixr-compact-decoder -- --llama-token-ids /tmp/aixr-llama.gguf 1 3
~~~

The native compact loader borrows encoded matrices from the validated
shared Llama geometry, including the tied output alias if the file omits
an output matrix. Logical output dot work is charged even when weights
alias. The default custom text/session ABI is unchanged. This supported
token-ID model subset does not establish tokenizer or arbitrary model
compatibility. The optional native same-file reference checker is under
`tests/reference/run_llama_reference.sh`; its llama.cpp library is
built externally and never becomes a runtime dependency.

The pinned CPU llama.cpp same-file checker actually executed W15 tied
and untied original standard GQA GGUF fixtures, one thread/F32 KV,
216 external logit comparisons, maximum absolute difference
1.192092895508e-7. Native dense and compact paths were exact in these
fixtures. See [recorded evidence](../../comparisons/results/w15-llama-token-ids.txt).
No general model or hardware throughput comparison is implied.

## Qwen2 and native KV snapshots
The explicit `load_qwen2` and CLI `--qwen2-token-ids` route implement the
standard uniform dense Qwen2 subset with full split-half RoPE and optional
separate Q/K/V and output biases. Native compact matrices remain borrowed;
owned F32 bias bytes are reported separately from norm bytes. Unsupported
architectures, sliding-window or scaled rotary variants, fused QKV, and other
unknown semantic extensions reject rather than silently falling back.
The optional pinned llama.cpp reference script compares full and step logits
for original tied and untied Qwen2 fixtures in addition to the existing Llama
fixtures, and a separate native F64 scalar oracle tests GQA/MHA, mixed storage,
biases, and cache continuation.

`Session::snapshot(max_bytes)` stores committed F32 K/V in a checked native
binary format. `Model::restore_snapshot` validates exact full-file model
SHA-256, shape, geometry, byte limits, finite data, and checksum, then restores
the native cache without running projections or prefill. This is a trusted
data-only snapshot, not an authentication mechanism. It does not store token
history or prior logits; text sessions have an explicit combined native-state
format.

## Explicit-head standard models, numbered shards and resident CPU paging

The native compact loader adds original Gemma (not Gemma2/3/4) and dense
Qwen3 token-ID subsets with explicit head dimensions, split-half rotary,
family-specific activation/normalization and tied output rules.
`load_gemma` uses native FP32 GELU; opt in to
`with_gemma_fp16_gelu()` for the binary16 GELU rounding of pinned GGML's
CPU table. The different policy has a different snapshot identity.
`load_qwen3` requires Q/K head norm tensors and validates geometry before
loading any weights. No arbitrary checkpoint compatibility is inferred.

`load_shards` consumes an exact ordered numbered GGUF set using borrowed
per-file payloads, not a concatenated copy. For immutable caller-owned
files, `aixr_gguf::MappedFiles::open_immutable` offers bounded read-only
mappings under an explicit unsafe immutability contract. Prefer owned reads
for untrusted/mutable files. See the `decode_shards` example.

A session's native F32 CPU KV cache consists of 16-token reference-counted
pages. Fork is no-replay, with COW for partial tails; rewind exposes only
the committed prefix. `page_report` separates logical payload from
retained backing. `PrefixStore` performs exact model-bound longest-prefix
reuse with bounded RAM LRU and optional private disk spill of native
snapshots; checksum integrity is not authentication. No external adapter
is accepted, and scratch files are not a portable/persistent model cache.

`Model::append_batch` executes actual ragged native projections over all
active sequences, packed causal attention scores and isolated native KV
pages; reports actual dispatch/decode/dot counts, with checked total work
and transactional rollback across sessions. This is CPU execution, not a
physical accelerator or multi-model serving performance claim.
