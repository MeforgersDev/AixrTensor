# aixr-decoder

Native single-sequence decoder-only inference with F32 or F64 parameter and
accumulator arithmetic. No dependencies. The model is synthetic and accepts
explicit weight arrays; it is not a pretrained model loader.

Architecture: bias-free token embeddings; per layer, pre-attention RMSNorm,
Q/K/V projections, interleaved adjacent-pair RoPE on Q and K only, causal
grouped-query attention, output projection and residual; pre-FFN RMSNorm,
SwiGLU gate/up product, down projection and residual. Final RMSNorm and
independent vocabulary projection produce logits. Matrices are row-major
[output,input]. Query heads are mapped in contiguous groups to KV heads.

Model::prefill computes the sequence layer-by-layer without a persistent cache.
Model::session creates a cache borrowing immutable model parameters;
Session::append computes token-by-token, storing rotated K and unrotated V.
Session::decode appends one token. Rewind retains an existing prefix;
reset clears logical contents. Append validates tokens and sequence length
before execution, reserves cache capacity, and rolls back all cache lengths
and position upon numerical failure. Allocator capacity may remain.

Bounds: validated dimensions, even rotary head size, head divisibility, finite
weights and configuration, checked arithmetic in weight/cache sizes and sequence
length. Max elements bounds logical weight count and full cache count separately,
plus specific activation/output dimensions; not total process memory. Cache
bytes reports live numeric payload only. No finite result is promised for
extreme finite inputs: intermediate overflow detected by arithmetic checks is
an error. No SIMD, batching, parallelism, flash attention, paging, quantized
cache, rope scaling, sliding window, tokenizer, sampling, model format loader,
training, or runtime Llama/Gemma compatibility claim.

## Source comparison

Reference: https://github.com/ggml-org/llama.cpp pinned
7b4e98e2c4df963fdcaed2dacd6cbd200a3d1ed1, MIT (repository LICENSE).
Actual checkout inspected, no source reused.

| Upstream file/function | Behavior inspected | This module |
|---|---|---|
| src/models/llama.cpp, llama_model_llama::build_arch_graph (94 onward) | pre RMS attention norm, Q/K RoPE, Q/K/V attention, residual, gated SiLU FFN, residual, final RMS and vocabulary head | Model::prefill and Session::step |
| src/llama-graph.cpp, llm_graph_context::build_norm (2121) | RMS op then scale, optional bias | norm, no bias |
| src/llama-graph.cpp, llm_graph_context::build_qkv (2157), build_attn_mha (3449) | Q/K/V with separate query/KV head counts; scaled attention via softmax and value aggregation | qkv and attend, explicit contiguous GQA mapping |
| ggml/src/ggml-cpu/ops.cpp, ggml_compute_forward_rope_flt (6501) | frequency recurrence base^(-2/n_dims), NORMAL layout adjacent rotation, position-dependent phases | rotate, unscaled full-head adjacent pair mode only |
| src/llama-graph.cpp, llm_graph_context::build_ffn (2293), LLM_FFN_SILU and LLM_FFN_PAR path | split SwiGLU of gate and up | finish_layer |
| src/llama-kv-cache.cpp, llama_kv_cache::get_k/get_v (1560/1580), set_input_attn_mask (2057) | KV storage and causal masks | Session contiguous single-prefix cache, causal prefix slices |

This is architecture/formula-level correspondence, **NOT_RUN** full upstream
execution on identical weights. Building and loading a complete compatible
model was outside this pass (local CMake absent; original tiny explicit
weight fixture is not a valid upstream model artifact). The native fixture
is compared to an independent scalar oracle instead. Upstream supports
additional model variants, biases, fused/specialized kernels, partial and
scaled RoPE, cache formats and layout, batching and more; none are implied
by this implementation.

## Verified

- 72 seeded F64 fixtures over MHA/GQA/MQA groupings with six tokens, two layers,
  exact full prefill vs incremental logits and independent scalar oracle
  within 2e-12 relative-plus-absolute tolerance.
- 20 F32 fixtures, seven tokens, exact native F32 incremental vs full,
  independent F64 scalar oracle within 3e-5 relative-plus-absolute tolerance.
- Analytic zero attention/FFN projection case, future-token independence,
  context sensitivity, exact cache size, rewind/reset, invalid token/limit
  atomicity and rollback after numeric overflow.
- Independent oracle traverses matrix columns, computes rotary angles directly,
  uses direct unshifted softmax for moderate fixture values, and separately
  constructs layer-major states. Not a third-party runtime.
