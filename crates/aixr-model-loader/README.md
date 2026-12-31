# aixr-model-loader

Strict explicit **Aixr custom GGUF decoder dialect v1**, not a general Llama
or Gemma checkpoint loader. Uses the native aixr-gguf reader and native
aixr-decoder runtime. A caller provides integer token IDs, not text; outputs
are raw logits, not sampled tokens.

## Dialect

Little-endian GGUF v2/v3 container. Metadata keys and types:

| Key | Value/type |
|---|---|
| general.architecture | string aixr-decoder |
| general.alignment | optional U32, default 32 |
| aixr.dialect_version | U32 = 1 |
| aixr.rope_layout | string adjacent-pairs-unscaled |
| aixr.vocab_size | U32 |
| aixr.embedding_length | U32 |
| aixr.block_count | U32 |
| aixr.attention.head_count | U32 |
| aixr.attention.head_count_kv | U32 |
| aixr.feed_forward_length | U32 |
| aixr.context_length | U32 |
| aixr.rope.freq_base | F32 or F64 |
| aixr.rms_epsilon | F32 or F64 |

Unknown metadata keys, unsupported architecture/dialect/rope strings, unknown
extra tensors, missing and duplicate tensors, invalid shapes and unsupported
storage codes reject. Every tensor is mandatory (including the output matrix;
there is no tied-weight fallback). No bias tensors.

Dimensions are GGML fastest-first. Let D be width, V vocabulary, H hidden,
K KV heads times head dimension. Exact tensor names and dimensions:

| Name | Dimensions |
|---|---|
| token_embd.weight, output.weight | D,V |
| output_norm.weight | D |
| blk.N.attn_norm.weight, blk.N.ffn_norm.weight | D |
| blk.N.attn_q.weight, blk.N.attn_output.weight | D,D |
| blk.N.attn_k.weight, blk.N.attn_v.weight | D,K |
| blk.N.ffn_gate.weight, blk.N.ffn_up.weight | D,H |
| blk.N.ffn_down.weight | H,D |

Matrices support F32/F16/BF16/Q4_0/Q8_0; rank-one normalization weights
support floating formats only. Quantized row length must be divisible by
the block length. All accepted payloads decode to **dense F32** before
execution; no quantized runtime kernel or quantized KV cache is claimed.
LoadReport reports encoded tensor payload bytes, dense F32 payload bytes,
and maximum logical cache payload bytes, not peak process memory. Input
file bytes may coexist with decoded weights during load. User limits bound
file bytes, weight elements, cache elements, layers, sequence, parser
metadata and individual tensor decode. All descriptors are checked before
weight conversion; the decoder rejects nonfinite decoded parameters.

## Example: actual generated checkpoint and CLI

From the integrated workspace:

    cargo run -p aixr-model-loader --example create_fixture -- tiny.gguf
    cargo run -p aixr-model-loader -- tiny.gguf 0 1 2 1 0

The original synthetic fixture uses width 2, vocab 3, one layer, context 5.
Its generated file SHA256 is
c9ef738f9314336dd811e07c40d1058739f48f002fce4e8004302a62d1488730.
Actual execution reported 12 tensors (10 F32, 1 F16, 1 BF16), encoded
payload 168 B, dense payload 184 B, cache 80 B at five tokens. Actual logits:

    0: [1.3731697, 0.0, 1.3731697]
    1: [0.2429096, 1.3636019, -1.1206924]
    2: [-0.47363168, 1.2724409, -1.7460725]
    3: [0.024886856, 1.3880851, -1.3631983]
    4: [1.1987869, 0.57297164, 0.6258152]

The model has zero Q/K projections, so an independent scalar reference uses
uniform causal attention, identity V/O, explicit RMS normalization and
closed-form SwiGLU residual. Test compares all logits to that reference
within 3e-6 relative-plus-absolute tolerance and exact F32 direct model
construction and incremental inference. Separate width-32 checkpoint tests
actual Q4_0 embedding/Q8_0 output dense conversion against analytic logits,
and rejects a quantized norm. Tests also cover CLI, file input, truncation
of every prefix, invalid metadata, missing/duplicate/extra tensors,
unsupported codes, wrong shape, nonfinite parameters and budgets.

## Upstream source comparison

Actual checkout: https://github.com/ggml-org/llama.cpp
commit 7b4e98e2c4df963fdcaed2dacd6cbd200a3d1ed1, MIT (repository LICENSE).
No source copied.

- src/models/llama.cpp, llama_model_llama::load_arch_hparams (3 onward)
  reads vocabulary and RMS epsilon metadata; this dialect requires its own
  explicit typed vocabulary, epsilon, geometry and rotary convention.
- src/models/llama.cpp, llama_model_llama::load_arch_tensors (34 onward)
  maps embedding/output/attention/FFN matrices using fastest-first GGML
  dimensions and allows optional output sharing, bias and rotary tensors.
  This module maps only the explicit bias-free, full-head adjacent-pair
  unscaled subset, with no optional fallback.
- src/llama-arch.cpp, LLM_TENSOR_NAMES table (570 onward) gives token_embd,
  output_norm, blk.N.attn_q/k/v, attn_output, ffn_norm/gate/down/up names.
  The explicit mapping follows that convention, not upstream architecture
  metadata compatibility.
- src/llama-model.cpp, llama_model_base::create_tensor_qkv (3888 onward)
  handles separate Q/K/V and combined projections; this bridge requires
  separate Q/K/V descriptors exclusively.

Upstream checkpoint runtime parity **NOT_RUN**: the original fixture uses
an Aixr-only architecture tag/dialect, not an upstream compatible model,
and no upstream executable was used for these logits. The prior GGUF
reader module separately verified upstream parser fields on a real metadata
fixture and Q4_0/Q8_0 decode bit patterns. This module verifies native
end-to-end execution, not full upstream checkpoint support.

## Explicit standard Llama token-ID subset

The custom dialect above remains the default. An opt-in standard
`general.architecture=llama` route validates supported uniform geometry,
GQA/MHA, full adjacent-pair unscaled RoPE, RMSNorm and SwiGLU metadata
and tensor shapes. A missing output matrix explicitly ties to token
embeddings; a malformed supplied output rejects. Dense tied output
materializes F32 data within the weight budget. It does not claim standard
text tokenization, arbitrary model families, arbitrary RoPE scaling or
arbitrary pretrained checkpoints.

~~~sh
cargo run -p aixr-model-loader --example create_llama_fixture -- /tmp/aixr-llama.gguf tied
cargo run -p aixr-model-loader -- --llama-token-ids /tmp/aixr-llama.gguf 1 3
~~~

Use the separate native compact decoder route with the same token IDs
for borrowed encoded weights and exact incremental contract.
