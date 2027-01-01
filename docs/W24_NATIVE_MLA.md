# W24 native multi-head latent attention

## Source-backed scope

Original Rust implementation guided by
[llama.cpp deepseek2.cpp (MIT, 7b4e98e)](https://github.com/ggml-org/llama.cpp/blob/7b4e98e2c4df963fdcaed2dacd6cbd200a3d1ed1/src/models/deepseek2.cpp),
particularly `load_arch_tensors`, the compressed KV/positional-key path, and the key/value low-rank projection shapes;
and [Transformers v4.57.1 DeepseekV2Attention (Apache-2.0)](https://github.com/huggingface/transformers/blob/v4.57.1/src/transformers/models/deepseek_v2/modeling_deepseek_v2.py),
specifically `apply_rotary_emb` and `forward` (direct or low-rank query; separate no-position and positional channels; shared rotated positional key).
No source imported. This is CPU F32 storage, widened arithmetic; not external runtime parity or GPU.

`aixr_compact_decoder::mla` provides direct and RMS-normalized low-rank query projections, normalized compressed KV, interleaved RoPE, online softmax, per-head latent accumulation, strict shape/weight/work/cache caps, owned immutable rows and transactional prefill. The decoder API adds dense RMS residual and SwiGLU blocks, token embedding, final normalization and vocabulary logits. The HF attention subset loader consumes precisely the seven (or five direct-query) projection/norm tensor names per layer, with shape, byte length, dtype, finite and unexpected-attention-tensor rejection.

For head h and token t, define c_t = RMS(W_down x_t), p_t = RoPE(k_pos,t).
With K_h and V_h the head-specific latent expansion matrices,
the scalar score is ((K_h^T q_h) dot c_t + q_pos dot p_t)/sqrt(d_content+d_rope).
Online max-shift accumulation computes S_h = sum_t softmax(score)_t c_t,
then output is V_h S_h. No expanded head K/V tensors are retained or formed.
Rows c_t and p_t are stored once per token (4*(rank+rotary) payload bytes);
expanded comparison uses 4*heads*(content+rotary+value). Independent
sessions share immutable Arc rows; rewind truncates visibility, append adds
only new rows. Cache report counts actual row Vec capacity bytes; Arc and Vec
descriptor overhead and model weights are not included. Per-token work is
conservatively bounded at maximum context; the prefill aggregate work is also capped.

## Focused actual tests

```shell
cargo test --locked -p aixr-compact-decoder --test mla -- --nocapture
# Optional actual same-file random checkpoint, not pretrained:
curl -fsSL https://huggingface.co/hf-tiny-v2/tiny-random-DeepseekV2ForCausalLM/resolve/a36f093724ebcd7d90dacec86265e7f30ae728a0/model.safetensors -o mla-fixture.safetensors
echo '492d6957141ca0d9c1f021a493813e974036aae2fc6364174381ca71182de37d  mla-fixture.safetensors' | sha256sum -c
AIXR_TEST_MLA_HF="$PWD/mla-fixture.safetensors" cargo test --locked -p aixr-compact-decoder --test mla -- --include-ignored --nocapture
```

Four focused tests passed: 24 head/rank/query geometries with 33-step and
forked continuation, 5,712 scalars versus independently expanded F64 K/V
max-abs 7.232332e-8; full synthetic three-layer dense decoder 527 logits
max-abs 1.327720e-7; exact prefill/step/fork/rewind and invalid-input atomicity.
Actual externally supplied *random* HF DeepseekV2 checkpoint (25,960,464
bytes, pinned revision above, no license declared in model API, not
redistributed) two attention layers, 41 tokens each, 2,624 scalars versus
independent materialized same-file F64 oracle max-abs 6.268337e-9. Cache per
layer for this geometry: 15,744 B latent versus 83,968 B expanded (5.33x
payload reduction); 41 shared immutable rows after fork. No quality or
performance conclusion from random weights.

MODEL-X03 remains PARTIAL under the frozen catalog because a full real
compatible pretrained model, full MoE checkpoint loading, cross-layer alias,
device kernels, scaled/YaRN RoPE, and upstream runtime comparison remain
unverified. The synthetic dense decoder is executed natively, not a claim
that arbitrary DeepSeek checkpoints are supported.
