# Native full DeepSeek-style MLA / mixture-of-experts decoder

## Scope and source references

Original Rust CPU-native implementation, with source comparison against
[Transformers v4.57.1 V2 router & MLP (Apache-2.0)](https://github.com/huggingface/transformers/blob/v4.57.1/src/transformers/models/deepseek_v2/modeling_deepseek_v2.py)
and [Transformers v4.56.0 V3 TopkRouter, MoE and Attention (Apache-2.0)](https://github.com/huggingface/transformers/blob/v4.56.0/src/transformers/models/deepseek_v3/modeling_deepseek_v3.py).
The selected-expert path uses original Rust math, no upstream source copied.
V2 greedy softmax and V3 sigmoid with corrected choice scores are selectable;
the selected group set is enforced explicitly (never a silent masked-out
expert selection). Stable ties resolve by index. Normalized top-k weights
are computed from *uncorrected* probabilities, and shared-expert output
is added once. Dense and routed layers may be intermixed, with both
SwiGLU and GELU-gated MLP. Exact bias-free tensors, finite F32/F16/BF16
and aggregate weight/cache/work bounds, strict unexpected parameter
rejection, tied embedding ownership, native causal compressed KV per layer
and transactional prefill/fork/rewind. Positional-only content dimension
zero is supported, alongside content+positional keys; no expanded K/V
head tensors retained. Exposes selected expert IDs for verification.

## Actual pinned fixtures

- [ChrisMcCormick/deepseek-tiny-v0.1, Apache-2.0](https://huggingface.co/ChrisMcCormick/deepseek-tiny-v0.1/tree/b4e4358a8c4abb5b684db4f0ec7ae685804c2eed).
  Model card reports WikiText-103 pretraining and SST-2 fine-tuning (12,500
  and 1,500 steps); six layers, one dense and five routed, four experts
  per routed layer with top-2 and one shared expert, tied 50,257 vocabulary,
  rank 64, eight heads, zero content key width and rotary/value width 32.
  The actual tensors contain 17,053,140 parameters, 68,229,024 file bytes.
  Its published configuration includes legacy softmax flags but the
  actual pinned v4.56.0 DeepseekV3TopkRouter uses sigmoid and the correction
  buffer; the fixture uses that executable source behavior. Interleaved
  RoPE is equivalent to the upstream pair-transpose then rotate-half
  representation because positional query and key undergo the same
  permutation, preserving their dot product.
- [hf-tiny-v2/tiny-random-DeepseekV2ForCausalLM](https://huggingface.co/hf-tiny-v2/tiny-random-DeepseekV2ForCausalLM/tree/a36f093724ebcd7d90dacec86265e7f30ae728a0)
  25,960,464 bytes, two routed layers, eight experts top-2 + two shared,
  F32, separate 100,002 vocabulary output, content/rotary width 64,
  rank 32. Random weights are not described as pretrained. No model
  weights are included in this repository.

Reproduce native scoped reference:
```sh
curl -fLsS https://huggingface.co/ChrisMcCormick/deepseek-tiny-v0.1/resolve/b4e4358a8c4abb5b684db4f0ec7ae685804c2eed/model.safetensors -o trained.safetensors
echo 'e33b8f75205b4b7721663e348a51e10c000dd3309ad1b2ce59b79990cfd448a7  trained.safetensors' | sha256sum -c
curl -fLsS https://huggingface.co/hf-tiny-v2/tiny-random-DeepseekV2ForCausalLM/resolve/a36f093724ebcd7d90dacec86265e7f30ae728a0/model.safetensors -o random.safetensors
echo '492d6957141ca0d9c1f021a493813e974036aae2fc6364174381ca71182de37d  random.safetensors' | sha256sum -c
AIXR_TEST_MLA_TRAINED="$PWD/trained.safetensors" AIXR_TEST_MLA_HF="$PWD/random.safetensors" cargo test --locked -p aixr-compact-decoder --test mla -- --include-ignored --nocapture
```

The independent oracle materializes full F64 expanded K/V for each
prefix, computes conventional softmax over all keys, and independently
computes the complete decoder residuals, RMS norms, router scores and
expert outputs, with repeated maxima for routing rather than calling
the native router; GELU uses independent Gaussian quadrature. Full
vocabulary logits and argmax, selected experts, cache bytes and
transactional fork are compared. This is not a claim of a separate
Transformers executable runtime test, arbitrary DeepSeek checkpoints,
YaRN-scaled or split-half rotary variants, physical GPU, expert parallelism,
or speedup measurement. Frozen MODEL-X03 bounded CPU acceptance requires
latent compression + compatible actual model + F64 expanded baseline
and resident byte/fork evidence.

## Scoped results (actual)

All six focused tests passed, including both full checkpoint runs. The
pretrained checkpoint loaded all 17,053,140 elements without conversion
to a different model format; five actual decode positions yielded
251,285 whole-vocabulary F64 comparisons, maximum absolute error
2.760483e-6. Each position's token argmax and routed expert IDs matched
the independent oracle. Layer cache at five positions: 1,920 bytes
actual latent+rotary payload vs 10,240 bytes expanded K/V (5.33x);
all five rows shared on fork, rewind then replay bit-identical. The
random V2 checkpoint loaded all 6,487,936 parameters and produced
400,008 independent logit comparisons (maximum 6.169387e-8), 1,536 vs
8,192 bytes per layer at four positions, exact fork and expert choices.
Additional native group-routing case guards and W24 attention/dense
results retained. These satisfy the bounded MODEL-X03 CPU acceptance
criteria, not all external runtime or physical accelerator paths.
