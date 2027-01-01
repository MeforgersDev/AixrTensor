# W22 native causal decoder training and sharded gradient consensus

The previously existing native head trainer and tiny sequential regression
trainer did not backpropagate through a complete decoder. This release adds
a separate native F64 whole-model causal training path in `aixr-decoder`.
The native inference entry points and existing F32 inference behavior are
unchanged. No Python build, runtime, fixture-generation, or test dependency
is introduced.

## Source comparison

Pinned upstream source files were read as design references, not linked or
copied as implementation dependencies.

| Reference | Function/symbol | SHA-256 |
|---|---|---|
| [Hugging Face Transformers loss_utils.py (bca8e2b)](https://github.com/huggingface/transformers/blob/bca8e2bce57fcb10b418a54c37b8585d35449c16/src/transformers/loss/loss_utils.py) | `ForCausalLMLoss` L53, shifted targets, ignore index and aggregate loss normalization | `3a84a8ab3af184ce1fb19b1fa293f3b2b2614c6a9a8011c96b0e75c5ae98b3c2` |
| [Transformers modeling_llama.py (bca8e2b)](https://github.com/huggingface/transformers/blob/bca8e2bce57fcb10b418a54c37b8585d35449c16/src/transformers/models/llama/modeling_llama.py) | `LlamaDecoderLayer` L274, `LlamaForCausalLM` L412 | `d7d509b22174a4a1bda3207efb63026e960004ee80225473227a61b80500499e` |
| [MLX nn/utils.py (dc57a46)](https://github.com/ml-explore/mlx/blob/dc57a4699930bb992b7add01b652207a27971dea/python/mlx/nn/utils.py) | `clip_grad_norm_sharded` L178 | `aacc205f82e7079d0ef42dc50963ef3954a0c083942500639e8d8d93a7742bb5` |

Transformers is Apache-2.0 and MLX MIT. The causal target semantics match the
one-position shift with ignored labels; the reference loss is independently
recomputed from actual native inference logits, not from the training
forward path. The rank transport reduces local maxima and normalized
squares rather than gathering gradients.

## Native decoder, TRX12

- `CausalExample`: variable valid lengths; explicitly remove right padding;
  shift `labels[t]` against logits at `t-1`; mask target labels with
  `None` while keeping the corresponding tokens available as causal
  context. The mean is over scored tokens across the batch, not over
  individual example means.
- Complete layer-major reverse pass through every projection: grouped-key/
  value causal attention, stable softmax, inverse-rotation RoPE backward,
  RMSNorm reverse, residual routes, SwiGLU, final norm and classifier;
  embedding scatter-add handles repeated token IDs. The F64 gradient
  implementation is independent of inference cache state.
- Tied mode validates initial embedding/output equality, accumulates lookup
  plus classifier gradient into one canonical slot, and updates only that
  slot. The existing inference-oriented output mirror is regenerated at
  commit; it is not an independent optimizer tensor. Untied output receives
  its own gradient/moments.
- Atomic native SGD/AdamW step and global norm clipping. Tentative weights
  and moments are validated before publication. Invalid data, work or memory
  limits, a nonfinite step, or a failed candidate leaves the previous model
  and optimizer unchanged.
- Bounded data-only checkpoint format (`AXCLM001`), architecture verification,
  checked lengths, F64 bits and optimizer state plus update count, exact
  continuation; checksum is corruption detection, not authentication.
  The caller supplies the expected architecture and limits.
- `AdapterSet` and `AdapterTrainer`: every layer's Q/K/V/O/Gate/Up/Down
  projection can have its own rank (checked nonzero, bounded), alpha and
  factors. Effective weights use `W + alpha/rank * B A`; analytic factor
  gradients use `dA = alpha/rank * B^T dW` and
  `dB = alpha/rank * dW A^T`. Base model is immutably borrowed, stable target
  ordering and duplicate exclusion; only factors/moments are committed.
  This is a deliberately bounded dense F64 materialization and backward;
  low-rank optimizer memory is real, but fused device factorized backward,
  adapter-only checkpoint format, dropout, larger-model memory optimizations
  and physical GPU training are not claimed.

### Independent mathematical and actual pretrained results

Synthetic F64 fixtures include two layers, multi-head, GQA and tied/untied
outputs. All **2,920** individual parameter central finite differences agree
with native inference-derived shifted CE (max absolute error
`1.639198998759639e-8`). All **321** factors across 14 projection adapters
agree (max `4.977086624780025e-11`). Full AdamW over 12 updates: loss
2.086741879873326 → 1.0315071579478539, 912 canonical parameters, exact
22,072-byte checkpoint continuation. Adapter-only 12 updates:
2.0184072657923764 → 1.4792221850243537, base frozen; all 14 pairs of factor
tensors changed. Stable norm, overflow, bad input, invalid target,
truncated/corrupt checkpoint and work-cap gates included.

Actual source asset:
[ggml-org/models revision 499bc8821c6b12b4e53c5bffcb21ec206f212d81](https://huggingface.co/ggml-org/models/tree/499bc8821c6b12b4e53c5bffcb21ec206f212d81/tinyllamas),
MIT-origin TinyStories pretrained `stories260K.gguf`, SHA-256
`270cba1bd5109f42d03350f60406024560464db173c0e387d91f0426d3bd256d`.
The same decoded F32 logical weights are widened exactly to native F64.
Actual model has five layers, width 64, untied embedding/output and
292,800 canonical parameter scalars. Model weights are not committed.
Two native optional release tests actually ran on this asset:

| Actual test | Evidence |
|---|---|
| Whole decoder training | 48 same-file finite differences, one largest-magnitude gradient in every parameter tensor, max abs error 4.781547047194579e-9; independent inference-derived CE; four AdamW updates, loss 27.113978355948156 → 22.268165636493556. Every parameter tensor changed; 7,027,384 checkpoint bytes exact continuation after restore. |
| Frozen base LoRA | 35 projection adapters across all five layers, 11,560 factor parameters and 23,120 moment scalars; 70 same-file F64 FD samples (one from each factor tensor), max abs 5.410768603997251e-10. Four updates, loss 27.119605917968755 → 26.80650582635144, all factors changed, all base tensors unchanged. |

The reference is same-file native inference and independently calculated
cross-entropy, not a claim of same-training-step PyTorch/HF execution.
The sequence examples are deliberately small token-ID probes, not a dataset
quality or perplexity benchmark. No generalized model-family, physical
device, or large-scale training throughput claim follows from this.

## TRX11 sharded global clipping and nonfinite consensus

`aixr-collective::global_gradient_clip` operates on disjoint rank-owned
scaled gradients. It scans each local gradient and emits only the scale,
global nonfinite vote, and paired max/min validation of loss-scale and clip
configuration (seven scalar payloads). A second native reduction combines
one normalized sum-of-squares scalar per rank. Empty shards participate.
A stable scaled sum of squares avoids overflowing raw `g*g`; a representable
clipped gradient can succeed while the unscaled norm honestly reports
positive infinity. NaN/Inf or unscale overflow on any rank returns a global
skip without transmitting nonfinite payloads.

`sharded_sgd_step` adds a collective prepare vote for rank-local candidate
parameters, allocation/shape validity and optimizer settings (seven
additional scalars); no local parameters are changed before the result.
Each rank owns its own shard and receives the same clipping factor.
`DynamicLossScaler` uses the agreed finite-commit/overflow outcome to grow or
back off identically; malformed protocol/transport failures are errors, not
scaler steps. This is local trusted-process transport, not remote encrypted
transport nor a durable atomic transaction across process crashes after
final consensus; such recovery requires distributed checkpoint/elastic
protocols. No claim about physical GPU communication bandwidth.

The default native test spawns independent executable OS rank processes
with 2, 3 and 4 ranks. Eleven successful local step updates per world
(including a retry), overflow from one rank, unscale overflow, candidate
overflow, inconsistent clipping/optimizer parameters, invalid local
shape, an empty rank and extreme representable clipping all pass actual
transport and a separate direct F64 norm/SGD oracle. The test counts
**1,969 local parameter updates**, 47 collective generations per world,
**17,208 scalar payload bytes received and 17,208 sent** across all three
runs. No entire gradient tensor is transferred. Tests also check local
nonfinite stable-norm summaries on extreme magnitudes.

## Reproduce

```sh
cargo test --locked -p aixr-decoder -p aixr-collective -p aixr-model-loader
cargo clippy --locked -p aixr-decoder -p aixr-collective -p aixr-model-loader --all-targets -- -D warnings

# Optional real pretrained fixture; download and SHA-256 validation:
curl -fLsS 'https://huggingface.co/ggml-org/models/resolve/499bc8821c6b12b4e53c5bffcb21ec206f212d81/tinyllamas/stories260K.gguf' -o stories260K.gguf
echo '270cba1bd5109f42d03350f60406024560464db173c0e387d91f0426d3bd256d  stories260K.gguf' | sha256sum -c -
AIXR_TINYSTORIES_260K="$PWD/stories260K.gguf" cargo test --locked --release \
  -p aixr-model-loader --test pretrained_training -- --ignored --nocapture
```

These cover TRX12 (real whole decoder training with shifted/masked labels,
tied embedding, native gradient/optimizer/checkpoint and pretrained FF/LoRA)
and TRX11 (native independent CPU process sharded global gradient norm and
overflow/step consensus). Broader training ecosystem and physical GPU
execution remain distinct qualifications.
