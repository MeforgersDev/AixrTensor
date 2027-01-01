# Native T5 encoder-decoder inference (MODEL-X11)

## Implementation and scope

`aixr-compact-decoder::t5` provides native single-sequence CPU inference for standard T5 v1 (ReLU, shared embedding, tied LM head). Caller supplies explicit checked geometry; strict SafeTensors parser verifies shape, ranges, duplicate names, dtype and weight limits. F32/F16/BF16 matrices use existing borrowed direct matrix execution. No Python, external framework or dense conversion at runtime.

Encoder uses bidirectional attention, per-head logarithmic relative-position buckets, boolean source mask, pre-RMSNorm, residual FFN. Decoder uses causal self attention, separately projected immutable source cross keys/values with no cross relative bias, per-layer caches, final RMSNorm, and inverse square-root width scaling before projecting through shared embeddings. The model accepts only exact equal duplicated tied weight aliases, and explicitly recognizes and validates the legacy unused cross bias in the pinned t5-small checkpoint. Other extra tensors reject. Gated feed-forward and untied variants are outside this contract.

A session borrows its originating model and owns immutable source hidden states and precomputed cross-attention projections in an Arc. Fork shares both source and self-cache snapshots; publication of appended rows is atomic after complete finite logits. Transactional teacher-forced prefill rejects invalid later tokens without changing the original. Rewind drops target suffix without recomputing source or altering other forks. Cache report exposes payload bytes and actual Arc sharing; it is not a peak allocator metric. Current self-cache staging copies the retained payload each step; no claimed O(1) append, paging, batch scheduler, GPU route, or allocation/throughput advantage. Limits bound sequence geometry, checked arithmetic, matrix costs, aggregate model weights, maximum retained KV elements and per-encode/per-token MAC estimates.

## Reference source and independent oracle

- Candle, MIT OR Apache-2.0, pinned [e3e84bdd](https://github.com/huggingface/candle/blob/e3e84bdddd7166561f862054a54a82fa49bde1b8/candle-transformers/src/models/t5.rs), `T5Attention::forward` computes unscaled dot products, bucket bias, softmax and decoder self KV reuse; `T5ForConditionalGeneration::decode` performs tied head projection. This revision multiplies by sqrt(width) in its tied-output route; this implementation follows the canonical HF T5 inverse scaling instead. No Candle runtime parity claimed.
- Transformers, Apache-2.0, pinned [v4.48.3/c3879379](https://github.com/huggingface/transformers/blob/c3879379ae4f3dfc53299af08981216e88a4bd84/src/transformers/models/t5/modeling_t5.py), `T5Attention._relative_position_bucket`, `T5LayerCrossAttention` with `has_relative_attention_bias=False`, `T5ForConditionalGeneration.forward` inverse sqrt scaling. Source review only.
- Native F64 test independently decodes raw F32 serialized matrices, computes full sequence attention instead of incremental KV, separate logarithmic bucket threshold construction, RMSNorm and tied-output F64, not production projection/forward calls.

Synthetic targeted test passes: 740 independent scalar comparisons across source lengths 1/2/5/11/19, different masks, 8-token causal runs and two fork continuations each; maximum absolute difference 4.203468185748349e-7, 12,800 exact integer bucket comparisons, exact rewind/prefill replay and rollback. Separate cache byte counts depend on logical head geometry rather than width; source and self forks checked. This is bounded functional parity against independent algebra rather than general external runtime equivalence.

## Actual pinned pretrained fixture

google-t5/t5-small Apache-2.0, revision df1b051c49625cf57a3d0d8d3863ed4d13564fe4, configuration 6 encoder + 6 decoder layers, width512, 8 heads, head width64, FFN2048, vocabulary32128, 32 buckets, epsilon 1e-6, max distance128. Weights are downloaded for qualification only, not committed.

```sh
curl -fL https://huggingface.co/google-t5/t5-small/resolve/df1b051c49625cf57a3d0d8d3863ed4d13564fe4/model.safetensors -o /tmp/t5-small.safetensors
echo 'bd944e5f1b3ad9b70dd9d00010a517059e19265671076b8b0a4a58d9491842bc  /tmp/t5-small.safetensors' | sha256sum -c
AIXR_T5_SMALL=/tmp/t5-small.safetensors cargo test --release --locked -p aixr-compact-decoder --test t5_seq2seq -- --ignored --nocapture
```

Native fixture compares every 7x512 source hidden scalar and 3x32128 logits against independent full-sequence F64 on identical weights and masks. Prefill/fork uses actual retained source and target caches. Outcome recorded separately below after test execution.

Actual release gate PASS: 3,584 source scalars max absolute error 2.7147221470791294e-7; 96,384 full vocabulary logits max absolute error 5.716054200632925e-5; argmax IDs 316,6,1 exactly match independent F64. Real fourth-token output is bit-identical across two independently advanced forks. At 7 source and 4 target tokens: hidden payload14,336B, cross KV172,032B, self KV98,304B, immutable source shared and diverged self snapshots unique. This meets the bounded MODEL-X11 acceptance for actual T5 pretrained/native cross-attention, source ownership, cache, fork, reference logits. Full integrated tests and external-framework same-file executable comparison remain deferred.
