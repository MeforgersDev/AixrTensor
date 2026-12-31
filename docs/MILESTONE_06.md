# Native decoder, dynamic graph, integer tensors and compact precision

This milestone adds native single-sequence decoder inference with RoPE,
grouped-query attention, RMSNorm, SwiGLU and an explicitly bounded causal
KV cache. The independent full-prefill path and incremental session were
compared on 72 seeded F64 and 20 F32 model fixtures; cached/full logits
match exactly and independent scalar references satisfy tested tolerances.
This is not full model-family or tokenizer compatibility.

The native model loader accepts a deliberately explicit Aixr GGUF dialect
and supported weights, with checked total bytes, tensor shape, metadata
and work limits. An actual generated GGUF file was read by the CLI and
executed, producing logits matching a directly constructed model and
independent closed-form fixture. Dense F32 conversion is currently used
for this loader, including low-bit weights; compact direct linear products
and compact model execution remain separate steps.

Other native additions:

- Integer/Boolean tensors: explicit checked/saturating/wrapping arithmetic,
  checked conversions, broadcast, indexing and reductions. 9 actual
  Candle comparison operations, 243 output values exact; 9,000 independently
  calculated arithmetic cases and 90 random strided operation cases.
- Dynamic graph specialization: bounded shape constraints and checked
  specialization to native static graph. 150 shape cases, actual native
  CLI, four external Candle executions with 50 exact values.
- Compact Vulkan binary16/bfloat16: native packed word uploads, mixed
  compact/F32 matrix and vector products, F32 accumulation, checked
  contexts and finite-value flags. Fixture input storage 1,044 bytes
  rather than 2,080 bytes of dense F32 input. Two resident products used
  zero input re-upload, four dispatches, 96 parameter bytes and eight
  validation bytes; CPU F32 and F64 independent reference checks pass.
  BF16 subnormals are explicitly unsupported by this kernel path.

Reference source paths and executed vs source-only evidence are documented
in [REFERENCE_PARITY.md](REFERENCE_PARITY.md) and the module reports.
Physical GPU and arbitrary checkpoint/model execution are still distinct
unverified gates. No accelerator throughput is inferred from llvmpipe.
