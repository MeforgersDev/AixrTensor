# Native advanced geometry, routed experts, typed KV and low-bit models

Checkpoint scope below is complemented by the subsequent actual Gemma2
window qualification in [W19 Gemma2 windows](W19_GEMMA2_WINDOWS.md), which
supersedes the M06/M07 status at this initial checkpoint.

All execution below is native Rust. The existing fixed-geometry profile remains
compatible and separately strict; `aixr_compact_decoder::advanced::load` and
`aixr-advanced-decoder` add an explicit advanced GGUF token-ID entry point.
The new loader validates exact descriptors, rejects ambiguous packed plus
separate matrices, missing or unknown tensors/metadata, incompatible families,
overflow, weight/cache/dot bounds. It borrows 2D/3D immutable compact matrix
bytes; rank-3 routed expert blocks are checked and sliced by expert, not
expanded to dense weights. Normalization, biases and optional frequency
vectors are explicitly owned F32 vectors. No public/pretrained production
checkpoint has been claimed or tested.

## Source and mathematical contracts

Reference pin: **ggml-org/llama.cpp**
`7b4e98e2c4df963fdcaed2dacd6cbd200a3d1ed1` (MIT), actual source read
from the clean checkout, actual compiled native CPU public C ABI used in
tests. No upstream algorithm source or tables of generated fixtures copied.
Important boundaries in the pinned source:

| Feature | Actual source path and function | Native implementation |
|---|---|---|
| Standard packed/separate QKV and bias admission | `src/llama-model.cpp:3888`, `llama_model_base::create_tensor_qkv`; `src/models/llama.cpp:40–90` tensor schemas | `aixr-model-loader/src/advanced.rs::layout` strict shape layout; `aixr-compact-decoder/src/advanced/mod.rs` projects once, splits in Q/K/V order, explicit mutually exclusive combined vs per-projection bias |
| Real routed and shared experts | `src/models/llama.cpp:186–202` `build_moe_ffn` normalized selected experts; `src/models/qwen2moe.cpp:37–57,123–156` independent shared sigmoid-gated expert branch and non-renormalized selected probability | Native `route` stable finite top-k/lower-index ties and actual weighted selected projection calls, separate shared expert path. Capacity bounded by admitted expert count, max work and token count; no expert silently dropped. Qwen2MoE graph mentions output-attention bias pointer but loader does not consume the tensor: strict native admission rejects it rather than claiming a compatible label. |
| Rotary | `src/llama-model.cpp:3035–3109` `get_rope_params/get_rope_factors`; `src/llama-context.cpp:325–339` Yarn magnitude correction; `ggml/src/ggml.c:4523–4539` correction band; `ggml/src/ggml-cpu/ops.cpp:6370–6409` extrapolation/interpolation; `src/models/phi3.cpp:54–55,99–116` partial NEOX / packed FFN | Native `advanced/rotary.rs::RotaryPlan`: finite positive scale and frequency factors, independent F64 frequency and correction calculation, adjacent/split-half partial pairs, explicit position bound, linear/YaRN/direct factors/LongRoPE context-selected vectors. NTK-adjusted frequency table is explicitly serialized, never substituted as an ordinary unscaled model. |
| Heterogeneous geometry | `src/llama-model.cpp:1709–1740` metadata arrays; `src/models/deci.cpp:30–41,104–138` per-layer Q/K/V widths/heads/FFN | Native per-layer Deci head/kv/FFN arrays, exact different Q/K/V logical shapes and cache admission. Uniform families reject nonuniform geometry. Attention-free and FFN-free Deci modes and per-layer window policies not silently aliased to full attention. |
| Typed paged cache | `src/llama-kv-cache.cpp` sequence copy/remove/slot allocation; independent feature reference vLLM `vllm/v1/core/kv_cache_manager.py:597,896,1126` `allocate_slots/free/cache_blocks`, source pin `3a5cc38a7b0b9ef7c17dc670ca186c3c651c1373` Apache-2.0 | `advanced/cache.rs` native F32/F16/BF16 per-layer backing, actual shared Arc pages, private tail copies, bounded pressure; `advanced/prefix.rs` tracks unique physical backing and immutable actual token history/config identity, LRU in-memory retention and exact restart. |

Each request preflights token IDs, shape/output size, projection plus actual
attention dot terms. A draft COW session is published only after every
layer and token succeeds; cancellation and malformed input leave all old
pages, positions and history unchanged. Retention cap measures actual
unique page Vec capacities; session cap measures committed per-session backing,
not process RSS or temporary COW scratch. External active sessions can hold
pages after prefix eviction; no device or global process cap is inferred.

## Native and real pinned reference evidence

- Twelve independent same-file generated fixtures: Llama linear, YaRN,
  direct factors, explicit NTK-adjusted factor table, LongRoPE short/long,
  Llama routed experts, Qwen2MoE shared+top-k, Qwen3 per-head Q/K RMS, Deci
  heterogeneous FFN and Q/KV geometry, Phi3 partial split-half and long
  factors with combined SwiGLU. Two or three layers, embedding width 16,
  11 vocab tokens, 32-token context; no pretrained weights.
- Actual native and actual pinned llama.cpp full and incremental inference,
  at all 32 context-boundary positions: **4,224 logits**, maximum absolute
  reference error **4.470348358154e-8** at a predeclared 4e-6 mixed
  absolute/relative bound. Independent F64 full causal oracle is also checked
  before reference execution. Early fixture for Qwen2MoE output-attention
  bias was rejected upstream; the strict native tensor contract was corrected
  to match the actual source rather than weakening tolerance.
- 12-token unit profile: 1,584 independent F64 scalar outputs, native
  full/step/rewind bit identical; 3,080 independent top-k probabilities.
- Heterogeneous Deci cache with widths 8/16/8 and per-layer F16/BF16/F32:
  384/768/768 actual bytes at 12 tokens, independent F64 cache-rounding oracle
  max 3.334910025909e-8. Eight independent concurrent forks exact against
  solo replay. Mixed per-layer 8-token prefix has 6 distinct pages / 1,280 B;
  adding a 12-token related prefix has 9 distinct pages / 1,920 B, instead of
  duplicating the full prefix. Config changes miss; cancellation preserves
  parent; LRU eviction and replacing identical logical prefixes with unshared
  physical pages recheck real backing budget. Native CLI invokes same path.

## Low-bit formats: real packed execution, not external wrappers

Pinned GGML MIT wire contracts are `ggml/include/ggml.h` type IDs
20/23/34/35/143, `ggml/src/ggml-common.h` block structures and fixed IQ4
reproduction levels, and `ggml/src/ggml-quants.c:2332–2600,2840–2882`
actual TQ/PTQ/IQ4 encoder and decoder functions. The fixed IQ4 16-level
values are part of the encoded wire contract; no upstream fitting
algorithm is copied. Aixr implements a direct logical scalar reader,
independent weighted discrete/least-squares scale fitting and native
pack emission in `aixr-gguf/src/lowbit.rs`; parser, writer, calibrated
conversion, borrowed matrix and normal dense/compact model loaders consume
the same formats. TQ2 noncanonical wire code 3 decodes faithfully as +2;
our ternary encoder never emits it. Invalid length and nonfinite scales
reject execution.

| Format | Scalars per block | Packed bytes | Wire bits/weight |
|---|---:|---:|---:|
| TQ1_0 | 256 | 54 | 1.6875 |
| TQ2_0 | 256 | 66 | 2.0625 |
| PTQ1_0 | 128 | 28 | 1.75 |
| IQ4_NL | 32 | 18 | 4.5 |
| IQ4_XS | 256 | 136 | 4.25 |

Independent raw plane oracle **237,568 exact scalar bits**; **720 native
direct products bit-identical** to increasing-column F32 accumulation with
independent F64 bound; 14,848 native deterministic encoded scalars and
malformed-domain checks. Actual pinned GGML C native type traits
`from_float_ref/to_float`: **118,784 exact decoded F32 bits** across both
Aixr-generated and upstream-generated blocks and **240 native products**
with maximum F64 deviation 7.34e-5. Actual borrowed wire byte payload is
recorded, not an RSS or throughput claim.

Five independently generated complete Llama fixtures (width 256, vocab 17)
converted through existing native policy, same-file packed vs native dense
and F32-decoded file exact for **510 logits**. Actual pinned llama.cpp
reads all five native serialized packed files; packing-specific upstream
activation quantization uses the existing separate predeclared 5e-3
comparison (max observed 2.012914046645e-5); actual independently serialized
logical F32-decoded files pass strict 3e-6 comparison (max 7.450580596924e-9).
Reference packed behavior is not presented as bit-exact activation arithmetic.

| Native format | Input weight payload | Converted payload | Relative L2 to original model logits |
|---|---:|---:|---:|
| TQ1_0 | 1,593,344 | 86,934 | 0.141882624 |
| TQ2_0 | 1,593,344 | 105,570 | 0.141882624 |
| PTQ1_0 | 1,593,344 | 90,040 | 0.140673891 |
| IQ4_NL | 1,593,344 | 226,704 | 0.0164515355 |
| IQ4_XS | 1,593,344 | 214,280 | 0.0175137113 |

Measured tiny-model quality is not a production model quality claim.
Other IQ1/IQ2/IQ3 grid families, generalized quantized activation pipelines,
and actual physical GPU low-bit model execution remain distinct open work,
so **M09 is not fully closed**.

## Frozen acceptance and remaining work

- **M04**: native linear, YaRN, LongRoPE short/long, explicit NTK-adjusted
  factor tensor, true partial split-half Phi3 and adjacent layouts,
  independent F64 and real same-file full-context reference parity. Native
  arbitrary unverified rotary types reject.
- **M05**: actual fused QKV and combined/separate bias contracts, Llama and
  Qwen2MoE exact selected expert outputs/shared expert, deterministic finite
  top-k, bounded per-token execution/capacity through admission; no silent
  routing or speculative throughput claim.
- **M13**: native heterogeneous per-layer typed KV, exact prefix reuse,
  unique backing/pressure, concurrent COW and cancellation, rewind/release
  and actual independent cache rounding. No physical GPU KV or process RSS
  claim.
- M01 remains partial (no arbitrary pretrained checkpoint tested);
  M06 remains partial (Deci per-layer width/heads/FFN actual, unimplemented
  per-layer windows/zero-attention modes); M07 remains partial for additional
  family-specific sliding/window and unsupported architectures. Existing
  tokenizer and model-family claims remain bounded; no full Hugging Face or
  llama.cpp compatibility claim. M09 partial as above.

## Reproduction

```sh
cargo test --locked -p aixr-compact-decoder --test advanced_models
cargo test --locked -p aixr-gguf-matmul --test lowbit
cargo clippy --locked -p aixr-model-loader -p aixr-gguf -p aixr-gguf-matmul -p aixr-compact-decoder --all-targets -- -D warnings
export LLAMA_SOURCE=/exact/pinned/llama.cpp LLAMA_LIB_DIR=/actual/cpu/build/bin
bash crates/aixr-compact-decoder/tests/reference/run_advanced_reference.sh
bash crates/aixr-gguf-matmul/tests/reference/run_lowbit_reference.sh
bash crates/aixr-compact-decoder/tests/reference/run_lowbit_models.sh
```
