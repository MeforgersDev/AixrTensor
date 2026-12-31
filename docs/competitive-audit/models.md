# Model inference, formats and tokenizer: source-based gap inventory

Baseline AixrTensor `1f0b81c0c6bb8b548da41a87a7d084a4efa3d612`. Scope is the
model execution subsystem rather than an invented percentage of another project.
Priority P0 = prerequisite for supported real models/correctness, P1 = major
usable capability, P2 = breadth/optimization. Intensity **S** = focused
validation/API, **M** = multiple native kernels or contract changes, **L** =
cross-crate subsystem with reference fixtures, **XL** = architecture-scale
integration whose kernels, memory, ownership and physical qualification must
be tracked separately. These are relative engineering effort classes, not
timings, staffing estimates or feature-name counts.

## Exact reference sources inspected

- **L**: ggml-org/llama.cpp `7b4e98e2c4df963fdcaed2dacd6cbd200a3d1ed1`, MIT
  (repository LICENSE). [Pinned source tree](https://github.com/ggml-org/llama.cpp/tree/7b4e98e2c4df963fdcaed2dacd6cbd200a3d1ed1).
- **C**: huggingface/candle `e3e84bdddd7166561f862054a54a82fa49bde1b8`,
  MIT OR Apache-2.0 (workspace Cargo.toml, LICENSE-MIT, LICENSE-APACHE).
  [Pinned source tree](https://github.com/huggingface/candle/tree/e3e84bdddd7166561f862054a54a82fa49bde1b8).

Full actual checkouts were inspected at the exact commits; source-level
inspection is not external numerical or performance parity. No reference
runtime/source is vendored. Native implementation is independent.

| ID | Structure and source location | W14 baseline | Priority / intensity | W15 outcome / explicit next acceptance |
|---|---|---|---|---|
| M01 | L `src/models/llama.cpp:3–98` `load_arch_hparams/load_arch_tensors`; C `candle-transformers/src/models/quantized_llama.rs:367–503` `from_gguf` | Strict custom Aixr metadata, same tensor naming; no standard Llama opt-in | P0 / L | **Implemented bounded token-ID subset:** common `aixr-model-loader::llama_layout`, dense + borrowed-compact `load_llama`, CLI `--llama-token-ids`; standard architecture H/Q/KV/hidden/context/vocab/epsilon and optional reference defaults, explicit rejection of incompatible metadata. Actual generated same-file F64 scalar oracle and independent prefill/step tests. Does not establish arbitrary pretrained checkpoint compatibility. |
| M02 | L `src/models/llama.cpp:42–49` output fallback; C `quantized_llama.rs:435–442` optional output | Output matrix mandatory for custom dialect | P0 / M | **Implemented:** standard Llama output omission ties to token embeddings, strict provided-output shape (no fallback on malformed tensor); compact alias preserves encoded bytes, dense duplicate actual F32 storage included in logical weight budget, output dot terms charged. Same-file tied/untied math + limit tests. Legacy remains mandatory output. |
| M03 | L `src/llama-model.cpp:1710–1810` scalar/array hparams, head/KV defaults/key-value size/RoPE dim; C `quantized_llama.rs:384–430` metadata/RoPE choice | Uniform custom grouped query geometry only | P0 / M | **Implemented:** full equal-size heads, compatible uniform grouped-query metadata and defaults, reject arrays/partial rotary and head/key/value mismatch. Nonzero positional oracle proves correct rotary/GQA; MHA/GQA both checked. Per-layer variable geometry remains M06. |
| M04 | L `src/llama-model.cpp:3483–3537` `llama_model_rope_type` NORM consecutive pairs; `ggml/src/ggml.c:4358–4515` rope/rope_ext; C `quantized_llama.rs:184–187,399–430` | Native unscaled adjacent pair RoPE, custom explicit tag | P0 / M for bounded; L for scaled variants | **Implemented standard Llama unscaled only:** base default 10000, explicit base, full rotary, none/linear factor 1; unknown scaling or rotary factor tensors reject. **Missing:** YaRN/LongRoPE/NTK frequency factors, partial dims and NEOX split-half. Acceptance: each family exact domain, positions through context boundary, F64 oracle and pinned real per-family logits parity; no approximations silently mapped to current layout. |
| M05 | L `src/llama-model.cpp:3888+` `create_tensor_qkv`, `src/models/llama.cpp:54–96` optional biases/MoE | Separate bias-free Q/K/V and dense SwiGLU | P1 / L | **Partial:** W15 validates separate standard matrices; optional packed QKV, biases, experts, router, shared experts remain explicit unsupported. Acceptance: exact shape splitting, bias addition, deterministic top-k expert routing/capacity, tested expert and logits references. |
| M06 | L `src/llama-model-loader.cpp:470–514` `get_key_or_arr`; `src/llama-model.cpp:1710+` per-layer arrays | Uniform geometry | P1 / L | **Missing:** actual per-layer width/FFN/head/window overrides. Acceptance: heterogeneous layers with independently checked key/value cache byte bounds and output parity; reject unsupported array metadata until implemented. |
| M07 | L `src/models/qwen2.cpp:3,19`, `src/models/gemma.cpp:3,13` architecture hparams/tensors; C `models/qwen2.rs:275,340,378,391` and `models/gemma.rs:346,395` runtime constructors/forward | Custom adjacent-pair decoder; W15 explicit Llama only | P0 / XL | **Missing:** model-family dispatch for Qwen2/Qwen3/Gemma and further families; each distinct embeddings/normalization/activation/rope/sliding-window/attention shape semantics need exact implementation. Acceptance: independent licensed small fixtures, exact metadata contracts + full/step matched pinned reference logits for each. Reject false architecture labels. |
| M08 | L `src/llama-model-loader.cpp:543+` constructor, `init_mappings:1598`, `load_all_data:1740`; C `candle-core/src/safetensors.rs:408,413,497` load/load_buffer/mapped load | Bounded read-all GGUF v2/v3, compact matrices borrow the input slice; limited Safetensors graph format | P0 / L | **Partial:** W15 standard same-file dense/compact load. **Missing:** memory-mapped and sharded GGUF model input, checked split metadata/offsets, sparse/lazy materialization, real model SafeTensors config/weight mapping. Acceptance: bounded shard and mmap lifetime, duplicate/missing/offset/corruption tests and identical inference across both input storage routes. |
| M09 | L `ggml/include/ggml.h:218+` `ggml_type`; `ggml/src/ggml-quants.c:970,1539,1741,1949,2603+` K and IQ dequantization; C `candle-core/src/quantized/gguf_file.rs:469,569` read/tensor | F32/F16/BF16/Q4_0/Q8_0 only, existing native borrowed direct dot | P0 / XL | **Partial:** W15 mixed floating storage validated on standard fixture; Q4_0/Q8_0 remain same native checked loader paths. **Missing:** Q2_K/Q3_K/Q4_K/Q5_K/Q6_K/Q8_K and IQ/TQ groups one by one, exact block ABI, finite/error modes and direct packed kernels. Acceptance per dtype: actual GGML encoded blocks, F64 independent unpack/dot, same-file logits, memory/dispatch measured; no vendor code. |
| M10 | L `src/llama-quant.cpp:288,545,815,3409,4009` tensor eligibility/type selection and model quantize | Native standalone quantization plus packed decoder subset | P1 / L | **Missing:** complete GGUF writer/converter/quantize policy with calibration, grouped formats, actual per-layer choices, tied embeddings preserved and atomic output. Acceptance: generated valid upstream-loadable quantized fixture, exact serialized metadata/tensor checks, native+reference execution and error ranges. |
| M11 | L `src/llama-vocab.cpp:2610+` vocab metadata, `llm_tokenizer_spm_session:114+`, `llm_tokenizer_bpe_session:935+` | Custom byte-pair model only, own metadata | P0 / XL | **Partial:** W15 validates standard token array cardinality/types/IDs in explicit token-ID route; **does not invoke tokenizer**. Missing actual SPM BPE normalization/byte fallback, GPT2/Llama3 byte-to-unicode/pre-tokenization and family-special contracts. Acceptance: reference token ID sequences for punctuation, multi-script UTF-8, unknown/byte fallback, special tokens, roundtrip, deterministic merge tie tests with actual vocab files; no text entry claim before parity. |
| M12 | L `src/llama-vocab.cpp:4963–5013` tokenize/token_to_piece/detokenize and metadata special defaults near 2610 | Custom special-piece handling and EOS only | P0 / M | **Missing standard** BOS/EOS/UNK/PAD/EOT typed policies, multiple stop IDs, decoder-piece byte rules and safe chat-template integration. W15 explicitly never executes template. Acceptance: token IDs reference parity and split UTF-8 stream, stop precedence and limit/invalid ID tests; template nonexecution by default. |
| M13 | C `models/llama.rs:146–163,503+` Cache/forward; L `src/llama-kv-cache.cpp:71,572,629,748,1070` construction, seq_rm/cp/add/find_slot | Independent native Vec K/V per layer, append+rewind and independent scheduled sequences | P1 / L | **Partial:** W15 token-ID full/step and native rewind, true cache payload counts. Missing multi-sequence shared/paged cache, reference counted prefix, slot reuse, bounded block fragmentation, per-layer/dtype cache. Acceptance: exact multi-sequence oracle and pressure/release/reuse metrics, concurrent cancellation/no alias corruption. |
| M14 | L `src/llama-kv-cache.cpp:2527,2606,2717,2996` state_write/read/meta/data | Native session checkpoint replays token history, no native KV snapshot wire format | P1 / M | **Missing** bounded native cache snapshot + checksum + device/schema/dtype identity, restore without prefill; retain replay as safe fallback only explicit. Acceptance: independent append-prefix vs restored logits, corruption/size/ownership rejection and measured actual bytes/latency. |
| M15 | L `src/llama-kv-cache.cpp:873,920,986` init_batch/prepare/update, `tools/server/server-context.cpp:3890,4111` update_slots/pre_decode | W14 native fair scheduler executes one real token per tick with independent KV/RNG, no fused batching | P0 / XL | **Missing:** true batched/ragged prefill/decode kernels and packed attention with per-sequence lengths, masks, stable ordering and resource plan. Acceptance: batched native outputs vs exact solo, mixed prompts and context bounds, actual useful throughput/latency compared matched host/device; no fake batch claims. |
| M16 | L `tools/server/server-context.cpp:439–473,1777+,1800+,2134+` prompt_save/load/cache RAM/disk | Independent sessions and replay checkpoints | P1 / L | **Missing:** actual prefix reuse and eviction/spill with model + adapter + token key, safe RAM/disk caps and native ownership. Acceptance: matched solo outputs, hit/miss metrics, rejection of incompatible prefix/hash, no stale/isolation leaks and bounded backing. |
| M17 | L `src/llama-sampler.cpp:872,1407,1527,1727,2112,3177` sampler chain/distribution/top-k/top-p/temp/penalty | W14 deterministic native RNG greedy/temp/top-k/top-p + checkpoints | P1 / M | **Partial:** existing custom algorithm independent, missing penalties/frequency/repetition, min-p, configurable chain semantics, deterministic fallback/ties, grammar/speculative compatibility. Acceptance: independent distribution oracles, seed reproducibility, invalid logits filters, matched selected upstream semantics explicitly (different RNG is not exact token parity). |
| M18 | L `src/llama-context.cpp:6181` llama_process and `src/models/llama.cpp:99+` architecture graph; C `quantized_llama.rs:191,247,568` actual tensor graph/head repeat/forward | Native scalar compact CPU projection and layer loops; device graph exists separately | P0 / XL | **Missing unified actual model device execution:** resident native Vulkan / future CUDA/SYCL layer dispatch, compact weights, real GPU KV, graph event dependencies and strict dtype/backend error, hardware parity. Acceptance: software Vulkan native full/step + independent logits, then physical device separately authorized; no CPU computation masquerading as GPU. |
| M19 | C `candle-nn/src/var_builder.rs:652,670`; `models/llama.rs:515+` model load; L `src/llama-model-loader.cpp:1740+` model ownership | Model parameters fixed; training core separate | P2 / XL | **Missing:** native parameter registry with explicit adapter weights/LoRA family, state and integrated train/freeze/load/merge policy; acceptance active adapter/frozen base gradients and finite FD, deterministic checkpoint and actual merged/unmerged logits, license/format constraints. |
| M20 | L `include/llama.h:554,578,1048,1064,1127,1174` native C model/context, token batch and logits | Native C custom text session owns bounded model, native Rust dense/compact token ID APIs | P1 / M | **Partial:** W15 Rust/CLI standard token-ID route, existing custom C ABI unchanged. Missing standard token-ID C family selector and result/trace/abort/cache policy, version/ownership compatibility. Acceptance native C harness same-file F32 token logits, limits/threads/stale handles/results, optional physical backend separate. |

**Acceptance ordering:** M01–M04 (bounded standard Llama token-ID foundation;
W15), M09/M11/M07/M08/M15/M18 (prerequisites for production real-model/inference
coverage), then M05/M06/M12–M14/M16/M17/M20 extensions, M10 format writer and
M19 training bridge. Several XL gates are intentionally not conflated with
completed bounded W15 work.

## W15 current native evidence

- Standard GGUF generated fixtures have nonzero asymmetric projections,
  two layers, head dimension 4 with two rotary frequencies, MHA/GQA,
  tied and untied output. Native dense layer-major prefill and
  incremental exact; compact append/rewind/cancellation bounds.
- Independent original F64 scalar layer-major oracle uses direct
  per-coordinate matrix products, normalization, adjacent-pair RoPE,
  causal GQA attention, SwiGLU and output projection; deliberately disabling
  RoPE measurably changes logits. Max observed absolute error in initial
  4 geometry/storage cases: **1.391481707635e-7** for dense and compact.
- Additional same-file mixed F16/BF16, strict malformed metadata/shape,
  unknown RoPE/MoE/bias/tensor overrides, logical tied storage/work limits,
  and actual CLI opt-in coverage added. Standard text tokenizer not run.
- External actual llama.cpp execution is a separate optional gate; record
  results only if the pinned library and same-file fixture genuinely run.

## Actual same-file upstream execution (W15 final gate)

The exact L pin was compiled locally as a CPU shared library, from source,
with native CPU target, one reference thread, F32 activations and K/V,
FlashAttention disabled, no GPU offload. The optional C harness used the
actual `llama_model_load_from_file`, `llama_init_from_model`,
`llama_batch_ext_add_token`, `llama_batch_ext_set_pos`,
`llama_process`, and `llama_get_logits_ith` APIs on each generated GGUF
file, with identical token IDs [1,3,4,3,5,7]. Two separate contexts evaluated
full prefill and single-token steps. The Rust checker ran the native dense
full and compact incremental paths on the same bytes. Both files passed.

| Original generated fixture | File bytes | Compared logits per execution | Native dense vs actual reference full max abs | Native compact vs actual reference step max abs | Native dense vs compact max abs |
|---|---:|---:|---:|---:|---:|
| Explicit output | 6,656 | 54 | 1.192092895508e-7 | 8.940696716309e-8 | 0 |
| Tied output | 6,304 | 54 | 1.192092895508e-7 | 5.960464477539e-8 | 0 |

216 native-vs-upstream values, tolerance abs 3e-6 + rel 3e-6; upstream
full-vs-incremental max abs 1.192092895508e-7 on both. Fixture weights
are independent synthetic dyadic F32 data, not pretrained. SHA256:

- Explicit: `5d0966382e90037855e1f99aa090370a9e51144a45925a5916816a9a9099553e`
- Tied: `782b2470cd62de1aa32f313e4d585f48d990407e79eee611e87e24e85aca774f`

Reproduce with the optional pinned CPU build and
`crates/aixr-compact-decoder/tests/reference/run_llama_reference.sh`.
This is actual matched standard Llama token-ID execution for the stated
bounded fixtures; no tokenizer, quantized K/IQ, arbitrary model family,
GPU or performance equivalence claim.

Final scoped default/debug model tests 22/22; release 49/49 including
downstream text-runtime/session/C API; strict scoped all-targets Clippy and
format check pass. Actual preexisting text C release harness passes with
259 exact checkpoint replay logits and nine native FIFO token steps.
