# W16 model lane source-backed audit
Pinned llama.cpp 7b4e98e2c4df963fdcaed2dacd6cbd200a3d1ed1; source inspected:
- src/llama-vocab.cpp llm_tokenizer_spm_session, llm_tokenizer_bpe_session, load and tokenize/token_to_piece; src/unicode.cpp GPT2/Llama3/Qwen2 lexeme contracts. Original implementation uses native heap and independent Unicode-category scanning; not copied upstream code.
- src/models/qwen2.cpp load_arch_hparams/load_arch_tensors/build_arch_graph, src/llama-model.cpp create_tensor_qkv and architecture RoPE type.
- src/llama-kv-cache.cpp state_write/read/meta/data, src/llama-sampler.cpp min-p, penalties, temperature/top-k/top-p, public include/llama.h.
## Qualification
- M11 partial->substantial strict implemented standard SPM and GPT2/Llama3/Qwen2 byte-BPE subsets. Actual native upstream vocab reference with 5 generated fixtures (SPM prefix on/off, BPE three named variants): 5,880 exact token sequences; 54,214 exact token IDs; 1,574 exact decoded pieces; corpus includes Turkish, Chinese, emojis, whitespace, combining marks, contractions, numbers, punctuation and special controls. Open production-vocab metadata variations, user-defined/unused token handling, other pretokenizers/normalizers, tokenizer file variants, actual large model qualification.
- M12 bounded special-policy implementation: exact BOS/EOS/UNK/PAD/EOT/EOM model metadata, explicit injected vs literal raw IDs, token-level bytes and prefix removal, multiple terminal stops, split UTF-8 preserved. Templates never execute, no broad template compatibility; model labels strict.
- M07 partial actual standard Qwen2 compact token and text path, split-half RoPE, uniform GQA/MHA, separate optional Q/K/V and output biases, mixed F16/BF16, tied/untied output. 864 independent F64 logits max abs 1.690517605901e-7. 216 actual pinned llama.cpp full and incremental Qwen2 logit comparisons max abs 2.086162567139e-7. Real CLI. Other model families, fused QKV, variants, physical GPU remain open.
- M14 bounded implemented direct native KV+logit snapshot with SHA-256 full-file identity and checksum, geometry/position/finite caps, sampler history and state, native scheduler and C ABI restore without prefill. Exact continuation across custom and standard families; legacy replay remains explicit and does not mistakenly accept native bytes. Not authenticated, no direct pointer import, no physical GPU cache representation.
- M17 bounded advanced sampler implemented: recent history penalties, min-p/min_keep, fixed chain semantics, stable ties, actual normalized probabilities, 40,000 independent native draws vs distribution with duplicate seed sequence exact, invalid inputs don't advance RNG, v3 checkpoint with v1/v2 compatibility. No grammar/speculative/dynamic adapter claims.
- M20 bounded standard C ABI v3: family selector, actual standard score/ranked BPE and token IDs, text and token starts, native snapshot, advanced sampler and native FIFO scheduler. Strict ownership/stale handle/limits existing harness. No physical acceleration; no full runtime-wide model interoperability.
## Reproduce
source ../toolchain/env.sh ; export CARGO_TARGET_DIR=<absolute target>
export LLAMA_SOURCE=<model-refs/llama> LLAMA_LIB_DIR=<model-refs/llama-build/bin>
bash crates/aixr-tokenizer/tests/reference/run_llama_spm.sh
bash crates/aixr-compact-decoder/tests/reference/run_llama_reference.sh
bash crates/aixr-text-capi/tests/run_c_harness.sh release
bash crates/aixr-text-capi/tests/run_llama_reference.sh
