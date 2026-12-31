# W17 native model and sequence execution qualification

Exact base d3cfb6ef3f5ed9d6a12bea2407b39f3d9de016d6. Independent native
Rust algorithm and original synthetic fixtures; no vendor code copied.
Reference CPU llama.cpp/GGML exact revision
`7b4e98e2c4df963fdcaed2dacd6cbd200a3d1ed1` (MIT).
Source examined: `ggml/src/ggml-common.h` block layouts and
`ggml/src/ggml-quants.c` K block functions (Q2/3/4/5/6/8: lines
970,1315,1539,1741,1949,2922); `src/models/qwen3.cpp` per-head Q/K
RMS, `src/models/gemma.cpp` embedding scaling, tied output and GEGLU,
`src/llama-model.cpp` split-half rotary family, `src/llama-model-loader.cpp`
numbered shard validation, `tools/gguf-split/gguf-split.cpp` metadata
split format; `src/llama-kv-cache.cpp` reference cache lifetime semantics
and `src/llama-context.cpp` batched scheduling. No upstream runtime
dependency in production.

## Actual functional and numerical scope

| Frozen row | Evidence | Remaining |
|---|---|---|
| M07 | Native strict compact Qwen3 and original Gemma explicit head dimensions (not width/head derived), Q/K head RMS for Qwen3, Gemma scaled embeddings/GEGLU/tied output, split-half RoPE; 1,296 independent F64 logits max 2.590063e-7, GQA/MHA, mixed precision and native snapshots. Actual pinned llama.cpp Qwen3 tied/untied and Gemma all 324 full/step matched logits, max 2.384186e-7 using explicit Gemma binary16 GELU mode. C v3 selectors 4,5,6, with exact native snapshot replay. | Further model families, sliding/scaled attention, arbitrary large checkpoint metadata, GPU. Partial broader M07. |
| M04/M05 | Explicit independent head geometry, Q/K norm and original Gemma activation, strict unsupported labels. | Other rotary scales, arbitrary projection layouts and MoE. Partial. |
| M08 | Actual numbered GGUF split set validation, borrowed per-shard payload index, aggregate bounds, actual read-only memmap2=0.9.8 mapping via unsafe immutable-file lifetime contract. 24 tensors, 7,904 mapped bytes and 54 exact same-model logits vs standalone. Misordered, missing, wrong type/count, duplicate, corrupted, excessive and mismatched metadata reject. | Full SafeTensors model architecture config mapping, arbitrary sharded schemes and sparse loading. Partial broader row. |
| M09 | Native Q2/3/4/5/6/8_K exact 256-value packed blocks, direct strict FP32 dot, selected embedding rows, no dense packed execution expansion. Actual independent GGML encoded/decoded: 32,256 exact decoded FP32 bit values and 126 F64 dot checks, max abs 9.934744e-5; independent logical wire oracle 101,376 exact values / 2,772 products. Six actual quantized generated GGUF models: 612 exact native packed vs decoded-F32 compact logits and native dense same-file exact. External pinned llama.cpp F32 decoded-file comparison max 1.788140e-7; same-file actual Q2–Q6-K native vs GGML Q8_K activation dot max abs 6.518960e-4, declared separate 5e-3 atol/rtol; Q8_K external model-weight route not supported/claimed. | IQ/TQ, wider accelerator and native quantized-activation policies remain; partial M09. |
| M13 | Actual immutable 16-token CPU KV pages, reference-counted full prefix, copy-on-write tail, bounded per-layer page capacity, logical visible rewind, release, actual native snapshot. Two native threads forked and computed exact independent solo continuations; 6 resident shared pages, 4,608 actual backing bytes vs 3,360 visible bytes, drop releases sharing; no logical alias corruption. | Native alternative cache dtypes, physical device and cross-session allocator pool reuse. Partial broader M13. |
| M15 | **Bounded CPU acceptance** true ragged native projections via Matrix.matmul and packed per-sequence causal attention score offsets, disjoint KV, checked admission and rollback from late native RMS overflow. Qwen3/Gemma each 153 logits exact vs solo, 17 tokens and 8 ragged rounds, 120 actual projection calls/9,792 weight scalar decodes vs solo 255/20,808. Actual K4 model matched eight-sequence 44-token batch/solo with 7 alternated samples: median batch 185.164 ms vs solo 643.717 ms; 56 projection dispatches, 2,782,976 actual scalar decode count vs 17,492,992 solo projection terms. | GPU model batch and production throughput remain outside qualified CPU scope. |
| M16 | **Bounded CPU acceptance** model/numerical-policy-bound exact longest-prefix reuse; API only inserts actually executed prefixes, no caller-supplied cache state. LRU bounded RAM capacity including page backing, optional exact native disk snapshot with byte cap, checksum, model identity, token key, finite logits, private-owned file cleanup. Native 104 reused tokens, 2 RAM/1 disk hit, 213 decoded tokens, 8 RAM/5 disk evictions, 7,944 bytes retained disk under 12,000 cap. Exact solo logits and corrupt snapshot rejection; numerical policy mismatch rejected. | Adapters not supported, persistent shared multi-model disk cache and inter-process trust are outside scope. |
| M18 | CPU only; no model GPU device path was fabricated. | Actual device-resident full model and cache remain open. |

**Gemma precision investigation.** Pinned source
`ggml/src/ggml-cpu/vec.h:46,1589–1601` defines GGML_GELU_FP16;
`ggml-cpu.c:4086+` builds the lookup by decoding binary16, evaluating
tanh GELU and rounding back to binary16. The original strict comparison
failed because native FP32 gate avoids both roundings (max observed
3.379583e-5). The new explicit native compatibility mode computes the
same precision choices without a copied table, then passes the original
3e-6 mixed comparison tolerance (max 2.384186e-7). Default native FP32
mode is preserved and validated independently against F64. Their snapshot
identities differ. No tolerance was relaxed for Gemma.

K fixture actual borrowed packed bytes 131,880 / 172,700 / 226,080 /
276,320 / 329,700 / 458,440 vs identical logical dense-equivalent
1,610,752 bytes (including norm storage). These are actual payload
observations, not process RSS or physical GPU transfer performance.
The native K packed matmul strictly accumulates F32 activations; external
GGML CPU K dot quantizes activations to Q8_K. Separate correctness bounds
make this numerical-policy difference explicit.

## Reproduction

```sh
cargo test --locked -p aixr-gguf -p aixr-gguf-matmul -p aixr-model-loader -p aixr-compact-decoder -p aixr-text-runtime -p aixr-text-session -p aixr-text-capi
cargo clippy --locked -p aixr-gguf -p aixr-gguf-matmul -p aixr-model-loader -p aixr-compact-decoder -p aixr-text-runtime -p aixr-text-session -p aixr-text-capi --all-targets -- -D warnings
export LLAMA_SOURCE=/path/to/pinned/llama.cpp LLAMA_LIB_DIR=/path/to/native-cpu-build/bin
bash crates/aixr-gguf-matmul/tests/reference/run_ggml_k.sh
bash crates/aixr-compact-decoder/tests/reference/run_llama_reference.sh
bash crates/aixr-compact-decoder/tests/reference/run_k_models.sh
bash crates/aixr-text-capi/tests/run_c_harness.sh release
bash crates/aixr-text-capi/tests/run_llama_reference.sh
```

No claims of physical B580, llama.cpp performance equivalence, production
quality, full model family, IQ/TQ or broad Safetensors checkpoint support.
