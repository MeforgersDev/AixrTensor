# Native IQ grid execution and pretrained-model qualification

## Independent source references

* Pinned llama.cpp / GGML commit `7b4e98e2c4df963fdcaed2dacd6cbd200a3d1ed1`, MIT:
  * `ggml/include/ggml.h` `ggml_type`, `ggml_quantize_chunk`, public type traits.
  * `ggml/src/ggml-common.h` block structures and immutable numeric codebooks.
  * `ggml/src/ggml-quants.c` `dequantize_row_iq2_xxs`, `dequantize_row_iq2_xs`,
    `dequantize_row_iq2_s`, `dequantize_row_iq3_xxs`,
    `dequantize_row_iq3_s`, `dequantize_row_iq1_s`, `dequantize_row_iq1_m`.
  * `src/models/llama.cpp` model tensor geometry; `src/llama-arch.cpp`
    legacy separator spelling; `src/llama-vocab.cpp` BPE/SPM tokenization,
    token attributes and special-token partition.
* Original pretrained checkpoints: Karpathy's TinyLlamas MIT model
  repository `karpathy/tinyllamas` revision `0bd21da7698eaf29a0d7de3992de8a46ef624add`,
  trained on TinyStories. The public GGUF conversions are pinned to
  `ggml-org/models` revision `499bc8821c6b12b4e53c5bffcb21ec206f212d81`.
  No external checkpoint or executable source is redistributed here.

## Native execution

All seven previously missing IQ grid formats use a checked 256-element block:

| Format | Type ID | Bytes/block | Bits/weight |
|---|---:|---:|---:|
| IQ2_XXS | 16 | 66 | 2.0625 |
| IQ2_XS | 17 | 74 | 2.3125 |
| IQ2_S | 22 | 82 | 2.5625 |
| IQ3_XXS | 18 | 98 | 3.0625 |
| IQ3_S | 21 | 110 | 3.4375 |
| IQ1_S | 19 | 50 | 1.5625 |
| IQ1_M | 29 | 56 | 1.75 |

The numeric codebook byte arrays under `aixr-gguf/src/wire/` are format
constants required to decode an existing file exactly. The source MIT
notice is adjacent; executable algorithms are independent Rust. These
binary constants are not counted as native source lines.

`IqGridBlock` independently extracts little-endian grid indices, sign
parity, group scales, ternary offsets and the distributed IQ1_M binary16
scale. The direct CPU `aixr-gguf-matmul::Matrix` validator checks finite
scales, then visits packed components in logical index order without
materializing a dense weight matrix. The original lowbit report slots
remain stable; IQ grid statistics have separate counters. The Vulkan
resident model path explicitly rejects the new IQ grid formats rather
than silently falling back.

The native encoder independently minimizes importance-weighted squared
error: exhaustive local centroid fitting, optimal even/odd parity
correction by minimum incremental lane penalty, exhaustive local scale
selection, and three global half-scale candidates. Actual rounded
wire-reconstructed binary32 values determine the final error. This is a
bounded deterministic search, not a claim of upstream encoder quality
or performance equivalence. The regular mixed-precision conversion
pipeline supports all seven format names, explicit per-tensor rules,
and its existing error gates and limits.

## Actual external quantization comparison

`crates/aixr-gguf-matmul/tests/reference/run_iq_grid_reference.sh`
builds an independent C caller against the pinned actual GGML CPU
library. For each format it compares 64 pseudo-random valid wire blocks,
64 actually GGML-encoded nonuniform importance blocks, and 8 native
encoded nonzero blocks. The C library's actual `to_float` result is
compared bit-for-bit to native decode; direct packed matmul products
are independently accumulated from the returned values in F64.

* 243,712 exact F32 decoded bit comparisons, 504 F64 independent
  direct products, maximum observed absolute product error
  5.260668694973e-5 (declared mixed absolute/relative tolerance).
* Each native encoder test block beats zero-output squared error.
* Native regular tests independently check block sizes, zero-grid
  analytic outputs, exact packed multiplication, finite-scale rejection,
  deterministic encoding, malformed lengths, negative importance
  rejection and input NaN rejection.
* For 8 rows × 2048 columns, borrowed IQ weight payload ranges from
  3,200 bytes (IQ1_S) to 7,040 bytes (IQ3_S), versus 65,536 dense F32
  weight bytes. Reported elapsed samples are one-shot same-input
  measurements, not portable speed claims.

## Full model conversion

`native_conversion_models --iq-grid` converts the tied token
embedding/output projection of a complete native 256-width Llama
fixture, leaving other weights FP32. This is a genuine mixed model,
not a full-model IQ speed/accuracy claim. Each format preserves exact
native dense-decoded versus direct packed incremental output across
102 logits; 714 logits total, maximum native dense-oracle absolute
error zero. The source payload is 1,593,344 bytes; mixed IQ payloads
range 1,576,786–1,577,806 bytes. Original unquantized model relative
L2 error ranges 0.039736–0.209446 across the seven formats.

Pinned actual llama.cpp full/step runs on the seven decoded F32 files
produce 1,428 strict direct dense/compact logit comparisons, maximum
absolute error 1.117587089539e-8. On the seven actual same-file IQ
packed GGUFs, the 1,428 independent external comparisons use the
already-declared 0.005 mixed tolerance for GGML Q8_K/Q8_0 activation
dot versus native F32 activation dot; maximum 2.014683559537e-5.
These are not task-level quantization accuracy claims.

## Two pretrained checkpoint executions

`run_pretrained_reference.sh` downloads exact public pretrained files
only if needed and verifies SHA-256 before execution. The two
unmodified files have these identities:

| File | Bytes | SHA-256 |
|---|---:|---|
| stories260K.gguf | 1,185,376 | 270cba1bd5109f42d03350f60406024560464db173c0e387d91f0426d3bd256d |
| stories15M.gguf | 98,357,920 | 61b50d457809a5194818fd22e6724b456cd7bb9a6264c52c8110684c53f3704a |

The legacy exporter uses `tokenizer.ggml.seperator_token_id` (the
historical spelling used by upstream) and U32_MAX for absent padding
and separator tokens. The loader now admits exactly these aliases
and absence sentinels while rejecting conflicting aliases, malformed
metadata and invalid required IDs. No silent architecture fallback.

Native dense full-prefix and native compact cached incremental
execution on each original file were compared against pinned
llama.cpp independently using the same model and token sequences
`1 3 4 3 5 7` and `1 298 301 141 255 89 1 2`. The opt-in
pretrained comparator declares absolute+relative tolerance 2e-4,
relative L2 at most 2e-5 and exact per-row argmax, taking account
of larger real F32 reductions without loosening existing fixture
gates.

* 260K: 7,168 logits per path (14 × 512). Native dense vs reference
  worst absolute 1.144409179688e-5.
* 15M: 448,000 logits per path (14 × 32,000). Native dense vs
  reference worst absolute 7.343292236328e-5; worst relative L2
  4.458081594257e-6.
* Total 455,168 distinct logits per path, 910,336 actual native-vs-
  external comparisons, exact argmax for all 28 rows, and all
  455,168 native dense versus compact cached outputs bit-identical.

This is real pretrained model compatibility in the bounded standard
Llama CPU route, not a claim about arbitrary future GGUF model
families or hardware throughput.

## Actual tokenizer vocabulary qualification

The four source-pinned GGUF vocab-only files from llama.cpp's
`models/` directory use the real upstream Llama SPM, GPT-2,
Llama3 BPE and Qwen2 vocabularies. No external vocab data is
redistributed. `run_real_vocab_reference.sh` compares the actual C
tokenizer and detokenizer and every token's byte piece, including
control/unknown and user-defined entries. Corpus inputs include
ASCII and punctuation, Turkish, CJK, emoji, combining marks,
whitespace and line breaks, contractions, byte fallback, and
actual family control markers.

Four interoperability fixes were required:

* Legacy absent optional token IDs and both separator key spellings
  are validated rather than ignored.
* A standard ranked BPE table need not be in topological creation
  order: real tiktoken exports contain alternative splits whose
  component producing pair appears later. All pairs still have
  existing valid operands and exact strictly longer concatenation;
  duplicate rules are rejected. The original custom dialect retains
  its stricter dependency-order validation.
* Qwen2 user-defined entries (type 4) are distinct from ordinary
  bytes. Explicit `encode_reference_bpe` reproduces upstream
  user-defined-token recognition even when control parsing is
  disabled. Existing `EncodeSpecial::Literal` never emits any
  special label and `Reject` rejects all such labels. No default
  weakening of untrusted-input behavior.
* GPT-2 and Llama3 have default external detokenization whitespace
  cleanup; Qwen2 does not. `detokenize_reference_bpe` is opt-in,
  uses the model flag, and preserves default raw lossless bytes.

| Actual vocabulary | Encode sequences | Token IDs | Exact pieces | Exact reconstruction sequences |
|---|---:|---:|---:|---:|
| Llama SPM | 1200 | 16546 | 32000 | 1200 |
| GPT-2 | 1200 | 15464 | 50257 | 1200 |
| Llama3 BPE | 1200 | 11986 | 128256 | 1200 |
| Qwen2 | 1200 | 12012 | 151936 | 1200 |
| Total | 4800 | 56008 | 362449 | 4800 |

Sequence comparisons use all four combinations of upstream
add-model-special / parse-special flags. Reconstruction is compared
as bytes against actual native `llama_detokenize`; this intentionally
does not make whitespace-cleaning detokenizers artificially lossless.
Additionally the previous generated-vocabulary contract corpus
remains exact. Native tests verify reverse UTF-8 raw roundtrip,
deterministic merges, work bounds and explicit safety policies.

Exact SHA-256 identities:
16c3724582d59aa8bf84711894e833f916ee46a31d80e21312759c48bf8d0e69  ggml-vocab-llama-spm.gguf
cedc56ca6e2e89f63e781696d1fd76b4b1d49e6720dee86463e915f6e90016ac  ggml-vocab-gpt-2.gguf
97272e430d53bc7688f52d5e0ad8ea8f163ede9f1bbd1694feaa504797d5d96e  ggml-vocab-llama-bpe.gguf
44c2f46b715f585c6ab513970e8a006bfa5badd6108560054921cf598d154d8c  ggml-vocab-qwen2.gguf

## Qualification scope

M01, M09 and M11 are bounded CPU acceptance rows supported by
the above real model files, format ABI, independently linked reference
execution and actual vocab artifacts. New IQ GPU kernels, unrelated
tokenizer families (e.g. Unigram and WordPiece), arbitrary proprietary
checkpoints, production-scale quality/speed, and broader model
architectures are not established by these tests.
