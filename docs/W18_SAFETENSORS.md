# W18 native SafeTensors mapped Llama model loading

Base W18 conversion/sampling checkpoint. Independent native Rust importer,
no Python runtime or vendor tensor implementation. Source comparison:
actual inspected Candle MIT/Apache-2.0
`huggingface/candle@e3e84bdddd7166561f862054a54a82fa49bde1b8`,
`candle-core/src/safetensors.rs:408–419,431–497,532–537` owned buffer,
mapped and multi-file name routing. Actual pinned MIT llama.cpp
`7b4e98e2c4df963fdcaed2dacd6cbd200a3d1ed1`,
`conversion/llama.py:203–208,299–303` Q/K per-head row permutation;
`src/llama-model-loader.cpp:543+,1598,1740` load/mapping lifecycle.
Independent implementation compares semantics, not copied source.

* `aixr-model-loader::safetensors::parse_file`: own SafeTensors
  little-endian length, bounded header, strict duplicate-key JSON (serde
  JSON only), F32/F16/BF16 scalar byte count and dimensions, disjoint
  contiguous offsets, no holes/overlap/trailing payload, UTF-8 JSON guard,
  string-only user metadata. Unsupported dtypes rejected, rank-zero and
  empty tensors permitted by container parser but not model shapes.
* `LlamaSafeModel::parse`: strict supported dense HF Llama family config,
  actual model name mapping for attention and MLP projections, final
  embedding/layer norms, tied or untied output. Explicit numbered or any
  caller-owned named shards, safe basenames, no automatic path traversal,
  exact index weight_map and total_size, duplicate/missing tensors/shards,
  shape and cache/aggregate budget checked using native layout. Tied
  duplicate output must have identical logical shape/dtype/bytes; canonical
  native model retains only one payload. Unknown semantic extensions fail.
  Source fingerprint includes actual config, shard index, canonical names
  and bytes; does not allow snapshot mixing across different containers.
* `load_llama_safetensors`: actual native direct borrowed mixed F32/F16/BF16
  matrix storage into compact model, no copied GGUF payload or dense
  weight materialization. Native normalization vectors alone are decoded.
  HF Llama Q/K weights are split-half RoPE; dedicated model execution
  dialect selects that rotation. Native virtual tensor index is **not**
  serializable or quantizable until explicit layout conversion.
* `write_llama_gguf`: native streaming Q/K row permutation per head
  transforms HF split-half layout into actual standard GGUF adjacent-pair
  layout. Other payload bits preserved and tie remains implicit. Native
  atomic writer from W18 publishes without overwrite.
* Actual CLI `cargo run --locked -p aixr-compact-decoder --bin aixr-safetensors -- config.json model.safetensors.index.json SHARD1 SHARD2 --export model.gguf -- 1 3 4`.
  Index may be `-` for single-file input. Safe bounded owned reading by
  default. Immutable memory mapped source through existing
  `MappedFiles::open_immutable` requires caller safety guarantee that
  backing files cannot be changed/truncated for the entire mapping lifetime.
  Model borrows lifetime-bound matrix slices; no manufactured static pointers.

## Qualification

Five new tests: owned actual three-shard native execution, exact single-file
vs shards with verifiable tied duplicate, strict malformed config/index/
missing/duplicate/wrong-owner/corrupt/byte bounds, 693 deterministic byte
mutations and every truncated file length, actual native CLI inference
and atomic export. Existing 2 text scheduler comparisons required explicit
usize sum annotations because transitive `serde_json::Value` integer
PartialEq adds type-inference alternatives; no assertion or behavior change.

Actual native two-layer synthetic tiny Llama fixtures (W=32, H=64,
Q=4, KV=2, vocab17, context16). Three named shards each. Actual compact
full/step and memory-mapped/owned paths gave **306 exact logits** (102
each), verified direct payload pointers inside mapped file extents.

| Model | Actual borrowed matrix bytes | Encoded source payload | HF native split-half vs exported adjacent-pair max abs |
|---|---:|---:|---:|
| tied F32 | 75,904 | 76,544 | 0 |
| untied F32 | 78,080 | 78,720 | 1.490116e-8 |
| tied mixed F16/BF16/F32 | 48,192 | 48,832 | 2.980232e-8 |

Actual pinned llama.cpp full/step consumed the exported logically exact
F32 GGUF bytes of all three fixtures. 306 incremental logits and dense
full actual reference at predeclared 3e-6 threshold; max 5.960464e-8.
Native exported compact vs native decoded-F32 model logits exactly equal.
This is **not** an upstream SafeTensors direct file execution claim
(llama.cpp's runtime uses GGUF): upstream executes the actual native
serialized standard layout corresponding to the same logical weights.

M08 bounded acceptance adds strict SafeTensors model mapping and native
borrowed / mapped / single / shard / actual export paths to W17 GGUF
numbered shard lifetime and corruption tests. Unsupported HF architecture
families, quantized/complex/subbyte SafeTensors, arbitrary sparsity,
general HF tokenizer and scaled/partial RoPE remain unimplemented.
No pretrained production model quality or physical GPU claim.

```sh
cargo test --locked -p aixr-compact-decoder --test safetensors
cargo clippy --locked -p aixr-model-loader -p aixr-compact-decoder -p aixr-gguf --all-targets -- -D warnings
export LLAMA_SOURCE=/pinned/llama.cpp LLAMA_LIB_DIR=/actual/cpu/build/bin
bash crates/aixr-compact-decoder/tests/reference/run_safetensors_reference.sh
```
