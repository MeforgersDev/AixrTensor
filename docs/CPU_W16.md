# Retained CPU execution: K panels, qualified tuning, epilogues and compact weights

These are additive native Rust implementations, not references delegated to another runtime. The W15 existing prepared CPU mode remains default for its existing configuration. W16 optimization is explicit through Rust `PackedExecutionOptions`, `RuntimeConfig.prepared_cpu_optimization`, CLI `run-packed-fused`/`run-packed-tuned` (and corresponding verify commands), or the C extension `include/aixr_prepared_cpu.h`. Unsupported or over-budget work errors rather than changing precision/device silently.

## Strict execution and resource contracts

* Retained dense RHS keeps the existing K-major grouped column format. `ResidentAlgorithm::Blocked { block_k }` loops over bounded K panels and up to four rows; existing output tile bytes hold partial accumulators. Native AVX2 separate multiply/add or portable scalar tails visit the contraction in exactly ascending order. Output may be partially written on cancellation; the arena publishes only successfully completed tiles. K-panel SIMD/scalar counters count partial panel executions, not unique output values.
* `ResidentTuner` checks six actual candidates (single/four-row, K blocks 32, 64, 128, 256) against an independent strict scalar traversal before timing. Each timed trial is rechecked. Process-local exact key includes dtype, M/K/N, flat tile range, kernel, CPU capability snapshot and algorithm revision. A bounded LRU stores raw observations; median and p95 select with deterministic tie order. Explicit `invalidate` takes a fresh capability snapshot when placement/thermal or host conditions change. Hot hit returns only a compact decision without cloning timing series. Trials use two exact-capacity scratch buffers, work cap includes verification/warmups/timed work. No persistent profile import or physical cache flush. Ordinary worker scratch and the serialized trial scratch reservation share the configured scratch cap; reports distinguish peak actual trial capacity and reservation. Tuner metadata is bounded by entry/sample counts, not claimed as measured RSS.
* Single-use, unobserved `Matmul -> Add -> Mul -> Relu` chains (optional earlier stages) lower to one native packed worker tile; same dtype/shape and immutable inline scalar/feature constants only. Original graph first validated, transformed graph revalidated and replanned, with matched value metadata. Every post-op rounds in output dtype in original order. Intermediate retained or multi-use values do not disappear. Epilogue constant capacity and RHS pack share the configured cache cap. Runtime staging keeps only eligible immutable weight and fused constants in the exact structural key; refreshed LHS remains a hit; changed constant/session evicts. Actual dispatch counts and output parity qualify this path. No broad graph fusion or mixed-dtype claim.
* `ResidentCompressedRhs` packs F16/BF16 words exactly and native Q4/Q8 signed codes plus original per-feature block scale. Each physical Q4 byte retains two nibbles. Native AVX2 BF16 conversion, separately detected F16C, Q8 extension and Q4 nibble sign extension; four-row weight decode reuse, scalar tails and explicit portable path. F32 accumulation, compact or F32 lhs, no whole dense operand expansion. Source quantized input must use Aixr canonical Q4/Q8, not GGUF Q4_0/Q8_0. This is a retained **operator API**, not a half/quantized public graph dtype. A one-time native repack creates its own storage without owning the source. No assumption reduced payload always improves time.
* Explicit `ResidentRhs::from_tensor_view` and `multiply_strided_tile` pack or directly read Tensor's logical transpose/slice/zero-stride offsets without a dense materialization. The strided route is intentionally scalar, not a hidden AVX2 claim. Common graph planner still requires contiguous inputs; no generic strided graph admission.
* C prepared CPU API v1 adds separate versioned structs/functions. Existing ABI1 config, job, result layouts unchanged. C config caps arena+scratch+packed allocations across all contexts separately from the host staging cap. Job evidence has owner checks; taken result evidence survives runtime/session/job destruction. Nonterminal/unsupported/stale queries leave caller output unchanged. CPU job metadata accepts both actual core and prepared CPU backends, not Vulkan. Linux native harness checked; Windows C execution remains unqualified.

## Reference source and acceptance mapping

Source read independently at the existing pinned audit revisions: oneDNN `src/common/primitive_cache.cpp::primitive_cache_t::get_or_create` and `primitive_attr.hpp` post-op/scale ownership (R-DNN); llama.cpp GGML `ggml/src/ggml-cpu/ggml-cpu.c` CPU type traits and Q4/Q8 dot dispatch (R-L); ONNX Runtime existing `graph_partitioner.cc` and official ORT1.22 C execution. No upstream algorithm/source was copied. GGML quantized format and accumulation semantics differ from Aixr native symmetric format; no falsely matched format/performance ratio.

| Audit row | W16 actual qualification | Remaining |
|---|---|---|
| C05 | bounded K panels with ascending strict K, same input/pack and actual resource counters | additional L2/LLC hierarchical tiling, ISA kernels |
| C06 / G03 | **bounded accepted** inline scalar/feature bias, scale and ReLU, no observable intermediates, one native dispatch, actual math and bytes | other activations/post-op order/strided providers, dynamic external data |
| C08 | direct retained F16/BF16 native compute and compact lhs, exact finite values, actual bytes | common graph half dtype and hardware breadth |
| C09 | native retained canonical Q4/Q8 blocks, packed nibble/byte direct math, AVX2 code decode, independent original-byte oracle | common prepared graph quantized dtype, GGML formats, integer/quantized activation native dot |
| C10 | explicit scalar native direct strided view access and pack input; no materialization | optimized SIMD arbitrary strides, unified graph layout |
| C12 | bounded arena + packed constants + shared trial scratch per context, actual worker peak | unified allocator across contexts and host pool, true process RSS |
| C13 | **bounded accepted** explicit Runtime CPU optimized config and native C config/evidence | other dtypes/backend selection beyond prepared float subset |
| C15 | **bounded accepted** measured six native kernels, independent oracle gate, raw timings, bounded process-local cache, context/session ownership | more algorithm families and cross-host stable profile provenance |
| C16 | actual same-input ORT 1.22 math parity via native C, internal same-process kernel timing | matched external kernel timings with identical allocation scope |
| G02 | shape/dtype/layout revision/CPU capability process-local LRU tuning record, hot no-allocation decision | unified provider/dtype primitive executable cache, cross-session concurrent shared cache |
| C03/C11 | exact existing context replacement on changed fused constant/cache/session, tuning LRU | versioned external immutable weights and cross-context retained pack eviction |
| G18 | explicit half/F32 and existing symmetric per-block codes/scales | asymmetric calibration/zero-points/general precision controller |
| C07/C14/G09 | existing AVX2/portable and added F16C feature detection | AVX512/AMX/NEON/SVE, verified topology/NUMA affinity |

Rows are intentionally overlapping and bounded. No full competitor parity, external GPU execution, hardware-wide performance, or production completion is inferred.

## Reproduction

```sh
cargo test --locked -p aixr-cpu-opt -p aixr-execution-plan -p aixr-runtime -p aixr-runtime-capi
cargo clippy --locked -p aixr-cpu-opt -p aixr-execution-plan -p aixr-runtime -p aixr-runtime-capi --all-targets -- -D warnings
cargo run --locked --release -p aixr-cpu-opt --example resident_tune_bench
ORT_HOME=/path/to/onnxruntime-linux-x64-1.22.0 bash crates/aixr-runtime-capi/tests/run_prepared_cpu_c.sh release
```

Benchmark raw observations: [w16-cpu-tune-compressed](../comparisons/results/w16-cpu-tune-compressed.txt). Same process, fixed deterministic shape 65x129x97, independent strict FP32 reference. Candidate warm timing uses 15 trials; compact paths use 31 alternated samples against retained dense FP32 already decoded from the exact same compact/quantized inputs. The actual compact paths retain 26,832 B half/BF16, 8,788 B Q4, 15,496 B Q8 versus 53,664 B retained dense pack. The benchmark is contended: compact kernels can be slower despite smaller retained bytes. No universal acceleration claim and no comparison to a different original unrounded matrix.
