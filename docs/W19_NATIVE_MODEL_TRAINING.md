# Resident Vulkan model, reverse-mode training and output-head adapters

Baseline: `0be0825eabaac7ba0643b659b752cfea257c2274`. The native Rust
implementations below introduce no Python dependency, external tensor
executor or implicit CPU compute route. Device qualification here is actual
Mesa llvmpipe SoftwareCpu, Vulkan 1.1 compute and synchronization validation.
Physical discrete GPUs, CUDA/SYCL and production-size model throughput are
separate NOT_RUN gates.

## Source inspection and bounded implemented paths

Actual independently pinned source files were inspected; the implementation
is original. Source comparisons are not claims that the competing engine
was executed.

- ggml-org/llama.cpp
  [7b4e98e2c4df963fdcaed2dacd6cbd200a3d1ed1](https://github.com/ggml-org/llama.cpp/tree/7b4e98e2c4df963fdcaed2dacd6cbd200a3d1ed1)
  (MIT), actual checkout and C reference build:
  `src/models/llama.cpp::llama_model_llama::build_arch_graph` (94),
  `src/llama-context.cpp::llama_context::process_ubatch` (2375) native
  graph execution, `ggml/src/ggml-quants.c` codecs, `src/llama-kv-cache.cpp`
  cache ownership; `src/llama-adapter.cpp:151–387::llama_adapter_lora_init_impl`
  checks metadata and resolves named A/B tensors. Our backend consumes the
  already admitted model and native GGML wire without expanding quantized
  matrices; the adapter format is explicitly Aixr-specific, not upstream GGUF
  LoRA import.
- huggingface/candle
  [e3e84bdddd7166561f862054a54a82fa49bde1b8](https://github.com/huggingface/candle/tree/e3e84bdddd7166561f862054a54a82fa49bde1b8)
  (MIT OR Apache-2.0). Actual
  `candle-transformers/src/models/quantized_llama.rs::forward_attn` (191),
  `repeat_kv` (247), `from_gguf` (367), `forward` (568), and
  `candle-nn/src/var_builder.rs::get_with_hints` (203),
  `from_varmap` (632) inspected. Native GQA uses each resident KV head for
  all its grouped query heads, with immutable native append copies rather
  than repeated host K/V arrays; its training registry is named, frozen or
  trainable, and separate from model source storage ownership.
- tracel-ai/burn
  [1bd6e1cd3925b800242df176621f3a9fdd9ff825](https://github.com/tracel-ai/burn/tree/1bd6e1cd3925b800242df176621f3a9fdd9ff825)
  (MIT OR Apache-2.0). Actual `crates/burn-optim/src/optim/adamw.rs::step`
  (71), `AdaptiveMomentumW::transform` (152),
  `precision/optimizer.rs::step` (29), `to_device` (54) inspected.
  Native F32 AdamW maintains resident first/second moments and bias
  correction; unlike Burn's precision wrapper, W19 does not yet support
  accelerator optimizer state migration, half master/auxiliary state or
  AMSGrad on device.

### M18 — native model execution

Opt-in `aixr-compact-decoder::vulkan_model::VulkanModel` owns device
buffers and compact matrices independently of the model-file lifetime.
It accepts validated uniform Llama, Qwen2/Qwen3, Gemma and native decoder
metadata supported by the existing loader. Actual native F32
RMS/weighted head normalization, affine Q/K/V, adjacent or split-half
rotary, grouped query attention, stable SiLU/FP32 tanh GEGLU, residuals,
gated FFN and logits, with native per-layer/per-KV-head cache. Native
projection format supports F32, compact F16/BF16 and original Q4_0,
Q8_0, Q2_K–Q8_K byte blocks. Unsupported model/format, BF16 subnormals
and explicit Gemma half-GELU compatibility policy reject. No physical
GPU or arbitrary architecture support inferred.

Rotary coefficients and fixed index mappings are immutable uploaded
parameters; rotary application and all activation arithmetic are native.
F32 and GGML embedding lookups read a selected device row. F16/BF16
embedding uses explicit one-hot input and native compact multiplication,
so admission charges the full V×D dot work. Tied output shares exactly
the original model weight allocation. Native cache forks share immutable
buffer leases. Append and rewind create new device allocations and commit
only on success: a growing prefix is copied on device, not represented as
a fictitious paged/in-place cache. Synchronous native fence dependencies
protect all copies, output leases and temporary lifetimes. Strict bounds
for model, coefficient payload, KV, native allocation, output and dot work
are separate. Backend and explicit scalar guard readbacks are reported
separately from final logit readback.

New `aixr-vulkan::GpuGgmlMatrix` stores original little-endian packed
bytes; the shader uses precise ordered tiled F32 accumulation with
unaligned byte extraction and selected-row decode, without dense global
weights or Q8_K activation conversion. Actual native independent packed
fixtures exercise signed scales/endpoint codes, unaligned row/block
boundaries and batch tails. 83,200 independently generated exact row
values, 3,120 bit-identical ordered F32 and independently computed F64
dot values (max F64 error zero for these dyadic fixtures). The actual
pinned GGML C encoder/decoder produces a separate non-dyadic corpus:
18,432 bit-identical decoded row values, 72 exact ordered F32 products and
independent F64 check (max abs 4.133208221901e-5, bounded by absolute
product sum). Input/weight traffic, invalid wire, cached Q8_K sum rejection,
foreign context, finite guard and work bounds verified. Only one new
SPIR-V shader, no vendor shader code.

Five tiny licensed synthetic model fixtures (F32 and mixed binary16,
including both rotary layouts, tied/untied, biased Qwen2, Qwen3 per-head
norm and Gemma) produce 540 independent F64/native CPU comparison scalars,
max absolute 1.805144949352e-7. Whole prompt, step, fork, rewind and reset
produce bit-identical same-device values. Explicit budget failure creates
no committed KV state. Native dispatch examples 764 for six-token F32
Llama, 878 for mixed Qwen3. Cache payload 384/576 B respectively; prefix
logical copies 960/1,440 B. F32 token selection zero tensor uploads;
mixed one-hot input 216 B across six tokens. Only scalar validation
download until requested final logits. Allocator returns to zero after
owners release. Actual independent pinned llama.cpp CPU reference scripts PASS:
six standard F32 Llama/Qwen2/Qwen3 tied/untied full+step fixtures
(648 matched scalar comparisons, max abs 2.384185791016e-7);
six original compact K2–K8 device models against upstream logical decoded
F32 model weights (1,224 matched full+step comparisons, max abs
1.937150955200e-7). All six original packed models additionally match
the native same-file CPU path (612 unique scalar comparisons,
max abs 5.960464478e-8). Strict external tolerance predeclared 3e-6
absolute + relative. Five same-file upstream packed K2–K6 comparisons
(1,020 full+step scalars) have max abs 6.518959999084e-4 under separately
declared 5e-3 mixed activation tolerance; different Q8_K upstream
activation rounding is not bit-exact equivalence. Q8_K is not claimed as
an upstream packed model-weight format. Example Q2_K payload 131,880 B
vs 1,607,680 B dense matrix equivalent, Q4_K 226,080 vs 1,607,680;
zero token/weight tensor upload during packed decoding. Actual 604
native dispatches per six-token packed fixture. All native Vulkan logs
with synchronization validation contain no VUID or SYNC-HAZARD.
Physical hardware remains NOT_RUN.

### T12 — native graph reverse-mode and persistent AdamW

Opt-in `aixr-training-runtime::vulkan_training` validates explicit F32
rank-two shapes and graph topology, unique stable parameter names and
trainable reachability, exact limits and scalar loss. Actual native
forward/reverse includes add/sub/mul/div, transpose, matmul, bias, sum,
mean, neg/relu/exp/log/sqrt/tanh/sigmoid/silu. Log/sqrt require strictly
positive input for supported differentiable domain. Fan-out gradients
accumulate through native device buffers. Native reverse reuses forward
values, explicitly transposes contractions, and retains all immutable
leases until synchronous native completion. No intermediate activation
or full gradient downloads: actual scalar finite guards and reported loss
only. AdamW updates resident parameter and moment generations with
bias-correction scalars derived from metadata, no host tensor update and
no hidden CPU fallback. All candidates checked before one atomic commit.
Frozen parameters never receive moments or modifications. Explicit
checkpoints perform requested readback and verify plan, optimizer,
frozen-base identity, shape, state, bounded bytes and checksum before a
transactional candidate upload.

Native DAG objective/gradient independent finite difference checks: 9
scalars, max abs 2.111999005905e-6 across all supported primitive
derivative paths with branched accumulation. Actual low-rank native
training 24 updates, 996 independent F64 finite-difference, state,
objective and merged/active scalar checks, max abs 1.434986454801e-7.
MSE 0.0143266907 → 0.00009980; first/second moments resident, frozen
base and second adapter exact, 272-byte checkpoint, exact mid-run replay,
malformed and wrong frozen identity reject before upload. Nonfinite
native update leaves checkpoint unchanged. No physical GPU, convolution
or attention backward, GPU mixed-precision, asynchronous independent
backward graph or higher-order derivative claim.

### M19 — actual frozen decoder output-head adapter

Named low-rank registry A=[input,rank], B=[rank,output], alpha/r weighting
with explicit multiple adapter composition and trainable/frozen states.
Native graph merged weight is a true device contraction and addition.
The actual decoder exposes selected native final normalized hidden
features. `vulkan_adapter::HeadTrainer` binds the dense frozen output
projection to the real model identity, initializes an independent native
parameter registry (one explicitly read host snapshot for frozen
identity), trains active A/B on actual resident features and target,
exports versioned bounded `AXOLRA01` with exact base model fingerprint,
rank, alpha, shape, coefficients and SHA-256; no standard adapter file
compatibility claim. Native decode applies unmerged adapter to real head;
an explicitly requested native dense merge leaves original output and
tied embedding untouched, with distinct policy identity; detach restores
base logits bit-exactly. Compact base can use separate unmerged adapter,
merge into compact storage rejects rather than expanding covertly.
The model's exact original weights and hidden representations remain
unchanged. The actual decoder-token fixture 12 native updates:
MSE 0.006365740672 → 0.001996242208, 54 actual loaded/merged vs trained
logits, max abs 5.960464478e-8, 236-byte adapter wire, wrong base identity
and malformed/truncated wire rejection. Native helper also executes
export and checkpoint/restore. Layer-wise model-wide adapter targeting,
attention/FFN adaptation, upstream GGUF/PEFT adapter format and physical
hardware training are explicitly out of scope.

## Additional nonduplicate source-backed candidate gaps

These are proposed expanded acceptance rows, not retroactive changes
to frozen M18/T12/M19 criteria. The exact pinned wider comparator is
[vLLM 3a5cc38a7b0b9ef7c17dc670ca186c3c651c1373](https://github.com/vllm-project/vllm/tree/3a5cc38a7b0b9ef7c17dc670ca186c3c651c1373)
(Apache-2.0, actual LICENSE/source read).

| Candidate | Actual reference source | Distinct remaining acceptance | Intensity |
|---|---|---|---|
| Native accelerator graph capture/replay | llama.cpp `ggml/src/ggml-cuda/ggml-cuda.cu::ggml_cuda_graph_check_compability` (2507), `ggml_cuda_graph_update_required` (2544), `ggml_cuda_graph_evaluate_and_capture` (2697); vLLM `vllm/v1/worker/gpu/cudagraph_utils.py::capture` (485), `dispatch` (583), `run_fullgraph`; `gpu/model_runner.py::capture_model` (1259). | Reusable whole decoder command submission/capture with stable resource identities and explicit shape/submission recapture guards, not merely cached logical plan or synchronous per-op execution. Same native outputs, measured actual submissions/CPU scheduling, stale-resource rejection, graph memory cap and drain across eager/replay transition. | XL |
| Request-scoped multi-adapter runtime and standard file import | vLLM `vllm/v1/worker/lora_model_runner_mixin.py::load_lora_model` (25), `_set_active_loras` (42), `add_lora/remove_lora/pin_lora` (255+), token/prompt mapping and LRU manager; llama.cpp `src/llama-adapter.cpp::llama_adapter_lora_init_impl` (151). | Actual multiple module adapter target mapping and standard GGUF/PEFT schema validation, per-request/ragged mixed-rank native decode isolation, bounded lease-aware LRU pin/evict, adapter-keyed KV prefix, match each solo model and rejection of mismatched target/base. Beyond current single-head model attachment and training registry. | XL |
| Device optimizer mixed precision and state migration | Burn `crates/burn-optim/src/optim/precision/optimizer.rs::step` (29), `to_device` (54), separate auxiliary master storage and statistics. | Native accelerator half/BF16 activation/master/moment choices; loss-scale overflow replay without partial commit, explicit checked native/host-staged state migration with destination capabilities and fence ownership, exact subsequent optimizer parity and actual storage bytes. Beyond current F32 Vulkan and previously qualified CPU mixed training. | XL |

## Reproduction

```sh
cargo test --locked -p aixr-vulkan --test vulkan_ggml_packed -- --ignored --test-threads=1 --nocapture
cargo test --locked -p aixr-compact-decoder --features vulkan-adapter-training --test vulkan_model -- --ignored --test-threads=1 --nocapture
cargo test --locked -p aixr-training-runtime --features vulkan-training --test vulkan_training -- --include-ignored --test-threads=1 --nocapture
cargo clippy --locked -p aixr-vulkan -p aixr-compact-decoder -p aixr-training-runtime -p aixr-gguf-matmul --all-features --all-targets -- -D warnings
export LLAMA_SOURCE=/pinned/llama.cpp LLAMA_LIB_DIR=/actual/reference/build/bin
bash crates/aixr-vulkan/tests/reference/run_ggml_packed.sh
bash crates/aixr-compact-decoder/tests/reference/run_vulkan_model_reference.sh
```

Run with a selected actual Vulkan adapter and validation layers. Software
Vulkan uses `AIXR_TEST_REQUIRE_SOFTWARE=1`; physical qualification requires
a separately selected and verified adapter. These tests do not silently
fall back to CPU.
