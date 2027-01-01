# W21 native request-scoped model adapters and mixed optimizer

## Pinned source paths and scope

No competing implementation is copied. Pinned source inspection:

- llama.cpp MIT `7b4e98e2c4df963fdcaed2dacd6cbd200a3d1ed1`,
  `src/llama-adapter.cpp::llama_adapter_lora_init_impl` (151–387),
  SHA256 `2e5e9fc477daaccd4364ba1fd7a7ab7478d4556275f77b835bea07477af9c129`.
  Actual same-file native C adapter reference executes the linked CPU engine.
- HuggingFace PEFT Apache-2.0 `ffbece50fa9bb146853a28e92e5cc4cb9f4a31af`,
  `src/peft/tuners/lora/layer.py` SHA256
  `a375c34851241608ae2d241810d312977aafa8649c47c66a48931fd8f82b4779`,
  scaling (292–294) and forward (1251), ordinary alpha/r and B@A.
  LICENSE SHA256 `c71d239df91726fc519c6eb72d318ec65820627232b2f796219e87dcf35d0ab4`.
- vLLM Apache-2.0 `3a5cc38a7b0b9ef7c17dc670ca186c3c651c1373`,
  `vllm/v1/worker/lora_model_runner_mixin.py` SHA256
  `68d22ea1b550b75a0b9066a11d998b297f0e7015dace7d160065d777cc9b32e6`,
  load/pin/activate/evict and request mapping.
- PyTorch BSD-style `fd5a8b5c9829f84e460b7f5f6568b4ff761d82e7`,
  `torch/amp/grad_scaler.py::scale,unscale_,step` (198,307,380),
  SHA256 `f6a5676f01ea17f088c85f5a21ee351a729ca3387ca58f970016c8774cee910c`.
  LICENSE SHA256 `fadc4a1ddc1a6ade976d01b4dee72cf1913aca6fbb322e306e4fdf3270be314d`.
- Burn MIT OR Apache-2.0 `1bd6e1cd3925b800242df176621f3a9fdd9ff825`,
  `crates/burn-optim/src/optim/precision/optimizer.rs::step,to_device`
  SHA256 `745182051055e6c718094645906cc747b4a2ca6fe0425b9359e1d866dd1ebbe0`.

Only llama.cpp is executed as an external runtime in these gates; the
other references describe engineering behavior and are not claimed parity.

## GPU-X01 bounded native request adapters

`ModelAdapter` admits standard GGUF adapter A/B wire tensors and PEFT
SafeTensors + strict bounded duplicate-key-free ordinary LoRA config.
Explicit caller-reviewed base identity is mandatory; arbitrary RSLora,
DoRA, modules_to_save, custom patterns, embedding/expert adapters, ranks
or projection names outside the supported model route reject. PEFT
split-half rotary Q/K output rows can be explicitly converted to adjacent
pair layout. All admitted projection shapes match the actual resident
base matrix before any allocation; native delta is B(Ax)*alpha/r
on all seven attention/feed-forward matrices per layer and output.
No model weight is modified and nothing is computed on CPU except shape,
format/identity checks and scalar coefficients.

`AdapterBank` is bounded LRU: immutable request leases pin entries,
unleased victims chosen in age order and cache changes published only
after successful candidate upload. The bank accounts logical native
payload and the Vulkan backend separately enforces live physical
allocation limits; peak temporary candidate coexistence is real.
Request sessions bind exact adapter identity and native context;
fork and explicit prefix reuse check same base/session+adapter before
any publication. Ragged mixed-rank batch validates all requests then
publishes only complete candidate sessions. The original entry point uses native per-request dispatch scheduling;
the grouped native extension is described below. Neither claims a single
fused kernel covering every heterogeneous adapter or full vLLM service equivalence.

## GPU-X02 bounded native mixed optimizer

`compact_cast.comp` actual native pack/unpack converts F32 buffers
into two F16/BF16 values per 32-bit word; odd high half zero.
F16 uses GLSL half packing; BF16 nearest-even integer word rounding;
unsupported BF16 subnormal results and nonfinite/overflow reject using
native unpack and scalar finite flags. Native immutable packed mirrors
are kept beside F32 optimizer masters. Optional activation rounding
uses actual native pack/unpack at intermediate graph operations,
F32 arithmetic and straight-through quantization adjoints; tape is
F32, not a claim of native FP16 hardware ALU or compact tape storage.
Optional AdamW moments use genuinely packed resident backing, expanded
temporarily to F32 for calculations then new moments packed on commit.
Default moments remain F32. The model's base parameter identity remains
immutable; trainable weight/moment candidates are all validated before
generation publication. Loss-scale is applied to reverse seed and
unscaled natively after finite checks; bounded numerical-overflow
retry halves scale without publishing failed state. Non-numerical
failure is not retried. Migration builds complete destination constants,
frozen/trainable masters, moments and compact mirrors, using true
same-context native copies or explicit distinct-context host staging;
no peer DMA claim. Max bytes apply to transfer's dense logical payload,
including moment expansion for compact moments. Migration and
checkpoint replacement only publish complete candidates. Mixed
checkpoint wraps existing exact master/moment checkpoint with policy,
loss scale and an independent integrity hash.

## Real native gates (software Vulkan; no physical GPU claim)

- Standard independent synthetic Llama base and three standard adapter
  files, rank 1/2/3, 15 projection modules each. Actual pinned llama.cpp
  native C loads each same base+adapter and computes full/step (324
  scalar logits), F64 merge oracle max abs 2.0275e-7. Native request
  isolation, rank3 PEFT full tensor import and equal digest, LRU
  hit+eviction/pinned rejection, wrong base/shape/context and
  cross-adapter prefix rejection, ragged atomicity. 270 direct actual same-file llama.cpp logits, max abs 2.3842e-7.
- F16/BF16 native compact casts: 130,564 bit-exact finite representable
  and rounded outputs, odd word sizes, overflow and preflight rejection,
  no tensor upload after source upload.
- F32 masters + F32 moments with F16/BF16 compact mirrors: 24 AdamW
  updates, 504 independent F64 comparisons max 4.856e-8. Explicit
  cross-context migration at step 6, 60 bytes of state / 120 staged
  bytes total, exact checkpoint and continued optimizer parity; less
  than 60-byte cap fails before publication, stale source inputs reject.
- Native F16/BF16 activation rounding and packed moments: 16 updates,
  160 independent F64 values max 7.2152e-8; actual moment payload 16 B
  vs 24 B F32. Exact mixed policy/checkpoint roundtrip and checksum
  rejection, switching to full precision preserves represented state.
- Actual scaled reverse overflow at 65536, five failed attempts with
  no partial commit before successful 2048 loss scale. Single published
  optimizer step, unchanged checkpoint and policy on exhausted retries.
- W19 legacy model and optimizer tests re-run; physical adapters,
  multi-device collective training, embedding/unsupported external
  adapter variants and fused service batching are separate.

Reproduction with shared pinned native llama.cpp and actual Vulkan ICD:

    bash crates/aixr-compact-decoder/tests/reference/run_lora_reference.sh
    cargo test --locked -p aixr-compact-decoder --features vulkan-adapter-training --test vulkan_model
    cargo test --locked -p aixr-compact-decoder --features vulkan-adapter-training --test vulkan_model -- --ignored --test-threads=1
    cargo test --locked -p aixr-training-runtime --features vulkan-training --test vulkan_training -- --ignored --test-threads=1
    cargo test --locked -p aixr-vulkan --test compact_cast -- --ignored --test-threads=1

GPU-X01 and GPU-X02 bounded software-native acceptance; no physical
device, arbitrary architecture or model training acceleration claim.

## W21 grouped request extension: native batched projection, not host loop

Additional pinned reference inspection, same vLLM Apache-2.0 commit
`3a5cc38a7b0b9ef7c17dc670ca186c3c651c1373`:
`vllm/lora/ops/triton_ops/lora_shrink_op.py::_lora_shrink_kernel`
(line 100) / `_lora_shrink` (218), SHA256
`da3059422eff5bcc8b2ae8f5a06c93b4203140c31bb8b1561f0a321b8b5bbdf2`;
`vllm/lora/ops/triton_ops/lora_expand_op.py::_lora_expand_kernel`
(24) / `_lora_expand` (136), SHA256
`f8f54a41587e463f1455832ed7f1301aae68513cd6638f98e0b39e19d7d50e5b`.
These use grouped token-index metadata and separate shrink/expand phases.
Aixr independently implements native resident matrix products and transfer
reordering; no Triton runtime dependency, copied kernel or vLLM execution
claim.

The optional `append_grouped_requests_device` and
`append_grouped_requests` APIs now admit same-resident-model ragged
requests, allowing distinct adapter identities/ranks and unadapted rows
in the same wave. Each token wave contains at most one next token from each
active causal request. Every layer performs **one native resident base
matrix product per projection per wave**. Native stack/split helpers pack
all row ranges in one Vulkan transfer command submission (and split
output rows in another); no host staging or tensor payload readback.
Dense and compact weights use native transposes and actual native
matmul, GGML packed matrix route accepts resident batched rows.
Distinct adapter groups apply two native matrix products per group,
repeat immutable scale vectors and restore request order by native
range packing/scattering. Norms, FFN activation/residual and projection
bias operations run on grouped rows. Attention and rotary cache update
retain exact individual request causal position, with distinct cache
leases; there is no cross-request attention or prefix substitution.

All token/model/work/shape/output caps are checked before native traffic.
The APIs retain forked candidate KV generations until genuine completion
of every request and final output readback (host wrapper), with explicit
cancellation boundaries during layer and adapter operations. Cancellation
after actual native work leaves the entire original batch unchanged;
retry exact. The prior legacy per-session scheduler is preserved. The
grouped API explicitly rejects the legacy mutable head-adapter mode and
foreign model instances rather than silently using the old scheduler.
Device report includes only actual native command and transfer deltas
(global context statistics, qualified in isolated tests), scalar
validation reads and optional explicit final logits, transfer counts
separate from shader dispatch.

Actual Mesa software Vulkan, eight interleaved ragged requests with
ranks 1/2/3 and two unadapted requests, variable prefix lengths, 15
new tokens in three waves for each storage route. All 270 logits from
dense and mixed F16/BF16 base were bit-identical to independent
per-request native execution, and independent F64 max abs 1.56443e-7.
Cancellation/invalid-request preflight and rerun verified. Exact observed
execution counters (same input; does not imply speedup):

| Metric | Dense solo | Dense grouped | Compact solo | Compact grouped |
|---|---:|---:|---:|---:|
| Base projection products | 225 | 45 | 225 | 45 |
| Adapter products | 360 | 240 | 360 | 240 |
| Native shader dispatches | 2,988 | 1,563 | 3,093 | 1,620 |
| Native submissions | 6,906 | 3,993 | 7,206 | 4,149 |
| Tensor upload bytes | 0 | 968 | 540 | 1,508 |
| Native device copy bytes | 2,880 | 51,800 | 2,400 | 51,320 |

The additional packing/materialization traffic and metadata are visible
tradeoffs, not hidden acceleration. Final-logit readback is explicitly
zero in the native device path; ordinary scalar finite/validation flags
are separate. Standalone stack/split: 1,045 raw bit-exact F32 words
including NaN payloads, signed zero, empty/tail dimensions; one native
stack transfer + one split transfer per nonempty round, no shader or
host traffic; bad cap, invalid shape and foreign context reject.

Additional reproduction:

    cargo test --locked -p aixr-vulkan --test native_stack_split -- --ignored --test-threads=1
    cargo test --locked -p aixr-compact-decoder --features vulkan-adapter-training --test vulkan_model grouped_native_mixed_rank_ragged_requests_vs_isolated -- --ignored --test-threads=1 --nocapture

No physical accelerator qualification or generalized performance claim.
