# W15: competitive gap inventory and native implementation

Baseline W14 CI 4/4 passed. W15 reviews exact competitor source revisions
and identifies individually ranked engineering acceptance requirements.
See [COMPETITOR_GAPS.md](COMPETITOR_GAPS.md) and machine-readable
[catalog](competitive-audit/catalog.json). Each open row specifies a
concrete verification gate, and interrelated rows are explicitly not
treated as distinct additive development costs. This is not total
framework equivalence.

## Real native implementation slices

| Scope | Implemented function | Independent or native evidence |
|---|---|---|
| Device memory | Opt-in aligned shared VkDeviceMemory block suballocator: distinct VkBuffers, compatible memory type/category, native dedicated requirement query, bounded range reuse/pressure, physical backing ledger and last-lease ownership | Actual Mesa software Vulkan 24 matmuls / 664 exact F64-oracle elements; 96 VkBuffer slices, 2 shared physical allocations (8192 bytes), 94 existing-block placements and final purge zero. Dedicated oversized allocation/pressure, alignment, clone and retirement verified. |
| Persistent graph | Opt-in existing Vulkan graph session suballocation, serialized job deltas/snapshot/purge, strict config/CLI | Actual graph cold two native blocks, next six jobs no additional block; purge retired block with live constants without invalidating values. Exact native graph math and independent oracle. |
| Typed Vulkan | I32/U8/Bool native integer-only words, N-D broadcasting, arithmetic/compare/logical, explicit checked/wrap/saturating. U8 and Bool logical byte vs actual four-byte word backing disclosed. Strict optional typed graph native CLI | Actual software adapter exhaustive 65,536 U8 pairs across 27 arithmetic/policy/compare cases (1,767,936 candidates), independent I32 62,206 candidates; native 4-byte status and output readback, limits/unsupported I64 rejected before dispatch. No float conversion or silent CPU fallback. |
| Cross-subsystem | Typed resident native Vulkan words use the same actual opt-in shared-block allocator | Repeated I32 high-bit and Bool values exact, actual 66 existing-block placements; checked error + wrap, retired live alias readable after purge and zero backing after final release. |
| CPU prepared graph | Opt-in bounded persistent immutable RHS pack with native portable and strict AVX2 matmul, vector/batch-invariant flattening, exact cached weight identity in existing Runtime | Real native prepared CLI and Runtime tests, exact B-change invalidation, A refresh hits, cross-session isolation, budget failure; no default path change. |
| CPU register blocking | Four-row resident AVX2 microtile, ascending K per lane, single-row control | Actual identical-packed-storage, same-process F32/F64 31 alternating samples / 5 warmups, 206,854 independent native-order values exact. F32 257 shape median 3.499→2.438 ms; F64 median 5.293→3.733 ms under shared-host contention. Not a universal or external speedup claim. |
| Training | Native static graph weighted gradient accumulation from same parameter snapshot, scaled global norm clipping, SGD/AdamW, per-parameter state and transactional cancel/checkpoint | Independent FD max 1.1738166e-11; native 250-step training MSE 11→1.049482975e-12, 160-byte checkpoint at step100, 150 resumed steps bit-identical. Actual mixed F32/F64 and independent AdamW recurrence, no GPU training claim. |
| Formula compiler | Checked Formula SSA lowering into actual typed CPU graph and common reusable Runtime sessions, explicit hidden-domain observations and strict unsupported-op errors | 1,296 F32/F64/Bool results bit-identical, 96 independent graph FD partials max 6.859e-10, actual CLI and native async queue/cancel/timeout/cleanup. No early-abort promise for every invalid intermediate. |
| Model loading | Explicit standard Llama-family GGUF token-ID subset in native dense and compact paths; validate uniform MHA/GQA/full adjacent-pair RoPE, tied-output ownership and budgets | Four GQA/MHA × tied/untied fixtures, independent nontrivial F64 positional math, bit-identical dense full/incremental and compact append/rewind, mixed F16/BF16. Strict tokenizer/text and full-family constraints. |
| Measurement integration | Actual independent-conformance-gated CPU warm/fresh-input samples converted to measured planner kernel profile with exact shape/dtype, timestamp and fingerprint | Native 128×96×64 MatMul, 8,192 values passed, max abs 5.35383222e-6, 31 sample observations warm/fresh, measured-only scheduling and stale rejection verified. This cannot certify physical transfer links or hardware cold-cache behavior. |

Integrated verification and further bounded follow-on slices are recorded
below after the final gates.

## Scope still open

Native device event graphs, physical multi-GPU transfers and collectives,
typed GPU operator/storage coverage, fully unified graph compiler and
provider routing, general tokenizer/model family compatibility, actual
mixed-precision GPU training, CPU autotuning, sparse accelerator kernels
and zero-copy interop remain distinct work. Do not infer these from the
completed W15 slices. Physical B580 qualification remains NOT_RUN.

Persistent suballocation also integrates into registered Runtime and
synchronous/asynchronous pipeline. Per-context optional configuration
rejects simultaneous non-disabled whole-device cache, and native trace,
stats and purge expose real block/range use. Isolated all-feature
Runtime/pipeline regular 57/57 and two actual focused software-device
tests passed. The existing C ABI v1 JSON registration and result trace
exercised actual cold two blocks, warm zero, original graph values
and ownership; new C ABI symbols were not introduced for that path.

### Actual same-file external model comparison

A real pinned llama.cpp CPU library (revision
`7b4e98e2c4df963fdcaed2dacd6cbd200a3d1ed1`, MIT) was independently built,
and its native C caller consumed the same original generated standard
GQA Llama GGUF files as the AixrTensor dense/borrowed-compact decoder.
One thread, F32 activation/KV, FlashAttention disabled. Two fixtures,
tied and untied output, six explicit token IDs each. The 216 compared
external logits passed declared numerical bounds; max absolute difference
1.192092895508e-7; native dense vs compact exact in both fixtures.
The real same-file harness and recorded hashes/results are in
[comparison results](../comparisons/results/w15-llama-token-ids.txt).
This is a restricted token-ID/model geometry comparison, not arbitrary
pretrained model, tokenizer, throughput or GPU compatibility.

### Bounded ONNX import extension

Eight additional opset-13 names lower to actual existing native graph
operators: ReduceSum/Mean/Max/Min/LogSumExp, constant scalar Clip and binary
Max/Min. Fixed inputs/attributes follow opset-specific rules and unsupported
runtime axes, bounds, variadic inputs and undefined empty cases reject.
Actual official ORT 1.22.0 independently ran the exact authored same model,
graph optimizations disabled: 41 F32 values (max independent error
8.71615037923e-8) and 41 F64 values exact, plus independent native CLI
checks. [Detailed operator audit](competitive-audit/onnx.md).

### Ordered native typed reductions and lossless interchange

The same actual typed Vulkan graph backend additionally supports ordered
arbitrary-axis/keepdim I32/U8 Sum/Product/Min/Max and Bool All/Any.
Each output lane traverses increasing original row-major input coordinates;
checked and saturating arithmetic is not reassociated. Work bounds,
empty identities and extrema errors, scalar status and exact native
output are enforced before or during real dispatch. 576 numeric cases,
5,188 exact successful numeric values, 2,900 exact Bool values,
24 checked intermediate-overflow and 24 empty-extrema rejection cases
passed against independent expectations. Integrated typed+shared-memory
test also verifies exact I32 and Bool reduction values and survival of
retired allocation leases.

Native DLPack extends the previous explicit F32/F64 CPU copy contract to
I32/I64/U8/BOOL8 native storage, same-width exact copies, bounded stride
and offset validation, canonical BOOL8 0/1, copied flag and correct
producer-deleter lifetime. Four additive C readers preserve prior
float Rust entry points and ABI layouts. Actual C debug/release
harnesses used the pinned official header, including INT64 extrema
and ±9007199254740993, I32/U8/Bool and invalid-byte cleanup; independent
mutation of exported copy and deleter exactly once tested. GPU pointers,
zero-copy import/export and external runtime execution remain explicit
open gates. [DLPack audit](competitive-audit/dlpack.md).

### Matched allocation-policy tradeoff

Separate actual native software Vulkan comparison, identical 24 matmuls
and 664 exact independent F64-oracle output elements per mode:

| Native allocation policy | Actual VkDeviceMemory allocations | Peak reserved device bytes | Retained before purge bytes |
|---|---:|---:|---:|
| Direct | 96 | 572 | 0 |
| Whole buffer cache | 17 | 1,616 | 1,616 |
| Shared 4 KiB blocks | 2 | 8,192 | 8,192 |
| Shared 1 KiB blocks | 2 | 2,048 | 2,048 |

Whole-buffer cache observed 79 reuse hits; shared modes 94 existing-block
placements. All four modes returned backing to zero after purge. This
demonstrates the measured trade between native allocation count and
retained backing on a small fixture: a fixed-size arena may retain
**more** bytes than direct allocation. No universal memory saving or
hardware timing claim is made.

## Integrated qualification and inventory

Default workspace regular suite: 801 passed, no failures (one explicit
software-device-only test ignored in default mode). All-feature regular
suite: 836 passed. Explicit real software Vulkan suite: 143 passed
(93 backend, 23 graph, 7 typed graph, 10 Runtime, 10 pipeline).
Strict default and all-feature Clippy and rustfmt passed. All 20
embedded SPIR-V shader hashes and module validation passed.

Inventory: 123,180 raw workspace Rust/GLSL lines (78,652 non-test-file,
44,528 test-file), approximately 116,917 excluding blank/comment-prefix
lines, 2,940 additional workspace C/header lines, 49 workspace crates.
Optional external comparators, docs, embedded binaries and vendor
sources are excluded. W15 adds 12,913 raw workspace Rust/GLSL lines
(net) relative to W14. The engineering catalog's 150 entries and the
source size are not a claim of production-complete infrastructure.

Full integrated all-feature release build passed. Native C release
harnesses for ordinary/typed async Runtime (including actual ORT
RunAsync), typed graph (including actual ORT), text, CPU pipeline,
software Vulkan pipeline including shared native device blocks, and
DLPack 1.4 all passed. Native optional ORT reduction/Clip/Max/Min
same-model comparator also passed on the integrated checkout.
The explicit software Vulkan suites emitted no VUID, validation-error
or synchronization-hazard diagnostics. Physical device qualification
remains NOT_RUN.

The [allocator comparison source](../comparisons/allocator/README.md)
was also run against the final integrated checkout, with identical
664-value exact results, counts and backing sizes in all four modes;
standalone strict Clippy passed.

An integrated post-qualification repeat of the
[resident CPU microtile driver](../comparisons/results/w15-resident-microtile-integrated.txt)
with preallocated matching storage and 31 alternating samples measured
F32 192×192×192 median/p95 single-row 0.924/1.485 ms, four-row
0.450/1.475 ms; F32 257×251×259 2.403/4.256 → 1.511/3.220 ms;
F64 192 2.282/5.512 → 1.329/2.856 ms;
F64 257 5.124/7.254 → 2.283/5.103 ms. Actual independent
206,854 exact outputs, shared host, no external engine ranking.

The integrated [CPU profile observation](../comparisons/results/w15-profile-plan.txt)
measured warm median/p95 240,973/457,369 ns and fresh-input
268,996/582,748 ns; the measurement-only planner consumed exactly
457,369 ns as predicted kernel and makespan on that CPU-only fixture.
No hardware link calibration or CPU-cache flush claim.
