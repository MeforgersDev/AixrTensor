# Native typed integer kernels, sparse contractions and grouped allocation

All measured Vulkan results below used Mesa llvmpipe (LLVM 19.1.7, Mesa
25.0.7), SoftwareCpu, UUID 6d65736132352e302e372d322b646500, with Vulkan
validation and synchronization validation enabled. These bounded native
paths use no Python runtime, CPU compute fallback or external tensor engine.
**Physical Intel Arc B580 and other hardware execution/performance: NOT_RUN.**

## Source comparison and independent implementation

References were inspected at these immutable revisions, not copied or linked.

| Reference/license | Actual inspected source/function | AixrTensor native equivalent and distinction |
| --- | --- | --- |
| [Burn 1bd6e1c](https://github.com/tracel-ai/burn/tree/1bd6e1cd3925b800242df176621f3a9fdd9ff825), MIT/Apache-2.0 | crates/burn-cubecl/src/ops/bool_tensor.rs::bool_any/bool_all/bool_any_dim/bool_all_dim routes an explicit Boolean store to kernel::reduce::reduce_logical. | backend/typed_gpu/reduction.rs::ReductionPlan::select_algorithm and native shared-reduction shaders. No claim Burn implements the same overflow policy. |
| [CubeCL b0f5047](https://github.com/tracel-ai/cubecl/tree/b0f5047569e3841fc28489df5a66d91e36b36e37), MIT/Apache-2.0 | crates/cubecl-ir/src/type.rs::IntKind/UIntKind defines widths; crates/cubecl-spirv/src/ops/math.rs lowers IAdd, IMul, signed/unsigned div and feature-specific DP4A. | backend/typed_gpu/matmul.rs::accumulator_dtype/MatmulPlan::device_check, typed_words.comp (I32 extended product) and typed_tiled_matmul64.comp (native 64-bit product and ordered accumulation). No DP4A, WMMA/MFMA or matrix-core claim. |
| [PyTorch ba56102](https://github.com/pytorch/pytorch/tree/ba56102387ef21a3b04b357e5b183d48f0afefc7), BSD-3-Clause | aten/src/ATen/native/sparse/SparseCsrTensorMath.cpp::addmm_out_sparse_csr_native_cpu traverses CSR row bounds and columns; aten/src/ATen/native/sparse/cuda/SparseBlasImpl.cpp::block_sparse_mm/spmm dispatches BSR/CSR to cuSPARSE. | backend/sparse_gpu.rs::upload_sparse_matrix/sparse_matmul_buffers/prepare_sparse_sequence and sparse_matmul.comp directly visit validated CSR/BSR metadata, F32 or packed I8 data (one scale/block). No cuSPARSE or dense temporary. Native parity with independent scalar/dense oracle, not PyTorch runtime parity. |
| [VulkanMemoryAllocator 1d8f600](https://github.com/GPUOpen-LibrariesAndSDKs/VulkanMemoryAllocator/tree/1d8f600fd424278486eade7ed3e877c99f0846b1), MIT | include/vk_mem_alloc.h::VmaBlockMetadata_TLSF::FindFreeBlock/CreateAllocationRequest/Free/GetListIndex uses size classes/bitmaps and merges adjacent ranges; VmaBlockVector::CreateBlock allocates native backing. | suballocation/segregated.rs::SegregatedBook and suballocation.rs::Suballocator::allocate_preferred independently implement eight second-level bins, stable slot IDs and sorted address index, exact best-fit within smallest fitting class and metadata reserved before mutation. Not a constant-time TLSF guarantee or VMA benchmark. |

## Policy-aware typed integer reduction (TG07)

typed_reduce_axes_with_preference allows explicitly ordered, auto or
require-parallel modes and reports the selected algorithm. Auto uses a
64-invocation workgroup tree at 128+ terms/lane if the adapter and policy
permit. Contiguous selected trailing axes use direct loads; other selections
walk arbitrary axes. Each workgroup owns one output lane; packed subword
outputs preserve padding via native atomic merges. The shaderInt64 path is
a separate native module.

Reassociation admission is mathematical, not heuristic:

- Wrapping addition and multiplication are associative modulo 2^w; signed
  interpretation does not affect bit equality.
- Integer min/max and canonical Boolean all/any are associative and cannot
  overflow. Empty extrema lanes remain invalid rather than returning extrema
  sentinels.
- Unsigned saturating addition/multiplication commute with regrouping in the
  nonnegative bounded domain. Clamping to UMAX before subsequent positive
  factors gives the same cap, including reset by multiplication with zero.
  Signed saturation is not generally associative.
- Checked sum/product cannot hide an earlier intermediate overflow despite
  later cancellation/zero factors. Checked arithmetic and signed saturation
  remain ordered; requiring a tree fails before device work.

Independent row-major widened arithmetic tested all eight integer widths,
Bool, arbitrary rank-3 axes/keepdim, empty and odd shapes and all policies:
**2,188 exact scalar results and 96 checked-overflow rejects.** Additional
adversarial cancellation and zero-factor tests distinguish ordered behavior,
and limit admission rejects before traffic.

The same validated planner supplies ordinary strict typed graph execution
and native signed-fence DAGs. The long common Runtime I64 graph produces
**126 exact outputs on each route**, four actual shader dispatches,
four validation readback bytes, zero CPU compute workers and no fallback;
native-fence issues without waiting. Prior native signed tests retain 250
exact matmul/reduction and 3,192 fork/join outputs.

## Explicit-width tiled integer contraction (TG08)

typed_matmul_with_accumulator chooses the existing SameWidth contract or
explicit WidenTo64: I8/I16/I32→I64, U8/U16/U32→U64. No implicit promotion
or unsupported I64→I128 target. Both <=32-bit signed and unsigned products
fit corresponding 64-bit target exactly. Subsequent sums follow the
selected checked/saturating/wrapping target semantics. Same-width arithmetic
retains per-product then per-add policy application. Vector/dot, matrix and
rank-N batch broadcasting use checked right-aligned batch offsets.

The shared 8x8 tile covers I64/U64 and widened inputs with strict original K
order and exact edge terms. The scalar lane path can be selected explicitly
for comparison. Missing shaderInt64 capability results in an explicit error.
Independent i128/u128 oracle validates **87,914 exact scalars and 20 complete
checked-overflow rejects**, broadcast odd 9x13x11 shapes (2x3 batches),
dtype extrema, narrow/widened outputs and vector dots.

Same-resident-input software timings: 9 warmed alternating reduction pairs,
7 warmed alternating matrix pairs, host submission-to-return including
native parameters but excluding explicit output download:

| Run | I32 shape [16,8192] ordered / tree | I64 M,K,N=64,65,67 scalar / tile |
|---|---:|---:|
| First general tree | 17.617 / 20.515 ms | 2.469 / 2.126 ms |
| Concurrent-software replay | 9.115 / 9.282 ms | 8.986 / 27.208 ms |
| Contiguous reduction specialization | 3.434 / 2.521 ms | 2.271 / 2.951 ms |

Native numerical parity is exact in each run. Timing varies with system
load and algorithm. These are actual software Vulkan timings, not GPU
timestamps or universal hardware acceleration claims. Auto uses a
capability/shape heuristic, not a hardware-tuned optimal-kernel guarantee.

## Native sparse and quantized sparse contraction (G17)

GpuSparseMatrix retains canonical sorted duplicate-free block metadata,
F32 values or four signed I8 codes per aligned word plus one F32 scale/block.
CSR is BSR at 1x1; rectangular divisible blocks support larger sparse
contracts. No hidden dense weight allocation, no unsupported format
guess, silent padding or host fallback. Metadata/shape/payload/finite-scale
checks preflight upload. Native sparse matmul reads only stored blocks in
ascending column order and uses separate floating multiply and add. Native
finite scans transfer only scalar flags; invalid input/accumulation fails.
Tests exercise zero shapes/blocks, foreign contexts, malformed metadata,
invalid scales and work bounds. Arbitrary-edge BSR, COO, CSC and GPU sparse
gradients are not implemented by this API.

Independent dense F64 oracle and actual native dense Vulkan matmul match
**9,992 exact sparse output scalars**, two runs of each route on three
dyadic fixtures. Actual native peak includes both device and staging
charges:

| Matrix shape; blocks; RHS columns | F32 sparse logical / native peak | I8 sparse logical / native peak | Matching dense native peak |
|---|---:|---:|---:|
| 128x192; 1x1; 7 | 12,812 / 25,360 B | 14,352 / 26,896 B | 196,608 B |
| 128x192; 4x8; 9 | 6,468 / 22,600 B | 2,052 / 18,180 B | 196,608 B |
| 90x126; 3x7; 5 | 3,116 / 9,240 B | 1,112 / 7,232 B | 90,720 B |

Per-block scale overhead makes quantized 1x1 storage larger than F32 sparse
storage; it is not smaller for every pattern.

A prepared resident CSR→I8 BSR→F32 BSR sequence independently checks
**576 output elements** across four nontrivial executions, 1,512 stored
scalar products/run, 1,164 B logical resident payload and 936 activation
elements peak admission. All layer shape/work limits are checked before
dispatch. Each run has 9 native dispatches, 24 scalar-validation download
bytes, zero weight reupload and no intermediate tensor download.
Intermediate native buffers drop after the consumer's synchronous fence
and before the next layer. This is a distinct native backend API, not a
claim that arbitrary serialized graph formats or physical accelerators
support all sparse ops.

## Native two-level best fit, adaptive pools and direct C telemetry (D07/D13/D08)

VulkanBackend::open_with_suballocation_policy is opt-in; original fixed
sorted best-fit and serialized Runtime/pipeline registration remain
compatible. A two-level segregated range index partitions by highest size
bit and eight secondary classes, using occupancy bitsets to skip empty
classes. Stable slot IDs and intrusive class lists plus a sorted address
index preserve coalescing, alignment and exact same best-fit/offset tie
breaks within the first fitting class. Release needs no new metadata
allocation because capacity is reserved before each admission. Active
ranges remain held by native resource owners and outstanding fences.
range_candidates_examined counts actual candidate visits including reclaimed
blocks. Same-class scanning/address-index movement remain possible, so this
is not a constant-time TLSF bound.

Independent model validation: 7,500 seeded byte-occupancy events across
127, 513 and 8,192 byte capacities, exact original best-fit offset parity,
all class boundaries through u64::MAX, no metadata growth releasing 2,048
allocations. In a fragmented 1,000-request same-fit pattern original
1,025,000 candidate visits vs indexed 1,000; measured metadata 116.651 ms
vs 1.666 ms (not driver allocation time).

Adaptive policy starts each compatible memory-type/category group at its
minimum fitting power-of-two size and grows geometrically bounded by the
configured maximum. A native budget denial retries the minimum fitting
block before idle eviction. No alternate type or CPU fallback.
Ledger charges real backing and separates staging/parameter/tensor groups.
Oversized requests follow existing explicit dedicated allocation. Native
SuballocationUsage reports actual smallest/largest backing and adaptive
retry count.

Actual software Vulkan validation:
- Small same-input workload: 5,568 exact outputs in each of three modes.
  Fixed sorted/indexed both 32,768 B peak shared backing; adaptive indexed
  8,192 B (actual group block sizes 512..4,096 B). Fixed sorted / fixed
  indexed / adaptive candidate counts 2,300 / 289 / 404; warmed host
  medians 46.283 / 259.923 / 257.437 ms in this concurrent software run.
  No uniform speedup claim.
- Seeded 300-event actual allocate/release/readback workload: 12,961
  independent exact values per mode. Fixed sorted/indexed peak 16,384 B;
  adaptive **24,064 B** (fragmentation tradeoff, not universal savings).
  Candidate checks 3,445 / 350 / 250. Same-input host upload medians
  5.923 / 0.654 / 1.171 ms.
- Under a 1,024 B device cap the adaptive group allocates 512 B, rejects
  preferred 1,024 B second block and admits 512 B minimum. Both contents
  remain exact; extra allocation fails, purge retires two live blocks,
  contents remain readable and final release returns native bytes to zero.
  Actual oversized dedicated 2,052 B logical upload roundtrips exactly and
  increases oversized-request evidence. Driver-required/preferred native
  dedicated allocation cases not observed on this adapter.
- Direct C exports aixr_pipeline_suballocation_stats and
  aixr_pipeline_purge_suballocation are additive ABI-v1 (40-byte fixed
  purge struct, checked offsets). Existing Linux C harness compiles with
  strict C11 warnings. Cold two shared blocks, warm zero new blocks;
  explicit C purge removes 4,096 B and retires 4,096 B; repeated purge
  removes zero. Actual post-purge graph outputs remain exact with
  constants retained by the retired block. Stats report registered native
  device/context identity; CPU and whole-buffer contexts expose no
  shared mode. Null/stale/short-buffer/unknown-device guards tested.

D12 remains a separate physical noncoherent-memory gate. Existing mapped
shared staging atom-isolates host ranges and tests persistent map/use and
concurrent leases, but the software adapter exposes coherent mapped memory.
D10 (multiple real memory types), D14 (images), D15 (external handles),
D16 (relocation), D17 (physical multi-GPU) also remain open.

## Reproduction

Use an actual Vulkan loader and selected adapter. Set the corresponding
software requirement flag when testing llvmpipe; do not interpret software
success as physical qualification.

    cargo fmt --all -- --check
    cargo clippy --locked -p aixr-vulkan -p aixr-runtime -p aixr-pipeline-capi --all-features --all-targets -- -D warnings
    cargo test --locked -p aixr-vulkan
    cargo test --locked -p aixr-vulkan --test vulkan_parallel_integer -- --ignored --test-threads=1 --nocapture
    cargo test --locked -p aixr-vulkan --test vulkan_sparse_native -- --ignored --test-threads=1 --nocapture
    cargo test --locked -p aixr-vulkan --test vulkan_adaptive_suballocation -- --ignored --test-threads=1 --nocapture
    cargo test --locked -p aixr-runtime --features vulkan --test w18_typed_parallel_runtime -- --ignored --test-threads=1 --nocapture
    cargo test --locked -p aixr-vulkan -- --ignored --test-threads=1 --nocapture
    bash crates/aixr-pipeline-capi/tests/run_c_harness.sh debug cpu
    # Set AIXR_PIPELINE_TEST_UUID to verified actual adapter UUID.
    bash crates/aixr-pipeline-capi/tests/run_c_harness.sh debug vulkan
    (cd crates/aixr-vulkan/shaders && sha256sum -c SHA256SUMS && for code in spv/*.spv; do spirv-val --target-env vulkan1.1 "$code"; done)

The six bounded acceptance scopes addressed are TG07, TG08, G17, D07, D13
and D08. Physical/core cross-backend qualification and other omitted dtype,
graph and device interoperability features remain independent work.
