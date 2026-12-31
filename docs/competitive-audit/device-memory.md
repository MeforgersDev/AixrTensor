# Vulkan allocation and execution gap matrix: W14 baseline 1f0b81c0c6bb8b548da41a87a7d084a4efa3d612

Intensity rubric: S = localized API/validation or diagnostic; M = one bounded
backend subsystem/API plus native tests; L = cross-layer or native resource
ownership/lifetime redesign; XL = multi-backend/hardware/conformance program.
Priority P0 = correctness/admission blocker, P1 = execution/efficiency,
P2 = optional advanced coverage. Intensity is engineering scope, not a claimed
implementation percentage or LOC target. Scope is the native Vulkan allocator
and execution portion of the comparative audit. Source comparison is distinct
from actual runtime parity and software Vulkan from physical GPU qualification.

## Exact primary source inspection

- GGML [`f60c9ab38a8d62bbc237960727709361c9bbb0fe`](https://github.com/ggml-org/ggml/tree/f60c9ab38a8d62bbc237960727709361c9bbb0fe), MIT (`LICENSE`).
  `src/ggml-vulkan/ggml-vulkan-buffers.cpp`: `ggml_vk_find_memory_properties`
  (line 39) matches requirement type bits, flags and heap capacity;
  `ggml_vk_create_buffer` (line 53) tries eligible memory types/flags,
  optionally imports/maps host backing, allocates and binds at offset zero.
  `ggml_vk_create_buffer_device` (around line 215) distinguishes device-local
  vs host-visible/ReBAR/UMA policy. `ggml_vk_destroy_buffer` (line 263).
  `src/ggml-vulkan/ggml-vulkan.cpp::ggml_vk_synchronize` (18094 onward) submits
  transfer/compute and synchronizes actual fences or timeline semaphores;
  `ggml_vk_preallocate_buffers` (16593 onward) grows shared scratch resources
  under completion checks. The inspected native allocation helper is dedicated
  per VkBuffer, not evidence GGML uses VMA-style suballocated blocks.
- VulkanMemoryAllocator v3.3.0
  [`1d8f600fd424278486eade7ed3e877c99f0846b1`](https://github.com/GPUOpen-LibrariesAndSDKs/VulkanMemoryAllocator/tree/1d8f600fd424278486eade7ed3e877c99f0846b1), MIT (`LICENSE.txt`).
  Actual `include/vk_mem_alloc.h` SHA256
  `90ce12fc4a2466235a09ae02905dd0c13aee80c1bbf11b331ab61230c2ceb112`:
  `VmaBlockMetadata_TLSF::CreateAllocationRequest` (9189), `CheckBlock` (9743),
  `VmaBlockVector::AllocatePage` (11405), `Free` (11607), device block lists,
  `VmaAllocator_T::AllocateDedicatedMemory` (13636), `FindMemoryTypeIndex`
  (13900), `Map` (14613), `BindBufferMemory` (14656),
  `UpdateVulkanBudget` (14959), and `VmaDefragmentationContext_T::DefragmentPassBegin`
  (12032). Uses alignment/granularity/strategy, dedicated memory pNext chains,
  persistent mapping/refcount, driver budget, and relocations.
- wgpu [`832efa0afa144ebb51841cc1ab7daf226b8faf6d`](https://github.com/gfx-rs/wgpu/tree/832efa0afa144ebb51841cc1ab7daf226b8faf6d), MIT OR Apache-2.0
  (`LICENSE.MIT`, `LICENSE.APACHE`). Actual `wgpu-hal/src/vulkan/device.rs`
  SHA256 `c2a6da966033ce5672c128e84b7373a4b147ec904a3570bc9e6e89a061af99c2`:
  `get_memory_properties` (1534), `error_if_would_oom_on_resource_allocation`
  (1582), `create_buffer` (1669) derives GPU-only or mapping location,
  restricts requirements memory bits, allocates with gpu_allocator and
  binds `allocation.memory(), allocation.offset()` (1771).
  `destroy_buffer` (1795) destroys VkBuffer then returns owned allocation.
  This source uses gpu_allocator; no code copied into AixrTensor.

## Feature-by-feature acceptance

| ID | Gap | Priority / intensity | W14 actual state | W15 lane implementation / next measurable gate |
|---|---|---|---|---|
| D01 | Native compatible buffer memory types | P0/M | EXISTING strict DEVICE_LOCAL or staging host-visible; single type selected from memory bits | W15 shared block key includes exact type/category, checks chosen heap capacity and allocator-owned blocks. Keep deliberate strict memory placement. Existing incompatible-type selection tests and W15 exact native handle/type/range/physical ledger qualification; measured free VRAM not claimed. |
| D02 | Aligned physical shared-block suballocation | P0/L | MISSING: each VkBuffer distinct VkDeviceMemory; cache only whole allocation | W15 opt-in separate VkBuffer handles share exact VkDeviceMemory at aligned disjoint offsets; best-fit checked sorted free intervals, coalescing; actual handle equality, driver requirements, independent numerical dispatch and range reuse. |
| D03 | Dedicated allocation requirements | P0/M | PARTIAL: native per-buffer allocation but no VkMemoryDedicatedRequirements query | W15 core Vulkan1.1 requirements2 + required/preferred dedicated pNext and explicit oversized direct allocation; test oversized real binding, driver-specific required/preferred native cases not observed on software adapter. |
| D04 | Global physical accounting | P0/M | EXISTING per exact native VkDeviceMemory and count ledger, independent staging category | W15 charges block once, range size separately, rejects overbudget even if tiny requested range, active/idle/retired telemetry. No fake per-range physical allocation. |
| D05 | Lease lifetime and failure cleanup | P0/L | EXISTING synchronous Fence, unknown completion retains resources, Arc-based whole cache | W15 destroy each VkBuffer before returning sole range lease, block retained across clones/backend drop, purge retires live blocks, no reuse on terminal health. Device loss hardware qualification remains NOT_RUN. |
| D06 | Native pressure and idle reclamation | P1/M | PARTIAL whole device cache evicts on miss, staging independent manually purgeable | W15 same shared allocator evicts idle blocks with one retry, including dedicated oversized path. Cross staging/device pressure coordination remains separate gate. |
| D07 | Fragmentation telemetry and fit | P1/M | MISSING variable-size holes | W15 exact available/largest range/retired bytes and reusable intervals. 3,000 deterministic range events checked against independent byte occupancy. TLSF segregated list strategy, per-pool adaptive growth and throughput absent. |
| D08 | Persistent graph allocation policy | P1/M | EXISTING whole-cache/staging config per graph/session/runtime/pipeline | W15 native backend, persistent graph constructor/trace/CLI, Runtime per-context config and sync/async pipeline registration/trace/stats/purge verified. Existing C ABI v1 JSON registration/take carries actual native trace, without new exports. Direct C shared-pool purge/stats APIs remain open. |
| D09 | Driver budget / live free VRAM | P1/L | PARTIAL static heap capacity and application cap, exact current owned byte ledger | MISSING VK_EXT_memory_budget negotiation/refresh/heap usage. Gate: actual extension query, feature failure explicit, pressure threshold tests and distinguish driver estimates from owned block bytes. |
| D10 | Adaptive memory-type/heap fallback | P1/L | PARTIAL strict selected type only; no equivalent to GGML multi-type/flag retry | MISSING ranked compatible devices/heaps under explicit strict placement constraints. Gate: actual multiple eligible memory types and pressure route, no implicit host fallback. |
| D11 | Native asynchronous command/event DAG | P1/XL | PARTIAL actual native synchronous fences per submit; higher host dispatcher is asynchronous | MISSING native nonblocking command lifetimes, timeline/fence dependencies and in-flight cancellation/drain. Gate: two independent actual submissions, event-ordered readback, leases held until completion, native validation, no hidden host waits. |
| D12 | Persistent mapped host suballocation | P1/L | PARTIAL whole staging cache maps each lease, unmaps before native work; noncoherent whole allocation flush/invalidate | MISSING shared mapped blocks, per-range atom alignment, guarded map count and concurrent noncoherent ranges. Gate: actual memory type/atom property and byte-exact upload/download. W15 shared blocks intentionally never mapped, even on UMA. |
| D13 | Native grouped memory pools / allocation strategy | P1/L | PARTIAL whole-size cache, exact ledger | W15 user-limited fixed block size, category/type separation, no grouped TLSF/linear mode, adaptive block-size heuristics. Gate: randomized fragmentation and same-input allocation overhead measurements, no copied upstream allocator. |
| D14 | Buffer/image granularity | P2/L | UNSUPPORTED images (native tensor buffer storage only) | NOT added: shared buffer-only blocks avoid incompatible buffer/image granularity, acceleration structure and sparse requirements. Gate: separate resource types, granularity constraint and validated actual bindings if tensor backend needs them. |
| D15 | External/imported memory / device address | P2/XL | MISSING external handles and native BDA policy | NOT added. Gate: feature/handle-type capability negotiation, lifetime ownership and native interoperable compute with synchronization; no unsupported imported allocation. |
| D16 | Defragmentation / relocation | P2/XL | MISSING, immutable buffer references | NOT added. Requires descriptor and native operation quiescence, copy exact values, atomic owner update. W15 coalesces freed ranges; live ranges do not move. |
| D17 | Multi-GPU physical and transfer queue | P1/XL | PARTIAL independent native logical contexts, explicit host-staged transfer, no P2P | NOT added. Actual B580 and discrete GPU hardware tests separately authorized; explicit topology measured and no software or P2P speed claim. |

References above were read at exact commits. No VMA/wgpu/GGML allocator runtime
parity or relative throughput claim: the independent native implementation is
a bounded buffer-only subset, verified by actual VkBuffer bindings and
software-device computation. Source code, validation and physical-device
qualification remain separate.


## W15 accepted implementation evidence (software Vulkan, not physical GPU)

Final backend patch: 7 files, +1,413/-51. Scoped native regular 19/19,
new actual software Vulkan tests 8/8 (seven integration plus one internal
raw VkDeviceMemory binding proof), strict Clippy/fmt. In 24 native matmuls,
664 bit-exact independent scalar F64 oracle results, 96 distinct native
buffer slice allocations, two actual padded 4,096-byte VkDeviceMemory
blocks, 94 placements in already allocated blocks, zero new backing after
warm-up, all block ledger charges released on purge. Actual different-size
unary/copy/readback, concurrent same-context owners, independent foreign
context rejection, oversized native dedicated allocation with pressure
reclaim, budget/cap denial, idle zero-release option, clone and purge
retirement lifetime, native handle alignment/disjointness and category
separation verified. No VUID/validation/SYNC diagnostics under explicit
synchronization validation.

Persistent graph delta: actual all-feature regular 56/56; actual native
Vulkan graph session 10/10 including two new tests; strict config JSON
test rejects unknown field. Cold graph creates two native backing blocks
(8,192 bytes); six warm actual graph jobs zero new blocks, three resident
constants remain, retired constant-bearing block remains valid after
explicit purge, idle parameter block released, later graph allocates and
executes exact outputs on fresh blocks, clear releases retired backing.
Actual CLI two independent reference-verified graph jobs cold two/warm zero.

Runtime and pipeline delta: 57 all-feature regular tests, two focused
actual native Runtime and heterogeneous asynchronous pipeline tests,
strict all-feature scoped Clippy/fmt. Native C ABI v1 JSON configuration
and result copy execute same software Vulkan pipeline: cold two shared
backing allocations, warm zero, both graph output arrays exact, existing
native C wait/cancel/result ownership test remains green. Direct Rust
Runtime/pipeline stats/purge expose per-context shared allocation actual
ledger and graph trace; C consumers receive per-job trace through existing
JSON result API. Mutually exclusive whole-buffer vs shared-block mode
rejected before context creation, defaults remain whole-buffer unchanged.

Release / physical qualification are separate integration acceptance gates;
software tests never imply a speedup or a real Intel Arc measurement.

## Matched native allocation-policy comparison (actual software Vulkan)

An independent temporary Rust caller linked the same native backend and ran
the identical 24 matmuls (six rectangular shapes, four deterministic
rounds, small dyadic F32 samples, +0-initialized independent scalar F64
oracle), three native tensor buffers and one parameter buffer each. Every
mode produced 664 bit-exact outputs, all input readbacks unchanged, and
all actual native allocation reservations released on explicit purge.
No estimated counts, no measured GPU throughput, no change to source patch.

| Policy | Actual VkBuffer creations | Actual device VkDeviceMemory allocations | Peak simultaneous native device allocations | Peak reserved device bytes | Retained device bytes before purge |
|---|---:|---:|---:|---:|---:|
| Direct (cache disabled) | 96 | 96 | 4 | 572 | 0 |
| Whole VkBuffer cache (64KiB, max 64 buffers) | 17 | 17 | 17 | 1,616 | 1,616 |
| Shared blocks (4KiB, max 8 blocks) | 96 | 2 | 2 | 8,192 | 8,192 |
| Shared blocks (1KiB, max 8 blocks) | 96 | 2 | 2 | 2,048 | 2,048 |

Measured allocation count reduction (96 → 2) comes with fixed-block
backing overhead. For these deliberately tiny workloads direct allocation
has the smallest peak physical device byte charge and the whole-buffer
cache has lower retained backing than either shared-block policy. The
1KiB block setting reduces backing fourfold versus 4KiB on the same
test, without additional native memory allocations. This is not a memory
savings or timing claim across workloads. Native VkBuffer objects are still
created per shared range; the whole-buffer cache instead reuses them
(79 measured hits). Shared policies placed 94 ranges in existing backing.
Physical Intel Arc measurements and adaptive block-size policy remain open.

Full old/new scoped explicit native Vulkan regression: 83/83 actual
software tests, no validation diagnostics; default runtime/pipeline
57/57 regular, all-feature regular 57/57. Shared configuration strict
JSON field validation and previous native C ABI tests passed.
