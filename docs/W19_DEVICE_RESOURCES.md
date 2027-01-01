# Native resource classes, external memory, quiescent relocation and ISA (W19)

Baseline: `0be0825eabaac7ba0643b659b752cfea257c2274`. This package uses
native Vulkan driver objects, not simulated allocations, and native CPU
architecture intrinsics, not a wrapped tensor engine. Software Vulkan results
are not physical GPU qualification.

## Exact reference source inspection

No reference source was vendored or copied. These files were retrieved at the
pinned commits and inspected:

| Reference and license | Actual implementation inspected | Independent Aixr implementation |
|---|---|---|
| [VulkanMemoryAllocator](https://github.com/GPUOpen-LibrariesAndSDKs/VulkanMemoryAllocator/tree/1d8f600fd424278486eade7ed3e877c99f0846b1), MIT | `include/vk_mem_alloc.h` SHA256 `90ce12fc4a2466235a09ae02905dd0c13aee80c1bbf11b331ab61230c2ceb112`; `VmaBlockBufferImageGranularity::CheckConflictAndAlignUp` (7035), `AllocPages` (7063), `DefragmentPassBegin` (12032), `DefragmentPassEnd` (12076), `VmaAllocator_T::FindMemoryTypeIndex` (13900). | `aixr-vulkan/backend/resource_arena.rs`, `relocatable.rs`, `memory/ranked.rs`: conservative page separation, synchronous owner-atomic relocation and strict native type ranking. No general VMA equivalent or copied TLSF code. |
| [oneDNN](https://github.com/oneapi-src/oneDNN/tree/ff343c9b5ae692e7acae153328f74292cd8ecc4d), Apache-2.0 | `src/cpu/x64/cpu_isa_traits.hpp::mayiuse` (422), AVX512 core/VNNI/BF16/FP16/AMX clauses (446–489), SHA256 `fb65f17b14d93c341972c633640c961482aedaf6c108582583a812961f31d937`. oneDNN separates ISA masks, feature dependencies and AMX OS availability. | `aixr-cpu-opt/isa_portfolio.rs`: explicit AVX512F/FMA and NEON native F32/F64 kernels, runtime checks before vector dispatch, strict ascending K. AMX hardware bit does not imply OS activation; unsupported AMX/SVE return errors. No JIT or all ISA claim. |
| [NCCL](https://github.com/NVIDIA/nccl/tree/351f33fd087e0c4d0cfb99f1c61dc13da7996c28), Apache-2.0 with per-file BSD notices | `src/graph/topo.cc::ncclTopoGetSystem` (1994), `ncclTopoGetSystemFromXml` (1072), SHA256 `aa80a24f149281ed4210f6370c06b10a08e5dc35d643c47856dce899aa8a7f8c`; `src/graph/paths.cc::ncclTopoSetPaths` (52), `ncclTopoComputePaths` (734), SHA256 `ea872ed9dbe1b618647a13c60944c666d485f17c319cb202601643962ca64b59`. Native topology creates typed links and chooses path bandwidth/hops with constraints. | Existing `aixr-plan/topology.rs::Topology::routes/fastest_route` supports explicit analytical/measured links; no physical PCIe fabric/hardware collective measurement inferred. G11/G12/D17 remain open. |
| [wgpu](https://github.com/gfx-rs/wgpu/tree/832efa0afa144ebb51841cc1ab7daf226b8faf6d), MIT OR Apache-2.0 | `wgpu-hal/src/vulkan/device.rs::create_query_set` (3335), `create_pipeline_cache` (3315), `pipeline_cache_validation_key` (3329), `pipeline_cache_get_data` (3482), SHA256 `c2a6da966033ce5672c128e84b7373a4b147ec904a3570bc9e6e89a061af99c2`; `command.rs::write_timestamp` (606), SHA256 `7c6b9703c223e9542af4b23421459ae5f7d714a6875e6d3a0122b05a0402d008`. | `aixr-vulkan/backend/timestamp_native.rs`: recorded real queue-counter copy observation with exact resource/driver/queue identity, valid bits, timestamp period, modular wrap and host wait separately. Pipeline cache serialization still open. |
| [gpu-allocator](https://github.com/Traverse-Research/gpu-allocator/tree/fc22df05140b15ed6d764beabd12a1b807011bc5), MIT OR Apache-2.0 (workspace Cargo.toml) | `src/vulkan/mod.rs::rename_allocation` (902), `report_memory_leaks` (921), `generate_report` (947), `find_memorytype_index` (933), SHA256 `bdbdc472492800597b4c00f95ccc57fe4cd3ba6ce18d9a12021511ce6f11ccb6`. Reports named allocations and block ownership/capacity. | Existing exact context ledger and shared block aggregate telemetry do not expose comprehensive named allocation attribution: see new gap below. |

## D14 native mixed image/buffer granularity

`VulkanBackend::image_arena` creates two actual VkBuffer objects and a
2-D optimal-tiled VkImage (`R32_UINT` or `R32_SFLOAT`). It queries each
resource's Vulkan 1.1 dedicated requirement, size, alignment and
memory-type mask. Common DEVICE_LOCAL type is required. If the driver
requests preferred/required dedicated binding, or the common type is
absent, reject instead of silently allocating divergent storage.
Conservatively align each distinct neighboring resource class to both
native alignment and bufferImageGranularity (even on a device of
granularity 1). The single actual VkDeviceMemory reservation charges
only after all three binds succeed. Resource class/address limits, checked
arithmetic and deterministic cleanup on partial creation/binding errors
are explicit. A failed submit poisons that arena's layout state.

Repeated transfers use explicit host→buffer→optimal image→buffer→host
layout/access dependencies with one native fence per operation and no
image data interpreted on CPU. Actual llvmpipe image granularity = 64 B,
10 native image arenas, 30 real operations, **30,264 exact u32/F32 bit
patterns** including signed zero, infinities, subnormal and NaN payloads.
Example 63×65 image: each buffer 16,380 B requirements, image
17,408 B, source offset 0, image offset 16,384, destination offset
33,792, actual shared allocation 50,172 B. Driver ledger observed one
live device allocation, then zero. 4,096 independent randomized
granularity/alignment candidate plans plus overflow, shape and actual
low device-budget rejection. No general image shader/attachment or
external resource class claim. Native buffer-only shared allocator's
existing leases still never move.

## D16 bounded quiescent live relocation

`RelocatableStore` owns a private native shared-block session and bounded
monotonic handles; no public raw device address or buffer clone escapes.
Upload, compute, readback, remove and compact hold the same registry
mutex and native submitted work completes at fences. Foreign/stale
handles reject, handles survive a successful relocation. Compaction
preflights copy budget/metadata, retires old backing, stages replacement
VkBuffers with actual device copies ordered largest requirement first,
then atomically swaps all owners only after all fences complete. Old
retired blocks free at last lease. A temporary allocation denial can
retire old blocks, but cannot publish a partial relocation; old owner IDs
and values remain unchanged on a healthy context. Device-loss/unknown
completion is terminal and follows existing leak/retain-on-error safety.

Measured actual fixture: 24 × 1,024 B resident buffers across 6 physical
4,096 B software-driver memory blocks, retain one per old block, relocate
six live tensors. Native backing **24,576 → 8,192 B** with **6,144 B**
actual native copies, no upload/download during compact's locked
observation and no old retired block remaining. Independent exact
readback/add values 3,072 plus actual matmul/unary and raw IEEE bit copy;
two concurrent readers (20 synchronous operations) serialize safely
around compaction. An actual 8,192 B budget denies staging new copies,
retains both old values and epoch, then succeeds after removal. Empty,
stale, foreign and copy-work limit rejection exercised. This is explicit
quiescent owner relocation, not mutation of arbitrary public GpuBuffer or
in-flight shader addresses, not general asynchronous background compaction.

## D15 native external memory and physical-storage-buffer addresses

The Vulkan 1.1 instance uses only explicitly advertised KHR extension
names; actual bufferDeviceAddress feature query/enable, actual opaque-FD
external buffer properties query for exact storage+transfer usages.
Special address/export/import bindings are dedicated native allocations,
never admitted to ordinary device pool recycling. Linux opaque-FD
export/import only: exported ticket owns source resource and FD, driver
and device UUID are checked against a distinct logical destination. The
source has completed a native `VK_QUEUE_FAMILY_EXTERNAL` release fence,
the imported binding acquires queue ownership under an actual
destination fence. Only after successful native allocation does Vulkan
own the imported FD. Allocation size and type index must agree with
exporter. Source owner is released after import/acquire; imported native
memory remains live under its own lease, including native compute.
Logical per-context reservations are charged independently during
exchange (conservative concurrent charge, not unique physical bytes
across both contexts). Unsupported handles, empty export, same context,
UUID/driver mismatch, and foreign buffers reject. No arbitrary user
FD, external semaphore/foreign runtime DLPack or physical cross-GPU
zero-copy is claimed.

Actual selected llvmpipe advertised address support and opaque-FD
import/export for storage+transfer buffers. Six independent native F32
exports/imports (1, 63, 65, 513, 1,027, 4,097 elements), zero payload
host transfers during exchange, source released and destination
native ledger live, **11,532 exact scalar results** across imported
readback and independent native add. Same-context import rejection and
abandoned FD/ticket release return ledger to zero.

`upload_addressable` allocates with DEVICE_ADDRESS, checked nonzero
address and an owning lease. `prepare_address_xor/address_xor` use a
real SPIR-V 1.3 `SPV_KHR_physical_storage_buffer` compute shader:
input has **no descriptor**, read via validated owner-retained physical
storage buffer address in push constants, output one storage descriptor,
checked subranges and raw XOR masks. Its binding/dispatch lifetime
ends only after actual native fence. **14,526 exact output words** and
24 native dispatches across eight shapes, odd tails, subaddresses,
NaN/signed-zero/subnormal/infinity payloads and zero length, foreign
prepared kernel and invalid ranges rejected before traffic. Shader
SHA256 and Vulkan 1.1 verifier pass. D15 bounded native Linux external
handle and device-address acceptance; G22/DL07 wider foreign/exchange
ABI and physical accelerator separately remain open.

## D10/C07 partial, not marked complete

`ranked_memory_plan/upload_ranked` query actual VkBuffer requirements,
rank driver-compatible DEVICE_LOCAL types by preferred property flags,
advisory driver headroom or heap size, stable index. Explicit allowed
type/excluded heap masks, driver budget support required when requested,
max native attempts bounded. Actual out-of-device-memory tries the next
eligible type only; backend-wide ledger errors and other failures remain
terminal. Actual allocation uses selected type and retains driver
dedicated preference/requirement. 4,096 deterministic independently
enumerated ranking cases. Software adapter reported 1 type / 1 eligible,
flags 15, 64-byte alignment, neither dedicated flag. **257 native exact
computed values**, type/heap masks, budget and attempt rejection without
traffic. Cannot verify alternate native memory type under pressure here,
so D10 remains open. Driver-specific required/preferred D03 not observed;
noncoherent physical atom mapping D12 remains open.

New independent CPU `isa_gemm_f32/isa_gemm_f64` arithmetic has strict
scalar/AVX512F and opt-in fused AVX512FMA variants, four-row register
blocking sharing actual vector RHS in ascending K. Real CPUID and OS
AVX512 feature detection gate native x86_64; AArch64 NEON native code
keeps separate multiply/add rounding and explicit tails. AMX/SVE not
implemented, explicit errors even if hardware flag present. Limits
validate operand shapes, output byte charge and multiply-add count.
Actual host AVX512F/FMA available, AMX tile hardware false, NEON/SVE
not present. AArch64 GNU cross-target strict Clippy passes (compile only; no physical NEON test), with one prior architecture-specific unused-import lint corrected; Windows GNU cross-target strict Clippy passes for both crates. **74,250 independent bit-exact F32/F64 native output
values**, 677,280 actual vector-lane multiply-adds and exact scalar tails,
zero dimensions and boundary sizes. Contended host sample, direct 41×513×129
F32 median naive scalar 7,713.554 us vs register-blocked AVX512F 149.865 us
(21 alternating samples), p95 16,994.941 vs 441.695 us. Not an isolated
ISA width speedup, not compared with previous optimized AVX2 or upstream
oneDNN. C07 remains open broader ISA and actual AArch64/AMX/SVE execution.

## Distinct additional competitor gaps (not part of frozen W15 denominator)

| ID | Repo source / actual capability | Current scope | Priority / intensity | Acceptance |
|---|---|---|---|---|
| W19-MEM01 | wgpu `device.rs::create_query_set`, `command.rs::write_timestamp` above: native queue timestamp queries. | **Bounded native copy path implemented and measured.** Prior backend only had host submit/wait, not GPU clock. | P1 / M (3) | Actual query pool on selected family; valid counter bits and period, wrap-safe elapsed, explicit unsupported or ambiguous full-wrap rejection; owner fence, same payload/oracle, actual raw samples and host wait separate. Current software adapter actual 64 bits / 1 ns period, 15 observations across 5 sizes, **209,727 exact native copied words**, no physical throughput claim. Wider compute/per-op profiling remains follow-up, not inferred. |
| W19-MEM02 | gpu-allocator `rename_allocation/report_memory_leaks/generate_report` above; VMA `vmaSetAllocationName` (15960). | Missing per-allocation named attribution/offset/resource/generation inventory with owner links across dedicated/shared/staging pools. Aggregate ledger accurate. | P1 / L (8) | Actual native alloc and free/query snapshot; bounded names, generation identity, per-category/heap block sums reconcile to ledger; retired vs leaked vs outstanding completion explicit; 10k adversarial allocation/release/alias events and leak-report assertions. |
| W19-MEM03 | VMA `VmaBlockVector::CreateBlock` (11817), `VkMemoryPriorityAllocateInfoEXT` (11835). | Missing opt-in priority-aware driver allocation policy, distinct from byte budgets and spill. | P2 / L (8) | Query/enable advertised memory priority feature, validate priority [0,1], actual pNext/compatible pools, unsupported explicit; same native correctness and driver-specific proof, no eviction behavior claim from requested priority alone. |
| W19-MEM04 | VMA `vmaCreateVirtualBlock` (16703), `vmaVirtualAllocate` (16755), `vmaGetVirtualBlockStatistics` (16793). | **Completed bounded offset-only API** in [W19 virtual block](W19_VIRTUAL_BLOCK.md), 24,000 independent randomized occupancy/counter events, abstract capacity through u64::MAX and zero payload backing. | P1 / M (3) | Actual native Rust offset allocator API plus bounded metadata, alignment, fixed capacities, exact random occupancy, deterministic reuse/statistics, verify no backing or Vulkan memory charge; separate from GF09 native schedule. |
| W19-MEM05 | wgpu `create_pipeline_cache/pipeline_cache_validation_key/pipeline_cache_get_data` above. | Current Vulkan kernel pipeline cache is in-process map; no versioned persisted native driver binary cache. | P1 / L (8) | Actual serialized VkPipelineCache data, key physical/driver pipelineCacheUUID, shader and descriptor/feature signature, size cap/atomic persistence; verified fresh-session reopen, stale/corrupt reject, actual dispatch parity, cold/warm timings distinct. |

W19-MEM01 actual query pool sample device clock reports modular timestamps
around copy plus visibility barrier, not a calibrated host/GPU clock or
physical bandwidth. Source comparison is not an external runtime speed
measurement; no competitor source included in build or LOC count.

## Reproduction

    cargo test --locked -p aixr-cpu-opt -p aixr-vulkan
    cargo clippy --locked -p aixr-cpu-opt -p aixr-vulkan --all-targets -- -D warnings
    cargo test --locked -p aixr-cpu-opt --release --test isa_portfolio benchmark_same_input_native_avx512 -- --ignored --nocapture
    # Set actual selected ICD and AIXR_TEST_REQUIRE_SOFTWARE=1 if software.
    cargo test --locked -p aixr-vulkan --test vulkan_resources_relocation -- --ignored --test-threads=1 --nocapture
    cargo test --locked -p aixr-vulkan --test vulkan_native_external -- --ignored --test-threads=1 --nocapture
    (cd crates/aixr-vulkan/shaders && sha256sum -c SHA256SUMS && for code in spv/*.spv; do spirv-val --target-env vulkan1.1 "$code"; done)

Frozen accepted bounded IDs: **D14, D15, D16 = 48 points**. D03, D10,
D12, D17, C07, G11, G12, G22 and DL07 explicit remaining features.
