# W21 transactional managed ABI and native external stream qualification

Base: W20 `cc8bb6fc72c8fa7409595186a924d66cca1e2663`.

## Managed batch transaction and descriptor inspection

DLPack official version 1.4 header at
`6eca9e643fcf7e870b7a1c99ee7fb166c5c2c459/include/dlpack/dlpack.h`
(Apache-2.0, SHA-256 `61d04d0898d4eda1b7fca6a63d8076892c24d04d2dd44aca16452b13acef0ef2`).
The managed version prefix, deleter, explicit signed stride, device and
dtype contract are used directly. Batch operations are independently designed
native APIs rather than an upstream DLPack batch ABI.

- `aixr_dlpack_import_versioned_batch` validates count (1–256), array
  extents and alignment, array/prefix overlap, distinct producer tokens,
  then consumes every acquired token. First validate all supported
  versioned descriptors and check aggregate logical bytes (128 MiB) before
  payload copying. Copy native typed bytes, call original producers once,
  then publish every handle under a single registry lock after checking
  all quotas and generating all tokens. Errors after acquisition clear
  source slots but never publish a subset. Producer callbacks run outside
  registry locks.
- `aixr_dlpack_release_batch` validates all tokens for uniqueness, namespace
  and live ownership before mutation, removes the whole batch under the
  lock, then drops ownership outside the lock. A stale/foreign/duplicate
  token releases none.
- `aixr_dlpack_inspect_versioned_batch` is non-consuming, pointer-free
  output snapshots (up to rank 64) with checked signed strides, relative
  addressed extent, logical bytes, backed bytes and flags. Unknown major
  accesses only the stable prefix; all output records remain untouched
  if any metadata is invalid. No payload reads, no deleter, no handle.
  It is not arbitrary raw-pointer validation: caller must supply live
  disjoint descriptors, metadata, valid backing extent and synchronization.

Actual official C harness 1,024 five-producer batches: 128 complete and
896 rejected, 3,840 exact signed-stride I64 comparisons, 5,121 callbacks
(including duplicate pre-acquisition rejection follow-up). All failed
inspection output records unchanged, and no callbacks during inspection.
Separate actual C aggregate broadcast byte-cap and full-registry test: 4,095 retained handles, two-token overflow leaves no partial publication, final one-slot request succeeds and all handles release.
Actual mixed 17-dtype C batch: 32 transactions, 3,264 exact raw scalar payloads (15,168 exact bytes), 544 producer callbacks, native copied export and original ownership release.
Rust deterministic 8,192 independent recursive-coordinate cases:
7,665 accepted, 527 rejected, 38,330 exact native values, rank 0–4,
empty tensors and signed/zero strides. Separate truncated stable-prefix
unknown-major test proves no supported-version layout read.
Actual native Linux Rust ASan 72 tests, all native C harnesses ASan/UBSan
pass; LSan explicitly disabled (sandbox restriction). Strict Clippy
and Windows GNU cross-target lint checked; new W21 hosted Windows C
remains to be verified. Prior W20 actual hosted Windows C/PE and C
ASan had passed; do not infer Windows Rust ASan or LSan.

## Resident external transfer and bounded stream

Khronos Vulkan-Docs pin `dad857284bf63d027ac9d6a97e9a1689831bab0d`,
CC-BY-4.0, exact source:
- `chapters/copies.adoc` SHA-256
  `8dd88f9263b08d6689811b4d62310086baf0789f8be6150f7f8f759a484e1209`,
  `vkCmdCopyBuffer` at line 24.
- `chapters/synchronization.adoc` SHA-256
  `5adf29d69c42713cbe4eb34847c4ffeba3aed61e41cb0eb80f743fa1504d36ed`,
  queue-family ownership transfer, `VK_QUEUE_FAMILY_EXTERNAL`.
- `chapters/memory.adoc` SHA-256
  `c8d7a1d8e885ff79c0ca574434c94bd4e15a502ab31319c703ce8c94f667e795`,
  mapped cache management, `vkFlushMappedMemoryRanges` (4064),
  `vkInvalidateMappedMemoryRanges` (4142) and noncoherent atom isolation.

`export_resident_range` directly copies a checked resident buffer range
into a dedicated OPAQUE_FD allocation and releases queue-family ownership
in the same native submission. Destination imports same-adapter/driver
payload, real acquisition fence completes, original immutable input stays
valid. One resident native device copy is accurately counted; no host
payload readback/upload or claimed peer-to-peer link. `submit_external_resident`
owns the source/destination sessions and input leases until actual native
completion. Bounded 16 pending requests retain quota even after worker
completion until consumed/dropped. Logical cancellation suppresses result;
drop joins to drain resources, not native interruption.

`ResidentExternalStream` seals a directed list of explicit copy/binary/unary
operations over up to eight distinct native sessions. It validates all
earlier-node references, identical binary operand length and context,
native external pair compatibility, range and aggregate transfer budgets,
and computes exact logical liveness before traffic. It then issues actual
Vulkan operations, frees values after last use/native fence, publishes only
requested terminal buffers. One owned worker executes the entire stream;
caller need not wait after each handoff. No implicit transfer or CPU
fallback. Logical liveness is separate from physical allocation budgeting.
Cancellation suppresses output and drains ownership.

Actual Mesa llvmpipe LLVM 19.1.7 SoftwareCpu, device UUID
`6d65736132352e302e372d322b646500`: 3,253 exact scalars through actual
compute-origin resident source, independent three-context copied ranges,
16 bounded ownership/cancellation drains, native no-host-payload handoff.
Graph stream fixtures 24 actual nodes, 1,356 exact scalars, four cancellation
drains, preflight rejection with unchanged native traffic; liveness plan
exact against executed logical live bytes. No validation layer VUID or
synchronization hazard reported. Physical GPU, external semaphore/timeline
cross-runtime signaling, CUDA interoperability and physical P2P remain
unverified; DL07 is not closed.

## Forced mapped native type qualification

`mapped_qualification_requirements` reads actual VkMemoryRequirements2
and dedicated requirement flags, all host/device memory types and native
nonCoherentAtomSize with no VkDeviceMemory allocation.
`qualify_mapped_memory_type` binds two compatible transfer buffers into
one exact caller-selected host-visible memory type, with each buffer's
range isolated to actual allocation alignment and noncoherent atoms.
Driver-required/preferred dedicated binding is rejected rather than
ignored; strict noncoherent selection never substitutes coherent memory.
One map, actual write/flush (if noncoherent), native copy + host/device
barriers, actual fence, invalidation (if noncoherent), exact byte comparison;
physical backing reservation charged and released after native buffers.
Unknown completion retains the native backing.
Actual six sizes 4,68,260,1028,4096,65540 bytes on the software adapter,
70,996 exact payload bytes, no native noncoherent type and no observed
dedicated requirement. Therefore D03/D10/D12 physical/driver-specific
qualification remains open. Code supports explicit chosen device testing;
no real B580 or other user's physical device accessed.

Reproduce:
```sh
cargo test --locked -p aixr-vulkan --test resident_external --test mapped_qualification -- --ignored --test-threads=1 --nocapture
cargo run --locked -p aixr-vulkan --example mapped_memory_qualification -- --uuid <actual-device-uuid> --bytes 65540 --memory-type <actual-index> --require-noncoherent
```
The CLI is physical-only by default; explicit `--allow-software` is
required to select actual software adapters. It lists actual type
properties when `--memory-type` is omitted. Reproducible native gates
are not a physical performance claim.
