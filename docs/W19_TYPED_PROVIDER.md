# W19 common owned layouts and typed execution providers

## Native ownership and address contract (G01)

`aixr-pipeline-runtime::owned_layout::{Scalar, LayoutSpec, CheckedLayout,
OwnedTensor}` unifies explicit immutable host and actual Vulkan backing
leases. Eleven scalar storage formats match native Vulkan representations:
I8/I16/I32/I64, U8/U16/U32/U64, F32/F64 and canonical Bool. The six existing
typed graph arithmetic formats retain their own exact wire contract.
Every view owns the lease, preserves native UUID/session/driver and
records shape, per-axis block/strides, offset, actual logical/physical
size, reachable byte span and actual native allocation/range size.

A logical coordinate `c` contributes `c*stride` or
`floor(c/block)*outer_stride+(c%block)*inner_stride`. Checked i128
arithmetic bounds independent extrema of every complete block rectangle and
the partial last block, including negative/zero strides. This prevents
a nonmonotonic tail from hiding a prior full block's maximum address.
Overlapping descriptors are immutable; Bool backing is canonical, no
raw device pointer or writable alias is exposed. Empty logical tensors
perform no value accesses and may have one-past backing offsets.

Host materialization copies exact scalar bytes, with native dense alias
fast path. Vulkan materialization uses existing actual affine/one-axis
block native shader when admitted, and otherwise constructs only signed
address **metadata** using the validated common descriptor, uploads
I64 indices and executes actual native axis gather. No CPU tensor-value
computation/download is used for native remapping; scalar validation
readback is separately counted. Native gather requires advertised
shaderInt64; unsupported contexts fail explicitly. Multiple blocked axes,
signed stride and padding are checked before actual native calls.
`GpuTypedTensor::shares_storage` compares the real immutable allocation
lease with Arc identity, not address/shape guesses. Explicit host
upload/download, materialization, and typed binary conversion are separate.

## Provider compilation and resident execution (G05, bounded TG12)

`aixr-pipeline-runtime::typed_provider::Session` is an independent
typed-provider entry point. It accepts the exact same six-dtype graph
IR as the native typed CPU executor. Full graph validation precedes
placement, including all checked/domain/index operations even if their
results are dead. Static single-node capability validation against the
**registered actual** Vulkan context produces a registry record with
dtype, shape, effect class, provider and exact rejection reason.
Strict Vulkan rejects unsupported operators before value traffic;
mixed mode must be selected explicitly to permit CPU placement of
statically unsupported operators. Device/context health is checked
before/after capability rejection; runtime errors never fall back.

Consecutive same-provider nodes in validated topological order are grouped
into multi-op regions, limited by independent graph/region/resident
admission. An admission-limited group is split without changing
provider. Only values with actual cross-region or publication consumers
are retained; a dead sink still executes. Native region API
`aixr-typed-graph::resident::execute_validated_region` consumes immutable
real GPU tensors with exact shape/dtype/context validation, runs existing
native SPIR-V kernels directly, releases values at their last consumer,
and returns native resident values without automatic host readback.
CPU uses the actual exact binary graph executor. Heterogeneous boundaries
explicitly materialize and transfer; same native context retains the
native lease across boundaries. Trace has actual native dispatches,
uploads, downloads and scalar validation bytes, completed region
records and a failed-region record on runtime failure; no partial
outputs, no runtime retry. CPU cancellation is between regions;
native synchronous cancellation checkpoints are between dispatches.

The common bounded LRU specializes the serialized original graph including
constant payloads, precision/dtype, actual input layouts and storage
descriptor, limits, policy, actual adapter UUID/driver/session/capabilities
(including native I64 and descriptor/workgroup limits).
Compiled artifacts are in-memory immutable validated region plans.
Logical serialized charge is capped before retaining each region;
pinned plans cannot be evicted and a failed insertion leaves existing
entries intact. Data values are never cached in the executable.
Kernel pipelines remain the precompiled native SPIR-V/backend kernels;
this is not runtime SPIR-V generation, WGSL/CUDA/Metal, generalized
typed GPU arithmetic, or a physical-device performance qualification.
The existing strict typed Vulkan operator dialect is unchanged: floating
arithmetic not yet admitted there routes to CPU only under explicit
mixed policy. Full GF14 and cross-provider physical qualification
remain open.

`aixr-provider GRAPH.json INPUT.axtbin OUTPUT.axtbin --provider cpu|vulkan|mixed
--adapter N --layouts LAYOUTS.json` is the actual binary CLI. Layouts
are optional; AXTBIN01 provides canonical backing data, layout JSON
can declare a view with a different logical shape. Physical GPU is
required by default for native CLI selection; software testing requires
explicit `--allow-software-vulkan`. Input length is bounded, output uses
exclusive create and does not clobber existing files. Exact binary
representations avoid JSON NaN payload loss.

## Source comparisons and new gaps

Read actual source at pinned upstream commits; no upstream code copied.

- oneDNN, `ff343c9b5ae692e7acae153328f74292cd8ecc4d`, Apache-2.0
  (`LICENSE` read). `src/common/memory_desc_wrapper.hpp`
  `nelems` (209), `size` (348), `is_dense` (496), `off_v` (620),
  `additional_buffer_size` (255): padded dimensions, per-axis strides,
  nested inner blocks and separately sized ancillary compensation buffers.
  Aixr's own checked descriptor covers immutable exact signed/blocked
  logical address span, native lease ownership and materialization.
  Repeated inner blocks on the same axis and quantized ancillary sections
  remain separate engineering work.
- ONNX Runtime 1.22.0, `f217402897f40ebba457e2421bc0a4702771968e`,
  MIT (`LICENSE` read). `onnxruntime/core/framework/graph_partitioner.cc`
  `get_capabilities` (155), `GetCapabilityForEP` (~166),
  `GraphPartitioner::Partition` (1162), provider `Compile` (573):
  preference-ordered provider capabilities, layout transform then
  second capability pass, fused subgraphs and resource accounting.
  Aixr independently computes exact statically admitted typed regions;
  it has no global provider-preferred layout graph rewrite or
  dynamically registered external execution provider factory. Actual
  `include/onnxruntime/core/session/onnxruntime_c_api.h`
  `RegisterExecutionProviderLibrary` (5070), `GetEpApi` (5253),
  and required `CreateEpFactories`/`ReleaseEpFactory` exports (5059)
  were inspected. W19 does not expose an arbitrary dynamic loader.
- CubeCL, `b0f5047569e3841fc28489df5a66d91e36b36e37`,
  MIT OR Apache-2.0 (both licenses read).
  `crates/cubecl-runtime/src/runtime.rs::Runtime` (15),
  `client` (23), `release`, `can_read_tensor`, `target_properties`,
  and `utilization`/`temperature`/`power` (actual driver availability
  rather than assumed device monitoring). Aixr has an independent actual
  native context keyed typed graph cache, explicit readability/materialization,
  no general compiled-kernel DSL/backends or real telemetry/release API.
- TVM, `51f2ced92f55aff18992ccfbe8c76834e5c4aa4c`, Apache-2.0
  (`LICENSE` read). `src/runtime/vm/executable.cc`
  `VMExecutable::LoadFromBytes` (209), `LoadGlobalSection` (319),
  `LoadConstantSection` (344), `LoadCodeSection` (402) and
  `VMLoadExecutable` (431); `src/relax/backend/vm/codegen_vm.cc::CodeGenVM`
  `VisitExpr_` If (186) emits branch/goto with patched offsets.
  Aixr's cache is validated native in-memory graph plans, **not** a
  portable serializable executable/VM. New executable-artifact gap
  is distinct from graph binary interchange and in-memory plan cache.

The adjacent [new gaps](W19_PROVIDER_NEW_GAPS.json) records five additional
source-backed nonduplicate requirements with entry-specific acceptance
criteria and relative effort. The W15 frozen denominator is not modified.

## Actual reproducible qualification

- 8,192 independent generated signed/blocked address grids: **5,382**
  accepted, **2,810** rejected by exact address oracle, **38,151** exact
  logical addresses and interval endpoints. Tail/overflow/rank/bounds,
  singleton and empty views covered.
- All eleven host and native storage dtypes: **748** exact host and
  **748** exact actual software Vulkan remap scalars across nine layouts
  each, positive/negative/zero stride, independent multi-axis blocking,
  singleton/empty, scalar, exact byte spans, alias lifetime and explicit
  materialization. No native tensor-value download during native remap,
  only optional checked status word; foreign Vulkan context rejected
  before dispatch. Native adapter labelled SoftwareCpu.
- CPU cache: 8 concurrent clients, one graph/layout compilation and
  eight hits; changed external layout compiles separately, stale plan
  rejects, pinned eviction pressure leaves both entries retained,
  later idle eviction succeeds. Native CPU graph outputs independently
  exact. CPU CLI verifies noncontiguous backing, exact binary output
  and no-clobber behavior.
- Actual native heterogeneous provider: 32 mixed native runs, **608**
  exact results vs independent arithmetic and actual native CPU graph,
  consecutive 3 Vulkan / 1 CPU / 2 Vulkan nodes (reverse-declared source
  DAG), explicit transfer and checked-overflow rejection with actual
  native validation. Strict unsupported graph rejected before native
  upload/dispatch; actual native pre-resident noncontiguous input
  specialization differs from host input and materializes without
  tensor-value readback.
- Across six typed graph schema dtypes, forced three same-native regions
  permute/reshape/broadcast preserve **144 exact payload scalars**,
  including IEEE signed zero and NaN payloads. Native reshape has zero
  dispatches; exactly two transfers (original feed and final publication),
  no intermediary native/host transfer.
- Actual official ORT 1.22.0 independent C executable (links only ORT):
  same original ModelProto, same logical input values; 12 mixed native
  runs / **228 exact scalar outputs**. ORT optimizer disabled for
  operator-boundary comparison; no external native Vulkan performance
  claim.

```sh
cargo test --locked -p aixr-pipeline-runtime
cargo test --locked -p aixr-pipeline-runtime --all-features
cargo clippy --locked -p aixr-pipeline-runtime -p aixr-typed-graph -p aixr-vulkan --all-targets --all-features -- -D warnings
# Set actual software Vulkan loader and validation env.
cargo test --locked -p aixr-pipeline-runtime --features vulkan --test owned_provider -- --ignored --skip actual_provider_ort_same_model --test-threads=1 --nocapture
ORT_HOME=/path/to/pinned/onnxruntime-linux-x64-1.22.0 bash crates/aixr-pipeline-runtime/tests/reference/run_provider_ort.sh
```

G01 and G05 bounded native acceptance are met; TG12 bounded CPU and
native Vulkan SPIR-V typed-region specialization is demonstrated across
both actual providers. General runtime kernel generation/other targets,
full GF14 and hardware/device-specific qualification remain independent.
No production universal framework or physical GPU claim.
