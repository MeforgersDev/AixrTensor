# W19 native signed window lifetime and path-sensitive redundancy

Base `0be0825eabaac7ba0643b659b752cfea257c2274` (W18). The bounded
acceptance advances **GF09 (20), GF13 (8), TG14 (3)**. Actual software
Vulkan is separately identified; no physical accelerator qualification
or claim of full competitor implementation parity.

## Source-backed comparison

Read actual pinned source as detailed in
[expanded compiler audit](W19_COMPILER_EXPANDED_GAPS.md).
Burn `1bd6e1cd3925b800242df176621f3a9fdd9ff825` MIT OR Apache-2.0:
`crates/burn-fusion/src/search/optimization/blocks.rs::BlocksOptimizer::optimize`
and `merging_pass` (65,135) merge blocks and order strategies in valid
dependency order; `search/graph/lifetime.rs::is_valid_execution_order`
(14) checks producer/read/free ordering. TVM
`51f2ced92f55aff18992ccfbe8c76834e5c4aa4c` Apache-2.0:
`src/relax/transform/static_plan_block_memory.cc::TokenAllocatorMixed`
(206) and `StorageAllocatorInit` (535) identify reusable storage tokens
and exclude escaping/control-flow allocations. Aixr independently plans
a bounded native fence issue window with alias root lifetimes. It does
not copy Burn merge/search or TVM symbolic allocators.

CubeCL `b0f5047569e3841fc28489df5a66d91e36b36e37` MIT OR Apache-2.0:
`crates/cubecl-opt/src/passes/simple_cse.rs::ExpressionKey::new` (56)
and `src/analyses/memory_ssa.rs::optimized_use` (878),
`next_clobbering_def` (1125) use ordered expression identity and
memory-version/clobber tracking. Aixr independently implements **lazy,
path-dependent immutable expression availability** across bounded lexical
control regions. No mutable/pointer or speculative branch effects.
Also ORT `f217402897f40ebba457e2421bc0a4702771968e` MIT:
`onnxruntime/core/optimizer/constant_folding.cc::ConstantFolding::ApplyImpl`
(143) traverses subgraphs and checks deterministic/provider/QDQ eligibility.
ORT execution is independent and only used for actual reference tests.

## GF09: actual native typed event-lifetime plan

- `aixr-typed-graph::validate_vulkan_fence_windowed` first validates the
  **entire** signed I32/I64 graph and advertised actual device capacities,
  exact shape/dtype/reduction/matmul contract, total event/readback limits,
  and supported operations even if dead/empty. It plans deterministic
  bounded windows from validated topological order. Every window's actual
  native fences are observed before retiring last-consumer values. The
  immutable SSA alias map merges known reshape and identity-reduction
  backing roots; repeated input references and output aliases have separate
  use counts. Admission counts distinct live payload roots including births
  before deaths and pending consumer ownership. This conservative logical
  bound is separate from the actual Vulkan physical allocation ledger,
  staging and parameter overhead.
- `aixr-vulkan::SignedFenceExecution::observe_for_issue` observes real
  submitted work without sealing a successful issue; completed readbacks
  remain unpublishable while open. `retire_value` consumes one named
  fence-complete native value lease; foreign, pending, already retired and
  readback events reject. Every issued descendant retains its own actual
  buffer leases (even when its source event is retired). Checked/native
  failure seals issue, drains all issued native submissions, and publishes
  no partially completed results anywhere in the DAG. Cancellation drops
  real pending resources only after completion or production device-health
  recovery, and actual physical accounting remains independent.
- Separate direct native graph function
  `execute_vulkan_fence_windowed`, common serialized Vulkan session,
  `Runtime::open_typed_session_native_fence_windowed` and additive ABI-v1
  `aixr_async_typed_vulkan_fence_windowed_session_open` are opt-in.
  Existing complete-fence entrypoints still require all admitted pending
  commands to fit; no changed fallback behavior. ABI-v1 configurations
  and evidence struct sizes are unchanged.

### Executed native acceptance

Real llvmpipe software adapter, all three checked/wrapping/saturating policies
for both I32/I64, reverse declared 71+ nodes with fanout, repeated operands,
reshape aliases and multiple retained outputs, independent exact widened
integer oracle: **12,288 exact scalar results** (1,024×2 per policy/type).
Each actual graph has 54 native submissions (including two readbacks),
peak two outstanding native commands and 71 value events retired during
issue. Same 65,536-byte device and staging caps; complete issue fails
physical budget and all partially issued work drains. Windowed admission
succeeds without denial; cap one byte below planned peak rejects before
native traffic. Actual shared VkDeviceMemory backing reused.

| Dtype / policy | Distinct tensor payload peak / cumulative admission | Actual total native peak / complete rejected peak | Existing block range reuses |
|---|---:|---:|---:|
| I32 checked | 20,480 / 299,008 B | 40,960 / 74,124 B | 148 |
| I32 wrapping/saturating | 20,480 / 299,008 B | 40,960 / 74,080 B | 148 |
| I64 checked | 40,960 / 598,016 B | 57,416 / 82,064 B | 98 |
| I64 wrapping/saturating | 40,960 / 598,016 B | 57,408 / 82,048 B | 98 |

Actual running cancellation (monitor waits for an observed native dispatch,
then cancels while issuing windows), hidden dead checked integer division
by zero, native purge/drain/replay all passed, zero live/pending allocations
after cleanup. Separate queue misuse test covers pending/foreign/stale event
rejection, retiring a source after its fence while a native descendant
holds the lease, and private readback before transaction seal; earlier
signed DAG reference tests retain 3,192 + 250 exact values.
Real common Runtime windowed session: 1,536 exact I64 values, queued
cancellation, checked failure/no partial publication, three successful
replays, actual native peak 32,840 B and 364 shared range reuses,
post-purge zero native allocations. Actual native C consumer: eight exact
F32/I64 complete/windowed values, callbacks success/failure, strict complete
pending-cap rejection, windowed evidence retained after runtime teardown.
Injected `ERROR_DEVICE_LOST` classification exercised the production
context recovery handler on a **real idle** software device after one
real completed native fence; check_health and next native submit reject.
This proves terminal classification/admission, **not** an induced physical
driver loss or recovery of a device while work is pending (physical
device-loss exercise NOT_RUN).

Bounded scope: signed I32/I64 admitted event operations; no arbitrary
native shader effects, cross-provider mutable aliases, physical multi-GPU
schedule or global alternative block-strategy search inferred.

## GF13: native non-speculative regional PRE and dominance

`aixr-onnx::TypedControlModel` remains a verified bounded ONNX If/Loop
region interpreter executing actual native typed subgraphs. The W19
compiler records ordered expression value numbers only for immutable total
scalar predicates or explicitly admitted float Identity/Neg/Abs/Add/Sub/Mul/Relu.
It never speculates or hoists an operation: if the **actually executed**
path has no available result, the original stage executes in its original
position. Child expressions reuse only names dominating the child.
The selected branch exports only successfully evaluated facts whose
operands are immutable captures, not the union of possible branch results.
A later region joins those facts, reuses if available, otherwise evaluates
the original native stage. Sibling-local names and loop carried values
never leak; each iteration starts from allowed dominating facts and
discarded iteration-local facts. Checked operations (including Gather,
Div, integer overflow, casts), unknown effects, and uncertain domain
operations are not eligible. Ordered keys preserve native rounding and
signed zero (result bytes exact). Metadata charges and region/file/depth
limits remain enforced; no unbounded fact cache.

Actual official ORT 1.22.0 same-file tests: **96 new PRE path comparisons,
3,840 independent exact F32/F64 scalar outputs, actual native stages
768→528**. Dynamic branch selection tests both one-sided availability
and parent-dominating values, differently named inputs/sibling-local
expressions, strict order/cancellation of large floating values and signed
zero, hidden Gather failure on selected path only. Native iteration
isolation: nine trip counts (0–8), 18 exact native and ORT result values,
local duplicate expression removed once per iteration, no stale carried
reuse. Existing 12 native+ORT typed tests all pass including W18 dynamic
sum/extrema exact and documented pinned edge discrepancies, prior
1,026+12 and 160 control scalar outputs. Scope is checked immutable
nested region PRE, not general mutable CFG/module/recursive effect SSA.

## TG14: reproducible systematic typed native/reference coverage

`aixr-onnx` opt-in `vulkan-coverage` feature qualifies the actual
selected software Vulkan identity and capabilities on the same serialized
opset-13 models, byte-exact external feeds and independent widened integer
or floating oracle. Both the native CPU graph and real ORT C reference
must match; native Vulkan dispatch is required for admitted operations,
strict preflight rejection with **zero upload or dispatch** for unsupported
floating arithmetic. Separate native checked-overflow case rejects in
CPU and native GPU. First independent integer-based oracle incorrectly
expected +0 for floating Neg; the signed-zero-specific float scalar oracle
was corrected and actual comparisons rerun, rather than changing kernels
or suppressing a mismatch.

[Exact machine-readable report](W19_TYPED_GPU_COVERAGE.json):
117 fixture rows, 99 admitted strict software Vulkan executions /
**1,108 exact scalars**, 18 explicitly unsupported-before-traffic
floating arithmetic cases with exact CPU/ORT values. Includes enumerated
UUID, software kind, API/driver version, shaderInt64, shape/dtype/operation,
native execution/error category, actual dispatch/upload/readback counters.
Physical GPU NOT_RUN, external comparison is accuracy (not speed;
separate reference processes are not a kernel benchmark).

## Reproduction

Use selected real Vulkan ICD with synchronization validation and pinned
ORT C runtime (the scripts explicitly verify its version/commit).
The same harness commands are used by regular native tests; no Python.

    cargo fmt --all -- --check
    cargo clippy --locked -p aixr-vulkan -p aixr-typed-graph -p aixr-graph -p aixr-runtime -p aixr-runtime-capi -p aixr-onnx --all-targets --all-features -- -D warnings
    cargo test --locked -p aixr-typed-graph --features vulkan --test windowed_fence -- --ignored --test-threads=1 --nocapture
    cargo test --locked -p aixr-runtime --features vulkan --test w19_windowed_runtime -- --ignored --nocapture
    cargo test --locked -p aixr-vulkan --test vulkan_signed_fence -- --ignored --test-threads=1 --nocapture
    cargo test --locked -p aixr-vulkan --lib real_idle_context_rejects_issue_after_injected_device_lost_result -- --ignored --nocapture
    # AIXR_TYPED_VULKAN_TEST_UUID must be the selected actual adapter UUID.
    bash crates/aixr-runtime-capi/tests/run_native_fence_c.sh debug
    # ORT_HOME must refer to pinned official ORT 1.22.0 CPU distribution.
    bash crates/aixr-onnx/tests/reference/run_typed_dynamic_ort.sh
    # Optional AIXR_TYPED_COVERAGE_REPORT path writes a fresh measured JSON.
    bash crates/aixr-onnx/tests/reference/run_typed_gpu_coverage_ort.sh

Expanded competitor gaps in
[W19_COMPILER_EXPANDED_GAPS.md](W19_COMPILER_EXPANDED_GAPS.md) are not
retroactively added to the frozen W15 denominator or qualified here.
