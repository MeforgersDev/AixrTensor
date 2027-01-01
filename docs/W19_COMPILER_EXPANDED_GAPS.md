# Expanded compiler/runtime source audit (additional scope)

Baseline inspected: AixrTensor `0be0825eabaac7ba0643b659b752cfea257c2274`,
with the additive W19 signed lifetime and regional PRE work included when
describing our current scope. These are **new, independently testable
extensions** of the bounded W15 acceptance scopes; they are not new credits
or denominator changes in the frozen 150-row acceptance catalog. Effort
uses the existing S=1/M=3/L=8/XL=20 relative engineering complexity index
(not hours or performance). Every proposed extension remains OPEN until
its actual native gate passes.

## Primary source pins read

- Burn `1bd6e1cd3925b800242df176621f3a9fdd9ff825`, MIT OR Apache-2.0:
  [blocks.rs](https://github.com/tracel-ai/burn/blob/1bd6e1cd3925b800242df176621f3a9fdd9ff825/crates/burn-fusion/src/search/optimization/blocks.rs#L65)
  `BlocksOptimizer::optimize` (65), `merging_pass` (135),
  `replace_merged` (174); and
  [lifetime.rs](https://github.com/tracel-ai/burn/blob/1bd6e1cd3925b800242df176621f3a9fdd9ff825/crates/burn-fusion/src/search/graph/lifetime.rs#L14)
  `is_valid_execution_order` (14).
  It merges only valid blocks, orders the merged DAG topologically,
  composes selected strategies and explicitly represents unresolved
  interior holes versus a trailing unprocessed stream.
- CubeCL `b0f5047569e3841fc28489df5a66d91e36b36e37`, MIT OR Apache-2.0:
  [memory_ssa.rs](https://github.com/tracel-ai/cubecl/blob/b0f5047569e3841fc28489df5a66d91e36b36e37/crates/cubecl-opt/src/analyses/memory_ssa.rs#L878)
  `optimized_use` (878), `memory_def` (902),
  `MemorySSAWalker::next_clobbering_def` (1125),
  handles memory Def/Use/Phi/RegionPhi/CallPhi/CalleePhi and follows clobber
  definitions using an explicit call-stack-aware visited set.
  [simple_cse.rs](https://github.com/tracel-ai/cubecl/blob/b0f5047569e3841fc28489df5a66d91e36b36e37/crates/cubecl-opt/src/passes/simple_cse.rs#L56)
  `ExpressionKey::new` (56), `SimpleCSEError` (87) describe its
  ordered expression keys and explicit simple multi-block limitation.
- ONNX Runtime `f217402897f40ebba457e2421bc0a4702771968e`, MIT:
  [constant_folding.cc](https://github.com/microsoft/onnxruntime/blob/f217402897f40ebba457e2421bc0a4702771968e/onnxruntime/core/optimizer/constant_folding.cc#L143)
  `ConstantFolding::ApplyImpl` (143), recursive subgraph processing,
  deterministic/provider checks and QDQ units (192–210).
  W19 uses the actual pinned native ORT C binaries only as an external
  reference, not as our executor.
- Apache TVM `51f2ced92f55aff18992ccfbe8c76834e5c4aa4c`, Apache-2.0:
  [static_plan_block_memory.cc](https://github.com/apache/tvm/blob/51f2ced92f55aff18992ccfbe8c76834e5c4aa4c/src/relax/transform/static_plan_block_memory.cc#L206)
  `TokenAllocatorMixed` (206), `StorageAllocatorInit` (535),
  `StaticPlanBlockMemory` (1064); actual token allocator separates symbolic
  reusable storage from escaping or cross-block tensors.
  [lift_transform_params.cc](https://github.com/apache/tvm/blob/51f2ced92f55aff18992ccfbe8c76834e5c4aa4c/src/relax/transform/lift_transform_params.cc#L731)
  `PartitionTransformParams` (731) / `LiftTransformParams` (797);
  `MakeGlobalLiftPlan` (623) and `MakeCompileTimeFunc` (159) lift
  parameter-only work into independently callable shared preprocessing,
  rather than repeatedly executing it with input-dependent work.
  [gradient.cc](https://github.com/apache/tvm/blob/51f2ced92f55aff18992ccfbe8c76834e5c4aa4c/src/relax/transform/gradient.cc#L369)
  `BackwardBindingGenerator` selects typed registered custom gradients for
  lowered call_tir_with_grad and rejects unregistered call_tir; tuple
  partials are routed into each argument's adjoint (369–407).
- LLVM/MLIR `2078da43e25a4623cab2d0d60decddf709aaea28` (llvmorg-21.1.8,
  Apache-2.0 WITH LLVM-exception, LICENSE.TXT read):
  [DialectConversion.cpp](https://github.com/llvm/llvm-project/blob/2078da43e25a4623cab2d0d60decddf709aaea28/mlir/lib/Transforms/Utils/DialectConversion.cpp#L2069)
  `OperationLegalizer::legalize` (2069), `TypeConverter::convertSignatureArgs`
  (3007), `materializeSourceConversion` (3016),
  `materializeTargetConversion` (3026), rewrites and rollback (1143–1222).
  Explicit legality, argument signature conversion, source and target
  bridging materializations and failed conversion restoration.
  [OneShotAnalysis.cpp](https://github.com/llvm/llvm-project/blob/2078da43e25a4623cab2d0d60decddf709aaea28/mlir/lib/Dialect/Bufferization/Transforms/OneShotAnalysis.cpp#L589)
  `hasReadAfterWriteInterference` (589), `bufferizeInPlace` (163),
  `OneShotAnalysisState::analyzeOp` (1133). It discovers in-place hazards
  from actual SSA definitions and read/write interference, including
  parallel regions requiring out-of-place copies.

No source code from these projects was incorporated into AixrTensor.

## Additional verified source-based gaps

| New ID / priority / intensity | Competitor-backed behavior | Current Aixr boundary (reviewed local implementation) | Independent completion gate |
|---|---|---|---|
| NX-COMP-01 / P0 / XL20 | TVM `PartitionTransformParams` and `MakeGlobalLiftPlan`: a multi-entry module exposes standalone shared parameter transforms and rewrites runtime functions to consume their typed results. | W18 bound immutable RHS/primitive reuse and constant CSE are implemented; `aixr-opt::TypedPlanCache` stores per-graph plans. No general extraction of arbitrary pure **parameter-only transformation subgraphs shared across named inference entry points**, with transformed weights as separately versioned artifact. Distinct from C01/C02 packing one GEMM operand. | Derive exact parameter dependencies for multiple functions; exclude runtime input/side-effect/checked-domain changes; actual native preparation once and reuse across calls, no stale versions, invalidated dependency snapshots, artifact limit/admission, exact native prepared-vs-unprepared outputs and measured preparation/result backing. |
| NX-COMP-02 / P1 / XL20 | MLIR `OperationLegalizer::legalize` / signature conversion / source/target materialization / rollback. | Native typed graph/device provider checks and explicit conversions, but no general transactional dialect legalizer that recursively tries multiple rewrite patterns, materializes conversions at block signatures and restores the original IR on a failed pattern. Distinct from G05 provider choice and GF14 per-op lowering: applies across region/loop/call boundaries with arbitrary typed signature rewrites. | Actual bounded nested-if/loop and callable IR signature conversion; two competing legal lowering patterns; failed candidate restores all IDs/effects/uses with unchanged native graph values/bytes; exact execution and deterministic legal output or explicit unsupported diagnostic. |
| NX-COMP-03 / P1 / XL20 | MLIR `hasReadAfterWriteInterference` / parallel privatization in one-shot bufferization. | W18 `effect_ir` explicit versioned affine regions rejects stale aliases; W19 signed window retires complete immutable backing. No automated **global out-of-place vs destructive in-place choice** across mutable liveness, control regions and parallel branches that can insert precisely needed copies. Distinct from TG11's bounded unique-use kernel and GF10 checked explicit storage versions. | Independent byte-occupancy/read-after-write oracle for overlapping, interleaved, disjoint and parallel writes, deterministic copy insertion and no speculative effects, actual native owned buffer identities and exact copied/aliased parity, false-negative hazard corpus and byte budget. |
| NX-COMP-04 / P1 / L8 | Burn `BlocksOptimizer::optimize` composes independent optimized execution strategies while preserving valid order and explicit unresolved interior holes. | W19 deterministic fence windows and CPU `typed_fusion::fuse_unary_chains`; no bounded **search across alternative cycle-safe block merge strategies with interior unresolved holes and resumable tail**. Distinct from prior single-chain fusion and fence completed-value reuse. | Compile a multi-region ready DAG with alternative fusion strategies, intentionally unsupported interior operation and unresolved tail, prove producer/read/free order for every accepted merge and reject induced cycle; actual native composed outputs, event/backing counters, comparable strategy calibration and explicit unresolved coverage (no silent fallback). |
| NX-COMP-05 / P2 / XL20 | CubeCL MemorySSA region/call/callee phi and interprocedural clobber walk. | W18 linear owned regional effect graph and W19 immutable branch PRE; no **interprocedural mutable effect summaries/region phi** across recursion/calls with versioned aliases and call-context-sensitive clobber resolution. This is broader than GF10's checked bounded linear regions and GF13 pure immutable control facts. | Bounded mutually dependent callable regions, branch-dependent writes/reads, exact reaching definition at caller/callee joins, stale conflicting effect rejected and disjoint retained versions verified, per-call immutable snapshot output and actual typed/native execution parity, recursion/depth/analysis budgets. |
| NX-COMP-06 / P2 / L8 | TVM `BackwardBindingGenerator` custom lower-level gradient registry/tuple partial route. | Graph-gradient and formula VJP builders recognize admitted native operators; no **runtime registration of externally lowered callable kernels with verified gradient signatures plus tuple output adjoints across call boundaries** (not the existing fixed typed derivative graph). | Register a native lowered callable kernel with typed forward/VJP signatures, validate multi-input/multi-output adjoints, duplicate/unsupported registry names and phase lifetime, reject absent VJP before partial dispatch, actual CPU/Vulkan-supported native gradients vs finite differences with strict f32/f64 precision and checkpoint replay. |

These six additional rows total 96 relative complexity points. Keep them
separate from the frozen denominator until a separately versioned expanded
audit is adopted. No claim that these six rows exhaust all functions of
the reference frameworks; actual source is the basis for every listed gap.
