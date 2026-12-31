# Formula, graph compilation and fusion gap audit

Baseline AixrTensor W14: 1f0b81c0c6bb8b548da41a87a7d084a4efa3d612.
Reviewed actual source (not feature marketing). Pin/license and implementation anchors:

- Burn 1bd6e1cd3925b800242df176621f3a9fdd9ff825 (MIT OR Apache-2.0;
  workspace Cargo.toml and LICENSE-MIT read).
  crates/burn-cubecl-fusion/src/engine/fuser.rs:
  TraceOperationFuser::can_fuse (49), OperationFuser::fuse (88),
  fuse_binary_ops (784), fuse_unary_ops (803), binding-limit and
  output-layout logic; the fuser constructs a trace for execution rather
  than a ready kernel.
  crates/burn-fusion/src/search/optimization/blocks.rs:
  BlocksOptimizer::optimize (65), merging pass and topologically ordered
  strategies; crates/burn-fusion/src/search/graph/lifetime.rs:
  is_valid_execution_order checks producer/read/free lifetime ordering;
  crates/burn-fusion/src/stream/execution/processor.rs:
  process (36), lazy/sync policy explore, defer, execute cached plans.
- CubeCL b0f5047569e3841fc28489df5a66d91e36b36e37 (MIT OR Apache-2.0;
  workspace Cargo.toml and LICENSE-MIT read).
  crates/cubecl-opt/src/passes/simple_cse.rs:
  ExpressionKey::new (56), SimpleCSEPass::run (118), cse_op:
  keys include ordered operands, operation attributes, result types and
  optional memory version; pass rejects multi-block regions in its simple
  mode. crates/cubecl-opt/src/passes/sccp.rs: sccp (107),
  SCCPPass::run (118): sparse dataflow, sink broadcasts before scalar
  folding, canonicalize, DCE.
  crates/cubecl-opt/src/analyses/memory_ssa.rs: memory_ssa (1304),
  MemorySSA::optimized_use (878), next_clobbering_def (1125);
  crates/cubecl-ir/src/interfaces/side_effects.rs:
  has_memory_side_effects (217), get_nested_memory_effects (227).
- ONNX Runtime f217402897f40ebba457e2421bc0a4702771968e (v1.22.0,
  MIT LICENSE read). onnxruntime/core/optimizer/graph_transformer.cc:
  GraphTransformer::Apply (10), resolves updated graphs.
  onnxruntime/core/optimizer/constant_folding.cc:
  ConstantFolding::ApplyImpl (143) topological traversal, recurses into
  subgraphs, re-infers shapes after changes, checks deterministic ops,
  provider compatibility, initializer exclusions, QDQ unit integrity,
  evaluates an actual optimizer execution frame; ConstantFoldShapeNode
  (42), ConstantFoldIfNode (105).

Intensity denotes engineering scope/dependencies, not invented effort-hours
or percentages: S localized; M module/API + tests; L multi-module runtime
integration; XL compiler/device-wide work with multiple prerequisite gates.
P0 correctness/resource prerequisite; P1 meaningful execution/performance;
P2 wider compatibility after foundational gates. Status is baseline vs
W15 implementation, not an upstream equivalence claim.

| ID / Feature (reference anchor) | AixrTensor real baseline | Gap, priority, intensity | Required acceptance |
|---|---|---|---|
| GF01 Pure structural CSE (CubeCL ExpressionKey) | Existing: formula compiler ordered typed node keys and graph optimizer structural CSE; exact dtypes/bits; no mutable effects | P1 M, extend op coverage only with verified purity and exact opcode attrs | randomized paired native graph output/dtype/shape; signed zero/NaN and stale alias tests |
| GF02 DCE and deterministic constant folding (ORT ConstantFolding; CubeCL SCCP) | Existing bounded formula fold/DCE, AXT graph fold uses real CPU subset | P1 L, provider-aware fold legality and QDQ units; preserve strict errors, foreign fallback disabled | independent source/optimized native values, forbidden nondeterministic fold and invalid domain, exact QDQ payload preservation |
| GF03 Formula→typed executable graph | Missing W14: row-at-a-time scalar formula Tensor path supported float-only outputs; separate typed graph/runtime | **W15 implemented bounded checked subset**, P0 M; further full opcode coverage | actual native CPU graph and reused Runtime session; exact F32/F64/Bool, error observations, bounds, real CLI and independent math/FD |
| GF04 Formula checked-domain early termination | Native scalar checked; typed graph IEEE kernels | Partial W15 observations enforce strict checked outputs after graph executes; P0 L remaining native per-op domain events and bounded check fusion without all-live observation copies | hidden invalid intermediate under finite mask/compare rejected, no partial output; early stop and reported exact work only after real execution |
| GF05 Formula floating select and native transcendental graph opcodes | Formula native scalar Select, sin/cos/tanh/sigmoid/softplus/powi; typed graph primitive subset lacks them | P0 M to L, exact native select and op dispatch; explicit W15 rejection for unsupported live nodes; no multiply-mask substitute | all dtypes, eager domain of both branches, signed zero, cast edge/overflow, independent scalar+typed graph parity |
| GF06 IEEE special values/bit payloads across typed graph | Scalar formula Value preserves all IEEE literal bits; typed graph JSON canonicalizes special float categories | P0 M, exact native owned typed binary representation, separate canonical JSON contract; W15 Checked-only | NaN payload, signed zero, infinities across storage/C API and graph, explicit serialization precision policies |
| GF07 Runtime planned fusion (Burn TraceOperationFuser) | Native per-op CPU/Vulkan graph, selected fused bias/ReLU / attention-style kernels; no generic trace-to-kernel compiler | P1 XL, real typed elementwise/reduction/GEMM epilogue fusion, shape/layout/binding budget and profitability rules | compare separate and fused actual kernels and independent oracle, measured allocation/transfer/dispatch, explicit decline reason |
| GF08 Lazy stream plan cache (Burn processor) | Dynamic symbolic specialization, persistent graph and prepared arena; no general lazy stream shape-specialized cache | P1 L, canonical cache identity from shape/dtype/layout/backend/precision/version and validated reuse | repeated shape cache hit, altered dtype/layout/limits miss; same actual outputs, per-plan resource ownership and bounded eviction |
| GF09 Block merging and lifetime-valid scheduling (Burn BlocksOptimizer/Lifetime) | Static DAG topological scheduler; aixr-opt analytic value/backing lifetimes and prepared CPU arena; native device whole-allocation reuse | P0 XL, effect-aware block scheduling with actual pending-event ownership; real memory reuse and alias lifetime checks | branching/reordered producer-consumer/free cases, actual physical allocation/event accounting, strict dependency cancellation/device loss |
| GF10 Side-effect & alias version analysis (CubeCL MemorySSA / interfaces) | Immutable graph values; explicit typed scatter creates value, core view aliases tracked analytically | P0 XL, unified resource/effect IR for mutation, alias versions, external IO and concurrent kernels before reordering memory operations | no reads across conflicting writes, distinct disjoint region proof, malformed/effectful graph rejection; actual optimized/unoptimized parity |
| GF11 Control-flow region SSA and sparse conditional propagation (CubeCL SCCP, ORT If fold) | Pure topological formula DAG, static graph; limited ONNX imports, no general loops/control-flow IR | P2 XL, region/phi/branch verifier, bounded loop execution and effect-aware CSE/SCCP | nested shape-valid branches, branch laziness vs formula eager select, max iteration caps and independent oracle |
| GF12 Dynamic shape specialization / shape-inference re-run (ORT fold) | aixr-dynamic::specialize resolves symbolic shapes from input set + static validator; compiler formula shape exact | P1 L, incremental constraints, verified specialized executable reuse and dynamic shape/broadcast for typed/packed/formula graph | symbolic equal/ranged dimensions, zero/overflow limits and invalid specialization; actual same plan reruns |
| GF13 Data-dependent partial redundancy / dominance | Ordered same-expression CSE, no CFG | P2 L after CFG/effect IR, value numbering and dominance-aware PRE | no speculative domain exception; branch-side effects, strict floating order, independent numerical equivalence |
| GF14 Full backend type/shape codegen | Explicit typed native CPU dialect + F32 Vulkan graph, machine-readable 44 names with bounded shapes | P0 XL, unified typed descriptor and real backend kernel layout/codegen, exact capability preflight | per dtype/layout/shape hardware capability and unsupported strict tests; software then actual hardware dispatch/readback independent parity |
| GF15 Formula JVP/VJP lowering to native graph Runtime | Formula compiler native scalar JVP/VJP, numeric HVP; native static graph gradients separate | P1 L, typed tangent/adjoint graph lowering through reusable runtime (not wrapper over scalar derivatives), bounded reverse expansion | independent finite differences, multiple outputs/seeds, alias, nondifferentiable domains and exact checkpoint replay |
| GF16 Shape/batch broadcasting in formula graph | Existing core and typed graph broadcasting; formula scalar columns are exact same shape | P1 M, explicit input broadcast/expanded output mapping and reduced gradients; W15 exact shape/scalar constants | two-sided singleton axes; zero axes, overflow and incorrect shapes; independent broadcast and gradient-reduction parity |

No copied reference implementation and no claim of actual Burn/CubeCL/ORT
runtime equivalence for these compilation paths. Source audit informs native
implementation; actual AixrTensor formula graph tests independently validate
values, domains, shape/ownership and execution route.

## GF05 native typed opcode gap expansion (individual work packages)

| ID | Operation | Baseline and W15 | Priority / intensity | Acceptance |
|---|---|---|---|---|
| GF05a | Float select / where | Formula scalar eager select; typed native graph absent | P0 M | exact true/false selection without arithmetic masking, strict same dtype + shape/broadcast contract, both checked branches observed; signed zero/NaN/Inf contract, CPU and explicit backend capability |
| GF05b | sin | Formula scalar primitive, typed graph absent | P1 M | real native F32/F64 tensor kernel, phase/large finite/signed zero, independent f64 reference and typed graph parity, strict backend support |
| GF05c | cos | Formula scalar primitive, typed graph absent | P1 M | same native kernel/metadata gates, cosine near quadrature/large finite and zero shapes; no scalar formula fallback |
| GF05d | tanh | Real native core tensor operation, typed FloatUnary missing | P1 S | wire actual core operation through schema/work/validator/CPU dispatch and exhaustive GPU support rejection/lowering, extreme finite and signed zero, exact scalar parity |
| GF05e | sigmoid | Real stable native core tensor operation, typed FloatUnary missing | P1 S | actual stable positive/negative branch, extreme finite, no overflowing exponential decomposition, exact shape/dtype and typed graph parity |
| GF05f | softplus | Formula scalar stable log1p expression; typed graph absent | P1 M | actual stable native tensor primitive, ±large finite, zero, derivative/accuracy tolerances and capability |
| GF05g | integer powi (float input) | Formula scalar native powi, typed graph absent | P1 M | explicit signed exponent bounded [-1024,1024], native primitive (no reassociation disguised as equivalent), zero/negative-domain checked, rounding and overflow tests |
| GF05h | checked F32/F64 cast | Existing typed graph RoundFloat mode and W15 exact checked graph observation | complete bounded subset | retain narrowing-overflow and signed-zero tests; separate IEEE payload transfer GF06 |
| GF05i | boolean select | W14 scalar; W15 exact native logical gates with eager observation | complete bounded subset | Bool truth-table and mixed arithmetic/compare branch tests, no numeric substitute |
| GF05j | min/max, ReLU, abs, exp, log, sqrt, neg, add/sub/mul/div, ordered compare, Bool and/or/not | Existing typed base kernels; W15 graph lowering wired | complete bounded subset | keep independent exact finite, signed zero, invalid-domain and hidden-domain tests; deeper compiled fusion remains GF07 |
