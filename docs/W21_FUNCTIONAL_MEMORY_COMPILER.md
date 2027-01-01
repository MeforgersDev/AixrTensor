# W21 native functional error transforms, global bufferization and compiler search

This is bounded native Rust implementation, not an adoption of upstream
compiler internals. Actual device checks use the software Vulkan adapter;
physical accelerator and arbitrary dialect compatibility are separate.

## Pinned primary source comparisons

| Source and license | Actual relevant behavior and content SHA-256 | Aixr counterpart |
|---|---|---|
| [JAX a910e9f3](https://github.com/jax-ml/jax/blob/a910e9f3ebccc0e33b30e6c26f329f664b5b221f/jax/_src/checkify.py), Apache-2.0 | `checkify_jaxpr_flat` 365, `nan_error_check` 536, `gather_error_check` 616, `div_error_check` 644. Thread functional errors through transformed primitive evaluation; map checks to explicit values. SHA `e21af953b270837180a6ca37454d263682ba6826c755683a479dbd5309048c66`. LICENSE `cfc7749b96f63bd31c3c42b5c471bf756814053e847c10f3eb003417bc523d30` | Native optional masked vmap and grouped lazy branch executor; bounded isolated checked CPU regions for rules without a mask lowering. |
| [LLVM/MLIR 2078da43](https://github.com/llvm/llvm-project/blob/2078da43e25a4623cab2d0d60decddf709aaea28/mlir/lib/Dialect/Bufferization/Transforms/OneShotAnalysis.cpp), Apache-2.0 WITH LLVM-exception | `bufferizeInPlace` 163, `hasReadAfterWriteInterference` 589, `analyzeOp` 1133. Conflicting aliases/reads constrain destructive bufferization. SHA `e83862fefd68e0046e97666258b64ddf3ebc9cc3daa9fb42998c7c08fe68496e`. LLVM LICENSE `8d85c1057d742e597985c7d4e6320b015a9139385cff4cbae06ffc0ebe89afee` | Bounded callable-region I64 mutable source, global backward cell-demand proof, destructive backing reuse or new backing with selective inherited-cell copy. |
| [Burn 1bd6e1cd blocks](https://github.com/tracel-ai/burn/blob/1bd6e1cd3925b800242df176621f3a9fdd9ff825/crates/burn-fusion/src/search/optimization/blocks.rs), [lifetime](https://github.com/tracel-ai/burn/blob/1bd6e1cd3925b800242df176621f3a9fdd9ff825/crates/burn-fusion/src/search/graph/lifetime.rs), MIT OR Apache-2.0 | `BlocksOptimizer::optimize` 65, `merging_pass` 135, `replace_merged` 174; `is_valid_execution_order` 14, explicit unresolved stream holes and cycle-safe composition. SHAs `3a20c40c4a8c0289cc884de9dcd7df4d251f2f48737e45b472c02dd6af8972b6` / `2449b810e2a5f744d005f18033498541e243d88efd27f29ea8cbdcb84dbba1dd`. MIT LICENSE `ef31f0b689aa7e2edb5883c7617361de37b05030389e876d91be6c2f2306bb35` | Three bounded alternative strategies with quotient-DAG check; actual composed CPU blocks and native unary fusion, explicit checked interior holes and resumable tail. |
| [CubeCL b0f50475](https://github.com/tracel-ai/cubecl/blob/b0f5047569e3841fc28489df5a66d91e36b36e37/crates/cubecl-opt/src/analyses/memory_ssa.rs), MIT OR Apache-2.0 | `optimized_use` 878, `memory_def` 902, `next_clobbering_def` 1125. Call/callee/region phis and context-sensitive clobber walk. SHA `39be218a2d7a68f37ed83fc17d2346770c2ea51fe04d8a1cc283b050d5171521`. MIT LICENSE `b3b77503e5498c5fb0a1a0b102d748d7baed9cae9f502086a3cfedad62d503a4` | Call-context expansion with exact per-address definitions, bounded all-path verification, path-sensitive phis, scoped call summaries and stale/conflicting write checks. |

These are primary source behavior comparisons; JAX/MLIR/Burn/CubeCL
libraries are not runtime dependencies and their implementation code was
not copied. Numerical evidence here is actual Aixr native execution and
independent mathematical oracles, not claims of external compiler parity.

## X03: functional error values, no hidden lane execution

`aixr_pipeline_runtime::vmap::error_masks::lower_masked` rewrites admitted
source operations into real typed Compare, BoolReduce, Logical, Cast,
Select and native arithmetic nodes. Error masks are ordinary mapped Bool
outputs. Native integer zero and checked MIN / -1 overflow are detected,
then denominator/index payloads made safe before original kernels execute.
For integer values the exact 0/1 mask is cast to the original integer
type and disjoint wrapping products select the original value or 0/1.
There is no checked overflow introduced by the sanitizer because one
term is always zero. This route works on actual strict Vulkan for the
admitted integer subset. The CPU floating route uses actual IEEE Compare,
Select and NaN/finite masks. Unsupported arithmetic without a proven
safe lowering rejects before native work. The source error order is
deterministic; division-by-zero mask precedes overflow at the same node.
The standard fail-fast graph and ordinary vectorized vmap remain unchanged.

A single transformed graph executes once across all lanes. Result masks
identify source node and original lane; a failed lane has no exported
output. Boundary assembly only, not numerical math, iterates lanes.
The grouped branch variant partitions by declared scalar Bool conditions,
compiles all admitted source leaves and selected groups, executes only
selected native batched groups, and restores original lane order and
branch path. An empty group has no invocation. Unsupported branches do
not silently fall back. The separate `lower_error_values` explicitly
admits general CPU checked lane isolation when requested; this is not
the vectorized path and makes no acceleration claim.

Actual gates:
- Isolated functional native region 360 successful exact outputs, 816
  exact categorized errors over 48 batch configurations; NaN, divide,
  invalid index, lazy branch, exact checked I64 overflow and admission.
- Actual single native masked DAG, 124 integer lane values across six
  batch sizes, 40 executed native graph nodes invariant for sizes ≥5,
  compared to independent integer oracle and explicit isolated CPU
  semantics. F64 NaN, zero, finite guard and successful output checks.
- Actual strict SoftwareCpu Vulkan 31 lane values, 28 dispatched
  device kernels. No CPU fallback; separate graph-output mask decoding.

- Native grouped nested branches, 202 lanes across four batch sizes:
  160 exact scalar outputs and 122 exact structured errors. Three native
  batched groups per workload; a separate add-only selection executes
  exactly one group even though unselected divide/rem arms have zero
  divisors. Actual strict SoftwareCpu Vulkan nested branch case: 30 lanes,
  24 exact scalar outputs, 18 categorized errors, three actual native
  branch batches and 61 device dispatches. Both paths compare independent
  scalar arithmetic and source branch path; no unselected computation.

Physical GPU and more general checked arithmetic/branch predicates derived
inside graphs are not claimed. Floating mask acceleration remains subject
to native provider support; software integer route verified.

## NX-COMP-03: exact demand-driven native owned bufferization

`aixr_opt::region_memory` supports bounded I64 functional mutable versions,
signed multidimensional affine views, injective write views, Set and
native checked Add, callable/if/parallel region boundaries. The source
versions are immutable; one logical backing may be reused destructively
only when all aliased already-created versions have no future intersecting
cell demand. Demand propagates backwards through successive writes and
escaped results; old overwritten cells may still be needed by descendants.
Analysis checks ordered address sets, not just overlapping span intervals.
On interference, a new independent backing is allocated. It is initialized
separately, copying **only live inherited cells**; overwritten and dead
cells need no source payload copy. Allocation bytes and actual copied
payload bytes are distinct. The full-copy oracle mode uses a new full
backing at each write. Runtime validates pointer equality for same-backing
reuse and inequality for new nonempty native allocations; no pointers are
exported. All storage is private so native checked failure publishes no
partial result. Proof entries/work, expansion/depth/invocation, view and
owned byte caps are explicit.

- 1,600 independent signed-stride byte-occupancy cases, 21,776 exact
  values, 241 required new backings and 1,359 safe destructive reuses.
  For conflicting slices copied bytes exactly equal demanded unmodified
  words (I64 cells occupy eight bytes).
- 400 independent multi-version randomized DAGs with 18 actual native
  checked-add invocations each: 27,952 exact values, 7,200 native adds,
  180,400 actual copied payload bytes versus 957,888 full-copy payload
  bytes. Every nonempty write checks physical owned-allocation identity.
- Descendant liveness, logically parallel fork with independent results,
  interleaved old snapshots, checked failure/retry, non-injective writes,
  stale overlapping versions and budget failures explicitly tested.
  Parallel source regions execute in deterministic order; no claim of
  concurrent physical writes or thread scaling. Actual capacity includes
  new initialized buffers, not just selective copied payload.

## NX-COMP-05: interprocedural mutable MemorySSA

Every call site has a separate context/argument version map; each cell's
definition identifies its producing context and operation. Analysis
enumerates all bounded externally selected branch paths rather than
accepting only a chosen runtime path. All path scopes have admitted
result signatures, including per-region selected phi extent checks.
Call summaries include ordered nested read/write/read-modify-write
accesses, root identities, version ids and reaching clobbers for every
address. An explicit checked observation can be retained across a
disjoint intervening mutation, but a stale overlapping definition is
rejected even on an alternative unselected path. Native outputs and
immutable snapshots retain exact values after caller/callee writes.
Repeated calls of the same callee have distinct context identities;
recursive/overdepth/unbounded expansion rejects. Bounded static path
enumeration is not a general recursive/interprocedural LLVM analysis.

Tests: actual two-path nested call/if/call fixture with separate
`entry/first` and `entry/second` clobbers, selected phi definitions and
static summaries for both paths, exact old/new snapshot results and
native checked Add. Overlapping observation on one alternate arm fails
at compilation. Logical parallel branches preserve separate reaching
definitions. All randomized global bufferization cases execute native
writes/readbacks under the same version analysis.

## NX-COMP-04: multi-block alternative search

`aixr_opt::block_search` builds a quotient graph from validated source
dependencies and checked/effect barriers. Forward, Reverse and Beam
strategies choose alternative connected block unions with bounded
candidate search. Every accepted merge must admit a topological block
order; a profitable-looking nonconvex merge inducing a cycle rejects.
Interior unsupported operations are explicit unresolved blocks. Tail
blocks are explicit unprocessed nodes and cannot execute until resumed.
Resume preserves previously accepted prefix blocks. The caller must
explicitly admit native execution of unresolved interior blocks, and
default strict execution rejects them. Every accepted block is a freshly
validated native CPU graph; admitted unary chains lower to native
`FloatUnaryChain` kernels. Actual execution emits producer/read/release
events and measured allocated native backing bytes, separate from
boundary logical bytes.

- Six shape fixtures and three strategies: 366 exact scalar outputs,
  90 induced cyclic merge rejects, 54 native dispatches saved versus
  original graph. All actual read/produce/release events independently
  checked.
- Explicit manual invalid quotient partition (`a,d` merged despite
  `a→b→c→d`) rejects, valid partition executes.
- Actual same-input 64-element strategy comparison: all three chosen
  plans 6 dispatches, 2,560 native result backing bytes, 1,024 peak
  retained boundary payload bytes, Beam rejects 32 cyclic candidates.
  With 128 elements and max block size three, Forward and Beam use 7
  dispatches and Reverse 8; each has 6,144 logical output boundary
  bytes and 5 blocks. Forward explores 6 distinct candidate costs,
  Reverse 6, Beam 19. Seven same-input actual runs for each candidate
  compare exact original values; raw timings are printed with median
  for local calibration, no universal speed assertion.

Reproduce:

```sh
cargo test --locked -p aixr-opt --test region_memory --test block_search -- --nocapture
cargo test --locked -p aixr-typed-graph --test functional -- --nocapture
cargo test --locked -p aixr-pipeline-runtime --features vulkan --test functional_errors
# Actual native software Vulkan environment and sync validation preconfigured:
cargo test --locked -p aixr-pipeline-runtime --features vulkan --test functional_errors -- --include-ignored --test-threads=1 --nocapture
```

All four expanded rows X03, NX-COMP-03, NX-COMP-04 and NX-COMP-05 have
bounded execution evidence. Full arbitrary mutable dtype/provider
support, recursive effects, physical parallelism, arbitrary compiler
dialect and physical GPU are not inferred.

## Additional same-file native ORT and multidimensional ownership gates

The optional native example `masked_ort` authors standard opset-13 protobuf
from the **actual lowered single native functional-mask DAG**, including
its masked operands, real output values and all functional error masks.
For Boolean axis reduction, standard ONNX Cast/ReduceMax/ReduceMin/Cast
preserves the native Boolean semantics. Integer mask sanitization remains
the original typed arithmetic; no additional mathematical implementation
is substituted for execution. The existing independent official ORT C
runner (linked only against ONNX Runtime **1.22.0**, commit
`f217402897f40ebba457e2421bc0a4702771968e`) and the actual Aixr native
ONNX importer CLI both receive the **same serialized ONNX model and
AXTBIN input**. Every returned raw output value and error mask is compared
bit-for-bit against the original generated native graph's binary execution.
The script verifies official ORT version and commit before linking.

Actual reference result: **24 same-file cases**, eight batch extents
(1, 2, 3, 5, 7, 16, 31, 64) and three seeds each; **1,935 exact
scalar mask/output values in each comparison path**. This does not imply
general ONNX export support; the example exports only the operations
present in this independently verified bounded fixture. Run:

```sh
ORT_HOME=<pinned-1.22.0-dir> \
bash crates/aixr-pipeline-runtime/tests/reference/run_masked_ort.sh
```

Global region memory now also has an explicit preflight cap on returned
snapshot/output bytes and cumulative shape-derived **actual native
checked-add graph admission work**. Checked native Add graphs are
validated before any private backing mutation. The additional 126
multidimensional signed affine fixtures exercise interleaved positive
and reversed signed strides and repeated zero-stride read views:
8,316 exact independent scalar values, 21,424 inherited-copy payload
bytes and 252 actual nonempty owned allocations. Native work/proof/result
budgets reject independently. No additional physical device claim.

Full focused regression on the earlier integrated compiler checkpoint:
143 regular tests across the three affected crates (with Vulkan feature)
and 20 actual software Vulkan tests across the pipeline native suite,
including new grouped/single masked cases; no validation-layer
VUID/SYNC-HAZARD/Validation Error. This follow-up adds one further
regular multidimensional region test, the independent actual ORT
reference gate and no new dependency.
