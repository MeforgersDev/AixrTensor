# Native ONNX opset-13 reduction and index specialization

## Contracts and execution

The symbolic CPU importer specializes a checked native typed graph. A direct
external rank-one INT64 input consumed by ReduceSum, Reshape, Expand,
Squeeze, Unsqueeze or Slice is now a value-dependent graph specialization
parameter. Exact dtype, shape, rank and vector contents form the immutable
session cache key. Ordinary data consumers of the same input still read the
actual external tensor. Identical shape/axis vector length with different
axis values is not a cache hit. Changing an axis value never changes an
existing validated plan. Both JSON and native binary sessions are supported;
raw graph export rejects plans whose validity depends on unguarded external
metadata contents. Shape-provided and initializer metadata remain supported.
Externally supplied metadata is bounded by max_rank before copying; each
plan obeys native graph admission and bounded LRU logical byte limits.
Invalid axis, duplicate normalized axis, wrong rank/dtype, bad byte count,
overlong vector, incompatible declared output shape/rank and budget
violations reject before a new valid plan is admitted. Plan execution never
uses an external reference engine.

Native extrema normally reject an empty nonzero-output reduction lane.
ONNX's specified empty identity is lowered to a scalar constant followed by
native Broadcast / BroadcastTo (the static FLOAT/DOUBLE importer also
supports this, without allocation of a dense host identity initializer).
Floating min/max use +Inf/-Inf, I32/I64/U8 use their exact integer maximum
or minimum; empty *output* lanes remain empty. Bool extrema are not opset-13
operations. Nonempty axes use native reduction kernels and integer values
do not transit through floats. Explicit no-op Sum preserves the complete
binary input (including IEEE signed zero and NaN payloads), while absent or
empty axes with noop=0 reduce every axis. Scalar/noop shape is preserved.

ScatterElements-13 lowers to actual dynamic native coordinate scatter,
including FLOAT/DOUBLE. Bounded row-major coordinate columns are compiled
from the update shape and joined with a runtime normalized signed index
column. ScatterND-13 uses native coordinate set. Both refuse out-of-bounds
indices and incompatible updates; indices are not clamped. For valid ONNX
input indices are unique along the relevant target coordinates; native
set's deterministic last-write policy is not a claim about duplicate
updates in a reference engine. Negative Slice step uses exact bounded
index generation plus native GatherAxis; INT64_MIN exclusive end sentinel,
empty reverse slices, positive/negative mixed steps and extreme step
magnitude are handled without signed overflow. No negative-stride view is
claimed for this importer.

## Pinned sources and independent reference

- ONNX v1.16.2 3bf92c03a9f27eba3bda1e5b9e63ea20ec213557 (Apache-2.0):
  onnx/defs/reduction/defs.cc ReduceSum-13 registration,
  old.cc ReduceMax/Min-13 registrations and utils.cc ReduceOpGenerator
  shape/axes schema.
- ONNX Runtime 1.22.0 f217402897f40ebba457e2421bc0a4702771968e (MIT):
  onnxruntime/core/providers/cpu/reduction/reduction_ops.cc
  check_and_reduce_empty_set_input, CommonReduce1Loop, CommonFastReduceCopy,
  ReduceMax/Min/Sum::Compute and reduction_ops.h
  ReduceAggregatorSum/Max/Min::fill_for_empty_set.
  Independent exact C API execution with graph optimizations disabled;
  release archive SHA256 and commit-ID attestation are in
  docs/competitive-audit/onnx.md. No external engine code copied.
- Same serialized Rust-authored ONNX models, same canonical binary
  input tensors passed to separately allocated ORT buffers, compared to
  native binary output shape, dtype and raw scalar bytes. The C reference
  runner links only ORT, not AixrTensor.

ORT 1.22.0's early empty-set branch bypasses signed-axis normalization and
noop_with_empty_axes; its integer extrema empty identity uses
numeric_limits<T>::infinity(), which is zero for integer types. This is
observable in the actual pinned reference: output shape and/or zero value
can disagree with the ONNX schema. Tests assert the independent ONNX
specification oracle in the native path **and** independently reconstruct
the known reference corner's shape/values. Reference divergence is counted,
not called parity. We do not copy the reference bug. Nonempty shape/value
parity is exact for the tested supported dtypes.

## Gates actually run on Linux CPU

- Static importer 18 tests pass, including scalar/all-axes/negative axes,
  strict malformed attributes, float empty extrema +/-Inf and zero outputs.
- Symbolic/typed importer 8 tests pass, including existing nested If/Loop
  and typed dynamic graph; these two previously present reference cases
  retain 1,026 plus 12 exact output scalars.
- ONX01: 1,468 independent exact dynamic reduction/metadata outputs, 334
  exact same-file ORT invocations and 40 explicit pinned empty-path
  mismatches independently verified. Positive/negative/duplicate/default
  axes, scalar and mixed zero extents, same shape different axis values,
  noop including raw IEEE payloads, pressure, malformed metadata and
  output rank declarations checked.
- ONX03/04: 980 independent exact scalar outputs, 192 exact same-file ORT
  invocations and 58 explicit pinned empty-path mismatches independently
  verified. Both extrema, F32/F64/I32/I64/U8, scalar and multi-axis
  keep/drop dimensions, zero output and correctly signed infinity or
  integer identity, malformed/duplicate/out-of-range axes.
- ScatterElements/ScatterND/reverse Slice: 990 independent exact scalar
  outputs, 36/36 same-file ORT invocations across six dtypes, signed
  dynamic coordinates, extreme step, output vacuity and bad coordinate
  rejection.
- JSON specialization guard, exact value-sensitive cache/eviction and
  bounded logical bytes; strict Clippy all targets passes locally.
- Reproduction (native Rust and official ORT C, no Python):
  `cargo test --locked -p aixr-onnx`,
  `ORT_HOME=/path/to/onnxruntime-linux-x64-1.22.0 bash crates/aixr-onnx/tests/reference/run_typed_dynamic_ort.sh`
  (pinned archive/version required by script).

Acceptance ONX01/ONX03/ONX04 concerns the bounded six-dtype CPU profile,
not all ONNX versions/types. Arbitrary computed shape/axis vectors other than
already-supported Shape / initializers are not lowered; directly supplied
external vectors are. Unknown output rank and runtime-varying rank across
one declared output remain unsupported. No GPU ONNX provider or full ORT
operator-set compatibility asserted.

## Bounded region SSA, scalar SCCP and effect-aware CSE (GF11)

Native region compiler (`typed/control.rs`) now has separate optimized and
unoptimized entry points. The region/phi/branch verifier still compiles both
If arms and checks exact branch output metadata, verifies scalar Bool
condition and invariant carried Loop shape/dtype, caps graph nesting,
loop iteration count, and conservative aggregate work/bytes/native stages.
Within that verified immutable region SSA:

- A known constant Bool emerges from initializers, Shape/literal input,
  native evaluation of total scalar Boolean predicates, and known selected
  branch result. Only total, scalar, ordered Boolean/comparison opcodes
  (no checked cast, Divide, Gather or arithmetic domain speculation)
  are eligible for native predicate folding.
- Known If selection retains only the chosen validated regional plan at
  runtime; it retains the explicit branch result join and executes **all**
  checked stages of the chosen region, even if the output is statically
  known. Untaken malformed metadata still fails compile. Untaken
  shape-valid but data-invalid checked operations never execute.
- Local immutable SSA predicate CSE keys ordered source IDs and opcode,
  restricted to attribute-free fully validated scalar Boolean results.
  Aliasing reuses the actual prior owned result; no cross-branch or
  cross-iteration reuse or speculative checked domain operation.
- Known zero-iteration Loop or statically false condition with a
  statically valid trip count uses an explicit alias of the carried
  SSA initial state after validating the body. A dynamic or invalid
  trip count remains runtime checked even if the condition is false.
- Original conservative admission cost remains charged for both
  validated branches and worst-case loop body; trace records actual
  runtime stages separately from compile-time folds/prunes/aliases.
  These counts are not a wall-clock throughput claim.

Pinned reference reads: CubeCL
b0f5047569e3841fc28489df5a66d91e36b36e37 (MIT OR Apache-2.0)
`crates/cubecl-opt/src/passes/sccp.rs::sccp,SCCPPass::run` lines 107/118
(dataflow and rewrite) and `simple_cse.rs::ExpressionKey::new,cse_op`
lines 56/140 (ordered operands, attributes, source type/memory keys).
ORT 1.22.0 pinned `core/optimizer/constant_folding.cc::ConstantFoldIfNode`
lines 105-140 obtains a constant Bool initializer and inlines only the
appropriate If subgraph; `ConstantFolding::ApplyImpl` lines 143 onward.
Our actual independently written regional interpreter keeps explicit
branch joins, not copied upstream inlining or a general CubeCL IR.

Native comparison with unoptimized execution, independent arithmetic and
official ORT on the exact same ONNX files: 40 invocations / 160 scalar
outputs exact, across dynamic comparisons, true/false condition,
0/1/4/8 loop trip counts, values beyond binary64 integer precision,
nested constant/dynamic regions and known branch phi Boolean propagation.
Actual native runtime stages: 410 unoptimized -> 250 optimized
(160 dispatch-stage savings; no wall-clock speed claim). Each model's
compile records three total scalar predicate folds, three known If region
prunes, one same-region duplicate predicate elimination and one zero-trip
loop elimination. Selected checked failures still error through both
routes, even when hidden behind a statically known phi output.
Unselected shape mismatch fails the verifier; unselected shape-valid
bad Gather does not execute. Paired native eager Where/Select with the
same bad Gather producer errors even when the mask excludes it. Negative
and excessive runtime trips error even with a false condition; conservative
admission rejects an insufficient stage budget. The pre-existing nested
dynamic If/Loop tests remain unchanged and pass. Strict Clippy passes.

This verifies the frozen GF11 bounded region/phi/branch acceptance for the
native CPU ONNX profile (single branch output, one invariant carried tensor,
nested region validation, SCCP/CSE, bounded loops and checked effect
preservation). Multi-output control, scan outputs, arbitrary loop-carried
shape changes, user-authored general CFG, unrestricted memory SSA,
cross-block PRE and GPU region execution are not claimed. GF13 general
dominance-aware partial redundancy remains open.
