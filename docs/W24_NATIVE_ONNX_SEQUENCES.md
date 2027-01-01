# Native ONNX sequence-valued graph execution

A21-ONX09 uses the explicit native Rust `import_sequence` entrypoint with
`SequenceModel::run`, `SequenceSet`, `SequenceValue`, and `SequenceTensor`.
No ONNX Runtime dependency is involved in parsing or execution. Tensor payloads
are held by immutable Arc ownership. An empty sequence retains dtype metadata;
a member may be scalar or have a different shape/rank than another member if
its own declaration permits unknown rank. Sequence insert and erase allocate
new containers and share the surviving native tensors; at/identity return
owned references with no data mutation. Input/output values may both be
sequences and there is no tensor materialization of the outer sequence.

Supported default-domain operators (IR 7–10, opsets 13–17):
SequenceEmpty, SequenceConstruct, SequenceLength, SequenceAt, SequenceInsert,
SequenceErase, SplitToSequence, ConcatFromSequence, Identity. Indices use
signed scalar I32/I64; insertion accepts the final position, access/erase do
not; negative indices are relative to length and optional insertion/erase
defaults append/remove final. Scalar positive chunk splitting allows a short
final chunk; vector splits validate exact sum and nonnegative lengths.
Absent split uses unit chunks and supports keepdims=0. Explicit split retains
rank. Concat supports arbitrary signed axis, concatenation and new-axis stack,
validates every non-concatenation axis, and rejects an empty input sequence
rather than inventing shape. Supported element dtypes are F32/F64/I32/I64/U8/
Bool. The same entrypoint composes with the existing checked typed native
tensor graph compiler; tensor-region shapes and metadata operands are compiled
from concrete runtime values. In particular a dynamic NMS row result can
feed SplitToSequence, SequenceLength and Shape in one graph; there is no
cached shape or padded result.

Each execution uses fresh SSA ownership with input and output declaration
checks. Admission includes byte/file, rank, element, per-axis, edge, node,
output and input caps, per-sequence and cumulative item caps (including Arc
aliases), logical byte limits, and cumulative scalar work; native tensor
regions consume remaining logical/work budget. This is a conservative logical
limit, not process RSS. No nested sequence, map, optional-value, string,
control-flow region, external custom op, GPU execution or whole ONNX operator
parity is asserted. Symbolic member dimensions bind locally per sequence member
against any already-known external tensor symbols. Other symbolic dimensions
cannot leak across independent runs. A sequence model is an explicit separate
entrypoint; existing tensor-only static specialization still refuses such
graphs.

Reference: Microsoft ONNX Runtime v1.22.0 MIT commit
f217402897f40ebba457e2421bc0a4702771968e,
`onnxruntime/core/providers/cpu/sequence/sequence_ops.cc`,
SHA256 3be0b950c46989d9d5dc13432768a7012f2e460f15843dfa67b68915e3b61a74
(SequenceLength::Compute 32, SequenceAt 84, SequenceInsert 210,
SequenceConstruct 308, SplitToSequence 352). Source read for index, dtype,
shape and ownership semantics, not copied. Native implementation uses the
existing checked protobuf wire decoder and independent contiguous copy loops.

Scoped validation:
- 256 independent ragged length/insertion/erase/index cases with ordinary
  native Add after selection and Arc identity check.
- 32 independent split/concat coordinate checks across all three axes and
  negative axis, zero-width ragged chunks, exact reassembly.
- Six native supported dtypes, signed extrema, nonfinite float representations,
  negative zero and stack reconstruction.
- Explicit empty sequence, external sequence ownership, five invalid signed
  indices and aggregate admission rejection.
- Five data-dependent NMS -> sequence and tensor graph executions, exact
  selected triples and dynamic shape/count (including zero rows).
- Actual official ORT 1.22.0 CPU distribution, C ABI runner, same generated
  ModelProto and inputs: 18 runs, 558 exact I64 values/shape contracts and one
  identical invalid index rejection. Sequence outputs flattened only by the
  independent comparison runner, not by the native runtime. Source build and
  six scoped tests passed. The reference runner's numeric suffixes are
  fixture transport only.

Reproduce with `ORT_HOME` pointing to the pinned official distribution:
`crates/aixr-onnx/tests/reference/run_sequence_ort.sh`.
Without ORT, `cargo test -p aixr-onnx --locked --test sequence_native`
runs mathematical/native checks only; the ORT test is explicitly conditional.
The whole workspace and full operator/backend test sweep are deferred.

## Scoped W23 reference follow-up

Actual official ORT CPU comparison of the five prior W23 conformance tests
now passes. The original ORT run exposed two independent issues, not successful
comparisons:
- ONNX v1.16.2 `onnx/defs/math/defs.cc`, Einsum-12 documentation explicitly
  requires all occurrences of ellipsis to have equal width. W23 previously
  admitted unequal-width NumPy-like contraction. The native importer now
  rejects it before execution. Both engines reject the exact invalid fixture;
  equal-width broadcast, matrix contraction, diagonal, trace and three-operand
  equations compare exactly (18 F64 output scalars across five fixtures).
- ORT 1.22 CPU LSTM rejects layout=1 at initialization. The original native
  batch-first F32/F64 independent recurrence tests remain intact, with
  explicit upstream error assertion. An equivalent time-major layout=0
  counterpart uses input transposition and corresponding state shapes and
  compares all four F32 final hidden/cell values with pinned ORT and separate
  recurrence equations. The original batch-first shape is not claimed as
  an ORT same-file pass.

Grouped native ConvTranspose (24 F32 values exact), NMS (three actual row
counts, 9 selected indices exact) and the bidirectional GRU F32 reference
cases also passed. This is a focused follow-up rather than a full integrated
test sweep.
