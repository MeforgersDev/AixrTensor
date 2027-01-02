# AixrTensor static ONNX importer

A native Rust importer for a deliberately restricted ONNX subset. It
converts binary ModelProto into an AixrTensor graph; execution is performed
by the existing native CPU graph runtime, not by ONNX Runtime.

## Scope

- ONNX IR 7–10, exactly main/default-domain operator set 13.
- Static dense FLOAT (F32) and DOUBLE (F64) input/output/intermediate
  declarations. Initializers contain little-endian raw_data or packed/unpacked
  type-specific float_data / double_data.
- Fixed rank-one INT64 Reshape shape tensors, raw or protobuf numeric
  representation; these are compile-time shape data, not native integer tensors.
- Single-output nodes in topological order; same-type float arithmetic
  without implicit promotion. Standard multidirectional broadcasting and
  MatMul vector/batch shape rules use the graph validator.
- Add, Sub, Mul, Div, MatMul, Relu, Sigmoid, Tanh, Neg, Abs, Exp, Log, Sqrt,
  Softmax, LogSoftmax, Reshape, Transpose, Identity, Cast, Concat.
- Softmax/LogSoftmax default axis -1; negative axes are resolved against
  the actual rank. Reshape supports copy-dimension 0 and one inferred -1;
  rejects invalid and ambiguous shapes. A reshape of noncontiguous native
  storage is rejected unless an Identity/materialization is present.
  Transpose supports explicitly specified or default reversed permutation;
  Cast only FLOAT/DOUBLE; Concat requires an axis.
- Output shape/dtype declarations and intermediate declarations are checked
  against inferred values, then the entire native graph is independently validated.

This is not a complete ONNX implementation or a claim of ONNX backend
conformance. Dynamic or symbolic dimensions, external data, segments, sparse
tensors, training graphs, model-local functions, custom domains, graph-valued
attributes, other dtypes, integer graph data, multiple outputs, overridable
initializers, unknown fields/operators/attributes, and other opsets are rejected.
Value identifiers must satisfy the current native graph identifier rules
(ASCII letter/underscore first, then ASCII letters/digits/underscore/dash/dot,
maximum 128 bytes). Arbitrary ONNX identifiers are not yet remapped.
Intermediate declarations, if present, must describe static float values.

## Rust API and CLI

```sh
cargo run -p aixr-onnx -- import model.onnx model.axt.json
cargo run -p aixr-onnx -- run model.onnx inputs.json
cargo run -p aixr-graph -- run model.axt.json --inputs inputs.json
```

The second command accepts the native JSON or SafeTensors external input
format. The first writes a new file only, never overwriting. Import returns
a validated native Graph; `aixr_onnx::import(&bytes, &Limits::default())`
is available without file access. `aixr_onnx::load` reads only the specified
model file. No external tensor-file paths from protobuf are resolved.
Errors exit 2; successful imports/runs exit 0.

## Wire format and limits

The parser implements protobuf integers, fixed32, fixed64 and
length-delimited fields; it bounds lengths and repeated collections before
allocation, rejects group wire types, rejects overflow/truncation and
ambiguous computational singleton fields. Only known message types are
decoded at fixed nesting depth. Model byte budget, tensor shape budgets,
node/input/output counts, cumulative logical elements and scalar work are
enforced through the importer and native validator. Metadata is treated as
inert UTF-8 key/value data. No custom code is loaded or executed.

Field numbers and data encodings were checked against the official
[ONNX v1.16.2 proto3 schema](https://github.com/onnx/onnx/blob/v1.16.2/onnx/onnx.proto3).
Operator semantics follow the main-domain opset-13 specifications,
including [Reshape](https://onnx.ai/onnx/operators/onnx__Reshape.html#reshape-13)
and [Softmax](https://onnx.ai/onnx/operators/onnx__Softmax.html#softmax-13).

Tests construct ModelProto bytes in Rust using an independent test encoder,
exercise actual native CPU output values and native JSON roundtrip, and
reject invalid protobuf/graph semantics. No Python or external runtime
is required.

## Additional W15 opset-specific imports

OpSet 13 ReduceSum accepts fixed rank-one INT64 axes input with omission
and explicit no-op-on-empty policy; ReduceMean/Max/Min/LogSumExp use the
opset-specific axis attribute. Clip supports constant scalar optional
same-dtype bounds and default infinities/finite dtype domain; binary
Max and Min use native broadcasting and exact arity. Undefined empty
mean/extrema cases, runtime axes/Clip bounds, reversed bounds and unsupported
variadic inputs reject explicitly. All operations lower to the existing
native graph, never invoke ONNX Runtime as a computation backend.

The optional actual CPU ORT 1.22.0 comparison executes the same authored
opset-13 model with graph optimizations disabled:
`ORT_HOME=/path/to/onnxruntime-linux-x64-1.22.0 sh tests/reference/run_reduction_ort.sh`.
W15 qualified 41 F32 + 41 F64 values against independent native arithmetic;
maximum reference absolute error F32 8.71615037923e-8, F64 zero.

### Additional typed reduction coverage

The typed importer (`import_typed` / `TypedOnnxSession`) admits ArgMax
and ArgMin with a nonempty selected axis, signed/negative axis numbering,
keepdims and first/last tie selection. Indices and integer inputs are
never converted to floating point. F32/F64 NaNs are excluded when an
ordered value exists; all-NaN lanes use the requested tie policy.
The ONNX spec does not define a portable NaN ordering.

F32/F64 and checked I32/I64 ReduceL1, ReduceL2 and ReduceSumSquare lower into native checked
elementwise and sum operations: opsets 13–17 use axes attributes, opset
18+ uses optional I64 input axes including dynamic external metadata.
No-op reduction still performs the composite elementwise transform.
Empty reduced sets give zero; squares use the native dtype and may
overflow or underflow in floating precision. Signed integer operations
reject overflowing absolute values, products and accumulations. Integer
ReduceL2 returns the exact floor square root of the admitted nonnegative
sum, unlike the rounding of a float-based approximation; extreme inputs
whose squared sum exceeds the integer dtype are rejected. Compact-float
composite norms and unsupported unsigned norm dtypes are not admitted by
this typed profile. ReduceLogSum and stable max-shift ReduceLogSumExp admit
F32/F64, with explicit negative infinity for empty LogSumExp reductions.

The legacy float-only opset-13 importer likewise admits L1, L2,
SumSquare and LogSum. It already provides native LogSumExp. It rejects
ArgMax/ArgMin because its graph output cannot express the required I64
dtype; use the typed importer for index reductions. These paths are native
graph compositions, not external runtime calls.

A feature-gated, explicitly ignored native Vulkan index-extrema test
requires a real software Vulkan adapter and checks dispatches, exact
indices and absence of CPU fallback. Device-specific coverage remains
separate from the CPU profile.
