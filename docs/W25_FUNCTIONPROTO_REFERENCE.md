# W25 native model-local FunctionProto qualification

A-C10 same-file executable gate complements W23 native versioned inliner,
which expands model-local definitions only and does not dynamically load
plugins. The independent reference is the official ONNX Runtime CPU 1.22.0
distribution, commit f217402897f40ebba457e2421bc0a4702771968e (MIT).
Actual reference source inspected:
[function_utils.cc](https://github.com/microsoft/onnxruntime/blob/f217402897f40ebba457e2421bc0a4702771968e/onnxruntime/core/graph/function_utils.cc),
`Specialize` call-site specialization and reference-attribute substitution
(lines 447–512), fetched SHA256
5760f5bdcc693a6571612d4ddf12c6f795c53d168ec3cab8498dac852f7b7a55.

120 distinct serialized ONNX models (60 nested repeated scalar-polynomial
function definitions with intentionally colliding temporary names, 60
Concat models with default or overriding integer reference attributes)
passed independently generated exact I64 geometry/index calculations
and actual ORT on identical serialized model and fixture bytes. 3,465
output scalars bit-exact in both native and actual ORT execution, with
output shape checks. Further native cases verify domain/overload dispatch,
unknown domain/overload rejection, and multiple formal output bindings.
Existing recursive definition, version mismatch, missing attrs, unknown
SSA identifiers, duplicate definitions and expansion cap tests passed.
Total focused test binary 5/5 passed. The domain/version/overload guards
use the native importer and are not asserted to reproduce all ORT-specific
admission behavior. Dynamic graph-valued/optional formal attrs and arbitrary
functions outside declared primitive subset remain explicit unsupported.

Reproduce via `crates/aixr-onnx/tests/reference/run_function_ort.sh`
with `ORT_HOME` set to the pinned official distribution. The script
builds the independent existing C API adapter, not an Aixr-linked
oracle; unconfigured normal tests only run independent native checks.
No whole-framework ONNX parity claim.
