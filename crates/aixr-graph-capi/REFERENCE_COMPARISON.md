# Native C session comparison

ONNX Runtime source pinned to [v1.22.0, commit
f217402897f40ebba457e2421bc0a4702771968e](https://github.com/microsoft/onnxruntime/tree/f217402897f40ebba457e2421bc0a4702771968e).
The official source license is
[MIT](https://github.com/microsoft/onnxruntime/blob/f217402897f40ebba457e2421bc0a4702771968e/LICENSE);
checked-out license SHA-256
`2f07c72751aed99790b8a4869cf2311df85a860b22ded05fa22803587a48922c`.

Actual source contracts inspected:
- [onnxruntime_c_api.h](https://github.com/microsoft/onnxruntime/blob/f217402897f40ebba457e2421bc0a4702771968e/include/onnxruntime/core/session/onnxruntime_c_api.h):
  `CreateEnv` 849; `CreateSessionFromArray` 916; `Run` 938;
  `CreateSessionOptions` 963; `CreateTensorAsOrtValue` 1402,
  caller-buffer `CreateTensorWithDataAsOrtValue` 1422; `GetTensorMutableData`
  1445; type/shape accessors 1554–1619; `ReleaseValue` 1976.
- [onnxruntime_c_api.cc](https://github.com/microsoft/onnxruntime/blob/f217402897f40ebba457e2421bc0a4702771968e/onnxruntime/core/session/onnxruntime_c_api.cc):
  `OrtApis::CreateTensorWithDataAsOrtValue` 260,
  `CreateTensorAsOrtValue` 286, `CreateSessionFromArray` 733,
  `Run` 794, `GetTensorMutableData` 1079.
- [tensor_type_and_shape.cc](https://github.com/microsoft/onnxruntime/blob/f217402897f40ebba457e2421bc0a4702771968e/onnxruntime/core/framework/tensor_type_and_shape.cc):
  `GetDimensionsCount` 83, `GetDimensions` 89, `GetTensorShapeElementCount` 127,
  `GetTensorTypeAndShape` 262.

| Capability | AixrTensor graph C ABI | ORT C session API |
|---|---|---|
| Session input | Bounded native Aixr graph JSON and optional JSON/SafeTensors immutable weights | ONNX model from file/array, session options |
| Session execution | Explicit native CPU synchronous graph dispatch | Run with C tensor values, multiple registered providers |
| Ownership | Distinct integer registry tokens, owned result tensor set, copy reads and serialized output | Opaque OrtSession/OrtValue pointers; allocator and caller-owned tensor options |
| Error contract | Numeric status and thread-local error string copy | OrtStatus object; error query and release |
| Runtime input validation | Required declarations and exact dtype/shape; no runtime replacement of session weight | ONNX model input names/type/shape binding |
| Metadata | Input/output port names, dtype, shape and logical bytes | OrtTensorTypeAndShapeInfo and session input/output type/name accessors |
| Resource controls | Bounded native parser, graph estimates, result/trace serialization, registry and inflight quotas; no physical RSS claim | ORT session/config/allocator/provider facilities; not treated as equivalent limits |
| Graph/operator/provider coverage | Supported native graph CPU subset | Broader ONNX model/execution provider ecosystem |
| Executable comparison scope | F32 2x2 Add and MatMul actual graph session | Same F32 2x2 Add and MatMul in minimal ONNX model, CPU session |

The optional reference harness uses the official
[CPU release binary 1.22.0](https://github.com/microsoft/onnxruntime/releases/download/v1.22.0/onnxruntime-linux-x64-1.22.0.tgz),
downloaded archive SHA-256
`8344d55f93d5bc5021ce342db50f62079daf39aaafb5d311a451846228be49b3`.
Its minimal ONNX protobuf model generator is original project test code reused
from our W5 C API fixture; no upstream implementation source or binary is
vendored. The harness creates actual OrtEnv/OrtSession/OrtValues, executes
Run and checks all eight output scalars against actual Aixr graph C ABI
and separate integer-valued expected outputs with absolute tolerance 1e-6.

Only that narrow executable intersection can establish numerical parity for
those inputs. No full operator coverage, performance, API/binary compatibility,
ONNX model integration equivalence, provider or GPU parity is inferred.
