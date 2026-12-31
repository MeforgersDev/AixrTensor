# Independent native ORT fixture

ONNX Runtime 1.22.0, upstream commit
`f217402897f40ebba457e2421bc0a4702771968e` (MIT).
Source header https://github.com/microsoft/onnxruntime/blob/f217402897f40ebba457e2421bc0a4702771968e/include/onnxruntime/core/session/onnxruntime_c_api.h
contains CreateSessionFromArray, Run, CreateTensorWithDataAsOrtValue,
GetTensorMutableData, GetTensorTypeAndShape and GetTensorElementType.
Official native Linux x64 1.22.0 release archive SHA256
`8344d55f93d5bc5021ce342db50f62079daf39aaafb5d311a451846228be49b3`.

The independent C test authors a minimal ONNX protobuf model with Add and
Greater nodes, opset 13, I64 [2,2] A/B tensors, I64 sum and BOOL comparison
outputs. Executes actual ORT CPU Run with native inputs, compares all 8
output elements byte-for-byte versus actual Aixr C typed JSON graph and
independent literal golden:
sum [9007199254740994,1,-7,9223372036854775807], mask [1,0,1,1].
Both fixture model and reference protobuf helpers are project-native test
code, not vendor code. This compares safe-range integer addition and
comparison only. ORT integer overflow/cast rules, operators, provider
support, memory semantics, performance and complete API compatibility
are not claimed equivalent.
