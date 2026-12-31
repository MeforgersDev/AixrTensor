# Pinned independent reference

ONNX Runtime v1.22.0, git commit
`f217402897f40ebba457e2421bc0a4702771968e`, MIT license.
Source: https://github.com/microsoft/onnxruntime/blob/f217402897f40ebba457e2421bc0a4702771968e/include/onnxruntime/core/session/onnxruntime_c_api.h
(lines 179–189 ONNX tensor dtype declarations, 1422 CreateTensorWithDataAsOrtValue,
1445 GetTensorMutableData, 1554 GetTensorElementType, 1619 GetTensorTypeAndShape).
Official native Linux x64 1.22.0 release bundle SHA256:
`8344d55f93d5bc5021ce342db50f62079daf39aaafb5d311a451846228be49b3`.
Operand fixture compares actual native typed storage: 4 values each of I32,
I64, U8, BOOL, F32 and F64; exact byte outputs include i64 values beyond
2^53, extrema, signed floating zero. ORT borrows caller-provided data in
CreateTensorWithDataAsOrtValue, while Aixr copies input and owns immutable
storage, so lifetime/mutability intentionally differ. Ort enum IDs are
not Aixr enum IDs. No ORT operator/overflow-policy equivalence claimed.

Candle pinned commit `e3e84bdddd7166561f862054a54a82fa49bde1b8`,
source `candle-core/src/dtype.rs` lines 9–19 enum and 95–105 byte sizes.
Candle supports extra dtypes (e.g. U32/I16/F16) and expresses storage width
through native type declarations. Aixr's six-dtype ABI is independent;
no source copied, no Candle execution or compatibility claim.

The Aixr C harness tests native checked/saturating/wrapping arithmetic,
precision-loss rejection, ownership, Boolean and floating operations
against independent literal values. These are Aixr-specific tested
contracts rather than third-party parity or benchmarks.
