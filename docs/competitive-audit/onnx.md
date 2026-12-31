# Native ONNX import gaps (opset 13)

Baseline 1f0b81c0c6bb8b548da41a87a7d084a4efa3d612:
aixr-onnx accepted 20 static FLOAT/DOUBLE operations, fixed rank-one INT64
Reshape shape data, no general typed graph data. Its native AXT graph has
the eight requested kernels already but not import wiring. W15 adds eight
opset-specific import names with the following bounded contracts.

Source pins, files and actual functions inspected:
- ONNX v1.16.2 tag resolves 3bf92c03a9f27eba3bda1e5b9e63ea20ec213557,
  Apache-2.0 LICENSE read. onnx/defs/reduction/defs.cc line 25 ReduceSum
  13 uses ReduceOpDynamicAxes, onnx/defs/reduction/utils.cc lines 26-159
  ReduceOpGenerator (axes input vs attribute, bool-like flags, static
  inference, range and keepdims), onnx/defs/reduction/old.cc lines 431-440
  ReduceMax/Min/Mean/LogSumExp version 13. onnx/defs/math/defs.cc lines
  951-970 Max/Min 13 ElementwiseMultiOpDocGenerator, line 1024 onward
  Clip v13 optional scalar bounds.
- ONNX Runtime v1.22.0 f217402897f40ebba457e2421bc0a4702771968e, MIT
  (LICENSE and actual official binary GIT_COMMIT_ID verified).
  onnxruntime/core/providers/cpu/reduction/reduction_ops.cc
  FastReduce shape preparation at 652-719, CommonFastReduceCopy 748,
  versioned kernel registrations 170/211/273 etc.; ReduceLogSumExp<T>::Compute
  1018 (two-loop), ReduceMax<T>::Compute 1024, ReduceMean<T>::Compute
  1030, ReduceMin<T>::Compute 1036, ReduceSum<T>::Compute 1048 (one-loop).
  onnxruntime/core/providers/cpu/math/clip.cc Clip::ComputeImpl:
  finite dtype extrema defaults and scalar bound checks; Clip::Compute
  passes optional min/max tensors to typed CPU dispatch.
  onnxruntime/core/providers/cpu/math/element_wise_ops.cc
  Max_8::Compute (983), Min_8::Compute (917) and opset-13 registrations
  341/347 implement multi-input typed extrema; W15 imports only binary.
- No source copied. Independent native importer fixture executed with
  the actual official ORT CPU build (graph optimization disabled), not
  provider emulation. Package SHA256
  8344d55f93d5bc5021ce342db50f62079daf39aaafb5d311a451846228be49b3.

S localized wiring; M module/API with semantic/shape validation and tests;
L multiple subsystem integration; XL compiler/runtime-wide. Intensity
is an engineering scope rank, not estimated hours or percent completion.
P0 correctness, P1 expanded actionable capability, P2 broad coverage.

| ID / independently ranked capability | W14 baseline | W15 result and remaining gap | Priority / intensity | Acceptance |
|---|---|---|---|---|
| ONX01 ReduceSum-13 | Native AXT Sum with axes as attrs; no import | Implemented fixed rank-one INT64 axes input, omission and explicit empty placeholder, empty tensor, noop_with_empty_axes flag and keepdims default; old axes attribute rejected. Dynamic axes remain absent. | P0 M, dynamic P1 L | actual graph sum, scalar, negative/duplicate axes, noop/default, zero identity, malformed and limits; actual ORT matched nonempty |
| ONX02 ReduceMean-13 | Native Mean only | Implemented axes INTS attr default/all/negative, keepdims; undefined nonempty output over empty lanes rejected | P0 M bounded complete | shape/dtype and independent arithmetic, mean fixture, empty output vacuity, wrong-opset axes-input rejection |
| ONX03 ReduceMax-13 | Native max reduction only, empty nonzero-output lanes invalid | Implemented attrs, scalar, multi-axis; explicit unsupported ONNX empty-axis identity where native max cannot represent it | P0 M; empty identity support M | finite max/shape/extreme and errors, negative rank, no false empty identity; actual ORT nonempty |
| ONX04 ReduceMin-13 | Native min reduction only | Implemented analogous attrs; explicit unsupported empty lanes with nonempty outputs | P0 M; empty identity support M | same native/ORT shape + min value, zero output and duplicate axis checks |
| ONX05 ReduceLogSumExp-13 | Native stable two-pass LSE | Implemented attrs/default/scalar and multi-axis, native stable finite and empty identity -Inf | P0 M bounded complete | independent stable formula, huge finite input, empty spec identity; actual ORT nonempty |
| ONX06 Clip-13 | Native clamp attrs; no import | Implemented same-dtype constant scalar optional bounds, placeholders, finite dtype defaults. Runtime/external bound tensors and reversed bounds rejected rather than silently altered. | P0 M; dynamic bound graph P1 M | actual native exact clipping and ORT, default infinities, invalid non-scalar/type/NaN/reversed bounds, static graph limits |
| ONX07 Max-13 | Native binary Maximum with broadcast | Implemented literal binary ONNX subset; arbitrary variadic and single operand remaining unsupported | P1 S; variadic lowering M | exact same-type multidirectional broadcasting/shape and native-oracle/ORT finite values, invalid arity rejection |
| ONX08 Min-13 | Native binary Minimum with broadcast | Implemented analogous binary subset; variadic/single missing | P1 S; variadic lowering M | independent finite min values and actual ORT, type and arity validation |

Additional larger dependencies for later coordination (not claimed
implemented): typed ONNX INT/Bool and I64 Gather indices, native importer
to common typed graph (L); shape-symbolic specialization/axes input
runtime values (L); ONNX opset version dispatch including 18 changed
reduction signatures and 17 LayerNormalization (L); subgraphs, loop/control
flow and local functions (XL); multi-output op IDs/layout/producer checks
(L); supported sparse/external weight format with authorized paths and
size validation (L); full variadic reductions/extrema/compositional
operators such as ReduceL1/L2/Prod/SumSquare/LogSum (M to L).
