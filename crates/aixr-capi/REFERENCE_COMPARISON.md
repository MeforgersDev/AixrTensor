# C ABI comparison scope

This is a deliberately narrow, independently implemented native C ABI. The
following references were checked out/read from upstream; source findings are
not execution parity. No reference implementation source or binaries are
included in this crate.

## Pinned source evidence

### ggml (llama.cpp embedded copy)
- Repository: https://github.com/ggml-org/llama.cpp
- Exact commit: `7b4e98e2c4df963fdcaed2dacd6cbd200a3d1ed1`; ggml 1.4.0.
- [MIT LICENSE](https://github.com/ggml-org/llama.cpp/blob/7b4e98e2c4df963fdcaed2dacd6cbd200a3d1ed1/LICENSE).
  Checked-out license SHA-256:
  `94f29bbed6a22c35b992c5c6ebf0e7c92f13b836b90f36f461c9cf2f0f1d010d`.
- [ggml/include/ggml.h](https://github.com/ggml-org/llama.cpp/blob/7b4e98e2c4df963fdcaed2dacd6cbd200a3d1ed1/ggml/include/ggml.h):
  context params/structs around 513; tensor counts/types 592–599;
  `ggml_init`, `ggml_free` 658–660; `ggml_new_tensor` 687;
  `ggml_dup_tensor`, `ggml_view_tensor` 721–722; typed raw data accessor 736;
  `ggml_add` 762; `ggml_mul_mat` 1340; reshape/view/permute/transpose
  1522–1591; graph construction 2783–2800.
- [ggml/src/ggml.c](https://github.com/ggml-org/llama.cpp/blob/7b4e98e2c4df963fdcaed2dacd6cbd200a3d1ed1/ggml/src/ggml.c):
  context ownership 1654/1707; tensor allocation implementation 1833;
  shared view 2049; add 2156; mul_mat 3436; reshape and views 3885/3965;
  permute 4034, transpose 4090.
- [ggml/include/ggml-cpu.h](https://github.com/ggml-org/llama.cpp/blob/7b4e98e2c4df963fdcaed2dacd6cbd200a3d1ed1/ggml/include/ggml-cpu.h):
  CPU graph compute with context 74, backend initialization 132.
- [ggml/src/ggml-cpu/ggml-cpu.c](https://github.com/ggml-org/llama.cpp/blob/7b4e98e2c4df963fdcaed2dacd6cbd200a3d1ed1/ggml/src/ggml-cpu/ggml-cpu.c):
  matrix multiplication execution 1361, graph compute with context 3673.
- The C comparison fixture explicitly transposes the conventional right input
  and orders operands to match ggml's documented row-dot-product contract,
  rather than assuming identical matrix memory semantics.

### ONNX Runtime
- Repository: https://github.com/microsoft/onnxruntime
- Tag `v1.22.0`, exact peeled source commit
  `f217402897f40ebba457e2421bc0a4702771968e`.
- [MIT LICENSE](https://github.com/microsoft/onnxruntime/blob/f217402897f40ebba457e2421bc0a4702771968e/LICENSE).
  Checked-out license SHA-256:
  `2f07c72751aed99790b8a4869cf2311df85a860b22ded05fa22803587a48922c`.
- [include/onnxruntime/core/session/onnxruntime_c_api.h](https://github.com/microsoft/onnxruntime/blob/f217402897f40ebba457e2421bc0a4702771968e/include/onnxruntime/core/session/onnxruntime_c_api.h):
  `CreateSessionFromArray` 916, `Run` 938, owned `CreateTensorAsOrtValue`
  1402, caller-owned `CreateTensorWithDataAsOrtValue` 1422,
  `GetTensorMutableData` 1445, shape/type queries 1554–1619, `ReleaseValue` 1976.
- [onnxruntime/core/session/onnxruntime_c_api.cc](https://github.com/microsoft/onnxruntime/blob/f217402897f40ebba457e2421bc0a4702771968e/onnxruntime/core/session/onnxruntime_c_api.cc):
  borrowed tensor 260, owned tensor 286, session-from-array 733, inference Run
  794, mutable data 1079.
- [onnxruntime/core/framework/tensor_type_and_shape.cc](https://github.com/microsoft/onnxruntime/blob/f217402897f40ebba457e2421bc0a4702771968e/onnxruntime/core/framework/tensor_type_and_shape.cc):
  dimensions count 83, dimensions 89, elements 127, tensor type and shape 262.
- Native official CPU release asset:
  [onnxruntime-linux-x64-1.22.0.tgz](https://github.com/microsoft/onnxruntime/releases/download/v1.22.0/onnxruntime-linux-x64-1.22.0.tgz),
  downloaded SHA-256
  `8344d55f93d5bc5021ce342db50f62079daf39aaafb5d311a451846228be49b3`.
  Executed `OrtGetApiBase()->GetVersionString()` returned 1.22.0. This is
  release-binary execution, not a local rebuild of every upstream source file.

## Capability matrix (not binary/API compatibility)

| Feature | AixrTensor C ABI | ggml C API source | ONNX Runtime C API source |
|---|---|---|---|
| Tensor ownership | Nonzero disjoint integer context/tensor tokens; copied inputs; retained immutable aliases | Context arena, pointer tensor/graph structs; context frees allocations | Opaque pointer OrtValue; allocator-owned or caller-owned data; ReleaseValue |
| Stale/wrong context token check | Explicit checked registry; native C and Rust negative tests | Different pointer lifetime contract; no equivalence claim | Different opaque pointer lifetime contract; no equivalence claim |
| Typed dense read/write | F32/F64 exact typed copy read, explicit cast; construction fills/copies owned bytes | Typed data and backend data-access helpers; numerous types | Typed tensor values including many supported element types; mutable buffer access |
| Raw/borrowed external storage | Not implemented; no raw internal pointer exposed | Tensor/context/data and backend interfaces allow direct buffer access | Borrowed data and mutable data explicitly supported |
| Shape/stride/view | Checked row-major dimensions and element strides, rank-zero/empty, immutable reshape/transpose/permute/slice/broadcast | ggml tensor uses ne/nb and its own axis/storage conventions; views supported | Shape/type query; not treated as equivalent general strided-view API |
| Eager add/matmul | Actual native F32/F64; broadcast and batch/vector math | Constructs graph nodes for CPU/backend graph compute; matrix axis conventions differ | Inference via graph/session Run; not an equivalent standalone eager Add/MatMul call |
| C reduction/unary subset | Native ReLU/neg/abs/exp/log/sqrt/sum/mean/softmax | Broad graph operator coverage; not compared exhaustively | Broad ONNX operator/model inference coverage; not compared exhaustively |
| Error/status | Explicit i32 statuses, thread-local caller-buffer error text, unwind containment, logical quota | Assertions/abort, graph statuses and backend-specific error conventions; not globally equivalent | OrtStatus object-returning API and ReleaseStatus |
| Model/session C inference | Not implemented in this crate | Tensor graph/backend execution | CreateSessionFromArray, Run, providers |
| GPU/quantization/training C ABI | Not implemented | Broader backend, quantized and graph capabilities in source | Broader provider, types and optional training integrations |
| Executable reference scope | Actual native 2x2 F32 Add and MatMul, C handle/view/ownership and resource tests | Actual matched 2x2 native CPU fixture built from pinned source | Actual matched 2x2 Add/MatMul using ONNX model and C session Run |

Only the executable intersection above can be called numerical parity for
that input. No performance, broader operation, provider, backend, training or
physical GPU equivalence is claimed.

## Executed reference fixture result

Both optional native C comparisons were actually compiled with GCC 14.2.0 and
executed against the final optimized AixrTensor shared C library:

```text
ONNX Runtime version 1.22.0
ONNX Runtime native CPU C == AixrTensor C == golden: add=[6,8,10,12] matmul=[19,22,43,50]
ggml native CPU == AixrTensor C == golden: add=[6,8,10,12] matmul=[19,22,43,50]
```

Both programs exited zero. Each compares all eight scalar F32 values against
the independent integer-valued golden result and the native AixrTensor C ABI
with absolute tolerance 1e-6. The ggml target was compiled locally from the
pinned source through the llama.cpp parent CMake project, Release CPU-only,
`GGML_NATIVE=OFF`, `GGML_OPENMP=OFF`, `GGML_BLAS=OFF`, CUDA/Vulkan/Metal
disabled, one graph compute thread. CMake 3.31.6 archive SHA-256:
`5a1133ff103c71eb5120e2cc3de922733e7d8a26a98ae716397e8676adb367bf`.
The ONNX model was encoded in our own C fixture as a small protobuf message, and
executed through native CreateSessionFromArray/Run with one intra/inter-op
thread. No reference source, model, dependency or binary is distributed with
this package.

Verification of our C ABI: 11 Rust tests passed in debug and optimized release;
strict Clippy all-targets with warnings denied passed; separate C11 harness
compiled with -Wall -Wextra -Wpedantic -Werror and passed in debug and optimized
release. The declared 41 Aixr C functions match exactly the dynamic library's
41 exported aixr_ symbols (Linux nm verification). These are correctness
checks, not performance benchmarks, and do not qualify a Windows artifact.
