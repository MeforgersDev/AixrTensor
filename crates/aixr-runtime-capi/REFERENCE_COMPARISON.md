# Async C runtime reference

Official ONNX Runtime v1.22.0, exact source commit
[f217402897f40ebba457e2421bc0a4702771968e](https://github.com/microsoft/onnxruntime/tree/f217402897f40ebba457e2421bc0a4702771968e).
[MIT license](https://github.com/microsoft/onnxruntime/blob/f217402897f40ebba457e2421bc0a4702771968e/LICENSE),
checked-out SHA-256:
`2f07c72751aed99790b8a4869cf2311df85a860b22ded05fa22803587a48922c`.

Inspected actual reference files:
- [onnxruntime_c_api.h](https://github.com/microsoft/onnxruntime/blob/f217402897f40ebba457e2421bc0a4702771968e/include/onnxruntime/core/session/onnxruntime_c_api.h)
  792–799 RunAsyncCallbackFn output/error contract; 1374–1384
  RunOptionsSetTerminate/UnsetTerminate; 4504–4529 RunAsync session-owned
  intra-op thread pool, caller-owned input arrays/output values, callback.
- [onnxruntime_c_api.cc](https://github.com/microsoft/onnxruntime/blob/f217402897f40ebba457e2421bc0a4702771968e/onnxruntime/core/session/onnxruntime_c_api.cc)
  839–863 RunAsync wrapper forwards input/output spans and callback to
  native InferenceSession::RunAsync.
- Ort CreateSessionFromArray/OrtValue ownership functions in same official
  header, as previously recorded in the synchronous graph C API comparison.

| Capability | AixrTensor native async C ABI | ORT C session reference |
|---|---|---|
| Async scheduling | Native Aixr runtime bounded worker queue, session/job protocol | RunAsync on session intra-op thread pool |
| Completion | Poll/wait terminal job records + explicit result token | RunAsyncCallbackFn with output OrtValue pointers and status |
| Lifetime | Owned graph/input staging, taken result retains pooled output after session/runtime release | Caller keeps input/output arrays alive, releases each output OrtValue |
| Cancel | Actual queued cancellation; running cooperative graph-boundary cancellation | RunOptionsSetTerminate/UnsetTerminate (different execution termination contract) |
| Device/backend | Explicit registered CPU only | ORT supports multiple execution providers, not qualified here |
| Limits | Native host admission, configured graph/worker/event limits and bridge descriptor/accounting caps | Different session options, allocators and thread pools |
| Numerical comparison | Actual asynchronous native CPU F32 Add and MatMul | Actual RunAsync CPU equivalent ONNX graph |

Optional actual/reference binary:
[onnxruntime-linux-x64-1.22.0.tgz](https://github.com/microsoft/onnxruntime/releases/download/v1.22.0/onnxruntime-linux-x64-1.22.0.tgz),
official release archive SHA-256
`8344d55f93d5bc5021ce342db50f62079daf39aaafb5d311a451846228be49b3`.
Our original minimal ONNX fixture is built using the wire-format generator
from earlier C API test; it invokes actual OrtApi RunAsync (two intra-op
threads), waits with a pthread condition variable for the real native
callback and checks all eight Add/MatMul output values against the actual
Aixr native async C session and separate golden outputs. No upstream source
or binaries are distributed with this package.

Only the matched numerical values for the explicit fixture are qualified,
not comparative speed, cancellation semantics, full asynchronous provider
coverage, binary compatibility or real GPU performance.
