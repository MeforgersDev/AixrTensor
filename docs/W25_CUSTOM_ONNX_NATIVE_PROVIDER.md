# Caller-registered native C ONNX operation
R22-DEP02 bounded completion. `external_provider::compile_custom_onnx`
first checks caller-owned custom key/domain/version/shape/dtype handles
via the strict ONNX registry, specializes the checked graph and compiles
against an explicitly caller-registered native provider Lease. Metadata
does not load code. All operations are exclusively native C provider
dispatches; no Rust host fallback. A plan retains its model and exact
schema grants, rechecks them on each execution, and separately checks
the native lease/property epoch. Revoking a schema makes existing
external ONNX plans stale. Invalid attributes, undeclared grants,
wrong opset and malformed payload reject.

Actual test on seven identical serialized ONNX custom-domain fixtures
(1/3/7/31/67/128/257 elements), native shared C provider compiled from the
project fixture, compared 494 F32 values bit-exact against independent
math and 494 bit-exact against an independently implemented custom kernel
registered with the real official ONNX Runtime 1.22.0 C API distribution,
commit f217402897f40ebba457e2421bc0a4702771968e (MIT).
The reference runner receives precisely the same model bytes. It registers
its own `OrtCustomOpDomain` using `CustomOpDomain_Add` and
`AddCustomOpDomain`, not the native Aixr library. C reference computes
square plus input directly. Reference source path:
`include/onnxruntime/core/session/onnxruntime_c_api.h` at the pinned
ORT commit. This does not claim general arbitrary binary plugin ABI or
unbounded dynamic schemas; the original native provider's manifest and
bounded primitive capabilities remain mandatory. Linux actual shared
library execution, Windows not run. Reproduce with
`tests/reference/run_custom_onnx_ort.sh` and official ORT_HOME.
