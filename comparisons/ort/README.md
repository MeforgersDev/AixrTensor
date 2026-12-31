# Optional native ONNX Runtime CPU MatMul comparison

Build the native AixrTensor C ABI and link the standalone fixture with
the official Linux x86-64 ONNX Runtime CPU release. Tested reference:
v1.22.0, binary commit `f217402897f40ebba457e2421bc0a4702771968e`, MIT.
The official release archive is
[onnxruntime-linux-x64-1.22.0.tgz](https://github.com/microsoft/onnxruntime/releases/download/v1.22.0/onnxruntime-linux-x64-1.22.0.tgz)
(SHA-256 `8344d55f93d5bc5021ce342db50f62079daf39aaafb5d311a451846228be49b3`).
Extract separately; no upstream binaries or source are vendored.

~~~sh
ORT_HOME=/absolute/path/onnxruntime-linux-x64-1.22.0 sh comparisons/ort/run.sh
ORT_HOME=/absolute/path/onnxruntime-linux-x64-1.22.0 sh comparisons/ort/run.sh --benchmark
~~~

The authored C fixture builds a wire-format MatMul model, supplies the
same bounded dyadic values and dimensions to both native C APIs, and
checks shape, dtype and values against independent F64 arithmetic and
each other **before** timing. Seven rectangular shapes in each of F32
and F64, seed 1 and 2, absolute/relative tolerances identical to the
optional Candle comparison. Reference source reviewed:
[matmul.cc, MatMul<T>::Compute and MatMul<float>::Compute](https://github.com/microsoft/onnxruntime/blob/f217402897f40ebba457e2421bc0a4702771968e/onnxruntime/core/providers/cpu/math/matmul.cc).
ORT uses MLAS batch GEMM; no upstream implementation is used by AixrTensor.

Timing includes the synchronous public API operation, output creation
and any internal work; prebuilt inputs/session creation and output
release are not timed. Five warmups, 31 alternating samples, median and
nearest-rank p95, raw nanoseconds and logical payload bytes. No
accelerator transfer; logical input/output bytes are **not** peak memory
or allocator footprint. Native C ABI core path is not the optional
optimized GEMM engine. Shared-host contention and different allocation
strategies prevent interpreting ratios as general application speedups.

W14 measured actual official ORT 1.22.0 on the same shared AMD EPYC host:
14/14 shapes/dtypes passed, maximum difference against native 7.62939453125e-6,
F64 exact in all seven cases. F32 257×251×259 median/p95 core C ABI
7.658/35.970 ms, ORT 0.458/0.684 ms. See
[raw samples and per-case accuracy](../results/w14-ort.txt).
