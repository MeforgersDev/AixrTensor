# Optional native GGML CPU MatMul comparison

The independent C fixture links the native GGML library built from
`f60c9ab38a8d62bbc237960727709361c9bbb0fe` (MIT). It is never a dependency
of the AixrTensor runtime; do not commit the external build or source.
Reviewed reference functions:
[ggml_mul_mat](https://github.com/ggml-org/ggml/blob/f60c9ab38a8d62bbc237960727709361c9bbb0fe/src/ggml.c#L3436)
and
[ggml_compute_forward_mul_mat](https://github.com/ggml-org/ggml/blob/f60c9ab38a8d62bbc237960727709361c9bbb0fe/src/ggml-cpu/ggml-cpu.c#L1361).

~~~sh
git clone https://github.com/ggml-org/ggml.git /tmp/ggml-ref
git -C /tmp/ggml-ref checkout --detach f60c9ab38a8d62bbc237960727709361c9bbb0fe
cmake -S /tmp/ggml-ref -B /tmp/ggml-build -DGGML_BUILD_TESTS=OFF -DGGML_BUILD_EXAMPLES=OFF -DGGML_NATIVE=ON -DGGML_OPENMP=OFF -DGGML_BLAS=OFF -DCMAKE_BUILD_TYPE=Release
cmake --build /tmp/ggml-build
GGML_INCLUDE=/tmp/ggml-ref/include GGML_LIB=/tmp/ggml-build/src sh comparisons/ggml/run.sh --benchmark
~~~

Seven F32 rectangular shapes, exact same seed 1/2 dyadic input values as
the ORT and Candle timed workloads. The right operand is transposed into
GGML's contiguous row-dot layout outside timing. Output shape/type and
values checked against independent F64 dot products and the AixrTensor
native C result at abs 3e-5 + rel 2e-5 before timing.

GGML optional benchmark reports *persistent preallocated graph compute*
only, with one thread, five warmups and 31 samples. Work-buffer bytes
are the reported actual plan allocation, input/output bytes are logical
payload, no accelerator transfer. This scope is deliberately not ranked
against allocation-inclusive C ABI or Candle timings. No F64 MatMul
claim, no quantized/physical GPU or production model claim.

W14 measured pinned actual GGML CPU build: 7/7 F32 shapes passed, maximum
difference against AixrTensor 7.62939453125e-6. For the 257×251×259 shape,
persistent graph compute median/p95 3.236/6.680 ms and plan work buffer
0 bytes; graph arena storage is not captured by that work-buffer count.
See [raw samples and per-case accuracy](../results/w14-ggml.txt).
