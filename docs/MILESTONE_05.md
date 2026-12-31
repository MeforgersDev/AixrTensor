# Native model format, ABI, formula and reference comparisons

The native workspace now includes checked GGUF parsing, iterative numerical
operators, a strict packed graph dialect, an actual C ABI, a typed expression
compiler and UUID-checked Vulkan graph dispatch. Optional reference runners
do not participate in the native engine.

## Integrated conformance

The native workspace passed 432 default-configuration tests and 446
all-feature regular tests; 39 separately executed real software Vulkan
tests passed (28 backend, seven graph, four runtime). Strict Clippy ran in
both configurations. The device adapter was Mesa llvmpipe, not a physical
GPU. The earlier default-only lint failure was fixed by compile-time feature
gating and the correction's hosted CI completed successfully.

| Actual external comparison | Evidence and precise scope |
|---|---|
| Candle CPU | 48 contiguous/transposed F32/F64 cases, matmul/bias/ReLU/softmax; maximum abs difference 5.483627319336e-6 vs Candle, 9.536743164062e-6 vs independent F64 oracle. Four one-thread warm timing fixtures: Candle was 2.3–3.1× faster than optimized native matmul. |
| ggml GGUF parser and decode | Same metadata-only BERT vocabulary GGUF, 5 matching parser fields; 64/64 decoded F32 bits exact for one Q4_0 and one Q8_0 block. |
| ggml packed dot | Exact same representable numerical input, differently encoded formats: -4.375 both; actual upstream generic dot compiled. This does not compare a full ggml graph. |
| LAPACK reference | Actual system DSYEV/DGESV on n=3,11,29,63 F64 SPD inputs: max eig abs difference 1.279e-13 and max solution abs difference 1.232e-14. Inspected source revision is separate from the system binary. |
| ggml and ONNX Runtime CPU | Independent native C calls on the same 2×2 F32 Add and MatMul inputs matched Aixr C ABI and golden output exactly. Linux 41 ABI exports matched the header. Broader C API parity not claimed. |
| MLIR/tinygrad | Pinned source-only comparison of CSE and expression interning; native CSE 9→5 instructions, 1,000 exact output rows plus independent formulas and first-order derivative checks. External compiler execution NOT_RUN. |

Details, exact source pointers, licenses, test fixtures and reproducibility
are collected in [REFERENCE_PARITY.md](REFERENCE_PARITY.md) and each crate.

## Device/runtime scope

Strict Vulkan expected ordinal/UUID matching now occurs on the actual
enumerated native handle used for logical-device creation. A mismatched
UUID fails before compute dispatch; post-dispatch checks remain. Backend
executor clones share the same device context and resident buffers.
Per-job graph contexts still deliberately have independent counters;
persistent graph execution and physical adapter qualification remain
separate work.

The new packed graph fixture has two resident layers plus ReLU/Add with
output [24,4,15,-5] and independent F64 agreement. Eight dispatches include
four finite-check flag kernels. 48 upload bytes include 24 packed-weight
bytes; 32 downloaded bytes include 16 output and 16 flag bytes. No hidden
dense packed-weight expansion or CPU fallback was used.

Native decoder compatibility, arbitrary model formats, arbitrary operator
semantics, general JIT, GPU training, distributed and physical GPU
performance are not established by these tests.
