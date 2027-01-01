# Resident numeric TopK

The typed Vulkan backend now computes paired selected values and I64 original
axis indices from a resident numeric tensor. It supports F32/F64 and signed
and unsigned 8/16/32/64-bit numeric storage available in the typed backend.
The stable merge pass compares exact raw IEEE or integer keys; it keeps NaNs
after ordered values, treats signed zeros as equal specifically for TopK and
retains the lower original index for equal keys. Existing F32 argsort still
distinguishes signed-zero ordering. A separate native packed selector writes
each output word exactly once. Output tensors preserve the original numeric
storage and only the selected-axis length; permutation planes are temporary.
No CPU sorting, integer-to-float approximation, host index decoding or device
payload transfer occurs inside the resident entrypoint.

Shape, numeric dtype, axis, K, packed word indexing, descriptor/dispatch
limits and the complete permutation workspace are checked before work.
Returning sorted results also satisfies the ONNX unsorted output contract.
The standalone ONNX route snapshots dynamic host K via the checked
specialization key; no CPU numerical graph executes. It validates both named
output shapes and dtypes before upload. General graph lowering and physical
GPU qualification remain separate from this single-node bridge.

Scoped Mesa software-Vulkan development evidence: 180 native typed cases,
7,960 exact paired value/index scalars, including all ten numeric types,
signed zeros, NaN bits and infinity; old argsort tests 2/2 passed. Actual
standalone ONNX dynamic K, five admitted dtypes and sorted=false: 60 cases,
2,420 paired exact independent scalar comparisons. The full integrated
suite is deferred until the feature-development phase concludes.
