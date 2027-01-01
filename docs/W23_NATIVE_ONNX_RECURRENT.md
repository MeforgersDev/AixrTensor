# Native ONNX GRU and LSTM lowering

The typed importer lowers recurrent operations into concrete native tensor
graph slices, matrix products, activations, elementwise arithmetic and
selected carries. Standard ONNX GRU order z/r/h includes both reset-before
and linear_before_reset equations. LSTM order i/o/f/c includes optional
peephole weights, initial cell/hidden state, optional biases, input-forget
coupling and per-activation clipping. Supported simple activation names
are Sigmoid, Tanh, Relu and Softplus; parameterized activation alpha/beta
and other activation families remain explicitly unsupported.

Supports layout 0 and opset>=14 layout 1, forward/reverse and bidirectional
time traversal, independent batch sequence lengths and optional named
outputs Y, Y_h, Y_c (including omitted first Y). Valid tail positions
are zero-filled for ONNX sequence output; final state retains the last
valid carry. Sequence_lens must be rank-one I32 metadata, provided as
initializer or external values; runtime contents enter the exact
specialization key, out-of-range or negative lengths are rejected.
Unroll and ordinary graph limits bound generated work and logical bytes.

Scoped verification: independent scalar GRU equations with bidirectional
two-batch sequence length variation, both reset equations, F32/F64
comparisons of actual Y and Y_h, exact cache behavior and invalid length
rejection. Independent LSTM equations in batch-first layout with initial
state and peepholes, optional first output omitted, F32/F64 final
Y_h/Y_c. Optional F32 same-file ORT reference is wired through
AIXR_TYPED_DYNAMIC_ORT but not executed in this development stage.
Broader shape/gate/activation sweeps, GPU backend capability and
external ORT parity are deferred to final integrated testing.
