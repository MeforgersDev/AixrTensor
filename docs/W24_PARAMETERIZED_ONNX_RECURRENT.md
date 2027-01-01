# Native ONNX parameterized recurrent activations

The native GRU and LSTM tensor graph lowerings now execute the complete
recurrent activation list: Affine, Relu, LeakyRelu, ThresholdedRelu, Tanh,
ScaledTanh, Sigmoid, HardSigmoid, Elu, Softsign, Softplus. Parameterized
activations are composed from ordinary typed native scalar/broadcast binary,
compare/select and unary nodes. Each GRU/LSTM recurrent step still runs native
matrix multiplication and gate/state equations, not host execution.

Packed and unpacked ONNX FLOATS AttributeProto payloads now have strict
wire/kind/length validation and cannot be silently mixed into another
attribute kind. Finite compact activation_alpha/activation_beta vectors are
consumed only for functions using that parameter, in activation order across
directions. Defaults mirror the pinned ORT recurrent implementation (including
0.01 LeakyRelu, 0.2/0.5 HardSigmoid, 1 Elu and zero for unspecified parameter
defaults without a registered special case); excess entries reject frankly.
Source reference: Microsoft ONNX Runtime MIT v1.22.0 commit
f217402897f40ebba457e2421bc0a4702771968e,
`onnxruntime/core/providers/cpu/rnn/rnn_helpers.cc`, SHA256
a47f245fd0fde10b54a8123890c457fcfe43f784c3bdffef0322441276b819c2,
`NameToArgUsageMap`, `NormalizeActivationArgumentAndGetAlphaBetaCount`,
`ActivationFuncs::ActivationFuncs`. No source code copied.

Actual scoped checks: 44 GRU runs across F32/F64 with all 11 candidate
activations and either Sigmoid or HardSigmoid gate function; 220 independent
recurrence scalar components. 22 exact same-file F32 ORT comparisons,
110 components within established 2e-6 tolerance. Additional two F32/F64 LSTM
runs combine compact HardSigmoid/ScaledTanh/Softsign parameters with initial
states and all outputs (12 independent scalar components, six F32 actual
same-file ORT components within tolerance). Native layout1 remains
independently tested in the previous milestone, with actual ORT CPU layout1
rejection and equivalent layout0 qualification in the sequence report.
Scoped tests and strict crate Clippy passed. No whole-workspace test sweep or
GPU/hardware compatibility claim.

Set AIXR_TYPED_DYNAMIC_ORT to the pinned official compiled C comparator and
run `cargo test -p aixr-onnx --locked --test typed_dynamic w24_parameterized -- --nocapture`.
