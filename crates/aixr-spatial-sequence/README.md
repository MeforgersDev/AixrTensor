# Native spatial and sequence operators

CPU first-order differentiable grouped/dilated Conv1d and Conv2d, unfold,
max/average pooling, GRU and LSTM length-mask unrolling. The convolution
implementation materializes bounded patches and uses native tensor operations;
there is no fused device kernel or FFT speed claim. Work and patch bounds,
shape validation and explicit masks constrain the supported operations.

```sh
cargo test --locked -p aixr-spatial-sequence
cargo run --release --locked -p aixr-spatial-sequence --example train_spatial_sequence
```

Conformance includes exact overlap/pooling and length-mask cases, independent
scalar spatial references, finite differences for grouped/asymmetric/dilated
strided convolution and input/weight/state/bias gradients for GRU and LSTM.
The native synthetic convolution kernel-identification and GRU context
training examples demonstrate convergence, not full-model qualification.
