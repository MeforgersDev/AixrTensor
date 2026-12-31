# Native graph reverse-mode differentiation

Strict training lowering for the documented 42 static graph operation names.
Validated F32/F64 graphs execute actual native Tape operations and preserve
fanout, duplicate gradient accumulation, explicit trainable input IDs and
scalar/nonscalar/multi-output seeds. Unsupported nodes, including dead
nodes, are rejected: no silent CPU oracle or foreign fallback. Vector and broadcast-batched
matrix product, layout/indexing adjoints and explicit mixed dtype casts
have bounded tested semantics.

```sh
cargo test -p aixr-graph-grad
cargo run --release -p aixr-graph-grad --example train_graph
```

Native independent central finite differences on F64 fanout/matmul/
broadcast maximum absolute error 1.355e-10. Native static regression
trained for 100 steps from MSE 11 to 4.149520576926e-20 with learned
weight 2.0 and bias 0.9999999997962963; 192-byte data-only checkpoint
resumed 60 identical steps. F32/F64 nonlinear training fixtures and
explicit checkpoint bounds also tested. Not arbitrary graph/GPU training.
See [source references](REFERENCES.md).

## Advanced lowering

Native grouped Conv2d, padded/dilated max and average pooling, and broadcast
batched masked/causal attention lower to existing native spatial/transformer
Tape primitives. Preflight checks cumulative expansion limits and rejects
unsupported semantics. Tests compare independent scalar finite differences
against lowered VJPs and separate graph inference output. Run the native
convolution regression and checkpoint continuation example:

```sh
cargo run --release -p aixr-graph-grad --example train_conv_graph
```

Affine LayerNorm/RMSNorm, maximum/minimum and scalar clamp now lower to
native Tape VJPs with explicit tie and boundary semantics, checked widened
normalization adjoints, independent finite differences and a real training
checkpoint replay. Batched matmul uses native vector promotion, transposed
contractions and reduction of gradient broadcast axes. Admission accounts
for expanded reverse gradients, not only the forward output shape.
Equal/greater remain discrete operations without gradient support; native
accelerator and higher-order graph gradients are not established.
