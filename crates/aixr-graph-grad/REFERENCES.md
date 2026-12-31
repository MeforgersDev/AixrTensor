# Static graph reverse-mode integration

## Source-only reference

PyTorch commit `f2e53d14a867e50cca386b5723c83f0b75d1e36f`,
[torch/csrc/autograd/engine.cpp](https://github.com/pytorch/pytorch/blob/f2e53d14a867e50cca386b5723c83f0b75d1e36f/torch/csrc/autograd/engine.cpp),
blob `5439df6dcb13d7963919d5d8b2965a236198a24f`.
Inspected Engine::evaluate_function (1224, specifically edge processing at
1333–1405) and Engine::compute_dependencies (1419–1492): reverse execution
awaits dependencies and accumulates gradient inputs per next edge before the
consumer executes. BSD-style upstream
[LICENSE](https://github.com/pytorch/pytorch/blob/f2e53d14a867e50cca386b5723c83f0b75d1e36f/LICENSE),
blob `448672ca7e14f646a119f4979ed487d65141fc8b`.
This is source inspection only, no copied code or third-party execution.

## Scope

Graph schema and static shape/layout validation come from aixr-graph.
Native CPU Tape implements the actual forward and VJPs; the complete
declared graph is preflighted, including dead nodes. Explicit external
trainable input IDs are required; inline constants cannot become parameters.
F32/F64 and mixed promotion as in the core, rank-two matmul only. 33
directly mapped operations: arithmetic (including rank2 matmul), elementary
unaries, reductions, stable softmax/logsoftmax/logsumexp, variadic
concat/stack, gather/index_select/scatter_add with duplicate-index gradients,
layout views, contiguous and cast. Cast VJP is the underlying Tape's
straight-through, not differentiation of discrete floating-point rounding.
Nonsmooth reduction tie/abs/ReLU rules are the underlying Tape conventions.
No unsupported op fallback, no batched matmul/attention/conv/normalization
backward, dynamic control flow, GPU or higher-order claims.

Input and primal outputs/intermediates must be finite, and returned leaf VJPs
must be finite. Shape, dtype and contiguity are checked against prevalidation.
Use explicit seed of exact output shape/dtype or implicit rank-zero 1.
Each dependent seeded output triggers a native reverse sweep; fanout and
duplicate edges are accumulated by the native Tape. Across distinct outputs,
leaf VJPs accumulate in supplied seed order. Disconnected trainable inputs
return None rather than fabricated zero tensors; SGD skips them (even decay),
while connected zeros remain real gradients. A wholly disconnected scalar
loss is rejected for training.

Graph/work/parameter/reverse-count and checkpoint file limits are checked.
Training uses native stateless SGD, optional coupled L2 decay and transactional
parameter replacement; no sampler, optimizer momentum, stateful graph ops,
or training data serialized. Versioned AXGRAD01 header binds to the exact
canonical graph JSON and canonical sorted trainable set via FNV-1a fingerprint,
step counter and SGD config, then bounded native graph Safetensors data with
checksum and exact lengths. Caller supplies compiled graph; graph identity,
keys, shapes, dtypes and finite values are checked before state is returned.
FNV-1a is an accidental-corruption check, not cryptographic authentication.
Checkpoints are byte-level data only; file I/O and atomic replacement are
caller responsibilities.

Run cargo test -- --nocapture, cargo test --release -- --nocapture,
cargo run --release --example train_graph. Tests compare the independently
scheduled aixr-graph CPU executor against lowered native tape output bits,
analytic layout/indexing VJPs, an independent scalar finite-difference
objective for broadcast+matmul+tanh+fanout, F32 and mixed precision,
same-input SGD and exact checkpoint continuation, and limits/corruption.
