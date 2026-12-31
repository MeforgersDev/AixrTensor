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

## Advanced graph training extension (W12)

The previous 33 direct mappings are retained; Conv2d, MaxPool2d, AvgPool2d,
and Attention are now admitted via actual native Tape compositions from
`aixr-spatial-sequence` and `aixr-transformer` (37 graph operation kinds).
The earlier no-convolution/attention statement applies only to the W10
baseline. Spatial and transformer implementations are reused as crate dependencies, not duplicated.
Grouped/dilated/asymmetrically padded NCHW cross-correlation materializes
unfolded patches and rank-two matmuls; pool uses overlapping gather and
reduction VJPs, max ties split equally. Finite inputs, nonempty
shapes, max/exclude-padding pooling must have at least one real sample per
window. Include-padding average allows fully padded zero windows.

Attention supports broadcast leading batch/head axes, rectangular Q/K/V,
broadcasted boolean allow-mask and top-left causal masking. Broadcasts are
native Tape views with sum-to-shape VJPs, decomposed into rank-two native
masked dot-product attention; finite input/score/output, strictly positive
representable scale, positive dimensions. All-masked rows and their gradient
contributions are zero. Zero scale, nonfinite logits and empty shapes are
explicitly unsupported, even when the inference graph can evaluate them.
Mixed dtypes are promoted by native casts; gradients return to input dtype.
No stochastic dropout, optimized streaming training, native GPU gradient,
normalization or higher-order claims. Graph CPU streaming attention and
materialized Tape softmax are mathematically the same for admitted ordinary
finite inputs, but rounding order differs; parity uses appropriate tolerances,
not bit-identity guarantees.

Expanded static estimates bound aggregate logical advanced tensor volume and
Tape node counts over all nodes, spatial group count and attention batch
count, with actual Tape count checked. These estimates are not RSS or exact
allocator usage, and include views/repeated materialized intermediates.
Native spatial per-op limits remain enabled. Unsupported/oversized graph
admission fails before Tape construction. Existing checkpoint format remains
data-only and graph-bound.

### Additional pinned source-only inspection

Same upstream PyTorch commit `f2e53d14a867e50cca386b5723c83f0b75d1e36f`,
[aten/src/ATen/native/ConvolutionMM2d.cpp](https://github.com/pytorch/pytorch/blob/f2e53d14a867e50cca386b5723c83f0b75d1e36f/aten/src/ATen/native/ConvolutionMM2d.cpp),
blob `a7b99aa23712ebeb8433c5896afcde9957b6e98d`. Inspected
compute_columns2d (29 onward), slow_conv2d_backward_out_cpu_template (360
onward), slow_conv2d_backward_weight_out_cpu_template (484 onward). Source
shows input columnization and weight/input gradient work; our grouped,
dilated composition is independent native Tape code and uses existing
AixrTensor spatial operations. BSD-style upstream license as above;
no PyTorch code copied or third-party execution/performance/parity claim.

Also inspected
[aten/src/ATen/native/transformers/attention.cpp](https://github.com/pytorch/pytorch/blob/f2e53d14a867e50cca386b5723c83f0b75d1e36f/aten/src/ATen/native/transformers/attention.cpp),
blob `d0cce95a2bb15dab2298c08eb190d9c6f902492a`, specifically _safe_softmax
(770–780) and _scaled_dot_product_attention_math (947 onward). The source
uses a safe softmax for fully masked rows and scales operands before matmul;
the native W12 path preserves the existing AixrTensor masked Tape
composition and its post-dot scaling/finite checks. These are related
mathematical strategies, not a claim of identical rounding or implementation.
