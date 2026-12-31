# Activation checkpointing: native dense pipeline

## Source-only comparison

PyTorch commit `f2e53d14a867e50cca386b5723c83f0b75d1e36f`,
[torch/utils/checkpoint.py](https://github.com/pytorch/pytorch/blob/f2e53d14a867e50cca386b5723c83f0b75d1e36f/torch/utils/checkpoint.py),
blob `bdf7ec26d5bc3820c1fc74379c2ad4737a419235`.
Inspected CheckpointFunction.forward/backward (253 onward),
checkpoint_sequential (717 onward), and _checkpoint_without_reentrant_generator_impl
(1915 onward). PyTorch's sequential implementation saves segment boundaries and
replays segments on backward; the reentrant implementation handles RNG state and
autocasting. See upstream BSD-style [LICENSE](https://github.com/pytorch/pytorch/blob/f2e53d14a867e50cca386b5723c83f0b75d1e36f/LICENSE),
blob `448672ca7e14f646a119f4979ed487d65141fc8b`.
This is an independently implemented Rust deterministic sequential F64 dense
pipeline with local VJP, not PyTorch source translation. It replays every
segment including the last; it has no arbitrary closure/autograd checkpoint API,
RNG/dropout, mixed precision, stateful layers, generalized graph or GPU claims.
No external runtime was used or benchmarked.

## Actual memory and computation accounting

Every block has immutable W and b, z=XW+b, y=activation(z). VJP uses
dZ=dY*activation'(z), dW=X^T*dZ, db=sum_batch(dZ), dX=dZ*W^T.
For SaveAll, retained tensors are the original input, each preactivation and
each activated output; identity outputs share the preactivation allocation.
For Every(k), the original input and segment-end outputs are held; each
segment is rematerialized from its start boundary before local backward.
A borrowed model and immutable Tensor storage prevent parameter mutations
during replay; reconstructed outputs are checked bitwise against boundaries.
The output gradient is explicitly seeded. Parameters in separate layer slots
are independent even if the original immutable storage aliases.

Statistics sum actual retained activation storage bytes, including original
input allocation and final output, counting identity aliases once. Forward
peak counts carry + newly created frame activations + boundaries. Backward
peak counts boundaries plus one reconstruction's full frames. Retained
boundaries are not freed early; a segment's frames are dropped after its
VJP. The estimates are validated against observed tracked storage and layer
execution counts. Not allocator RSS: excluded are parameters, gradient
storage, ephemeral primitive intermediates (e.g. matmul result before bias,
activation partial buffer), allocator capacity/metadata. Input/model shape,
physical view storage, individual tensors, logical parameter elements, and
estimated dense MACs are also bounded. A limit violation returns before new
activation allocation.

Run: cargo test -- --nocapture, cargo test --release -- --nocapture,
cargo run --release --example checkpoint_lab. Tests compare same-input
outputs and gradients bitwise across checkpoint intervals and both saved and
replayed SGD for 250 steps. Separate native Tape VJP and independent scalar
central finite-difference objective verify gradients. The 48-layer 8x16 test
has explicit expected memory counts: 99328 retained/peak bytes in SaveAll;
8192 retained, 22528 peak tracked bytes under Every(7), with exactly 48
additional replayed layers. These counts apply only to this fixture, not all
models or whole-process RAM.
