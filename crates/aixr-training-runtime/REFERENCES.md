# Integrated native training runtime

## Source-only reference

PyTorch commit `f2e53d14a867e50cca386b5723c83f0b75d1e36f`,
[torch/optim/adam.py](https://github.com/pytorch/pytorch/blob/f2e53d14a867e50cca386b5723c83f0b75d1e36f/torch/optim/adam.py),
blob `c02815ca78876771cadc4e74651ff3d87229212e`.
Inspected _single_tensor_adam from line 348 (per-parameter steps, decoupled
parameter decay, first/second moment updates and bias corrections). BSD-style
[LICENSE](https://github.com/pytorch/pytorch/blob/f2e53d14a867e50cca386b5723c83f0b75d1e36f/LICENSE),
blob `448672ca7e14f646a119f4979ed487d65141fc8b`. Native runtime uses the
existing aixr-autograd AdamW and SGD implementation, not copied PyTorch code;
separate scalar recurrence tests check the equations. No PyTorch execution,
performance or parity claim.

## Semantics

Supports nonempty F64 matrices on native deterministic CPU dense sequential
models (identity, tanh, sigmoid, ReLU, SiLU). MSE objective over **all**
elements of each logical batch. For unequal microbatches, seed each with
2*(prediction-target)/total logical batch elements, sum parameter VJPs
across microbatches, optionally clip global parameter gradient L2 norm, then
execute exactly one native optimizer update. SGD optionally applies coupled
L2 decay; AdamW applies decoupled decay, both including biases. No optimizer
step during replay or microbatch accumulation. AdamW moments are per slot.
No arbitrary model import, stochastic layers, classification, mixed
precision, multi-device or distributed claims.

Sampler uses existing explicit SplitMix64 and unbiased Fisher–Yates, keeps
partial last batches, shuffles once per epoch including the next order as
the previous epoch completes. Failed batches leave all parameters, moments,
RNG, permutation, cursor and counters unchanged. Model/data finite and
shape checks; resource limits include separate estimated aggregate microbatch
MACs, maximum activation storage tracked by aixr-checkpoint-grad, individual
tensor/parameter/dataset sizes, batch rows, checkpoint bytes and step count.
Not a guarantee about process RSS (also excludes optimizer and gradient
buffers, primitive scratch and allocator overhead).

## Checkpoint v1

Little-endian 64-bit tags, lengths, scalar bits; magic AXTRAIN1, version,
dataset fingerprint and dimensions; training config, epoch, steps, cursor,
RNG state, permutation; architecture dimensions and activation tags;
parameter values and optional per-slot AdamW moments/step counts;
FNV-1a checksum footer. Data-only, no executable objects, no dataset values.
Caller supplies dataset and limits on load. FNV-1a is an accidental corruption
and consistency check, not authentication or a cryptographic identity.
Decoder validates lengths before allocation, shapes, permutation/counters,
finite values, nonnegative squared moments, configuration, dataset matching,
checksum, and trailing data. Atomic same-directory replacement with unique
create-new temp file, file sync then rename; no directory fsync guarantee.
Resume deterministic within tested runtime/build and same dataset.

Run cargo test -- --nocapture and cargo test --release -- --nocapture.
Tests compare identical saved and replayed training trajectories, 130-step
resume after mid-epoch save, fixed complete dataset loss before/after,
independent scalar finite differences, analytical AdamW/clipping, mutation
and truncation of the checkpoint even with recomputed checksums, and
transactional failures. cargo run --release --example train_session executes
the same native training and roundtrip.
