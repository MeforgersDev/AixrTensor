# Native activation checkpoint and recomputation

Deterministic immutable F64 dense+activation sequential blocks with native
forward/backward math. Compare a fully saved activation baseline with
bounded Every(k)-style checkpoint replay, actual retained activation
buffers and recomputed layer counts. The native tracked allocation
boundary excludes parameters, gradients, primitive temporary storage and
process RSS. No dropout, general graph checkpoint, GPU or mixed-precision
qualification.

```sh
cargo test -p aixr-checkpoint-grad
cargo run --release -p aixr-checkpoint-grad --example checkpoint_lab
```

A 48-layer fixture measured 99,328 B saved/peak baseline, 8,192 B retained
checkpoints, 22,528 B peak including replay, and 48 additional forward
layers. Outputs and all gradients are bitwise equal, with independent
scalar finite differences (max abs error 7.870e-12) and native Tape
reference. Native 250-step training trajectories matched exactly.
See [REFERENCES.md](REFERENCES.md) for pinned PyTorch source inspection;
external runtime execution was NOT_RUN.
