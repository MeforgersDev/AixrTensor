# Native training session

A deterministic sequential F64 native training runtime using the actual
checkpoint/recomputation backward path and native SGD/AdamW optimizers.
Unequal microbatch gradients are combined by actual sample count, with
explicit global gradient clipping, maintained moments and a deterministic
sampler. Bounded data-only checkpoint serialization preserves parameters,
optimizer state, dataset identity, cursor and permutation; malformed state
and failed updates are rejected transactionally.

```sh
cargo test -p aixr-training-runtime
cargo run --release -p aixr-training-runtime --example train_session
```

Test fixture: 161 AdamW steps, same fixed dataset MSE
0.4030389551415 → 0.0002601939711630; saved and rematerialized paths bitwise
equal, checkpoint 640 bytes at step 31 resumes 130 identical steps.
Independent central finite differences maximum absolute error 3.909e-12
and independent clipped scalar AdamW recurrence. This is a native bounded
sequential MSE scope, not arbitrary model training, GPU or mixed precision.
See [REFERENCES.md](REFERENCES.md) for pinned source inspection.
