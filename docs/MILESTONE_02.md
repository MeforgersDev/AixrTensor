# Native runtime milestone 02 — quantization, training and execution

Parent revision: cb83b80b62facff5d85744ddf9225613d231fe2b.
Milestone 01 passed all four GitHub Actions jobs (Linux CPU, Windows CPU,
Vulkan build, and actual software Vulkan execution) in workflow 52997559497.

## Results in the expanded workspace

- All-feature workspace conformance: **239 passed, 0 failed**, 16 explicit
  Vulkan dispatch tests ignored by default and separately run successfully
  (6 original backend tests, 7 new row-kernel tests, 3 graph CLI tests).
- Formatting and strict workspace Clippy with all targets/features passed.
- Quantization, memory, optimization and training are implemented native
  packages, not labels for simulated operations. The cost-model planner
  remains a planning component; the host memory pool actually owns bytes.
- Physical Intel Arc/NVIDIA hardware remains **NOT RUN**.

## Numerical evidence

**Compact weights:** deterministic 9×65 F32-reference storage is 2,340 bytes.
Per-row Q8 uses 621 bytes including scales; Q4 uses 333 bytes including scales.
These correspond to storage ratios of 3.768× and 7.027× for this fixture,
excluding serialized header overhead (wire lengths 681 and 393 bytes).
The largest weight absolute errors were approximately 0.01950 and 0.35486,
respectively. The computed outputs for all quantization variants were checked
against an independent dense F64 dot-product oracle, inside their documented
quantization-only error bounds. This does not establish a model's accuracy
or physical GPU throughput.

**Real host storage:** 21 tests exercise byte copying, COW, alignment,
reservations, event-retained buffers, cache purging and concurrent races.
A retained compact-weight snapshot was deserialized after mutating a separate
copy, and the fused matrix product matched the original and an independent
scalar dequantized calculation; the pool was fully reclaimed.

**Training:** native 2→8→2 XOR classifier using native reverse-mode tape and
AdamW, deterministic batches: 440 updates, loss approximately
0.694996421793 → 0.001886677570, 4/4 fixture labels correct. A separate
150-step dropout/shuffle/AdamW checkpoint continuation reproduced exact
serialized state and epoch metrics on the same runtime. These are tiny
mathematical fixtures, not LLM benchmark results.

**Graph optimization:** exact structural CSE, DCE with named outputs and
external input declarations preserved, bounded safe constant folding, and
alias-aware liveness. The conformance tests include 128 shuffled random
DAGs and validation of original and transformed programs. Integration
identified the current graph edge-limit contract; the test now verifies both
rejection of a two-edge node under a one-edge limit and correct skipped folding
of an admissible unary node. No test thresholds were loosened.

**Graph expanded ops:** independent F64 coordinate/scalar references include
64 convolution cases, pooling padding, indexing, concat/stack, normalization,
stable reductions and masked/causal attention.

**Actual software Vulkan:** Mesa llvmpipe (LLVM 19.1.7) executed new native
row sum/mean/max/min, softmax/log-softmax, layer norm and RMS norm commands;
compared to independent F64 reference, including odd widths, extreme finite
and non-finite contracts. A chained row fixture had 3 actual compute dispatches,
24 input upload bytes and only 8 final readback bytes. A graph row fixture
issued 8 dispatches and passed its oracle. A three-sample resident matmul
benchmark measured actual submissions with zero tensor upload/readback bytes
inside the measured loop; pre/post results passed F64 verification.
Software execution must not be represented as physical GPU performance.

## Reproduce

```sh
cargo fmt --all -- --check
cargo test --locked --workspace --all-features
cargo clippy --locked --workspace --all-targets --all-features -- -D warnings
cargo run --release -p aixr-quant --example quant_audit
cargo run -p aixr-memory --example host_pool
cargo run --release -p aixr-nn --example train_xor -- ./xor.axnn
```

With a deliberately selected software Vulkan driver and validation layers,
run the previous backend and graph opt-in tests plus the new row tests:

```sh
cargo test --locked -p aixr-vulkan --test vulkan_rows -- --ignored --test-threads=1
cargo test --locked -p aixr-graph --features vulkan --test vulkan_cli -- --ignored
```

All seven shader modules and their source/binary hashes are validated.
Device-specific hardware tests and external framework benchmarks remain
separate qualification tasks.
