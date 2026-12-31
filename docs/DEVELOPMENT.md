# Development and contribution

Development is native Rust. The workspace pins its Rust version, and the lockfile
pins resolved dependencies. No Python framework is required for runtime or
testing.

Before proposing a change:
1. Document the operator or runtime contract and edge cases.
2. Implement the actual execution path, including invalid input errors.
3. Add independent numerical checks; check shapes, dtype and non-contiguous
   inputs. For differentiable functions, use known gradients and/or centered
   finite differences on smooth test points.
4. Run the applicable package tests, workspace formatting, conformance and
   release build. Record failures and unavailable physical devices honestly.
5. Benchmarks compare equivalent workloads and report the timing boundary,
   precision, device, sample count and measured error.

```sh
cargo fmt --all -- --check
cargo test --locked
cargo build --release --locked
cargo test -p aixr-vulkan --locked
```

The Vulkan crate requires a Vulkan-capable driver for execution. Software
and physical adapters must be identified explicitly. A compile-only run
does not establish GPU execution, nor does a software-driver run qualify
a physical graphics card.
