<div align="center">
  <h1>AixrTensor</h1>
  <p><strong>Native tensor computing, from mathematical primitives to model execution.</strong></p>
  <p>A Rust-first numerical runtime by Meforgers.</p>
  <p>
    <a href="https://github.com/MeforgersDev/AixrTensor/actions/workflows/ci.yml"><img alt="Native conformance" src="https://github.com/MeforgersDev/AixrTensor/actions/workflows/ci.yml/badge.svg?branch=v2%2Fnative-runtime"></a>
    <a href="LICENSE"><img alt="AGPL-3.0-only" src="https://img.shields.io/badge/license-AGPL--3.0--only-blue"></a>
    <img alt="Rust native" src="https://img.shields.io/badge/runtime-Rust-black">
    <img alt="Backend CPU and Vulkan" src="https://img.shields.io/badge/backend-CPU%20%7C%20Vulkan-9d174d">
  </p>
  <p><a href="#quick-start">Quick start</a> · <a href="#capabilities">Capabilities</a> · <a href="#architecture">Architecture</a> · <a href="#numerical-verification">Verification</a> · <a href="#documentation">Documentation</a></p>
</div>

---

AixrTensor is a native numerical computing and model execution workspace. It implements tensor operations, differentiable graphs, compiler transformations, memory management, model loading, and execution in Rust. CPU kernels and the optional Vulkan compute backend execute supported operations directly.

**No Python runtime is required.** AixrTensor does not delegate inference or tensor arithmetic to PyTorch, NumPy, or ONNX Runtime. Independent implementations are used as numerical comparators, not runtime dependencies.
The public `aixr-tensor` crate provides one Rust entry point for tensor, mathematical, graph, runtime, model and training modules through explicit Cargo features.

## Quick start

Clone the repository and use its pinned Rust toolchain. Building the CPU workspace requires Rust and a platform linker.

```sh
git clone https://github.com/MeforgersDev/AixrTensor.git
cd AixrTensor
git switch v2/native-runtime
cargo build --locked --release
cargo run --locked -p aixr-core --example first_tensor
```

To use AixrTensor from another Rust project, depend on the public crate. Pin a qualified commit for repeatable builds:

```toml
[dependencies]
aixr-tensor = { git = "https://github.com/MeforgersDev/AixrTensor.git", branch = "v2/native-runtime", default-features = false, features = ["math"] }
```

A matrix multiplication with a broadcast bias and ReLU (the repository example uses the underlying `aixr-core` API):

```rust
use aixr_tensor::{ops, Result, Tensor};

fn main() -> Result<()> {
    let a = Tensor::from_f32(vec![1., 2., 3., -1., 0., 2.], &[2, 3])?;
    let b = Tensor::from_f32(vec![2., -1., 0., 3., -2., 1.], &[3, 2])?;
    let bias = Tensor::from_f32(vec![5., -4.], &[2])?;

    let y = ops::relu(&ops::add(&ops::matmul(&a, &b)?, &bias)?)?;

    assert_eq!(y.shape(), &[2, 2]);
    assert_eq!(y.to_vec_f32()?, vec![1., 4., 0., 0.]);
    Ok(())
}
```

The same computation is available as a native graph:

```sh
cargo run --locked -p aixr-graph --bin aixr -- devices --json
cargo run --locked -p aixr-graph --bin aixr -- run crates/aixr-graph/fixtures/matmul_bias_relu.axt.json --device cpu --strict-device
cargo run --locked -p aixr-graph --bin aixr -- verify crates/aixr-graph/fixtures/matmul_bias_relu.axt.json --candidate cpu --reference cpu-f64
```

### Vulkan compute

Install the Vulkan loader and a compatible driver. Validated SPIR-V is embedded; shader regeneration tools are only needed to modify kernels (see [shader build guide](crates/aixr-vulkan/shaders/README.md)). Then explicitly select the desired adapter:

```sh
cargo run --locked -p aixr-graph --features vulkan --bin aixr -- devices --json
cargo run --locked -p aixr-graph --features vulkan --bin aixr -- run crates/aixr-graph/fixtures/matmul_bias_relu.axt.json --device vulkan:0 --strict-device
```

Use `--allow-software-vulkan` only when intentionally testing a software adapter, such as Mesa Lavapipe. The strict device path rejects unsupported operations instead of silently switching to CPU. Physical adapter qualification is distinct from successful shader execution under a software driver.

## Capabilities

| Area | Implemented native functionality |
| :--- | :--- |
| **Tensor foundations** | Checked shapes, strides, logical views, broadcast, explicit dtypes, indexing, arithmetic, reductions, cumulative scans, triangular masks, categorical one-hot encoding, bounded range generation and layout transformations |
| **CPU compute** | Blocked products, selected SIMD kernels, sparse CSR/BSR, convolution, pooling, attention, FFT, LU, Cholesky, QR, SVD, symmetric and batched eigendecomposition, spectral square roots and pseudoinverse |
| **Accelerator compute** | Vulkan resident buffers, tiled matrix products, selected typed kernels, reductions, attention, TopK, bounded allocations, explicit staging and synchronization |
| **Compiler and graphs** | Typed SSA graphs, shape specialization, constant folding, common-subexpression elimination, liveness planning, bounded pointwise fusion and control regions |
| **Differentiation** | Reverse mode, forward mode, VJP/JVP, higher-order derivatives, checkpointing and selected differentiable scan/control operations |
| **Model execution** | Selected Llama, Qwen, Gemma, encoder and multimodal architecture profiles; native GGUF/SafeTensors loading, paged/packed KV, grouped prefill and continuous scheduling |
| **Memory and placement** | Bounded host pools, device storage, immutable shared KV pages, explicit data residency, generation-safe storage, transfer routes and topology-aware planning |
| **Training** | Optimizers, microbatch accumulation, global clipping, checkpoints, collective execution and bounded sharded training profiles |
| **Interoperability** | ONNX import for supported operators, runtime-sized NonZero/Compress selection, C ABIs, DLPack, GGUF, SafeTensors and Zarr v3 storage |
| **Mathematical research** | Formula evaluation and directional derivatives, configurable numerical policies, deterministic fixtures and candidate/reference comparison |

Coverage is operator-, dtype-, layout-, model- and device-specific. See [runtime extensions](docs/NATIVE_RUNTIME_EXTENSIONS.md) and individual crate contracts for the supported profiles.

## Architecture

```mermaid
flowchart TD
    A["Rust API · C ABI · CLI · ONNX / GGUF"] --> B["Tensor semantics & model definitions"]
    B --> C["Typed graphs · autodiff · formula IR"]
    C --> D["Optimization · shape guards · execution planning"]
    D --> E["Runtime · device scheduling · memory budgets"]
    E --> F["Native CPU kernels"]
    E --> G["Vulkan compute kernels"]
    E --> H["Storage · packed weights · KV pages"]
    F --> I["Numerical results"]
    G --> I
    H --> E
```

The workspace separates mathematical semantics from placement, allocation and execution. Graphs are admitted against explicit capabilities and limits; unsupported operations are reported rather than represented by synthetic results or implicit device fallback.

| Layer | Representative crates |
| :--- | :--- |
| Tensor and compute | [aixr-core](crates/aixr-core), [aixr-cpu-opt](crates/aixr-cpu-opt), [aixr-vulkan](crates/aixr-vulkan), [aixr-linalg](crates/aixr-linalg), [aixr-sparse](crates/aixr-sparse) |
| Compiler and differentiation | [aixr-graph](crates/aixr-graph), [aixr-typed-graph](crates/aixr-typed-graph), [aixr-opt](crates/aixr-opt), [aixr-autograd](crates/aixr-autograd), [aixr-graph-grad](crates/aixr-graph-grad) |
| Runtime and resources | [aixr-runtime](crates/aixr-runtime), [aixr-plan](crates/aixr-plan), [aixr-memory](crates/aixr-memory), [aixr-collective](crates/aixr-collective), [aixr-native-provider](crates/aixr-native-provider) |
| Models and training | [aixr-compact-decoder](crates/aixr-compact-decoder), [aixr-model-loader](crates/aixr-model-loader), [aixr-text-session](crates/aixr-text-session), [aixr-training-runtime](crates/aixr-training-runtime), [aixr-pipeline-runtime](crates/aixr-pipeline-runtime) |
| Formats and research | [aixr-onnx](crates/aixr-onnx), [aixr-dlpack](crates/aixr-dlpack), [aixr-gguf](crates/aixr-gguf), [aixr-quant](crates/aixr-quant), [aixr-formula](crates/aixr-formula), [aixr-bench](crates/aixr-bench) |

Use the [public crate feature guide](crates/aixr-tensor/README.md) to select only the subsystems your application needs. Read the [architecture guide](docs/ARCHITECTURE.md) for resource ownership and execution boundaries.

## Numerical verification

Run the CPU conformance suite and the optional backend explicitly:

```sh
cargo test --locked
cargo fmt --all -- --check
cargo clippy --locked --all-targets -- -D warnings
cargo test --locked -p aixr-vulkan
```

Explore the native mathematical and training examples:

```sh
cargo run --locked -p aixr-formula -- 'x/(1+abs(x))' x=-2,-1,0,1,2 --direction x=1,1,1,1,1
cargo run --locked -p aixr-linalg --example spectral
cargo run --locked --release -p aixr-quant --example quant_audit
cargo run --locked --release -p aixr-transformer --example train_context
```

Independent [ONNX Runtime](comparisons/ort/README.md), [GGML](comparisons/ggml/README.md) and [Candle](comparisons/candle/README.md) comparators exercise equivalent inputs and mathematical outputs. For example, the explicit fixed-FMA native text profile matched 49,280 sequential reference logits bit for bit for a prepared SmolVLM multimodal input. This result is a narrowly defined arithmetic profile, not full original-image or batch parity, and is not a speed benchmark.

## Status and scope

AixrTensor is under active development. Linux and Windows CPU conformance, software Vulkan execution, native C ABI tests and independent numerical checks are tracked in [GitHub Actions](https://github.com/MeforgersDev/AixrTensor/actions) and the [validation guide](docs/VALIDATION.md).

Hardware qualification on physical Intel and NVIDIA accelerators, multi-device performance, comprehensive operator/architecture coverage, and full original-image and batched multimodal reference parity are not established. The runtime exposes explicit capability and failure boundaries for supported profiles. No general framework parity or production-scale throughput promise is made.

## Documentation

- [Architecture](docs/ARCHITECTURE.md) — native execution and crate boundaries
- [Runtime features](docs/NATIVE_RUNTIME_EXTENSIONS.md) — implemented extensions and numerical evidence
- [Reference parity](docs/REFERENCE_PARITY.md) — independent comparison methodology
- [Validation](docs/VALIDATION.md) — test and qualification commands
- [Development](docs/DEVELOPMENT.md) — contribution and build guidance
- [Native GPU TopK](docs/NATIVE_GPU_TOPK.md) — an example device-native operator contract
- [Rust public crate](crates/aixr-tensor/README.md) — dependency and feature selection
- [Linear algebra](crates/aixr-linalg/README.md) — matrix factorization and spectral operations

## License

AixrTensor is distributed under the **GNU Affero General Public License v3.0 only (AGPL-3.0-only)**. See [LICENSE](LICENSE) and the [retained notices and third-party terms](LICENSES/README.md). Earlier distributed copies retain their original licensing permissions. Third-party components retain their respective licenses.
