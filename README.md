<div align="center">
  <h1>AixrTensor</h1>
  <p><strong>Native tensor computing, numerical research and model execution in Rust.</strong></p>
  <a href="https://github.com/MeforgersDev/AixrTensor/actions/workflows/ci.yml"><img alt="Native conformance CI" src="https://github.com/MeforgersDev/AixrTensor/actions/workflows/ci.yml/badge.svg?branch=main" /></a>
  <a href="LICENSE"><img alt="License" src="https://img.shields.io/badge/license-AGPL--3.0--only-blue" /></a>
  <img alt="Rust" src="https://img.shields.io/badge/Rust-native-24262c" />
  <img alt="Backends" src="https://img.shields.io/badge/backends-CPU%20%7C%20Vulkan-5455b4" />
</div>

AixrTensor is a Rust-native tensor and numerical computing library with
differentiable graphs, neural-network primitives, model execution and optional
accelerator compute. It is designed for applications that need native tensor
execution without a Python runtime.

## Getting started

```toml
[dependencies]
aixr-tensor = { git = "https://github.com/MeforgersDev/AixrTensor.git", rev = "835520ff26333682143f387b189b244e8aabe3ea", default-features = false, features = ["math"] }
```

```rust
use aixr_tensor::{ops, Result, Tensor};

fn main() -> Result<()> {
    let a = Tensor::from_f32(vec![1., 2., 3., 4.], &[2, 2])?;
    let b = Tensor::from_f32(vec![5., 6., 7., 8.], &[2, 2])?;
    let y = ops::matmul(&a, &b)?;
    assert_eq!(y.to_vec_f32()?, vec![19., 22., 43., 50.]);
    Ok(())
}
```

To build from source, install Rust and a platform linker:

```bash
git clone https://github.com/MeforgersDev/AixrTensor.git
cd AixrTensor
cargo build --locked --release
cargo run --locked -p aixr-core --example first_tensor
```

## Features

| Area | Native functionality |
| :--- | :--- |
| Tensor operations | Checked shapes, strided views, broadcasting, indexing, reductions, convolution, normalization and matrix products |
| Numerical computing | FFT, dense linear algebra, SVD, symmetric eigendecomposition, sparse operations and formula evaluation |
| CPU kernels | SIMD and packed GEMM, multithreaded CPU execution paths, compact and quantized matrix products |
| Attention | Streaming scaled dot-product, grouped-query partitioned kernels, packed/paged KV and selected MLA model execution |
| Automatic differentiation | Reverse- and forward-mode differentiation, higher-order derivatives and gradient checkpointing |
| Graph execution | Typed graphs, optimization, shape specialization, allocation planning and runtime sessions |
| Model execution | Selected text, encoder, encoder-decoder, hybrid and multimodal model profiles |
| Training | Optimizers, mixed-precision components, microbatching, checkpoints and bounded distributed training |
| Interoperability | Native C interfaces, DLPack, supported ONNX operators, GGUF, SafeTensors and Zarr |

Coverage varies by operator, dtype, layout, backend and model. See the
[capability documentation](docs/NATIVE_RUNTIME_EXTENSIONS.md) for exact profiles.

### Data types and backends

| Path | Supported profile |
| :--- | :--- |
| CPU tensor | F32/F64; typed integer/Boolean operations in dedicated APIs |
| Compact precision | F16/BF16 storage and selected native matrix products |
| Quantization | Selected GGUF and native low-bit formats |
| Vulkan | Native compute, resident buffers, selected typed, compact and quantized operations |
| CUDA, Metal, ROCm | No dedicated native backend in the current release |

CPU and software Vulkan execution are validated on supported paths. Physical
Intel/NVIDIA and multi-device performance qualification is separate.

### Cargo features

The public crate exposes feature-selectable namespaces, so applications can
build only the functionality they need.

| Feature | Modules |
| :--- | :--- |
| `math` (default) | CPU kernels, precision, quantization, linear algebra, sparse and signal processing |
| `grad` | Autodiff and checkpointing |
| `graph` | Functional and typed graphs, optimization and execution plans |
| `runtime` | Memory, device placement, sessions and providers |
| `formats` | ONNX, GGUF, DLPack and model loading |
| `model` | Decoders, text runtime, tokenizers and sessions |
| `training` | Neural-network modules, transformers and training |
| `vulkan` | Optional native accelerator paths |

See the [Rust crate guide](crates/aixr-tensor/README.md) for all combinations.

## Examples

```bash
cargo run --locked -p aixr-linalg --example spectral
cargo run --locked --release -p aixr-quant --example quant_audit
cargo run --locked --release -p aixr-transformer --example train_context
cargo run --locked -p aixr-graph --features vulkan --bin aixr -- devices --json
```

Vulkan execution requires a compatible loader and driver. Use explicit
device selection for accelerator workloads.

## Performance and validation

The project includes native conformance suites and comparison harnesses for
Candle, GGML and ONNX Runtime.

- [CPU matrix-product benchmark](docs/performance/CANDLE_CPU_FINAL.md) —
  same-input numerical and timing comparison against pinned Candle and earlier native revisions.
- [Reference parity](docs/REFERENCE_PARITY.md) — independent numerical checks.
- [GitHub Actions](https://github.com/MeforgersDev/AixrTensor/actions) —
  Linux/Windows CPU and software Vulkan validation.

The recorded CPU benchmark includes improvements and regressions depending
on the shape; no universal speedup is claimed. Original-image/batched
multimodal numerical qualification and physical GPU tests remain separate.

## Documentation

- [Architecture](docs/ARCHITECTURE.md)
- [Runtime features](docs/NATIVE_RUNTIME_EXTENSIONS.md)
- [Validation](docs/VALIDATION.md)
- [Public Rust API](crates/aixr-tensor/README.md)
- [Vulkan attention](crates/aixr-vulkan/ATTENTION.md)
- [Development](docs/DEVELOPMENT.md)

## License

AixrTensor is distributed under [AGPL-3.0-only](LICENSE).
Historical licensing permissions and third-party notices are retained in
[LICENSES](LICENSES/README.md).
