<div align="center">
  <h1>AixrTensor</h1>
  <p>Native tensor computing and model execution in Rust.</p>
  <a href="https://github.com/MeforgersDev/AixrTensor/actions/workflows/ci.yml"><img alt="CI" src="https://github.com/MeforgersDev/AixrTensor/actions/workflows/ci.yml/badge.svg?branch=main" /></a>
  <a href="LICENSE"><img alt="License" src="https://img.shields.io/badge/license-AGPL--3.0--only-blue" /></a>
</div>

## Overview

AixrTensor is a Rust-native tensor and model execution library for numerical
computing, inference and training. No Python runtime is required.

- Native tensors, mathematical operations and SIMD CPU kernels
- Automatic differentiation, typed graphs and execution planning
- Optional Vulkan compute backend
- Quantization, model loading and KV-cache operations
- Selected model inference and training workloads
- ONNX, GGUF, SafeTensors, DLPack and C interfaces

Coverage varies by operator, dtype, model and device. Physical GPU
qualification and general performance comparisons are ongoing.

## Installation

```bash
git clone https://github.com/MeforgersDev/AixrTensor.git
cd AixrTensor
cargo build --locked --release
cargo run --locked -p aixr-core --example first_tensor
```

For Rust projects:

```toml
[dependencies]
aixr-tensor = { git = "https://github.com/MeforgersDev/AixrTensor.git", rev = "835520ff26333682143f387b189b244e8aabe3ea", default-features = false, features = ["math"] }
```

## Usage

```rust
use aixr_tensor::{ops, Result, Tensor};

fn main() -> Result<()> {
    let a = Tensor::from_f32(vec![1., 2., 3., 4.], &[2, 2])?;
    let b = Tensor::from_f32(vec![5., 6., 7., 8.], &[2, 2])?;
    let out = ops::matmul(&a, &b)?;
    assert_eq!(out.to_vec_f32()?, vec![19., 22., 43., 50.]);
    Ok(())
}
```

## Documentation

[Features](docs/NATIVE_RUNTIME_EXTENSIONS.md) · [Architecture](docs/ARCHITECTURE.md) · [Validation](docs/VALIDATION.md) · [Rust API](crates/aixr-tensor/README.md) · [CPU benchmark](docs/performance/CANDLE_CPU_FINAL.md)

## License

[AGPL-3.0-only](LICENSE). Earlier licensing permissions and third-party terms are retained; see [license notes](LICENSES/README.md).
