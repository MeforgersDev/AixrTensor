# AixrTensor Rust entry point

The `aixr-tensor` crate provides a single dependency for the native workspace.
Re-exported types are the actual subsystem types; the crate does not convert
tensors between wrappers, dispatch implicitly, or change error contracts.

Use a Git dependency pinned to the revision you have qualified, or a local
path when developing within this workspace:

```toml
[dependencies]
aixr-tensor = { git = "https://github.com/MeforgersDev/AixrTensor.git", branch = "v2/native-runtime", default-features = false, features = ["math", "graph"] }
```

| Feature | Namespace |
| --- | --- |
| No default features | Native `Tensor`, `ops`, layout and dtypes |
| `math` (default) | `math`: linear algebra, signal, sparse, formula, quant, precision, integer and CPU compute |
| `grad` | `grad`: tape, graph gradients, checkpointed differentiation |
| `graph` | `graph`: functional and typed graphs, optimizations, execution plans |
| `runtime` | `runtime`: sessions, memory, placement, pipeline, providers |
| `formats` | `formats`: ONNX, GGUF, DLPack, model loading |
| `model` | `model`: compact decoder, native text, tokenizer and sessions |
| `training` | `training`: neural network modules, transformers, training and collectives |
| `bench` | `bench`: numerical comparison |
| `vulkan` | `vulkan`: optional native compute backend and device integrations for selected features |
| `full-cpu` | All CPU namespace families |
| `full-vulkan` | All families plus Vulkan and adapter training integration |

```rust
use aixr_tensor::prelude::*;
use aixr_tensor::math::linalg::{SymmetricEigen, SymmetricEigenOptions};

fn main() -> Result<()> {
    let a = Tensor::from_f64(vec![2., 1., 1., 2.], &[2, 2])?;
    let eigen = SymmetricEigen::factor(&a, SymmetricEigenOptions::default())?;
    println!("{:?}", eigen.eigenvalues());
    Ok(())
}
```

The `build_features()` function reports compiled feature families. It is not
a device probe and does not assert support for arbitrary graph operations.
Strict device selection and operator admission remain in the underlying
runtime. CPU builds need no Vulkan driver; Vulkan execution requires one.
