# AixrTensor

A native Rust tensor library and execution runtime for numerical computing,
model inference, graph execution and training.

AixrTensor executes its own tensor operations on CPU and, for supported
operations, Vulkan compute devices. It is not a wrapper around PyTorch,
NumPy or ONNX Runtime. The current implementation does not require Python.

## Features

| Area | Native implementation |
| --- | --- |
| Tensors | Checked shapes, strides, immutable views, broadcasting, compact floating and integer/boolean types, explicit conversion |
| CPU execution | Elementwise and reduction kernels, blocked matrix products, SIMD, sparse CSR/BSR and linear algebra |
| Vulkan execution | Resident buffers and graph sessions, typed operations, tiled matrix products, reductions, indexing, stable attention, bounded allocation and staging |
| Graph compiler | Static and shape-specialized typed graph execution, constant folding, CSE, liveness planning, bounded fusion and control regions |
| Differentiation | Reverse-mode and forward-mode differentiation, recorded VJP/JVP, higher-order and checkpointed execution for supported operations |
| Model runtime | Compact GGUF and SafeTensors loading, selected native Llama/Qwen/Gemma and other architecture profiles, causal and encoder inference, text/media prefill, grouped requests, paged and packed KV |
| Training | Native optimizers, microbatch accumulation, global clipping, checkpoint/resume, collective execution, bounded sharded GPU training |
| Interchange | Native ONNX importer, C ABI, DLPack, SafeTensors, GGUF, Zarr v3 storage, immutable generation and bounded caching |
| Formula and measurement | Typed mathematical expressions, directional derivatives, deterministic reference fixtures, explicit benchmark and numerical verification |

The [runtime extensions](docs/NATIVE_RUNTIME_EXTENSIONS.md) document native
TopK, compiler fusion, dynamic regions, shared packed KV arenas, layer-wise
RAM/disk offload, distributed training, convolution/pooling, packed
activation policies and native block compression.

Capabilities are profile-specific. Unsupported graph operations, data types
and device routes are rejected rather than silently executed elsewhere.

## Build and use

Use the Rust toolchain pinned in this repository:

```sh
cargo test --workspace --locked
cargo build --workspace --release --locked
cargo run -p aixr-graph --bin aixr -- devices --json
cargo run -p aixr-graph --bin aixr -- run crates/aixr-graph/fixtures/matmul_bias_relu.axt.json --device cpu --strict-device
cargo run -p aixr-graph --bin aixr -- verify crates/aixr-graph/fixtures/matmul_bias_relu.axt.json --candidate cpu --reference cpu-f64
```

The example graph returns a 2 × 2 tensor containing `[1, 4, 0, 0]`.

### Vulkan

A compatible Vulkan loader and compute device are required for the optional
Vulkan backend. It embeds validated SPIR-V compute shaders.

```sh
cargo test --locked -p aixr-vulkan
cargo run -p aixr-graph --features vulkan --bin aixr -- devices --json
cargo run -p aixr-graph --features vulkan --bin aixr -- run crates/aixr-graph/fixtures/matmul_bias_relu.axt.json --device vulkan:0 --strict-device
```

Use `--allow-software-vulkan` only to test a software adapter such as Mesa
Lavapipe. Software-device validation is separate from physical GPU
qualification and does not establish hardware throughput.

### Numerical examples

```sh
cargo run -p aixr-formula -- 'x/(1+abs(x))' x=-2,-1,0,1,2 --direction x=1,1,1,1,1
cargo run --release -p aixr-quant --example quant_audit
cargo run --release -p aixr-nn --example train_xor -- ./xor.axnn
cargo run --release -p aixr-transformer --example train_context
cargo run -p aixr-opt-cli --bin aixr-optimize -- crates/aixr-graph/fixtures/matmul_bias_relu.axt.json --output optimized.axt.json
```

The formula example computes softsign and its directional derivative. The
small training and quantization examples are numerical fixtures, not
large-model throughput benchmarks.

## Documentation

- [Architecture](docs/ARCHITECTURE.md)
- [Runtime features and validation](docs/NATIVE_RUNTIME_EXTENSIONS.md)
- [Reference execution and comparison](docs/REFERENCE_PARITY.md)
- [Validation](docs/VALIDATION.md)
- [Development and contribution](docs/DEVELOPMENT.md)
- [Native GPU TopK](docs/NATIVE_GPU_TOPK.md)

Independent comparators in [ONNX Runtime](comparisons/ort/README.md),
[GGML](comparisons/ggml/README.md) and [Candle](comparisons/candle/README.md)
are used only for qualification and are not runtime dependencies.

## Status

AixrTensor is under active development. The documented CPU and software
Vulkan profiles have numerical conformance evidence. Complete coverage of
arbitrary ONNX models or architectures, production distributed training,
physical accelerator performance and unrestricted provider parity have not
been established. Full pretrained original-image SmolVLM external parity
remains an open numerical issue; see [the comparison results](docs/NATIVE_RUNTIME_EXTENSIONS.md).

## License

AixrTensor is licensed under the **GNU Affero General Public License v3.0 only**
(AGPL-3.0-only). See [LICENSE](LICENSE) and
[retained notices and third-party terms](LICENSES/README.md).

Earlier distributed copies retain their original licensing permissions.
Commercial use is allowed subject to the AGPL's conditions, including
corresponding source availability for covered network-interactive modified
versions.
