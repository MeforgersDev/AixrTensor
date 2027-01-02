//! Unified, feature-selected Rust entry point for the AixrTensor workspace.
//!
//! With default features disabled this crate exposes only the native core.
//! Optional namespaces re-export their original crate APIs, preserving type
//! identity and error contracts. Enabling a backend at compile time does not
//! assert that any hardware is present or that a specific operator is supported.
//!
//! ```
//! use aixr_tensor::{ops, Result, Tensor};
//! fn main() -> Result<()> {
//!     let a = Tensor::from_f32(vec![1., 2., 3., 4.], &[2, 2])?;
//!     let b = ops::matmul(&a, &a)?;
//!     assert_eq!(b.to_vec_f32()?, vec![7., 10., 15., 22.]);
//!     Ok(())
//! }
//! ```
pub use aixr_core as core;
pub use aixr_core::{
    ops, DType, DeviceId, Error, Layout, LogicalOffsets, Result, Tensor, MAX_RANK,
};

#[cfg(feature = "math")]
pub mod eager;
#[cfg(feature = "math")]
pub use eager::{Binary as EagerBinary, EagerDevice, EagerTensor, ElementType};

/// Common imports without pulling unrelated execution or model symbols into
/// downstream namespaces.
pub mod prelude {
    pub use crate::{ops, DType, DeviceId, Error, Result, Tensor};
}

#[cfg(feature = "math")]
pub mod math {
    pub use aixr_cpu_opt as cpu;
    pub use aixr_formula as formula;
    pub use aixr_formula_compiler as formula_compiler;
    pub use aixr_integer as integer;
    pub use aixr_iterative as iterative;
    pub use aixr_linalg as linalg;
    pub use aixr_precision as precision;
    pub use aixr_quant as quant;
    pub use aixr_signal as signal;
    pub use aixr_sparse as sparse;
}

#[cfg(feature = "grad")]
pub mod grad {
    pub use aixr_autograd as tape;
    pub use aixr_checkpoint_grad as checkpoint;
    pub use aixr_graph_grad as graph;
}

#[cfg(feature = "graph")]
pub mod graph {
    pub use aixr_cpu_executor as cpu_executor;
    pub use aixr_dynamic as dynamic;
    pub use aixr_execution_plan as execution_plan;
    pub use aixr_graph as functional;
    pub use aixr_opt as optimize;
    pub use aixr_typed_graph as typed;
}

#[cfg(feature = "runtime")]
pub mod runtime {
    pub use aixr_memory as memory;
    pub use aixr_native_provider as provider;
    pub use aixr_pipeline_runtime as pipeline;
    pub use aixr_plan as placement;
    pub use aixr_runtime as sessions;
}

#[cfg(feature = "formats")]
pub mod formats {
    pub use aixr_dlpack as dlpack;
    pub use aixr_gguf as gguf;
    pub use aixr_model_loader as model_loader;
    pub use aixr_onnx as onnx;
}

#[cfg(feature = "model")]
pub mod model {
    pub use aixr_compact_decoder as compact;
    pub use aixr_decoder as decoder;
    pub use aixr_text_runtime as text;
    pub use aixr_text_session as session;
    pub use aixr_tokenizer as tokenizer;
}

#[cfg(feature = "training")]
pub mod training {
    pub use aixr_collective as collective;
    pub use aixr_nn as nn;
    pub use aixr_training_runtime as runtime;
    pub use aixr_transformer as transformer;
}

#[cfg(feature = "bench")]
pub use aixr_bench as bench;

#[cfg(feature = "vulkan")]
pub use aixr_vulkan as vulkan;

#[cfg(feature = "cuda")]
pub use aixr_cuda as cuda;

/// Compile-time availability; not a device probe or operator capability set.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct BuildFeatures {
    pub math: bool,
    pub grad: bool,
    pub graph: bool,
    pub runtime: bool,
    pub formats: bool,
    pub model: bool,
    pub training: bool,
    pub bench: bool,
    pub vulkan: bool,
}

/// Query which optional namespace families were compiled into this build.
pub const fn build_features() -> BuildFeatures {
    BuildFeatures {
        math: cfg!(feature = "math"),
        grad: cfg!(feature = "grad"),
        graph: cfg!(feature = "graph"),
        runtime: cfg!(feature = "runtime"),
        formats: cfg!(feature = "formats"),
        model: cfg!(feature = "model"),
        training: cfg!(feature = "training"),
        bench: cfg!(feature = "bench"),
        vulkan: cfg!(feature = "vulkan"),
    }
}
