//! Native neural-network modules and transactional mini-batch training built
//! directly on AixrTensor's immutable CPU Tensor and reverse-mode Tape.
//! No external tensor framework, inference service or Python dependency.
//!
//! The checkpoint codec is a versioned, bounded binary data format with no
//! executable objects. It preserves typed tensor bits and all optimizer/RNG
//! state needed for deterministic continuation in the same runtime build.

mod checkpoint;
mod data;
mod model;
mod optimizer;
mod rng;
mod trainer;

pub use checkpoint::CheckpointLimits;
pub use data::{Batch, Dataset, Targets};
pub use model::{
    Activation, ForwardPass, LayerSpec, Mode, Parameter, ParameterId, ParameterStore, Sequential,
};
pub use optimizer::OptimizerConfig;
pub use rng::SeededRng;
pub use trainer::{EpochMetrics, StepMetrics, Trainer};
