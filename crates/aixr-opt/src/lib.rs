//! Verified optimizer for the AXT v1 functional graph schema.
//!
//! The input and output graphs are validated through the real graph verifier;
//! transformations operate on typed nodes, never text substitutions. Only
//! deterministic functional nodes are eligible for structural CSE. Constant
//! folding invokes the real native CPU graph executor and is explicitly
//! bounded. No floating-point reassociation or guessed performance claims.
mod error;
mod fold;
mod liveness;
mod optimizer;
mod pipeline;
mod topology;

pub use error::{OptError, Result};
pub use liveness::{analyze_liveness, LivenessReport, ValueLifetime};
pub use optimizer::{
    optimize, FoldEvent, FoldSkip, OptimizationOptions, OptimizationReport, OptimizedGraph,
};
pub use pipeline::{
    optimize_pipeline, Pass, PipelineOptions, PipelineReport, PipelineResult, Stage, Stop,
};

pub mod dialect;
pub mod effect_ir;
pub mod typed;
pub mod typed_cache;
pub mod typed_fusion;

pub mod block_search;
pub mod parameter_stage;
pub mod region_memory;
