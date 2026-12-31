//! Verified functional graph optimization as a native executable service.
use aixr_graph::{
    execute, oracle,
    schema::{Graph, Limits, TensorSet},
};
use aixr_opt::{optimize, OptimizationOptions, OptimizationReport};
use serde::Serialize;
use std::{error::Error as StdError, fmt};

#[derive(Debug)]
pub enum Error {
    Graph(aixr_graph::error::GraphError),
    Optimizer(aixr_opt::OptError),
    Verification(&'static str),
}
impl fmt::Display for Error {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Graph(e) => write!(f, "graph: {e}"),
            Self::Optimizer(e) => write!(f, "optimization: {e}"),
            Self::Verification(reason) => write!(f, "verification failed: {reason}"),
        }
    }
}
impl StdError for Error {}
impl From<aixr_graph::error::GraphError> for Error {
    fn from(e: aixr_graph::error::GraphError) -> Self {
        Self::Graph(e)
    }
}
impl From<aixr_opt::OptError> for Error {
    fn from(e: aixr_opt::OptError) -> Self {
        Self::Optimizer(e)
    }
}
#[derive(Debug, Serialize)]
pub struct VerifiedOptimization {
    pub report: OptimizationReport,
    pub original_vs_oracle: oracle::VerifyReport,
    pub optimized_vs_oracle: oracle::VerifyReport,
    pub exact_original_vs_optimized: oracle::VerifyReport,
}
/// Executes both original and optimized programs through native CPU math,
/// verifies them separately against the original independent F64 oracle,
/// and requires exact observable output parity before presenting the result.
/// The proof pertains to the supplied fixture, not all possible inputs.
pub fn optimize_and_verify(
    graph: &Graph,
    inputs: &TensorSet,
    limits: &Limits,
    options: &OptimizationOptions,
) -> Result<(Graph, VerifiedOptimization), Error> {
    let optimized = optimize(graph, limits, options)?;
    let original = execute(graph, inputs, limits)?.outputs;
    let transformed = optimized.execute(inputs, limits)?.outputs;
    let reference = oracle::reference_outputs(graph, inputs, limits)?;
    let original_vs_oracle = oracle::compare_outputs(&original, &reference, None)?;
    if !original_vs_oracle.passed {
        return Err(Error::Verification(
            "original graph disagrees with independent oracle",
        ));
    }
    let optimized_vs_oracle = oracle::compare_outputs(&transformed, &reference, None)?;
    if !optimized_vs_oracle.passed {
        return Err(Error::Verification(
            "optimized graph disagrees with original independent oracle",
        ));
    }
    let exact_original_vs_optimized = oracle::compare_outputs(
        &transformed,
        &original,
        Some(oracle::Tolerances {
            atol: 0.0,
            rtol: 0.0,
        }),
    )?;
    if !exact_original_vs_optimized.passed {
        return Err(Error::Verification("observable output changed"));
    }
    Ok((
        optimized.graph,
        VerifiedOptimization {
            report: optimized.report,
            original_vs_oracle,
            optimized_vs_oracle,
            exact_original_vs_optimized,
        },
    ))
}
