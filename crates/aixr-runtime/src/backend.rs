//! Internal dispatch boundary. Native CPU is the only registered production backend.
//! A future accelerator backend must implement actual execution and explicit device
//! resource/transfer semantics before being exposed in the public device table.
use crate::{Error, Result};
use aixr_graph::schema::TensorSet;
use aixr_graph::{Graph, Limits, RunReport};

pub(crate) trait GraphBackend: Send + Sync {
    fn dispatch(&self, graph: &Graph, inputs: &TensorSet, limits: &Limits) -> Result<RunReport>;
}
pub(crate) struct NativeCpu;
impl GraphBackend for NativeCpu {
    fn dispatch(&self, graph: &Graph, inputs: &TensorSet, limits: &Limits) -> Result<RunReport> {
        let report = aixr_graph::execute(graph, inputs, limits)
            .map_err(|e| Error::GraphExecution(e.to_string()))?;
        if report.device != "cpu" || report.fallback_used || report.vulkan.is_some() {
            return Err(Error::Internal(
                "native CPU dispatch returned another backend",
            ));
        }
        Ok(report)
    }
}
