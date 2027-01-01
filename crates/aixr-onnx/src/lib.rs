//! Static ONNX opset-13 importer. Does not invoke an external runtime.
mod external;
mod functions;
mod trusted;
pub use functions::import_typed_functions;
pub use trusted::{CustomHandle, CustomKey, CustomRegistry};
mod lower;
pub use external::{load_typed_external, ExternalLimits};
mod proto;
mod sequence;
mod typed;
pub use sequence::{
    import_sequence, SequenceDeclaration, SequenceLimits, SequenceModel, SequenceReport,
    SequenceSet, SequenceTensor, SequenceValue,
};
mod typed_proto;
mod wire;
#[cfg(feature = "vulkan-coverage")]
pub use typed::ResidentRegionReport;
pub use typed::{
    import_control, load_control, RegionLimits, RegionOptimizationTrace, RegionReport, RegionTrace,
    TypedControlModel,
};
pub use typed::{
    import_typed, load_typed, PlanLimits, PlanStats, ShapeBounds, TypedOnnxModel, TypedOnnxSession,
};
pub use typed_proto::{Declaration, Dimension};

use aixr_graph::{Graph, Limits};
use std::{error::Error, fmt, path::Path};

#[derive(Debug)]
pub struct ImportError(String);
impl fmt::Display for ImportError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(&self.0)
    }
}
impl Error for ImportError {}
pub type Result<T> = std::result::Result<T, ImportError>;
fn invalid(m: impl Into<String>) -> ImportError {
    ImportError(m.into())
}
impl From<aixr_graph::GraphError> for ImportError {
    fn from(e: aixr_graph::GraphError) -> Self {
        invalid(e.to_string())
    }
}

/// Import a bounded ModelProto and validate the lowered native graph before
/// returning. The only external input format is the graph runtime's own
/// JSON/SafeTensors input; no external ONNX tensor file is ever opened.
pub fn import(bytes: &[u8], limits: &Limits) -> Result<Graph> {
    if bytes.len() > limits.graph_file_bytes {
        return Err(invalid("ONNX model exceeds graph byte limit"));
    }
    let graph = proto::model(bytes, limits)?;
    lower::lower(graph, limits)
}

pub fn load(path: &Path, limits: &Limits) -> Result<Graph> {
    import(
        &aixr_graph::io::read_bounded(path, limits.graph_file_bytes)?,
        limits,
    )
}
