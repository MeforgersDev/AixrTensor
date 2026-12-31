//! Static ONNX opset-13 importer. Does not invoke an external runtime.
mod lower;
mod proto;
mod wire;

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
