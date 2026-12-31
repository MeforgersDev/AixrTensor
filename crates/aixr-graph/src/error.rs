use std::{error::Error, fmt};

#[derive(Debug)]
pub enum GraphError {
    Io(std::io::Error),
    Json(serde_json::Error),
    Validation(String),
    Limit(String),
    Execution { node: String, detail: String },
    Verification(String),
    Unsupported(String),
    AdapterIdentity(String),
}

pub type Result<T> = std::result::Result<T, GraphError>;

impl fmt::Display for GraphError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Io(e) => write!(f, "I/O: {e}"),
            Self::Json(e) => write!(f, "JSON: {e}"),
            Self::Validation(s) => write!(f, "invalid graph: {s}"),
            Self::Limit(s) => write!(f, "resource limit: {s}"),
            Self::Execution { node, detail } => write!(f, "node {node}: {detail}"),
            Self::Verification(s) => write!(f, "verification: {s}"),
            Self::Unsupported(s) => write!(f, "unsupported: {s}"),
            Self::AdapterIdentity(s) => write!(f, "adapter identity: {s}"),
        }
    }
}
impl Error for GraphError {
    fn source(&self) -> Option<&(dyn Error + 'static)> {
        match self {
            Self::Io(e) => Some(e),
            Self::Json(e) => Some(e),
            _ => None,
        }
    }
}
impl From<std::io::Error> for GraphError {
    fn from(e: std::io::Error) -> Self {
        Self::Io(e)
    }
}
impl From<serde_json::Error> for GraphError {
    fn from(e: serde_json::Error) -> Self {
        Self::Json(e)
    }
}
