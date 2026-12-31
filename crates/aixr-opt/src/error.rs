use std::fmt;

#[derive(Debug)]
pub enum OptError {
    Graph(aixr_graph::GraphError),
    ArithmeticOverflow(&'static str),
    Invariant(String),
    Unsupported(String),
}

pub type Result<T> = std::result::Result<T, OptError>;

impl fmt::Display for OptError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Graph(e) => write!(f, "graph optimization: {e}"),
            Self::ArithmeticOverflow(context) => {
                write!(f, "optimizer arithmetic overflow: {context}")
            }
            Self::Invariant(message) => write!(f, "optimizer invariant: {message}"),
            Self::Unsupported(message) => write!(f, "optimizer unsupported: {message}"),
        }
    }
}

impl std::error::Error for OptError {
    fn source(&self) -> Option<&(dyn std::error::Error + 'static)> {
        match self {
            Self::Graph(e) => Some(e),
            _ => None,
        }
    }
}

impl From<aixr_graph::GraphError> for OptError {
    fn from(e: aixr_graph::GraphError) -> Self {
        Self::Graph(e)
    }
}

pub(crate) fn checked_add(a: usize, b: usize, context: &'static str) -> Result<usize> {
    a.checked_add(b)
        .ok_or(OptError::ArithmeticOverflow(context))
}

pub(crate) fn checked_mul(a: usize, b: usize, context: &'static str) -> Result<usize> {
    a.checked_mul(b)
        .ok_or(OptError::ArithmeticOverflow(context))
}

pub(crate) fn checked_sub(a: usize, b: usize, context: &'static str) -> Result<usize> {
    a.checked_sub(b)
        .ok_or_else(|| OptError::Invariant(format!("{context}: accounting underflow")))
}
