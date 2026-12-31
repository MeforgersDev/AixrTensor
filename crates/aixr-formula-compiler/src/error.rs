use std::fmt;

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum FormulaError {
    Limit {
        resource: &'static str,
        actual: usize,
        maximum: usize,
    },
    Graph {
        node: Option<usize>,
        message: String,
    },
    Type {
        node: Option<usize>,
        message: String,
    },
    Domain {
        node: usize,
        message: String,
    },
    Input {
        index: usize,
        message: String,
    },
    Parse {
        offset: usize,
        message: String,
    },
    Allocation(&'static str),
    Overflow,
    Tensor(String),
}

pub type Result<T> = std::result::Result<T, FormulaError>;

impl fmt::Display for FormulaError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Limit {
                resource,
                actual,
                maximum,
            } => write!(f, "formula {resource} limit exceeded: {actual} > {maximum}"),
            Self::Graph { node, message } => {
                write!(f, "formula graph error at {node:?}: {message}")
            }
            Self::Type { node, message } => write!(f, "formula type error at {node:?}: {message}"),
            Self::Domain { node, message } => {
                write!(f, "formula domain error at node {node}: {message}")
            }
            Self::Input { index, message } => write!(f, "formula input {index}: {message}"),
            Self::Parse { offset, message } => {
                write!(f, "formula parse error at byte {offset}: {message}")
            }
            Self::Allocation(resource) => write!(f, "formula allocation failed: {resource}"),
            Self::Overflow => f.write_str("formula size or index overflow"),
            Self::Tensor(message) => write!(f, "formula tensor error: {message}"),
        }
    }
}
impl std::error::Error for FormulaError {}
impl From<aixr_core::Error> for FormulaError {
    fn from(e: aixr_core::Error) -> Self {
        Self::Tensor(e.to_string())
    }
}
pub(crate) fn limit(name: &'static str, actual: usize, maximum: usize) -> Result<()> {
    if actual > maximum {
        Err(FormulaError::Limit {
            resource: name,
            actual,
            maximum,
        })
    } else {
        Ok(())
    }
}
pub(crate) fn reserve<T>(n: usize, name: &'static str) -> Result<Vec<T>> {
    let mut v = Vec::new();
    v.try_reserve_exact(n)
        .map_err(|_| FormulaError::Allocation(name))?;
    Ok(v)
}
