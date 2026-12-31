use crate::{FormulaError, Result};
use std::fmt;

/// Formula scalar types. Floating promotion is never implicit: users must
/// insert an explicit cast. Boolean values have no numerical derivative.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum Type {
    F32,
    F64,
    Bool,
}
impl Type {
    pub fn is_float(self) -> bool {
        matches!(self, Self::F32 | Self::F64)
    }
}
impl fmt::Display for Type {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(match self {
            Self::F32 => "f32",
            Self::F64 => "f64",
            Self::Bool => "bool",
        })
    }
}

/// Floating literal identity is its exact IEEE bit pattern. Thus +0 and -0,
/// F32/F64 and different NaN payloads are not merged by constant CSE.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum Value {
    F32Bits(u32),
    F64Bits(u64),
    Bool(bool),
}
impl Value {
    pub fn f32(x: f32) -> Self {
        Self::F32Bits(x.to_bits())
    }
    pub fn f64(x: f64) -> Self {
        Self::F64Bits(x.to_bits())
    }
    pub fn boolean(x: bool) -> Self {
        Self::Bool(x)
    }
    pub fn ty(self) -> Type {
        match self {
            Self::F32Bits(_) => Type::F32,
            Self::F64Bits(_) => Type::F64,
            Self::Bool(_) => Type::Bool,
        }
    }
    pub fn as_f64(self) -> Option<f64> {
        match self {
            Self::F32Bits(x) => Some(f64::from(f32::from_bits(x))),
            Self::F64Bits(x) => Some(f64::from_bits(x)),
            Self::Bool(_) => None,
        }
    }
    pub fn as_f32(self) -> Option<f32> {
        match self {
            Self::F32Bits(x) => Some(f32::from_bits(x)),
            _ => None,
        }
    }
    pub fn as_bool(self) -> Option<bool> {
        match self {
            Self::Bool(x) => Some(x),
            _ => None,
        }
    }
    pub(crate) fn number(ty: Type, x: f64) -> Result<Self> {
        match ty {
            Type::F32 => Ok(Self::f32(x as f32)),
            Type::F64 => Ok(Self::f64(x)),
            Type::Bool => Err(FormulaError::Type {
                node: None,
                message: "expected floating value type".into(),
            }),
        }
    }
    pub(crate) fn zero(ty: Type) -> Result<Self> {
        Self::number(ty, 0.)
    }
    pub(crate) fn finite(self) -> bool {
        self.as_f64().is_none_or(f64::is_finite)
    }
    pub(crate) fn is_zero(self) -> bool {
        self.as_f64().is_some_and(|x| x == 0.)
    }
}
impl fmt::Display for Value {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match *self {
            Self::F32Bits(x) => write!(f, "{}f32", f32::from_bits(x)),
            Self::F64Bits(x) => write!(f, "{}f64", f64::from_bits(x)),
            Self::Bool(x) => write!(f, "{x}"),
        }
    }
}
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum DomainPolicy {
    /// Require finite input/constants/intermediates and reject mathematical
    /// domain violations (division by zero, log nonpositive, sqrt negative).
    Checked,
    /// Preserve native IEEE floating results. Declared input intervals still
    /// apply; graph type and shape checks are never disabled.
    Ieee,
}
