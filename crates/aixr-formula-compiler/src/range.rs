use crate::{BinaryOp, FormulaError, InputSpec, NodeId, Operation, Result, Type, UnaryOp};

/// Finite inclusive input range. It is a runtime assertion, not an assumption
/// that silently optimizes away checks.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Interval {
    pub lo: f64,
    pub hi: f64,
}
impl Interval {
    pub fn new(lo: f64, hi: f64) -> Result<Self> {
        let r = Self { lo, hi };
        r.validate()?;
        Ok(r)
    }
    pub(crate) fn validate(self) -> Result<()> {
        if !self.lo.is_finite() || !self.hi.is_finite() || self.lo > self.hi {
            return Err(FormulaError::Graph {
                node: None,
                message: "interval must have finite ordered endpoints".into(),
            });
        }
        Ok(())
    }
    pub fn contains(self, value: f64) -> bool {
        value >= self.lo && value <= self.hi
    }
    fn excludes_zero(self) -> bool {
        self.lo > 0. || self.hi < 0.
    }
}

/// Static mathematical domain classification. Even a proven guard still
/// executes native finite-result checks: proving log(x)>0's input domain,
/// for example, does not guarantee every surrounding operation avoids overflow.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum DomainGuard {
    NotApplicable,
    Proven,
    Runtime,
    Impossible,
}

/// Outward-rounded interval enclosure for basic arithmetic. If any endpoint
/// could leave the finite native type, give up the proof rather than assume
/// that the operation remains finite.
fn outward(ty: Type, lo: f64, hi: f64) -> Option<Interval> {
    if !lo.is_finite() || !hi.is_finite() || lo > hi {
        return None;
    }
    let (lo, hi) = match ty {
        Type::F32 => ((lo as f32).next_down() as f64, (hi as f32).next_up() as f64),
        Type::F64 => (lo.next_down(), hi.next_up()),
        Type::Bool => return None,
    };
    if lo.is_finite() && hi.is_finite() {
        Some(Interval { lo, hi })
    } else {
        None
    }
}
fn extrema(values: [f64; 4]) -> Option<(f64, f64)> {
    if values.iter().any(|x| !x.is_finite()) {
        return None;
    }
    Some((
        values.into_iter().fold(f64::INFINITY, f64::min),
        values.into_iter().fold(f64::NEG_INFINITY, f64::max),
    ))
}

pub(crate) fn infer_range(
    op: Operation,
    ty: Type,
    inputs: &[InputSpec],
    range: impl Fn(NodeId) -> Option<Interval>,
) -> Option<Interval> {
    match op {
        Operation::Input(i) => inputs.get(i)?.interval,
        Operation::Constant(value) => {
            let x = value.as_f64()?;
            x.is_finite().then_some(Interval { lo: x, hi: x })
        }
        Operation::Unary { kind, x } => {
            let a = range(x)?;
            match kind {
                UnaryOp::Neg => outward(ty, -a.hi, -a.lo),
                UnaryOp::Abs => {
                    let hi = a.lo.abs().max(a.hi.abs());
                    let lo = if a.excludes_zero() {
                        a.lo.abs().min(a.hi.abs())
                    } else {
                        0.
                    };
                    let mut r = outward(ty, lo, hi)?;
                    r.lo = r.lo.max(0.);
                    Some(r)
                }
                UnaryOp::Relu => {
                    let mut r = outward(ty, a.lo.max(0.), a.hi.max(0.))?;
                    r.lo = r.lo.max(0.);
                    Some(r)
                }
                // Bounded finite-input activations have conservative known
                // output ranges; do not rely on a transcendental endpoint
                // approximation for strict proof of positive/negative domains.
                UnaryOp::Tanh | UnaryOp::Sin | UnaryOp::Cos => Some(Interval { lo: -1., hi: 1. }),
                UnaryOp::Sigmoid => Some(Interval { lo: 0., hi: 1. }),
                UnaryOp::Sqrt if a.lo >= 0. => Some(Interval {
                    lo: 0.,
                    hi: match ty {
                        Type::F32 => f32::MAX as f64,
                        Type::F64 => f64::MAX,
                        Type::Bool => return None,
                    },
                }),
                _ => None,
            }
        }
        Operation::Binary { kind, a, b } => {
            let a = range(a)?;
            let b = range(b)?;
            let (lo, hi) = match kind {
                BinaryOp::Add => (a.lo + b.lo, a.hi + b.hi),
                BinaryOp::Sub => (a.lo - b.hi, a.hi - b.lo),
                BinaryOp::Mul => extrema([a.lo * b.lo, a.lo * b.hi, a.hi * b.lo, a.hi * b.hi])?,
                BinaryOp::Div if b.excludes_zero() => {
                    extrema([a.lo / b.lo, a.lo / b.hi, a.hi / b.lo, a.hi / b.hi])?
                }
                BinaryOp::Div => return None,
                BinaryOp::Min => (a.lo.min(b.lo), a.hi.min(b.hi)),
                BinaryOp::Max => (a.lo.max(b.lo), a.hi.max(b.hi)),
            };
            outward(ty, lo, hi)
        }
        Operation::Select {
            when_true,
            when_false,
            ..
        } => {
            let a = range(when_true)?;
            let b = range(when_false)?;
            Some(Interval {
                lo: a.lo.min(b.lo),
                hi: a.hi.max(b.hi),
            })
        }
        Operation::Cast { input, .. } => {
            let a = range(input)?;
            outward(ty, a.lo, a.hi)
        }
        _ => None,
    }
}

pub(crate) fn guard(op: Operation, range: impl Fn(NodeId) -> Option<Interval>) -> DomainGuard {
    use DomainGuard::*;
    match op {
        Operation::Unary {
            kind: UnaryOp::Log,
            x,
        } => match range(x) {
            Some(r) if r.lo > 0. => Proven,
            Some(r) if r.hi <= 0. => Impossible,
            _ => Runtime,
        },
        Operation::Unary {
            kind: UnaryOp::Sqrt,
            x,
        } => match range(x) {
            Some(r) if r.lo >= 0. => Proven,
            Some(r) if r.hi < 0. => Impossible,
            _ => Runtime,
        },
        Operation::Binary {
            kind: BinaryOp::Div,
            b,
            ..
        }
        | Operation::Unary {
            kind: UnaryOp::PowI(i32::MIN..=-1),
            x: b,
        } => match range(b) {
            Some(r) if r.excludes_zero() => Proven,
            Some(r) if r.lo == 0. && r.hi == 0. => Impossible,
            _ => Runtime,
        },
        _ => NotApplicable,
    }
}
