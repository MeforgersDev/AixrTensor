//! Local first and second partials; all derivatives are classical branch
//! derivatives. Use quotient forms avoiding unnecessary squared denominators.
use super::{BinaryOp, Error, Record, Result, UnaryOp};

fn sigmoid(x: f64) -> f64 {
    if x >= 0. {
        1. / (1. + (-x).exp())
    } else {
        let e = x.exp();
        e / (1. + e)
    }
}
pub(super) fn unary_primal(kind: UnaryOp, x: f64) -> f64 {
    match kind {
        UnaryOp::Neg => -x,
        UnaryOp::Abs => x.abs(),
        UnaryOp::Relu => {
            if x > 0. {
                x
            } else {
                0.
            }
        }
        UnaryOp::Exp => x.exp(),
        UnaryOp::Log => x.ln(),
        UnaryOp::Sqrt => x.sqrt(),
        UnaryOp::Sin => x.sin(),
        UnaryOp::Cos => x.cos(),
        UnaryOp::Tanh => x.tanh(),
        UnaryOp::Sigmoid => sigmoid(x),
        UnaryOp::Softplus => x.max(0.) + (-x.abs()).exp().ln_1p(),
        UnaryOp::PowI(n) => x.powi(n),
    }
}
pub(super) fn binary_primal(kind: BinaryOp, a: f64, b: f64) -> f64 {
    match kind {
        BinaryOp::Add => a + b,
        BinaryOp::Sub => a - b,
        BinaryOp::Mul => a * b,
        BinaryOp::Div => a / b,
        BinaryOp::Min => {
            if a == 0. && b == 0. {
                if a.is_sign_negative() || b.is_sign_negative() {
                    -0.
                } else {
                    0.
                }
            } else if a < b {
                a
            } else {
                b
            }
        }
        BinaryOp::Max => {
            if a == 0. && b == 0. {
                if a.is_sign_negative() && b.is_sign_negative() {
                    -0.
                } else {
                    0.
                }
            } else if a > b {
                a
            } else {
                b
            }
        }
    }
}

pub(super) fn unary_derivatives(kind: UnaryOp, x: f64, y: f64, node: usize) -> Result<(f64, f64)> {
    Ok(match kind {
        UnaryOp::Neg => (-1., 0.),
        UnaryOp::Abs | UnaryOp::Relu if x == 0. => return Err(Error::NonSmooth { node }),
        UnaryOp::Abs => (x.signum(), 0.),
        UnaryOp::Relu => (if x > 0. { 1. } else { 0. }, 0.),
        UnaryOp::Exp => (y, y),
        UnaryOp::Log => {
            let p = 1. / x;
            (p, -p * p)
        }
        UnaryOp::Sqrt if x == 0. => return Err(Error::NonSmooth { node }),
        UnaryOp::Sqrt => {
            let p = 0.5 / y;
            (p, -0.5 * p / x)
        }
        UnaryOp::Sin => (x.cos(), -y),
        UnaryOp::Cos => (-x.sin(), -y),
        UnaryOp::Tanh => {
            // More accurate than 1-tanh(x)^2 in the saturated tail.
            let e = (-2. * x.abs()).exp();
            let p = 4. * e / (1. + e).powi(2);
            (p, -2. * y * p)
        }
        UnaryOp::Sigmoid | UnaryOp::Softplus => {
            let e = (-x.abs()).exp();
            let p = e / (1. + e).powi(2);
            if kind == UnaryOp::Sigmoid {
                (p, p * (1. - 2. * y))
            } else {
                (sigmoid(x), p)
            }
        }
        UnaryOp::PowI(0) => (0., 0.),
        UnaryOp::PowI(1) => (1., 0.),
        UnaryOp::PowI(n) => {
            let k = f64::from(n);
            (k * x.powi(n - 1), k * (k - 1.) * x.powi(n - 2))
        }
    })
}

/// (partial_a, partial_b, directional partial_a, directional partial_b).
pub(super) fn binary_derivatives(
    kind: BinaryOp,
    a: Record,
    b: Record,
    y: f64,
    node: usize,
) -> Result<(f64, f64, f64, f64)> {
    Ok(match kind {
        BinaryOp::Add => (1., 1., 0., 0.),
        BinaryOp::Sub => (1., -1., 0., 0.),
        BinaryOp::Mul => (b.value, a.value, b.tangent, a.tangent),
        BinaryOp::Div => {
            let pa = if a.depends { 1. / b.value } else { 0. };
            let pb = if b.depends { -y / b.value } else { 0. };
            let ratio = if b.depends { b.tangent / b.value } else { 0. };
            let dpa = if a.depends { -pa * ratio } else { 0. };
            let dpb = if b.depends {
                -(a.tangent / b.value) / b.value - 2. * pb * ratio
            } else {
                0.
            };
            (pa, pb, dpa, dpb)
        }
        BinaryOp::Min | BinaryOp::Max => {
            if a.value == b.value {
                return Err(Error::NonSmooth { node });
            }
            let left = if kind == BinaryOp::Min {
                a.value < b.value
            } else {
                a.value > b.value
            };
            (
                if left { 1. } else { 0. },
                if left { 0. } else { 1. },
                0.,
                0.,
            )
        }
    })
}
