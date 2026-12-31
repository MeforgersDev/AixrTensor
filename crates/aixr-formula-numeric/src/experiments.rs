//! Experimental analytical kernels for scalar activations. These are
//! mathematical alternatives to direct compositions, not new activation
//! inventions, and not connected to the compiled graph optimizer.
use super::{Error, Result, checked};

#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Jet2 {
    pub value: f64,
    pub first: f64,
    pub second: f64,
}
impl Jet2 {
    fn verify(self) -> Result<Self> {
        checked(self.value, 0)?;
        checked(self.first, 0)?;
        checked(self.second, 0)?;
        Ok(self)
    }
}

/// Piecewise smooth x/(1+|x|). First derivative exists at zero, but the
/// second derivative has opposite one-sided limits; reject that point.
pub fn softsign(x: f64) -> Result<Jet2> {
    checked(x, 0)?;
    if x == 0. {
        return Err(Error::NonSmooth { node: 0 });
    }
    let inv = 1. / (1. + x.abs());
    let first = inv * inv;
    Jet2 {
        value: x * inv,
        first,
        second: -2. * x.signum() * first * inv,
    }
    .verify()
}

/// x * sigmoid(x), also known as SiLU/Swish. Tail derivative uses an
/// exponential of nonpositive magnitude, avoiding unstable exp(-x) and
/// cancellation in sigmoid*(1-sigmoid). This is a stable analytic reference,
/// not an optimization claim over any external framework.
pub fn sigmoid_gate(x: f64) -> Result<Jet2> {
    checked(x, 0)?;
    let e = (-x.abs()).exp();
    let d = 1. + e;
    let s = if x >= 0. { 1. / d } else { e / d };
    let p = e / (d * d);
    // Avoid the overflow of 2*x by arranging the products in tail-safe order.
    let xp = x * p;
    Jet2 {
        value: x * s,
        first: s + xp,
        second: 2. * p + xp * (1. - 2. * s),
    }
    .verify()
}
