//! Native frequency-plan implementation. The mathematical interface can
//! independently exercise partial adjacent/split rotary geometry.
use crate::{finite, Error, Result};
use aixr_model_loader::advanced::{Rotary, Scaling};

#[derive(Debug, Clone)]
pub struct RotaryPlan {
    coefficients: Vec<f64>,
    magnitude: f64,
    dimension: usize,
    head: usize,
    split: bool,
}
impl RotaryPlan {
    pub fn new(spec: &Rotary, head: usize, split: bool, factors: Option<&[f32]>) -> Result<Self> {
        let d = spec.dimension;
        if d == 0
            || d > head
            || !d.is_multiple_of(2)
            || head == 0
            || spec.base <= 1.
            || !spec.base.is_finite()
            || !spec.factor.is_finite()
            || spec.factor <= 0.
            || !spec.magnitude.is_finite()
            || spec.magnitude <= 0.
            || spec.original_context == 0
            || !spec.beta_fast.is_finite()
            || !spec.beta_slow.is_finite()
            || spec.beta_fast <= spec.beta_slow
            || spec.beta_slow <= 0.
            || !spec.extrapolation.is_finite()
            || !(0. ..=1.).contains(&spec.extrapolation)
        {
            return Err(Error::Metadata("rotary parameters"));
        }
        if factors.is_some_and(|f| f.len() != d / 2 || f.iter().any(|v| !v.is_finite() || *v <= 0.))
        {
            return Err(Error::Metadata("rotary frequencies"));
        }
        let mut coefficients = Vec::new();
        coefficients
            .try_reserve_exact(d / 2)
            .map_err(|_| Error::Allocation)?;
        let correction = |beta: f64| {
            (d as f64) * ((spec.original_context as f64) / (std::f64::consts::TAU * beta)).ln()
                / (2. * spec.base.ln())
        };
        let low = correction(spec.beta_fast).floor().max(0.);
        let high = correction(spec.beta_slow).ceil().min((d - 1) as f64);
        for j in 0..d / 2 {
            let raw =
                spec.base.powf(-2. * j as f64 / d as f64) / factors.map_or(1., |v| v[j] as f64);
            let scale = if spec.scaling == Scaling::None {
                1.
            } else {
                1. / spec.factor
            };
            let mixed = if spec.scaling == Scaling::Yarn {
                let t = 1. - ((j as f64 - low) / (high - low).max(0.001)).clamp(0., 1.);
                let ext = t * spec.extrapolation;
                (1. - ext) * scale + ext
            } else {
                scale
            };
            let frequency = raw * mixed;
            if !frequency.is_finite() || frequency <= 0. {
                return Err(Error::Metadata("rotary coefficient"));
            }
            coefficients.push(frequency);
        }
        Ok(Self {
            coefficients,
            magnitude: spec.magnitude,
            dimension: d,
            head,
            split,
        })
    }
    pub fn coefficients(&self) -> &[f64] {
        &self.coefficients
    }
    pub fn magnitude(&self) -> f64 {
        self.magnitude
    }
    pub fn apply(&self, x: &mut [f32], position: usize) -> Result<()> {
        if !x.len().is_multiple_of(self.head) || position > u32::MAX as usize {
            return Err(Error::Metadata("rotary geometry"));
        }
        finite(x)?;
        for h in x.chunks_exact_mut(self.head) {
            for (i, &frequency) in self.coefficients.iter().enumerate() {
                let angle = (position as f64) * frequency;
                let (s, c) = angle.sin_cos();
                let (a, b) = if self.split {
                    (i, i + self.dimension / 2)
                } else {
                    (i * 2, i * 2 + 1)
                };
                let lhs = h[a] as f64;
                let rhs = h[b] as f64;
                h[a] = (self.magnitude * (lhs * c - rhs * s)) as f32;
                h[b] = (self.magnitude * (lhs * s + rhs * c)) as f32;
            }
        }
        finite(x)
    }
}
