//! Native immutable parameter updates. No external optimizer or tensor engine
//! is used; each arithmetic operation dispatches to aixr-core CPU operators.

use crate::vjp::scalar;
use aixr_core::{ops, DType, Error, Result, Tensor};

fn validate_parameter(parameter: &Tensor, gradient: &Tensor) -> Result<()> {
    if parameter.shape() != gradient.shape() {
        return Err(Error::Shape(format!(
            "optimizer gradient shape {:?} does not match parameter {:?}",
            gradient.shape(),
            parameter.shape()
        )));
    }
    if parameter.dtype() != gradient.dtype() {
        return Err(Error::DType(
            "optimizer gradient dtype must match parameter".into(),
        ));
    }
    Ok(())
}

fn validate_nonnegative(name: &str, value: f64) -> Result<()> {
    if !value.is_finite() || value < 0.0 {
        return Err(Error::InvalidArgument(format!(
            "{name} must be finite and nonnegative"
        )));
    }
    Ok(())
}

/// One native SGD update without momentum or weight decay:
/// `parameter - learning_rate * gradient`. Inputs are never mutated.
pub fn sgd_step(parameter: &Tensor, gradient: &Tensor, learning_rate: f64) -> Result<Tensor> {
    Sgd::new(learning_rate)?.step(parameter, gradient)
}

/// Stateless stochastic gradient descent, optionally with coupled L2 weight
/// decay. Repeated updates consume the previously returned parameter tensor.
#[derive(Debug, Clone, Copy)]
pub struct Sgd {
    learning_rate: f64,
    weight_decay: f64,
}

impl Sgd {
    pub fn new(learning_rate: f64) -> Result<Self> {
        validate_nonnegative("learning rate", learning_rate)?;
        Ok(Self {
            learning_rate,
            weight_decay: 0.0,
        })
    }

    /// Configure classic coupled L2 decay: add `weight_decay * parameter`
    /// to the gradient before the step.
    pub fn with_weight_decay(mut self, weight_decay: f64) -> Result<Self> {
        validate_nonnegative("weight decay", weight_decay)?;
        self.weight_decay = weight_decay;
        Ok(self)
    }

    pub fn learning_rate(&self) -> f64 {
        self.learning_rate
    }

    pub fn weight_decay(&self) -> f64 {
        self.weight_decay
    }

    pub fn step(&self, parameter: &Tensor, gradient: &Tensor) -> Result<Tensor> {
        validate_parameter(parameter, gradient)?;
        let effective_gradient = if self.weight_decay == 0.0 {
            gradient.clone()
        } else {
            let penalty = ops::mul(parameter, &scalar(self.weight_decay, parameter.dtype())?)?;
            ops::add(gradient, &penalty)?
        };
        let update = ops::mul(
            &effective_gradient,
            &scalar(self.learning_rate, parameter.dtype())?,
        )?;
        ops::sub(parameter, &update)
    }
}

/// AdamW hyperparameters. Beta coefficients use [0, 1); epsilon must be
/// strictly positive and representable in the parameter dtype.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct AdamWConfig {
    pub learning_rate: f64,
    pub beta1: f64,
    pub beta2: f64,
    pub epsilon: f64,
    pub weight_decay: f64,
}

impl Default for AdamWConfig {
    fn default() -> Self {
        Self {
            learning_rate: 1e-3,
            beta1: 0.9,
            beta2: 0.999,
            epsilon: 1e-8,
            weight_decay: 0.01,
        }
    }
}

impl AdamWConfig {
    fn validate(self, dtype: DType) -> Result<()> {
        validate_nonnegative("learning rate", self.learning_rate)?;
        validate_nonnegative("weight decay", self.weight_decay)?;
        for (name, value) in [("beta1", self.beta1), ("beta2", self.beta2)] {
            if !value.is_finite() || !(0.0..1.0).contains(&value) {
                return Err(Error::InvalidArgument(format!("{name} must be in [0, 1)")));
            }
        }
        if !self.epsilon.is_finite() || self.epsilon <= 0.0 {
            return Err(Error::InvalidArgument(
                "epsilon must be finite and positive".into(),
            ));
        }
        if dtype == DType::F32 && (!(self.epsilon as f32).is_finite() || self.epsilon as f32 <= 0.0)
        {
            return Err(Error::DType(
                "epsilon must remain finite and positive in F32".into(),
            ));
        }
        if !(self.learning_rate * self.weight_decay).is_finite() {
            return Err(Error::InvalidArgument(
                "learning-rate/decay product overflows".into(),
            ));
        }
        Ok(())
    }
}

/// State for one parameter tensor. Moment buffers are immutable Tensor values
/// and can be retained for an in-memory checkpoint. Storage serialization is
/// a separate concern; the step counter and both moments must be preserved.
#[derive(Debug, Clone)]
pub struct AdamWState {
    first_moment: Tensor,
    second_moment: Tensor,
    step: u64,
}

impl AdamWState {
    pub fn first_moment(&self) -> &Tensor {
        &self.first_moment
    }

    pub fn second_moment(&self) -> &Tensor {
        &self.second_moment
    }

    pub fn step_count(&self) -> u64 {
        self.step
    }

    /// Construct state from explicit moment data and step count. This is
    /// useful for restoring validated serialized state; shapes and dtypes
    /// are required to agree.
    pub fn from_parts(first_moment: Tensor, second_moment: Tensor, step: u64) -> Result<Self> {
        validate_parameter(&first_moment, &second_moment)?;
        // A negative squared-gradient EMA cannot arise from finite valid
        // inputs. Reject invalid restored state rather than taking sqrt.
        if second_moment.to_vec_f64()?.iter().any(|v| *v < 0.0) {
            return Err(Error::InvalidArgument(
                "negative second moment in AdamW state".into(),
            ));
        }
        if step == 0
            && (first_moment.to_vec_f64()?.iter().any(|v| *v != 0.0)
                || second_moment.to_vec_f64()?.iter().any(|v| *v != 0.0))
        {
            return Err(Error::InvalidArgument(
                "step-zero AdamW moments must be zero".into(),
            ));
        }
        Ok(Self {
            first_moment,
            second_moment,
            step,
        })
    }
}

/// AdamW optimizer state for a single parameter. Use independent instances
/// for different parameters, including parameters with identical shapes.
/// Updates are transactional: if any native tensor operation fails, no
/// moments or step counter are replaced.
#[derive(Debug)]
pub struct AdamW {
    config: AdamWConfig,
    state: AdamWState,
}

impl AdamW {
    pub fn new(parameter: &Tensor, config: AdamWConfig) -> Result<Self> {
        config.validate(parameter.dtype())?;
        let state = AdamWState {
            first_moment: Tensor::zeros(parameter.shape(), parameter.dtype())?,
            second_moment: Tensor::zeros(parameter.shape(), parameter.dtype())?,
            step: 0,
        };
        Ok(Self { config, state })
    }

    pub fn from_state(config: AdamWConfig, state: AdamWState) -> Result<Self> {
        config.validate(state.first_moment.dtype())?;
        validate_parameter(&state.first_moment, &state.second_moment)?;
        Ok(Self { config, state })
    }

    pub fn config(&self) -> AdamWConfig {
        self.config
    }

    pub fn state(&self) -> &AdamWState {
        &self.state
    }

    /// Compute one bias-corrected, decoupled weight-decay AdamW step.
    /// Moments are computed in the floating-point parameter dtype; scalar
    /// bias-correction denominators are first calculated stably in f64.
    pub fn step(&mut self, parameter: &Tensor, gradient: &Tensor) -> Result<Tensor> {
        validate_parameter(parameter, gradient)?;
        validate_parameter(parameter, &self.state.first_moment)?;
        validate_parameter(parameter, &self.state.second_moment)?;

        let c = self.config;
        let t = self.state.step.checked_add(1).ok_or(Error::Overflow)?;
        let dtype = parameter.dtype();
        let constant = |v| scalar(v, dtype);

        let old_m = ops::mul(&self.state.first_moment, &constant(c.beta1)?)?;
        let gradient_term = ops::mul(gradient, &constant(1.0 - c.beta1)?)?;
        let m = ops::add(&old_m, &gradient_term)?;
        let old_v = ops::mul(&self.state.second_moment, &constant(c.beta2)?)?;
        let gradient_sq = ops::mul(gradient, gradient)?;
        let gradient_sq_term = ops::mul(&gradient_sq, &constant(1.0 - c.beta2)?)?;
        let v = ops::add(&old_v, &gradient_sq_term)?;

        // 1-beta^t, written using exp_m1 to retain precision when beta is
        // near one; beta=0 naturally gives a correction factor of one.
        let correction = |beta: f64| -((t as f64) * beta.ln()).exp_m1();
        let m_hat = ops::div(&m, &constant(correction(c.beta1))?)?;
        let v_hat = ops::div(&v, &constant(correction(c.beta2))?)?;
        let denominator = ops::add(&ops::sqrt(&v_hat)?, &constant(c.epsilon)?)?;
        let direction = ops::div(&m_hat, &denominator)?;
        let update = ops::mul(&direction, &constant(c.learning_rate)?)?;
        let decayed_parameter = ops::mul(
            parameter,
            &constant(1.0 - c.learning_rate * c.weight_decay)?,
        )?;
        let updated = ops::sub(&decayed_parameter, &update)?;

        // Commit state only after the returned parameter was successfully
        // produced by all native operations.
        self.state = AdamWState {
            first_moment: m,
            second_moment: v,
            step: t,
        };
        Ok(updated)
    }
}
