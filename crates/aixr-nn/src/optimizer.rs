use crate::model::{ForwardPass, ParameterStore};
use aixr_autograd::{AdamW, AdamWConfig, AdamWState, Gradients, Sgd};
use aixr_core::{DType, Error, Result, Tensor};

#[derive(Debug, Clone, Copy, PartialEq)]
pub enum OptimizerConfig {
    Sgd {
        learning_rate: f64,
        weight_decay: f64,
    },
    AdamW(AdamWConfig),
}

impl OptimizerConfig {
    pub(crate) fn validate(self, dtype: DType) -> Result<()> {
        match self {
            Self::Sgd {
                learning_rate,
                weight_decay,
            } => {
                Sgd::new(learning_rate)?.with_weight_decay(weight_decay)?;
            }
            Self::AdamW(c) => {
                AdamW::new(&Tensor::zeros(&[], dtype)?, c)?;
            }
        }
        Ok(())
    }
}

#[derive(Debug)]
pub(crate) struct Optimizer {
    pub(crate) config: OptimizerConfig,
    pub(crate) states: Vec<Option<AdamWState>>,
}

pub(crate) fn all_finite(t: &Tensor) -> Result<bool> {
    Ok(match t.dtype() {
        DType::F32 => t.to_vec_f32()?.iter().all(|x| x.is_finite()),
        DType::F64 => t.to_vec_f64()?.iter().all(|x| x.is_finite()),
    })
}

impl Optimizer {
    pub(crate) fn new(
        config: OptimizerConfig,
        parameters: &ParameterStore,
        dtype: DType,
    ) -> Result<Self> {
        config.validate(dtype)?;
        let mut states = Vec::new();
        states
            .try_reserve_exact(parameters.len())
            .map_err(|_| Error::Allocation("optimizer parameter state slots".into()))?;
        for p in parameters.ordered() {
            let state = match config {
                OptimizerConfig::Sgd { .. } => None,
                OptimizerConfig::AdamW(c) => Some(AdamW::new(p.value(), c)?.state().clone()),
            };
            states.push(state);
        }
        Ok(Self { config, states })
    }

    pub(crate) fn from_states(
        config: OptimizerConfig,
        states: Vec<Option<AdamWState>>,
        parameters: &ParameterStore,
        dtype: DType,
    ) -> Result<Self> {
        config.validate(dtype)?;
        if states.len() != parameters.len() {
            return Err(Error::Shape(
                "optimizer state/parameter count mismatch".into(),
            ));
        }
        for (p, s) in parameters.ordered().iter().zip(&states) {
            match (config, s) {
                (OptimizerConfig::Sgd { .. }, None) => {}
                (OptimizerConfig::AdamW(c), Some(s)) => {
                    crate::model::validate_same(p.value(), s.first_moment())?;
                    crate::model::validate_same(p.value(), s.second_moment())?;
                    if !all_finite(s.first_moment())? || !all_finite(s.second_moment())? {
                        return Err(Error::InvalidArgument(
                            "non-finite AdamW checkpoint moments".into(),
                        ));
                    }
                    AdamW::from_state(c, s.clone())?;
                }
                _ => {
                    return Err(Error::InvalidArgument(
                        "optimizer configuration does not match saved state".into(),
                    ))
                }
            }
        }
        Ok(Self { config, states })
    }

    /// Compute complete parameter replacements and state in temporary values.
    /// No state is committed until every trainable parameter succeeds.
    pub(crate) fn stage(
        &self,
        parameters: &ParameterStore,
        pass: &ForwardPass,
        grads: &Gradients,
    ) -> Result<(Vec<Tensor>, Vec<Option<AdamWState>>)> {
        if self.states.len() != parameters.len() || pass.bindings().len() != parameters.len() {
            return Err(Error::Shape(
                "optimizer/tape binding parameter count mismatch".into(),
            ));
        }
        let mut values = Vec::new();
        let mut states = Vec::new();
        values
            .try_reserve_exact(parameters.len())
            .map_err(|_| Error::Allocation("optimizer replacements".into()))?;
        states
            .try_reserve_exact(parameters.len())
            .map_err(|_| Error::Allocation("optimizer new states".into()))?;
        for (index, p) in parameters.ordered().iter().enumerate() {
            let old = self.states[index].as_ref();
            if !p.trainable() {
                values.push(p.value().clone());
                states.push(old.cloned());
                continue;
            }
            let gradient = grads.get(&pass.bindings()[index])?.ok_or_else(|| {
                Error::InvalidArgument(format!(
                    "missing gradient for trainable parameter {}",
                    p.name()
                ))
            })?;
            if !all_finite(gradient)? || !all_finite(p.value())? {
                return Err(Error::InvalidArgument(format!(
                    "non-finite parameter or gradient {}",
                    p.name()
                )));
            }
            let (value, state) = match self.config {
                OptimizerConfig::Sgd {
                    learning_rate,
                    weight_decay,
                } => {
                    let value = Sgd::new(learning_rate)?
                        .with_weight_decay(weight_decay)?
                        .step(p.value(), gradient)?;
                    (value, None)
                }
                OptimizerConfig::AdamW(c) => {
                    let state = old.ok_or_else(|| {
                        Error::InvalidArgument("missing AdamW parameter state".into())
                    })?;
                    let mut optimizer = AdamW::from_state(c, state.clone())?;
                    let value = optimizer.step(p.value(), gradient)?;
                    let next = optimizer.state().clone();
                    if !all_finite(next.first_moment())? || !all_finite(next.second_moment())? {
                        return Err(Error::InvalidArgument(format!(
                            "non-finite AdamW state for {}",
                            p.name()
                        )));
                    }
                    (value, Some(next))
                }
            };
            if !all_finite(&value)? {
                return Err(Error::InvalidArgument(format!(
                    "non-finite update for {}",
                    p.name()
                )));
            }
            values.push(value);
            states.push(state);
        }
        parameters.validate_replacements(&values)?;
        Ok((values, states))
    }
}
