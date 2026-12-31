use super::*;
use aixr_autograd::Sgd;

#[derive(Debug, Clone, Copy, PartialEq)]
pub struct SgdConfig {
    pub learning_rate: f64,
    pub weight_decay: f64,
}
impl SgdConfig {
    pub(crate) fn optimizer(self) -> Result<Sgd> {
        Ok(Sgd::new(self.learning_rate)?.with_weight_decay(self.weight_decay)?)
    }
}
#[derive(Debug)]
pub struct Step {
    pub step: u64,
    pub loss: f64,
    pub gradients: GradientReport,
}
/// A deterministic SGD session with parameter-only checkpoint state.
/// Caller provides nontrainable external data on every step. No data sampler,
/// momentum or RNG is persisted by this crate.
#[derive(Debug)]
pub struct Trainer {
    pub(crate) plan: GraphGrad,
    pub(crate) parameters: TensorSet,
    pub(crate) config: SgdConfig,
    pub(crate) steps: u64,
}
impl Trainer {
    pub fn new(plan: GraphGrad, parameters: TensorSet, config: SgdConfig) -> Result<Self> {
        config.optimizer()?;
        if plan.trainable.contains("__metadata__") {
            return Err(invalid("reserved safetensors parameter name"));
        }
        plan.validate_parameters(&parameters)?;
        // Canonicalize F32 values immediately to represent stored physical bits.
        let parameters = parameters
            .into_iter()
            .map(|(id, data)| Ok((id, to_data(&from_data(&data)?)?)))
            .collect::<Result<_>>()?;
        Ok(Self {
            plan,
            parameters,
            config,
            steps: 0,
        })
    }
    pub fn parameters(&self) -> &TensorSet {
        &self.parameters
    }
    pub fn graph(&self) -> &GraphGrad {
        &self.plan
    }
    pub fn config(&self) -> SgdConfig {
        self.config
    }
    pub fn steps(&self) -> u64 {
        self.steps
    }
    pub fn forward(&self, feed: &TensorSet) -> Result<Forward<'_>> {
        self.plan.validate_feed(feed)?;
        let mut external = self.parameters.clone();
        for (id, value) in feed {
            if external.contains_key(id) {
                return Err(invalid(format!("feed overrides trainable {id}")));
            }
            external.insert(id.clone(), value.clone());
        }
        self.plan.forward(&external)
    }
    /// Transactional one native scalar-loss SGD step. Disconnected parameters
    /// are unchanged (including no decay), connected zeros may receive decay.
    pub fn step(&mut self, feed: &TensorSet, loss_output: &str) -> Result<Step> {
        let next = self.steps.checked_add(1).ok_or(Error::Overflow)?;
        if next > self.plan.limits.max_steps {
            return Err(Error::Limit("training steps"));
        }
        let run = self.forward(feed)?;
        let g = run.backward_scalar(loss_output)?;
        let loss = run.output(loss_output)?.to_vec_f64()?[0];
        if g.trainable.values().all(Option::is_none) {
            return Err(invalid("loss has no trainable dependency"));
        }
        let opt = self.config.optimizer()?;
        let mut parameters = self.parameters.clone();
        for (id, grad) in &g.trainable {
            if let Some(grad) = grad {
                let value = from_data(&self.parameters[id])?;
                let updated = opt.step(&value, grad)?;
                finite(&updated, id)?;
                parameters.insert(id.clone(), to_data(&updated)?);
            }
        }
        self.parameters = parameters;
        self.steps = next;
        Ok(Step {
            step: next,
            loss,
            gradients: g,
        })
    }
}
