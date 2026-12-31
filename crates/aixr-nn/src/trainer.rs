use crate::optimizer::{all_finite, Optimizer};
use crate::{Batch, Dataset, Mode, OptimizerConfig, ParameterId, SeededRng, Sequential, Targets};
use aixr_autograd::{Tape, Var};
use aixr_core::{Error, Result, Tensor};

/// Pre-update minibatch loss and classification count, when applicable.
#[derive(Debug, Clone, PartialEq)]
pub struct StepMetrics {
    pub loss: f64,
    pub samples: usize,
    pub correct: Option<usize>,
    pub step: u64,
}
impl StepMetrics {
    pub fn accuracy(&self) -> Option<f64> {
        self.correct.map(|n| n as f64 / self.samples as f64)
    }
}

#[derive(Debug, Clone, PartialEq)]
pub struct EpochMetrics {
    pub mean_loss: f64,
    pub samples: usize,
    pub correct: Option<usize>,
    pub steps: usize,
    pub epoch: u64,
}
impl EpochMetrics {
    pub fn accuracy(&self) -> Option<f64> {
        self.correct.map(|n| n as f64 / self.samples as f64)
    }
}

/// Transactional native trainer. Within a minibatch, parameters, optimizer
/// state, global step and dropout RNG are committed only after all gradients
/// and replacement tensors have been validated. Epochs consist of ordered
/// committed minibatches; a failed later batch does not roll back earlier
/// successful steps.
#[derive(Debug)]
pub struct Trainer {
    pub(crate) model: Sequential,
    pub(crate) optimizer: Optimizer,
    pub(crate) rng: SeededRng,
    pub(crate) step: u64,
    pub(crate) epochs: u64,
}

fn validate_batch(model: &Sequential, batch: &Batch) -> Result<()> {
    model.validate_input(batch.features())?;
    match batch.targets() {
        Targets::Regression(y) => {
            if y.shape() != [batch.len(), model.output_features()] || y.dtype() != model.dtype() {
                return Err(Error::Shape(
                    "regression targets do not match network output".into(),
                ));
            }
        }
        Targets::Classes(labels) => {
            if labels.iter().any(|&i| i >= model.output_features()) {
                return Err(Error::Bounds(
                    "classification label outside network output extent".into(),
                ));
            }
        }
    }
    Ok(())
}

fn objective(tape: &mut Tape, output: &Var, targets: &Targets) -> Result<Var> {
    match targets {
        Targets::Regression(values) => {
            let target = tape.constant(values.clone())?;
            tape.mse_loss(output, &target)
        }
        Targets::Classes(labels) => tape.cross_entropy_logits(output, labels),
    }
}

fn count_correct(output: &Tensor, targets: &Targets) -> Result<Option<usize>> {
    let Targets::Classes(labels) = targets else {
        return Ok(None);
    };
    let classes = output.shape()[1];
    let values = output.to_vec_f64()?;
    let mut correct = 0usize;
    for (row, &expected) in values.chunks_exact(classes).zip(labels) {
        let mut best = 0usize;
        for j in 1..classes {
            if row[j] > row[best] {
                best = j;
            }
        }
        correct += usize::from(best == expected);
    }
    Ok(Some(correct))
}

fn metrics(tape: &Tape, loss: &Var, output: &Var, batch: &Batch, step: u64) -> Result<StepMetrics> {
    let value = tape.value(loss)?;
    if !value.shape().is_empty() {
        return Err(Error::Shape("training objective not scalar".into()));
    }
    let loss = value.to_vec_f64()?[0];
    if !loss.is_finite() || !all_finite(tape.value(output)?)? {
        return Err(Error::InvalidArgument(
            "non-finite loss or network output".into(),
        ));
    }
    Ok(StepMetrics {
        loss,
        samples: batch.len(),
        correct: count_correct(tape.value(output)?, batch.targets())?,
        step,
    })
}

impl Trainer {
    pub fn new(model: Sequential, config: OptimizerConfig, seed: u64) -> Result<Self> {
        let optimizer = Optimizer::new(config, model.parameters(), model.dtype())?;
        Ok(Self {
            model,
            optimizer,
            rng: SeededRng::new(seed),
            step: 0,
            epochs: 0,
        })
    }

    pub fn model(&self) -> &Sequential {
        &self.model
    }
    pub fn optimizer_config(&self) -> OptimizerConfig {
        self.optimizer.config
    }
    pub fn step_count(&self) -> u64 {
        self.step
    }
    pub fn epoch_count(&self) -> u64 {
        self.epochs
    }
    pub fn rng_state(&self) -> u64 {
        self.rng.state()
    }

    pub fn set_trainable(&mut self, id: &ParameterId, trainable: bool) -> Result<()> {
        self.model.set_trainable(id, trainable)
    }

    fn train_with_rng(&mut self, batch: &Batch, initial_rng: SeededRng) -> Result<StepMetrics> {
        validate_batch(&self.model, batch)?;
        if !self
            .model
            .parameters()
            .ordered()
            .iter()
            .any(|p| p.trainable())
        {
            return Err(Error::InvalidArgument(
                "network has no trainable parameters".into(),
            ));
        }
        let next_step = self.step.checked_add(1).ok_or(Error::Overflow)?;
        let mut rng = initial_rng;
        let mut tape = Tape::new();
        let input = tape.constant(batch.features().clone())?;
        let pass = self
            .model
            .forward(&mut tape, &input, Mode::Train, &mut rng)?;
        let loss = objective(&mut tape, &pass.output, batch.targets())?;
        let result = metrics(&tape, &loss, &pass.output, batch, next_step)?;
        let gradients = tape.backward(&loss)?;
        let (parameters, states) =
            self.optimizer
                .stage(self.model.parameters(), &pass, &gradients)?;

        self.model.parameters_mut().replace_all(parameters)?;
        self.optimizer.states = states;
        self.step = next_step;
        self.rng = rng;
        Ok(result)
    }

    pub fn train_batch(&mut self, batch: &Batch) -> Result<StepMetrics> {
        self.train_with_rng(batch, self.rng)
    }

    pub fn evaluate(&self, batch: &Batch) -> Result<StepMetrics> {
        validate_batch(&self.model, batch)?;
        let mut tape = Tape::new();
        let input = tape.constant(batch.features().clone())?;
        let mut rng = self.rng;
        let pass = self
            .model
            .forward(&mut tape, &input, Mode::Eval, &mut rng)?;
        let loss = objective(&mut tape, &pass.output, batch.targets())?;
        metrics(&tape, &loss, &pass.output, batch, self.step)
    }

    /// Train one epoch in deterministic sequential or shuffled order. The
    /// final partial batch is included; reported loss is weighted by sample
    /// count rather than averaging batch means equally.
    pub fn train_epoch(
        &mut self,
        dataset: &Dataset,
        batch_size: usize,
        shuffle: bool,
    ) -> Result<EpochMetrics> {
        if batch_size == 0 {
            return Err(Error::InvalidArgument("batch size must be positive".into()));
        }
        let next_epoch = self.epochs.checked_add(1).ok_or(Error::Overflow)?;
        validate_batch(&self.model, dataset.full_batch())?;
        let mut order = Vec::new();
        order
            .try_reserve_exact(dataset.len())
            .map_err(|_| Error::Allocation("epoch order allocation".into()))?;
        order.extend(0..dataset.len());
        let mut shuffle_rng = self.rng;
        if shuffle {
            shuffle_rng.shuffle(&mut order)?;
        }
        let mut mean_loss = 0.;
        let mut samples = 0usize;
        let mut steps = 0usize;
        let mut correct = match dataset.full_batch().targets() {
            Targets::Classes(_) => Some(0usize),
            Targets::Regression(_) => None,
        };
        for indices in order.chunks(batch_size) {
            let batch = dataset.batch(indices)?;
            // The permutation RNG advances only with the first successful
            // batch; subsequent steps begin from the committed dropout RNG.
            let initial_rng = if steps == 0 { shuffle_rng } else { self.rng };
            let result = self.train_with_rng(&batch, initial_rng)?;
            samples = samples.checked_add(result.samples).ok_or(Error::Overflow)?;
            let weight = result.samples as f64 / samples as f64;
            mean_loss += (result.loss - mean_loss) * weight;
            steps = steps.checked_add(1).ok_or(Error::Overflow)?;
            if let (Some(a), Some(b)) = (correct, result.correct) {
                correct = Some(a.checked_add(b).ok_or(Error::Overflow)?);
            }
        }
        self.epochs = next_epoch;
        Ok(EpochMetrics {
            mean_loss,
            samples,
            correct,
            steps,
            epoch: next_epoch,
        })
    }
}
