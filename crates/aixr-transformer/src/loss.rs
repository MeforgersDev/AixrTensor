use crate::primitives::{constant, ensure_finite};
use aixr_autograd::{Tape, Var};
use aixr_core::{DType, Error, Result, Tensor};

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum LossReduction {
    None,
    Sum,
    Mean,
}

fn reduce(tape: &mut Tape, loss: Var, reduction: LossReduction) -> Result<Var> {
    let value = match reduction {
        LossReduction::None => loss,
        LossReduction::Sum => tape.sum_all(&loss)?,
        LossReduction::Mean => tape.mean_all(&loss)?,
    };
    ensure_finite(tape.value(&value)?, "loss")?;
    Ok(value)
}

fn softplus(tape: &mut Tape, x: &Var) -> Result<Var> {
    let data = tape.value(x)?;
    let axis = data.rank();
    let zeros = tape.constant(Tensor::zeros(data.shape(), data.dtype())?)?;
    let both = tape.stack(&[zeros, x.clone()], axis)?;
    tape.logsumexp(&both, &[axis], false)
}

/// Stable binary cross entropy from finite logits and non-differentiated
/// target probabilities in [0,1]. Compute y*softplus(-x)+(1-y)*softplus(x),
/// avoiding cancellation for high-confidence, correct predictions.
pub fn binary_cross_entropy_logits(
    tape: &mut Tape,
    logits: &Var,
    targets: &Tensor,
    reduction: LossReduction,
) -> Result<Var> {
    let x = tape.value(logits)?;
    if x.shape() != targets.shape() {
        return Err(Error::Shape("BCE logit/target shape mismatch".into()));
    }
    if x.dtype() != targets.dtype() {
        return Err(Error::DType("BCE logit/target dtype mismatch".into()));
    }
    ensure_finite(x, "BCE logits")?;
    if targets
        .to_vec_f64()?
        .iter()
        .any(|y| !y.is_finite() || !(0.0..=1.0).contains(y))
    {
        return Err(Error::InvalidArgument("BCE target outside [0,1]".into()));
    }
    let dtype = x.dtype();
    let y = tape.constant(targets.clone())?;
    let one = constant(tape, 1., dtype)?;
    let complement = tape.sub(&one, &y)?;
    let positive = softplus(tape, logits)?;
    let neg = tape.neg(logits)?;
    let negative = softplus(tape, &neg)?;
    let a = tape.mul(&complement, &positive)?;
    let b = tape.mul(&y, &negative)?;
    let loss = tape.add(&a, &b)?;
    reduce(tape, loss, reduction)
}

/// Huber loss, with quadratic error for |x-y|<=delta and linear tails:
/// 0.5*q^2 + delta*(|x-y|-q), q=min(|x-y|,delta).
pub fn huber_loss(
    tape: &mut Tape,
    prediction: &Var,
    target: &Var,
    delta: f64,
    reduction: LossReduction,
) -> Result<Var> {
    let p = tape.value(prediction)?;
    let t = tape.value(target)?;
    if p.shape() != t.shape() {
        return Err(Error::Shape("Huber shapes must match".into()));
    }
    if p.dtype() != t.dtype() {
        return Err(Error::DType("Huber dtype mismatch".into()));
    }
    if !delta.is_finite()
        || delta <= 0.0
        || p.dtype() == DType::F32 && (!(delta as f32).is_finite() || delta as f32 <= 0.0)
    {
        return Err(Error::InvalidArgument(
            "Huber delta must be finite positive in selected dtype".into(),
        ));
    }
    ensure_finite(p, "Huber prediction")?;
    ensure_finite(t, "Huber target")?;
    let dtype = p.dtype();
    let delta = constant(tape, delta, dtype)?;
    let half = constant(tape, 0.5, dtype)?;
    let error = tape.sub(prediction, target)?;
    let absolute = tape.abs(&error)?;
    // Use a true minimum rather than a - relu(a-delta), which loses
    // the entire clipped value when |a| greatly exceeds delta.
    let shape = tape.value(&absolute)?.shape().to_vec();
    let cap = tape.broadcast_to(&delta, &shape)?;
    let pair = tape.stack(&[absolute.clone(), cap], shape.len())?;
    let quadratic = tape.min(&pair, &[shape.len()], false)?;
    let excess = tape.sub(&absolute, &quadratic)?;
    let q2 = tape.square(&quadratic)?;
    let a = tape.mul(&q2, &half)?;
    let b = tape.mul(&excess, &delta)?;
    let loss = tape.add(&a, &b)?;
    reduce(tape, loss, reduction)
}

/// Stable label-smoothed categorical cross entropy over rank-two logits.
/// Effective target distribution is (1-smoothing)*one_hot+smoothing/C,
/// with no dense one-hot allocation.
pub fn label_smoothed_cross_entropy(
    tape: &mut Tape,
    logits: &Var,
    labels: &[usize],
    smoothing: f64,
    reduction: LossReduction,
) -> Result<Var> {
    let x = tape.value(logits)?;
    if x.rank() != 2 || x.shape()[0] == 0 || x.shape()[1] == 0 || x.shape()[0] != labels.len() {
        return Err(Error::Shape(
            "label-smoothed CE requires nonempty [batch,classes]".into(),
        ));
    }
    if labels.iter().any(|&label| label >= x.shape()[1]) {
        return Err(Error::Bounds("CE label outside class extent".into()));
    }
    if !smoothing.is_finite() || !(0.0..=1.0).contains(&smoothing) {
        return Err(Error::InvalidArgument(
            "label smoothing must be in [0,1]".into(),
        ));
    }
    ensure_finite(x, "cross-entropy logits")?;
    let rows = x.shape()[0];
    let dtype = x.dtype();
    let logp = tape.log_softmax(logits, 1)?;
    let selected = tape.gather(&logp, 1, labels, &[rows, 1])?;
    let selected = tape.reshape(&selected, &[rows])?;
    let uniform = tape.mean(&logp, &[1], false)?;
    let hard_weight = constant(tape, 1.0 - smoothing, dtype)?;
    let soft_weight = constant(tape, smoothing, dtype)?;
    let hard = tape.mul(&selected, &hard_weight)?;
    let soft = tape.mul(&uniform, &soft_weight)?;
    let weighted = tape.add(&hard, &soft)?;
    let loss = tape.neg(&weighted)?;
    reduce(tape, loss, reduction)
}
