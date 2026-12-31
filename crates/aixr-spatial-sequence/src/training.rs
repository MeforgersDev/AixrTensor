//! Small executable training fixtures that exercise the actual native
//! spatial/recurrent forward and backward paths.

use crate::util::{finite, reserve};
use crate::{conv1d, gru, Conv1dConfig, GruParams, RecurrentConfig};
use aixr_autograd::{sgd_step, AdamW, AdamWConfig, Tape, Var};
use aixr_core::{DType, Error, Result, Tensor};
use aixr_nn::SeededRng;

#[derive(Debug, Clone, PartialEq)]
pub struct ConvTrainingReport {
    pub steps: usize,
    pub initial_loss: f64,
    pub final_loss: f64,
    pub learned_kernel: Vec<f64>,
    pub learned_bias: f64,
    pub max_analytic_gradient_error: f64,
}
#[derive(Debug, Clone, PartialEq)]
pub struct RecurrentTrainingReport {
    pub steps: usize,
    pub initial_loss: f64,
    pub final_loss: f64,
    pub correct: usize,
    pub samples: usize,
    pub first_recurrent_gradient_norm: f64,
    pub recurrent_weights_changed: bool,
}
fn validate_steps(steps: usize) -> Result<()> {
    if steps == 0 || steps > 10_000 {
        return Err(Error::InvalidArgument(
            "training fixture steps must be 1..=10000".into(),
        ));
    }
    Ok(())
}

const DATA: [f64; 15] = [
    -1., 0., 1., 2., -2., 2., 1., -1., 0., 3., 0.5, -1.5, 2.5, 1., 0.,
];
const TARGET: [f64; 3] = [0.5, -1., 2.];
const TARGET_BIAS: f64 = 0.3;

fn scalar_conv(w: &[f64], bias: f64) -> Vec<f64> {
    let mut values = Vec::new();
    for b in 0..3 {
        for i in 0..3 {
            let mut value = bias;
            for j in 0..3 {
                value += w[j] * DATA[5 * b + i + j];
            }
            values.push(value);
        }
    }
    values
}
fn conv_loss(w: &[f64], bias: f64, targets: &[f64]) -> f64 {
    scalar_conv(w, bias)
        .iter()
        .zip(targets)
        .map(|(p, t)| (p - t).powi(2))
        .sum::<f64>()
        / targets.len() as f64
}

/// Train a Conv1d kernel and bias to match a known independent scalar
/// cross-correlation fixture. Every SGD step checks the actual tape gradient
/// against independent analytic data/patch sums.
pub fn train_conv_fixture(steps: usize) -> Result<ConvTrainingReport> {
    validate_steps(steps)?;
    let targets = scalar_conv(&TARGET, TARGET_BIAS);
    let input = Tensor::from_f64(DATA.to_vec(), &[3, 1, 5])?;
    let target = Tensor::from_f64(targets.clone(), &[3, 1, 3])?;
    let mut weight = Tensor::zeros(&[1, 1, 3], DType::F64)?;
    let mut bias = Tensor::zeros(&[1], DType::F64)?;
    let initial_loss = conv_loss(&[0.; 3], 0., &targets);
    let mut max_error = 0.0f64;
    for _ in 0..steps {
        let mut tape = Tape::new();
        let x = tape.constant(input.clone())?;
        let t = tape.constant(target.clone())?;
        let w = tape.variable(weight.clone())?;
        let b = tape.variable(bias.clone())?;
        let prediction = conv1d(&mut tape, &x, &w, Some(&b), Conv1dConfig::default())?;
        let loss = tape.mse_loss(&prediction, &t)?;
        let grads = tape.backward(&loss)?;
        let dw = grads
            .get(&w)?
            .ok_or_else(|| Error::InvalidArgument("missing convolution gradient".into()))?;
        let db = grads
            .get(&b)?
            .ok_or_else(|| Error::InvalidArgument("missing convolution bias gradient".into()))?;
        let p = scalar_conv(&weight.to_vec_f64()?, bias.to_vec_f64()?[0]);
        let mut expected_w = [0.; 3];
        let mut expected_b = 0.;
        for n in 0..3 {
            for i in 0..3 {
                let residual = 2.0 * (p[n * 3 + i] - targets[n * 3 + i]) / 9.;
                expected_b += residual;
                for j in 0..3 {
                    expected_w[j] += residual * DATA[5 * n + i + j];
                }
            }
        }
        for (actual, expected) in dw.to_vec_f64()?.iter().zip(expected_w) {
            max_error = max_error.max((*actual - expected).abs());
        }
        max_error = max_error.max((db.to_vec_f64()?[0] - expected_b).abs());
        if max_error > 1e-9 {
            return Err(Error::InvalidArgument(
                "native convolution gradient diverges from scalar reference".into(),
            ));
        }
        weight = sgd_step(&weight, dw, 0.05)?;
        bias = sgd_step(&bias, db, 0.05)?;
    }
    let learned_kernel = weight.to_vec_f64()?;
    let learned_bias = bias.to_vec_f64()?[0];
    // Final loss measured from the actual native convolution path.
    let mut tape = Tape::new();
    let x = tape.constant(input)?;
    let w = tape.constant(weight)?;
    let b = tape.constant(bias)?;
    let t = tape.constant(target)?;
    let prediction = conv1d(&mut tape, &x, &w, Some(&b), Default::default())?;
    let loss = tape.mse_loss(&prediction, &t)?;
    let final_loss = tape.value(&loss)?.to_vec_f64()?[0];
    if (final_loss - conv_loss(&learned_kernel, learned_bias, &targets)).abs() > 1e-9 {
        return Err(Error::InvalidArgument(
            "native convolution loss diverges from scalar reference".into(),
        ));
    }
    Ok(ConvTrainingReport {
        steps,
        initial_loss,
        final_loss,
        learned_kernel,
        learned_bias,
        max_analytic_gradient_error: max_error,
    })
}

fn random_weight(shape: [usize; 2], rng: &mut SeededRng) -> Result<Tensor> {
    let n = shape[0].checked_mul(shape[1]).ok_or(Error::Overflow)?;
    let mut data = reserve(n, "GRU fixture weights")?;
    let limit = (6.0 / (shape[0] + shape[1]) as f64).sqrt();
    data.extend((0..n).map(|_| (2. * rng.uniform01() - 1.) * limit));
    Tensor::from_f64(data, &shape)
}

fn context_forward(tape: &mut Tape, p: &[Var]) -> Result<Var> {
    // Same final two input tokens in both examples. The first sample
    // distinguishes the target class; the recurrent hidden state must
    // remember it.
    let x = tape.constant(Tensor::from_f64(vec![-1., 0., 0., 1., 0., 0.], &[2, 3, 1])?)?;
    let pgru = GruParams {
        input_weight: &p[0],
        recurrent_weight: &p[1],
        input_bias: Some(&p[2]),
        recurrent_bias: Some(&p[3]),
    };
    let state = gru(tape, &x, None, pgru, RecurrentConfig::default())?.final_hidden;
    let logits = tape.matmul(&state, &p[4])?;
    tape.add(&logits, &p[5])
}
fn context_eval(params: &[Tensor]) -> Result<(f64, usize)> {
    let mut tape = Tape::new();
    let mut vars = reserve(params.len(), "GRU evaluation leaves")?;
    for p in params {
        vars.push(tape.constant(p.clone())?);
    }
    let logits = context_forward(&mut tape, &vars)?;
    let loss = tape.cross_entropy_logits(&logits, &[0, 1])?;
    let value = tape.value(&loss)?.to_vec_f64()?[0];
    let scores = tape.value(&logits)?.to_vec_f64()?;
    let correct = usize::from(scores[0] >= scores[1]) + usize::from(scores[3] > scores[2]);
    Ok((value, correct))
}

/// Train a tiny recurrent classifier through an actual GRU unroll. The
/// first input frame determines the class; later frames are identical.
pub fn train_gru_context(seed: u64, steps: usize) -> Result<RecurrentTrainingReport> {
    validate_steps(steps)?;
    let mut rng = SeededRng::new(seed);
    let mut p = vec![
        random_weight([1, 12], &mut rng)?,
        random_weight([4, 12], &mut rng)?,
        Tensor::zeros(&[12], DType::F64)?,
        Tensor::zeros(&[12], DType::F64)?,
        random_weight([4, 2], &mut rng)?,
        Tensor::zeros(&[2], DType::F64)?,
    ];
    let initial = p[1].to_vec_f64()?;
    let config = AdamWConfig {
        learning_rate: 0.04,
        beta1: 0.9,
        beta2: 0.99,
        epsilon: 1e-8,
        weight_decay: 0.,
    };
    let mut opts = p
        .iter()
        .map(|p| AdamW::new(p, config))
        .collect::<Result<Vec<_>>>()?;
    let (initial_loss, _) = context_eval(&p)?;
    let mut first_recurrent_gradient_norm = 0.;
    for step in 0..steps {
        let mut tape = Tape::new();
        let mut vars = reserve(p.len(), "GRU training leaves")?;
        for value in &p {
            vars.push(tape.variable(value.clone())?);
        }
        let logits = context_forward(&mut tape, &vars)?;
        let loss = tape.cross_entropy_logits(&logits, &[0, 1])?;
        let gradients = tape.backward(&loss)?;
        let mut values = reserve(p.len(), "GRU parameter updates")?;
        for i in 0..p.len() {
            let grad = gradients
                .get(&vars[i])?
                .ok_or_else(|| Error::InvalidArgument(format!("missing GRU gradient {i}")))?;
            finite(grad, "GRU fixture gradient")?;
            if step == 0 && i == 1 {
                first_recurrent_gradient_norm =
                    grad.to_vec_f64()?.iter().map(|x| x * x).sum::<f64>().sqrt();
            }
            let updated = opts[i].step(&p[i], grad)?;
            finite(&updated, "GRU fixture update")?;
            values.push(updated);
        }
        p = values;
    }
    let (final_loss, correct) = context_eval(&p)?;
    Ok(RecurrentTrainingReport {
        steps,
        initial_loss,
        final_loss,
        correct,
        samples: 2,
        first_recurrent_gradient_norm,
        recurrent_weights_changed: initial != p[1].to_vec_f64()?,
    })
}
