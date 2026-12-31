//! A deterministic, genuinely context-sensitive training fixture. This is a
//! tiny synthetic test network, not a pretrained model or LLM implementation.

use crate::primitives::{allocated, ensure_finite, linear_last_dim};
use crate::{
    embedding, transformer_block, AllMaskedPolicy, AttentionConfig, AttentionMask,
    FeedForwardParams, LinearParams, MultiHeadConfig, NormKind, NormParams, ProjectionParams,
    TransformerBlockConfig, TransformerBlockParams,
};
use aixr_autograd::{AdamW, AdamWConfig, Tape, Var};
use aixr_core::{DType, Error, Layout, Result, Tensor};
use aixr_nn::{Activation, Mode, SeededRng};

#[derive(Debug, Clone, PartialEq)]
pub struct TinyContextReport {
    pub steps: usize,
    pub initial_loss: f64,
    pub final_loss: f64,
    pub correct: usize,
    pub samples: usize,
    pub first_query_gradient_norm: f64,
    pub first_key_gradient_norm: f64,
    pub query_weights_changed: bool,
    pub key_weights_changed: bool,
}

const WIDTH: usize = 4;
const VOCAB: usize = 4;
const HIDDEN: usize = 8;

fn weight(shape: &[usize], rng: &mut SeededRng) -> Result<Tensor> {
    let n = Layout::checked_numel(shape)?;
    let limit = (6.0 / (shape[0] + shape[1]) as f64).sqrt();
    let mut values = allocated(n, "tiny context weights")?;
    values.extend((0..n).map(|_| (2. * rng.uniform01() - 1.) * limit));
    Tensor::from_f64(values, shape)
}

fn initialize(rng: &mut SeededRng) -> Result<Vec<Tensor>> {
    let mut p = allocated(13, "tiny parameter list")?;
    p.push(weight(&[VOCAB, WIDTH], rng)?); // token embedding
    p.push(weight(&[2, WIDTH], rng)?); // position embedding
    p.push(Tensor::ones(&[WIDTH], DType::F64)?); // norm1 gain
    p.push(Tensor::zeros(&[WIDTH], DType::F64)?); // norm1 bias
    for _ in 0..4 {
        p.push(weight(&[WIDTH, WIDTH], rng)?);
    } // Q,K,V,O
    p.push(Tensor::ones(&[WIDTH], DType::F64)?); // norm2 gain
    p.push(Tensor::zeros(&[WIDTH], DType::F64)?); // norm2 bias
    p.push(weight(&[WIDTH, HIDDEN], rng)?);
    p.push(weight(&[HIDDEN, WIDTH], rng)?);
    p.push(weight(&[WIDTH, VOCAB], rng)?); // output language classifier
    Ok(p)
}

fn linear(weight: &Var) -> LinearParams<'_> {
    LinearParams { weight, bias: None }
}

fn forward(tape: &mut Tape, p: &[Var], mode: Mode, rng: &mut SeededRng) -> Result<Var> {
    // Both sequences end in exactly token 2 at the same position. Their
    // next token labels differ according to the preceding token, so a
    // token-only classifier cannot solve this fixture.
    let tokens = embedding(tape, &p[0], &[0, 2, 1, 2], &[2, 2])?;
    let positions = embedding(tape, &p[1], &[0, 1], &[2])?;
    let input = tape.add(&tokens, &positions)?;
    let mask = AttentionMask::causal(2, 2, 0, 0)?;
    let config = TransformerBlockConfig {
        attention: MultiHeadConfig {
            heads: 2,
            attention: AttentionConfig {
                scale: None,
                dropout: 0.,
                all_masked: AllMaskedPolicy::Error,
            },
        },
        norm_kind: NormKind::Layer,
        epsilon: 1e-5,
    };
    let params = TransformerBlockParams {
        norm1: NormParams {
            scale: Some(&p[2]),
            bias: Some(&p[3]),
        },
        norm2: NormParams {
            scale: Some(&p[8]),
            bias: Some(&p[9]),
        },
        attention: ProjectionParams {
            query: linear(&p[4]),
            key: linear(&p[5]),
            value: linear(&p[6]),
            output: linear(&p[7]),
        },
        feed_forward: FeedForwardParams {
            expand: linear(&p[10]),
            contract: linear(&p[11]),
            activation: Activation::Silu,
        },
    };
    let hidden = transformer_block(tape, &input, params, &[mask], config, mode, rng)?;
    let last = tape.slice(&hidden, 1, 1, 2, 1)?;
    let contig = tape.contiguous(&last)?;
    let rows = tape.reshape(&contig, &[2, WIDTH])?;
    linear_last_dim(tape, &rows, linear(&p[12]))
}

fn evaluate(params: &[Tensor]) -> Result<(f64, usize)> {
    let mut tape = Tape::new();
    let mut p = allocated(params.len(), "tiny evaluation leaves")?;
    for value in params {
        p.push(tape.constant(value.clone())?);
    }
    let logits = forward(&mut tape, &p, Mode::Eval, &mut SeededRng::new(0))?;
    let loss = tape.cross_entropy_logits(&logits, &[0, 1])?;
    let loss = tape.value(&loss)?.to_vec_f64()?[0];
    if !loss.is_finite() {
        return Err(Error::InvalidArgument(
            "non-finite tiny evaluation loss".into(),
        ));
    }
    let values = tape.value(&logits)?.to_vec_f64()?;
    let correct = values
        .as_chunks::<VOCAB>()
        .0
        .iter()
        .enumerate()
        .filter(|(i, row)| {
            let mut best = 0;
            for j in 1..VOCAB {
                if row[j] > row[best] {
                    best = j;
                }
            }
            best == *i
        })
        .count();
    Ok((loss, correct))
}

/// Train a 2-head, width-4, one-block Transformer on a tiny causal
/// context-dependent prediction task, using the real native tape, learned
/// token/position embeddings, projections, pre-norm residuals, SiLU and
/// AdamW. The two equal-current-token examples can be distinguished only
/// through sequence context. This is an executable mathematical fixture.
pub fn train_tiny_context(seed: u64, steps: usize) -> Result<TinyContextReport> {
    if steps == 0 || steps > 10_000 {
        return Err(Error::InvalidArgument(
            "tiny fixture steps must be 1..=10000".into(),
        ));
    }
    let mut rng = SeededRng::new(seed);
    let mut params = initialize(&mut rng)?;
    let initial_q = params[4].to_vec_f64()?;
    let initial_k = params[5].to_vec_f64()?;
    let config = AdamWConfig {
        learning_rate: 0.025,
        beta1: 0.9,
        beta2: 0.99,
        epsilon: 1e-8,
        weight_decay: 0.0,
    };
    let mut optimizers = allocated(params.len(), "tiny optimizer states")?;
    for p in &params {
        optimizers.push(AdamW::new(p, config)?);
    }
    let (initial_loss, _) = evaluate(&params)?;
    let mut first_query_gradient_norm = 0.;
    let mut first_key_gradient_norm = 0.;
    for step in 0..steps {
        let mut tape = Tape::new();
        let mut vars = allocated(params.len(), "tiny training leaves")?;
        for p in &params {
            vars.push(tape.variable(p.clone())?);
        }
        let logits = forward(&mut tape, &vars, Mode::Train, &mut rng)?;
        let loss = tape.cross_entropy_logits(&logits, &[0, 1])?;
        let grads = tape.backward(&loss)?;
        let mut replacements = allocated(params.len(), "tiny parameter replacements")?;
        for (i, var) in vars.iter().enumerate() {
            let grad = grads.get(var)?.ok_or_else(|| {
                Error::InvalidArgument(format!("missing tiny model parameter gradient {i}"))
            })?;
            ensure_finite(grad, "tiny model gradient")?;
            if step == 0 && (i == 4 || i == 5) {
                let norm = grad.to_vec_f64()?.iter().map(|x| x * x).sum::<f64>().sqrt();
                if i == 4 {
                    first_query_gradient_norm = norm;
                } else {
                    first_key_gradient_norm = norm;
                }
            }
            let value = optimizers[i].step(&params[i], grad)?;
            ensure_finite(&value, "tiny model update")?;
            replacements.push(value);
        }
        params = replacements;
    }
    let (final_loss, correct) = evaluate(&params)?;
    Ok(TinyContextReport {
        steps,
        initial_loss,
        final_loss,
        correct,
        samples: 2,
        first_query_gradient_norm,
        first_key_gradient_norm,
        query_weights_changed: initial_q != params[4].to_vec_f64()?,
        key_weights_changed: initial_k != params[5].to_vec_f64()?,
    })
}
