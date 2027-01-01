//! Native F64 teacher-forced causal decoder training. Independent of inference
//! cache ownership: training retains bounded per-layer activations for reverse
//! mode, and accumulates all examples before committing a parameter update.
use crate::{add, mul, zeros, Config, Error, LayerWeights, Model, Result, Weights};

/// Tokens are the valid (unpadded) prefix. labels[t] is the target at position
/// t, scored against logits[t-1]; None masks a target without masking context.
/// In particular, labels[0] never contributes to the objective.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct CausalExample {
    pub tokens: Vec<usize>,
    pub labels: Vec<Option<usize>>,
}
impl CausalExample {
    pub fn next_token(tokens: Vec<usize>) -> Self {
        let labels = tokens.iter().copied().map(Some).collect();
        Self { tokens, labels }
    }
    /// Drop right padding from both attention and the objective. Interior
    /// ignored labels remain context; no padded token is ever embedded.
    pub fn padded(tokens: &[usize], labels: &[Option<usize>], valid_len: usize) -> Result<Self> {
        if tokens.len() != labels.len() || valid_len > tokens.len() {
            return Err(Error::Shape("padded causal example"));
        }
        Ok(Self {
            tokens: tokens[..valid_len].to_vec(),
            labels: labels[..valid_len].to_vec(),
        })
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum EmbeddingMode {
    Untied,
    /// One canonical optimizer slot. The inference-format output mirror must
    /// initially equal embedding and is regenerated after every commit.
    Tied,
}

#[derive(Debug, Clone, Copy)]
pub struct TrainingLimits {
    pub max_batch_examples: usize,
    pub max_batch_tokens: usize,
    /// Conservative upper bound on live scalar payloads, independent of
    /// Model's individual weight/cache bounds.
    pub max_workspace_elements: usize,
    pub max_step_macs: usize,
    pub max_checkpoint_bytes: usize,
    pub max_steps: u64,
}
impl Default for TrainingLimits {
    fn default() -> Self {
        Self {
            max_batch_examples: 64,
            max_batch_tokens: 8192,
            max_workspace_elements: 128_000_000,
            max_step_macs: usize::try_from(10_000_000_000u64).unwrap_or(usize::MAX),
            max_checkpoint_bytes: 1_024_000_000,
            max_steps: u64::MAX,
        }
    }
}

#[derive(Debug, Clone)]
pub struct LossGradient {
    pub loss: f64,
    pub target_count: usize,
    pub parameters: Weights<f64>,
    pub workspace_bound_elements: usize,
    pub mac_bound: usize,
}

fn finite(x: &[f64]) -> Result<()> {
    if x.iter().all(|v| v.is_finite()) {
        Ok(())
    } else {
        Err(Error::Nonfinite)
    }
}
fn dot(a: &[f64], b: &[f64]) -> f64 {
    a.iter().zip(b).map(|(a, b)| a * b).sum()
}
fn row_sum(a: &[f64], b: &[f64]) -> Result<Vec<f64>> {
    let result: Vec<_> = a.iter().zip(b).map(|(a, b)| a + b).collect();
    finite(&result)?;
    Ok(result)
}
fn acc(a: &mut [f64], b: &[f64]) {
    for (a, b) in a.iter_mut().zip(b) {
        *a += b;
    }
}
fn rows(n: usize, width: usize) -> Result<Vec<Vec<f64>>> {
    let mut out = Vec::new();
    out.try_reserve_exact(n).map_err(|_| Error::Allocation)?;
    for _ in 0..n {
        out.push(zeros(width)?);
    }
    Ok(out)
}
fn mat(x: &[f64], w: &[f64]) -> Result<Vec<f64>> {
    let y: Vec<_> = w.chunks_exact(x.len()).map(|r| dot(r, x)).collect();
    finite(&y)?;
    Ok(y)
}
/// dW += outer(dy,x), dx=W^T dy. Row-major [out,in].
fn mat_backward(x: &[f64], w: &[f64], dy: &[f64], dw: &mut [f64]) -> Result<Vec<f64>> {
    let mut dx = zeros(x.len())?;
    for ((&g, wr), gr) in dy
        .iter()
        .zip(w.chunks_exact(x.len()))
        .zip(dw.chunks_exact_mut(x.len()))
    {
        for (((dx, &w), dw), &x) in dx.iter_mut().zip(wr).zip(gr).zip(x) {
            *dx += g * w;
            *dw += g * x;
        }
    }
    finite(&dx)?;
    Ok(dx)
}
fn rms(x: &[f64], scale: &[f64], eps: f64) -> Result<(Vec<f64>, f64)> {
    let mean = dot(x, x) / x.len() as f64;
    let sum = mean + eps;
    if !sum.is_finite() || sum <= 0. {
        return Err(Error::Nonfinite);
    }
    let inv = sum.sqrt().recip();
    let y: Vec<_> = x.iter().zip(scale).map(|(x, w)| x * inv * w).collect();
    finite(&y)?;
    Ok((y, inv))
}
/// d/dx (x/r) = I/r - xx^T/(D*r^3)
fn rms_backward(
    x: &[f64],
    scale: &[f64],
    inv: f64,
    dy: &[f64],
    ds: &mut [f64],
) -> Result<Vec<f64>> {
    let mean = dy
        .iter()
        .zip(scale)
        .zip(x)
        .map(|((&g, &s), &v)| g * s * v)
        .sum::<f64>()
        / x.len() as f64;
    let correction = mean * inv * inv * inv;
    let mut dx = zeros(x.len())?;
    for ((((dx, ds), &g), &w), &x) in dx.iter_mut().zip(ds).zip(dy).zip(scale).zip(x) {
        *dx = g * w * inv - x * correction;
        *ds += g * x * inv;
    }
    finite(&dx)?;
    Ok(dx)
}
fn rotate(x: &mut [f64], hd: usize, base: f64, pos: usize, inverse: bool) -> Result<()> {
    let sign = if inverse { -1. } else { 1. };
    for head in x.chunks_exact_mut(hd) {
        for (j, pair) in head.as_chunks_mut::<2>().0.iter_mut().enumerate() {
            let (s, c) = (sign * pos as f64 * base.powf(-2. * j as f64 / hd as f64)).sin_cos();
            let a = pair[0];
            let b = pair[1];
            pair[0] = a * c - b * s;
            pair[1] = a * s + b * c;
        }
    }
    finite(x)
}
fn softmax(x: &mut [f64]) -> Result<(f64, f64)> {
    finite(x)?;
    let max = x
        .iter()
        .copied()
        .reduce(f64::max)
        .ok_or(Error::Invalid("empty softmax"))?;
    let mut sum = 0.;
    for v in x.iter_mut() {
        *v = (*v - max).exp();
        sum += *v;
    }
    if !sum.is_finite() || sum <= 0. {
        return Err(Error::Nonfinite);
    }
    for v in x.iter_mut() {
        *v /= sum;
    }
    Ok((max, sum.ln()))
}
fn sigmoid(x: f64) -> f64 {
    if x >= 0. {
        1. / (1. + (-x).exp())
    } else {
        let e = x.exp();
        e / (1. + e)
    }
}

pub(crate) fn slices(w: &Weights<f64>, mode: EmbeddingMode) -> Vec<&[f64]> {
    let mut out = vec![w.embedding.as_slice()];
    for l in &w.layers {
        out.extend([
            l.attention_norm.as_slice(),
            l.query.as_slice(),
            l.key.as_slice(),
            l.value.as_slice(),
            l.attention_out.as_slice(),
            l.ffn_norm.as_slice(),
            l.gate.as_slice(),
            l.up.as_slice(),
            l.down.as_slice(),
        ]);
    }
    out.push(&w.final_norm);
    if mode == EmbeddingMode::Untied {
        out.push(&w.output);
    }
    out
}
pub(crate) fn slices_mut(w: &mut Weights<f64>, mode: EmbeddingMode) -> Vec<&mut [f64]> {
    let mut out = vec![w.embedding.as_mut_slice()];
    for l in &mut w.layers {
        out.extend([
            l.attention_norm.as_mut_slice(),
            l.query.as_mut_slice(),
            l.key.as_mut_slice(),
            l.value.as_mut_slice(),
            l.attention_out.as_mut_slice(),
            l.ffn_norm.as_mut_slice(),
            l.gate.as_mut_slice(),
            l.up.as_mut_slice(),
            l.down.as_mut_slice(),
        ]);
    }
    out.push(&mut w.final_norm);
    if mode == EmbeddingMode::Untied {
        out.push(&mut w.output);
    }
    out
}
fn count(w: &Weights<f64>, mode: EmbeddingMode) -> Result<usize> {
    slices(w, mode)
        .iter()
        .try_fold(0usize, |a, s| add(a, s.len()))
}
pub(crate) fn zero_weights(c: &Config) -> Result<Weights<f64>> {
    c.validate()?;
    let d = c.width;
    let k = c.kv_width()?;
    let h = c.hidden;
    let mut layers = Vec::new();
    layers
        .try_reserve_exact(c.layers)
        .map_err(|_| Error::Allocation)?;
    for _ in 0..c.layers {
        layers.push(LayerWeights {
            attention_norm: zeros(d)?,
            query: zeros(mul(d, d)?)?,
            key: zeros(mul(k, d)?)?,
            value: zeros(mul(k, d)?)?,
            attention_out: zeros(mul(d, d)?)?,
            ffn_norm: zeros(d)?,
            gate: zeros(mul(h, d)?)?,
            up: zeros(mul(h, d)?)?,
            down: zeros(mul(d, h)?)?,
        });
    }
    Ok(Weights {
        embedding: zeros(mul(c.vocab, d)?)?,
        layers,
        final_norm: zeros(d)?,
        output: zeros(mul(c.vocab, d)?)?,
    })
}
fn validate_mode(model: &Model<f64>, mode: EmbeddingMode) -> Result<()> {
    if mode == EmbeddingMode::Tied && model.weights.embedding != model.weights.output {
        return Err(Error::Invalid("tied embedding/output mismatch"));
    }
    Ok(())
}
struct Bounds {
    targets: usize,
    workspace: usize,
    macs: usize,
}
/// No data-dependent tensor allocations or updates before validation. Budget
/// includes complete gradient and per-example forward/reverse scratch.
fn preflight(
    model: &Model<f64>,
    batch: &[CausalExample],
    limits: TrainingLimits,
    mode: EmbeddingMode,
) -> Result<Bounds> {
    validate_mode(model, mode)?;
    let c = &model.config;
    if batch.is_empty() || batch.len() > limits.max_batch_examples {
        return Err(Error::Limit);
    }
    let mut total = 0;
    let mut targets = 0;
    let mut longest = 0;
    let mut macs = 0;
    let weights = count(&model.weights, EmbeddingMode::Untied)?;
    let kw = c.kv_width()?;
    // 24 vectors with D features, 6 with K, 12 with H per token/layer;
    // actual retained vectors below are smaller. Attention triangular
    // probability tape is conservatively charged as a square.
    let per_token = add(add(mul(24, c.width)?, mul(6, kw)?)?, mul(12, c.hidden)?)?;
    for example in batch {
        let n = example.tokens.len();
        if example.labels.len() != n {
            return Err(Error::Shape("causal labels"));
        }
        if n > c.max_sequence {
            return Err(Error::Limit);
        }
        for &t in example.tokens.iter().chain(example.labels.iter().flatten()) {
            if t >= c.vocab {
                return Err(Error::Token(t));
            }
        }
        total = add(total, n)?;
        if total > limits.max_batch_tokens {
            return Err(Error::Limit);
        }
        targets = add(
            targets,
            example
                .labels
                .iter()
                .skip(1)
                .filter(|x| x.is_some())
                .count(),
        )?;
        longest = longest.max(n);
        // Upper bound for recomputed/forward/backward products and elementwise
        // operations. Conservative by design; not a measured FLOP count.
        let quadratic = mul(mul(mul(n, n)?, c.width)?, c.layers)?;
        let linear = mul(n, weights)?;
        macs = add(macs, mul(12, add(quadratic, linear)?)?)?;
        if macs > limits.max_step_macs {
            return Err(Error::Limit);
        }
    }
    if targets == 0 {
        return Err(Error::Invalid("no scored causal targets"));
    }
    let attention = mul(mul(longest, longest)?, c.query_heads)?;
    let tape = mul(c.layers, add(mul(longest, per_token)?, mul(4, attention)?)?)?;
    let other = mul(longest, add(mul(12, c.width)?, mul(4, c.vocab)?)?)?;
    // Includes gradient, tentative optimizer/weights state and both physical
    // mirrors in tied mode. Does not represent allocator metadata bytes.
    let workspace = add(mul(8, weights)?, add(tape, other)?)?;
    if workspace > limits.max_workspace_elements {
        return Err(Error::Limit);
    }
    Ok(Bounds {
        targets,
        workspace,
        macs,
    })
}

struct LayerTape {
    input: Vec<Vec<f64>>,
    norm: Vec<Vec<f64>>,
    inv: Vec<f64>,
    q: Vec<Vec<f64>>,
    k: Vec<Vec<f64>>,
    v: Vec<Vec<f64>>,
    // Index [query position][head*(query position+1)+key position].
    probabilities: Vec<Vec<f64>>,
    att: Vec<Vec<f64>>,
    residual: Vec<Vec<f64>>,
    ffn: Vec<Vec<f64>>,
    ffn_inv: Vec<f64>,
    gate: Vec<Vec<f64>>,
    up: Vec<Vec<f64>>,
    activated: Vec<Vec<f64>>,
}
fn forward_layer(
    c: &Config,
    w: &LayerWeights<f64>,
    input: Vec<Vec<f64>>,
) -> Result<(Vec<Vec<f64>>, LayerTape)> {
    let n = input.len();
    let d = c.width;
    let hd = c.head_dim()?;
    let group = c.query_heads / c.kv_heads;
    let scale = (hd as f64).sqrt().recip();
    let mut t = LayerTape {
        input,
        norm: Vec::with_capacity(n),
        inv: Vec::with_capacity(n),
        q: Vec::with_capacity(n),
        k: Vec::with_capacity(n),
        v: Vec::with_capacity(n),
        probabilities: Vec::with_capacity(n),
        att: Vec::with_capacity(n),
        residual: Vec::with_capacity(n),
        ffn: Vec::with_capacity(n),
        ffn_inv: Vec::with_capacity(n),
        gate: Vec::with_capacity(n),
        up: Vec::with_capacity(n),
        activated: Vec::with_capacity(n),
    };
    for (i, x) in t.input.iter().enumerate() {
        let (z, inv) = rms(x, &w.attention_norm, c.epsilon)?;
        let mut q = mat(&z, &w.query)?;
        let mut k = mat(&z, &w.key)?;
        let v = mat(&z, &w.value)?;
        rotate(&mut q, hd, c.rope_base, i, false)?;
        rotate(&mut k, hd, c.rope_base, i, false)?;
        t.norm.push(z);
        t.inv.push(inv);
        t.q.push(q);
        t.k.push(k);
        t.v.push(v);
    }
    let mut output = Vec::with_capacity(n);
    for i in 0..n {
        let mut prob = zeros(mul(c.query_heads, i + 1)?)?;
        let mut att = zeros(d)?;
        for h in 0..c.query_heads {
            let qo = h * hd;
            let ko = (h / group) * hd;
            let p = &mut prob[h * (i + 1)..(h + 1) * (i + 1)];
            for (j, p) in p.iter_mut().enumerate() {
                *p = dot(&t.q[i][qo..qo + hd], &t.k[j][ko..ko + hd]) * scale;
            }
            softmax(p)?;
            for (j, &p) in p.iter().enumerate() {
                for a in 0..hd {
                    att[qo + a] += p * t.v[j][ko + a];
                }
            }
        }
        finite(&att)?;
        let residual = row_sum(&t.input[i], &mat(&att, &w.attention_out)?)?;
        let (ffn, ffn_inv) = rms(&residual, &w.ffn_norm, c.epsilon)?;
        let gate = mat(&ffn, &w.gate)?;
        let up = mat(&ffn, &w.up)?;
        let activated: Vec<_> = gate
            .iter()
            .zip(&up)
            .map(|(&g, &u)| g * sigmoid(g) * u)
            .collect();
        finite(&activated)?;
        output.push(row_sum(&residual, &mat(&activated, &w.down)?)?);
        t.probabilities.push(prob);
        t.att.push(att);
        t.residual.push(residual);
        t.ffn.push(ffn);
        t.ffn_inv.push(ffn_inv);
        t.gate.push(gate);
        t.up.push(up);
        t.activated.push(activated);
    }
    Ok((output, t))
}
fn backward_layer(
    c: &Config,
    w: &LayerWeights<f64>,
    g: &mut LayerWeights<f64>,
    t: LayerTape,
    dy: Vec<Vec<f64>>,
) -> Result<Vec<Vec<f64>>> {
    let n = t.input.len();
    let d = c.width;
    let hd = c.head_dim()?;
    let kw = c.kv_width()?;
    let group = c.query_heads / c.kv_heads;
    let scale = (hd as f64).sqrt().recip();
    let mut dq = rows(n, d)?;
    let mut dk = rows(n, kw)?;
    let mut dv = rows(n, kw)?;
    let mut dx = Vec::with_capacity(n);
    for (i, dy) in dy.iter().enumerate() {
        let da = mat_backward(&t.activated[i], &w.down, dy, &mut g.down)?;
        let mut dg = zeros(c.hidden)?;
        let mut du = zeros(c.hidden)?;
        for j in 0..c.hidden {
            let z = t.gate[i][j];
            let s = sigmoid(z);
            dg[j] = da[j] * t.up[i][j] * s * (1. + z * (1. - s));
            du[j] = da[j] * z * s;
        }
        let mut df = mat_backward(&t.ffn[i], &w.gate, &dg, &mut g.gate)?;
        acc(&mut df, &mat_backward(&t.ffn[i], &w.up, &du, &mut g.up)?);
        let dr = row_sum(
            dy,
            &rms_backward(
                &t.residual[i],
                &w.ffn_norm,
                t.ffn_inv[i],
                &df,
                &mut g.ffn_norm,
            )?,
        )?;
        let datt = mat_backward(&t.att[i], &w.attention_out, &dr, &mut g.attention_out)?;
        dx.push(dr);
        // Causal attention backward: each query contributes to all valid keys
        // and values, with grouped heads sharing key/value gradient slots.
        for h in 0..c.query_heads {
            let qo = h * hd;
            let ko = (h / group) * hd;
            let p = &t.probabilities[i][h * (i + 1)..(h + 1) * (i + 1)];
            let da = &datt[qo..qo + hd];
            let dp: Vec<_> = (0..=i).map(|j| dot(da, &t.v[j][ko..ko + hd])).collect();
            let center = dot(p, &dp);
            for j in 0..=i {
                let ds = p[j] * (dp[j] - center) * scale;
                for a in 0..hd {
                    dq[i][qo + a] += ds * t.k[j][ko + a];
                    dk[j][ko + a] += ds * t.q[i][qo + a];
                    dv[j][ko + a] += p[j] * da[a];
                }
            }
        }
    }
    for i in 0..n {
        // Orthogonal RoPE Jacobian transpose is inverse rotation.
        rotate(&mut dq[i], hd, c.rope_base, i, true)?;
        rotate(&mut dk[i], hd, c.rope_base, i, true)?;
        let mut dn = mat_backward(&t.norm[i], &w.query, &dq[i], &mut g.query)?;
        acc(
            &mut dn,
            &mat_backward(&t.norm[i], &w.key, &dk[i], &mut g.key)?,
        );
        acc(
            &mut dn,
            &mat_backward(&t.norm[i], &w.value, &dv[i], &mut g.value)?,
        );
        acc(
            &mut dx[i],
            &rms_backward(
                &t.input[i],
                &w.attention_norm,
                t.inv[i],
                &dn,
                &mut g.attention_norm,
            )?,
        );
        finite(&dx[i])?;
    }
    Ok(dx)
}

fn accumulate_example(
    model: &Model<f64>,
    example: &CausalExample,
    mode: EmbeddingMode,
    weight: f64,
    grad: &mut Weights<f64>,
) -> Result<f64> {
    if example.labels.iter().skip(1).all(Option::is_none) {
        return Ok(0.);
    }
    let c = &model.config;
    let w = &model.weights;
    let d = c.width;
    let n = example.tokens.len();
    let mut x: Vec<_> = example
        .tokens
        .iter()
        .map(|&t| w.embedding[t * d..(t + 1) * d].to_vec())
        .collect();
    let mut tape = Vec::with_capacity(c.layers);
    for l in &w.layers {
        let (output, saved) = forward_layer(c, l, x)?;
        x = output;
        tape.push(saved);
    }
    let mut dy = rows(n, d)?;
    let mut loss = 0.;
    for i in 0..n - 1 {
        let Some(target) = example.labels[i + 1] else {
            continue;
        };
        let (z, inv) = rms(&x[i], &w.final_norm, c.epsilon)?;
        let mut logits = mat(&z, &w.output)?;
        let target_logit = logits[target];
        let (max, log_sum) = softmax(&mut logits)?;
        // Stable logsumexp difference avoids forming a possibly overflowing
        // max+log_sum intermediate.
        loss += ((max - target_logit) + log_sum) * weight;
        logits[target] -= 1.;
        for v in &mut logits {
            *v *= weight;
        }
        let out_grad = match mode {
            EmbeddingMode::Untied => &mut grad.output,
            EmbeddingMode::Tied => &mut grad.embedding,
        };
        let dz = mat_backward(&z, &w.output, &logits, out_grad)?;
        dy[i] = rms_backward(&x[i], &w.final_norm, inv, &dz, &mut grad.final_norm)?;
    }
    for ((lw, lg), saved) in w
        .layers
        .iter()
        .zip(&mut grad.layers)
        .rev()
        .zip(tape.into_iter().rev())
    {
        dy = backward_layer(c, lw, lg, saved, dy)?;
    }
    // Repeated token IDs intentionally scatter-add into the same canonical
    // embedding row. In tied mode output gradient is already in that slot.
    for (&token, dx) in example.tokens.iter().zip(dy) {
        acc(&mut grad.embedding[token * d..(token + 1) * d], &dx);
    }
    if !loss.is_finite() {
        return Err(Error::Nonfinite);
    }
    Ok(loss)
}

/// Computes exact analytic reverse-mode gradients for every dense Llama-style
/// decoder tensor; masks shifted targets, supports variable valid lengths,
/// and normalizes by the global count of scored tokens rather than examples.
pub fn causal_loss_gradient(
    model: &Model<f64>,
    batch: &[CausalExample],
    mode: EmbeddingMode,
    limits: TrainingLimits,
) -> Result<LossGradient> {
    let bounds = preflight(model, batch, limits, mode)?;
    let mut parameters = zero_weights(&model.config)?;
    let weight = (bounds.targets as f64).recip();
    let mut loss = 0.;
    for ex in batch {
        loss += accumulate_example(model, ex, mode, weight, &mut parameters)?;
    }
    if !loss.is_finite() {
        return Err(Error::Nonfinite);
    }
    for s in slices(&parameters, mode) {
        finite(s)?;
    }
    Ok(LossGradient {
        loss,
        target_count: bounds.targets,
        parameters,
        workspace_bound_elements: bounds.workspace,
        mac_bound: bounds.macs,
    })
}

pub mod lora;
mod trainer;
pub use trainer::{CausalTrainer, ClipDecision, NormSummary, Optimizer, StepMetrics};

/// Widen the exact F32 decoded logical weights without retraining or
/// re-quantizing. Allows standard native GGUF loader output to enter F64
/// training with the original logical values and architecture preserved.
pub fn widen_model(model: &Model<f32>) -> Result<Model<f64>> {
    let w = model.weights();
    let widen = |x: &[f32]| -> Vec<f64> { x.iter().copied().map(f64::from).collect() };
    Model::new(
        model.config().clone(),
        Weights {
            embedding: widen(&w.embedding),
            layers: w
                .layers
                .iter()
                .map(|l| LayerWeights {
                    attention_norm: widen(&l.attention_norm),
                    query: widen(&l.query),
                    key: widen(&l.key),
                    value: widen(&l.value),
                    attention_out: widen(&l.attention_out),
                    ffn_norm: widen(&l.ffn_norm),
                    gate: widen(&l.gate),
                    up: widen(&l.up),
                    down: widen(&l.down),
                })
                .collect(),
            final_norm: widen(&w.final_norm),
            output: widen(&w.output),
        },
    )
}
