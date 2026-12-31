use crate::primitives::{
    allocated, constant, ensure_finite, linear_last_dim, typed_values, LinearParams,
};
use crate::AttentionMask;
use aixr_autograd::{Tape, Var};
use aixr_core::{DType, Error, Result};
use aixr_nn::{Mode, SeededRng};

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum AllMaskedPolicy {
    Error,
    /// All-masked query rows produce exact zero probability and output,
    /// with zero gradient contribution to Q, K and V.
    Zero,
}

#[derive(Debug, Clone, Copy, PartialEq)]
pub struct AttentionConfig {
    /// Optional positive multiplier; default is 1/sqrt(query width).
    pub scale: Option<f64>,
    /// Inverted probability dropout in training mode only.
    pub dropout: f64,
    pub all_masked: AllMaskedPolicy,
}
impl Default for AttentionConfig {
    fn default() -> Self {
        Self {
            scale: None,
            dropout: 0.,
            all_masked: AllMaskedPolicy::Error,
        }
    }
}
impl AttentionConfig {
    fn multiplier(self, width: usize, dtype: DType) -> Result<f64> {
        if !self.dropout.is_finite() || !(0.0..1.0).contains(&self.dropout) {
            return Err(Error::InvalidArgument(
                "attention dropout must be in [0,1)".into(),
            ));
        }
        let scale = self.scale.unwrap_or_else(|| 1.0 / (width as f64).sqrt());
        if !scale.is_finite()
            || scale <= 0.0
            || dtype == DType::F32 && (!(scale as f32).is_finite() || scale as f32 == 0.0)
        {
            return Err(Error::InvalidArgument(
                "attention scale must be finite positive in input dtype".into(),
            ));
        }
        Ok(scale)
    }
}

#[derive(Debug, Clone, Copy, PartialEq)]
pub struct MultiHeadConfig {
    pub heads: usize,
    pub attention: AttentionConfig,
}

#[derive(Debug, Clone, Copy)]
pub struct AttentionInputs<'a> {
    pub query: &'a Var,
    pub key: &'a Var,
    pub value: &'a Var,
}
impl<'a> AttentionInputs<'a> {
    pub fn new(query: &'a Var, key: &'a Var, value: &'a Var) -> Self {
        Self { query, key, value }
    }
}

#[derive(Debug)]
pub struct AttentionResult {
    pub output: Var,
    /// Masked softmax probabilities before optional dropout.
    pub probabilities: Var,
    /// Actual weights consumed by the V matmul (after train dropout).
    pub applied_weights: Var,
}

fn mask_tensors(
    tape: &mut Tape,
    rows: usize,
    cols: usize,
    dtype: DType,
    mask: Option<&AttentionMask>,
    policy: AllMaskedPolicy,
) -> Result<(Option<Var>, Option<Var>)> {
    if let Some(mask) = mask {
        if (mask.rows(), mask.cols()) != (rows, cols) {
            return Err(Error::Shape(
                "attention mask does not match query/key lengths".into(),
            ));
        }
    }
    if rows == 0 {
        return Ok((None, None));
    }
    let has_all_masked = (0..rows).any(|i| match mask {
        Some(m) => !m.row_has_key(i),
        None => cols == 0,
    });
    if has_all_masked && policy == AllMaskedPolicy::Error {
        return Err(Error::InvalidArgument(
            "attention contains a fully masked query row".into(),
        ));
    }
    if cols == 0 {
        return Ok((None, None));
    }

    // For finite logits, a negative-infinity additive bias yields exactly
    // zero probability at disallowed keys. Fully masked rows are temporarily
    // left unmasked to avoid softmax(-Inf,...,-Inf), then zeroed explicitly
    // using a non-differentiated row mask.
    let bias = if let Some(mask) = mask {
        let n = rows.checked_mul(cols).ok_or(Error::Overflow)?;
        let mut bias = allocated(n, "attention bias")?;
        for i in 0..rows {
            let active = mask.row_has_key(i);
            for j in 0..cols {
                bias.push(if !active || mask.data()[i * cols + j] {
                    0.0
                } else {
                    f64::NEG_INFINITY
                });
            }
        }
        Some(tape.constant(typed_values(bias, &[rows, cols], dtype)?)?)
    } else {
        None
    };
    let row_gate = if has_all_masked {
        let mut gate = allocated(rows, "attention row gate")?;
        for i in 0..rows {
            gate.push(if mask.is_some_and(|m| !m.row_has_key(i)) {
                0.0
            } else {
                1.0
            });
        }
        Some(tape.constant(typed_values(gate, &[rows, 1], dtype)?)?)
    } else {
        None
    };
    Ok((bias, row_gate))
}

/// Real rank-two scaled dot-product attention:
/// scores = scale * Q K^T, P = masked stable softmax(scores), output = P V.
/// Q=[queries,width], K=[keys,width], V=[keys,value_width]. Finite inputs
/// are required; overflows in native intermediate dot products are rejected
/// explicitly. All-masked rows obey the selected policy.
pub fn scaled_dot_product_attention(
    tape: &mut Tape,
    inputs: AttentionInputs<'_>,
    mask: Option<&AttentionMask>,
    config: AttentionConfig,
    mode: Mode,
    rng: &mut SeededRng,
) -> Result<AttentionResult> {
    let AttentionInputs {
        query: q,
        key: k,
        value: v,
    } = inputs;
    let qt = tape.value(q)?;
    let kt = tape.value(k)?;
    let vt = tape.value(v)?;
    if qt.rank() != 2
        || kt.rank() != 2
        || vt.rank() != 2
        || qt.shape()[1] == 0
        || qt.shape()[1] != kt.shape()[1]
        || kt.shape()[0] != vt.shape()[0]
        || vt.shape()[1] == 0
    {
        return Err(Error::Shape(
            "attention requires Q[q,d], K[k,d], V[k,v] with positive feature widths".into(),
        ));
    }
    if qt.dtype() != kt.dtype() || qt.dtype() != vt.dtype() {
        return Err(Error::DType("attention Q/K/V dtype mismatch".into()));
    }
    ensure_finite(qt, "attention queries")?;
    ensure_finite(kt, "attention keys")?;
    ensure_finite(vt, "attention values")?;
    let rows = qt.shape()[0];
    let cols = kt.shape()[0];
    let dtype = qt.dtype();
    let scale = config.multiplier(qt.shape()[1], dtype)?;
    let (bias, gate) = mask_tensors(tape, rows, cols, dtype, mask, config.all_masked)?;
    let kt = tape.transpose(k, 0, 1)?;
    let dots = tape.matmul(q, &kt)?;
    let multiplier = constant(tape, scale, dtype)?;
    let scores = tape.mul(&dots, &multiplier)?;
    ensure_finite(
        tape.value(&scores)?,
        "attention scaled logits (arithmetic overflow)",
    )?;
    let scores = if let Some(bias) = bias {
        tape.add(&scores, &bias)?
    } else {
        scores
    };
    let probs = tape.softmax(&scores, 1)?;
    let probabilities = if let Some(gate) = gate {
        tape.mul(&probs, &gate)?
    } else {
        probs
    };
    ensure_finite(tape.value(&probabilities)?, "attention probabilities")?;

    let mut next_rng = *rng;
    let applied_weights = if mode == Mode::Train && config.dropout > 0.0 {
        let n = rows.checked_mul(cols).ok_or(Error::Overflow)?;
        let mut weights = allocated(n, "attention dropout mask")?;
        let scale = 1.0 / (1.0 - config.dropout);
        weights.extend((0..n).map(|_| {
            if next_rng.uniform01() >= config.dropout {
                scale
            } else {
                0.0
            }
        }));
        let dropout = tape.constant(typed_values(weights, &[rows, cols], dtype)?)?;
        tape.mul(&probabilities, &dropout)?
    } else {
        probabilities.clone()
    };
    let output = tape.matmul(&applied_weights, v)?;
    ensure_finite(tape.value(&output)?, "attention output")?;
    *rng = next_rng;
    Ok(AttentionResult {
        output,
        probabilities,
        applied_weights,
    })
}

fn head_matrix(
    tape: &mut Tape,
    x: &Var,
    batch: usize,
    seq: usize,
    width: usize,
    head: usize,
    head_width: usize,
) -> Result<Var> {
    let end = batch.checked_add(1).ok_or(Error::Overflow)?;
    let row = tape.slice(x, 0, batch, end, 1)?;
    let contig = tape.contiguous(&row)?;
    let matrix = tape.reshape(&contig, &[seq, width])?;
    let start = head.checked_mul(head_width).ok_or(Error::Overflow)?;
    let end = start.checked_add(head_width).ok_or(Error::Overflow)?;
    tape.slice(&matrix, 1, start, end, 1)
}

/// Native explicit per-head decomposition. Q=[batch,queries,H*d],
/// K=[batch,keys,H*d], V=[batch,keys,H*v]. The mask list may be empty,
/// one shared mask, or one mask per batch. Probability and applied-weight
/// shapes are [batch,heads,queries,keys].
pub fn multi_head_attention(
    tape: &mut Tape,
    inputs: AttentionInputs<'_>,
    masks: &[AttentionMask],
    config: MultiHeadConfig,
    mode: Mode,
    rng: &mut SeededRng,
) -> Result<AttentionResult> {
    let AttentionInputs {
        query: q,
        key: k,
        value: v,
    } = inputs;
    let qs = tape.value(q)?.shape().to_vec();
    let ks = tape.value(k)?.shape().to_vec();
    let vs = tape.value(v)?.shape().to_vec();
    if config.heads == 0
        || qs.len() != 3
        || ks.len() != 3
        || vs.len() != 3
        || qs[0] == 0
        || qs[0] != ks[0]
        || qs[0] != vs[0]
        || ks[1] != vs[1]
        || qs[2] == 0
        || vs[2] == 0
        || qs[2] != ks[2]
        || qs[2] % config.heads != 0
        || vs[2] % config.heads != 0
    {
        return Err(Error::Shape(
            "multi-head attention shape/head count mismatch".into(),
        ));
    }
    if !masks.is_empty() && masks.len() != 1 && masks.len() != qs[0] {
        return Err(Error::Shape(
            "attention requires zero, one, or batch masks".into(),
        ));
    }
    for mask in masks {
        if (mask.rows(), mask.cols()) != (qs[1], ks[1]) {
            return Err(Error::Shape("multi-head mask extent mismatch".into()));
        }
    }
    let depth = qs[2] / config.heads;
    let value_depth = vs[2] / config.heads;
    let mut next_rng = *rng;
    let mut batch_outputs = allocated(qs[0], "attention batch outputs")?;
    let mut batch_probs = allocated(qs[0], "attention batch probabilities")?;
    let mut batch_weights = allocated(qs[0], "attention batch weights")?;
    for b in 0..qs[0] {
        let mask = match masks.len() {
            0 => None,
            1 => masks.first(),
            _ => masks.get(b),
        };
        let mut outputs = allocated(config.heads, "attention head outputs")?;
        let mut probs = allocated(config.heads, "attention head probabilities")?;
        let mut weights = allocated(config.heads, "attention head weights")?;
        for h in 0..config.heads {
            let qh = head_matrix(tape, q, b, qs[1], qs[2], h, depth)?;
            let kh = head_matrix(tape, k, b, ks[1], ks[2], h, depth)?;
            let vh = head_matrix(tape, v, b, vs[1], vs[2], h, value_depth)?;
            let result = scaled_dot_product_attention(
                tape,
                AttentionInputs::new(&qh, &kh, &vh),
                mask,
                config.attention,
                mode,
                &mut next_rng,
            )?;
            outputs.push(result.output);
            probs.push(result.probabilities);
            weights.push(result.applied_weights);
        }
        batch_outputs.push(tape.concat(&outputs, 1)?);
        batch_probs.push(tape.stack(&probs, 0)?);
        batch_weights.push(tape.stack(&weights, 0)?);
    }
    let output = tape.stack(&batch_outputs, 0)?;
    let probabilities = tape.stack(&batch_probs, 0)?;
    let applied_weights = tape.stack(&batch_weights, 0)?;
    *rng = next_rng;
    Ok(AttentionResult {
        output,
        probabilities,
        applied_weights,
    })
}

#[derive(Debug, Clone, Copy)]
pub struct ProjectionParams<'a> {
    pub query: LinearParams<'a>,
    pub key: LinearParams<'a>,
    pub value: LinearParams<'a>,
    pub output: LinearParams<'a>,
}

/// Multi-head self-attention with differentiable learned Q, K, V and output
/// projections. Input rank is [batch,sequence,model_width].
pub fn projected_self_attention(
    tape: &mut Tape,
    input: &Var,
    params: ProjectionParams<'_>,
    masks: &[AttentionMask],
    config: MultiHeadConfig,
    mode: Mode,
    rng: &mut SeededRng,
) -> Result<AttentionResult> {
    if tape.value(input)?.rank() != 3 {
        return Err(Error::Shape(
            "projected self-attention requires rank-three input".into(),
        ));
    }
    let q = linear_last_dim(tape, input, params.query)?;
    let k = linear_last_dim(tape, input, params.key)?;
    let v = linear_last_dim(tape, input, params.value)?;
    let mut next_rng = *rng;
    let attention = multi_head_attention(
        tape,
        AttentionInputs::new(&q, &k, &v),
        masks,
        config,
        mode,
        &mut next_rng,
    )?;
    let output = linear_last_dim(tape, &attention.output, params.output)?;
    ensure_finite(tape.value(&output)?, "attention output projection")?;
    *rng = next_rng;
    Ok(AttentionResult {
        output,
        probabilities: attention.probabilities,
        applied_weights: attention.applied_weights,
    })
}
