use crate::norm::normalize;
use crate::{
    linear_last_dim, projected_self_attention, AttentionMask, LinearParams, MultiHeadConfig,
    NormKind, NormParams, ProjectionParams,
};
use aixr_autograd::{Tape, Var};
use aixr_core::{Error, Result};
use aixr_nn::{Activation, Mode, SeededRng};

#[derive(Debug, Clone, Copy)]
pub struct FeedForwardParams<'a> {
    pub expand: LinearParams<'a>,
    pub contract: LinearParams<'a>,
    pub activation: Activation,
}

/// Two learned linear projections with the requested activation between them,
/// applied independently over the feature dimension of all leading rows.
pub fn feed_forward(tape: &mut Tape, input: &Var, params: FeedForwardParams<'_>) -> Result<Var> {
    let expanded = linear_last_dim(tape, input, params.expand)?;
    let activated = match params.activation {
        Activation::Relu => tape.relu(&expanded)?,
        Activation::Tanh => tape.tanh(&expanded)?,
        Activation::Sigmoid => tape.sigmoid(&expanded)?,
        Activation::Silu => tape.silu(&expanded)?,
    };
    linear_last_dim(tape, &activated, params.contract)
}

#[derive(Debug, Clone, Copy)]
pub struct TransformerBlockConfig {
    pub attention: MultiHeadConfig,
    pub norm_kind: NormKind,
    pub epsilon: f64,
}

#[derive(Debug, Clone, Copy)]
pub struct TransformerBlockParams<'a> {
    pub norm1: NormParams<'a>,
    pub norm2: NormParams<'a>,
    pub attention: ProjectionParams<'a>,
    pub feed_forward: FeedForwardParams<'a>,
}

/// Pre-normalized residual block:
/// x' = x + Attention(Norm(x)); y = x' + FFN(Norm(x')).
/// All paths, including learned projection and normalization parameters,
/// remain in the native tape for reverse gradients.
pub fn transformer_block(
    tape: &mut Tape,
    input: &Var,
    params: TransformerBlockParams<'_>,
    masks: &[AttentionMask],
    config: TransformerBlockConfig,
    mode: Mode,
    rng: &mut SeededRng,
) -> Result<Var> {
    let x = tape.value(input)?;
    if x.rank() != 3 || x.shape()[2] == 0 {
        return Err(Error::Shape(
            "transformer block requires [batch,sequence,width]".into(),
        ));
    }
    let shape = x.shape().to_vec();
    let dtype = x.dtype();
    let mut next_rng = *rng;
    let norm1 = normalize(
        tape,
        input,
        1,
        config.epsilon,
        config.norm_kind,
        params.norm1,
    )?;
    let attention = projected_self_attention(
        tape,
        &norm1,
        params.attention,
        masks,
        config.attention,
        mode,
        &mut next_rng,
    )?;
    if tape.value(&attention.output)?.shape() != shape
        || tape.value(&attention.output)?.dtype() != dtype
    {
        return Err(Error::Shape(
            "attention projection does not match residual width".into(),
        ));
    }
    let residual = tape.add(input, &attention.output)?;
    let norm2 = normalize(
        tape,
        &residual,
        1,
        config.epsilon,
        config.norm_kind,
        params.norm2,
    )?;
    let ff = feed_forward(tape, &norm2, params.feed_forward)?;
    if tape.value(&ff)?.shape() != shape || tape.value(&ff)?.dtype() != dtype {
        return Err(Error::Shape(
            "feed-forward projection does not match residual width".into(),
        ));
    }
    let output = tape.add(&residual, &ff)?;
    crate::primitives::ensure_finite(tape.value(&output)?, "transformer residual output")?;

    *rng = next_rng;
    Ok(output)
}
