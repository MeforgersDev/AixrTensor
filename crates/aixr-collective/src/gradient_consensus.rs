//! Sharded gradient clipping/overflow consensus over the existing real CPU
//! rank transport. No full gradient vector crosses the network: finite
//! flags, scaling configuration, maxima and sums are scalar reductions.
//! Includes a native sharded SGD step with a collective prepare vote. This is
//! not a distributed durable transaction across crashes after final commit.
use crate::{Error, LoopbackRank, Reduction, Result};
use std::time::Duration;

#[derive(Debug, Clone, Copy, PartialEq)]
pub struct GradientClip {
    /// Loss scaler used when accumulating the local (scaled) gradients.
    pub loss_scale: f64,
    /// None computes/report norm and unscales without clipping.
    pub max_norm: Option<f64>,
}
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct ClipConsensus {
    /// Can be +infinity when a finite clipped gradient is representable.
    pub unclipped_norm: f64,
    pub clip_factor: f64,
    pub loss_scale: f64,
}
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum GradientConsensus {
    Ready(ClipConsensus),
    /// At least one rank had invalid/unrepresentable gradients. All ranks
    /// skip the entire update without transferring nonfinite elements.
    Overflow,
}
fn finite_positive(v: f64) -> bool {
    v.is_finite() && v > 0.
}
impl GradientClip {
    fn valid(self) -> bool {
        finite_positive(self.loss_scale) && self.max_norm.is_none_or(finite_positive)
    }
}
impl ClipConsensus {
    pub fn unscale_clip(self, g: f64) -> Result<f64> {
        let v = (g / self.loss_scale) * self.clip_factor;
        if !v.is_finite() {
            Err(Error::NonFinite)
        } else {
            Ok(v)
        }
    }
}
/// Stable global L2 norm from disjoint gradient shards, including empty shards.
/// Max reduction votes bad gradients and validates identical per-rank config;
/// one scalar sum reduction combines squared values normalized by global max.
/// Both payload directions remain constant size independently of shard lengths.
pub fn global_gradient_clip(
    rank: &mut LoopbackRank,
    gradient: &[f64],
    config: GradientClip,
    timeout: Duration,
) -> Result<GradientConsensus> {
    let valid = config.valid();
    let loss_scale = if valid { config.loss_scale } else { 1. };
    let max_norm = if valid {
        config.max_norm.unwrap_or(0.)
    } else {
        0.
    };
    let mut local_scale = 0f64;
    let mut squares = 0f64;
    let mut overflow = false;
    for &value in gradient {
        let v = (value / loss_scale).abs();
        if !v.is_finite() {
            overflow = true;
            continue;
        }
        if v == 0. {
            continue;
        }
        if v > local_scale {
            squares = 1. + squares * (local_scale / v).powi(2);
            local_scale = v;
        } else {
            squares += (v / local_scale).powi(2);
        }
    }
    let first = rank.all_reduce(
        Reduction::Maximum,
        &[
            local_scale,
            f64::from(!valid),
            f64::from(overflow),
            loss_scale,
            -loss_scale,
            max_norm,
            -max_norm,
        ],
        timeout,
    )?;
    if first.len() != 7 {
        return Err(Error::Mismatch);
    }
    if first[1] != 0. {
        return Err(Error::Invalid("gradient clipping configuration"));
    }
    if first[3] != -first[4] || first[5] != -first[6] {
        return Err(Error::Mismatch);
    }
    if first[2] != 0. {
        return Ok(GradientConsensus::Overflow);
    }
    let global_scale = first[0];
    let normalized = if global_scale == 0. {
        0.
    } else {
        squares * (local_scale / global_scale).powi(2)
    };
    let reduced = rank.all_reduce(Reduction::Sum, &[normalized], timeout)?;
    let Some(&sum) = reduced.first() else {
        return Err(Error::Mismatch);
    };
    if reduced.len() != 1 || sum < 0. {
        return Err(Error::Mismatch);
    }
    let root = sum.sqrt();
    let norm = global_scale * root;
    let clip_factor = match config.max_norm {
        Some(max) if norm > max => (max / global_scale) / root,
        _ if norm.is_finite() => 1.,
        _ => return Ok(GradientConsensus::Overflow),
    };
    if !finite_positive(clip_factor) || clip_factor > 1. {
        return Ok(GradientConsensus::Overflow);
    }
    Ok(GradientConsensus::Ready(ClipConsensus {
        unclipped_norm: norm,
        clip_factor,
        loss_scale,
    }))
}

#[derive(Debug, Clone, Copy, PartialEq)]
pub struct ShardedSgdConfig {
    pub gradient: GradientClip,
    pub learning_rate: f64,
    pub weight_decay: f64,
}
impl ShardedSgdConfig {
    fn valid(self) -> bool {
        finite_positive(self.learning_rate)
            && self.weight_decay.is_finite()
            && self.weight_decay >= 0.
            && self.learning_rate * self.weight_decay <= 1.
    }
}
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum ShardedStep {
    Applied(ClipConsensus),
    /// No shard changes on any rank if clipping or candidate parameters
    /// were nonfinite. Caller may reduce loss scale and try next generation.
    SkippedOverflow,
}
/// Each rank owns its own parameter shard. Scalar reductions first validate
/// global clipping/unscale, then all rank candidates and optimizer settings.
/// Local parameters are not touched until every rank votes a finite candidate.
/// Network failure before the final collective returns leaves this rank
/// unchanged; process failure after consensus needs checkpoint recovery.
pub fn sharded_sgd_step(
    rank: &mut LoopbackRank,
    parameters: &mut [f64],
    scaled_gradients: &[f64],
    config: ShardedSgdConfig,
    timeout: Duration,
) -> Result<ShardedStep> {
    let agreement = global_gradient_clip(rank, scaled_gradients, config.gradient, timeout)?;
    let GradientConsensus::Ready(clip) = agreement else {
        return Ok(ShardedStep::SkippedOverflow);
    };
    let valid = config.valid() && parameters.len() == scaled_gradients.len();
    let lr = if valid { config.learning_rate } else { 1. };
    let decay = if valid { config.weight_decay } else { 0. };
    let mut candidate = Vec::new();
    let allocation = valid && candidate.try_reserve_exact(parameters.len()).is_ok();
    let mut nonfinite = false;
    if allocation {
        for (&p, &g) in parameters.iter().zip(scaled_gradients) {
            let Ok(g) = clip.unscale_clip(g) else {
                nonfinite = true;
                break;
            };
            let updated = p * (1. - lr * decay) - lr * g;
            if !updated.is_finite() {
                nonfinite = true;
                break;
            }
            candidate.push(updated);
        }
    }
    // Configuration mismatch, local invalid shape, local allocation failure,
    // and nonfinite candidate are distinct global decisions in one prepare.
    // All ranks participate even when local preparation failed.
    let votes = rank.all_reduce(
        Reduction::Maximum,
        &[
            f64::from(!valid),
            f64::from(valid && !allocation),
            f64::from(nonfinite),
            lr,
            -lr,
            decay,
            -decay,
        ],
        timeout,
    )?;
    if votes.len() != 7 {
        return Err(Error::Mismatch);
    }
    if votes[0] != 0. {
        return Err(Error::Invalid("sharded SGD shape/configuration"));
    }
    if votes[1] != 0. {
        return Err(Error::Limit("sharded SGD candidate allocation"));
    }
    if votes[3] != -votes[4] || votes[5] != -votes[6] {
        return Err(Error::Mismatch);
    }
    if votes[2] != 0. {
        return Ok(ShardedStep::SkippedOverflow);
    }
    if candidate.len() != parameters.len() {
        return Err(Error::Mismatch);
    }
    parameters.copy_from_slice(&candidate);
    Ok(ShardedStep::Applied(clip))
}

/// Deterministic caller-owned scaler state; every rank consumes only the
/// globally agreed outcome. Skips from nonfinite candidates back off; only
/// committed finite steps contribute to the growth interval.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct DynamicLossScaler {
    scale: f64,
    minimum: f64,
    maximum: f64,
    growth: f64,
    backoff: f64,
    interval: u64,
    successful: u64,
}
impl DynamicLossScaler {
    pub fn new(
        scale: f64,
        minimum: f64,
        maximum: f64,
        growth: f64,
        backoff: f64,
        interval: u64,
    ) -> Result<Self> {
        if !finite_positive(scale)
            || !finite_positive(minimum)
            || !finite_positive(maximum)
            || minimum > scale
            || scale > maximum
            || !growth.is_finite()
            || growth <= 1.
            || !finite_positive(backoff)
            || backoff >= 1.
            || interval == 0
        {
            return Err(Error::Invalid("loss scaler configuration"));
        }
        Ok(Self {
            scale,
            minimum,
            maximum,
            growth,
            backoff,
            interval,
            successful: 0,
        })
    }
    pub fn scale(self) -> f64 {
        self.scale
    }
    pub fn consecutive_successes(self) -> u64 {
        self.successful
    }
    /// Invalid/transport failures are not ShardedStep outcomes: the caller
    /// must recover the rank group, rather than advance scaler state.
    pub fn observe(&mut self, outcome: ShardedStep) -> Result<f64> {
        match outcome {
            ShardedStep::Applied(clip) => {
                if clip.loss_scale != self.scale {
                    return Err(Error::Mismatch);
                }
                self.successful = self.successful.checked_add(1).ok_or(Error::Overflow)?;
                if self.successful == self.interval {
                    self.scale = (self.scale * self.growth).min(self.maximum);
                    self.successful = 0;
                }
            }
            ShardedStep::SkippedOverflow => {
                self.scale = (self.scale * self.backoff).max(self.minimum);
                self.successful = 0;
            }
        }
        Ok(self.scale)
    }
}

impl DynamicLossScaler {
    /// Exact portable scaler metadata. Values represented as IEEE bits.
    pub fn checkpoint_words(self) -> [u64; 7] {
        [
            self.scale.to_bits(),
            self.minimum.to_bits(),
            self.maximum.to_bits(),
            self.growth.to_bits(),
            self.backoff.to_bits(),
            self.interval,
            self.successful,
        ]
    }
    pub fn from_checkpoint_words(x: [u64; 7]) -> Result<Self> {
        let mut s = Self::new(
            f64::from_bits(x[0]),
            f64::from_bits(x[1]),
            f64::from_bits(x[2]),
            f64::from_bits(x[3]),
            f64::from_bits(x[4]),
            x[5],
        )?;
        if x[6] >= x[5] {
            return Err(Error::Invalid("scaler checkpoint success count"));
        }
        s.successful = x[6];
        Ok(s)
    }
    /// Consume only a globally agreed whole-model outcome.
    pub fn observe_fsdp(&mut self, outcome: crate::FsdpStep) -> Result<()> {
        match outcome {
            crate::FsdpStep::Applied(_) => {
                self.successful = self.successful.checked_add(1).ok_or(Error::Overflow)?;
                if self.successful == self.interval {
                    self.scale = (self.scale * self.growth).min(self.maximum);
                    self.successful = 0;
                }
            }
            crate::FsdpStep::SkippedOverflow => {
                self.scale = (self.scale * self.backoff).max(self.minimum);
                self.successful = 0;
            }
            crate::FsdpStep::EmptyBatch => {}
        }
        Ok(())
    }
}
