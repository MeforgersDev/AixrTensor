//! Deterministic native categorical sampler with explicit PRNG state.
use crate::{Error, Result};
use aixr_tokenizer::TokenId;
use std::collections::BTreeMap;

/// Explicit advanced chain order: recent history penalties -> temperature
/// -> top-k -> min-p (relative to maximum probability) -> nucleus -> draw.
/// min_keep applies to min-p/nucleus within top-k's retained set.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct AdvancedSampling {
    pub temperature: f64,
    pub top_k: Option<usize>,
    pub top_p: f64,
    pub min_p: f64,
    pub min_keep: usize,
    pub last_n: usize,
    pub repeat_penalty: f64,
    pub frequency_penalty: f64,
    pub presence_penalty: f64,
    pub seed: u64,
}
impl AdvancedSampling {
    pub fn validate(self) -> Result<()> {
        basic(self.temperature, self.top_k, self.top_p)?;
        if !self.min_p.is_finite()
            || !(0. ..=1.).contains(&self.min_p)
            || self.min_keep == 0
            || self.min_keep > 1_000_000
            || self.last_n > 1_000_000
            || !self.repeat_penalty.is_finite()
            || self.repeat_penalty <= 0.
            || !self.frequency_penalty.is_finite()
            || !self.presence_penalty.is_finite()
        {
            return Err(Error::Invalid("advanced sampling options"));
        }
        Ok(())
    }
}
fn basic(temperature: f64, top_k: Option<usize>, top_p: f64) -> Result<()> {
    if !temperature.is_finite() || temperature <= 0. {
        return Err(Error::Invalid("temperature"));
    }
    if matches!(top_k, Some(0)) {
        return Err(Error::Invalid("top-k"));
    }
    if !top_p.is_finite() || top_p <= 0. || top_p > 1. {
        return Err(Error::Invalid("top-p"));
    }
    Ok(())
}
/// Greedy and Sample preserve version-1/version-2 checkpoint semantics.
#[derive(Debug, Clone, Copy, PartialEq, Default)]
pub enum Sampling {
    #[default]
    Greedy,
    Sample {
        temperature: f64,
        top_k: Option<usize>,
        top_p: f64,
        seed: u64,
    },
    Advanced(AdvancedSampling),
}
impl Sampling {
    pub fn validate(self) -> Result<()> {
        match self {
            Self::Greedy => Ok(()),
            Self::Sample {
                temperature,
                top_k,
                top_p,
                ..
            } => basic(temperature, top_k, top_p),
            Self::Advanced(x) => x.validate(),
        }
    }
    fn seed(self) -> u64 {
        match self {
            Self::Greedy => 0,
            Self::Sample { seed, .. } => seed,
            Self::Advanced(x) => x.seed,
        }
    }
    fn as_advanced(self) -> Option<AdvancedSampling> {
        match self {
            Self::Greedy => None,
            Self::Advanced(x) => Some(x),
            Self::Sample {
                temperature,
                top_k,
                top_p,
                seed,
            } => Some(AdvancedSampling {
                temperature,
                top_k,
                top_p,
                seed,
                min_p: 0.,
                min_keep: 1,
                last_n: 0,
                repeat_penalty: 1.,
                frequency_penalty: 0.,
                presence_penalty: 0.,
            }),
        }
    }
}
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Sampler {
    config: Sampling,
    state: u64,
}
impl Sampler {
    pub fn new(config: Sampling) -> Result<Self> {
        config.validate()?;
        Ok(Self {
            config,
            state: config.seed(),
        })
    }
    pub fn config(&self) -> Sampling {
        self.config
    }
    pub fn rng_state(&self) -> u64 {
        self.state
    }
    /// Native categorical draw. All logits must be finite, including masked
    /// entries. Explicit mask must match vocabulary length.
    pub fn select(&mut self, logits: &[f32], allowed: &[bool]) -> Result<TokenId> {
        self.select_with_history(logits, allowed, &[], &[])
    }
    /// Prompt and committed generated history are logically concatenated.
    /// Neither the history slices nor the RNG state are mutated on failure.
    pub fn select_with_history(
        &mut self,
        logits: &[f32],
        allowed: &[bool],
        prompt: &[TokenId],
        generated: &[TokenId],
    ) -> Result<TokenId> {
        if logits.len() != allowed.len() {
            return Err(Error::Invalid("sampling mask"));
        }
        self.select_where_with_history(logits, |i| allowed[i], prompt, generated)
    }
    pub(crate) fn select_where_with_history(
        &mut self,
        logits: &[f32],
        allowed: impl Fn(usize) -> bool,
        prompt: &[TokenId],
        generated: &[TokenId],
    ) -> Result<TokenId> {
        validate_logits(logits)?;
        if let Some(cfg) = self.config.as_advanced() {
            let (candidates, retained) = weights(cfg, logits, allowed, prompt, generated)?;
            let draw = self.uniform() * retained;
            let mut cumulative = 0.;
            let mut last = candidates[0].0;
            for (id, weight) in candidates {
                if weight > 0. {
                    last = id
                }
                cumulative += weight;
                if draw < cumulative {
                    return Ok(id as TokenId);
                }
            }
            // Finite summation and multiplication can round a draw to the
            // final boundary; choose the last positive-mass token.
            Ok(last as TokenId)
        } else {
            let mut best = None;
            for (i, &score) in logits.iter().enumerate() {
                if allowed(i) && best.is_none_or(|(_, v)| score > v) {
                    best = Some((i, score));
                }
            }
            best.map(|(i, _)| i as TokenId)
                .ok_or(Error::Invalid("no generation candidate"))
        }
    }
    /// Auditable actual filtered probability distribution in descending logit
    /// order with deterministic low-ID tie breaking. Does not advance RNG.
    pub fn distribution(
        &self,
        logits: &[f32],
        allowed: &[bool],
        prompt: &[TokenId],
        generated: &[TokenId],
    ) -> Result<Vec<(TokenId, f64)>> {
        if logits.len() != allowed.len() {
            return Err(Error::Invalid("sampling mask"));
        }
        validate_logits(logits)?;
        if let Some(cfg) = self.config.as_advanced() {
            let (w, sum) = weights(cfg, logits, |i| allowed[i], prompt, generated)?;
            Ok(w.into_iter()
                .map(|(id, p)| (id as TokenId, p / sum))
                .collect())
        } else {
            let mut copy = *self;
            Ok(vec![(copy.select(logits, allowed)?, 1.)])
        }
    }
    pub(crate) fn expected_state_after(&self, count: usize) -> u64 {
        match self.config {
            Sampling::Greedy => 0,
            _ => self
                .config
                .seed()
                .wrapping_add((count as u64).wrapping_mul(0x9e3779b97f4a7c15)),
        }
    }
    pub(crate) fn restore_state(&mut self, state: u64) {
        self.state = state;
    }
    fn uniform(&mut self) -> f64 {
        self.state = self.state.wrapping_add(0x9e3779b97f4a7c15);
        let mut z = self.state;
        z = (z ^ (z >> 30)).wrapping_mul(0xbf58476d1ce4e5b9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94d049bb133111eb);
        z ^= z >> 31;
        (z >> 11) as f64 * (1.0 / 9007199254740992.0)
    }
}
fn validate_logits(logits: &[f32]) -> Result<()> {
    if logits.is_empty()
        || logits.len() > u32::MAX as usize
        || logits.iter().any(|v| !v.is_finite())
    {
        return Err(Error::Invalid("logits"));
    }
    Ok(())
}
type Weights = Vec<(usize, f64)>;
fn weights(
    cfg: AdvancedSampling,
    logits: &[f32],
    allowed: impl Fn(usize) -> bool,
    prompt: &[TokenId],
    generated: &[TokenId],
) -> Result<(Weights, f64)> {
    let mut counts = BTreeMap::<TokenId, usize>::new();
    for &id in prompt.iter().chain(generated).rev().take(cfg.last_n) {
        if id as usize >= logits.len() {
            return Err(Error::Invalid("sampling history token"));
        }
        *counts.entry(id).or_default() += 1;
    }
    let mut candidates = Vec::new();
    candidates
        .try_reserve_exact(logits.len())
        .map_err(|_| Error::Allocation)?;
    for (id, &score) in logits.iter().enumerate() {
        if !allowed(id) {
            continue;
        }
        let mut score = f64::from(score);
        if let Some(&n) = counts.get(&(id as TokenId)) {
            // Avoid increasing the attractiveness of negative logits under
            // repeat penalties. Frequency and presence are additive.
            score = if score <= 0. {
                score * cfg.repeat_penalty
            } else {
                score / cfg.repeat_penalty
            };
            score -= cfg.frequency_penalty * n as f64 + cfg.presence_penalty;
        }
        if !score.is_finite() {
            return Err(Error::Invalid("adjusted logits"));
        }
        candidates.push((id, score));
    }
    if candidates.is_empty() {
        return Err(Error::Invalid("no generation candidate"));
    }
    candidates.sort_unstable_by(|a, b| {
        b.1.partial_cmp(&a.1)
            .expect("finite")
            .then_with(|| a.0.cmp(&b.0))
    });
    if let Some(k) = cfg.top_k {
        candidates.truncate(k)
    }
    let max = candidates[0].1;
    for (_, weight) in &mut candidates {
        *weight = ((*weight - max) / cfg.temperature).exp();
    }
    if cfg.min_p > 0. {
        let count = candidates
            .iter()
            .take_while(|(_, w)| *w >= cfg.min_p)
            .count()
            .max(cfg.min_keep)
            .min(candidates.len());
        candidates.truncate(count);
    }
    let sum = candidates.iter().map(|(_, w)| w).sum::<f64>();
    if !sum.is_finite() || sum <= 0. {
        return Err(Error::Invalid("sampling mass"));
    }
    let target = cfg.top_p * sum;
    let mut retained = 0.;
    let mut count = 0;
    for (_, weight) in &candidates {
        retained += *weight;
        count += 1;
        if retained >= target && count >= cfg.min_keep {
            break;
        }
    }
    if !retained.is_finite() || retained <= 0. {
        return Err(Error::Invalid("sampling retained mass"));
    }
    candidates.truncate(count);
    Ok((candidates, retained))
}
