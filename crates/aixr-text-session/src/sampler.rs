//! Deterministic native categorical sampler with explicit PRNG state.
use crate::{Error, Result};
use aixr_tokenizer::TokenId;

/// Greedy is the existing default. Sampling applies temperature scaling,
/// top-k then nucleus (top-p), then categorical sampling.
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
            } => {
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
        let state = match config {
            Sampling::Greedy => 0,
            Sampling::Sample { seed, .. } => seed,
        };
        Ok(Self { config, state })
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
        if logits.len() != allowed.len() {
            return Err(Error::Invalid("sampling mask"));
        }
        self.select_where(logits, |i| allowed[i])
    }
    pub(crate) fn select_where(
        &mut self,
        logits: &[f32],
        allowed: impl Fn(usize) -> bool,
    ) -> Result<TokenId> {
        if logits.is_empty()
            || logits.len() > u32::MAX as usize
            || logits.iter().any(|v| !v.is_finite())
        {
            return Err(Error::Invalid("logits"));
        }
        match self.config {
            Sampling::Greedy => {
                let mut best = None;
                for (i, &score) in logits.iter().enumerate() {
                    if allowed(i) && best.is_none_or(|(_, v)| score > v) {
                        best = Some((i, score));
                    }
                }
                best.map(|(i, _)| i as TokenId)
                    .ok_or(Error::Invalid("no generation candidate"))
            }
            Sampling::Sample {
                temperature,
                top_k,
                top_p,
                ..
            } => {
                let mut candidates = Vec::new();
                candidates
                    .try_reserve_exact(logits.len())
                    .map_err(|_| Error::Allocation)?;
                for (i, &score) in logits.iter().enumerate() {
                    if allowed(i) {
                        candidates.push((i, f64::from(score)));
                    }
                }
                if candidates.is_empty() {
                    return Err(Error::Invalid("no generation candidate"));
                }
                // Finite inputs: numerical equality, including signed zero,
                // breaks ties on the lower token ID.
                candidates.sort_unstable_by(|a, b| {
                    b.1.partial_cmp(&a.1)
                        .expect("finite")
                        .then_with(|| a.0.cmp(&b.0))
                });
                if let Some(k) = top_k {
                    candidates.truncate(k);
                }
                let max = candidates[0].1;
                let mut sum = 0.;
                for (_, weight) in &mut candidates {
                    // Shift before dividing. Very small temperature may
                    // produce -infinity, correctly corresponding to zero mass.
                    *weight = ((*weight - max) / temperature).exp();
                    sum += *weight;
                }
                if !sum.is_finite() || sum <= 0. {
                    return Err(Error::Invalid("sampling mass"));
                }
                let target = top_p * sum;
                let mut retained = 0.;
                let mut count = 0;
                for (_, weight) in &candidates {
                    retained += *weight;
                    count += 1;
                    if retained >= target {
                        break;
                    }
                }
                if !retained.is_finite() || retained <= 0. {
                    return Err(Error::Invalid("sampling retained mass"));
                }
                candidates.truncate(count);
                let u = self.uniform();
                let draw = u * retained;
                let mut cumulative = 0.;
                let mut last = candidates[0].0;
                for (id, weight) in candidates {
                    if weight > 0. {
                        last = id;
                    }
                    cumulative += weight;
                    if draw < cumulative {
                        return Ok(id as TokenId);
                    }
                }
                // Finite summation and multiplication can round a draw to
                // the final boundary; choose the last positive-mass token.
                Ok(last as TokenId)
            }
        }
    }
    fn uniform(&mut self) -> f64 {
        self.state = self.state.wrapping_add(0x9e3779b97f4a7c15);
        let mut z = self.state;
        z = (z ^ (z >> 30)).wrapping_mul(0xbf58476d1ce4e5b9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94d049bb133111eb);
        z ^= z >> 31;
        // Exactly representable 53 random bits in [0,1).
        (z >> 11) as f64 * (1.0 / 9007199254740992.0)
    }
}
