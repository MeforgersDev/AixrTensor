//! Native deterministic beam search on CPU decoder forked KV pages. Search
//! scores unfiltered log-softmax over admitted tokens, not sampled RNG.
use crate::{add, mul, Budget, Engine, Error, Piece, Result, Session, Status};
use aixr_tokenizer::TokenId;
#[derive(Clone, Debug)]
pub struct BeamConfig {
    pub width: usize,
    pub length_penalty: f64,
    pub max_candidate_scores: usize,
    /// Aggregate logical cache cap for old plus prospective new hypotheses.
    /// Physical COW page capacity is reported separately by actual decoder.
    pub max_live_cache_bytes: usize,
    /// Explicit candidate restriction, if supplied. No implicit EOS insertion.
    pub allowed_tokens: Option<Vec<TokenId>>,
}
#[derive(Clone, Debug, PartialEq)]
pub struct BeamHypothesis {
    pub tokens: Vec<TokenId>,
    pub bytes: Vec<u8>,
    pub log_probability: f64,
    pub score: f64,
    pub status: Status,
    pub logical_cache_bytes: usize,
}
#[derive(Clone, Debug, PartialEq)]
pub struct BeamResult {
    pub hypotheses: Vec<BeamHypothesis>,
    pub candidate_scores: usize,
    pub native_forks: usize,
    pub native_decodes: usize,
    pub peak_logical_cache_bytes: usize,
    pub peak_shared_pages: usize,
}
struct Active<'e, 'd> {
    session: Session<'e, 'd>,
    logp: f64,
}
#[derive(Clone, Copy)]
struct Candidate {
    parent: usize,
    token: Option<TokenId>,
    byte_limit: bool,
    logp: f64,
    score: f64,
}
fn score(logp: f64, length: usize, alpha: f64) -> f64 {
    logp / (length.max(1) as f64).powf(alpha)
}
impl<'e, 'd> Session<'e, 'd> {
    fn fork_beam(&self) -> Result<Self> {
        Ok(Self {
            engine: self.engine,
            decoder: self.decoder.fork()?,
            sampler: self.sampler,
            prompt: self.prompt.clone(),
            generated: self.generated.clone(),
            bytes: self.bytes.clone(),
            logits: self.logits.clone(),
            budget: self.budget,
            status: self.status,
        })
    }
}
impl<'d> Engine<'d> {
    /// Search the same native model as ordinary sessions. Candidates are
    /// masked for control IDs, optional explicit allowlist and byte budget.
    /// Every hypothesis includes EOS in its generated sequence and score
    /// length; EOS is not forwarded into the KV cache.
    pub fn beam_search_tokens(
        &self,
        prompt: &[TokenId],
        budget: Budget,
        config: BeamConfig,
    ) -> Result<BeamResult> {
        if config.width == 0
            || config.width > self.limits.max_sequences
            || !config.length_penalty.is_finite()
            || !(0.0..=10.0).contains(&config.length_penalty)
            || config.max_candidate_scores == 0
            || config.max_live_cache_bytes == 0
        {
            return Err(Error::Invalid("beam config"));
        }
        let mut allow = vec![config.allowed_tokens.is_none(); self.tokenizer.len()];
        if let Some(ids) = &config.allowed_tokens {
            for &id in ids {
                let bit = allow
                    .get_mut(id as usize)
                    .ok_or(Error::Invalid("beam token ID"))?;
                if *bit {
                    return Err(Error::Invalid("beam duplicate token"));
                }
                *bit = true;
            }
        }
        let row_bytes = mul(mul(self.model.kv_width()?, self.model.config().layers)?, 8)?;
        if mul(prompt.len(), row_bytes)? > config.max_live_cache_bytes {
            return Err(Error::Limit("beam cache"));
        }
        let session = self.start_tokens(prompt, budget)?;
        let initial = session.cache_bytes()?;
        if initial > config.max_live_cache_bytes {
            return Err(Error::Limit("beam cache"));
        }
        let mut active = vec![Active { session, logp: 0. }];
        let mut result = BeamResult {
            hypotheses: Vec::new(),
            candidate_scores: 0,
            native_forks: 0,
            native_decodes: 0,
            peak_logical_cache_bytes: initial,
            peak_shared_pages: 0,
        };
        while active.iter().any(|h| h.session.status() == Status::Running) {
            let mut candidates = Vec::<Candidate>::new();
            for (parent, h) in active.iter().enumerate() {
                let len = h.session.generated.len();
                if h.session.status() != Status::Running {
                    candidates.push(Candidate {
                        parent,
                        token: None,
                        byte_limit: false,
                        logp: h.logp,
                        score: score(h.logp, len, config.length_penalty),
                    });
                    continue;
                }
                let mut eligible = Vec::new();
                let mut max = f64::NEG_INFINITY;
                let mut excluded_by_bytes = false;
                for (i, (&logit, &allowed)) in h.session.logits.iter().zip(&allow).enumerate() {
                    result.candidate_scores = add(result.candidate_scores, 1)?;
                    if result.candidate_scores > config.max_candidate_scores {
                        return Err(Error::Limit("beam candidate scores"));
                    }
                    if !logit.is_finite() {
                        return Err(Error::Invalid("beam logits"));
                    }
                    if !allowed {
                        continue;
                    }
                    let id = i as TokenId;
                    let admitted = if self.is_stop(id) {
                        true
                    } else if let Piece::Bytes(bytes) = self.tokenizer.piece(id)? {
                        if bytes.is_empty() {
                            false
                        } else {
                            let fits =
                                add(h.session.bytes.len(), bytes.len())? <= budget.max_new_bytes;
                            excluded_by_bytes |= !fits;
                            fits
                        }
                    } else {
                        false
                    };
                    if admitted {
                        max = max.max(f64::from(logit));
                        eligible.push((id, f64::from(logit)));
                    }
                }
                if eligible.is_empty() {
                    if !excluded_by_bytes {
                        return Err(Error::Invalid("beam empty candidate set"));
                    }
                    candidates.push(Candidate {
                        parent,
                        token: None,
                        byte_limit: true,
                        logp: h.logp,
                        score: score(h.logp, len, config.length_penalty),
                    });
                    continue;
                }
                let normalizer = eligible
                    .iter()
                    .map(|(_, x)| (x - max).exp())
                    .sum::<f64>()
                    .ln();
                for (id, logit) in eligible {
                    let logp = h.logp + (logit - max - normalizer);
                    candidates.push(Candidate {
                        parent,
                        token: Some(id),
                        byte_limit: false,
                        logp,
                        score: score(logp, len + 1, config.length_penalty),
                    });
                }
            }
            candidates.sort_by(|a, b| {
                b.score.total_cmp(&a.score).then_with(|| {
                    active[a.parent]
                        .session
                        .generated
                        .iter()
                        .copied()
                        .chain(a.token)
                        .cmp(
                            active[b.parent]
                                .session
                                .generated
                                .iter()
                                .copied()
                                .chain(b.token),
                        )
                })
            });
            candidates.truncate(config.width);
            let old_bytes = active
                .iter()
                .try_fold(0usize, |n, h| add(n, h.session.cache_bytes()?))?;
            let prospective = candidates.iter().try_fold(old_bytes, |n, c| {
                let extra = if c.token.is_some_and(|id| !self.is_stop(id)) {
                    row_bytes
                } else {
                    0
                };
                add(add(n, active[c.parent].session.cache_bytes()?)?, extra)
            })?;
            if prospective > config.max_live_cache_bytes {
                return Err(Error::Limit("beam cache"));
            }
            result.peak_logical_cache_bytes = result.peak_logical_cache_bytes.max(prospective);
            let mut next = Vec::new();
            for c in candidates {
                let mut s = active[c.parent].session.fork_beam()?;
                result.native_forks = add(result.native_forks, 1)?;
                result.peak_shared_pages = result
                    .peak_shared_pages
                    .max(s.decoder.page_report()?.shared_pages);
                if c.byte_limit {
                    s.status = Status::ByteLimit;
                }
                if let Some(id) = c.token {
                    if s.commit_selected(id, s.sampler)? != Some(id) {
                        return Err(Error::Invalid("beam commit mismatch"));
                    }
                    if !self.is_stop(id) {
                        result.native_decodes = add(result.native_decodes, 1)?;
                    }
                }
                next.push(Active {
                    session: s,
                    logp: c.logp,
                });
            }
            active = next;
        }
        for h in active {
            result.hypotheses.push(BeamHypothesis {
                score: score(h.logp, h.session.generated.len(), config.length_penalty),
                logical_cache_bytes: h.session.cache_bytes()?,
                log_probability: h.logp,
                status: h.session.status,
                tokens: h.session.generated,
                bytes: h.session.bytes,
            });
        }
        Ok(result)
    }
}
