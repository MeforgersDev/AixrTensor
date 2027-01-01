//! Exact rejection-sampling policy with explicit target and draft
//! distributions. A native session adapter evaluates target logits after
//! each committed token; it is correctness-oriented, not a throughput
//! claim (no parallel target verification or speculative KV pages here).
use crate::{ByteGrammar, ConstrainedSession, Error, Piece, Result, Sampler, Session, Status};
use aixr_tokenizer::TokenId;
use std::collections::BTreeMap;

#[derive(Debug, Clone)]
pub struct Distribution {
    vocab: usize,
    mass: BTreeMap<TokenId, f64>,
}
impl Distribution {
    /// Validate a sparse normalized distribution, including uniqueness,
    /// vocabulary bounds, finite probabilities and sum tolerance; only
    /// then renormalize by the actual represented sum.
    pub fn new(vocab: usize, entries: &[(TokenId, f64)], max_entries: usize) -> Result<Self> {
        if vocab == 0
            || vocab > TokenId::MAX as usize
            || entries.is_empty()
            || entries.len() > max_entries
            || entries.len() > vocab
        {
            return Err(Error::Invalid("distribution shape"));
        }
        let mut mass = BTreeMap::new();
        let mut sum = 0.;
        for &(id, p) in entries {
            if id as usize >= vocab
                || !p.is_finite()
                || !(0. ..=1.).contains(&p)
                || mass.insert(id, p).is_some()
            {
                return Err(Error::Invalid("distribution probability"));
            }
            sum += p;
        }
        if !sum.is_finite() || sum <= 0. || (sum - 1.).abs() > 1e-9 {
            return Err(Error::Invalid("distribution normalization"));
        }
        for p in mass.values_mut() {
            *p /= sum;
        }
        Ok(Self { vocab, mass })
    }
    pub fn vocab(&self) -> usize {
        self.vocab
    }
    pub fn probability(&self, id: TokenId) -> f64 {
        self.mass.get(&id).copied().unwrap_or(0.)
    }
    pub fn entries(&self) -> impl Iterator<Item = (TokenId, f64)> + Clone + '_ {
        self.mass.iter().map(|(&id, &p)| (id, p))
    }
    pub fn from_sampler(
        sampler: &Sampler,
        logits: &[f32],
        allowed: &[bool],
        prompt: &[TokenId],
        generated: &[TokenId],
        bound: usize,
    ) -> Result<Self> {
        if logits.len() > bound {
            return Err(Error::Limit("speculative vocabulary"));
        }
        Self::new(
            logits.len(),
            &sampler.distribution(logits, allowed, prompt, generated)?,
            bound,
        )
    }
    pub fn acceptance_probability(&self, draft: &Self, token: TokenId) -> Result<f64> {
        if self.vocab != draft.vocab || token as usize >= self.vocab {
            return Err(Error::Invalid("distribution vocabulary mismatch"));
        }
        let q = draft.probability(token);
        if q <= 0. {
            return Err(Error::Invalid("proposed token outside draft support"));
        }
        Ok((self.probability(token) / q).min(1.))
    }
    /// The positive part of p-q, in deterministic ID order. Sum is the
    /// total-variation distance; outside draft support retains all of p.
    pub fn residual(&self, draft: &Self) -> Result<Vec<(TokenId, f64)>> {
        if self.vocab != draft.vocab {
            return Err(Error::Invalid("distribution vocabulary mismatch"));
        }
        let mut residual = Vec::new();
        residual
            .try_reserve_exact(self.mass.len())
            .map_err(|_| Error::Allocation)?;
        let mut sum = 0.;
        for (id, p) in self.entries() {
            let r = p - draft.probability(id);
            if r > 0. {
                sum += r;
                residual.push((id, r));
            }
        }
        if sum > 0. {
            for (_, r) in &mut residual {
                *r /= sum;
            }
        }
        Ok(residual)
    }
}
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Outcome {
    Accept(TokenId),
    Replace(TokenId),
}
impl Outcome {
    pub fn token(self) -> TokenId {
        match self {
            Self::Accept(t) | Self::Replace(t) => t,
        }
    }
}
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct RejectionSampler {
    state: u64,
}
impl RejectionSampler {
    pub fn new(seed: u64) -> Self {
        Self { state: seed }
    }
    pub fn state(self) -> u64 {
        self.state
    }
    fn uniform(&mut self) -> f64 {
        self.state = self.state.wrapping_add(0x9e3779b97f4a7c15);
        let mut z = self.state;
        z = (z ^ (z >> 30)).wrapping_mul(0xbf58476d1ce4e5b9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94d049bb133111eb);
        z ^= z >> 31;
        (z >> 11) as f64 * (1. / 9007199254740992.)
    }
    fn draw(&mut self, entries: impl Iterator<Item = (TokenId, f64)> + Clone) -> Result<TokenId> {
        let total = entries.clone().map(|(_, p)| p).sum::<f64>();
        if !total.is_finite() || total <= 0. {
            return Err(Error::Invalid("empty distribution draw"));
        }
        let u = self.uniform() * total;
        let mut mass = 0.;
        let mut last = None;
        for (id, p) in entries {
            if p > 0. {
                last = Some(id);
                mass += p;
                if u < mass {
                    return Ok(id);
                }
            }
        }
        last.ok_or(Error::Invalid("distribution mass"))
    }
    pub fn sample(&mut self, target: &Distribution) -> Result<TokenId> {
        self.draw(target.entries())
    }
    /// Exact acceptance/residual in the represented f64 distribution. A
    /// token with q==0 is invalid instead of inventing a fallback draw.
    /// Malformed input cannot advance the RNG state.
    pub fn verify(
        &mut self,
        draft: &Distribution,
        target: &Distribution,
        proposed: TokenId,
    ) -> Result<Outcome> {
        let p = target.acceptance_probability(draft, proposed)?;
        let mut next = *self;
        let result = if p == 1. || next.uniform() < p {
            Outcome::Accept(proposed)
        } else {
            let residual = target.residual(draft)?;
            // If p/q<1 and the draft proposal was rejected, a normalized
            // pair must have positive residual. Numerical pathological
            // inputs yield an explicit error, never biased fallback.
            Outcome::Replace(next.draw(residual.iter().copied())?)
        };
        *self = next;
        Ok(result)
    }
}
#[derive(Debug, Clone)]
pub struct Proposal {
    pub token: TokenId,
    pub distribution: Distribution,
}
#[derive(Debug, Clone, Copy)]
pub struct SpeculativeLimits {
    pub max_vocabulary: usize,
    pub max_proposals: usize,
    pub max_probability_entries: usize,
}
impl Default for SpeculativeLimits {
    fn default() -> Self {
        Self {
            max_vocabulary: 1_000_000,
            max_proposals: 64,
            max_probability_entries: 4_000_000,
        }
    }
}
#[derive(Debug, PartialEq, Eq)]
pub struct Verification {
    pub accepted_proposals: usize,
    pub committed: Vec<TokenId>,
    pub rejected_at: Option<usize>,
    pub bonus: bool,
    pub status: Status,
}
enum Native<'g, 'e, 'd> {
    Ordinary(Session<'e, 'd>),
    Grammar(ConstrainedSession<'g, 'e, 'd>),
}
/// Correctness-first native sequential target verification; a caller's
/// draft model is responsible for actually sampling from each reported q.
/// Target probabilities always come from the native model and configured
/// filters, never caller logits. Optional grammar mask applies before chain.
pub struct SpeculativeSession<'g, 'e, 'd> {
    native: Native<'g, 'e, 'd>,
    rng: RejectionSampler,
    limits: SpeculativeLimits,
}
impl<'g, 'e, 'd> SpeculativeSession<'g, 'e, 'd> {
    pub fn new(
        session: Session<'e, 'd>,
        grammar: Option<&'g ByteGrammar>,
        seed: u64,
        limits: SpeculativeLimits,
    ) -> Result<Self> {
        if session.status() != Status::Running
            || !session.generated().is_empty()
            || session.logits().len() > limits.max_vocabulary
            || limits.max_proposals == 0
            || limits.max_probability_entries == 0
        {
            return Err(Error::Invalid("speculative session limits or state"));
        }
        let native = if let Some(g) = grammar {
            Native::Grammar(ConstrainedSession::new(session, g)?)
        } else {
            Native::Ordinary(session)
        };
        Ok(Self {
            native,
            rng: RejectionSampler::new(seed),
            limits,
        })
    }
    fn session(&self) -> &Session<'e, 'd> {
        match &self.native {
            Native::Ordinary(s) => s,
            Native::Grammar(g) => g.native_session(),
        }
    }
    pub fn status(&self) -> Status {
        self.session().status()
    }
    pub fn generated(&self) -> &[TokenId] {
        self.session().generated()
    }
    pub fn generated_bytes(&self) -> &[u8] {
        self.session().generated_bytes()
    }
    pub fn rng_state(&self) -> u64 {
        self.rng.state()
    }
    pub fn grammar_accepting(&self) -> Option<bool> {
        match &self.native {
            Native::Ordinary(_) => None,
            Native::Grammar(s) => Some(s.accepted()),
        }
    }
    pub fn distribution(&self) -> Result<Distribution> {
        let session = self.session();
        let allowed = match &self.native {
            Native::Grammar(s) => s.allowed_mask()?,
            Native::Ordinary(s) => (0..s.logits.len())
                .map(|i| {
                    s.engine.is_stop(i as TokenId)
                        || matches!(s.engine.tokenizer.piece(i as TokenId), Ok(Piece::Bytes(_)))
                })
                .collect(),
        };
        Distribution::from_sampler(
            &session.sampler,
            &session.logits,
            &allowed,
            &session.prompt,
            &session.generated,
            self.limits.max_vocabulary,
        )
    }
    fn commit(&mut self, id: TokenId) -> Result<Option<TokenId>> {
        match &mut self.native {
            Native::Ordinary(s) => s.commit_selected(id, s.sampler),
            Native::Grammar(g) => g.commit_external(id),
        }
    }
    pub fn verify_one(&mut self, proposal: &Proposal) -> Result<Option<Outcome>> {
        if proposal.distribution.mass.len() > self.limits.max_probability_entries {
            return Err(Error::Limit("speculative proposal entries"));
        }
        if self.status() != Status::Running {
            return Ok(None);
        }
        let target = self.distribution()?;
        let mut next = self.rng;
        let outcome = next.verify(&proposal.distribution, &target, proposal.token)?;
        if self.commit(outcome.token())? == Some(outcome.token()) {
            self.rng = next;
            Ok(Some(outcome))
        } else {
            Ok(None)
        }
    }
    pub fn bonus(&mut self) -> Result<Option<TokenId>> {
        if self.status() != Status::Running {
            return Ok(None);
        }
        let target = self.distribution()?;
        let mut next = self.rng;
        let token = next.sample(&target)?;
        if self.commit(token)? == Some(token) {
            self.rng = next;
            Ok(Some(token))
        } else {
            Ok(None)
        }
    }
    /// Metadata is validated for the entire proposal set before target work.
    /// Verification stops at the first rejection or EOS/budget. All-accepted
    /// prefixes can receive one bonus target token. A late native execution
    /// error leaves any previously committed prefix intact and observable.
    pub fn verify_block(
        &mut self,
        proposals: &[Proposal],
        with_bonus: bool,
    ) -> Result<Verification> {
        if proposals.len() > self.limits.max_proposals {
            return Err(Error::Limit("speculative proposal count"));
        }
        let mut n = 0usize;
        for p in proposals {
            if p.distribution.vocab() != self.session().logits.len()
                || p.distribution.probability(p.token) <= 0.
            {
                return Err(Error::Invalid("invalid proposal"));
            }
            n = crate::add(n, p.distribution.mass.len())?;
            if n > self.limits.max_probability_entries {
                return Err(Error::Limit("speculative proposal entries"));
            }
        }
        let mut r = Verification {
            accepted_proposals: 0,
            committed: Vec::new(),
            rejected_at: None,
            bonus: false,
            status: self.status(),
        };
        r.committed
            .try_reserve_exact(crate::add(proposals.len(), usize::from(with_bonus))?)
            .map_err(|_| Error::Allocation)?;
        for (idx, p) in proposals.iter().enumerate() {
            match self.verify_one(p)? {
                Some(Outcome::Accept(id)) => {
                    r.committed.push(id);
                    r.accepted_proposals += 1;
                }
                Some(Outcome::Replace(id)) => {
                    r.committed.push(id);
                    r.rejected_at = Some(idx);
                    break;
                }
                None => break,
            }
        }
        if r.accepted_proposals == proposals.len() && with_bonus {
            if let Some(id) = self.bonus()? {
                r.committed.push(id);
                r.bonus = true;
            }
        }
        r.status = self.status();
        Ok(r)
    }
}
