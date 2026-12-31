use crate::{add, Budget, Engine, Error, Result, Session, Status};
use aixr_tokenizer::TokenId;
/// Cooperative interleaving of independent native sessions, not fused
/// matrix batching. Per-sequence failures are returned independently.
pub struct Batch<'engine, 'data> {
    engine: &'engine Engine<'data>,
    sessions: Vec<Session<'engine, 'data>>,
    cache_bound: usize,
    dot_bound: usize,
}
impl<'engine, 'data> Batch<'engine, 'data> {
    pub fn new(engine: &'engine Engine<'data>) -> Self {
        Self {
            engine,
            sessions: Vec::new(),
            cache_bound: 0,
            dot_bound: 0,
        }
    }
    pub fn push(&mut self, s: Session<'engine, 'data>) -> Result<usize> {
        if !std::ptr::eq(self.engine, s.engine) {
            return Err(Error::Invalid("different engine"));
        }
        let (cache, dot) = self.admission(s.prompt.len(), s.budget)?;
        self.sessions
            .try_reserve(1)
            .map_err(|_| Error::Allocation)?;
        let id = self.sessions.len();
        self.sessions.push(s);
        self.cache_bound = cache;
        self.dot_bound = dot;
        Ok(id)
    }
    /// Admit and preflight before allocating a model session.
    pub fn start_tokens(&mut self, prompt: &[TokenId], budget: Budget) -> Result<usize> {
        self.engine.validate_prompt(prompt, budget)?;
        self.admission(prompt.len(), budget)?;
        self.push(self.engine.start_tokens(prompt, budget)?)
    }
    pub fn start_text(
        &mut self,
        text: &str,
        policy: aixr_tokenizer::EncodeSpecial,
        budget: Budget,
    ) -> Result<usize> {
        let ids = self.engine.tokenizer.encode(text, policy)?;
        self.start_tokens(&ids, budget)
    }
    fn admission(&self, prompt_len: usize, budget: Budget) -> Result<(usize, usize)> {
        if self.sessions.len() >= self.engine.limits.max_sequences {
            return Err(Error::Limit("batch sequences"));
        }
        let end = add(prompt_len, budget.max_new_tokens)?;
        let cache = add(self.cache_bound, self.engine.cache_bound(end)?)?;
        let dot = add(self.dot_bound, self.engine.dot_terms(end)?)?;
        if cache > self.engine.limits.max_batch_cache_bytes {
            return Err(Error::Limit("batch cache"));
        }
        if dot > self.engine.limits.max_batch_dot_terms {
            return Err(Error::Limit("batch dot terms"));
        }
        Ok((cache, dot))
    }
    pub fn session(&self, id: usize) -> Option<&Session<'engine, 'data>> {
        self.sessions.get(id)
    }
    pub fn cancel(&mut self, id: usize) -> Result<()> {
        self.sessions
            .get_mut(id)
            .ok_or(Error::Invalid("sequence ID"))?
            .cancel();
        Ok(())
    }
    pub fn all_stopped(&self) -> bool {
        self.sessions.iter().all(|s| s.status() != Status::Running)
    }
    pub fn cache_bound(&self) -> usize {
        self.cache_bound
    }
    pub fn dot_bound(&self) -> usize {
        self.dot_bound
    }
    /// One token per running sequence, in admission order. A runtime error
    /// cancels only that sequence and is returned in its corresponding slot.
    pub fn round(&mut self) -> Result<Vec<Result<Option<TokenId>>>> {
        let mut out = Vec::new();
        out.try_reserve_exact(self.sessions.len())
            .map_err(|_| Error::Allocation)?;
        for s in &mut self.sessions {
            let result = s.step();
            if result.is_err() {
                s.cancel();
            }
            out.push(result);
        }
        Ok(out)
    }
}
