//! Bounded deterministic byte-grammar constraint, including UTF-8 split
//! across tokenizer pieces and terminal tokens. This is a regular language
//! (DFA), not a general context-free / recursive GBNF parser.
use crate::{Error, Piece, Result, Session, Status};
use aixr_tokenizer::TokenId;
use std::collections::{BTreeMap, VecDeque};

#[derive(Debug, Clone, Copy)]
pub struct GrammarLimits {
    pub max_states: usize,
    pub max_transitions: usize,
    pub max_literals: usize,
    pub max_literal_bytes: usize,
    /// Per-step byte traversal against the actual tokenizer vocabulary.
    pub max_candidate_byte_work: usize,
}
impl Default for GrammarLimits {
    fn default() -> Self {
        Self {
            max_states: 65_536,
            max_transitions: 262_144,
            max_literals: 16_384,
            max_literal_bytes: 4 * 1024 * 1024,
            max_candidate_byte_work: 16 * 1024 * 1024,
        }
    }
}
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Transition {
    pub from: usize,
    pub byte: u8,
    pub to: usize,
}
#[derive(Debug, Clone)]
pub struct ByteGrammar {
    rows: Vec<BTreeMap<u8, usize>>,
    accept: Vec<bool>,
    live: Vec<bool>,
    start: usize,
    limits: GrammarLimits,
}
impl ByteGrammar {
    pub fn new(
        states: usize,
        start: usize,
        accepting: &[usize],
        transitions: &[Transition],
        limits: GrammarLimits,
    ) -> Result<Self> {
        if states == 0
            || states > limits.max_states
            || transitions.len() > limits.max_transitions
            || start >= states
            || accepting.is_empty()
            || accepting.len() > states
            || limits.max_candidate_byte_work == 0
        {
            return Err(Error::Invalid("grammar geometry"));
        }
        let mut rows = Vec::new();
        rows.try_reserve_exact(states)
            .map_err(|_| Error::Allocation)?;
        rows.resize_with(states, BTreeMap::new);
        let mut reverse = vec![Vec::new(); states];
        let mut accept = vec![false; states];
        for &s in accepting {
            if s >= states || accept[s] {
                return Err(Error::Invalid("grammar accepting state"));
            }
            accept[s] = true;
        }
        for &Transition { from, byte, to } in transitions {
            if from >= states || to >= states || rows[from].insert(byte, to).is_some() {
                return Err(Error::Invalid("grammar transition"));
            }
            reverse[to].try_reserve(1).map_err(|_| Error::Allocation)?;
            reverse[to].push(from);
        }
        // Every admitted prefix must have at least one continuation into an
        // accepting state; syntactically legal dead cycles are not candidates.
        let mut live = accept.clone();
        let mut queue: VecDeque<_> = accepting.iter().copied().collect();
        while let Some(t) = queue.pop_front() {
            for &s in &reverse[t] {
                if !live[s] {
                    live[s] = true;
                    queue.push_back(s);
                }
            }
        }
        if !live[start] {
            return Err(Error::Invalid("grammar empty language"));
        }
        Ok(Self {
            rows,
            accept,
            live,
            start,
            limits,
        })
    }
    pub fn literals(words: &[&[u8]], limits: GrammarLimits) -> Result<Self> {
        if words.is_empty() || words.len() > limits.max_literals || limits.max_states == 0 {
            return Err(Error::Limit("grammar literals"));
        }
        let mut total = 0;
        let mut rows = vec![BTreeMap::<u8, usize>::new()];
        let mut accepting = std::collections::BTreeSet::new();
        let mut transitions = Vec::new();
        for &w in words {
            total = crate::add(total, w.len())?;
            if total > limits.max_literal_bytes {
                return Err(Error::Limit("grammar literal bytes"));
            }
            let mut s = 0;
            for &byte in w {
                if let Some(&next) = rows[s].get(&byte) {
                    s = next;
                } else {
                    if rows.len() >= limits.max_states
                        || transitions.len() >= limits.max_transitions
                    {
                        return Err(Error::Limit("grammar trie size"));
                    }
                    let next = rows.len();
                    rows[s].insert(byte, next);
                    rows.push(BTreeMap::new());
                    transitions.push(Transition {
                        from: s,
                        byte,
                        to: next,
                    });
                    s = next;
                }
            }
            accepting.insert(s);
        }
        Self::new(
            rows.len(),
            0,
            &accepting.into_iter().collect::<Vec<_>>(),
            &transitions,
            limits,
        )
    }
    pub fn state_count(&self) -> usize {
        self.rows.len()
    }
    pub fn start(&self) -> usize {
        self.start
    }
    pub fn is_accepting(&self, s: usize) -> bool {
        self.accept.get(s).copied().unwrap_or(false)
    }
    pub fn advance(&self, mut s: usize, bytes: &[u8]) -> Option<usize> {
        if !self.live.get(s).copied().unwrap_or(false) {
            return None;
        }
        for b in bytes {
            s = *self.rows[s].get(b)?;
            if !self.live[s] {
                return None;
            }
        }
        Some(s)
    }
    pub fn accepts(&self, bytes: &[u8]) -> bool {
        self.advance(self.start, bytes)
            .is_some_and(|s| self.is_accepting(s))
    }
}
/// Actual native model session using constraints BEFORE the ordinary
/// penalties/temperature/top-k/min-p/nucleus chain. The grammar is borrowed
/// immutably. This wrapper intentionally cannot produce the unconstrained
/// checkpoint format: normal history replay would choose different tokens.
/// Replay through the same wrapper explicitly with identical prompt/options
/// and grammar. No hidden model or sampler fallback.
pub struct ConstrainedSession<'g, 'e, 'd> {
    grammar: &'g ByteGrammar,
    session: Session<'e, 'd>,
    state: usize,
}
impl<'g, 'e, 'd> ConstrainedSession<'g, 'e, 'd> {
    pub fn new(session: Session<'e, 'd>, grammar: &'g ByteGrammar) -> Result<Self> {
        if !session.generated.is_empty() || session.status != Status::Running {
            return Err(Error::Invalid("grammar requires fresh native session"));
        }
        Ok(Self {
            state: grammar.start(),
            grammar,
            session,
        })
    }
    pub fn state(&self) -> usize {
        self.state
    }
    pub fn status(&self) -> Status {
        self.session.status()
    }
    pub fn generated(&self) -> &[TokenId] {
        self.session.generated()
    }
    pub fn generated_bytes(&self) -> &[u8] {
        self.session.generated_bytes()
    }
    pub fn logits(&self) -> &[f32] {
        self.session.logits()
    }
    pub fn rng_state(&self) -> u64 {
        self.session.rng_state()
    }
    pub fn accepted(&self) -> bool {
        self.grammar.is_accepting(self.state)
    }
    pub fn cache_bytes(&self) -> Result<usize> {
        self.session.cache_bytes()
    }
    pub fn cancel(&mut self) {
        self.session.cancel();
    }
    pub fn allowed_mask(&self) -> Result<Vec<bool>> {
        let tokenizer = &self.session.engine.tokenizer;
        let remain = self
            .session
            .budget
            .max_new_bytes
            .checked_sub(self.session.bytes.len())
            .ok_or(Error::Overflow)?;
        let mut allowed = Vec::new();
        allowed
            .try_reserve_exact(tokenizer.len())
            .map_err(|_| Error::Allocation)?;
        let mut work = 0usize;
        for i in 0..tokenizer.len() {
            let id = i as TokenId;
            let ok = if self.session.engine.is_stop(id) {
                self.accepted()
            } else {
                match tokenizer.piece(id)? {
                    Piece::Bytes(bytes) if !bytes.is_empty() && bytes.len() <= remain => {
                        work = crate::add(work, bytes.len())?;
                        if work > self.grammar.limits.max_candidate_byte_work {
                            return Err(Error::Limit("grammar vocabulary work"));
                        }
                        self.grammar.advance(self.state, bytes).is_some()
                    }
                    _ => false,
                }
            };
            allowed.push(ok);
        }
        Ok(allowed)
    }
    pub(crate) fn native_session(&self) -> &Session<'e, 'd> {
        &self.session
    }
    pub(crate) fn commit_external(&mut self, id: TokenId) -> Result<Option<TokenId>> {
        if self.status() != Status::Running {
            return Ok(None);
        }
        let allowed = self.allowed_mask()?;
        if !allowed.get(id as usize).copied().unwrap_or(false) {
            return Err(Error::Invalid("external grammar candidate"));
        }
        self.commit(id, self.session.sampler)
    }
    pub fn step(&mut self) -> Result<Option<TokenId>> {
        if self.status() != Status::Running {
            return Ok(None);
        }
        // Work and state validation precede any sampling or model writes.
        let allowed = self.allowed_mask()?;
        let mut sampler = self.session.sampler;
        let id = sampler.select_with_history(
            &self.session.logits,
            &allowed,
            &self.session.prompt,
            &self.session.generated,
        )?;
        self.commit(id, sampler)
    }
    fn commit(&mut self, id: TokenId, sampler: crate::Sampler) -> Result<Option<TokenId>> {
        let next = if self.session.engine.is_stop(id) {
            if !self.accepted() {
                return Err(Error::Invalid("grammar premature terminal"));
            }
            self.state
        } else {
            let Piece::Bytes(bytes) = self.session.engine.tokenizer.piece(id)? else {
                return Err(Error::Invalid("grammar unexpected control"));
            };
            self.grammar
                .advance(self.state, bytes)
                .ok_or(Error::Invalid("grammar rejected selected token"))?
        };
        let committed = self.session.commit_selected(id, sampler)?;
        if committed.is_some() {
            self.state = next;
        }
        Ok(committed)
    }
    pub fn run(&mut self) -> Result<Status> {
        while self.status() == Status::Running {
            self.step()?;
        }
        Ok(self.status())
    }
    /// Replay the exact native decisions from a fresh constrained session.
    /// Any changed grammar, prompt, model, or numerical policy that leads to
    /// a different token sequence is reported, not silently restored.
    pub fn replay(&mut self, expected: &[TokenId]) -> Result<()> {
        for &id in expected {
            if self.step()? != Some(id) {
                return Err(Error::HistoryMismatch);
            }
        }
        Ok(())
    }
}
