//! Model- and session-policy-keyed multi-sequence prefix reuse. Unique
//! backing pages, not per-session logical bytes, determine shared retention.
use super::{Model, Session, SessionConfig};
use crate::{add, mul, Error, Result};
use std::collections::BTreeMap;
#[derive(Debug, Clone, Copy)]
pub struct PrefixLimits {
    pub max_entries: usize,
    pub max_backing_bytes: usize,
    pub max_token_metadata: usize,
}
impl Default for PrefixLimits {
    fn default() -> Self {
        Self {
            max_entries: 64,
            max_backing_bytes: 128 * 1024 * 1024,
            max_token_metadata: 65536,
        }
    }
}
#[derive(Debug, Default, Clone, Copy, PartialEq, Eq)]
pub struct PrefixReport {
    pub entries: usize,
    pub distinct_pages: usize,
    pub backing_bytes: usize,
    pub token_metadata: usize,
    pub hits: usize,
    pub misses: usize,
    pub evictions: usize,
    pub reused_tokens: usize,
}
struct Entry<'m, 'd> {
    session: Session<'m, 'd>,
    access: u64,
}
pub struct PrefixStore<'m, 'd> {
    model: &'m Model<'d>,
    limits: PrefixLimits,
    entries: Vec<Entry<'m, 'd>>,
    clock: u64,
    stats: PrefixReport,
}
pub struct PrefixResult<'m, 'd> {
    pub session: Session<'m, 'd>,
    pub reused_tokens: usize,
    /// Always includes the final request token's logits, even when the
    /// whole token prefix exists. Index 0 corresponds to reused_tokens.
    pub suffix_logits: Vec<Vec<f32>>,
}
fn usage<'a, 'm: 'a, 'd: 'm>(
    entries: impl Iterator<Item = &'a Session<'m, 'd>>,
) -> Result<PrefixReport> {
    let mut pages = BTreeMap::new();
    let mut report = PrefixReport::default();
    for session in entries {
        report.entries = add(report.entries, 1)?;
        report.token_metadata = add(report.token_metadata, session.history.len())?;
        for c in &session.cache {
            c.charge_pages(&mut pages)?;
        }
    }
    report.distinct_pages = pages.len();
    report.backing_bytes = pages.into_values().try_fold(0, add)?;
    // Check history byte arithmetic even though the public metadata budget
    // is measured in token entries rather than platform-specific usize bytes.
    mul(report.token_metadata, std::mem::size_of::<usize>())?;
    Ok(report)
}
impl<'m, 'd: 'm> PrefixStore<'m, 'd> {
    pub fn new(model: &'m Model<'d>, limits: PrefixLimits) -> Result<Self> {
        if limits.max_entries == 0
            || limits.max_entries > 65536
            || limits.max_backing_bytes == 0
            || limits.max_token_metadata == 0
        {
            return Err(Error::Limit("prefix limits"));
        }
        Ok(Self {
            model,
            limits,
            entries: Vec::new(),
            clock: 0,
            stats: Default::default(),
        })
    }
    fn fits(&self, r: PrefixReport) -> bool {
        r.entries <= self.limits.max_entries
            && r.backing_bytes <= self.limits.max_backing_bytes
            && r.token_metadata <= self.limits.max_token_metadata
    }
    pub fn report(&self) -> Result<PrefixReport> {
        let mut current = usage(self.entries.iter().map(|e| &e.session))?;
        current.hits = self.stats.hits;
        current.misses = self.stats.misses;
        current.evictions = self.stats.evictions;
        current.reused_tokens = self.stats.reused_tokens;
        Ok(current)
    }
    fn tick(&mut self) -> Result<u64> {
        self.clock = self.clock.checked_add(1).ok_or(Error::Overflow)?;
        Ok(self.clock)
    }
    /// Remember the *actual* session history. No caller-provided labels
    /// can associate unrelated token bytes with retained K/V state.
    pub fn remember(&mut self, session: &Session<'m, 'd>) -> Result<()> {
        if !std::ptr::eq(self.model, session.model) || session.history.is_empty() {
            return Err(Error::Metadata("foreign/empty prefix"));
        }
        let candidate = session.fork()?;
        if !self.fits(usage(std::iter::once(&candidate))?) {
            return Err(Error::Limit("prefix single entry"));
        }
        self.entries.try_reserve(1).map_err(|_| Error::Allocation)?;
        let stamp = self.tick()?;
        let duplicate = self.entries.iter().position(|e| {
            e.session.config == candidate.config && e.session.history == candidate.history
        });
        // Replacing an equivalent logical prefix can replace its *physical*
        // shared pages with independent backing. Apply the identical pressure
        // proof, excluding the old entry, instead of bypassing the cap.
        let mut victim_order: Vec<_> = (0..self.entries.len())
            .filter(|i| Some(*i) != duplicate)
            .collect();
        victim_order.sort_by_key(|&i| self.entries[i].access);
        let mut discarded = vec![false; self.entries.len()];
        if let Some(idx) = duplicate {
            discarded[idx] = true;
        }
        let mut evictions = 0;
        loop {
            let r = usage(
                self.entries
                    .iter()
                    .enumerate()
                    .filter(|(i, _)| !discarded[*i])
                    .map(|(_, e)| &e.session)
                    .chain(std::iter::once(&candidate)),
            )?;
            if self.fits(r) {
                break;
            }
            let next = *victim_order
                .get(evictions)
                .ok_or(Error::Limit("prefix eviction"))?;
            discarded[next] = true;
            evictions += 1;
        }
        let new_eviction_count = add(self.stats.evictions, evictions)?;
        let mut i = 0usize;
        self.entries.retain(|_| {
            let keep = !discarded[i];
            i += 1;
            keep
        });
        self.entries.push(Entry {
            session: candidate,
            access: stamp,
        });
        self.stats.evictions = new_eviction_count;
        Ok(())
    }
    pub fn prefill(
        &mut self,
        config: SessionConfig,
        tokens: &[usize],
    ) -> Result<PrefixResult<'m, 'd>> {
        self.prefill_with_cancel(config, tokens, || false)
    }
    pub fn prefill_with_cancel<F: FnMut() -> bool>(
        &mut self,
        config: SessionConfig,
        tokens: &[usize],
        mut cancel: F,
    ) -> Result<PrefixResult<'m, 'd>> {
        if tokens.is_empty() || tokens.len() > config.context {
            return Err(Error::Metadata("prefix token count"));
        }
        if cancel() {
            return Err(Error::Cancelled);
        }
        let mut best = None;
        let mut longest = 0;
        for (i, e) in self.entries.iter().enumerate() {
            if e.session.config != config {
                continue;
            }
            let n = tokens
                .iter()
                .zip(&e.session.history)
                .take(tokens.len() - 1)
                .take_while(|(a, b)| a == b)
                .count();
            if n > longest {
                best = Some(i);
                longest = n;
            }
        }
        let mut session = if let Some(idx) = best {
            self.entries[idx].session.fork()?
        } else {
            self.model.session_with(config)?
        };
        session.rewind(longest)?;
        let suffix_logits = session.append_with_cancel(&tokens[longest..], cancel)?;
        if let Some(idx) = best {
            let hits = add(self.stats.hits, 1)?;
            let reused_tokens = add(self.stats.reused_tokens, longest)?;
            self.entries[idx].access = self.tick()?;
            self.stats.hits = hits;
            self.stats.reused_tokens = reused_tokens;
        } else {
            self.stats.misses = add(self.stats.misses, 1)?;
        }
        Ok(PrefixResult {
            session,
            reused_tokens: longest,
            suffix_logits,
        })
    }
}
