//! Scheduler-owned prefix entries, populated exclusively by committed native
//! execution, not caller-provided logits or KV. A full token vector is the
//! model-scoped identity; collisions cannot cause false hits.
use crate::{add, mul, Result};
use aixr_compact_decoder::Session;
use aixr_tokenizer::TokenId;
use std::collections::VecDeque;

#[derive(Debug, Clone, Copy)]
pub struct ContinuousPrefixConfig {
    pub max_entries: usize,
    /// Charge page capacities, token history and logits. Shared backing
    /// counts separately per reference, conservatively.
    pub max_bytes: usize,
    pub low_watermark_bytes: usize,
}
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct ContinuousPrefixStats {
    pub entries: usize,
    pub charged_bytes: usize,
    pub hits: usize,
    pub reused_tokens: usize,
    pub inserted: usize,
    pub partial_inserted: usize,
    pub evicted: usize,
    pub evicted_bytes: usize,
}
pub(crate) struct PrefixEntry<'e> {
    pub tokens: Vec<TokenId>,
    pub session: Session<'e, 'e>,
    pub logits: Vec<f32>,
    pub charge: usize,
}
pub(crate) struct PrefixCache<'e> {
    entries: VecDeque<PrefixEntry<'e>>,
    config: ContinuousPrefixConfig,
    stats: ContinuousPrefixStats,
}
impl<'e> PrefixCache<'e> {
    pub fn new(config: ContinuousPrefixConfig) -> Self {
        Self {
            entries: VecDeque::new(),
            config,
            stats: Default::default(),
        }
    }
    pub fn stats(&self) -> ContinuousPrefixStats {
        self.stats
    }
    pub fn lookup(
        &mut self,
        tokens: &[TokenId],
        max_charge: usize,
    ) -> Result<Option<PrefixEntry<'e>>> {
        let Some(i) = self
            .entries
            .iter()
            .enumerate()
            .filter(|(_, e)| {
                tokens.starts_with(&e.tokens)
                    && e.session
                        .page_report()
                        .is_ok_and(|p| p.backing_bytes <= max_charge)
            })
            .max_by_key(|(_, e)| e.tokens.len())
            .map(|(i, _)| i)
        else {
            return Ok(None);
        };
        let current = &self.entries[i];
        let out = PrefixEntry {
            tokens: current.tokens.clone(),
            session: current.session.fork()?,
            logits: current.logits.clone(),
            charge: current.charge,
        };
        let current = self.entries.remove(i).unwrap();
        self.entries.push_back(current);
        self.stats.hits = add(self.stats.hits, 1)?;
        self.stats.reused_tokens = add(self.stats.reused_tokens, out.tokens.len())?;
        Ok(Some(out))
    }
    pub fn insert(
        &mut self,
        tokens: &[TokenId],
        session: &Session<'e, 'e>,
        logits: &[f32],
        room: usize,
    ) -> Result<bool> {
        if tokens.is_empty() || session.position() != tokens.len() || logits.is_empty() {
            return Err(crate::Error::Invalid("prefix identity"));
        }
        if let Some(i) = self.entries.iter().position(|e| e.tokens == tokens) {
            let e = self.entries.remove(i).unwrap();
            self.entries.push_back(e);
            return Ok(false);
        }
        let report = session.page_report()?;
        let entry = PrefixEntry {
            tokens: tokens.to_vec(),
            session: session.fork()?,
            logits: logits.to_vec(),
            charge: add(
                report.backing_bytes,
                add(
                    mul(tokens.len(), size_of::<TokenId>())?,
                    mul(logits.len(), 4)?,
                )?,
            )?,
        };
        let cap = self.config.max_bytes.min(room);
        if entry.charge > cap {
            return Ok(false);
        }
        if add(self.stats.charged_bytes, entry.charge)? > cap {
            // Drain towards the low watermark, bounded by room left for the
            // incoming prefix; avoids repeated one-at-a-time pressure churn.
            self.trim_to(self.config.low_watermark_bytes.min(cap - entry.charge))?;
        }
        while self.entries.len() >= self.config.max_entries {
            self.evict_one()?;
        }
        self.stats.charged_bytes = add(self.stats.charged_bytes, entry.charge)?;
        self.stats.inserted = add(self.stats.inserted, 1)?;
        if !tokens.len().is_multiple_of(report.page_tokens) {
            self.stats.partial_inserted = add(self.stats.partial_inserted, 1)?;
        }
        self.entries.push_back(entry);
        self.stats.entries = self.entries.len();
        Ok(true)
    }
    fn evict_one(&mut self) -> Result<()> {
        if let Some(e) = self.entries.pop_front() {
            self.stats.charged_bytes -= e.charge;
            self.stats.evicted = add(self.stats.evicted, 1)?;
            self.stats.evicted_bytes = add(self.stats.evicted_bytes, e.charge)?;
            self.stats.entries = self.entries.len();
        }
        Ok(())
    }
    pub fn trim_to(&mut self, cap: usize) -> Result<()> {
        while self.stats.charged_bytes > cap {
            self.evict_one()?;
        }
        Ok(())
    }
}
