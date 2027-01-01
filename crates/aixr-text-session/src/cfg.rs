//! Bounded incremental byte-level Earley recognition for recursive grammars.
//! No model output is committed until the native tokenizer piece is admitted.
use crate::{Error, Piece, Result, Session, Status};
use aixr_tokenizer::TokenId;
use std::collections::{BTreeMap, BTreeSet};
mod gbnf;
mod json;
pub use json::JsonGrammarSchema;

#[derive(Clone, Debug, PartialEq, Eq)]
pub enum CfgSymbol {
    Rule(usize),
    Bytes(Vec<u8>),
}
#[derive(Clone, Debug)]
pub struct CfgProduction {
    pub rule: usize,
    pub body: Vec<CfgSymbol>,
}
#[derive(Clone, Copy, Debug)]
pub struct CfgLimits {
    pub max_rules: usize,
    pub max_productions: usize,
    pub max_symbols: usize,
    pub max_input_bytes: usize,
    pub max_chart_items: usize,
    pub max_work: usize,
    pub max_candidate_work: usize,
}
impl Default for CfgLimits {
    fn default() -> Self {
        Self {
            max_rules: 1024,
            max_productions: 4096,
            max_symbols: 32768,
            max_input_bytes: 4096,
            max_chart_items: 131072,
            max_work: 8_000_000,
            max_candidate_work: 64_000_000,
        }
    }
}
/// Optional tokenizer-piece compatibility behavior. ExactPrefix is the
/// default byte-language recognizer; conservative negated UTF-8 prefix
/// handling matches the selected llama.cpp text grammar mask dialect.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum CfgMaskMode {
    #[default]
    ExactPrefix,
    LlamaConservativeNegation,
}
#[derive(Clone, Debug)]
pub struct CfgGrammar {
    negated_classes: BTreeMap<usize, Vec<(u32, u32)>>,
    productions: Vec<CfgProduction>,
    by_rule: Vec<Vec<usize>>,
    start_production: usize,
    limits: CfgLimits,
}
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
struct Item {
    production: usize,
    dot: usize,
    origin: usize,
}
#[derive(Clone, Debug)]
struct Chart {
    items: Vec<Item>,
    seen: BTreeSet<Item>,
}
impl Chart {
    fn new() -> Self {
        Self {
            items: Vec::new(),
            seen: BTreeSet::new(),
        }
    }
}
#[derive(Clone, Debug)]
pub struct CfgState<'g> {
    grammar: &'g CfgGrammar,
    charts: Vec<Chart>,
    total: usize,
    bytes: Vec<u8>,
    mask_mode: CfgMaskMode,
}
fn charge(work: &mut usize, count: usize, max: usize) -> Result<()> {
    *work = crate::add(*work, count)?;
    if *work > max {
        return Err(Error::Limit("cfg work"));
    }
    Ok(())
}
impl CfgGrammar {
    pub fn new(
        rules: usize,
        start: usize,
        mut productions: Vec<CfgProduction>,
        limits: CfgLimits,
    ) -> Result<Self> {
        if rules == 0
            || rules > limits.max_rules
            || start >= rules
            || productions.len() > limits.max_productions
            || limits.max_work == 0
            || limits.max_chart_items == 0
            || limits.max_candidate_work == 0
        {
            return Err(Error::Invalid("cfg geometry"));
        }
        let mut symbols = 0;
        for p in &productions {
            if p.rule >= rules {
                return Err(Error::Invalid("cfg left rule"));
            }
            for s in &p.body {
                symbols = crate::add(symbols, 1)?;
                match s {
                    CfgSymbol::Rule(i) if *i >= rules => {
                        return Err(Error::Invalid("cfg reference"))
                    }
                    CfgSymbol::Bytes(b) if b.is_empty() || b.len() > 256 => {
                        return Err(Error::Invalid("cfg byte class"))
                    }
                    CfgSymbol::Bytes(b) => symbols = crate::add(symbols, b.len())?,
                    _ => {}
                }
                if symbols > limits.max_symbols {
                    return Err(Error::Limit("cfg symbols"));
                }
            }
        }
        // Remove productions referring to nonproductive rules. A surviving
        // viable prefix is extendible in the grammar (not merely a dead cycle).
        let mut productive = vec![false; rules];
        let mut work = 0;
        loop {
            let mut changed = false;
            for p in &productions {
                charge(&mut work, p.body.len() + 1, limits.max_work)?;
                if !productive[p.rule]
                    && p.body.iter().all(|s| match s {
                        CfgSymbol::Rule(i) => productive[*i],
                        CfgSymbol::Bytes(_) => true,
                    })
                {
                    productive[p.rule] = true;
                    changed = true;
                }
            }
            if !changed {
                break;
            }
        }
        if !productive[start] {
            return Err(Error::Invalid("cfg empty language"));
        }
        productions.retain(|p| {
            p.body.iter().all(|s| match s {
                CfgSymbol::Rule(i) => productive[*i],
                CfgSymbol::Bytes(_) => true,
            })
        });
        let start_production = productions.len();
        productions.push(CfgProduction {
            rule: rules,
            body: vec![CfgSymbol::Rule(start)],
        });
        let mut by_rule = vec![Vec::new(); rules + 1];
        for (i, p) in productions.iter().enumerate() {
            by_rule[p.rule].push(i);
        }
        Ok(Self {
            negated_classes: BTreeMap::new(),
            productions,
            by_rule,
            start_production,
            limits,
        })
    }
    pub fn start(&self) -> Result<CfgState<'_>> {
        self.start_with_mask_mode(CfgMaskMode::ExactPrefix)
    }
    pub fn start_with_mask_mode(&self, mask_mode: CfgMaskMode) -> Result<CfgState<'_>> {
        let mut s = CfgState {
            grammar: self,
            charts: vec![Chart::new()],
            total: 0,
            bytes: Vec::new(),
            mask_mode,
        };
        let mut work = 0;
        s.insert(
            0,
            Item {
                production: self.start_production,
                dot: 0,
                origin: 0,
            },
            &mut work,
            self.limits.max_work,
        )?;
        s.close(0, &mut work, self.limits.max_work)?;
        Ok(s)
    }
    pub fn accepts(&self, bytes: &[u8]) -> Result<bool> {
        let mut s = self.start()?;
        let mut work = 0;
        Ok(s.advance(bytes, &mut work, self.limits.max_work)? && s.accepted())
    }
}
fn scalar_interval(prefix: &[u8]) -> Option<(u32, u32)> {
    let first = *prefix.first()?;
    let (width, mask) = match first {
        0xc2..=0xdf => (2, 0x1f),
        0xe0..=0xef => (3, 0xf),
        0xf0..=0xf4 => (4, 7),
        _ => return None,
    };
    if prefix.len() >= width {
        return None;
    }
    let mut n = u32::from(first & mask);
    for &b in &prefix[1..] {
        if b & 0xc0 != 0x80 {
            return None;
        }
        n = (n << 6) | u32::from(b & 0x3f);
    }
    let shift = 6 * (width - prefix.len());
    let low = n << shift;
    let high = low | ((1 << shift) - 1);
    Some((low, high))
}
impl CfgState<'_> {
    pub fn consumed_bytes(&self) -> usize {
        self.charts.len() - 1
    }
    pub fn accepted(&self) -> bool {
        self.charts.last().is_some_and(|c| {
            c.seen.contains(&Item {
                production: self.grammar.start_production,
                dot: 1,
                origin: 0,
            })
        })
    }
    fn insert(&mut self, pos: usize, item: Item, work: &mut usize, max: usize) -> Result<()> {
        charge(work, 1, max)?;
        if self.charts[pos].seen.contains(&item) {
            return Ok(());
        }
        if self.total >= self.grammar.limits.max_chart_items {
            return Err(Error::Limit("cfg chart items"));
        }
        self.charts[pos].seen.insert(item);
        self.charts[pos].items.push(item);
        self.total += 1;
        Ok(())
    }
    fn close(&mut self, pos: usize, work: &mut usize, max: usize) -> Result<()> {
        let mut cursor = 0;
        while cursor < self.charts[pos].items.len() {
            charge(work, 1, max)?;
            let item = self.charts[pos].items[cursor];
            cursor += 1;
            let p = &self.grammar.productions[item.production];
            match p.body.get(item.dot) {
                Some(CfgSymbol::Rule(rule)) => {
                    let rule = *rule;
                    for &production in &self.grammar.by_rule[rule] {
                        self.insert(
                            pos,
                            Item {
                                production,
                                dot: 0,
                                origin: pos,
                            },
                            work,
                            max,
                        )?;
                    }
                    // Nullable completions might already have been processed
                    // before this waiting item was discovered.
                    let count = self.charts[pos].items.len();
                    for i in 0..count {
                        charge(work, 1, max)?;
                        let completed = self.charts[pos].items[i];
                        let cp = &self.grammar.productions[completed.production];
                        if completed.origin == pos
                            && cp.rule == rule
                            && completed.dot == cp.body.len()
                        {
                            self.insert(
                                pos,
                                Item {
                                    dot: item.dot + 1,
                                    ..item
                                },
                                work,
                                max,
                            )?;
                        }
                    }
                }
                Some(CfgSymbol::Bytes(_)) => {}
                None => {
                    let rule = p.rule;
                    let count = self.charts[item.origin].items.len();
                    for i in 0..count {
                        charge(work, 1, max)?;
                        let parent = self.charts[item.origin].items[i];
                        let pp = &self.grammar.productions[parent.production];
                        if pp.body.get(parent.dot) == Some(&CfgSymbol::Rule(rule)) {
                            self.insert(
                                pos,
                                Item {
                                    dot: parent.dot + 1,
                                    ..parent
                                },
                                work,
                                max,
                            )?;
                        }
                    }
                }
            }
        }
        Ok(())
    }
    fn advance(&mut self, bytes: &[u8], work: &mut usize, max: usize) -> Result<bool> {
        if crate::add(self.consumed_bytes(), bytes.len())? > self.grammar.limits.max_input_bytes {
            return Err(Error::Limit("cfg input bytes"));
        }
        for b in bytes {
            let old = self.charts.len() - 1;
            self.charts.push(Chart::new());
            let pos = old + 1;
            for i in 0..self.charts[old].items.len() {
                charge(work, 1, max)?;
                let item = self.charts[old].items[i];
                if let Some(CfgSymbol::Bytes(class)) =
                    self.grammar.productions[item.production].body.get(item.dot)
                {
                    charge(work, class.len(), max)?;
                    if class.contains(b) {
                        self.insert(
                            pos,
                            Item {
                                dot: item.dot + 1,
                                ..item
                            },
                            work,
                            max,
                        )?;
                    }
                }
            }
            if self.charts[pos].items.is_empty() {
                return Ok(false);
            }
            self.close(pos, work, max)?;
            self.bytes.push(*b);
        }
        Ok(true)
    }
    // The upstream token mask rejects a negated class partial scalar when
    // its possible completion interval overlaps *any* excluded scalar.
    // Apply only at a piece boundary, not during the grammar's byte scan.
    // Keep all unaffected Earley paths (including positive alternatives).
    fn compatible_prefix(&mut self, work: &mut usize, max: usize) -> Result<bool> {
        if self.mask_mode == CfgMaskMode::ExactPrefix || self.grammar.negated_classes.is_empty() {
            return Ok(true);
        }
        let pos = self.bytes.len();
        let chart = &mut self.charts[pos];
        let mut retained = Vec::with_capacity(chart.items.len());
        for &item in &chart.items {
            charge(work, 1, max)?;
            let prod = &self.grammar.productions[item.production];
            let mut reject = false;
            if item.dot > 0 && item.dot < prod.body.len() {
                if let Some(exclusions) = self.grammar.negated_classes.get(&prod.rule) {
                    let partial = &self.bytes[item.origin..pos];
                    if let Some((lo, hi)) = scalar_interval(partial) {
                        for &(a, b) in exclusions {
                            charge(work, 1, max)?;
                            if lo <= b && a <= hi {
                                reject = true;
                                break;
                            }
                        }
                    }
                }
            }
            if !reject {
                retained.push(item);
            }
        }
        self.total -= chart.items.len() - retained.len();
        chart.seen = retained.iter().copied().collect();
        chart.items = retained;
        Ok(!chart.items.is_empty())
    }
    /// Transactional prefix advance; failure leaves the original state intact.
    pub fn try_piece(&self, bytes: &[u8]) -> Result<Option<Self>> {
        let mut work = self.total;
        self.candidate(bytes, &mut work, self.grammar.limits.max_work)
    }
    fn candidate(&self, bytes: &[u8], work: &mut usize, max: usize) -> Result<Option<Self>> {
        charge(work, self.total, max)?;
        let mut next = self.clone();
        if next.advance(bytes, work, max)? && next.compatible_prefix(work, max)? {
            Ok(Some(next))
        } else {
            Ok(None)
        }
    }
}
/// Native generation wrapper. Masking precedes RNG and all model changes.
pub struct CfgSession<'g, 'e, 'd> {
    state: CfgState<'g>,
    session: Session<'e, 'd>,
}
impl<'g, 'e, 'd> CfgSession<'g, 'e, 'd> {
    pub fn new(session: Session<'e, 'd>, grammar: &'g CfgGrammar) -> Result<Self> {
        Self::new_with_mask_mode(session, grammar, CfgMaskMode::ExactPrefix)
    }
    pub fn new_with_mask_mode(
        session: Session<'e, 'd>,
        grammar: &'g CfgGrammar,
        mask_mode: CfgMaskMode,
    ) -> Result<Self> {
        if !session.generated.is_empty() || session.status != Status::Running {
            return Err(Error::Invalid("cfg requires fresh session"));
        }
        Ok(Self {
            state: grammar.start_with_mask_mode(mask_mode)?,
            session,
        })
    }
    pub fn accepted(&self) -> bool {
        self.state.accepted()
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
    pub fn allowed_mask(&self) -> Result<Vec<bool>> {
        let tokenizer = &self.session.engine.tokenizer;
        let remaining = self
            .session
            .budget
            .max_new_bytes
            .checked_sub(self.session.bytes.len())
            .ok_or(Error::Overflow)?;
        let remaining =
            remaining.min(self.state.grammar.limits.max_input_bytes - self.state.consumed_bytes());
        let mut mask = Vec::new();
        let mut work = 0;
        for i in 0..tokenizer.len() {
            charge(&mut work, 1, self.state.grammar.limits.max_candidate_work)?;
            let id = i as TokenId;
            mask.push(if self.session.engine.is_stop(id) {
                self.accepted()
            } else {
                match tokenizer.piece(id)? {
                    Piece::Bytes(bytes) if !bytes.is_empty() && bytes.len() <= remaining => self
                        .state
                        .candidate(
                            bytes,
                            &mut work,
                            self.state.grammar.limits.max_candidate_work,
                        )?
                        .is_some(),
                    _ => false,
                }
            });
        }
        Ok(mask)
    }
    pub fn step(&mut self) -> Result<Option<TokenId>> {
        if self.status() != Status::Running {
            return Ok(None);
        }
        let mask = self.allowed_mask()?;
        let mut sampler = self.session.sampler;
        let id = sampler.select_with_history(
            &self.session.logits,
            &mask,
            &self.session.prompt,
            &self.session.generated,
        )?;
        let next = if self.session.engine.is_stop(id) {
            self.state.clone()
        } else {
            let Piece::Bytes(bytes) = self.session.engine.tokenizer.piece(id)? else {
                return Err(Error::Invalid("cfg control"));
            };
            self.state
                .try_piece(bytes)?
                .ok_or(Error::Invalid("cfg rejected token"))?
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
    pub fn cancel(&mut self) {
        self.session.cancel()
    }
}
