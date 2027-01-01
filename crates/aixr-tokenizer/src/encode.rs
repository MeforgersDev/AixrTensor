use crate::{checked_add, push, EncodeSpecial, Error, Result, TokenId, Tokenizer};
use std::{cmp::Reverse, collections::BinaryHeap};

#[derive(Clone, Copy)]
struct Node {
    id: TokenId,
    prev: Option<usize>,
    next: Option<usize>,
    live: bool,
    generation: usize,
}
#[derive(Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
struct Candidate {
    rank: usize,
    left: usize,
    right: usize,
    left_generation: usize,
    right_generation: usize,
    result: TokenId,
}
pub(crate) struct Work {
    pub(crate) used: usize,
    pub(crate) max: usize,
}
impl Work {
    pub(crate) fn charge(&mut self, n: usize) -> Result<()> {
        self.used = checked_add(self.used, n)?;
        if self.used > self.max {
            return Err(Error::Limit("encoding work"));
        }
        Ok(())
    }
}
impl Tokenizer {
    pub fn encode_bytes(&self, bytes: &[u8], policy: EncodeSpecial) -> Result<Vec<TokenId>> {
        if let Some(spm) = &self.spm {
            return spm.encode(self, bytes, policy, false);
        }
        if let Some(bpe) = &self.ranked_bpe {
            return bpe.encode(self, bytes, policy, false);
        }
        if bytes.len() > self.limits.max_input_bytes {
            return Err(Error::Limit("input bytes"));
        }
        let mut result = Vec::new();
        let mut work = Work {
            used: 0,
            max: self.limits.max_work,
        };
        if policy == EncodeSpecial::Literal || self.specials.len() == 1 {
            self.segment(bytes, &mut result, &mut work)?;
            return Ok(result);
        }
        let mut start = 0;
        let mut i = 0;
        while i < bytes.len() {
            if let Some((len, id)) = self.special_match(&bytes[i..], &mut work)? {
                if policy == EncodeSpecial::Reject {
                    return Err(Error::SpecialToken(id));
                }
                self.segment(&bytes[start..i], &mut result, &mut work)?;
                self.emit(&mut result, id)?;
                i += len;
                start = i;
            } else {
                i += 1;
            }
        }
        self.segment(&bytes[start..], &mut result, &mut work)?;
        Ok(result)
    }
    pub(crate) fn special_match(
        &self,
        bytes: &[u8],
        work: &mut Work,
    ) -> Result<Option<(usize, TokenId)>> {
        self.special_match_where(bytes, work, |_| true)
    }
    pub(crate) fn special_match_where(
        &self,
        bytes: &[u8],
        work: &mut Work,
        accepts: impl Fn(TokenId) -> bool,
    ) -> Result<Option<(usize, TokenId)>> {
        let mut node = 0;
        let mut found = None;
        for (i, &b) in bytes.iter().enumerate() {
            work.charge(1)?;
            let Some(&next) = self.specials[node].edges.get(&b) else {
                break;
            };
            node = next;
            if let Some(id) = self.specials[node].terminal.filter(|&id| accepts(id)) {
                found = Some((i + 1, id));
            }
            if self.specials[node].edges.is_empty() {
                break;
            }
        }
        Ok(found)
    }
    pub(crate) fn emit(&self, result: &mut Vec<TokenId>, id: TokenId) -> Result<()> {
        if result.len() >= self.limits.max_output_tokens {
            return Err(Error::Limit("output tokens"));
        }
        push(result, id)
    }
    pub(crate) fn segment(
        &self,
        bytes: &[u8],
        result: &mut Vec<TokenId>,
        work: &mut Work,
    ) -> Result<()> {
        if bytes.is_empty() {
            return Ok(());
        }
        if let Some(unigram) = &self.unigram {
            return unigram.segment(self, bytes, result, work);
        }
        work.charge(bytes.len())?;
        let mut nodes = Vec::new();
        nodes
            .try_reserve_exact(bytes.len())
            .map_err(|_| Error::Allocation)?;
        for (i, &byte) in bytes.iter().enumerate() {
            nodes.push(Node {
                id: self.bytes[byte as usize],
                prev: i.checked_sub(1),
                next: (i + 1 < bytes.len()).then_some(i + 1),
                live: true,
                generation: 0,
            });
        }
        let mut heap = BinaryHeap::new();
        for left in 0..nodes.len() {
            self.candidate(&nodes, left, &mut heap, work)?;
        }
        while let Some(Reverse(c)) = heap.pop() {
            work.charge(1)?;
            let l = nodes[c.left];
            let r = nodes[c.right];
            if !l.live
                || !r.live
                || l.next != Some(c.right)
                || l.generation != c.left_generation
                || r.generation != c.right_generation
            {
                continue;
            }
            nodes[c.left].id = c.result;
            nodes[c.left].generation = checked_add(l.generation, 1)?;
            nodes[c.left].next = r.next;
            nodes[c.right].live = false;
            if let Some(next) = r.next {
                nodes[next].prev = Some(c.left);
            }
            if let Some(prev) = l.prev {
                self.candidate(&nodes, prev, &mut heap, work)?;
            }
            self.candidate(&nodes, c.left, &mut heap, work)?;
        }
        // Leftmost survives all merges.
        let mut i = Some(0);
        while let Some(index) = i {
            self.emit(result, nodes[index].id)?;
            i = nodes[index].next;
        }
        Ok(())
    }
    fn candidate(
        &self,
        nodes: &[Node],
        left: usize,
        heap: &mut BinaryHeap<Reverse<Candidate>>,
        work: &mut Work,
    ) -> Result<()> {
        work.charge(1)?;
        let l = nodes[left];
        let Some(right) = l.next else {
            return Ok(());
        };
        let r = nodes[right];
        if let Some(&(rank, result)) = self.ranks.get(&(l.id, r.id)) {
            work.charge(1)?;
            heap.try_reserve(1).map_err(|_| Error::Allocation)?;
            heap.push(Reverse(Candidate {
                rank,
                left,
                right,
                left_generation: l.generation,
                right_generation: r.generation,
                result,
            }));
        }
        Ok(())
    }
}
