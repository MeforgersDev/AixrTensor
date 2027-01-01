//! Native weighted byte Unigram Viterbi, with mandatory byte fallback.
//! Explicit scores are log weights; no undocumented normalization.
use crate::{checked_add, encode::Work, Error, Limits, Piece, Result, TokenId, Tokenizer};
use std::collections::BTreeMap;
#[derive(Debug, Default)]
struct Node {
    next: BTreeMap<u8, usize>,
    terminal: Option<(TokenId, f64)>,
}
#[derive(Debug)]
pub(crate) struct Unigram {
    nodes: Vec<Node>,
}
impl Tokenizer {
    /// Build a lossless byte-level weighted Unigram model. Every byte must
    /// be available as a fallback piece. Specials have no scores; every
    /// ordinary piece has one finite score. Encoding uses the ordinary
    /// special-token policy and raw decode path.
    pub fn new_unigram(
        pieces: Vec<Piece>,
        scores: Vec<Option<f64>>,
        limits: Limits,
    ) -> Result<Self> {
        if pieces.len() != scores.len() {
            return Err(Error::Invalid("unigram score count"));
        }
        let mut tokenizer = Self::new_ranked(pieces, &[], limits, false)?;
        let mut nodes = vec![Node::default()];
        for (i, (piece, score)) in tokenizer.pieces.iter().zip(scores).enumerate() {
            match (piece, score) {
                (Piece::Bytes(bytes), Some(score)) if score.is_finite() => {
                    let mut at = 0;
                    for b in bytes {
                        let next = if let Some(&next) = nodes[at].next.get(b) {
                            next
                        } else {
                            let n = nodes.len();
                            nodes.push(Node::default());
                            nodes[at].next.insert(*b, n);
                            n
                        };
                        at = next;
                    }
                    nodes[at].terminal = Some((i as TokenId, score));
                }
                (Piece::Special(_), None) => {}
                _ => return Err(Error::Invalid("unigram piece score")),
            }
        }
        tokenizer.unigram = Some(Unigram { nodes });
        Ok(tokenizer)
    }
}
impl Unigram {
    pub(crate) fn segment(
        &self,
        tokenizer: &Tokenizer,
        bytes: &[u8],
        out: &mut Vec<TokenId>,
        work: &mut Work,
    ) -> Result<()> {
        // Dynamic programming from right to left. Ties choose lowest first
        // token ID, giving deterministic lexicographic path tie breaking.
        let n = bytes.len();
        work.charge(n)?;
        let count = checked_add(n, 1)?;
        let mut dp = Vec::new();
        dp.try_reserve_exact(count).map_err(|_| Error::Allocation)?;
        dp.resize(count, None::<(f64, TokenId, usize)>);
        dp[n] = Some((0., 0, n));
        for i in (0..n).rev() {
            let mut node = 0usize;
            for (j, b) in bytes
                .iter()
                .enumerate()
                .skip(i)
                .take(tokenizer.limits.max_piece_bytes)
            {
                work.charge(1)?;
                let Some(&next) = self.nodes[node].next.get(b) else {
                    break;
                };
                node = next;
                if let (Some((id, score)), Some((tail, _, _))) =
                    (self.nodes[node].terminal, dp[j + 1])
                {
                    let sum = score + tail;
                    if !sum.is_finite() {
                        return Err(Error::Overflow);
                    }
                    if dp[i].is_none_or(|(best, old, _)| sum > best || (sum == best && id < old)) {
                        dp[i] = Some((sum, id, j + 1));
                    }
                }
            }
        }
        let mut i = 0;
        while i < n {
            work.charge(1)?;
            let (_, id, next) = dp[i].ok_or(Error::Invalid("unigram unreachable"))?;
            tokenizer.emit(out, id)?;
            i = next;
        }
        Ok(())
    }
}
