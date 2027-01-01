//! Explicit byte BPE with ranked pair merges. No normalization, regex
//! pre-tokenizer, or automatic BOS/EOS. Not a SentencePiece/GPT tokenizer.
mod encode;
mod metadata;
mod ranked_bpe;
pub mod sentencepiece_model;
mod spm;
mod unigram;
mod wordpiece;
pub use metadata::from_gguf;
pub use ranked_bpe::from_gpt2_gguf;
pub use spm::{from_llama_gguf, SpecialIds};
pub use wordpiece::{WordPieceOptions, WordPieceToken, WordPieceTokenizer};

use std::collections::{BTreeMap, BTreeSet};
pub type TokenId = u32;
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum Error {
    Limit(&'static str),
    Overflow,
    Allocation,
    Invalid(&'static str),
    InvalidId(TokenId),
    MissingByte(u8),
    SpecialToken(TokenId),
    Utf8,
    Metadata(&'static str),
}
impl std::fmt::Display for Error {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "{self:?}")
    }
}
impl std::error::Error for Error {}
pub type Result<T> = std::result::Result<T, Error>;
#[derive(Debug, Clone, Copy)]
pub struct Limits {
    pub max_vocab: usize,
    pub max_merges: usize,
    pub max_piece_bytes: usize,
    pub max_total_vocab_bytes: usize,
    pub max_input_bytes: usize,
    pub max_output_tokens: usize,
    pub max_decoded_bytes: usize,
    /// Logical heap insert/pop and special-prefix inspected byte budget.
    pub max_work: usize,
}
impl Default for Limits {
    fn default() -> Self {
        Self {
            max_vocab: 1_000_000,
            max_merges: 1_000_000,
            max_piece_bytes: 4096,
            max_total_vocab_bytes: 128 * 1024 * 1024,
            max_input_bytes: 1024 * 1024,
            max_output_tokens: 1024 * 1024,
            max_decoded_bytes: 16 * 1024 * 1024,
            max_work: 32 * 1024 * 1024,
        }
    }
}
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum Piece {
    Bytes(Vec<u8>),
    Special(String),
}
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Merge {
    pub left: TokenId,
    pub right: TokenId,
    pub result: TokenId,
}
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum EncodeSpecial {
    /// Treat all bytes literally, never emit special IDs.
    Literal,
    /// Reject any occurrence of any special label.
    Reject,
    /// Match labels greedily longest-first, then lowest token ID; do not
    /// merge across a special-token boundary.
    Recognize,
}
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum DecodeSpecial {
    Render,
    Skip,
    Reject,
}
#[derive(Debug)]
pub struct Tokenizer {
    pieces: Vec<Piece>,
    bytes: [TokenId; 256],
    ranks: BTreeMap<(TokenId, TokenId), (usize, TokenId)>,
    // Lexicographic byte trie. Node index 0 is root.
    specials: Vec<TrieNode>,
    spm: Option<spm::Spm>,
    ranked_bpe: Option<ranked_bpe::RankedBpe>,
    unigram: Option<unigram::Unigram>,
    limits: Limits,
}
#[derive(Debug, Default)]
struct TrieNode {
    edges: BTreeMap<u8, usize>,
    terminal: Option<TokenId>,
}
fn checked_add(a: usize, b: usize) -> Result<usize> {
    a.checked_add(b).ok_or(Error::Overflow)
}
fn push<T>(v: &mut Vec<T>, value: T) -> Result<()> {
    v.try_reserve(1).map_err(|_| Error::Allocation)?;
    v.push(value);
    Ok(())
}
impl Tokenizer {
    pub fn new(pieces: Vec<Piece>, merges: &[Merge], limits: Limits) -> Result<Self> {
        Self::new_ranked(pieces, merges, limits, true)
    }
    fn new_ranked(
        pieces: Vec<Piece>,
        merges: &[Merge],
        limits: Limits,
        require_reachable: bool,
    ) -> Result<Self> {
        if pieces.len() > limits.max_vocab || pieces.len() > u32::MAX as usize {
            return Err(Error::Limit("vocabulary"));
        }
        if merges.len() > limits.max_merges {
            return Err(Error::Limit("merges"));
        }
        let mut bytes = [None; 256];
        let mut seen = BTreeSet::new();
        let mut special_labels = BTreeSet::new();
        let mut trie = vec![TrieNode::default()];
        let mut total = 0;
        for (id, p) in pieces.iter().enumerate() {
            let data = match p {
                Piece::Bytes(b) => b.as_slice(),
                Piece::Special(s) => s.as_bytes(),
            };
            if data.is_empty() || data.len() > limits.max_piece_bytes {
                return Err(Error::Invalid("piece length"));
            }
            total = checked_add(total, data.len())?;
            if total > limits.max_total_vocab_bytes {
                return Err(Error::Limit("vocabulary bytes"));
            }
            match p {
                Piece::Bytes(b) => {
                    if !seen.insert(b.as_slice()) {
                        return Err(Error::Invalid("duplicate byte piece"));
                    }
                    if b.len() == 1 {
                        bytes[b[0] as usize] = Some(id as TokenId);
                    }
                }
                Piece::Special(s) => {
                    if !special_labels.insert(s.as_str()) {
                        return Err(Error::Invalid("duplicate special label"));
                    }
                    let mut node = 0;
                    for &b in s.as_bytes() {
                        let next = if let Some(&index) = trie[node].edges.get(&b) {
                            index
                        } else {
                            let index = trie.len();
                            push(&mut trie, TrieNode::default())?;
                            trie[node].edges.insert(b, index);
                            index
                        };
                        node = next;
                    }
                    trie[node].terminal = Some(id as TokenId);
                }
            }
        }
        let mut raw = [0; 256];
        for (i, id) in bytes.into_iter().enumerate() {
            raw[i] = id.ok_or(Error::MissingByte(i as u8))?;
        }
        let get = |id: TokenId| -> Result<&[u8]> {
            match pieces.get(id as usize) {
                Some(Piece::Bytes(b)) => Ok(b),
                Some(Piece::Special(_)) => Err(Error::SpecialToken(id)),
                None => Err(Error::InvalidId(id)),
            }
        };
        let mut ranks = BTreeMap::new();
        // Custom format admits only earlier-ranked operands. Standard GPT
        // and tiktoken vocabularies can enumerate alternate decompositions
        // whose operands' producing pairs occur later. Byte concatenation
        // strictly increases length, so these rules cannot form a cycle.
        let mut reachable: BTreeSet<_> = raw.into_iter().collect();
        for (rank, m) in merges.iter().enumerate() {
            let a = get(m.left)?;
            let b = get(m.right)?;
            let c = get(m.result)?;
            if require_reachable && (!reachable.contains(&m.left) || !reachable.contains(&m.right))
            {
                return Err(Error::Invalid("merge dependency order"));
            }
            if checked_add(a.len(), b.len())? != c.len() || !c.starts_with(a) || !c.ends_with(b) {
                return Err(Error::Invalid("merge result bytes"));
            }
            if ranks.insert((m.left, m.right), (rank, m.result)).is_some() {
                return Err(Error::Invalid("duplicate merge pair"));
            }
            reachable.insert(m.result);
        }
        // A non-byte normal token must be reachable, not silently unused.
        for (i, p) in pieces.iter().enumerate() {
            if require_reachable
                && matches!(p, Piece::Bytes(_))
                && !reachable.contains(&(i as TokenId))
            {
                return Err(Error::Invalid("unreachable byte piece"));
            }
        }
        Ok(Self {
            pieces,
            bytes: raw,
            ranks,
            specials: trie,
            spm: None,
            ranked_bpe: None,
            unigram: None,
            limits,
        })
    }
    pub fn len(&self) -> usize {
        self.pieces.len()
    }
    pub fn is_empty(&self) -> bool {
        self.pieces.is_empty()
    }
    pub fn piece(&self, id: TokenId) -> Result<&Piece> {
        self.pieces.get(id as usize).ok_or(Error::InvalidId(id))
    }
    pub fn limits(&self) -> Limits {
        self.limits
    }
    pub fn encode(&self, text: &str, policy: EncodeSpecial) -> Result<Vec<TokenId>> {
        self.encode_bytes(text.as_bytes(), policy)
    }
    /// Explicit standard metadata special injection; custom BPE does not inject IDs.
    pub fn encode_with_model_specials(
        &self,
        text: &str,
        policy: EncodeSpecial,
    ) -> Result<Vec<TokenId>> {
        match &self.spm {
            Some(spm) => spm.encode(self, text.as_bytes(), policy, true),
            None => match &self.ranked_bpe {
                Some(bpe) => bpe.encode(self, text.as_bytes(), policy, true),
                None => self.encode(text, policy),
            },
        }
    }
    /// Opt-in upstream BPE convention: user-defined tokens are recognized
    /// even if control/unknown-token parsing is disabled. The default Literal
    /// and Reject policies are not changed. Do not use this opt-in on
    /// untrusted user text if user-defined token injection is undesirable.
    pub fn encode_reference_bpe(
        &self,
        text: &str,
        model_specials: bool,
        parse_special: bool,
    ) -> Result<Vec<TokenId>> {
        let bpe = self
            .ranked_bpe
            .as_ref()
            .ok_or(Error::Metadata("ranked BPE required"))?;
        let policy = if parse_special {
            EncodeSpecial::Recognize
        } else {
            EncodeSpecial::Literal
        };
        bpe.encode_inner(self, text.as_bytes(), policy, model_specials, true)
    }
    /// Explicit external BPE presentation convention; unlike decode_bytes
    /// and detokenize this may clean selected ASCII whitespace according to
    /// model metadata. No effect on input tokenization or raw piece output.
    pub fn detokenize_reference_bpe(
        &self,
        tokens: &[TokenId],
        policy: DecodeSpecial,
    ) -> Result<Vec<u8>> {
        let bpe = self
            .ranked_bpe
            .as_ref()
            .ok_or(Error::Metadata("ranked BPE required"))?;
        let raw = self.decode_bytes(tokens, policy)?;
        Ok(if bpe.clean_spaces {
            ranked_bpe::reference_cleanup(raw)
        } else {
            raw
        })
    }
    pub fn special_ids(&self) -> Option<&SpecialIds> {
        self.spm
            .as_ref()
            .map(|spm| &spm.ids)
            .or_else(|| self.ranked_bpe.as_ref().map(|bpe| &bpe.ids))
    }
    /// Strip the artificial leading metaspace only if requested.
    pub fn detokenize(
        &self,
        tokens: &[TokenId],
        policy: DecodeSpecial,
        strip_prefix: bool,
    ) -> Result<Vec<u8>> {
        match &self.spm {
            Some(spm) => spm.detokenize(self, tokens, policy, strip_prefix),
            None => self.decode_bytes(tokens, policy),
        }
    }
    pub fn decode_bytes(&self, tokens: &[TokenId], policy: DecodeSpecial) -> Result<Vec<u8>> {
        if tokens.len() > self.limits.max_output_tokens {
            return Err(Error::Limit("tokens"));
        }
        let data = |id| -> Result<&[u8]> {
            match self.piece(id)? {
                Piece::Bytes(b) => Ok(b),
                Piece::Special(s) => match policy {
                    DecodeSpecial::Render => Ok(s.as_bytes()),
                    DecodeSpecial::Skip => Ok(&[]),
                    DecodeSpecial::Reject => Err(Error::SpecialToken(id)),
                },
            }
        };
        let mut n = 0;
        for &id in tokens {
            n = checked_add(n, data(id)?.len())?;
            if n > self.limits.max_decoded_bytes {
                return Err(Error::Limit("decoded bytes"));
            }
        }
        let mut result = Vec::new();
        result.try_reserve_exact(n).map_err(|_| Error::Allocation)?;
        for &id in tokens {
            result.extend(data(id)?);
        }
        Ok(result)
    }
    pub fn decode(&self, tokens: &[TokenId], policy: DecodeSpecial) -> Result<String> {
        String::from_utf8(self.decode_bytes(tokens, policy)?).map_err(|_| Error::Utf8)
    }
}
