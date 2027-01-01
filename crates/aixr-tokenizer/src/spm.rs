//! Bounded Llama GGUF scored SentencePiece-BPE subset, implemented natively.
//! This is not SentencePiece unigram or its general normalization engine.
use crate::{
    checked_add, push, DecodeSpecial, EncodeSpecial, Error, Limits, Piece, Result, TokenId,
    Tokenizer, TrieNode,
};
use aixr_gguf::{Gguf, Value};
use std::{
    cmp::Ordering,
    collections::{BTreeMap, BTreeSet, BinaryHeap},
};

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct SpecialIds {
    pub bos: Option<TokenId>,
    pub eos: TokenId,
    pub unknown: Option<TokenId>,
    pub padding: Option<TokenId>,
    pub end_of_turn: Option<TokenId>,
    pub end_of_message: Option<TokenId>,
    pub add_bos: bool,
    pub add_eos: bool,
}
impl SpecialIds {
    pub fn is_stop(&self, id: TokenId) -> bool {
        id == self.eos || Some(id) == self.end_of_turn || Some(id) == self.end_of_message
    }
}
#[derive(Debug)]
pub(crate) struct Spm {
    pub(crate) ids: SpecialIds,
    pub(crate) prefix: bool,
    normal: BTreeMap<Vec<u8>, (TokenId, f32)>,
}
pub(crate) fn array<'a, 'g>(
    g: &'g Gguf<'a>,
    key: &'static str,
    ty: u32,
) -> Result<&'g [Value<'a>]> {
    match g.metadata.get(key) {
        Some(Value::Array { kind, items }) if *kind == ty => Ok(items),
        _ => Err(Error::Metadata(key)),
    }
}
pub(crate) fn flag(g: &Gguf<'_>, key: &'static str, default: bool) -> Result<bool> {
    match g.metadata.get(key) {
        None => Ok(default),
        Some(Value::Bool(v)) => Ok(*v),
        _ => Err(Error::Metadata(key)),
    }
}
pub(crate) fn id(
    g: &Gguf<'_>,
    key: &'static str,
    default: Option<TokenId>,
) -> Result<Option<TokenId>> {
    match g.metadata.get(key) {
        None => Ok(default),
        Some(Value::U32(v)) if *v == u32::MAX && default.is_none() => Ok(None),
        Some(Value::U32(v)) => Ok(Some(*v)),
        _ => Err(Error::Metadata(key)),
    }
}
fn byte_label(s: &str) -> Result<u8> {
    let raw = s.as_bytes();
    if raw.len() != 6
        || !raw.starts_with(b"<0x")
        || raw[5] != b'>'
        || !raw[3..5]
            .iter()
            .all(|v| v.is_ascii_digit() || (b'A'..=b'F').contains(v))
    {
        return Err(Error::Metadata("byte token label"));
    }
    u8::from_str_radix(&s[3..5], 16).map_err(|_| Error::Metadata("byte token label"))
}
/// Strict subset: tokenizer.ggml.model=llama, scored BPE over UTF-8
/// symbols, full 256 byte fallback, ASCII-space metaspace handling, no
/// Unicode normalization/removal, no unsupported unused or user-defined tokens.
/// Templates are metadata only, never interpreted.
pub fn from_llama_gguf(g: &Gguf<'_>, limits: Limits) -> Result<Tokenizer> {
    if g.metadata.get("tokenizer.ggml.model") != Some(&Value::String("llama")) {
        return Err(Error::Metadata("tokenizer.ggml.model"));
    }
    if !matches!(
        g.metadata.get("tokenizer.ggml.pre"),
        None | Some(Value::String("default"))
    ) || flag(g, "tokenizer.ggml.remove_extra_whitespaces", false)?
        || flag(g, "tokenizer.ggml.clean_spaces", false)?
        || g.metadata.contains_key("tokenizer.ggml.merges")
    {
        return Err(Error::Metadata("unsupported tokenizer behavior"));
    }
    for &key in g.metadata.keys() {
        if key.starts_with("tokenizer.ggml.")
            && !matches!(
                key,
                "tokenizer.ggml.model"
                    | "tokenizer.ggml.pre"
                    | "tokenizer.ggml.tokens"
                    | "tokenizer.ggml.scores"
                    | "tokenizer.ggml.token_type"
                    | "tokenizer.ggml.bos_token_id"
                    | "tokenizer.ggml.eos_token_id"
                    | "tokenizer.ggml.unknown_token_id"
                    | "tokenizer.ggml.padding_token_id"
                    | "tokenizer.ggml.seperator_token_id"
                    | "tokenizer.ggml.separator_token_id"
                    | "tokenizer.ggml.eot_token_id"
                    | "tokenizer.ggml.eom_token_id"
                    | "tokenizer.ggml.add_bos_token"
                    | "tokenizer.ggml.add_eos_token"
                    | "tokenizer.ggml.add_space_prefix"
                    | "tokenizer.ggml.remove_extra_whitespaces"
                    | "tokenizer.ggml.clean_spaces"
            )
        {
            return Err(Error::Metadata("unknown tokenizer key"));
        }
    }
    let tokens = array(g, "tokenizer.ggml.tokens", 8)?;
    let scores = array(g, "tokenizer.ggml.scores", 6)?;
    let kinds = array(g, "tokenizer.ggml.token_type", 5)?;
    if tokens.is_empty() || tokens.len() > limits.max_vocab || tokens.len() > u32::MAX as usize {
        return Err(Error::Limit("vocabulary"));
    }
    if scores.len() != tokens.len() || kinds.len() != tokens.len() {
        return Err(Error::Metadata("vocabulary array length"));
    }
    // The legacy GGUF exporter spells separator as "seperator"; this
    // metadata is informational here but malformed aliases are rejected.
    let sep = g.metadata.get("tokenizer.ggml.separator_token_id");
    let legacy = g.metadata.get("tokenizer.ggml.seperator_token_id");
    if sep.is_some() && legacy.is_some() && sep != legacy {
        return Err(Error::Metadata("conflicting separator aliases"));
    }
    if let Some(v) = sep.or(legacy) {
        if !matches!(v, Value::U32(x) if *x == u32::MAX || (*x as usize) < tokens.len()) {
            return Err(Error::Metadata("invalid separator id"));
        }
    }
    let ids = SpecialIds {
        bos: id(g, "tokenizer.ggml.bos_token_id", Some(1))?,
        eos: id(g, "tokenizer.ggml.eos_token_id", Some(2))?.ok_or(Error::Metadata("EOS"))?,
        unknown: id(g, "tokenizer.ggml.unknown_token_id", Some(0))?,
        padding: id(g, "tokenizer.ggml.padding_token_id", None)?,
        end_of_turn: id(g, "tokenizer.ggml.eot_token_id", None)?,
        end_of_message: id(g, "tokenizer.ggml.eom_token_id", None)?,
        add_bos: flag(g, "tokenizer.ggml.add_bos_token", true)?,
        add_eos: flag(g, "tokenizer.ggml.add_eos_token", false)?,
    };
    let prefix = flag(g, "tokenizer.ggml.add_space_prefix", true)?;
    let mut pieces = Vec::new();
    pieces
        .try_reserve_exact(tokens.len())
        .map_err(|_| Error::Allocation)?;
    let mut raw_ids = [None; 256];
    let mut normal = BTreeMap::new();
    let mut labels = BTreeSet::new();
    let mut trie = vec![TrieNode::default()];
    let mut total = 0usize;
    for (index, ((token, score), kind)) in tokens.iter().zip(scores).zip(kinds).enumerate() {
        let (Value::String(label), Value::F32(score), Value::I32(kind)) = (token, score, kind)
        else {
            return Err(Error::Metadata("piece metadata type"));
        };
        if label.is_empty()
            || label.len() > limits.max_piece_bytes
            || !score.is_finite()
            || !labels.insert(*label)
        {
            return Err(Error::Metadata("invalid/duplicate piece"));
        }
        total = checked_add(total, label.len())?;
        if total > limits.max_total_vocab_bytes {
            return Err(Error::Limit("vocabulary bytes"));
        }
        let index = index as TokenId;
        let piece = match kind {
            1 => {
                normal.insert(label.as_bytes().to_vec(), (index, *score));
                Piece::Bytes(label.replace('▁', " ").into_bytes())
            }
            2 | 3 => {
                let mut node = 0;
                for b in label.bytes() {
                    let next = if let Some(&n) = trie[node].edges.get(&b) {
                        n
                    } else {
                        let n = trie.len();
                        push(&mut trie, TrieNode::default())?;
                        trie[node].edges.insert(b, n);
                        n
                    };
                    node = next;
                }
                trie[node].terminal = Some(index);
                Piece::Special(label.to_string())
            }
            6 => {
                let b = byte_label(label)?;
                if raw_ids[b as usize].replace(index).is_some() {
                    return Err(Error::Metadata("duplicate fallback byte"));
                }
                Piece::Bytes(vec![b])
            }
            _ => return Err(Error::Metadata("unsupported token type")),
        };
        pieces.push(piece);
    }
    let mut bytes = [0; 256];
    for (i, v) in raw_ids.into_iter().enumerate() {
        bytes[i] = v.ok_or(Error::MissingByte(i as u8))?;
    }
    for special in [
        ids.bos,
        Some(ids.eos),
        ids.unknown,
        ids.padding,
        ids.end_of_turn,
        ids.end_of_message,
    ]
    .into_iter()
    .flatten()
    {
        if !matches!(pieces.get(special as usize), Some(Piece::Special(_))) {
            return Err(Error::Metadata("special ID not special"));
        }
    }
    let bos = ids.bos.ok_or(Error::Metadata("BOS"))?;
    let unknown = ids.unknown.ok_or(Error::Metadata("UNK"))?;
    if !matches!(kinds[unknown as usize], Value::I32(2))
        || unknown == bos
        || unknown == ids.eos
        || bos == ids.eos
        || ids.is_stop(bos)
        || ids.is_stop(unknown)
    {
        return Err(Error::Metadata("special ID roles"));
    }
    Ok(Tokenizer {
        pieces,
        bytes,
        ranks: BTreeMap::new(),
        specials: trie,
        limits,
        spm: Some(Spm {
            ids,
            prefix,
            normal,
        }),
        ranked_bpe: None,
        unigram: None,
    })
}

#[derive(Clone, Copy)]
struct Span {
    start: usize,
    end: usize,
    prev: Option<usize>,
    next: Option<usize>,
    live: bool,
    version: usize,
}
#[derive(Clone, Copy, Debug)]
struct MergeCandidate {
    score: f32,
    left: usize,
    right: usize,
    vl: usize,
    vr: usize,
}
impl PartialEq for MergeCandidate {
    fn eq(&self, o: &Self) -> bool {
        self.cmp(o) == Ordering::Equal
    }
}
impl Eq for MergeCandidate {}
impl PartialOrd for MergeCandidate {
    fn partial_cmp(&self, o: &Self) -> Option<Ordering> {
        Some(self.cmp(o))
    }
}
impl Ord for MergeCandidate {
    fn cmp(&self, o: &Self) -> Ordering {
        self.score
            .partial_cmp(&o.score)
            .expect("finite score")
            .then_with(|| o.left.cmp(&self.left))
            .then_with(|| self.right.cmp(&o.right))
            .then_with(|| self.vl.cmp(&o.vl))
            .then_with(|| self.vr.cmp(&o.vr))
    }
}
fn charge(work: &mut usize, n: usize, limits: Limits) -> Result<()> {
    *work = checked_add(*work, n)?;
    if *work > limits.max_work {
        Err(Error::Limit("encoding work"))
    } else {
        Ok(())
    }
}
fn emit(out: &mut Vec<TokenId>, id: TokenId, limits: Limits) -> Result<()> {
    if out.len() >= limits.max_output_tokens {
        return Err(Error::Limit("output tokens"));
    }
    push(out, id)
}
impl Spm {
    fn candidate(
        &self,
        data: &[u8],
        nodes: &[Span],
        left: usize,
        heap: &mut BinaryHeap<MergeCandidate>,
        work: &mut usize,
        limits: Limits,
    ) -> Result<()> {
        let a = nodes[left];
        let Some(right) = a.next else { return Ok(()) };
        let b = nodes[right];
        let length = b.end - a.start;
        if length > limits.max_piece_bytes {
            return Ok(());
        }
        charge(work, checked_add(length, 1)?, limits)?;
        if let Some(&(_, score)) = self.normal.get(&data[a.start..b.end]) {
            heap.try_reserve(1).map_err(|_| Error::Allocation)?;
            heap.push(MergeCandidate {
                score,
                left,
                right,
                vl: a.version,
                vr: b.version,
            });
        }
        Ok(())
    }
    fn segment(
        &self,
        tokenizer: &Tokenizer,
        data: &str,
        out: &mut Vec<TokenId>,
        work: &mut usize,
    ) -> Result<()> {
        if data.is_empty() {
            return Ok(());
        }
        let limits = tokenizer.limits;
        charge(work, data.len(), limits)?;
        let bytes = data.as_bytes();
        let n = data.chars().count();
        let mut spans = Vec::new();
        spans.try_reserve_exact(n).map_err(|_| Error::Allocation)?;
        for ((i, (start, c)), next) in data.char_indices().enumerate().zip(1..=n) {
            spans.push(Span {
                start,
                end: start + c.len_utf8(),
                prev: i.checked_sub(1),
                next: (next < n).then_some(next),
                live: true,
                version: 0,
            });
        }
        let mut heap = BinaryHeap::new();
        for i in 0..spans.len() {
            self.candidate(bytes, &spans, i, &mut heap, work, limits)?;
        }
        while let Some(c) = heap.pop() {
            charge(work, 1, limits)?;
            let a = spans[c.left];
            let b = spans[c.right];
            if !a.live
                || !b.live
                || a.next != Some(c.right)
                || a.version != c.vl
                || b.version != c.vr
            {
                continue;
            }
            spans[c.left].end = b.end;
            spans[c.left].next = b.next;
            spans[c.left].version = checked_add(a.version, 1)?;
            spans[c.right].live = false;
            if let Some(next) = b.next {
                spans[next].prev = Some(c.left);
            }
            if let Some(prev) = a.prev {
                self.candidate(bytes, &spans, prev, &mut heap, work, limits)?;
            }
            self.candidate(bytes, &spans, c.left, &mut heap, work, limits)?;
        }
        let mut next = Some(0);
        while let Some(i) = next {
            let a = spans[i];
            let part = &bytes[a.start..a.end];
            charge(work, part.len(), limits)?;
            if let Some(&(id, _)) = self.normal.get(part) {
                emit(out, id, limits)?;
            } else {
                for &b in part {
                    emit(out, tokenizer.bytes[b as usize], limits)?;
                }
            }
            next = a.next;
        }
        Ok(())
    }
    fn literal(
        &self,
        tokenizer: &Tokenizer,
        raw: &str,
        out: &mut Vec<TokenId>,
        work: &mut usize,
    ) -> Result<()> {
        if raw.is_empty() {
            return Ok(());
        }
        let cap = raw
            .len()
            .checked_mul(3)
            .and_then(|n| n.checked_add(3))
            .ok_or(Error::Overflow)?;
        charge(work, cap, tokenizer.limits)?;
        let mut data = String::new();
        data.try_reserve_exact(cap).map_err(|_| Error::Allocation)?;
        if self.prefix {
            data.push('▁');
        }
        for c in raw.chars() {
            data.push(if c == ' ' { '▁' } else { c });
        }
        self.segment(tokenizer, &data, out, work)
    }
    pub(crate) fn encode(
        &self,
        tokenizer: &Tokenizer,
        bytes: &[u8],
        policy: EncodeSpecial,
        add_special: bool,
    ) -> Result<Vec<TokenId>> {
        let limits = tokenizer.limits;
        if bytes.len() > limits.max_input_bytes {
            return Err(Error::Limit("input bytes"));
        }
        let text = std::str::from_utf8(bytes).map_err(|_| Error::Utf8)?;
        let mut out = Vec::new();
        let mut work = 0;
        if add_special && self.ids.add_bos {
            emit(
                &mut out,
                self.ids.bos.ok_or(Error::Metadata("BOS"))?,
                limits,
            )?;
        }
        if policy == EncodeSpecial::Literal {
            self.literal(tokenizer, text, &mut out, &mut work)?;
        } else {
            let mut start = 0;
            let mut i = 0;
            while i < bytes.len() {
                let mut node = 0;
                let mut found = None;
                for (j, &b) in bytes[i..].iter().enumerate() {
                    charge(&mut work, 1, limits)?;
                    let Some(&n) = tokenizer.specials[node].edges.get(&b) else {
                        break;
                    };
                    node = n;
                    if let Some(id) = tokenizer.specials[node].terminal {
                        found = Some((j + 1, id));
                    }
                    if tokenizer.specials[node].edges.is_empty() {
                        break;
                    }
                }
                if let Some((len, id)) = found {
                    if policy == EncodeSpecial::Reject {
                        return Err(Error::SpecialToken(id));
                    }
                    self.literal(tokenizer, &text[start..i], &mut out, &mut work)?;
                    emit(&mut out, id, limits)?;
                    i += len;
                    start = i;
                } else {
                    i += text[i..].chars().next().expect("nonempty").len_utf8();
                }
            }
            self.literal(tokenizer, &text[start..], &mut out, &mut work)?;
        }
        if add_special && self.ids.add_eos {
            emit(&mut out, self.ids.eos, limits)?;
        }
        Ok(out)
    }
    /// Removes only an initial metaspace when requested. Piece decoding
    /// itself is raw and preserves split UTF-8 across token boundaries.
    pub(crate) fn detokenize(
        &self,
        tokenizer: &Tokenizer,
        tokens: &[TokenId],
        policy: DecodeSpecial,
        strip_prefix: bool,
    ) -> Result<Vec<u8>> {
        if tokens.len() > tokenizer.limits.max_output_tokens {
            return Err(Error::Limit("tokens"));
        }
        let mut out = Vec::new();
        let mut strip = strip_prefix && self.prefix;
        for &id in tokens {
            let bytes = match tokenizer.piece(id)? {
                Piece::Bytes(b) => b.as_slice(),
                Piece::Special(s) => match policy {
                    DecodeSpecial::Render => s.as_bytes(),
                    DecodeSpecial::Skip => continue,
                    DecodeSpecial::Reject => return Err(Error::SpecialToken(id)),
                },
            };
            let bytes = if strip && bytes.starts_with(b" ") {
                &bytes[1..]
            } else {
                bytes
            };
            strip = false;
            if checked_add(out.len(), bytes.len())? > tokenizer.limits.max_decoded_bytes {
                return Err(Error::Limit("decoded bytes"));
            }
            out.try_reserve(bytes.len())
                .map_err(|_| Error::Allocation)?;
            out.extend(bytes);
        }
        Ok(out)
    }
}
