//! Strict native SentencePiece Unigram ModelProto reader. Normalization uses
//! the model's embedded precompiled character map (not host Unicode tables).
use crate::{checked_add, Error, Limits, Result, TokenId};
use std::collections::{BTreeMap, BTreeSet};

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum PieceKind {
    Normal,
    Unknown,
    Control,
    UserDefined,
    Unused,
    Byte,
}
#[derive(Debug)]
pub struct ModelPiece {
    pub text: String,
    pub score: f32,
    pub kind: PieceKind,
}
#[derive(Debug, Clone)]
pub struct ModelSettings {
    pub unk: TokenId,
    pub bos: Option<TokenId>,
    pub eos: Option<TokenId>,
    pub pad: Option<TokenId>,
    pub byte_fallback: bool,
    pub dummy_prefix: bool,
    pub remove_extra_whitespace: bool,
    pub escape_whitespace: bool,
    pub whitespace_suffix: bool,
    pub normalizer_name: String,
}
#[derive(Clone, Copy)]
enum Wire<'a> {
    Int(u64),
    Fixed32(u32),
    Bytes(&'a [u8]),
    Fixed64,
}
struct Proto<'a>(&'a [u8]);
impl<'a> Proto<'a> {
    fn take(&mut self, n: usize) -> Result<&'a [u8]> {
        if n > self.0.len() {
            return Err(Error::Metadata("truncated protobuf"));
        }
        let (a, b) = self.0.split_at(n);
        self.0 = b;
        Ok(a)
    }
    fn varint(&mut self) -> Result<u64> {
        let mut x = 0;
        for n in 0..10 {
            let b = self.take(1)?[0];
            if n == 9 && b > 1 {
                return Err(Error::Metadata("protobuf varint overflow"));
            }
            x |= u64::from(b & 127) << (n * 7);
            if b & 128 == 0 {
                return Ok(x);
            }
        }
        Err(Error::Metadata("protobuf varint overflow"))
    }
    fn next(&mut self) -> Result<Option<(u32, Wire<'a>)>> {
        if self.0.is_empty() {
            return Ok(None);
        }
        let key = self.varint()?;
        let field = u32::try_from(key >> 3).map_err(|_| Error::Overflow)?;
        if field == 0 || field >= 1 << 29 {
            return Err(Error::Metadata("protobuf field number"));
        }
        let v = match key & 7 {
            0 => Wire::Int(self.varint()?),
            1 => {
                self.take(8)?;
                Wire::Fixed64
            }
            2 => {
                let n = usize::try_from(self.varint()?).map_err(|_| Error::Overflow)?;
                Wire::Bytes(self.take(n)?)
            }
            5 => Wire::Fixed32(u32::from_le_bytes(self.take(4)?.try_into().unwrap())),
            _ => return Err(Error::Metadata("protobuf unsupported wire type")),
        };
        Ok(Some((field, v)))
    }
}
fn integer(w: Wire<'_>) -> Result<u64> {
    if let Wire::Int(x) = w {
        Ok(x)
    } else {
        Err(Error::Metadata("protobuf int wire"))
    }
}
fn boolean(w: Wire<'_>) -> Result<bool> {
    match integer(w)? {
        0 => Ok(false),
        1 => Ok(true),
        _ => Err(Error::Metadata("protobuf bool")),
    }
}
fn bytes(w: Wire<'_>) -> Result<&[u8]> {
    if let Wire::Bytes(x) = w {
        Ok(x)
    } else {
        Err(Error::Metadata("protobuf bytes wire"))
    }
}
fn string(w: Wire<'_>) -> Result<String> {
    Ok(std::str::from_utf8(bytes(w)?)
        .map_err(|_| Error::Utf8)?
        .to_owned())
}
fn unique(seen: &mut BTreeSet<u32>, f: u32) -> Result<()> {
    if !seen.insert(f) {
        return Err(Error::Metadata("duplicate protobuf field"));
    }
    Ok(())
}
fn id(w: Wire<'_>) -> Result<Option<TokenId>> {
    let x = integer(w)?;
    if x == u64::MAX {
        Ok(None)
    } else {
        Ok(Some(u32::try_from(x).map_err(|_| Error::Overflow)?))
    }
}
fn piece(raw: &[u8], l: Limits) -> Result<ModelPiece> {
    let mut p = Proto(raw);
    let mut s = BTreeSet::new();
    let mut text = None;
    let mut score = 0.;
    let mut kind = PieceKind::Normal;
    while let Some((f, w)) = p.next()? {
        match f {
            1 => {
                unique(&mut s, f)?;
                let t = string(w)?;
                if t.is_empty() || t.len() > l.max_piece_bytes {
                    return Err(Error::Limit("protobuf piece"));
                }
                text = Some(t);
            }
            2 => {
                unique(&mut s, f)?;
                if let Wire::Fixed32(v) = w {
                    score = f32::from_bits(v);
                } else {
                    return Err(Error::Metadata("piece score wire"));
                }
            }
            3 => {
                unique(&mut s, f)?;
                kind = match integer(w)? {
                    1 => PieceKind::Normal,
                    2 => PieceKind::Unknown,
                    3 => PieceKind::Control,
                    4 => PieceKind::UserDefined,
                    5 => PieceKind::Unused,
                    6 => PieceKind::Byte,
                    _ => return Err(Error::Metadata("piece kind")),
                };
            }
            _ => {}
        }
    }
    if !score.is_finite() {
        return Err(Error::Metadata("piece score nonfinite"));
    }
    Ok(ModelPiece {
        text: text.ok_or(Error::Metadata("missing piece"))?,
        score,
        kind,
    })
}
struct CharsMap {
    units: Vec<u32>,
    data: Vec<u8>,
}
fn offset(unit: u32) -> usize {
    ((unit >> 10) << ((unit & 512) >> 6)) as usize
}
impl CharsMap {
    fn parse(b: &[u8], limits: Limits) -> Result<Self> {
        if b.len() < 8 || b.len() > limits.max_total_vocab_bytes {
            return Err(Error::Limit("normalization map bytes"));
        }
        let n = u32::from_le_bytes(b[..4].try_into().unwrap()) as usize;
        if n < 4 || n % 4 != 0 || n >= b.len() - 4 {
            return Err(Error::Metadata("normalization map geometry"));
        }
        let units = b[4..4 + n]
            .as_chunks::<4>()
            .0
            .iter()
            .map(|x| u32::from_le_bytes(*x))
            .collect::<Vec<_>>();
        let data = b[4 + n..].to_vec();
        if offset(units[0]) >= units.len()
            || units[0] & 0x800000ff != 0
            || units[0] & 256 != 0
            || data.last() != Some(&0)
        {
            return Err(Error::Metadata("normalization map root"));
        }
        // Validate all leaf targets as NUL-terminated UTF-8 before admission.
        for &u in &units {
            if u >> 31 != 0 {
                let start = (u & 0x7fffffff) as usize;
                if start >= data.len() {
                    return Err(Error::Metadata("normalization map leaf"));
                }
                if start > 0 && data[start - 1] != 0 {
                    return Err(Error::Metadata("normalization map leaf boundary"));
                }
            }
        }
        for s in data.split(|&b| b == 0) {
            std::str::from_utf8(s).map_err(|_| Error::Utf8)?;
        }
        Ok(Self { units, data })
    }
    fn find<'a>(
        &'a self,
        input: &str,
        work: &mut usize,
        l: Limits,
    ) -> Result<Option<(usize, &'a str)>> {
        let mut base = offset(self.units[0]);
        let mut best = None;
        for (i, b) in input.bytes().enumerate() {
            spend(work, l)?;
            let node = base ^ usize::from(b);
            let Some(&unit) = self.units.get(node) else {
                return Err(Error::Metadata("normalization map address"));
            };
            if unit & 0x800000ff != u32::from(b) {
                break;
            }
            base = node ^ offset(unit);
            if unit & 256 != 0 {
                let leaf = *self
                    .units
                    .get(base)
                    .ok_or(Error::Metadata("normalization map leaf address"))?;
                if leaf >> 31 == 0 || !input.is_char_boundary(i + 1) {
                    return Err(Error::Metadata("normalization map leaf format"));
                }
                let b = self
                    .data
                    .get((leaf & 0x7fffffff) as usize..)
                    .ok_or(Error::Metadata("normalization map string"))?;
                let len = b
                    .iter()
                    .position(|&v| v == 0)
                    .ok_or(Error::Metadata("normalization map terminator"))?;
                best = Some((
                    i + 1,
                    std::str::from_utf8(&b[..len]).map_err(|_| Error::Utf8)?,
                ));
            }
        }
        Ok(best)
    }
}
fn spend(work: &mut usize, l: Limits) -> Result<()> {
    *work = checked_add(*work, 1)?;
    if *work > l.max_work {
        return Err(Error::Limit("sentencepiece work"));
    }
    Ok(())
}
#[derive(Default)]
struct Node {
    edges: BTreeMap<u8, usize>,
    id: Option<TokenId>,
}
fn insert(nodes: &mut Vec<Node>, b: &[u8], id: TokenId) {
    let mut n = 0;
    for &k in b {
        let j = if let Some(&j) = nodes[n].edges.get(&k) {
            j
        } else {
            let j = nodes.len();
            nodes.push(Node::default());
            nodes[n].edges.insert(k, j);
            j
        };
        n = j;
    }
    nodes[n].id = Some(id);
}
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct EncodedPiece {
    pub id: TokenId,
    pub begin: usize,
    pub end: usize,
}
pub struct SentencePieceModel {
    pieces: Vec<ModelPiece>,
    settings: ModelSettings,
    normalizer: Option<CharsMap>,
    trie: Vec<Node>,
    user: Vec<Node>,
    byte_ids: [Option<TokenId>; 256],
    min_score: f32,
    max_score: f32,
    unk_surface: String,
    limits: Limits,
}
impl SentencePieceModel {
    pub fn load(raw: &[u8], limits: Limits) -> Result<Self> {
        if raw.len() > limits.max_total_vocab_bytes {
            return Err(Error::Limit("sentencepiece model bytes"));
        }
        let mut settings = ModelSettings {
            unk: 0,
            bos: Some(1),
            eos: Some(2),
            pad: None,
            byte_fallback: false,
            dummy_prefix: true,
            remove_extra_whitespace: true,
            escape_whitespace: true,
            whitespace_suffix: false,
            normalizer_name: String::new(),
        };
        let mut p = Proto(raw);
        let mut pieces = Vec::new();
        let mut normalizer = None;
        let mut seen = BTreeSet::new();
        let mut model_type = 1;
        let mut unk_surface = " ⁇ ".to_string();
        let mut total = 0;
        while let Some((f, w)) = p.next()? {
            match f {
                1 => {
                    if pieces.len() >= limits.max_vocab || pieces.len() >= u32::MAX as usize {
                        return Err(Error::Limit("sentencepiece vocab"));
                    }
                    let piece = piece(bytes(w)?, limits)?;
                    total = checked_add(total, piece.text.len())?;
                    if total > limits.max_total_vocab_bytes {
                        return Err(Error::Limit("sentencepiece vocab bytes"));
                    }
                    pieces.push(piece);
                }
                2 => {
                    unique(&mut seen, f)?;
                    let mut q = Proto(bytes(w)?);
                    let mut s = BTreeSet::new();
                    while let Some((f, w)) = q.next()? {
                        match f {
                            3 | 24 | 35 | 40..=44 => {
                                unique(&mut s, f)?;
                                match f {
                                    3 => model_type = integer(w)?,
                                    24 => settings.whitespace_suffix = boolean(w)?,
                                    35 => settings.byte_fallback = boolean(w)?,
                                    40 => {
                                        settings.unk = id(w)?
                                            .ok_or(Error::Metadata("sentencepiece unknown ID"))?
                                    }
                                    41 => settings.bos = id(w)?,
                                    42 => settings.eos = id(w)?,
                                    43 => settings.pad = id(w)?,
                                    44 => unk_surface = string(w)?,
                                    _ => unreachable!(),
                                }
                            }
                            _ => {}
                        }
                    }
                }
                3 => {
                    unique(&mut seen, f)?;
                    let mut q = Proto(bytes(w)?);
                    let mut s = BTreeSet::new();
                    while let Some((f, w)) = q.next()? {
                        if let 1..=5 = f {
                            unique(&mut s, f)?;
                            match f {
                                1 => settings.normalizer_name = string(w)?,
                                2 => {
                                    let b = bytes(w)?;
                                    if !b.is_empty() {
                                        normalizer = Some(CharsMap::parse(b, limits)?);
                                    }
                                }
                                3 => settings.dummy_prefix = boolean(w)?,
                                4 => settings.remove_extra_whitespace = boolean(w)?,
                                5 => settings.escape_whitespace = boolean(w)?,
                                _ => unreachable!(),
                            }
                        }
                    }
                }
                // Self-test samples are training metadata. Denormalizer is
                // intentionally unsupported: never silently skip semantics.
                5 => return Err(Error::Metadata("sentencepiece denormalizer unsupported")),
                _ => {}
            }
        }
        if model_type != 1 || pieces.is_empty() {
            return Err(Error::Metadata("only SentencePiece Unigram supported"));
        }
        if normalizer.is_none() && !["", "identity"].contains(&settings.normalizer_name.as_str()) {
            return Err(Error::Metadata("missing precompiled normalization map"));
        }
        if pieces.get(settings.unk as usize).map(|p| p.kind) != Some(PieceKind::Unknown) {
            return Err(Error::Metadata("sentencepiece unknown kind"));
        }
        for special in [settings.bos, settings.eos, settings.pad]
            .into_iter()
            .flatten()
        {
            if pieces.get(special as usize).map(|p| p.kind) != Some(PieceKind::Control) {
                return Err(Error::Metadata("sentencepiece control kind"));
            }
        }
        let mut trie = vec![Node::default()];
        let mut user = vec![Node::default()];
        let mut byte_ids = [None; 256];
        let mut names = BTreeSet::new();
        let mut min_score = f32::INFINITY;
        let mut max_score = f32::NEG_INFINITY;
        for (i, p) in pieces.iter().enumerate() {
            if !names.insert(p.text.as_str()) {
                return Err(Error::Metadata("duplicate sentencepiece"));
            }
            match p.kind {
                PieceKind::Normal => {
                    min_score = min_score.min(p.score);
                    max_score = max_score.max(p.score);
                    insert(&mut trie, p.text.as_bytes(), i as u32);
                }
                PieceKind::UserDefined => {
                    insert(&mut trie, p.text.as_bytes(), i as u32);
                    insert(&mut user, p.text.as_bytes(), i as u32);
                }
                PieceKind::Byte => {
                    if !settings.byte_fallback
                        || p.text.len() != 6
                        || !p.text.starts_with("<0x")
                        || !p.text.ends_with('>')
                    {
                        return Err(Error::Metadata("sentencepiece byte label"));
                    }
                    let b = u8::from_str_radix(&p.text[3..5], 16)
                        .map_err(|_| Error::Metadata("sentencepiece byte label"))?;
                    if byte_ids[b as usize].replace(i as u32).is_some() {
                        return Err(Error::Metadata("duplicate sentencepiece byte"));
                    }
                }
                PieceKind::Unknown if i as u32 != settings.unk => {
                    return Err(Error::Metadata("multiple sentencepiece unknown"))
                }
                _ => {}
            }
        }
        if !min_score.is_finite()
            || !max_score.is_finite()
            || settings.byte_fallback && byte_ids.iter().any(Option::is_none)
        {
            return Err(Error::Metadata("sentencepiece vocabulary geometry"));
        }
        Ok(Self {
            pieces,
            settings,
            normalizer,
            trie,
            user,
            byte_ids,
            min_score,
            max_score,
            unk_surface,
            limits,
        })
    }
    pub fn settings(&self) -> &ModelSettings {
        &self.settings
    }
    pub fn pieces(&self) -> &[ModelPiece] {
        &self.pieces
    }
    fn user_match(&self, s: &str, work: &mut usize) -> Result<usize> {
        let mut node = 0;
        let mut longest = 0;
        for (i, b) in s.bytes().enumerate() {
            spend(work, self.limits)?;
            let Some(&j) = self.user[node].edges.get(&b) else {
                break;
            };
            node = j;
            if self.user[node].id.is_some() {
                longest = i + 1;
            }
        }
        Ok(longest)
    }
    fn chunk<'s>(&'s self, tail: &'s str, work: &mut usize) -> Result<(usize, &'s str)> {
        let user = self.user_match(tail, work)?;
        if user > 0 {
            return Ok((user, &tail[..user]));
        }
        if let Some(map) = &self.normalizer {
            if let Some(hit) = map.find(tail, work, self.limits)? {
                return Ok(hit);
            }
        }
        let n = tail.chars().next().unwrap().len_utf8();
        Ok((n, &tail[..n]))
    }
    fn normalize_inner(&self, input: &str, work: &mut usize) -> Result<(String, Vec<usize>)> {
        if input.len() > self.limits.max_input_bytes {
            return Err(Error::Limit("sentencepiece input"));
        }
        let s = &self.settings;
        let mut out = String::new();
        let mut offsets = Vec::new();
        let mut pos = 0;
        if s.remove_extra_whitespace {
            while pos < input.len() {
                let (n, chunk) = self.chunk(&input[pos..], work)?;
                if chunk != " " {
                    break;
                }
                pos += n;
            }
        }
        if pos == input.len() {
            return Ok((out, vec![pos]));
        }
        let mut prev_space = s.remove_extra_whitespace;
        let ws = if s.escape_whitespace { "▁" } else { " " };
        if s.dummy_prefix && !s.whitespace_suffix {
            out.push_str(ws);
            offsets.extend(std::iter::repeat_n(pos, ws.len()));
        }
        while pos < input.len() {
            let (consumed, mut chunk) = self.chunk(&input[pos..], work)?;
            if prev_space {
                chunk = chunk.trim_start_matches(' ');
            }
            if !chunk.is_empty() {
                for ch in chunk.chars() {
                    let old = out.len();
                    if ch == ' ' && s.escape_whitespace {
                        out.push_str(ws);
                    } else {
                        out.push(ch);
                    }
                    if out.len() > self.limits.max_decoded_bytes {
                        return Err(Error::Limit("normalized bytes"));
                    }
                    offsets.extend(std::iter::repeat_n(pos, out.len() - old));
                }
                prev_space = chunk.ends_with(' ') && s.remove_extra_whitespace;
            }
            pos += consumed;
        }
        if s.remove_extra_whitespace {
            while out.ends_with(ws) {
                let n = out.len() - ws.len();
                pos = offsets[n];
                out.truncate(n);
                offsets.truncate(n);
            }
        }
        if s.dummy_prefix && s.whitespace_suffix {
            out.push_str(ws);
            offsets.extend(std::iter::repeat_n(pos, ws.len()));
        }
        if out.len() > self.limits.max_decoded_bytes {
            return Err(Error::Limit("normalized bytes"));
        }
        offsets.push(pos);
        Ok((out, offsets))
    }
    pub fn normalize(&self, input: &str) -> Result<String> {
        Ok(self.normalize_inner(input, &mut 0)?.0)
    }
    pub fn encode(&self, input: &str) -> Result<Vec<TokenId>> {
        Ok(self
            .encode_with_offsets(input)?
            .into_iter()
            .map(|p| p.id)
            .collect())
    }
    /// Original UTF-8 byte offsets, including zero-width normalized pieces
    /// and last-byte ownership for byte fallback.
    pub fn encode_with_offsets(&self, input: &str) -> Result<Vec<EncodedPiece>> {
        let mut work = 0;
        let (text, offsets) = self.normalize_inner(input, &mut work)?;
        let b = text.as_bytes();
        #[derive(Clone, Copy)]
        struct Back {
            score: f32,
            from: usize,
            id: TokenId,
        }
        let mut dp = vec![None::<Back>; checked_add(b.len(), 1)?];
        dp[0] = Some(Back {
            score: 0.,
            from: 0,
            id: 0,
        });
        for (start, ch) in text.char_indices() {
            let prev = dp[start].ok_or(Error::Metadata("sentencepiece no path"))?;
            let mut node = 0;
            let mut single = false;
            let mut update = |end: usize, id: TokenId, score: f32| -> Result<()> {
                let score = score + prev.score;
                if !score.is_finite() {
                    return Err(Error::Invalid("sentencepiece score overflow"));
                }
                if dp[end].is_none_or(|p| score > p.score) {
                    dp[end] = Some(Back {
                        score,
                        from: start,
                        id,
                    });
                }
                Ok(())
            };
            for (i, &c) in b[start..].iter().enumerate() {
                spend(&mut work, self.limits)?;
                let Some(&j) = self.trie[node].edges.get(&c) else {
                    break;
                };
                node = j;
                if let Some(id) = self.trie[node].id {
                    let p = &self.pieces[id as usize];
                    let len = i + 1;
                    let score = if p.kind == PieceKind::UserDefined {
                        len as f32 * self.max_score - 0.1
                    } else {
                        p.score
                    };
                    update(start + len, id, score)?;
                    single |= len == ch.len_utf8();
                }
            }
            if !single {
                update(
                    start + ch.len_utf8(),
                    self.settings.unk,
                    self.min_score - 10.,
                )?;
            }
        }
        let mut end = b.len();
        let mut reversed = Vec::new();
        while end > 0 {
            let back = dp[end].ok_or(Error::Metadata("sentencepiece backtrack"))?;
            reversed.push((back.id, back.from, end));
            end = back.from;
        }
        let mut output: Vec<EncodedPiece> = Vec::new();
        let mut prior_unk = false;
        for (id, start, end) in reversed.into_iter().rev() {
            let begin = offsets[start];
            let finish = offsets[end];
            if id == self.settings.unk && self.settings.byte_fallback {
                for (i, &x) in b[start..end].iter().enumerate() {
                    output.push(EncodedPiece {
                        id: self.byte_ids[x as usize].unwrap(),
                        begin,
                        end: if i + 1 == end - start { finish } else { begin },
                    });
                }
            } else if id == self.settings.unk && prior_unk {
                output.last_mut().expect("prior unknown").end = finish;
            } else {
                output.push(EncodedPiece {
                    id,
                    begin,
                    end: finish,
                });
            }
            prior_unk = id == self.settings.unk;
            if output.len() > self.limits.max_output_tokens {
                return Err(Error::Limit("sentencepiece output tokens"));
            }
        }
        Ok(output)
    }
    /// Canonical normalized decode, not original-text recovery. Control
    /// tokens skip, unknown token renders configured unknown surface.
    pub fn decode(&self, ids: &[TokenId]) -> Result<String> {
        if ids.len() > self.limits.max_output_tokens {
            return Err(Error::Limit("sentencepiece input tokens"));
        }
        let mut out = Vec::new();
        let mut first = true;
        for &id in ids {
            let p = self.pieces.get(id as usize).ok_or(Error::InvalidId(id))?;
            match p.kind {
                PieceKind::Control => continue,
                PieceKind::Unknown => out.extend(self.unk_surface.as_bytes()),
                PieceKind::Byte => out.push(
                    u8::from_str_radix(&p.text[3..5], 16).map_err(|_| Error::Metadata("byte"))?,
                ),
                _ => {
                    let mut text = p.text.as_str();
                    if first && self.settings.dummy_prefix && !self.settings.whitespace_suffix {
                        let ws = if self.settings.escape_whitespace {
                            "▁"
                        } else {
                            " "
                        };
                        text = text.strip_prefix(ws).unwrap_or(text);
                    }
                    if self.settings.escape_whitespace {
                        out.extend(text.replace('▁', " ").as_bytes());
                    } else {
                        out.extend(text.as_bytes());
                    }
                }
            }
            first = false;
            if out.len() > self.limits.max_decoded_bytes {
                return Err(Error::Limit("sentencepiece decode bytes"));
            }
        }
        let mut out = String::from_utf8(out).map_err(|_| Error::Utf8)?;
        if self.settings.dummy_prefix && self.settings.whitespace_suffix && out.ends_with(' ') {
            out.pop();
        }
        Ok(out)
    }
}
