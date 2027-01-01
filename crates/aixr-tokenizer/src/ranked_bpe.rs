//! Standard ranked byte BPE with independently implemented Unicode lexeme
//! scanning for the named GPT-2, Llama3 and Qwen2 pretokenizer contracts.
//! Only explicit metadata is admitted; no unknown regex or normalization
//! fallbacks and no execution of chat templates.
use crate::encode::Work;
use crate::spm::{array, flag, id};
use crate::{EncodeSpecial, Error, Limits, Merge, Piece, Result, SpecialIds, TokenId, Tokenizer};
use aixr_gguf::{Gguf, Value};
use std::collections::{BTreeMap, BTreeSet};
use unicode_general_category::{get_general_category, GeneralCategory as C};

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Pre {
    Gpt2,
    Llama3,
    Qwen2,
}
#[derive(Debug)]
pub(crate) struct RankedBpe {
    pub(crate) ids: SpecialIds,
    pre: Pre,
    whole_piece: BTreeMap<Vec<u8>, TokenId>,
    user_defined: BTreeSet<TokenId>,
    pub(crate) clean_spaces: bool,
}
/// GPT-2's reversible byte alphabet. Printable Latin-1 bytes retain their
/// codepoint; the remaining bytes map bijectively to U+0100 and above.
fn byte_alphabet() -> BTreeMap<char, u8> {
    let mut map = BTreeMap::new();
    let mut offset = 256;
    for b in 0..=255u8 {
        let code = if matches!(b,33..=126|161..=172|174..=255) {
            u32::from(b)
        } else {
            let code = offset;
            offset += 1;
            code
        };
        map.insert(char::from_u32(code).expect("byte alphabet"), b);
    }
    map
}
pub fn from_gpt2_gguf(g: &Gguf<'_>, limits: Limits) -> Result<Tokenizer> {
    if g.metadata.get("tokenizer.ggml.model") != Some(&Value::String("gpt2")) {
        return Err(Error::Metadata("tokenizer.ggml.model"));
    }
    let pre = match g.metadata.get("tokenizer.ggml.pre") {
        Some(Value::String("gpt-2")) => Pre::Gpt2,
        Some(Value::String("llama3" | "llama-v3" | "llama-bpe")) => Pre::Llama3,
        Some(Value::String("qwen2")) => Pre::Qwen2,
        _ => return Err(Error::Metadata("unsupported pretokenizer")),
    };
    if flag(g, "tokenizer.ggml.add_space_prefix", false)?
        || flag(g, "tokenizer.ggml.remove_extra_whitespaces", false)?
    {
        return Err(Error::Metadata("unsupported BPE normalization"));
    }
    for &key in g.metadata.keys() {
        if key.starts_with("tokenizer.ggml.")
            && !matches!(
                key,
                "tokenizer.ggml.model"
                    | "tokenizer.ggml.pre"
                    | "tokenizer.ggml.tokens"
                    | "tokenizer.ggml.token_type"
                    | "tokenizer.ggml.scores"
                    | "tokenizer.ggml.merges"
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
    let clean_spaces = flag(g, "tokenizer.ggml.clean_spaces", pre != Pre::Qwen2)?;
    let raw = array(g, "tokenizer.ggml.tokens", 8)?;
    let kinds = array(g, "tokenizer.ggml.token_type", 5)?;
    let merges = array(g, "tokenizer.ggml.merges", 8)?;
    if raw.len() != kinds.len()
        || raw.is_empty()
        || raw.len() > limits.max_vocab
        || raw.len() > u32::MAX as usize
        || merges.len() > limits.max_merges
    {
        return Err(Error::Limit("BPE metadata counts"));
    }
    if g.metadata.contains_key("tokenizer.ggml.scores") {
        let scores = array(g, "tokenizer.ggml.scores", 6)?;
        if scores.len() != raw.len()
            || scores
                .iter()
                .any(|s| !matches!(s,Value::F32(v) if v.is_finite()))
        {
            return Err(Error::Metadata("BPE scores"));
        }
    }
    // The legacy GGUF exporter spells separator as "seperator"; this
    // metadata is informational here but malformed aliases are rejected.
    let sep = g.metadata.get("tokenizer.ggml.separator_token_id");
    let legacy = g.metadata.get("tokenizer.ggml.seperator_token_id");
    if sep.is_some() && legacy.is_some() && sep != legacy {
        return Err(Error::Metadata("conflicting separator aliases"));
    }
    if let Some(v) = sep.or(legacy) {
        if !matches!(v, Value::U32(x) if *x == u32::MAX || (*x as usize) < raw.len()) {
            return Err(Error::Metadata("invalid separator id"));
        }
    }
    let ids = SpecialIds {
        bos: id(g, "tokenizer.ggml.bos_token_id", Some(11))?,
        eos: id(g, "tokenizer.ggml.eos_token_id", Some(11))?.ok_or(Error::Metadata("EOS"))?,
        unknown: id(g, "tokenizer.ggml.unknown_token_id", None)?,
        padding: id(g, "tokenizer.ggml.padding_token_id", None)?,
        end_of_turn: id(g, "tokenizer.ggml.eot_token_id", None)?,
        end_of_message: id(g, "tokenizer.ggml.eom_token_id", None)?,
        add_bos: flag(g, "tokenizer.ggml.add_bos_token", pre == Pre::Llama3)?,
        add_eos: flag(g, "tokenizer.ggml.add_eos_token", false)?,
    };
    let map = byte_alphabet();
    let mut normal = BTreeMap::new();
    let mut text_ids = BTreeMap::new();
    let mut labels = BTreeMap::new();
    let mut pieces = Vec::new();
    let mut user_defined = BTreeSet::new();
    pieces
        .try_reserve_exact(raw.len())
        .map_err(|_| Error::Allocation)?;
    let mut total = 0usize;
    for (i, (label, kind)) in raw.iter().zip(kinds).enumerate() {
        let (Value::String(label), Value::I32(kind)) = (label, kind) else {
            return Err(Error::Metadata("BPE piece type"));
        };
        if label.is_empty()
            || label.len() > limits.max_piece_bytes
            || labels.insert(*label, i).is_some()
        {
            return Err(Error::Metadata("duplicate/invalid BPE label"));
        }
        total = total.checked_add(label.len()).ok_or(Error::Overflow)?;
        if total > limits.max_total_vocab_bytes {
            return Err(Error::Limit("BPE vocab bytes"));
        }
        let piece = match kind {
            1 => {
                let bytes = label
                    .chars()
                    .map(|c| map.get(&c).copied().ok_or(Error::Metadata("BPE alphabet")))
                    .collect::<Result<Vec<_>>>()?;
                normal.insert(bytes.clone(), i as TokenId);
                text_ids.insert(*label, i as TokenId);
                Piece::Bytes(bytes)
            }
            2 | 3 => Piece::Special(label.to_string()),
            4 => {
                user_defined.insert(i as TokenId);
                Piece::Special(label.to_string())
            }
            _ => return Err(Error::Metadata("unsupported BPE token type")),
        };
        pieces.push(piece);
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
            return Err(Error::Metadata("BPE special ID"));
        }
    }
    let mut ranked = Vec::new();
    ranked
        .try_reserve_exact(merges.len())
        .map_err(|_| Error::Allocation)?;
    let mut merge_bytes = 0usize;
    for entry in merges {
        let Value::String(s) = entry else {
            return Err(Error::Metadata("BPE merge type"));
        };
        merge_bytes = merge_bytes.checked_add(s.len()).ok_or(Error::Overflow)?;
        if merge_bytes > limits.max_total_vocab_bytes {
            return Err(Error::Limit("BPE merges bytes"));
        }
        let (left, right) = s
            .split_once(' ')
            .ok_or(Error::Metadata("BPE merge separator"))?;
        if left.is_empty() || right.is_empty() || right.contains(' ') {
            return Err(Error::Metadata("BPE merge pair"));
        }
        let a = *text_ids
            .get(left)
            .ok_or(Error::Metadata("BPE merge left"))?;
        let b = *text_ids
            .get(right)
            .ok_or(Error::Metadata("BPE merge right"))?;
        let combined = format!("{left}{right}");
        let result = *text_ids
            .get(combined.as_str())
            .ok_or(Error::Metadata("BPE merge result"))?;
        ranked.push(Merge {
            left: a,
            right: b,
            result,
        });
    }
    let mut tokenizer = Tokenizer::new_ranked(pieces, &ranked, limits, false)?;
    tokenizer.ranked_bpe = Some(RankedBpe {
        ids,
        pre,
        whole_piece: normal,
        user_defined,
        clean_spaces,
    });
    Ok(tokenizer)
}
#[derive(Clone, Copy, PartialEq, Eq)]
enum Class {
    Letter,
    Number,
    Space,
    Other,
}
fn class(ch: char) -> Class {
    match get_general_category(ch) {
        C::UppercaseLetter
        | C::LowercaseLetter
        | C::TitlecaseLetter
        | C::ModifierLetter
        | C::OtherLetter => Class::Letter,
        C::DecimalNumber | C::LetterNumber | C::OtherNumber => Class::Number,
        _ if ch.is_whitespace() => Class::Space,
        _ => Class::Other,
    }
}
fn folded(ch: char, insensitive: bool) -> char {
    if !insensitive {
        ch
    } else if ch == 'ſ' {
        's'
    } else {
        ch.to_lowercase().next().unwrap_or(ch)
    }
}
fn newline(ch: char) -> bool {
    ch == '\r' || ch == '\n'
}
/// Recognize one ordered regular-language lexeme. Unicode category data
/// comes from a pinned Unicode general-category crate, not ad hoc ASCII.
fn lexeme(chars: &[(usize, char, Class)], start: usize, pre: Pre) -> usize {
    let n = chars.len();
    let (_, c, k) = chars[start];
    let next = |j: usize| chars.get(j).map(|v| v.2);
    if c == '\'' {
        for suffix in ["s", "t", "re", "ve", "m", "ll", "d"] {
            if suffix.chars().enumerate().all(|(j, w)| {
                chars
                    .get(start + j + 1)
                    .is_some_and(|v| folded(v.1, pre != Pre::Gpt2) == w)
            }) {
                return start + 1 + suffix.len();
            }
        }
    }
    let leading_letter = if pre == Pre::Gpt2 {
        c == ' ' && next(start + 1) == Some(Class::Letter)
    } else {
        !newline(c)
            && k != Class::Number
            && k != Class::Letter
            && next(start + 1) == Some(Class::Letter)
    };
    if k == Class::Letter || leading_letter {
        let mut end = start + usize::from(leading_letter);
        while next(end) == Some(Class::Letter) {
            end += 1;
        }
        return end;
    }
    let leading_number = pre == Pre::Gpt2 && c == ' ' && next(start + 1) == Some(Class::Number);
    if k == Class::Number || leading_number {
        let mut end = start + usize::from(leading_number);
        let max = match pre {
            Pre::Gpt2 => n,
            Pre::Llama3 => end.saturating_add(3).min(n),
            Pre::Qwen2 => end + 1,
        };
        while end < max && next(end) == Some(Class::Number) {
            end += 1;
        }
        return end;
    }
    let leading_other = c == ' ' && next(start + 1) == Some(Class::Other);
    if k == Class::Other || leading_other {
        let mut end = start + usize::from(leading_other);
        while next(end) == Some(Class::Other) {
            end += 1;
        }
        if pre != Pre::Gpt2 {
            while chars.get(end).is_some_and(|v| newline(v.1)) {
                end += 1;
            }
        }
        return end;
    }
    let mut end = start;
    let mut last_newline = None;
    while next(end) == Some(Class::Space) {
        if newline(chars[end].1) {
            last_newline = Some(end + 1)
        }
        end += 1;
    }
    if pre != Pre::Gpt2 {
        if let Some(last) = last_newline {
            return last;
        }
    }
    if end > start + 1 && end < n {
        return end - 1;
    }
    end.max(start + 1)
}
impl RankedBpe {
    fn literal(
        &self,
        t: &Tokenizer,
        text: &str,
        out: &mut Vec<TokenId>,
        work: &mut Work,
    ) -> Result<()> {
        if text.is_empty() {
            return Ok(());
        }
        // Account for tokenization classification and scanning; whitespace
        // runs may be visited twice. The native heap charges its own work.
        work.charge(text.len().checked_mul(4).ok_or(Error::Overflow)?)?;
        let mut chars = Vec::new();
        chars
            .try_reserve_exact(text.chars().count())
            .map_err(|_| Error::Allocation)?;
        chars.extend(text.char_indices().map(|(i, c)| (i, c, class(c))));
        let mut cursor = 0;
        while cursor < chars.len() {
            let end = lexeme(&chars, cursor, self.pre);
            debug_assert!(end > cursor && end <= chars.len());
            let raw = &text.as_bytes()[chars[cursor].0..chars.get(end).map_or(text.len(), |v| v.0)];
            if self.pre == Pre::Llama3 {
                work.charge(raw.len())?;
                if let Some(&id) = self.whole_piece.get(raw) {
                    t.emit(out, id)?;
                    cursor = end;
                    continue;
                }
            }
            t.segment(raw, out, work)?;
            cursor = end;
        }
        Ok(())
    }
    pub(crate) fn encode(
        &self,
        t: &Tokenizer,
        bytes: &[u8],
        policy: EncodeSpecial,
        model_specials: bool,
    ) -> Result<Vec<TokenId>> {
        self.encode_inner(t, bytes, policy, model_specials, false)
    }
    pub(crate) fn encode_inner(
        &self,
        t: &Tokenizer,
        bytes: &[u8],
        policy: EncodeSpecial,
        model_specials: bool,
        upstream_user_defined: bool,
    ) -> Result<Vec<TokenId>> {
        if bytes.len() > t.limits.max_input_bytes {
            return Err(Error::Limit("input bytes"));
        }
        let text = std::str::from_utf8(bytes).map_err(|_| Error::Utf8)?;
        let mut work = Work {
            used: 0,
            max: t.limits.max_work,
        };
        let mut out = Vec::new();
        if model_specials && self.ids.add_bos {
            t.emit(&mut out, self.ids.bos.ok_or(Error::Metadata("BOS"))?)?;
        }
        if policy == EncodeSpecial::Literal && !upstream_user_defined {
            self.literal(t, text, &mut out, &mut work)?;
        } else {
            let mut start = 0;
            let mut cursor = 0;
            while cursor < text.len() {
                if let Some((len, id)) =
                    t.special_match_where(&bytes[cursor..], &mut work, |id| {
                        policy != EncodeSpecial::Literal || self.user_defined.contains(&id)
                    })?
                {
                    if policy == EncodeSpecial::Reject {
                        return Err(Error::SpecialToken(id));
                    }
                    self.literal(t, &text[start..cursor], &mut out, &mut work)?;
                    t.emit(&mut out, id)?;
                    cursor += len;
                    start = cursor;
                } else {
                    cursor += text[cursor..].chars().next().expect("boundary").len_utf8();
                }
            }
            self.literal(t, &text[start..], &mut out, &mut work)?;
        }
        if model_specials && self.ids.add_eos {
            t.emit(&mut out, self.ids.eos)?;
        }
        Ok(out)
    }
}

/// Three separately specified byte transformations. No Unicode folding and
/// no use in the default lossless decode route. Adjacent punctuation and
/// selected apostrophe contractions lose only the indicated ASCII space.
pub(crate) fn reference_cleanup(raw: Vec<u8>) -> Vec<u8> {
    let mut punctuation = Vec::with_capacity(raw.len());
    for (i, &byte) in raw.iter().enumerate() {
        if byte == b' ' && raw.get(i + 1).is_some_and(|c| b"?!.,".contains(c)) {
            continue;
        }
        punctuation.push(byte);
    }
    let mut apostrophe = Vec::with_capacity(punctuation.len());
    let mut i = 0;
    while i < punctuation.len() {
        if punctuation[i..].starts_with(b" ' ") {
            apostrophe.push(b'\'');
            i += 3;
        } else {
            apostrophe.push(punctuation[i]);
            i += 1;
        }
    }
    let mut result = Vec::with_capacity(apostrophe.len());
    for (i, &byte) in apostrophe.iter().enumerate() {
        if byte == b' '
            && [b"'s".as_slice(), b"'m", b"'re", b"'ve"]
                .iter()
                .any(|suffix| apostrophe[i + 1..].starts_with(suffix))
        {
            continue;
        }
        result.push(byte);
    }
    result
}
