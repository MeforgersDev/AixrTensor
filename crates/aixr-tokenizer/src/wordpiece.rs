//! Bounded WordPiece with original UTF-8 byte offsets. Normalization is
//! explicit: Unicode lowercase, optional existing combining-mark removal,
//! whitespace/control cleaning, punctuation and CJK splitting. No claim of
//! Unicode NFD/NFKC or arbitrary Hugging Face normalization pipelines.
use crate::{Error, Limits, Result, TokenId};
use std::{collections::BTreeMap, ops::Range};
use unicode_general_category::{get_general_category, GeneralCategory as C};
#[derive(Clone, Copy, Debug)]
pub struct WordPieceOptions {
    pub lowercase: bool,
    pub strip_combining_marks: bool,
    pub split_cjk: bool,
    pub max_word_chars: usize,
}
impl Default for WordPieceOptions {
    fn default() -> Self {
        Self {
            lowercase: true,
            strip_combining_marks: false,
            split_cjk: true,
            max_word_chars: 100,
        }
    }
}
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct WordPieceToken {
    pub id: TokenId,
    pub bytes: Range<usize>,
}
#[derive(Debug)]
pub struct WordPieceTokenizer {
    vocabulary: Vec<String>,
    ids: BTreeMap<String, TokenId>,
    unknown: TokenId,
    continuation: String,
    options: WordPieceOptions,
    limits: Limits,
}
fn punct(c: char) -> bool {
    c.is_ascii_punctuation()
        || matches!(
            get_general_category(c),
            C::ConnectorPunctuation
                | C::DashPunctuation
                | C::OpenPunctuation
                | C::ClosePunctuation
                | C::InitialPunctuation
                | C::FinalPunctuation
                | C::OtherPunctuation
        )
}
fn cjk(c: char) -> bool {
    matches!(c as u32,0x3400..=0x4DBF|0x4E00..=0x9FFF|0xF900..=0xFAFF|0x20000..=0x2A6DF|0x2A700..=0x2B73F|0x2B740..=0x2B81F|0x2B820..=0x2CEAF|0x2F800..=0x2FA1F)
}
impl WordPieceTokenizer {
    pub fn new(
        vocabulary: Vec<String>,
        unknown: TokenId,
        continuation: String,
        options: WordPieceOptions,
        limits: Limits,
    ) -> Result<Self> {
        if vocabulary.len() > limits.max_vocab
            || vocabulary.len() > u32::MAX as usize
            || unknown as usize >= vocabulary.len()
            || continuation.is_empty()
            || continuation.len() > limits.max_piece_bytes
            || options.max_word_chars == 0
        {
            return Err(Error::Invalid("wordpiece geometry"));
        }
        let mut ids = BTreeMap::new();
        let mut total = 0usize;
        for (i, word) in vocabulary.iter().enumerate() {
            total = crate::checked_add(total, word.len())?;
            if word.is_empty()
                || word.len() > limits.max_piece_bytes
                || total > limits.max_total_vocab_bytes
                || ids.insert(word.clone(), i as TokenId).is_some()
            {
                return Err(Error::Invalid("wordpiece vocabulary"));
            }
        }
        Ok(Self {
            vocabulary,
            ids,
            unknown,
            continuation,
            options,
            limits,
        })
    }
    pub fn len(&self) -> usize {
        self.vocabulary.len()
    }
    pub fn is_empty(&self) -> bool {
        self.vocabulary.is_empty()
    }
    pub fn piece(&self, id: TokenId) -> Result<&str> {
        self.vocabulary
            .get(id as usize)
            .map(String::as_str)
            .ok_or(Error::InvalidId(id))
    }
    pub fn encode(&self, text: &str) -> Result<Vec<WordPieceToken>> {
        if text.len() > self.limits.max_input_bytes {
            return Err(Error::Limit("wordpiece input bytes"));
        }
        let mut word = Vec::new();
        let mut out = Vec::new();
        let mut work = 0usize;
        for (offset, ch) in text.char_indices() {
            self.charge(&mut work, 1)?;
            let end = offset + ch.len_utf8();
            if ch.is_whitespace() {
                self.word(&word, &mut out, &mut work)?;
                word.clear();
                continue;
            }
            if matches!(get_general_category(ch), C::Control | C::Format)
                || matches!(ch, '\0' | '\u{fffd}')
            {
                continue;
            }
            let alone = punct(ch) || (self.options.split_cjk && cjk(ch));
            if alone {
                self.word(&word, &mut out, &mut work)?;
                word.clear();
            }
            let chars = if self.options.lowercase {
                ch.to_lowercase().collect::<Vec<_>>()
            } else {
                vec![ch]
            };
            for normalized in chars {
                self.charge(&mut work, 1)?;
                if self.options.strip_combining_marks
                    && matches!(
                        get_general_category(normalized),
                        C::NonspacingMark | C::SpacingMark | C::EnclosingMark
                    )
                {
                    continue;
                }
                word.push((normalized, offset, end));
            }
            if alone {
                self.word(&word, &mut out, &mut work)?;
                word.clear();
            }
        }
        self.word(&word, &mut out, &mut work)?;
        Ok(out)
    }
    fn charge(&self, work: &mut usize, n: usize) -> Result<()> {
        *work = crate::checked_add(*work, n)?;
        if *work > self.limits.max_work {
            return Err(Error::Limit("wordpiece work"));
        }
        Ok(())
    }
    fn emit(&self, out: &mut Vec<WordPieceToken>, token: WordPieceToken) -> Result<()> {
        if out.len() >= self.limits.max_output_tokens {
            return Err(Error::Limit("wordpiece output tokens"));
        }
        out.push(token);
        Ok(())
    }
    fn word(
        &self,
        chars: &[(char, usize, usize)],
        out: &mut Vec<WordPieceToken>,
        work: &mut usize,
    ) -> Result<()> {
        if chars.is_empty() {
            return Ok(());
        }
        let unknown = WordPieceToken {
            id: self.unknown,
            bytes: chars[0].1..chars[chars.len() - 1].2,
        };
        if chars.len() > self.options.max_word_chars {
            return self.emit(out, unknown);
        }
        let mut at = 0;
        let mut pending = Vec::new();
        while at < chars.len() {
            let mut matched = None;
            for end in (at + 1..=chars.len()).rev() {
                self.charge(work, end - at)?;
                let mut key = if at == 0 {
                    String::new()
                } else {
                    self.continuation.clone()
                };
                for c in &chars[at..end] {
                    key.push(c.0);
                }
                if key.len() > self.limits.max_piece_bytes {
                    continue;
                }
                if let Some(&id) = self.ids.get(&key) {
                    if id != self.unknown {
                        matched = Some((id, end));
                        break;
                    }
                }
            }
            let Some((id, end)) = matched else {
                return self.emit(out, unknown);
            };
            pending.push(WordPieceToken {
                id,
                bytes: chars[at].1..chars[end - 1].2,
            });
            at = end;
        }
        for token in pending {
            self.emit(out, token)?;
        }
        Ok(())
    }
    /// Canonical WordPiece display, not lossless reconstruction.
    pub fn decode(&self, ids: &[TokenId]) -> Result<String> {
        if ids.len() > self.limits.max_output_tokens {
            return Err(Error::Limit("wordpiece output tokens"));
        }
        let mut s = String::new();
        for id in ids {
            let piece = self.piece(*id)?;
            let continuation = piece.strip_prefix(&self.continuation);
            let piece = continuation.unwrap_or(piece);
            let space = usize::from(continuation.is_none() && !s.is_empty());
            let length = crate::checked_add(crate::checked_add(s.len(), space)?, piece.len())?;
            if length > self.limits.max_decoded_bytes {
                return Err(Error::Limit("wordpiece decode bytes"));
            }
            if space != 0 {
                s.push(' ');
            }
            s.push_str(piece);
        }
        Ok(s)
    }
}
