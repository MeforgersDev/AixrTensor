//! Native text-to-embedding composition. The WordPiece vocabulary and
//! normalizer are explicit; the BERT encoder owns no tokenizer assumptions.
use crate::{Error, Result};
use aixr_compact_decoder::bert::{BertModel, BertOutput, BertPooling};
use aixr_tokenizer::{TokenId, WordPieceTokenizer};
use std::ops::Range;
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct TextOffset {
    pub sequence: usize,
    pub bytes: Range<usize>,
}
#[derive(Debug)]
pub struct TextEmbedding {
    pub token_ids: Vec<TokenId>,
    pub token_types: Vec<usize>,
    pub offsets: Vec<Option<TextOffset>>,
    pub encoder: BertOutput,
}
pub struct BertTextEncoder<'a> {
    model: BertModel<'a>,
    tokenizer: WordPieceTokenizer,
    cls: TokenId,
    sep: TokenId,
    max_tokens: usize,
}
impl<'a> BertTextEncoder<'a> {
    pub fn new(
        model: BertModel<'a>,
        tokenizer: WordPieceTokenizer,
        cls: TokenId,
        sep: TokenId,
        max_tokens: usize,
    ) -> Result<Self> {
        if model.config().vocab != tokenizer.len() {
            return Err(Error::VocabMismatch);
        }
        if cls == sep || tokenizer.piece(cls)? != "[CLS]" || tokenizer.piece(sep)? != "[SEP]" {
            return Err(Error::Metadata("BERT text special IDs"));
        }
        if max_tokens < 2 || max_tokens > model.config().max_positions {
            return Err(Error::Limit("BERT text max tokens"));
        }
        Ok(Self {
            model,
            tokenizer,
            cls,
            sep,
            max_tokens,
        })
    }
    pub fn encode(
        &self,
        text: &str,
        pooling: BertPooling,
        normalize: bool,
    ) -> Result<TextEmbedding> {
        self.encode_pair(text, None, pooling, normalize)
    }
    /// Encode [CLS] text [SEP], optionally sentence B [SEP] with token type 1.
    /// No implicit truncation. Original offsets are per input string.
    pub fn encode_pair(
        &self,
        first: &str,
        second: Option<&str>,
        pooling: BertPooling,
        normalize: bool,
    ) -> Result<TextEmbedding> {
        if second.is_some() && self.model.config().type_vocab < 2 {
            return Err(Error::Metadata("BERT text pair type vocabulary"));
        }
        let mut token_ids = vec![self.cls];
        let mut token_types = vec![0];
        let mut offsets = vec![None];
        for (sequence, text) in [Some(first), second].into_iter().enumerate() {
            let Some(text) = text else {
                continue;
            };
            let pieces = self.tokenizer.encode(text)?;
            let total = token_ids
                .len()
                .checked_add(pieces.len())
                .and_then(|x| x.checked_add(1))
                .ok_or(Error::Overflow)?;
            if total > self.max_tokens {
                return Err(Error::Limit("BERT text max tokens"));
            }
            for p in pieces {
                if p.id == self.cls || p.id == self.sep {
                    return Err(Error::Metadata("BERT text special injection"));
                }
                token_ids.push(p.id);
                token_types.push(sequence);
                offsets.push(Some(TextOffset {
                    sequence,
                    bytes: p.bytes,
                }));
            }
            token_ids.push(self.sep);
            token_types.push(sequence);
            offsets.push(None);
        }
        let tokens = token_ids.iter().map(|&v| v as usize).collect::<Vec<_>>();
        let encoder = self.model.encode(
            &tokens,
            &token_types,
            &vec![true; tokens.len()],
            pooling,
            normalize,
        )?;
        Ok(TextEmbedding {
            token_ids,
            token_types,
            offsets,
            encoder,
        })
    }
}
