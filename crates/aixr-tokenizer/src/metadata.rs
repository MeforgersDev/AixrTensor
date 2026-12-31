use crate::{Error, Limits, Merge, Piece, Result, Tokenizer};
use aixr_gguf::{Gguf, Value};
fn nibble(b: u8) -> Option<u8> {
    match b {
        b'0'..=b'9' => Some(b - b'0'),
        b'a'..=b'f' => Some(b - b'a' + 10),
        _ => None,
    }
}
/// Custom metadata dialect. Only tokenizer metadata keys under
/// aixr.tokenizer.* are permitted. Other model metadata is ignored.
/// Pieces are canonical lowercase hex for normal tokens and empty strings
/// for special IDs; labels and IDs are given by parallel arrays.
pub fn from_gguf(g: &Gguf<'_>, limits: Limits) -> Result<Tokenizer> {
    const KEYS: &[&str] = &[
        "aixr.tokenizer.model",
        "aixr.tokenizer.pieces_hex",
        "aixr.tokenizer.special_ids",
        "aixr.tokenizer.special_labels",
        "aixr.tokenizer.merges",
    ];
    for &key in g.metadata.keys() {
        if key.starts_with("aixr.tokenizer.") && !KEYS.contains(&key) {
            return Err(Error::Metadata("unknown tokenizer key"));
        }
    }
    if g.metadata.get(KEYS[0]) != Some(&Value::String("aixr-byte-bpe-v1")) {
        return Err(Error::Metadata(KEYS[0]));
    }
    let array = |key: &'static str, tag| match g.metadata.get(key) {
        Some(Value::Array { kind, items }) if *kind == tag => Ok(items.as_slice()),
        _ => Err(Error::Metadata(key)),
    };
    let pieces = array(KEYS[1], 8)?;
    let ids = array(KEYS[2], 4)?;
    let labels = array(KEYS[3], 8)?;
    let raw_merges = array(KEYS[4], 4)?;
    if pieces.len() > limits.max_vocab
        || ids.len() > limits.max_vocab
        || labels.len() > limits.max_vocab
        || raw_merges.len() / 3 > limits.max_merges
    {
        return Err(Error::Limit("metadata count"));
    }
    if ids.len() != labels.len() || !raw_merges.len().is_multiple_of(3) {
        return Err(Error::Metadata("parallel array length"));
    }
    let mut specials = std::collections::BTreeMap::new();
    for (id, label) in ids.iter().zip(labels) {
        let (Value::U32(id), Value::String(label)) = (id, label) else {
            return Err(Error::Metadata("special types"));
        };
        if *id as usize >= pieces.len() || specials.insert(*id as usize, *label).is_some() {
            return Err(Error::Metadata("special id"));
        }
    }
    let mut out = Vec::new();
    out.try_reserve_exact(pieces.len())
        .map_err(|_| Error::Allocation)?;
    let mut total = 0usize;
    for (id, piece) in pieces.iter().enumerate() {
        let Value::String(hex) = piece else {
            return Err(Error::Metadata(KEYS[1]));
        };
        let decoded_len = specials.get(&id).map_or(hex.len() / 2, |s| s.len());
        if decoded_len > limits.max_piece_bytes {
            return Err(Error::Limit("piece bytes"));
        }
        total = total.checked_add(decoded_len).ok_or(Error::Overflow)?;
        if total > limits.max_total_vocab_bytes {
            return Err(Error::Limit("vocabulary bytes"));
        }
        if let Some(&label) = specials.get(&id) {
            if !hex.is_empty() {
                return Err(Error::Metadata("special payload"));
            }
            out.push(Piece::Special(label.to_owned()));
        } else {
            if hex.is_empty() || !hex.len().is_multiple_of(2) {
                return Err(Error::Metadata("hex length"));
            }
            let mut bytes = Vec::new();
            bytes
                .try_reserve_exact(decoded_len)
                .map_err(|_| Error::Allocation)?;
            for pair in hex.as_bytes().as_chunks::<2>().0 {
                let high = nibble(pair[0]).ok_or(Error::Metadata("hex digit"))?;
                let low = nibble(pair[1]).ok_or(Error::Metadata("hex digit"))?;
                bytes.push(high * 16 + low);
            }
            out.push(Piece::Bytes(bytes));
        }
    }
    let mut merges = Vec::new();
    merges
        .try_reserve_exact(raw_merges.len() / 3)
        .map_err(|_| Error::Allocation)?;
    for [a, b, c] in raw_merges.as_chunks::<3>().0 {
        let (Value::U32(left), Value::U32(right), Value::U32(result)) = (a, b, c) else {
            return Err(Error::Metadata(KEYS[4]));
        };
        merges.push(Merge {
            left: *left,
            right: *right,
            result: *result,
        });
    }
    Tokenizer::new(out, &merges, limits)
}
