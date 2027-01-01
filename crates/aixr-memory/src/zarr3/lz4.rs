//! Pure Rust Numcodecs LZ4 block codec (4-byte LE uncompressed size).
//! Raw LZ4 sequences follow the public block format: 4-bit literal/match
//! lengths, extension bytes, 16-bit backward offsets and terminal literals.
use super::{Error, Result};
const MIN_MATCH: usize = 4;
const LAST_LITERALS: usize = 5;
const LAST_MATCH_START: usize = 12;
const HASH_SLOTS: usize = 1 << 16;
pub(crate) fn validate(acceleration: u32) -> Result<()> {
    if !(1..=65537).contains(&acceleration) {
        return Err(Error::Invalid("LZ4 acceleration"));
    }
    Ok(())
}
fn extend_length(out: &mut Vec<u8>, mut n: usize) {
    while n >= 255 {
        out.push(255);
        n -= 255;
    }
    out.push(n as u8);
}
fn emit(out: &mut Vec<u8>, literal: &[u8], matched: Option<(usize, usize)>) {
    let match_code = matched.map_or(0, |(n, _)| n - MIN_MATCH);
    out.push(((literal.len().min(15) as u8) << 4) | match_code.min(15) as u8);
    if literal.len() >= 15 {
        extend_length(out, literal.len() - 15);
    }
    out.extend_from_slice(literal);
    if let Some((_, offset)) = matched {
        out.extend_from_slice(&(offset as u16).to_le_bytes());
        if match_code >= 15 {
            extend_length(out, match_code - 15);
        }
    }
}
fn hash(data: &[u8], i: usize) -> usize {
    let word = u32::from_le_bytes(data[i..i + 4].try_into().expect("checked hash extent"));
    (word.wrapping_mul(0x9e3779b1) >> 16) as usize
}
pub(crate) fn encode(data: &[u8], acceleration: u32, cap: usize) -> Result<Vec<u8>> {
    validate(acceleration)?;
    let n = data.len();
    let header = u32::try_from(n).map_err(|_| Error::Limit("LZ4 chunk size"))?;
    let upper = n
        .checked_add(n / 255)
        .and_then(|x| x.checked_add(20))
        .ok_or(Error::Limit("LZ4 encoded bound"))?;
    if upper > 256 << 20 {
        return Err(Error::Limit("LZ4 temporary output"));
    }
    let mut out = Vec::new();
    out.try_reserve_exact(upper)
        .map_err(|_| Error::Limit("LZ4 output allocation"))?;
    out.extend_from_slice(&header.to_le_bytes());
    let mut table = vec![u32::MAX; HASH_SLOTS];
    let (mut anchor, mut i) = (0usize, 0usize);
    while n - i >= LAST_MATCH_START {
        let h = hash(data, i);
        let previous = table[h] as usize;
        table[h] = i as u32;
        if previous < i
            && i - previous <= u16::MAX as usize
            && data[previous..previous + 4] == data[i..i + 4]
        {
            let mut length = MIN_MATCH;
            let bound = n - i - LAST_LITERALS;
            while length < bound && data[previous + length] == data[i + length] {
                length += 1;
            }
            emit(&mut out, &data[anchor..i], Some((length, i - previous)));
            i += length;
            anchor = i;
            // Seed just before the match boundary for the next candidate.
            // Avoid an O(match length) table update on long repeated data.
            if i >= 2 && n - i >= LAST_MATCH_START {
                table[hash(data, i - 2)] = (i - 2) as u32;
            }
        } else {
            i = i.saturating_add(acceleration as usize).min(n);
        }
    }
    emit(&mut out, &data[anchor..], None);
    if out.len() > cap {
        return Err(Error::Limit("LZ4 encoded bytes"));
    }
    Ok(out)
}
fn length(data: &[u8], pos: &mut usize, initial: usize) -> Result<usize> {
    if initial != 15 {
        return Ok(initial);
    }
    let mut n = initial;
    loop {
        let b = *data
            .get(*pos)
            .ok_or(Error::Corrupt("LZ4 truncated length"))?;
        *pos += 1;
        n = n
            .checked_add(b as usize)
            .ok_or(Error::Limit("LZ4 length overflow"))?;
        if b != 255 {
            return Ok(n);
        }
    }
}
pub(crate) fn decode(encoded: &[u8], expected: usize) -> Result<Vec<u8>> {
    if encoded.len() < 5 {
        return Err(Error::Corrupt("LZ4 size header"));
    }
    let n = u32::from_le_bytes(encoded[..4].try_into().unwrap()) as usize;
    if n != expected {
        return Err(Error::Corrupt("LZ4 declared size mismatch"));
    }
    let mut out = Vec::new();
    out.try_reserve_exact(expected)
        .map_err(|_| Error::Limit("LZ4 decode allocation"))?;
    let (mut p, mut last_match) = (4usize, None);
    loop {
        let token = *encoded
            .get(p)
            .ok_or(Error::Corrupt("LZ4 missing terminal sequence"))?;
        p += 1;
        let n = length(encoded, &mut p, (token >> 4) as usize)?;
        let end = p.checked_add(n).ok_or(Error::Limit("LZ4 literal extent"))?;
        if end > encoded.len() || n > expected - out.len() {
            return Err(Error::Corrupt("LZ4 literal bounds"));
        }
        out.extend_from_slice(&encoded[p..end]);
        p = end;
        if p == encoded.len() {
            if out.len() != expected
                || last_match.is_some_and(|start: usize| {
                    expected - start < LAST_MATCH_START || n < LAST_LITERALS
                })
            {
                return Err(Error::Corrupt("LZ4 terminal bounds"));
            }
            return Ok(out);
        }
        let offset = u16::from_le_bytes(
            encoded
                .get(p..p + 2)
                .ok_or(Error::Corrupt("LZ4 truncated offset"))?
                .try_into()
                .unwrap(),
        ) as usize;
        p += 2;
        if offset == 0 || offset > out.len() {
            return Err(Error::Corrupt("LZ4 invalid backward offset"));
        }
        let matched = length(encoded, &mut p, (token & 15) as usize)?
            .checked_add(MIN_MATCH)
            .ok_or(Error::Limit("LZ4 match extent"))?;
        if matched > expected - out.len() {
            return Err(Error::Corrupt("LZ4 match output bounds"));
        }
        last_match = Some(out.len());
        for _ in 0..matched {
            let x = out[out.len() - offset];
            out.push(x);
        }
    }
}
