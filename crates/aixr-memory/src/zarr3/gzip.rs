//! Bounded RFC1951/1952 gzip member codec. Decoder handles stored, fixed and
//! dynamic Huffman blocks. Encoder uses fixed Huffman LZ77 with bounded search
//! or stored blocks; no external compressor or subprocess in runtime.
use super::{Error, Result};

pub(crate) fn crc32(bytes: &[u8], poly: u32) -> u32 {
    let mut crc = u32::MAX;
    for &b in bytes {
        crc ^= b as u32;
        for _ in 0..8 {
            crc = (crc >> 1) ^ (poly & 0u32.wrapping_sub(crc & 1));
        }
    }
    !crc
}
const CRC32: u32 = 0xedb88320;
pub(crate) const CRC32C: u32 = 0x82f63b78;
const LENGTH_BASE: [usize; 29] = [
    3, 4, 5, 6, 7, 8, 9, 10, 11, 13, 15, 17, 19, 23, 27, 31, 35, 43, 51, 59, 67, 83, 99, 115, 131,
    163, 195, 227, 258,
];
const LENGTH_EXTRA: [u8; 29] = [
    0, 0, 0, 0, 0, 0, 0, 0, 1, 1, 1, 1, 2, 2, 2, 2, 3, 3, 3, 3, 4, 4, 4, 4, 5, 5, 5, 5, 0,
];
const DIST_BASE: [usize; 30] = [
    1, 2, 3, 4, 5, 7, 9, 13, 17, 25, 33, 49, 65, 97, 129, 193, 257, 385, 513, 769, 1025, 1537,
    2049, 3073, 4097, 6145, 8193, 12289, 16385, 24577,
];
const DIST_EXTRA: [u8; 30] = [
    0, 0, 0, 0, 1, 1, 2, 2, 3, 3, 4, 4, 5, 5, 6, 6, 7, 7, 8, 8, 9, 9, 10, 10, 11, 11, 12, 12, 13,
    13,
];

struct Reader<'a> {
    data: &'a [u8],
    bit: usize,
}
impl<'a> Reader<'a> {
    fn new(data: &'a [u8]) -> Self {
        Self { data, bit: 0 }
    }
    fn bits(&mut self, n: u8) -> Result<u32> {
        if n > 24
            || self
                .bit
                .checked_add(n as usize)
                .is_none_or(|p| p > self.data.len().saturating_mul(8))
        {
            return Err(Error::Corrupt("truncated deflate bits"));
        }
        let mut value = 0u32;
        for i in 0..n {
            value |= (((self.data[self.bit / 8] >> (self.bit % 8)) & 1) as u32) << i;
            self.bit += 1;
        }
        Ok(value)
    }
    fn align(&mut self) {
        self.bit = self.bit.div_ceil(8) * 8;
    }
    fn consumed(&self) -> usize {
        self.bit.div_ceil(8)
    }
    fn stored(&mut self) -> Result<&'a [u8]> {
        self.align();
        let len = self.bits(16)? as usize;
        if (self.bits(16)? as u16) != !(len as u16) {
            return Err(Error::Corrupt("stored block length"));
        }
        let start = self.bit / 8;
        let end = start
            .checked_add(len)
            .ok_or(Error::Limit("stored length"))?;
        let bytes = self
            .data
            .get(start..end)
            .ok_or(Error::Corrupt("truncated stored block"))?;
        self.bit = end * 8;
        Ok(bytes)
    }
}
struct Writer {
    data: Vec<u8>,
    bit: u8,
    max: usize,
}
impl Writer {
    fn new(max: usize) -> Self {
        Self {
            data: Vec::new(),
            bit: 0,
            max,
        }
    }
    fn bits(&mut self, value: u32, n: u8) -> Result<()> {
        for i in 0..n {
            if self.bit == 0 {
                if self.data.len() >= self.max {
                    return Err(Error::Limit("gzip encoded bytes"));
                }
                self.data.push(0);
            }
            let last = self.data.last_mut().unwrap();
            *last |= (((value >> i) & 1) as u8) << self.bit;
            self.bit = (self.bit + 1) % 8;
        }
        Ok(())
    }
    fn align(&mut self) {
        self.bit = 0;
    }
    fn append(&mut self, bytes: &[u8]) -> Result<()> {
        if self.bit != 0 {
            return Err(Error::Invalid("unaligned writer"));
        }
        if bytes.len() > self.max - self.data.len() {
            return Err(Error::Limit("gzip encoded bytes"));
        }
        self.data.extend_from_slice(bytes);
        Ok(())
    }
}
#[derive(Clone)]
struct Huffman {
    counts: [u16; 16],
    first: [u16; 16],
    starts: [usize; 16],
    symbols: Vec<u16>,
    codes: Vec<(u16, u8)>,
}
impl Huffman {
    fn new(lengths: &[u8]) -> Result<Self> {
        let mut counts = [0u16; 16];
        for &len in lengths {
            if len > 15 {
                return Err(Error::Corrupt("Huffman code length"));
            }
            if len > 0 {
                counts[len as usize] += 1;
            }
        }
        let mut available = 1i32;
        for &count in &counts[1..] {
            available = available * 2 - count as i32;
            if available < 0 {
                return Err(Error::Corrupt("oversubscribed Huffman tree"));
            }
        }
        // Incomplete trees can represent e.g. a single distance symbol. Any
        // unmatched code is rejected on decode, never indexed unchecked.
        let mut first = [0u16; 16];
        let mut starts = [0usize; 16];
        for n in 1..16 {
            first[n] = (first[n - 1] + counts[n - 1]) << 1;
            starts[n] = starts[n - 1] + counts[n - 1] as usize;
        }
        let mut symbols = vec![0; starts[15] + counts[15] as usize];
        let mut places = starts;
        let mut next = first;
        let mut codes = vec![(0, 0); lengths.len()];
        for (symbol, &len) in lengths.iter().enumerate() {
            if len == 0 {
                continue;
            }
            let n = len as usize;
            symbols[places[n]] = symbol as u16;
            places[n] += 1;
            codes[symbol] = (next[n].reverse_bits() >> (16 - len), len);
            next[n] += 1;
        }
        Ok(Self {
            counts,
            first,
            starts,
            symbols,
            codes,
        })
    }
    fn decode(&self, r: &mut Reader<'_>) -> Result<usize> {
        let mut code = 0u16;
        for len in 1..16 {
            code = (code << 1) | r.bits(1)? as u16;
            if code >= self.first[len] {
                let offset = code - self.first[len];
                if offset < self.counts[len] {
                    return Ok(self.symbols[self.starts[len] + offset as usize] as usize);
                }
            }
        }
        Err(Error::Corrupt("invalid Huffman code"))
    }
    fn encode(&self, symbol: usize, w: &mut Writer) -> Result<()> {
        let &(code, len) = self
            .codes
            .get(symbol)
            .ok_or(Error::Invalid("Huffman symbol"))?;
        if len == 0 {
            return Err(Error::Invalid("Huffman symbol absent"));
        }
        w.bits(code as u32, len)
    }
}
fn fixed() -> Result<(Huffman, Huffman)> {
    let mut lit = [8u8; 288];
    lit[144..256].fill(9);
    lit[256..280].fill(7);
    Ok((Huffman::new(&lit)?, Huffman::new(&[5; 32])?))
}
fn dynamic(r: &mut Reader<'_>) -> Result<(Huffman, Huffman)> {
    let hlit = r.bits(5)? as usize + 257;
    let hdist = r.bits(5)? as usize + 1;
    let hclen = r.bits(4)? as usize + 4;
    if hlit > 286 || hdist > 32 {
        return Err(Error::Corrupt("dynamic tree size"));
    }
    const ORDER: [usize; 19] = [
        16, 17, 18, 0, 8, 7, 9, 6, 10, 5, 11, 4, 12, 3, 13, 2, 14, 1, 15,
    ];
    let mut code_lengths = [0u8; 19];
    for &i in &ORDER[..hclen] {
        code_lengths[i] = r.bits(3)? as u8;
    }
    let tree = Huffman::new(&code_lengths)?;
    let needed = hlit + hdist;
    let mut lengths = Vec::with_capacity(needed);
    while lengths.len() < needed {
        let symbol = tree.decode(r)?;
        let (value, count) = match symbol {
            0..=15 => (symbol as u8, 1),
            16 => (
                *lengths
                    .last()
                    .ok_or(Error::Corrupt("repeat without code"))?,
                r.bits(2)? as usize + 3,
            ),
            17 => (0, r.bits(3)? as usize + 3),
            18 => (0, r.bits(7)? as usize + 11),
            _ => return Err(Error::Corrupt("code length symbol")),
        };
        if count > needed - lengths.len() {
            return Err(Error::Corrupt("Huffman repeat limit"));
        }
        lengths.resize(lengths.len() + count, value);
    }
    if lengths[256] == 0 {
        return Err(Error::Corrupt("missing end-of-block code"));
    }
    Ok((
        Huffman::new(&lengths[..hlit])?,
        Huffman::new(&lengths[hlit..])?,
    ))
}
fn decode_deflate(data: &[u8], limit: usize, window: usize) -> Result<(Vec<u8>, usize)> {
    let mut reader = Reader::new(data);
    let mut out = Vec::new();
    loop {
        let final_block = reader.bits(1)? != 0;
        let mode = reader.bits(2)?;
        if mode == 0 {
            let stored = reader.stored()?;
            if stored.len() > limit.saturating_sub(out.len()) {
                return Err(Error::Limit("gzip decoded bytes"));
            }
            out.try_reserve(stored.len())
                .map_err(|_| Error::Limit("deflate output allocation"))?;
            out.extend_from_slice(stored);
        } else {
            let (lit, dist) = match mode {
                1 => fixed()?,
                2 => dynamic(&mut reader)?,
                _ => return Err(Error::Corrupt("reserved deflate block")),
            };
            loop {
                match lit.decode(&mut reader)? {
                    byte @ 0..=255 => {
                        if out.len() >= limit {
                            return Err(Error::Limit("gzip decoded bytes"));
                        }
                        out.try_reserve(1)
                            .map_err(|_| Error::Limit("deflate output allocation"))?;
                        out.push(byte as u8);
                    }
                    256 => break,
                    symbol @ 257..=285 => {
                        let n = symbol - 257;
                        let len = LENGTH_BASE[n] + reader.bits(LENGTH_EXTRA[n])? as usize;
                        let d = dist.decode(&mut reader)?;
                        if d >= 30 {
                            return Err(Error::Corrupt("distance symbol"));
                        }
                        let distance = DIST_BASE[d] + reader.bits(DIST_EXTRA[d])? as usize;
                        if distance > out.len() || distance > window {
                            return Err(Error::Corrupt("deflate backreference"));
                        }
                        if len > limit.saturating_sub(out.len()) {
                            return Err(Error::Limit("gzip decoded bytes"));
                        }
                        out.try_reserve(len)
                            .map_err(|_| Error::Limit("deflate output allocation"))?;
                        for _ in 0..len {
                            let byte = out[out.len() - distance];
                            out.push(byte);
                        }
                    }
                    _ => return Err(Error::Corrupt("literal/length symbol")),
                }
            }
        }
        if final_block {
            return Ok((out, reader.consumed()));
        }
    }
}
fn stored_encode(data: &[u8], limit: usize) -> Result<Vec<u8>> {
    let mut w = Writer::new(limit);
    if data.is_empty() {
        w.bits(1, 1)?;
        w.bits(0, 2)?;
        w.align();
        w.append(&[0, 0, 255, 255])?;
    }
    let chunks = data.chunks(65535);
    let count = chunks.len();
    for (i, bytes) in chunks.enumerate() {
        w.bits(u32::from(i + 1 == count), 1)?;
        w.bits(0, 2)?;
        w.align();
        let len = bytes.len() as u16;
        w.append(&len.to_le_bytes())?;
        w.append(&(!len).to_le_bytes())?;
        w.append(bytes)?;
    }
    Ok(w.data)
}
fn hash3(data: &[u8], position: usize) -> usize {
    ((data[position] as usize * 251 + data[position + 1] as usize) * 251
        + data[position + 2] as usize)
        & 65535
}
fn fixed_encode(data: &[u8], level: u8, limit: usize) -> Result<Vec<u8>> {
    let mut w = Writer::new(limit);
    w.bits(1, 1)?;
    w.bits(1, 2)?;
    let (lit, dist) = fixed()?;
    // Input limits also bound match-chain memory. Only previous window
    // candidates are retained; depth grows modestly with requested level.
    let mut heads = vec![usize::MAX; 65536];
    let mut prev = vec![usize::MAX; 32768];
    let mut pos = 0usize;
    while pos < data.len() {
        let mut best_len = 0;
        let mut best_distance = 0;
        if pos + 2 < data.len() {
            let h = hash3(data, pos);
            let mut candidate = heads[h];
            for _ in 0..(1usize << level.min(6)) {
                if candidate == usize::MAX || candidate >= pos || pos - candidate > 32768 {
                    break;
                }
                let max = (data.len() - pos).min(258);
                let mut n = 0;
                while n < max && data[candidate + n] == data[pos + n] {
                    n += 1;
                }
                if n >= 3 && n > best_len {
                    best_len = n;
                    best_distance = pos - candidate;
                    if n == max {
                        break;
                    }
                }
                let next = prev[candidate % 32768];
                if next >= candidate {
                    break;
                }
                candidate = next;
            }
        }
        let advance = if best_len >= 3 {
            let index = if best_len == 258 {
                28
            } else {
                LENGTH_BASE[..28].partition_point(|n| *n <= best_len) - 1
            };
            lit.encode(index + 257, &mut w)?;
            w.bits((best_len - LENGTH_BASE[index]) as u32, LENGTH_EXTRA[index])?;
            let d = DIST_BASE.partition_point(|n| *n <= best_distance) - 1;
            dist.encode(d, &mut w)?;
            w.bits((best_distance - DIST_BASE[d]) as u32, DIST_EXTRA[d])?;
            best_len
        } else {
            lit.encode(data[pos] as usize, &mut w)?;
            1
        };
        for p in pos..pos + advance {
            if p + 2 < data.len() {
                let h = hash3(data, p);
                prev[p % 32768] = heads[h];
                heads[h] = p;
            }
        }
        pos += advance;
    }
    lit.encode(256, &mut w)?;
    Ok(w.data)
}
pub(crate) fn gzip_encode(data: &[u8], level: u8, max: usize) -> Result<Vec<u8>> {
    if level > 9 || data.len() > u32::MAX as usize {
        return Err(Error::Invalid("gzip level or size"));
    }
    let limit = max
        .checked_sub(18)
        .ok_or(Error::Limit("gzip encoded bytes"))?;
    let stored = stored_encode(data, limit);
    let deflate = if level == 0 {
        stored?
    } else {
        let compressed = fixed_encode(data, level, limit);
        match (stored, compressed) {
            (Ok(a), Ok(b)) => {
                if b.len() < a.len() {
                    b
                } else {
                    a
                }
            }
            (Ok(a), Err(_)) => a,
            (Err(_), Ok(b)) => b,
            (Err(e), Err(_)) => return Err(e),
        }
    };
    let mut out = Vec::with_capacity(deflate.len() + 18);
    out.extend_from_slice(&[0x1f, 0x8b, 8, 0, 0, 0, 0, 0, 0, 255]);
    out.extend_from_slice(&deflate);
    out.extend_from_slice(&crc32(data, CRC32).to_le_bytes());
    out.extend_from_slice(&(data.len() as u32).to_le_bytes());
    Ok(out)
}
pub(crate) fn gzip_decode(data: &[u8], limit: usize) -> Result<Vec<u8>> {
    if data.len() < 18 || data[..3] != [0x1f, 0x8b, 8] || data[3] & 0xe0 != 0 {
        return Err(Error::Corrupt("gzip header"));
    }
    let flags = data[3];
    let trailer = data.len() - 8;
    let mut pos = 10;
    if flags & 4 != 0 {
        let len_bytes = data
            .get(pos..pos + 2)
            .ok_or(Error::Corrupt("gzip extra header"))?;
        let len = u16::from_le_bytes(len_bytes.try_into().unwrap()) as usize;
        pos = pos
            .checked_add(2 + len)
            .ok_or(Error::Limit("gzip header"))?;
        if pos > trailer {
            return Err(Error::Corrupt("gzip extra header"));
        }
    }
    for flag in [8u8, 16] {
        if flags & flag != 0 {
            let tail = data
                .get(pos..trailer)
                .ok_or(Error::Corrupt("gzip optional header"))?;
            let n = tail
                .iter()
                .position(|&b| b == 0)
                .ok_or(Error::Corrupt("gzip optional header"))?;
            pos += n + 1;
        }
    }
    if flags & 2 != 0 {
        if pos + 2 > trailer {
            return Err(Error::Corrupt("gzip header CRC"));
        }
        let expected = u16::from_le_bytes(data[pos..pos + 2].try_into().unwrap());
        if crc32(&data[..pos], CRC32) as u16 != expected {
            return Err(Error::Corrupt("gzip header CRC"));
        }
        pos += 2;
    }
    let payload = data
        .get(pos..trailer)
        .ok_or(Error::Corrupt("gzip payload"))?;
    let (out, consumed) = decode_deflate(payload, limit, 32768)?;
    if consumed != payload.len()
        || crc32(&out, CRC32) != u32::from_le_bytes(data[trailer..trailer + 4].try_into().unwrap())
        || out.len() as u32 != u32::from_le_bytes(data[trailer + 4..].try_into().unwrap())
    {
        return Err(Error::Corrupt(
            "gzip trailing bytes, checksum or decoded size",
        ));
    }
    Ok(out)
}

/// Decode exactly one RFC1950 zlib stream with bounded RFC1951 output.
/// Preset dictionaries are unsupported; CMF/CINFO window and Adler-32
/// are independently validated. No trailing members or bytes accepted.
pub fn zlib_decode(data: &[u8], limit: usize) -> Result<Vec<u8>> {
    if data.len() < 6 {
        return Err(Error::Corrupt("zlib header"));
    }
    let cmf = data[0];
    let flg = data[1];
    if cmf & 15 != 8
        || cmf >> 4 > 7
        || !(u16::from(cmf) * 256 + u16::from(flg)).is_multiple_of(31)
        || flg & 32 != 0
    {
        return Err(Error::Corrupt("zlib compression method/window/dictionary"));
    }
    let window = 1usize << (usize::from(cmf >> 4) + 8);
    let trailer = data.len() - 4;
    let payload = &data[2..trailer];
    let (out, consumed) = decode_deflate(payload, limit, window)?;
    let (mut s1, mut s2) = (1u32, 0u32);
    for &byte in &out {
        s1 = (s1 + u32::from(byte)) % 65521;
        s2 = (s2 + s1) % 65521;
    }
    if consumed != payload.len()
        || (s2 << 16 | s1) != u32::from_be_bytes(data[trailer..].try_into().unwrap())
    {
        return Err(Error::Corrupt("zlib checksum or trailing bytes"));
    }
    Ok(out)
}

#[cfg(test)]
mod zlib_tests {
    use super::*;
    fn envelope(cmf: u8, payload: &[u8], raw: &[u8]) -> Vec<u8> {
        let flg = ((31 - (u16::from(cmf) * 256) % 31) % 31) as u8;
        let mut b = vec![cmf, flg];
        b.extend_from_slice(payload);
        let a = (1 + raw.iter().map(|&v| u64::from(v)).sum::<u64>()) % 65521;
        let c = (raw.len() as u64
            + raw
                .iter()
                .enumerate()
                .map(|(i, &v)| (raw.len() - i) as u64 * u64::from(v))
                .sum::<u64>())
            % 65521;
        b.extend_from_slice(&((c as u32) << 16 | a as u32).to_be_bytes());
        b
    }
    #[test]
    fn zlib_declared_window_and_exact_stream() {
        let mut raw: Vec<u8> = (0..300).map(|i| (i * 19) as u8).collect();
        let (lit, dist) = fixed().unwrap();
        let mut writer = Writer::new(2048);
        writer.bits(1, 1).unwrap();
        writer.bits(1, 2).unwrap();
        for &v in &raw {
            lit.encode(usize::from(v), &mut writer).unwrap();
        }
        // length 3, distance 300 > 256 declared window.
        lit.encode(257, &mut writer).unwrap();
        dist.encode(16, &mut writer).unwrap();
        writer.bits(43, 7).unwrap();
        lit.encode(256, &mut writer).unwrap();
        writer.align();
        raw.extend_from_slice(&[0, 19, 38]);
        let valid = envelope(0x78, &writer.data, &raw);
        assert_eq!(zlib_decode(&valid, 303).unwrap(), raw);
        assert!(zlib_decode(&valid, 302).is_err());
        assert!(zlib_decode(&envelope(0x08, &writer.data, &raw), 303).is_err());
        let mut trailing = valid.clone();
        trailing.insert(trailing.len() - 4, 0);
        assert!(zlib_decode(&trailing, 303).is_err());
        let mut bad = valid;
        bad[1] ^= 1;
        assert!(zlib_decode(&bad, 303).is_err());
    }
}
