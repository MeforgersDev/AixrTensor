//! Zarr v3 Blosc version-2 container for LZ4/LZ4HC and Zstandard blocks.
//! Original checked Rust container and shuffle implementation; no C runtime
//! dependency. LZ4 and Zstd primitive codecs are provided by sibling modules.
use super::{lz4, zstd, Error, Result};

const HEADER: usize = 16;
const DONT_SPLIT: u8 = 0x10;
const MEMCOPY: u8 = 2;
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Shuffle {
    None,
    Byte,
    Bit,
}
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Format {
    Lz4,
    Lz4Hc,
    Zstd,
}
#[derive(Clone, Copy, Debug)]
pub(crate) struct Options {
    pub typesize: u8,
    pub level: u8,
    pub blocksize: usize,
    pub shuffle: Shuffle,
    pub format: Format,
}
impl Options {
    pub fn validate(self) -> Result<()> {
        if self.typesize == 0 || self.level > 9 || self.blocksize > 256 << 20 {
            return Err(Error::Invalid("Blosc configuration"));
        }
        Ok(())
    }
    fn format_code(self) -> u8 {
        match self.format {
            Format::Lz4 | Format::Lz4Hc => 1,
            Format::Zstd => 4,
        }
    }
    fn shuffle_flag(self) -> u8 {
        match self.shuffle {
            Shuffle::None => 0,
            Shuffle::Byte => 1,
            Shuffle::Bit => 4,
        }
    }
}
fn word(x: &[u8], offset: usize) -> Result<usize> {
    let end = offset
        .checked_add(4)
        .ok_or(Error::Limit("Blosc header offset"))?;
    Ok(u32::from_le_bytes(
        x.get(offset..end)
            .ok_or(Error::Corrupt("Blosc truncated word"))?
            .try_into()
            .unwrap(),
    ) as usize)
}
fn set_word(out: &mut [u8], offset: usize, value: usize) -> Result<()> {
    let value = u32::try_from(value).map_err(|_| Error::Limit("Blosc word"))?;
    let end = offset
        .checked_add(4)
        .ok_or(Error::Limit("Blosc word offset"))?;
    out.get_mut(offset..end)
        .ok_or(Error::Corrupt("Blosc output word"))?
        .copy_from_slice(&value.to_le_bytes());
    Ok(())
}
/// Byte transpose or 8-bit plane transpose with a preserved trailing partial
/// element. Format v2 skips bitshuffle for non-multiple-of-eight elements.
fn shuffle(data: &[u8], width: usize, mode: Shuffle, inverse: bool) -> Vec<u8> {
    let elements = data.len() / width;
    if mode == Shuffle::None
        || mode == Shuffle::Byte && width == 1
        || mode == Shuffle::Bit && !elements.is_multiple_of(8)
    {
        return data.to_vec();
    }
    let mut out = vec![0; data.len()];
    let used = elements * width;
    if mode == Shuffle::Byte {
        for item in 0..elements {
            for byte in 0..width {
                let plain = item * width + byte;
                let packed = byte * elements + item;
                if inverse {
                    out[plain] = data[packed];
                } else {
                    out[packed] = data[plain];
                }
            }
        }
    } else {
        let groups = elements / 8;
        for byte in 0..width {
            for bit in 0..8 {
                for group in 0..groups {
                    let location = (byte * 8 + bit) * groups + group;
                    if inverse {
                        let packed = data[location];
                        for lane in 0..8 {
                            out[(group * 8 + lane) * width + byte] |= ((packed >> lane) & 1) << bit;
                        }
                    } else {
                        let mut packed = 0;
                        for lane in 0..8 {
                            packed |=
                                ((data[(group * 8 + lane) * width + byte] >> bit) & 1) << lane;
                        }
                        out[location] = packed;
                    }
                }
            }
        }
    }
    out[used..].copy_from_slice(&data[used..]);
    out
}
fn header(opt: Options, n: usize, block: usize, raw: bool) -> Result<Vec<u8>> {
    let mut out = vec![0; HEADER];
    out[0] = 2;
    out[1] = 1;
    out[2] =
        DONT_SPLIT | (opt.format_code() << 5) | opt.shuffle_flag() | if raw { MEMCOPY } else { 0 };
    out[3] = opt.typesize;
    set_word(&mut out, 4, n)?;
    set_word(&mut out, 8, block)?;
    Ok(out)
}
fn raw(data: &[u8], opt: Options, block: usize, cap: usize) -> Result<Vec<u8>> {
    let size = HEADER
        .checked_add(data.len())
        .ok_or(Error::Limit("Blosc raw size"))?;
    if size > cap {
        return Err(Error::Limit("Blosc encoded bytes"));
    }
    let mut out = header(opt, data.len(), block, true)?;
    set_word(&mut out, 12, size)?;
    out.extend_from_slice(data);
    Ok(out)
}
pub(crate) fn encode(data: &[u8], opt: Options, cap: usize) -> Result<Vec<u8>> {
    opt.validate()?;
    if opt.level > 1 || opt.level == 1 && opt.format == Format::Lz4Hc {
        return Err(Error::Unsupported(
            "Blosc writer supports raw level 0 and LZ4/Zstd level 1",
        ));
    }
    if data.is_empty() {
        return Err(Error::Invalid("empty Blosc chunk"));
    }
    let width = opt.typesize as usize;
    let configured = if opt.blocksize == 0 {
        256 * 1024
    } else {
        opt.blocksize
    };
    let block = ((configured / width).max(1) * width).min(data.len());
    if opt.level == 0 || data.len() < 128 {
        return raw(data, opt, block, cap);
    }
    let blocks = data.len().div_ceil(block);
    let table = blocks
        .checked_mul(4)
        .and_then(|x| x.checked_add(HEADER))
        .ok_or(Error::Limit("Blosc table"))?;
    let raw_bound = HEADER
        .checked_add(data.len())
        .ok_or(Error::Limit("Blosc bound"))?;
    if table >= raw_bound {
        return raw(data, opt, block, cap);
    }
    let mut out = header(opt, data.len(), block, false)?;
    out.resize(table, 0);
    // Never-split writer; the reader also understands external split blocks.
    for (i, plain) in data.chunks(block).enumerate() {
        let transformed = shuffle(plain, width, opt.shuffle, false);
        let bytes = match opt.format {
            Format::Lz4 => lz4::encode(&transformed, 1, usize::MAX)?[4..].to_vec(),
            Format::Zstd => zstd::encode(
                &transformed,
                zstd::ZstdOptions {
                    level: 1,
                    checksum: false,
                },
                usize::MAX,
            )?,
            Format::Lz4Hc => unreachable!(),
        };
        let stream = if bytes.len() < transformed.len() {
            &bytes
        } else {
            &transformed
        };
        let next = out
            .len()
            .checked_add(4)
            .and_then(|x| x.checked_add(stream.len()))
            .ok_or(Error::Limit("Blosc block output"))?;
        if next >= raw_bound {
            return raw(data, opt, block, cap);
        }
        let offset = out.len();
        set_word(&mut out, HEADER + i * 4, offset)?;
        out.extend_from_slice(&(stream.len() as u32).to_le_bytes());
        out.extend_from_slice(stream);
    }
    if out.len() > cap {
        return Err(Error::Limit("Blosc encoded bytes"));
    }
    let n = out.len();
    set_word(&mut out, 12, n)?;
    Ok(out)
}
pub(crate) fn decode(
    encoded: &[u8],
    expected: usize,
    opt: Options,
    max_window: usize,
) -> Result<Vec<u8>> {
    opt.validate()?;
    if encoded.len() < HEADER
        || encoded[0] != 2
        || encoded[1] != 1
        || encoded[3] != opt.typesize
        || encoded[2] & 8 != 0
    {
        return Err(Error::Corrupt("Blosc header/version"));
    }
    let flags = encoded[2];
    if flags >> 5 != opt.format_code() || flags & 5 != opt.shuffle_flag() {
        return Err(Error::Corrupt("Blosc compressor/shuffle mismatch"));
    }
    let size = word(encoded, 4)?;
    let block = word(encoded, 8)?;
    if size != expected
        || size == 0
        || block == 0
        || block > size
        || word(encoded, 12)? != encoded.len()
    {
        return Err(Error::Corrupt("Blosc declared bounds"));
    }
    if flags & MEMCOPY != 0 {
        if encoded.len() != HEADER + size {
            return Err(Error::Corrupt("Blosc raw size"));
        }
        return Ok(encoded[HEADER..].to_vec());
    }
    let blocks = size.div_ceil(block);
    let table = blocks
        .checked_mul(4)
        .and_then(|x| x.checked_add(HEADER))
        .ok_or(Error::Limit("Blosc table"))?;
    if table >= encoded.len() {
        return Err(Error::Corrupt("Blosc truncated block table"));
    }
    let mut offsets = Vec::new();
    offsets
        .try_reserve_exact(blocks)
        .map_err(|_| Error::Limit("Blosc offset allocation"))?;
    for i in 0..blocks {
        let p = word(encoded, HEADER + i * 4)?;
        if p < table || p >= encoded.len() {
            return Err(Error::Corrupt("Blosc block offset"));
        }
        offsets.push((p, i));
    }
    // Multithreaded encoders can finish blocks out of logical order.
    // Sort physical offsets and enforce exact, non-overlapping coverage.
    offsets.sort_unstable();
    if offsets[0].0 != table || offsets.windows(2).any(|v| v[0].0 == v[1].0) {
        return Err(Error::Corrupt("Blosc duplicate/gapped block offsets"));
    }
    let mut out = vec![0; size];
    let width = opt.typesize as usize;
    for (physical, &(mut p, logical)) in offsets.iter().enumerate() {
        let end = offsets.get(physical + 1).map_or(encoded.len(), |v| v.0);
        let begin = logical * block;
        let amount = (size - begin).min(block);
        let splits =
            if flags & DONT_SPLIT == 0 && width <= 16 && amount / width >= 128 && amount == block {
                width
            } else {
                1
            };
        if !amount.is_multiple_of(splits) {
            return Err(Error::Corrupt("Blosc split geometry"));
        }
        let split_size = amount / splits;
        let mut transformed = Vec::new();
        transformed
            .try_reserve_exact(amount)
            .map_err(|_| Error::Limit("Blosc block workspace"))?;
        for _ in 0..splits {
            if p.checked_add(4).is_none_or(|v| v > end) {
                return Err(Error::Corrupt("Blosc split header"));
            }
            let n = word(encoded, p)?;
            p += 4;
            let next = p.checked_add(n).ok_or(Error::Limit("Blosc split bounds"))?;
            if n == 0 || next > end {
                return Err(Error::Corrupt("Blosc split extent"));
            }
            let data = &encoded[p..next];
            p = next;
            if n == split_size {
                transformed.extend_from_slice(data);
            } else {
                let decoded = match opt.format {
                    Format::Lz4 | Format::Lz4Hc => {
                        let mut wrapped = (split_size as u32).to_le_bytes().to_vec();
                        wrapped.extend_from_slice(data);
                        lz4::decode(&wrapped, split_size)?
                    }
                    Format::Zstd => zstd::decode(
                        data,
                        split_size,
                        zstd::ZstdOptions {
                            level: 1,
                            checksum: false,
                        },
                        max_window,
                    )?,
                };
                transformed.extend_from_slice(&decoded);
            }
        }
        if p != end || transformed.len() != amount {
            return Err(Error::Corrupt("Blosc block coverage"));
        }
        let plain = shuffle(&transformed, width, opt.shuffle, true);
        out[begin..begin + amount].copy_from_slice(&plain);
    }
    Ok(out)
}
