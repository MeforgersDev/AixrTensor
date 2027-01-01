//! Bounded standardized Zstandard codec. The pinned native Rust decoder
//! handles compressed, RLE and raw blocks; only its implemented level-one
//! encoder is admitted for writes. Other valid metadata levels are readable.
//! No external process or C library is needed by the actual codec.
use super::{Error, Result};
use ruzstd::{
    decoding::{FrameDecoder, StreamingDecoder},
    encoding::{compress_to_vec, CompressionLevel},
};
use std::io::Read;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct ZstdOptions {
    pub level: i32,
    pub checksum: bool,
}
impl ZstdOptions {
    pub fn validate(self) -> Result<()> {
        if !(-131072..=22).contains(&self.level) {
            return Err(Error::Invalid("Zstd level"));
        }
        Ok(())
    }
}
const MAGIC: [u8; 4] = [0x28, 0xb5, 0x2f, 0xfd];
const BLOCK: usize = 128 * 1024;

pub(crate) fn encode(data: &[u8], options: ZstdOptions, cap: usize) -> Result<Vec<u8>> {
    options.validate()?;
    if options.level != 1 {
        return Err(Error::Unsupported(
            "native Zstd writer currently admits only level 1",
        ));
    }
    // The pinned encoder falls back to a raw block if compression would
    // expand it, one 128KiB block at a time. Reject unreasonable allocations
    // before calling it; exact output cap is checked afterwards.
    let overhead = data
        .len()
        .div_ceil(BLOCK)
        .checked_add(1)
        .and_then(|n| n.checked_mul(3))
        .and_then(|n| n.checked_add(32))
        .ok_or(Error::Limit("Zstd encoded upper bound"))?;
    let upper = data
        .len()
        .checked_add(overhead)
        .ok_or(Error::Limit("Zstd encoded upper bound"))?;
    // The input was already bounded by decoded chunk size. The conservative
    // hard cap allows compression to satisfy a smaller caller output limit.
    if upper > (256 << 20) {
        return Err(Error::Limit("Zstd temporary output"));
    }
    let mut out = compress_to_vec(data, CompressionLevel::Fastest);
    if out.get(..4) != Some(&MAGIC) || out.get(4).is_none_or(|v| v & 4 == 0) {
        return Err(Error::Corrupt("native Zstd encoder frame header"));
    }
    if !options.checksum {
        if out.len() < 9 {
            return Err(Error::Corrupt("native Zstd checksum trailer"));
        }
        out[4] &= !4;
        out.truncate(out.len() - 4);
    }
    if out.len() > cap {
        return Err(Error::Limit("Zstd encoded bytes"));
    }
    Ok(out)
}
pub(crate) fn decode(
    encoded: &[u8],
    expected: usize,
    options: ZstdOptions,
    max_window: usize,
) -> Result<Vec<u8>> {
    options.validate()?;
    if encoded.get(..4) != Some(&MAGIC) || encoded.len() < 6 {
        return Err(Error::Corrupt("Zstd frame header"));
    }
    let descriptor = encoded[4];
    // Dictionaries are not supplied by the array format in this profile.
    // Reject dictionary-ID fields and reserved header bits before decoder
    // allocation. One frame per chunk; no skippable/concatenated frames.
    if descriptor & 3 != 0 || descriptor & 8 != 0 {
        return Err(Error::Unsupported("Zstd dictionary or reserved frame bit"));
    }
    if options.checksum && descriptor & 4 == 0 {
        return Err(Error::Corrupt("missing configured Zstd checksum"));
    }
    let mut decoder = FrameDecoder::new();
    decoder.set_max_window_size(max_window.max(BLOCK) as u64);
    let mut stream = StreamingDecoder::new_with_decoder(encoded, decoder)
        .map_err(|_| Error::Corrupt("Zstd bounded frame initialization"))?;
    let pledged = stream.decoder.content_size();
    if pledged != 0 && pledged != expected as u64 {
        return Err(Error::Corrupt("Zstd frame declared size mismatch"));
    }
    let mut out = Vec::new();
    out.try_reserve_exact(expected)
        .map_err(|_| Error::Limit("Zstd output allocation"))?;
    out.resize(expected, 0);
    stream
        .read_exact(&mut out)
        .map_err(|_| Error::Corrupt("Zstd decoded chunk short or invalid"))?;
    let mut extra = [0u8; 1];
    if stream
        .read(&mut extra)
        .map_err(|_| Error::Corrupt("Zstd final frame"))?
        != 0
        || !stream.decoder.is_finished()
        || !stream.get_ref().is_empty()
    {
        return Err(Error::Corrupt("Zstd trailing data or oversized chunk"));
    }
    if descriptor & 4 != 0
        && (stream.decoder.get_checksum_from_data().is_none()
            || stream.decoder.get_checksum_from_data() != stream.decoder.get_calculated_checksum())
    {
        return Err(Error::Corrupt("Zstd content checksum"));
    }
    Ok(out)
}
