//! Bounded JPEG profile using pinned native Rust jpeg-decoder for entropy,
//! IDCT and color conversion. Explicit preflight rejects unsupported color,
//! lossless/arithmetic frames and excessive padded geometry before decoding.
use super::image_tiles::{Image, ImageLimits};
use crate::{add, mul, Error, Result};
use jpeg_decoder::{Decoder, PixelFormat};
use std::io::Cursor;

#[derive(Debug, Clone, Copy)]
struct Header {
    width: usize,
    height: usize,
    components: usize,
    padded_samples: usize,
}

fn header(input: &[u8], limits: ImageLimits) -> Result<Header> {
    if input.len() > limits.max_input_bytes {
        return Err(Error::Limit("JPEG input"));
    }
    if !input.starts_with(&[0xff, 0xd8]) || !input.ends_with(&[0xff, 0xd9]) {
        return Err(Error::Metadata("JPEG SOI/EOI"));
    }
    let mut p = 2;
    // JPEG ancillary headers before frame are bounded by actual input size.
    // Never make allocations indexed by attacker-supplied dimensions here.
    loop {
        if input.get(p) != Some(&0xff) {
            return Err(Error::Metadata("JPEG marker"));
        }
        while input.get(p) == Some(&0xff) {
            p += 1;
        }
        let marker = *input.get(p).ok_or(Error::Metadata("JPEG marker length"))?;
        p += 1;
        if matches!(marker, 0xd8 | 0xd9 | 0xda | 0x00 | 0x01 | 0xd0..=0xd7) {
            return Err(Error::Metadata("JPEG marker before frame"));
        }
        let pair = input
            .get(p..add(p, 2)?)
            .ok_or(Error::Metadata("JPEG segment"))?;
        let n = u16::from_be_bytes([pair[0], pair[1]]) as usize;
        if n < 2 {
            return Err(Error::Metadata("JPEG segment length"));
        }
        let end = add(p, n)?;
        let data = input
            .get(p + 2..end)
            .ok_or(Error::Metadata("JPEG truncated segment"))?;
        if matches!(marker,0xc0..=0xc3|0xc5..=0xc7|0xc9..=0xcb|0xcd..=0xcf) {
            if !matches!(marker, 0xc0..=0xc2) || data.len() < 6 || data[0] != 8 {
                return Err(Error::Metadata("unsupported JPEG coding/precision"));
            }
            let height = u16::from_be_bytes([data[1], data[2]]) as usize;
            let width = u16::from_be_bytes([data[3], data[4]]) as usize;
            let components = data[5] as usize;
            if !matches!(components, 1 | 3) || data.len() != 6 + 3 * components {
                return Err(Error::Metadata("unsupported JPEG components"));
            }
            let pixels = mul(width, height)?;
            if width == 0 || height == 0 || pixels > limits.max_pixels {
                return Err(Error::Limit("JPEG pixels"));
            }
            let (mut mh, mut mv, mut blocks) = (0usize, 0usize, 0usize);
            let mut ids = [false; 256];
            for c in data[6..].as_chunks::<3>().0 {
                let h = (c[1] >> 4) as usize;
                let v = (c[1] & 15) as usize;
                if !(1..=4).contains(&h) || !(1..=4).contains(&v) || c[2] > 3 || ids[c[0] as usize]
                {
                    return Err(Error::Metadata("JPEG component geometry"));
                }
                ids[c[0] as usize] = true;
                mh = mh.max(h);
                mv = mv.max(v);
                blocks = add(blocks, mul(h, v)?)?;
            }
            if blocks > 10 {
                return Err(Error::Metadata("JPEG MCU blocks"));
            }
            let mcus = mul(width.div_ceil(mh * 8), height.div_ceil(mv * 8))?;
            let padded_samples = mul(mul(mcus, blocks)?, 64)?;
            // Conservative charge for progressive coefficient planes (i16),
            // sample planes and full RGB plus independent grayscale expansion.
            // This is a geometry admission estimate, not OS RSS accounting.
            let charge = add(mul(padded_samples, 8)?, mul(pixels, 6)?)?;
            if charge > limits.max_stage_bytes {
                return Err(Error::Limit("JPEG stage geometry"));
            }
            return Ok(Header {
                width,
                height,
                components,
                padded_samples,
            });
        }
        p = end;
    }
}

pub fn decode(input: &[u8], limits: ImageLimits) -> Result<Image> {
    let h = header(input, limits)?;
    let mut decoder = Decoder::new(Cursor::new(input));
    decoder.set_max_decoding_buffer_size(limits.max_stage_bytes);
    decoder
        .read_info()
        .map_err(|_| Error::Metadata("JPEG metadata"))?;
    let info = decoder
        .info()
        .ok_or(Error::Metadata("JPEG missing frame"))?;
    let expected = if h.components == 1 {
        PixelFormat::L8
    } else {
        PixelFormat::RGB24
    };
    if usize::from(info.width) != h.width
        || usize::from(info.height) != h.height
        || info.pixel_format != expected
    {
        return Err(Error::Metadata("JPEG inconsistent frame"));
    }
    let bytes = decoder
        .decode()
        .map_err(|_| Error::Metadata("JPEG decode"))?;
    if decoder.info() != Some(info) {
        return Err(Error::Metadata("JPEG changed frame"));
    }
    let pixels = mul(h.width, h.height)?;
    if bytes.len() != mul(pixels, h.components)? {
        return Err(Error::Metadata("JPEG raster length"));
    }
    let rgb = if h.components == 3 {
        bytes
    } else {
        let mut out = Vec::new();
        out.try_reserve_exact(mul(pixels, 3)?)
            .map_err(|_| Error::Allocation)?;
        for value in bytes {
            out.extend([value; 3]);
        }
        out
    };
    debug_assert!(h.padded_samples >= pixels);
    Ok(Image {
        width: h.width,
        height: h.height,
        rgb,
    })
}
