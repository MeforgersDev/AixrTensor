//! Strict native PNG raster decoder, including packed grayscale/indexed
//! samples, 16-bit channels, all five filters and Adam7 interlacing.
//! Explicit compositing into encoded-space RGB8. No gamma/ICC conversion.
use super::image_tiles::{decode_ppm, Image, ImageLimits};
use crate::{add, mul, Error, Result};

const MAGIC: &[u8; 8] = b"\x89PNG\r\n\x1a\n";
#[derive(Debug, Clone, Copy)]
pub struct PngOptions {
    pub image: ImageLimits,
    pub background: [u8; 3],
    pub max_chunks: usize,
}
impl Default for PngOptions {
    fn default() -> Self {
        Self {
            image: Default::default(),
            background: [255; 3],
            max_chunks: 65536,
        }
    }
}
#[derive(Clone, Copy, Debug)]
struct Geometry {
    width: usize,
    height: usize,
    depth: u8,
    color: u8,
    channels: usize,
    interlace: bool,
}
impl Geometry {
    fn parse(s: &[u8], limits: ImageLimits) -> Result<Self> {
        if s.len() != 13 {
            return Err(Error::Metadata("PNG IHDR length"));
        }
        let w = u32::from_be_bytes(s[..4].try_into().unwrap());
        let h = u32::from_be_bytes(s[4..8].try_into().unwrap());
        if w == 0 || h == 0 || w > 0x7fff_ffff || h > 0x7fff_ffff {
            return Err(Error::Metadata("PNG dimensions"));
        }
        let depth = s[8];
        let color = s[9];
        let channels = match (color, depth) {
            (0, 1 | 2 | 4 | 8 | 16) => 1,
            (2, 8 | 16) => 3,
            (3, 1 | 2 | 4 | 8) => 1,
            (4, 8 | 16) => 2,
            (6, 8 | 16) => 4,
            _ => return Err(Error::Metadata("PNG color/depth")),
        };
        if s[10] != 0 || s[11] != 0 || s[12] > 1 {
            return Err(Error::Metadata("PNG compression/filter/interlace"));
        }
        let (width, height) = (w as usize, h as usize);
        if mul(width, height)? > limits.max_pixels {
            return Err(Error::Limit("PNG pixels"));
        }
        Ok(Self {
            width,
            height,
            depth,
            color,
            channels,
            interlace: s[12] == 1,
        })
    }
    fn row_bytes(self, w: usize) -> Result<usize> {
        Ok(mul(mul(w, self.channels)?, usize::from(self.depth))?.div_ceil(8))
    }
    fn filter_stride(self) -> usize {
        (self.channels * usize::from(self.depth)).div_ceil(8)
    }
    fn max_sample(self) -> u16 {
        if self.depth == 16 {
            u16::MAX
        } else {
            (1u16 << self.depth) - 1
        }
    }
}
#[derive(Clone, Copy)]
struct Pass {
    x: usize,
    y: usize,
    dx: usize,
    dy: usize,
}
const ADAM7: [Pass; 7] = [
    Pass {
        x: 0,
        y: 0,
        dx: 8,
        dy: 8,
    },
    Pass {
        x: 4,
        y: 0,
        dx: 8,
        dy: 8,
    },
    Pass {
        x: 0,
        y: 4,
        dx: 4,
        dy: 8,
    },
    Pass {
        x: 2,
        y: 0,
        dx: 4,
        dy: 4,
    },
    Pass {
        x: 0,
        y: 2,
        dx: 2,
        dy: 4,
    },
    Pass {
        x: 1,
        y: 0,
        dx: 2,
        dy: 2,
    },
    Pass {
        x: 0,
        y: 1,
        dx: 1,
        dy: 2,
    },
];
const FLAT: [Pass; 1] = [Pass {
    x: 0,
    y: 0,
    dx: 1,
    dy: 1,
}];
impl Pass {
    fn dims(self, g: Geometry) -> (usize, usize) {
        (
            g.width.saturating_sub(self.x).div_ceil(self.dx),
            g.height.saturating_sub(self.y).div_ceil(self.dy),
        )
    }
}
fn crc32(b: &[u8]) -> u32 {
    let mut crc = u32::MAX;
    for &byte in b {
        crc ^= u32::from(byte);
        for _ in 0..8 {
            crc = (crc >> 1) ^ (0xedb88320 & 0u32.wrapping_sub(crc & 1));
        }
    }
    !crc
}
fn reserve(n: usize) -> Result<Vec<u8>> {
    let mut out = Vec::new();
    out.try_reserve_exact(n).map_err(|_| Error::Allocation)?;
    Ok(out)
}
fn zero(n: usize) -> Result<Vec<u8>> {
    let mut out = reserve(n)?;
    out.resize(n, 0);
    Ok(out)
}
fn paeth(a: u8, b: u8, c: u8) -> u8 {
    let p = i32::from(a) + i32::from(b) - i32::from(c);
    let da = (p - i32::from(a)).abs();
    let db = (p - i32::from(b)).abs();
    let dc = (p - i32::from(c)).abs();
    if da <= db && da <= dc {
        a
    } else if db <= dc {
        b
    } else {
        c
    }
}
fn unfilter(filter: u8, row: &mut [u8], previous: &[u8], bpp: usize) -> Result<()> {
    if filter > 4 || previous.len() != row.len() {
        return Err(Error::Metadata("PNG filter"));
    }
    for i in 0..row.len() {
        let a = if i >= bpp { row[i - bpp] } else { 0 };
        let b = previous[i];
        let c = if i >= bpp { previous[i - bpp] } else { 0 };
        let pred = match filter {
            0 => 0,
            1 => a,
            2 => b,
            3 => ((u16::from(a) + u16::from(b)) / 2) as u8,
            _ => paeth(a, b, c),
        };
        row[i] = row[i].wrapping_add(pred);
    }
    Ok(())
}
fn sample(row: &[u8], i: usize, depth: u8) -> u16 {
    if depth == 16 {
        u16::from_be_bytes([row[i * 2], row[i * 2 + 1]])
    } else if depth == 8 {
        u16::from(row[i])
    } else {
        let bits = i * usize::from(depth);
        let shift = 8 - usize::from(depth) - bits % 8;
        u16::from((row[bits / 8] >> shift) & ((1u8 << depth) - 1))
    }
}
fn be16(a: &[u8]) -> u16 {
    u16::from_be_bytes(a.try_into().unwrap())
}
fn blend(source: u16, alpha: u16, max: u16, bg: u8) -> u8 {
    let (s, a, m, b) = (
        u64::from(source),
        u64::from(alpha),
        u64::from(max),
        u64::from(bg),
    );
    let den = m * m;
    ((s * a * 255 + b * (m - a) * m + den / 2) / den) as u8
}
fn rgb(
    row: &[u8],
    i: usize,
    g: Geometry,
    palette: Option<&[u8]>,
    transparency: Option<&[u8]>,
    bg: [u8; 3],
) -> Result<[u8; 3]> {
    let at = |c: usize| sample(row, i * g.channels + c, g.depth);
    let max = g.max_sample();
    let (color, alpha, scale) = match g.color {
        0 => {
            let x = at(0);
            let a = if transparency.is_some_and(|t| be16(t) == x) {
                0
            } else {
                max
            };
            ([x; 3], a, max)
        }
        2 => {
            let c = [at(0), at(1), at(2)];
            let a = if transparency
                .is_some_and(|t| c == [be16(&t[..2]), be16(&t[2..4]), be16(&t[4..])])
            {
                0
            } else {
                max
            };
            (c, a, max)
        }
        3 => {
            let p = palette.ok_or(Error::Metadata("PNG missing PLTE"))?;
            let idx = usize::from(at(0));
            let rgb = p
                .get(idx * 3..idx * 3 + 3)
                .ok_or(Error::Metadata("PNG palette index"))?;
            (
                [u16::from(rgb[0]), u16::from(rgb[1]), u16::from(rgb[2])],
                u16::from(
                    transparency
                        .and_then(|t| t.get(idx))
                        .copied()
                        .unwrap_or(255),
                ),
                255,
            )
        }
        4 => ([at(0); 3], at(1), max),
        6 => ([at(0), at(1), at(2)], at(3), max),
        _ => return Err(Error::Metadata("PNG color")),
    };
    Ok(std::array::from_fn(|k| {
        blend(color[k], alpha, scale, bg[k])
    }))
}
fn validate_palette(g: Geometry, p: &[u8]) -> Result<()> {
    if p.is_empty()
        || p.len() % 3 != 0
        || p.len() > 768
        || matches!(g.color, 0 | 4)
        || g.color == 3 && p.len() / 3 > 1usize << g.depth
    {
        return Err(Error::Metadata("PNG PLTE"));
    }
    Ok(())
}
fn validate_transparency(g: Geometry, t: &[u8], palette: Option<&[u8]>) -> Result<()> {
    let ok = match g.color {
        0 => t.len() == 2 && be16(t) <= g.max_sample(),
        2 => {
            t.len() == 6
                && t.as_chunks::<2>()
                    .0
                    .iter()
                    .all(|v| be16(v) <= g.max_sample())
        }
        3 => !t.is_empty() && palette.is_some_and(|p| t.len() <= p.len() / 3),
        _ => false,
    };
    if !ok {
        return Err(Error::Metadata("PNG tRNS"));
    }
    Ok(())
}

/// Decode PNG into RGB8 with a caller-selected opaque background. PNG
/// color-space metadata is not applied (sample-space conversion only).
/// Unknown ancillary chunks are skipped after CRC; unknown critical chunks,
/// non-contiguous IDAT, duplicate/invalid core chunks and trailing data
/// are rejected. No filesystem or external decoder calls in this path.
pub fn decode(input: &[u8], options: PngOptions) -> Result<Image> {
    let limits = options.image;
    if input.len() > limits.max_input_bytes {
        return Err(Error::Limit("PNG input bytes"));
    }
    if !input.starts_with(MAGIC) {
        return Err(Error::Metadata("PNG signature"));
    }
    let mut pos = 8;
    let mut count = 0;
    let mut geometry = None;
    let mut palette = None;
    let mut transparency = None;
    let mut idat = Vec::<&[u8]>::new();
    let mut compressed = 0usize;
    let mut after_data = false;
    let mut ended = false;
    while pos < input.len() {
        count = add(count, 1)?;
        if count > options.max_chunks {
            return Err(Error::Limit("PNG chunks"));
        }
        let header = input
            .get(pos..add(pos, 8)?)
            .ok_or(Error::Metadata("PNG chunk header"))?;
        let len = u32::from_be_bytes(header[..4].try_into().unwrap());
        if len > 0x7fff_ffff {
            return Err(Error::Metadata("PNG chunk length"));
        }
        let ty: &[u8; 4] = header[4..].try_into().unwrap();
        if !ty.iter().all(u8::is_ascii_alphabetic) || ty[2].is_ascii_lowercase() {
            return Err(Error::Metadata("PNG chunk type"));
        }
        let payload = add(pos, 8)?;
        let end = add(payload, len as usize)?;
        let next = add(end, 4)?;
        let data = input
            .get(payload..end)
            .ok_or(Error::Metadata("PNG chunk truncation"))?;
        let expected = u32::from_be_bytes(
            input
                .get(end..next)
                .ok_or(Error::Metadata("PNG CRC truncation"))?
                .try_into()
                .unwrap(),
        );
        if expected != crc32(&input[pos + 4..end]) {
            return Err(Error::Metadata("PNG CRC"));
        }
        if count == 1 && ty != b"IHDR" {
            return Err(Error::Metadata("PNG first chunk"));
        }
        if !idat.is_empty() && ty != b"IDAT" {
            after_data = true;
        }
        match ty {
            b"IHDR" => {
                if count != 1 {
                    return Err(Error::Metadata("PNG duplicate IHDR"));
                }
                geometry = Some(Geometry::parse(data, limits)?);
            }
            b"PLTE" => {
                let g = geometry.ok_or(Error::Metadata("PNG geometry"))?;
                if palette.is_some() || transparency.is_some() || !idat.is_empty() {
                    return Err(Error::Metadata("PNG PLTE order"));
                }
                validate_palette(g, data)?;
                palette = Some(data);
            }
            b"tRNS" => {
                let g = geometry.ok_or(Error::Metadata("PNG geometry"))?;
                if transparency.is_some() || !idat.is_empty() {
                    return Err(Error::Metadata("PNG tRNS order"));
                }
                validate_transparency(g, data, palette)?;
                transparency = Some(data);
            }
            b"IDAT" => {
                let g = geometry.ok_or(Error::Metadata("PNG geometry"))?;
                if after_data || g.color == 3 && palette.is_none() {
                    return Err(Error::Metadata("PNG IDAT order"));
                }
                compressed = add(compressed, data.len())?;
                if compressed > limits.max_stage_bytes {
                    return Err(Error::Limit("PNG compressed bytes"));
                }
                idat.try_reserve(1).map_err(|_| Error::Allocation)?;
                if add(
                    compressed,
                    mul(idat.capacity(), std::mem::size_of::<&[u8]>())?,
                )? > limits.max_stage_bytes
                {
                    return Err(Error::Limit("PNG chunk index budget"));
                }
                idat.push(data);
            }
            b"IEND" => {
                if !data.is_empty() || idat.is_empty() || next != input.len() {
                    return Err(Error::Metadata("PNG IEND"));
                }
                ended = true;
                break;
            }
            _ if ty[0].is_ascii_uppercase() => {
                return Err(Error::Metadata("PNG unknown critical chunk"))
            }
            _ => {}
        }
        pos = next;
    }
    let g = geometry.ok_or(Error::Metadata("PNG geometry"))?;
    if !ended || compressed == 0 {
        return Err(Error::Metadata("PNG missing data/end"));
    }
    let passes: &[Pass] = if g.interlace { &ADAM7 } else { &FLAT };
    let mut expected = 0usize;
    let mut largest_row = 0usize;
    for pass in passes {
        let (w, h) = pass.dims(g);
        if w == 0 || h == 0 {
            continue;
        }
        let row = g.row_bytes(w)?;
        largest_row = largest_row.max(row);
        expected = add(expected, mul(add(row, 1)?, h)?)?;
    }
    let rgb_bytes = mul(mul(g.width, g.height)?, 3)?;
    // Charge input stream copies, decoded scanlines, row scratch and output
    // together. Inflater has a bounded output length and its conservative
    // doubling capacity is charged separately from logical bytes.
    let index_bytes = mul(idat.capacity(), std::mem::size_of::<&[u8]>())?;
    let working = add(
        add(compressed, index_bytes)?,
        add(
            mul(expected, 2)?.max(8),
            add(rgb_bytes, mul(largest_row, 2)?)?,
        )?,
    )?;
    if working > limits.max_stage_bytes {
        return Err(Error::Limit("PNG working bytes"));
    }
    let mut zlib = reserve(compressed)?;
    for chunk in idat {
        zlib.extend_from_slice(chunk);
    }
    let inflated = aixr_memory::zarr3::zlib_decode(&zlib, expected)
        .map_err(|_| Error::Metadata("PNG zlib"))?;
    if inflated.len() != expected {
        return Err(Error::Metadata("PNG scanline length"));
    }
    drop(zlib);
    let mut out = zero(rgb_bytes)?;
    let mut off = 0usize;
    for pass in passes {
        let (w, h) = pass.dims(g);
        if w == 0 || h == 0 {
            continue;
        }
        let len = g.row_bytes(w)?;
        let mut previous = zero(len)?;
        let mut current = zero(len)?;
        for y in 0..h {
            let filter = inflated[off];
            current.copy_from_slice(&inflated[off + 1..off + 1 + len]);
            off += 1 + len;
            unfilter(filter, &mut current, &previous, g.filter_stride())?;
            for x in 0..w {
                let px = pass.x + x * pass.dx;
                let py = pass.y + y * pass.dy;
                let start = (py * g.width + px) * 3;
                let color = rgb(&current, x, g, palette, transparency, options.background)?;
                out[start..start + 3].copy_from_slice(&color);
            }
            std::mem::swap(&mut previous, &mut current);
        }
    }
    Ok(Image {
        width: g.width,
        height: g.height,
        rgb: out,
    })
}
/// Recognize PNG or the existing P6 image dialect, never silently reinterpret
/// corrupt or unsupported containers as raw pixels.
pub fn decode_image(input: &[u8], options: PngOptions) -> Result<Image> {
    if input.starts_with(MAGIC) {
        decode(input, options)
    } else if input.starts_with(b"P6") {
        decode_ppm(input, options.image)
    } else if input.starts_with(&[0xff, 0xd8]) {
        super::jpeg::decode(input, options.image)
    } else {
        Err(Error::Metadata("unsupported image format"))
    }
}
