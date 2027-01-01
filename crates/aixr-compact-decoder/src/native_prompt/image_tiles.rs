//! Bounded native RGB P6 decoding and explicit aspect-preserving,
//! Idefics3-shaped overview and tile preprocessing. Bilinear sampling is
//! an explicitly selected profile, not implicit upstream interpolation parity.
use super::{
    siglip::{VisionModel, VisionOutput},
    RgbImage,
};
use crate::{add, mul, Error, Result};
mod filter;
pub use filter::{resize_antialiased, ImageFilter};

#[derive(Clone, Copy, Debug)]
pub struct ImageLimits {
    pub max_input_bytes: usize,
    pub max_pixels: usize,
    pub max_stage_bytes: usize,
    pub max_tiles: usize,
    pub max_embedding_scalars: usize,
}
impl Default for ImageLimits {
    fn default() -> Self {
        Self {
            max_input_bytes: 64 << 20,
            max_pixels: 16 << 20,
            max_stage_bytes: 128 << 20,
            max_tiles: 64,
            max_embedding_scalars: 16 << 20,
        }
    }
}
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Image {
    pub(super) width: usize,
    pub(super) height: usize,
    pub(super) rgb: Vec<u8>,
}
impl Image {
    pub fn width(&self) -> usize {
        self.width
    }
    pub fn height(&self) -> usize {
        self.height
    }
    pub fn bytes(&self) -> &[u8] {
        &self.rgb
    }
    pub fn view(&self) -> RgbImage<'_> {
        RgbImage {
            width: self.width,
            height: self.height,
            row_stride: self.width * 3,
            bytes: &self.rgb,
        }
    }
}
fn size(w: usize, h: usize, l: ImageLimits) -> Result<usize> {
    let pixels = mul(w, h)?;
    let bytes = mul(pixels, 3)?;
    if w == 0 || h == 0 || pixels > l.max_pixels || bytes > l.max_stage_bytes {
        return Err(Error::Limit("image dimensions"));
    }
    Ok(bytes)
}
fn alloc(n: usize) -> Result<Vec<u8>> {
    let mut a = Vec::new();
    a.try_reserve_exact(n).map_err(|_| Error::Allocation)?;
    a.resize(n, 0);
    Ok(a)
}
fn token<'a>(input: &'a [u8], pos: &mut usize) -> Result<&'a [u8]> {
    let input = &input[..input.len().min(4097)];
    loop {
        while input.get(*pos).is_some_and(u8::is_ascii_whitespace) {
            *pos += 1;
        }
        if input.get(*pos) == Some(&b'#') {
            while input.get(*pos).is_some_and(|b| *b != b'\n') {
                *pos += 1;
            }
        } else {
            break;
        }
    }
    let start = *pos;
    while input
        .get(*pos)
        .is_some_and(|b| !b.is_ascii_whitespace() && *b != b'#')
    {
        *pos += 1;
    }
    if start == *pos || *pos > 4096 {
        return Err(Error::Metadata("P6 header"));
    }
    Ok(&input[start..*pos])
}
fn decimal(t: &[u8]) -> Result<usize> {
    if t.is_empty() || !t.iter().all(u8::is_ascii_digit) {
        return Err(Error::Metadata("P6 number"));
    }
    t.iter()
        .try_fold(0usize, |s, &b| add(mul(s, 10)?, usize::from(b - b'0')))
}
/// Strict binary PPM: 8-bit RGB, maxval 255, bounded header and exact
/// raster length. The binary payload may begin with whitespace or '#'.
pub fn decode_ppm(input: &[u8], limits: ImageLimits) -> Result<Image> {
    if input.len() > limits.max_input_bytes {
        return Err(Error::Limit("image input"));
    }
    let mut p = 0;
    if token(input, &mut p)? != b"P6" {
        return Err(Error::Metadata("P6 magic"));
    }
    let width = decimal(token(input, &mut p)?)?;
    let height = decimal(token(input, &mut p)?)?;
    if decimal(token(input, &mut p)?)? != 255 {
        return Err(Error::Metadata("P6 maxval"));
    }
    if !input.get(p).is_some_and(u8::is_ascii_whitespace) {
        return Err(Error::Metadata("P6 separator"));
    }
    // Exactly one separator (CRLF is treated as one line ending).
    p += if input.get(p..p + 2) == Some(b"\r\n") {
        2
    } else {
        1
    };
    let bytes = size(width, height, limits)?;
    if input.len().checked_sub(p) != Some(bytes) {
        return Err(Error::Metadata("P6 raster length"));
    }
    let mut rgb = alloc(bytes)?;
    rgb.copy_from_slice(&input[p..]);
    Ok(Image { width, height, rgb })
}
/// Bilinear source-pixel centers, clamped boundaries, nearest integer u8
/// output; independent of host SIMD/image codec libraries.
pub fn resize(image: &Image, width: usize, height: usize, limits: ImageLimits) -> Result<Image> {
    let mut rgb = alloc(size(width, height, limits)?)?;
    let coord = |i: usize, target: usize, source: usize| {
        let den = 2 * target as u128;
        let num = ((2 * i as u128 + 1) * source as u128)
            .saturating_sub(target as u128)
            .min((source - 1) as u128 * den);
        let a = (num / den) as usize;
        (a, (a + 1).min(source - 1), num % den, den)
    };
    for y in 0..height {
        let (y0, y1, fy, dy) = coord(y, height, image.height);
        for x in 0..width {
            let (x0, x1, fx, dx) = coord(x, width, image.width);
            for c in 0..3 {
                let sample = |x, y| u128::from(image.rgb[(y * image.width + x) * 3 + c]);
                let top = sample(x0, y0) * (dx - fx) + sample(x1, y0) * fx;
                let bottom = sample(x0, y1) * (dx - fx) + sample(x1, y1) * fx;
                let den = dx * dy;
                rgb[(y * width + x) * 3 + c] =
                    ((top * (dy - fy) + bottom * fy + den / 2) / den) as u8;
            }
        }
    }
    Ok(Image { width, height, rgb })
}
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Slot {
    Overview,
    Tile { row: usize, col: usize },
}
pub struct Tile {
    pub slot: Slot,
    pub image: Image,
}
pub struct TiledImage {
    pub rows: usize,
    pub cols: usize,
    pub resized: [usize; 2],
    pub tiles: Vec<Tile>,
}
/// Two resize stages: longest edge at fixed resolution, short edge rounded
/// up to even; refine to a multiple of tile size, plus square global view.
pub fn tile(image: &Image, longest: usize, side: usize, limits: ImageLimits) -> Result<TiledImage> {
    tile_impl(image, longest, side, limits, resize)
}
/// Idefics3-shaped two-resize profile with separable antialias filtering.
/// Retains the established overview-first storage order; the token template
/// explicitly reorders local tiles before the overview.
pub fn tile_antialiased(
    image: &Image,
    longest: usize,
    side: usize,
    filter: ImageFilter,
    limits: ImageLimits,
) -> Result<TiledImage> {
    tile_impl(image, longest, side, limits, |im, w, h, l| {
        resize_antialiased(im, w, h, filter, l)
    })
}
fn tile_impl(
    image: &Image,
    longest: usize,
    side: usize,
    limits: ImageLimits,
    resample: impl Fn(&Image, usize, usize, ImageLimits) -> Result<Image>,
) -> Result<TiledImage> {
    if longest == 0 || side == 0 {
        return Err(Error::Metadata("tile geometry"));
    }
    let short = |a, b| -> Result<usize> {
        let s = mul(longest, a)? / b;
        add(s, s % 2).map(|n| n.max(2))
    };
    let (w, h) = if image.width >= image.height {
        (longest, short(image.height, image.width)?)
    } else {
        (short(image.width, image.height)?, longest)
    };
    let (rows, cols) = (h.div_ceil(side), w.div_ceil(side));
    let n = add(mul(rows, cols)?, 1)?;
    if n > limits.max_tiles {
        return Err(Error::Limit("image tiles"));
    }
    let (rw, rh) = (mul(cols, side)?, mul(rows, side)?);
    let b1 = size(w, h, limits)?;
    let b2 = size(rw, rh, limits)?;
    let b3 = mul(size(side, side, limits)?, n)?;
    if add(add(b1, b2)?, b3)? > limits.max_stage_bytes {
        return Err(Error::Limit("image working bytes"));
    }
    let intermediate = resample(image, w, h, limits)?;
    let refined = resample(&intermediate, rw, rh, limits)?;
    let mut tiles = Vec::new();
    tiles.try_reserve_exact(n).map_err(|_| Error::Allocation)?;
    tiles.push(Tile {
        slot: Slot::Overview,
        image: resample(&refined, side, side, limits)?,
    });
    for row in 0..rows {
        for col in 0..cols {
            let mut rgb = alloc(size(side, side, limits)?)?;
            for y in 0..side {
                let start = ((row * side + y) * rw + col * side) * 3;
                rgb[y * side * 3..(y + 1) * side * 3]
                    .copy_from_slice(&refined.rgb[start..start + side * 3]);
            }
            tiles.push(Tile {
                slot: Slot::Tile { row, col },
                image: Image {
                    width: side,
                    height: side,
                    rgb,
                },
            });
        }
    }
    Ok(TiledImage {
        rows,
        cols,
        resized: [w, h],
        tiles,
    })
}
pub struct EncodedTile {
    pub slot: Slot,
    pub output: VisionOutput,
}
/// Connect complete preprocessed tiles, including overview, to the actual
/// SigLIP encoder. Caller owns the marker mapping; no tokenizer IDs guessed.
pub fn encode(
    model: &VisionModel<'_>,
    tiled: &TiledImage,
    limits: ImageLimits,
    mut cancelled: impl FnMut() -> bool,
) -> Result<Vec<EncodedTile>> {
    let g = model.geometry();
    let side = mul(g.position_grid, g.patch)?;
    let n = add(mul(tiled.rows, tiled.cols)?, 1)?;
    if tiled.rows == 0 || tiled.cols == 0 || tiled.tiles.len() != n || n > limits.max_tiles {
        return Err(Error::Metadata("tile count"));
    }
    let patches = mul(g.position_grid, g.position_grid)?;
    let projected = mul(
        g.position_grid.div_ceil(g.merge),
        g.position_grid.div_ceil(g.merge),
    )?;
    let per = add(mul(patches, g.width)?, mul(projected, g.output_width)?)?;
    if mul(n, per)? > limits.max_embedding_scalars {
        return Err(Error::Limit("tile embeddings"));
    }
    let mut results = Vec::new();
    results
        .try_reserve_exact(n)
        .map_err(|_| Error::Allocation)?;
    for (i, t) in tiled.tiles.iter().enumerate() {
        let expected = if i == 0 {
            Slot::Overview
        } else {
            Slot::Tile {
                row: (i - 1) / tiled.cols,
                col: (i - 1) % tiled.cols,
            }
        };
        if t.slot != expected || t.image.width != side || t.image.height != side {
            return Err(Error::Metadata("tile geometry"));
        }
        if cancelled() {
            return Err(Error::Cancelled);
        }
        results.push(EncodedTile {
            slot: t.slot,
            output: model.encode_crop(t.image.view(), [0, 0], &mut cancelled)?,
        });
    }
    Ok(results)
}
