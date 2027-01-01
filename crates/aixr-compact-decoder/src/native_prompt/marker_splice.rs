//! Explicit image-placeholder replacement for standard sequential decoder
//! positions. Not a chat template, tokenizer, or implicit media fallback.
use super::{preflight, MediaEmbedding, Positioned, PromptItem};
use crate::{add, finite, mul, Error, Result, Session};

#[derive(Debug, Clone, Copy)]
pub struct MarkerLimits {
    pub max_images: usize,
    pub max_items: usize,
    pub max_embedding_scalars: usize,
}
impl Default for MarkerLimits {
    fn default() -> Self {
        Self {
            max_images: 64,
            max_items: 4096,
            max_embedding_scalars: 16 << 20,
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct MarkerReport {
    pub image_runs: usize,
    pub text_tokens: usize,
    pub replaced_tokens: usize,
    pub embedding_scalars: usize,
}

#[derive(Debug, Clone, Copy)]
pub struct MarkerGeometry {
    pub vocab: usize,
    pub width: usize,
    pub start: usize,
    pub max_position: usize,
}

/// Validate exact maximal image marker runs against caller-provided media
/// groups in order. A run contains one marker per embedding, not one marker
/// per image. Adjacent images without a separating text/control token are
/// deliberately not inferred; callers may explicitly coalesce those groups.
/// The media order is the supplied encoder order. Position is sequential
/// (including every image vector), not the separate axis-interleaved profile.
/// Markers themselves are never looked up in the token embedding matrix.
pub fn splice_markers(
    tokens: &[usize],
    marker: usize,
    images: &[&[MediaEmbedding]],
    geometry: MarkerGeometry,
    limits: MarkerLimits,
) -> Result<(Vec<Positioned>, MarkerReport)> {
    let MarkerGeometry {
        vocab,
        width,
        start,
        max_position,
    } = geometry;
    if marker >= vocab || width == 0 || tokens.is_empty() {
        return Err(Error::Metadata("marker signature"));
    }
    if tokens.len() > limits.max_items
        || images.len() > limits.max_images
        || add(start, tokens.len())? > max_position
    {
        return Err(Error::Limit("marked prompt positions/items"));
    }
    let mut report = MarkerReport {
        image_runs: 0,
        text_tokens: 0,
        replaced_tokens: 0,
        embedding_scalars: 0,
    };
    // Entire contract checked before allocating the positioned payload.
    let mut pos = 0;
    while pos < tokens.len() {
        if tokens[pos] != marker {
            if tokens[pos] >= vocab {
                return Err(Error::InvalidToken(tokens[pos]));
            }
            report.text_tokens = add(report.text_tokens, 1)?;
            pos += 1;
            continue;
        }
        let first = pos;
        while pos < tokens.len() && tokens[pos] == marker {
            pos += 1;
        }
        let group = images
            .get(report.image_runs)
            .ok_or(Error::Metadata("unbound image marker run"))?;
        if group.len() != pos - first || group.is_empty() {
            return Err(Error::Metadata("image marker/vector cardinality"));
        }
        report.image_runs = add(report.image_runs, 1)?;
        report.replaced_tokens = add(report.replaced_tokens, group.len())?;
        report.embedding_scalars = add(report.embedding_scalars, mul(group.len(), width)?)?;
        if report.embedding_scalars > limits.max_embedding_scalars {
            return Err(Error::Limit("marker embedding scalars"));
        }
        for v in *group {
            if v.values.len() != width {
                return Err(Error::Metadata("marker embedding width"));
            }
            finite(&v.values)?;
        }
    }
    if report.image_runs != images.len() {
        return Err(Error::Metadata("unused image group"));
    }
    let mut positioned = Vec::new();
    positioned
        .try_reserve_exact(tokens.len())
        .map_err(|_| Error::Allocation)?;
    let (mut run, mut item) = (0, 0);
    for (i, &token) in tokens.iter().enumerate() {
        let position = [add(start, i)?; 3];
        let value = if token == marker {
            let group = images[run];
            let value = PromptItem::Media(group[item].clone());
            item += 1;
            if item == group.len() {
                run += 1;
                item = 0;
            }
            value
        } else {
            PromptItem::Token(token)
        };
        positioned.push(Positioned {
            item: value,
            position,
        });
    }
    Ok((positioned, report))
}

impl Session<'_, '_> {
    /// Atomic native causal prefill through the resident standard decoder.
    /// No synthetic padding or marker lookup; cancellation/invalid marker
    /// metadata preserves the previous cache and position.
    pub fn append_marked(
        &mut self,
        tokens: &[usize],
        marker: usize,
        images: &[&[MediaEmbedding]],
        limits: MarkerLimits,
        cancelled: impl FnMut() -> bool,
    ) -> Result<(Vec<Vec<f32>>, MarkerReport)> {
        preflight(self.model, self.position, tokens.len(), usize::MAX)?;
        let cfg = self.model.config();
        let (items, report) = splice_markers(
            tokens,
            marker,
            images,
            MarkerGeometry {
                vocab: cfg.vocab,
                width: cfg.width,
                start: self.position,
                max_position: cfg.max_sequence,
            },
            limits,
        )?;
        Ok((self.append_positioned(&items, cancelled)?, report))
    }
}

/// Move overview and row-major tile projection vectors into one marker
/// group. Feature tensors are dropped after validation, not used as language
/// embeddings. All projected tiles must have the same rectangular local
/// grid and exact decoder width. This represents the encoder's explicitly
/// declared overview-first profile; other template orders must be mapped by
/// the caller instead of being silently reinterpreted.
pub fn collect_tile_embeddings(
    tiles: Vec<super::image_tiles::EncodedTile>,
    width: usize,
    limits: MarkerLimits,
) -> Result<Vec<MediaEmbedding>> {
    use super::image_tiles::Slot;
    if tiles.len() < 2
        || tiles.len() > limits.max_items
        || width == 0
        || !matches!(tiles[0].slot, Slot::Overview)
    {
        return Err(Error::Metadata("marker tile overview/count"));
    }
    let (rows, cols) = match tiles.last().unwrap().slot {
        Slot::Tile { row, col } => (add(row, 1)?, add(col, 1)?),
        Slot::Overview => return Err(Error::Metadata("marker tile order")),
    };
    if add(mul(rows, cols)?, 1)? != tiles.len() {
        return Err(Error::Metadata("marker tile grid"));
    }
    let base = &tiles[0].output.embeddings;
    let last = base.last().ok_or(Error::Metadata("empty projected tile"))?;
    let (er, ec) = (add(last.row, 1)?, add(last.col, 1)?);
    let count = mul(er, ec)?;
    let total = mul(count, tiles.len())?;
    if total > limits.max_items || mul(total, width)? > limits.max_embedding_scalars {
        return Err(Error::Limit("marker tile embeddings"));
    }
    for (i, t) in tiles.iter().enumerate() {
        let wanted = if i == 0 {
            Slot::Overview
        } else {
            Slot::Tile {
                row: (i - 1) / cols,
                col: (i - 1) % cols,
            }
        };
        if t.slot != wanted || t.output.embeddings.len() != count {
            return Err(Error::Metadata("marker tile projected grid"));
        }
        for (j, e) in t.output.embeddings.iter().enumerate() {
            if e.row != j / ec || e.col != j % ec || e.values.len() != width {
                return Err(Error::Metadata("marker tile vector geometry"));
            }
            finite(&e.values)?;
        }
    }
    let mut out = Vec::new();
    out.try_reserve_exact(total)
        .map_err(|_| Error::Allocation)?;
    for tile in tiles {
        out.extend(tile.output.embeddings);
    }
    Ok(out)
}
