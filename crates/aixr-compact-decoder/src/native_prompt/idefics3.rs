//! Explicit Idefics3 image-island template. The GPT2 GGUF vocabulary is
//! resolved by exact labels, rather than assuming hard-coded token IDs.
//! Text supplied by the caller is already tokenized; this module does not
//! infer or alter BOS/EOS/chat-template policy.
use super::image_tiles::{EncodedTile, Slot};
use super::{marker_splice::MarkerLimits, MediaEmbedding};
use crate::{add, finite, mul, Error, Result};
use aixr_gguf::{Gguf, Value};
use std::collections::BTreeMap;

#[derive(Clone, Debug)]
pub struct Idefics3Template {
    marker: usize,
    fake: usize,
    global: usize,
    newline: usize,
    double_newline: usize,
    rows: BTreeMap<(usize, usize), usize>,
    vocab: usize,
}
#[derive(Debug)]
pub struct Idefics3Prompt {
    pub tokens: Vec<usize>,
    /// Index into the supplied overview-first native encoded tile vector
    /// for every successive image marker run.
    pub image_order: Vec<usize>,
    pub marker: usize,
}
impl Idefics3Template {
    pub fn from_gpt2_gguf(g: &Gguf<'_>) -> Result<Self> {
        if g.metadata.get("tokenizer.ggml.model") != Some(&Value::String("gpt2")) {
            return Err(Error::Metadata("Idefics3 GPT2 vocabulary required"));
        }
        let labels = match g.metadata.get("tokenizer.ggml.tokens") {
            Some(Value::Array { kind: 8, items }) => items,
            _ => return Err(Error::Metadata("Idefics3 token labels")),
        };
        let mut vocab = Vec::new();
        vocab
            .try_reserve_exact(labels.len())
            .map_err(|_| Error::Allocation)?;
        for label in labels {
            match label {
                Value::String(s) => vocab.push(*s),
                _ => return Err(Error::Metadata("Idefics3 token label type")),
            }
        }
        Self::from_gpt2_labels(&vocab)
    }
    /// Resolve a GPT2 byte-encoded vocabulary, including literal special
    /// labels and encoded newline (U+010A surfaces as byte LF).
    pub fn from_gpt2_labels(labels: &[&str]) -> Result<Self> {
        let pick = |label: &str| {
            let mut ids = labels
                .iter()
                .enumerate()
                .filter_map(|(i, v)| (*v == label).then_some(i));
            let one = ids
                .next()
                .ok_or(Error::Metadata("Idefics3 required label missing"))?;
            if ids.next().is_some() {
                return Err(Error::Metadata("Idefics3 duplicate label"));
            }
            Ok(one)
        };
        let mut rows = BTreeMap::new();
        for (id, label) in labels.iter().enumerate() {
            if let Some(s) = label
                .strip_prefix("<row_")
                .and_then(|s| s.strip_suffix('>'))
            {
                if let Some((y, x)) = s.split_once("_col_") {
                    if let (Ok(y), Ok(x)) = (y.parse::<usize>(), x.parse::<usize>()) {
                        if y == 0
                            || x == 0
                            || format!("<row_{y}_col_{x}>") != *label
                            || rows.insert((y, x), id).is_some()
                        {
                            return Err(Error::Metadata(
                                "Idefics3 duplicate/noncanonical tile token",
                            ));
                        }
                    }
                }
            }
        }
        if rows.is_empty() {
            return Err(Error::Metadata("Idefics3 tile tokens missing"));
        }
        Ok(Self {
            marker: pick("<image>")?,
            fake: pick("<fake_token_around_image>")?,
            global: pick("<global-img>")?,
            newline: pick("Ċ")?,
            double_newline: pick("ĊĊ")?,
            rows,
            vocab: labels.len(),
        })
    }
    pub fn marker(&self) -> usize {
        self.marker
    }
    /// Local tiles are emitted row-major, separated by the exact model row
    /// delimiter, then the overview. Each image has one marker per vector.
    pub fn prepare(
        &self,
        rows: usize,
        cols: usize,
        vectors_per_tile: usize,
        prefix: &[usize],
        suffix: &[usize],
        limits: MarkerLimits,
    ) -> Result<Idefics3Prompt> {
        if rows == 0 || cols == 0 || vectors_per_tile == 0 {
            return Err(Error::Metadata("Idefics3 tile geometry"));
        }
        let local = mul(rows, cols)?;
        let count = add(local, 1)?;
        if count > limits.max_images {
            return Err(Error::Limit("Idefics3 image count"));
        }
        let total = add(
            add(prefix.len(), suffix.len())?,
            add(
                mul(count, vectors_per_tile)?,
                add(mul(local, 2)?, add(rows - 1, 4)?)?,
            )?,
        )?;
        if total > limits.max_items {
            return Err(Error::Limit("Idefics3 prompt items"));
        }
        if prefix
            .iter()
            .chain(suffix)
            .any(|&id| id >= self.vocab || id == self.marker)
        {
            return Err(Error::Metadata("Idefics3 text marker or vocabulary"));
        }
        // Resolve all grid labels before allocation.
        for r in 1..=rows {
            for c in 1..=cols {
                if !self.rows.contains_key(&(r, c)) {
                    return Err(Error::Metadata("Idefics3 missing grid position token"));
                }
            }
        }
        let mut tokens = Vec::new();
        tokens
            .try_reserve_exact(total)
            .map_err(|_| Error::Allocation)?;
        let mut image_order = Vec::new();
        image_order
            .try_reserve_exact(count)
            .map_err(|_| Error::Allocation)?;
        tokens.extend_from_slice(prefix);
        for r in 1..=rows {
            for c in 1..=cols {
                tokens.extend([self.fake, self.rows[&(r, c)]]);
                tokens.extend(std::iter::repeat_n(self.marker, vectors_per_tile));
                image_order.push((r - 1) * cols + c);
            }
            if r != rows {
                tokens.push(self.newline);
            }
        }
        tokens.extend([self.double_newline, self.fake, self.global]);
        tokens.extend(std::iter::repeat_n(self.marker, vectors_per_tile));
        tokens.push(self.fake);
        image_order.push(0);
        tokens.extend_from_slice(suffix);
        if tokens.len() != total {
            return Err(Error::Metadata("Idefics3 prompt count"));
        }
        Ok(Idefics3Prompt {
            tokens,
            image_order,
            marker: self.marker,
        })
    }
    /// Validate encoded tile geometry and return exact template order. No
    /// media feature values are guessed or substitutively generated.
    #[allow(clippy::too_many_arguments)] // explicit template geometry, token context and admission limits
    pub fn prepare_encoded<'a>(
        &self,
        tiles: &'a [EncodedTile],
        rows: usize,
        cols: usize,
        width: usize,
        prefix: &[usize],
        suffix: &[usize],
        limits: MarkerLimits,
    ) -> Result<(Idefics3Prompt, Vec<&'a [MediaEmbedding]>)> {
        let count = add(mul(rows, cols)?, 1)?;
        if tiles.len() != count || count < 2 || width == 0 {
            return Err(Error::Metadata("Idefics3 encoded tile count"));
        }
        let per = tiles[0].output.embeddings.len();
        if mul(mul(count, per)?, width)? > limits.max_embedding_scalars {
            return Err(Error::Limit("Idefics3 embedding scalars"));
        }
        let prompt = self.prepare(rows, cols, per, prefix, suffix, limits)?;
        for (i, t) in tiles.iter().enumerate() {
            let wanted = if i == 0 {
                Slot::Overview
            } else {
                Slot::Tile {
                    row: (i - 1) / cols,
                    col: (i - 1) % cols,
                }
            };
            if t.slot != wanted || t.output.embeddings.len() != per {
                return Err(Error::Metadata("Idefics3 encoded tile order"));
            }
            for v in &t.output.embeddings {
                if v.values.len() != width {
                    return Err(Error::Metadata("Idefics3 encoded vector width"));
                }
                finite(&v.values)?;
            }
        }
        let groups = prompt
            .image_order
            .iter()
            .map(|&i| tiles[i].output.embeddings.as_slice())
            .collect();
        Ok((prompt, groups))
    }
}
