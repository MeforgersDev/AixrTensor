//! Native explicit prompt projection and architecture-bound resident KV.
//! Explicit codec entrypoints; no provider or implicit architecture fallback.
use crate::pages::{Cache, PAGE_TOKENS};
use crate::{add, finite, mul, zeros, Error, Model, Result, Session};
use aixr_gguf::{Gguf, Value};
use sha2::{Digest, Sha256};
use std::sync::Arc;
pub mod idefics3;
pub mod image_tiles;
pub mod jpeg;
pub mod marker_splice;
pub mod png;
pub mod siglip;

#[derive(Clone, Copy, Debug)]
pub struct Limits {
    pub max_pixels: usize,
    pub max_patches: usize,
    pub max_weights: usize,
    pub max_work: usize,
    pub max_cache_bytes: usize,
    pub max_file_bytes: usize,
}
impl Default for Limits {
    fn default() -> Self {
        Self {
            max_pixels: 1 << 24,
            max_patches: 4096,
            max_weights: 1 << 24,
            max_work: 1 << 29,
            max_cache_bytes: 1 << 28,
            max_file_bytes: 1 << 28,
        }
    }
}
fn metadata_usize(g: &Gguf<'_>, name: &str) -> Result<usize> {
    match g.metadata.get(name) {
        Some(Value::U32(n)) if *n > 0 => Ok(*n as usize),
        _ => Err(Error::Metadata("projection integer metadata")),
    }
}
fn metadata_string<'a>(g: &Gguf<'a>, name: &str) -> Result<&'a str> {
    match g.metadata.get(name) {
        Some(Value::String(s)) => Ok(s),
        _ => Err(Error::Metadata("projection string metadata")),
    }
}
fn strict_metadata(g: &Gguf<'_>, allowed: &[&str]) -> Result<()> {
    if let Some(k) = g.metadata.keys().find(|&&k| {
        k != "general.alignment" && k != "general.architecture" && !allowed.contains(&k)
    }) {
        return Err(Error::UnknownMetadata((*k).into()));
    }
    Ok(())
}
fn weights(
    g: &Gguf<'_>,
    name: &str,
    shape: &[usize],
    total: &mut usize,
    lim: &Limits,
) -> Result<Vec<f32>> {
    let t = g.tensor(name)?;
    if t.descriptor().dimensions != shape {
        return Err(Error::Tensor(name.into()));
    }
    *total = add(*total, t.descriptor().elements)?;
    if *total > lim.max_weights {
        return Err(Error::Limit("projection weights"));
    }
    let x = t.decode()?;
    finite(&x)?;
    Ok(x)
}
fn affine(w: &[f32], bias: &[f32], x: &[f32]) -> Result<Vec<f32>> {
    if x.is_empty() || w.len() != mul(bias.len(), x.len())? {
        return Err(Error::Metadata("projection affine"));
    }
    let mut y = zeros(bias.len())?;
    for ((out, row), b) in y.iter_mut().zip(w.chunks_exact(x.len())).zip(bias) {
        *out = row.iter().zip(x).fold(*b, |s, (w, x)| s + w * x);
    }
    finite(&y)?;
    Ok(y)
}
fn rms(x: &[f32], scale: &[f32], eps: f32) -> Result<Vec<f32>> {
    if x.is_empty() || x.len() != scale.len() {
        return Err(Error::Metadata("projection rms"));
    }
    let den = (x.iter().map(|x| x * x).sum::<f32>() / x.len() as f32 + eps).sqrt();
    if !den.is_finite() || den <= 0. {
        return Err(Error::Nonfinite);
    }
    let y = x
        .iter()
        .zip(scale)
        .map(|(x, s)| x * s / den)
        .collect::<Vec<_>>();
    finite(&y)?;
    Ok(y)
}
fn gelu(x: f32) -> f32 {
    0.5 * x * (1. + (0.7978846 * x * (1. + 0.044715 * x * x)).tanh())
}
#[derive(Clone, Copy, Debug)]
pub struct RgbImage<'a> {
    pub width: usize,
    pub height: usize,
    pub row_stride: usize,
    pub bytes: &'a [u8],
}
#[derive(Clone, Debug, PartialEq)]
pub struct MediaEmbedding {
    pub row: usize,
    pub col: usize,
    pub values: Vec<f32>,
}
pub struct Projector {
    patch: usize,
    hidden: usize,
    width: usize,
    mean: Vec<f32>,
    scale: Vec<f32>,
    patch_w: Vec<f32>,
    patch_b: Vec<f32>,
    project_w: Vec<f32>,
    project_b: Vec<f32>,
    limits: Limits,
}
impl Projector {
    /// Explicit GGUF native RGB patch-MLP dialect (not a generic CLIP loader).
    pub fn load(bytes: &[u8], limits: Limits) -> Result<Self> {
        if bytes.len() > limits.max_file_bytes {
            return Err(Error::Limit("projector file"));
        }
        let g = aixr_gguf::parse(bytes, &aixr_gguf::Limits::default())?;
        if metadata_string(&g, "general.architecture")? != "aixr-rgb-patch-v1"
            || g.descriptors().len() != 6
        {
            return Err(Error::Metadata("projector architecture/tensors"));
        }
        strict_metadata(&g, &["aixr.patch", "aixr.hidden", "aixr.width"])?;
        let patch = metadata_usize(&g, "aixr.patch")?;
        let hidden = metadata_usize(&g, "aixr.hidden")?;
        let width = metadata_usize(&g, "aixr.width")?;
        let patch_elements = mul(mul(patch, patch)?, 3)?;
        let mut count = 0;
        let mean = weights(&g, "pixel.mean", &[3], &mut count, &limits)?;
        let scale = weights(&g, "pixel.scale", &[3], &mut count, &limits)?;
        if scale.iter().any(|x| *x <= 0.) {
            return Err(Error::Metadata("pixel scale"));
        }
        Ok(Self {
            patch,
            hidden,
            width,
            mean,
            scale,
            patch_w: weights(
                &g,
                "patch.weight",
                &[patch_elements, hidden],
                &mut count,
                &limits,
            )?,
            patch_b: weights(&g, "patch.bias", &[hidden], &mut count, &limits)?,
            project_w: weights(&g, "project.weight", &[hidden, width], &mut count, &limits)?,
            project_b: weights(&g, "project.bias", &[width], &mut count, &limits)?,
            limits,
        })
    }
    pub fn width(&self) -> usize {
        self.width
    }
    pub fn encode(
        &self,
        image: RgbImage<'_>,
        mut cancelled: impl FnMut() -> bool,
    ) -> Result<Vec<MediaEmbedding>> {
        let stride = mul(image.width, 3)?;
        let pixels = mul(image.width, image.height)?;
        if image.width == 0
            || image.height == 0
            || image.row_stride < stride
            || pixels > self.limits.max_pixels
            || !image.width.is_multiple_of(self.patch)
            || !image.height.is_multiple_of(self.patch)
        {
            return Err(Error::Metadata("RGB patch geometry"));
        }
        let extent = add(mul(image.height - 1, image.row_stride)?, stride)?;
        if extent > image.bytes.len() {
            return Err(Error::Metadata("RGB stride extent"));
        }
        let (rows, cols) = (image.height / self.patch, image.width / self.patch);
        let patches = mul(rows, cols)?;
        if patches > self.limits.max_patches
            || mul(
                patches,
                mul(
                    self.hidden,
                    add(mul(mul(self.patch, self.patch)?, 3)?, self.width)?,
                )?,
            )? > self.limits.max_work
        {
            return Err(Error::Limit("RGB projection work"));
        }
        let mut result = Vec::new();
        result
            .try_reserve_exact(patches)
            .map_err(|_| Error::Allocation)?;
        let mut tile = zeros(mul(mul(self.patch, self.patch)?, 3)?)?;
        for row in 0..rows {
            for col in 0..cols {
                if cancelled() {
                    return Err(Error::Cancelled);
                }
                let mut i = 0;
                for y in 0..self.patch {
                    for x in 0..self.patch {
                        let pixel =
                            (row * self.patch + y) * image.row_stride + (col * self.patch + x) * 3;
                        for c in 0..3 {
                            tile[i] = (image.bytes[pixel + c] as f32 / 255. - self.mean[c])
                                * self.scale[c];
                            i += 1;
                        }
                    }
                }
                let mut hidden = affine(&self.patch_w, &self.patch_b, &tile)?;
                hidden.iter_mut().for_each(|x| *x = gelu(*x));
                result.push(MediaEmbedding {
                    row,
                    col,
                    values: affine(&self.project_w, &self.project_b, &hidden)?,
                });
            }
        }
        if cancelled() {
            return Err(Error::Cancelled);
        }
        Ok(result)
    }
}
#[derive(Clone, Debug, PartialEq)]
pub enum PromptItem {
    Token(usize),
    Media(MediaEmbedding),
}
#[derive(Clone, Debug, PartialEq)]
pub struct Positioned {
    pub item: PromptItem,
    pub position: [usize; 3],
}
pub enum Span<'a> {
    Text(&'a [usize]),
    Image(&'a [MediaEmbedding]),
}
/// Ragged text/media positions: each image span owns a bounded rectangular
/// row-major grid. Following text advances after the max occupied axis.
/// This is a declared axis-interleaved profile, not Qwen2VL compatibility.
pub fn position_spans(
    spans: &[Span<'_>],
    max_items: usize,
    max_position: usize,
) -> Result<Vec<Positioned>> {
    position_spans_from(spans, 0, max_items, max_position).map(|(items, _)| items)
}
fn position_spans_from(
    spans: &[Span<'_>],
    mut base: usize,
    max_items: usize,
    max_position: usize,
) -> Result<(Vec<Positioned>, usize)> {
    let mut result = Vec::new();
    if base > max_position {
        return Err(Error::Limit("prompt start axis"));
    }
    for span in spans {
        match span {
            Span::Text(tokens) => {
                if add(result.len(), tokens.len())? > max_items {
                    return Err(Error::Limit("prompt items"));
                }
                result
                    .try_reserve(tokens.len())
                    .map_err(|_| Error::Allocation)?;
                for &t in *tokens {
                    if base >= max_position {
                        return Err(Error::Limit("prompt positions"));
                    }
                    result.push(Positioned {
                        item: PromptItem::Token(t),
                        position: [base; 3],
                    });
                    base = add(base, 1)?;
                }
            }
            Span::Image(patches) => {
                let last = patches.last().ok_or(Error::Metadata("empty image span"))?;
                let cols = add(last.col, 1)?;
                let rows = add(last.row, 1)?;
                if mul(rows, cols)? != patches.len()
                    || add(result.len(), patches.len())? > max_items
                {
                    return Err(Error::Metadata("ragged image grid"));
                }
                let end = add(base, rows.max(cols))?;
                if end > max_position {
                    return Err(Error::Limit("prompt positions"));
                }
                result
                    .try_reserve(patches.len())
                    .map_err(|_| Error::Allocation)?;
                for (i, p) in patches.iter().enumerate() {
                    if p.row != i / cols || p.col != i % cols {
                        return Err(Error::Metadata("image position order"));
                    }
                    result.push(Positioned {
                        item: PromptItem::Media(p.clone()),
                        position: [base, add(base, p.row)?, add(base, p.col)?],
                    });
                }
                base = end;
            }
        }
    }
    Ok((result, base))
}
fn preflight(model: &Model<'_>, start: usize, count: usize, max_work: usize) -> Result<usize> {
    let c = model.config();
    let end = add(start, count)?;
    if end > c.max_sequence || mul(count, c.vocab)? > c.max_elements {
        return Err(Error::Limit("prompt sequence/output"));
    }
    let mut terms = mul(count, model.projection_terms)?;
    let per = mul(mul(2, model.query_width()?)?, c.layers)?;
    for i in start..end {
        terms = add(terms, mul(i + 1, per)?)?;
    }
    if terms > model.max_dot_terms.min(max_work) {
        return Err(Error::Limit("prompt work"));
    }
    Ok(end)
}
fn embedding(model: &Model<'_>, item: &PromptItem) -> Result<Vec<f32>> {
    match item {
        PromptItem::Token(t) => {
            if *t >= model.config.vocab {
                return Err(Error::InvalidToken(*t));
            }
            model.embed(*t)
        }
        PromptItem::Media(m) => {
            if m.values.len() != model.config.width {
                return Err(Error::Metadata("media embedding width"));
            }
            finite(&m.values)?;
            Ok(m.values.clone())
        }
    }
}
impl Session<'_, '_> {
    /// Run media/text into the actual resident decoder. Atomic fork preserves
    /// all old backing/visibility on cancellation, invalid input or arithmetic.
    pub fn append_positioned(
        &mut self,
        items: &[Positioned],
        mut cancelled: impl FnMut() -> bool,
    ) -> Result<Vec<Vec<f32>>> {
        preflight(self.model, self.position, items.len(), usize::MAX)?;
        for item in items {
            if item
                .position
                .iter()
                .any(|x| *x >= self.model.config.max_sequence)
            {
                return Err(Error::Limit("axis position"));
            }
        }
        let mut next = self.fork()?;
        let mut result = Vec::new();
        result
            .try_reserve_exact(items.len())
            .map_err(|_| Error::Allocation)?;
        for item in items {
            if cancelled() {
                return Err(Error::Cancelled);
            }
            result.push(
                next.step_input(embedding(self.model, &item.item)?, item.position)?
                    .0,
            );
        }
        if cancelled() {
            return Err(Error::Cancelled);
        }
        *self = next;
        Ok(result)
    }
}

/// Multi-axis text/media session maintains logical sequence and next rotary
/// base separately. Rewind is restricted to committed complete span
/// boundaries; a half image can never be mistaken for a full grid.
pub struct PromptSession<'m, 'd> {
    native: Session<'m, 'd>,
    axes: Vec<(usize, usize)>,
    next_axis: usize,
}
impl<'m, 'd> PromptSession<'m, 'd> {
    pub fn new(model: &'m Model<'d>) -> Result<Self> {
        Ok(Self {
            native: model.session()?,
            axes: vec![(0, 0)],
            next_axis: 0,
        })
    }
    pub fn position(&self) -> usize {
        self.native.position()
    }
    pub fn next_axis(&self) -> usize {
        self.next_axis
    }
    pub fn fork(&self) -> Result<Self> {
        Ok(Self {
            native: self.native.fork()?,
            axes: self.axes.clone(),
            next_axis: self.next_axis,
        })
    }
    pub fn rewind(&mut self, position: usize) -> Result<()> {
        let i = self
            .axes
            .binary_search_by_key(&position, |x| x.0)
            .map_err(|_| Error::Rewind)?;
        self.native.rewind(position)?;
        self.next_axis = self.axes[i].1;
        self.axes.truncate(i + 1);
        Ok(())
    }
    pub fn append(
        &mut self,
        spans: &[Span<'_>],
        mut cancelled: impl FnMut() -> bool,
    ) -> Result<Vec<Vec<f32>>> {
        let max = self.native.model.config.max_sequence;
        let mut next = self.fork()?;
        let mut out = Vec::new();
        let mut item_count = 0usize;
        for s in spans {
            let count = match s {
                Span::Text(t) => t.len(),
                Span::Image(p) => {
                    if p.iter()
                        .any(|x| x.values.len() != self.native.model.config.width)
                    {
                        return Err(Error::Metadata("media embedding width"));
                    }
                    p.len()
                }
            };
            item_count = add(item_count, count)?;
        }
        preflight(self.native.model, self.position(), item_count, usize::MAX)?;
        out.try_reserve_exact(item_count)
            .map_err(|_| Error::Allocation)?;
        // Validate all geometry and compute each span with a bounded private
        // copy; publish no positions, outputs, or cache until entire call succeeds.
        for span in spans {
            if cancelled() {
                return Err(Error::Cancelled);
            }
            let (items, end) = position_spans_from(
                std::slice::from_ref(span),
                next.next_axis,
                max - next.position(),
                max,
            )?;
            let start = next.position();
            out.extend(next.native.append_positioned(&items, &mut cancelled)?);
            match span {
                Span::Text(t) => {
                    for i in 0..t.len() {
                        next.axes.push((start + i + 1, next.next_axis + i + 1));
                    }
                }
                Span::Image(_) => next.axes.push((next.position(), end)),
            }
            next.next_axis = end;
        }
        if cancelled() {
            return Err(Error::Cancelled);
        }
        *self = next;
        Ok(out)
    }
}
/// Architecture declared source layer. All native standard-family layers
/// have one uniform head geometry, no sliding-window, one rotary profile.
/// The map is earlier-only, transitive aliases resolve to one cache slot.
pub struct SharedKv<'m, 'd> {
    model: &'m Model<'d>,
    mapping: Vec<usize>,
    sources: Vec<usize>,
    caches: Vec<Cache>,
    position: usize,
    limits: Limits,
}
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct KvReport {
    pub logical_bytes: usize,
    pub resident_payload_bytes: usize,
    pub physical_backing_bytes: usize,
    pub pages: usize,
    pub shared_prefix_pages: usize,
}
impl<'m, 'd> SharedKv<'m, 'd> {
    /// Architecture descriptor is an independent GGUF metadata-only sidecar
    /// authenticated to the exact loaded trunk fingerprint. Uniform resident
    /// standard-family layout is required by the trunk loader.
    pub fn load_plan(model: &'m Model<'d>, bytes: &[u8], limits: Limits) -> Result<Self> {
        if bytes.len() > limits.max_file_bytes {
            return Err(Error::Limit("shared KV descriptor file"));
        }
        let g = aixr_gguf::parse(bytes, &Default::default())?;
        if metadata_string(&g, "general.architecture")? != "aixr-shared-kv-v1"
            || !g.descriptors().is_empty()
            || metadata_string(&g, "aixr.kv.profile")? != "uniform-causal"
            || metadata_string(&g, "aixr.trunk.sha256")? != Predictor::trunk_identity(model)
        {
            return Err(Error::Metadata("shared KV descriptor identity"));
        }
        strict_metadata(
            &g,
            &["aixr.kv.profile", "aixr.trunk.sha256", "aixr.kv.sources"],
        )?;
        let sources = match g.metadata.get("aixr.kv.sources") {
            Some(Value::Array { kind: 4, items }) if items.len() == model.config.layers => items
                .iter()
                .map(|item| match item {
                    Value::U32(n) => Ok(*n as usize),
                    _ => Err(Error::Metadata("shared KV source type")),
                })
                .collect::<Result<Vec<_>>>()?,
            _ => return Err(Error::Metadata("shared KV source array")),
        };
        Self::new(model, &sources, limits)
    }

    pub fn new(model: &'m Model<'d>, sources: &[usize], limits: Limits) -> Result<Self> {
        if sources.len() != model.config.layers {
            return Err(Error::Metadata("KV source count"));
        }
        let mut mapping = Vec::new();
        let mut caches = Vec::new();
        for (i, &source) in sources.iter().enumerate() {
            if source > i {
                return Err(Error::Metadata("KV source must be self or earlier layer"));
            }
            let slot = if source == i {
                let id = caches.len();
                caches.push(Cache::empty());
                id
            } else {
                mapping[source]
            };
            mapping.push(slot);
        }
        Ok(Self {
            model,
            mapping,
            sources: sources.to_vec(),
            caches,
            position: 0,
            limits,
        })
    }
    pub fn position(&self) -> usize {
        self.position
    }
    pub fn sources(&self) -> &[usize] {
        &self.sources
    }
    pub fn fork(&self) -> Result<Self> {
        Ok(Self {
            model: self.model,
            mapping: self.mapping.clone(),
            sources: self.sources.clone(),
            caches: self.caches.iter().map(Cache::fork).collect::<Result<_>>()?,
            position: self.position,
            limits: self.limits,
        })
    }
    pub fn rewind(&mut self, position: usize) -> Result<()> {
        if position > self.position {
            return Err(Error::Rewind);
        }
        for c in &mut self.caches {
            c.truncate(position)
        }
        self.position = position;
        Ok(())
    }
    pub fn report(&self) -> Result<KvReport> {
        let per = mul(mul(self.position, self.model.kv_width()?)?, 8)?;
        let mut report = KvReport {
            logical_bytes: mul(per, self.sources.len())?,
            resident_payload_bytes: mul(per, self.caches.len())?,
            physical_backing_bytes: 0,
            pages: 0,
            shared_prefix_pages: 0,
        };
        for c in &self.caches {
            if c.visible() != self.position {
                return Err(Error::Snapshot("cross-layer KV length"));
            }
            for p in c.pages() {
                report.pages = add(report.pages, 1)?;
                report.physical_backing_bytes = add(report.physical_backing_bytes, p.bytes()?)?;
                report.shared_prefix_pages = add(
                    report.shared_prefix_pages,
                    usize::from(Arc::strong_count(p) > 1),
                )?;
            }
        }
        Ok(report)
    }
    pub fn append(
        &mut self,
        tokens: &[usize],
        mut cancelled: impl FnMut() -> bool,
    ) -> Result<Vec<Vec<f32>>> {
        let end = preflight(
            self.model,
            self.position,
            tokens.len(),
            self.limits.max_work,
        )?;
        let slots =
            mul(end.div_ceil(PAGE_TOKENS), PAGE_TOKENS)?.min(self.model.config.max_sequence);
        if mul(
            mul(mul(slots, self.model.kv_width()?)?, 8)?,
            self.caches.len(),
        )? > self.limits.max_cache_bytes
        {
            return Err(Error::Limit("shared KV backing cap"));
        }
        if let Some(&t) = tokens.iter().find(|&&t| t >= self.model.config.vocab) {
            return Err(Error::InvalidToken(t));
        }
        let mut next = self.fork()?;
        let mut out = Vec::new();
        out.try_reserve_exact(tokens.len())
            .map_err(|_| Error::Allocation)?;
        for &t in tokens {
            if cancelled() {
                return Err(Error::Cancelled);
            }
            out.push(
                crate::execution::run_input(
                    self.model,
                    &mut next.caches,
                    self.model.embed(t)?,
                    [next.position; 3],
                    Some(&next.mapping),
                )?
                .0,
            );
            next.position = add(next.position, 1)?;
        }
        if cancelled() {
            return Err(Error::Cancelled);
        }
        if next.report()?.physical_backing_bytes > self.limits.max_cache_bytes {
            return Err(Error::Limit("shared KV actual backing cap"));
        }
        *self = next;
        Ok(out)
    }
}

fn push_word(out: &mut Vec<u8>, n: usize) -> Result<()> {
    out.extend(u64::try_from(n).map_err(|_| Error::Overflow)?.to_le_bytes());
    Ok(())
}
fn read_word(bytes: &[u8], cursor: &mut usize) -> Result<usize> {
    let end = add(*cursor, 8)?;
    let raw = bytes
        .get(*cursor..end)
        .ok_or(Error::Snapshot("native prompt truncated word"))?;
    *cursor = end;
    usize::try_from(u64::from_le_bytes(raw.try_into().expect("word size")))
        .map_err(|_| Error::Overflow)
}
fn read_floats(bytes: &[u8], cursor: &mut usize, n: usize) -> Result<Vec<f32>> {
    let end = add(*cursor, mul(n, 4)?)?;
    let raw = bytes
        .get(*cursor..end)
        .ok_or(Error::Snapshot("native prompt truncated payload"))?;
    let mut vals = zeros(n)?;
    for (v, w) in vals.iter_mut().zip(raw.as_chunks::<4>().0) {
        *v = f32::from_le_bytes(*w);
    }
    finite(&vals)?;
    *cursor = end;
    Ok(vals)
}
fn checked_payload(bytes: &[u8], max: usize, min: usize) -> Result<&[u8]> {
    if bytes.len() > max {
        return Err(Error::Limit("native prompt checkpoint bytes"));
    }
    if bytes.len() < add(min, 32)? {
        return Err(Error::Snapshot("native prompt checkpoint size"));
    }
    let end = bytes.len() - 32;
    if Sha256::digest(&bytes[..end])[..] != bytes[end..] {
        return Err(Error::Snapshot("native prompt checkpoint checksum"));
    }
    Ok(&bytes[..end])
}
impl<'m, 'd> SharedKv<'m, 'd> {
    /// Only source KV payloads serialized, with exact architecture map and
    /// model fingerprint. Alias readers never own duplicate cache storage.
    pub fn snapshot(&self, max_bytes: usize) -> Result<Vec<u8>> {
        let report = self.report()?;
        let size = add(
            add(
                add(56, mul(self.sources.len(), 8)?)?,
                report.resident_payload_bytes,
            )?,
            32,
        )?;
        if size > max_bytes {
            return Err(Error::Limit("shared KV snapshot bytes"));
        }
        let mut out = Vec::new();
        out.try_reserve_exact(size).map_err(|_| Error::Allocation)?;
        out.extend(b"AXKVSH01");
        out.extend(self.model.fingerprint);
        push_word(&mut out, self.position)?;
        push_word(&mut out, self.sources.len())?;
        for &n in &self.sources {
            push_word(&mut out, n)?;
        }
        let width = self.model.kv_width()?;
        for c in &self.caches {
            for (k, v) in c.keys(width).zip(c.values(width)) {
                finite(k)?;
                finite(v)?;
                for x in k.iter().chain(v) {
                    out.extend(x.to_le_bytes());
                }
            }
        }
        if add(out.len(), 32)? != size {
            return Err(Error::Snapshot("shared KV snapshot payload"));
        }
        let checksum = Sha256::digest(&out);
        out.extend(checksum);
        Ok(out)
    }
    pub fn restore(
        model: &'m Model<'d>,
        sources: &[usize],
        limits: Limits,
        bytes: &[u8],
        max_bytes: usize,
    ) -> Result<Self> {
        let raw = checked_payload(bytes, max_bytes, 56)?;
        if &raw[..8] != b"AXKVSH01" || raw[8..40] != model.fingerprint {
            return Err(Error::Snapshot("shared KV model identity"));
        }
        let mut cursor = 40;
        let position = read_word(raw, &mut cursor)?;
        let count = read_word(raw, &mut cursor)?;
        if count != sources.len() || position > model.config.max_sequence {
            return Err(Error::Snapshot("shared KV geometry"));
        }
        for &n in sources {
            if read_word(raw, &mut cursor)? != n {
                return Err(Error::Snapshot("shared KV plan identity"));
            }
        }
        let mut s = Self::new(model, sources, limits)?;
        let width = model.kv_width()?;
        let expected = add(cursor, mul(mul(mul(position, width)?, 8)?, s.caches.len())?)?;
        if expected != raw.len() {
            return Err(Error::Snapshot("shared KV payload length"));
        }
        let slots =
            mul(position.div_ceil(PAGE_TOKENS), PAGE_TOKENS)?.min(model.config.max_sequence);
        if mul(mul(mul(slots, width)?, 8)?, s.caches.len())? > limits.max_cache_bytes {
            return Err(Error::Limit("shared KV restore cap"));
        }
        for c in &mut s.caches {
            c.reserve_tokens(position)?;
            for _ in 0..position {
                let k = read_floats(raw, &mut cursor, width)?;
                let v = read_floats(raw, &mut cursor, width)?;
                c.append(&k, &v, width, model.config.max_sequence)?;
            }
        }
        if cursor != raw.len() {
            return Err(Error::Snapshot("shared KV trailing payload"));
        }
        s.position = position;
        if s.report()?.physical_backing_bytes > limits.max_cache_bytes {
            return Err(Error::Limit("shared KV restore actual cap"));
        }
        Ok(s)
    }
}
/// Explicit learned predictor block. It loads normalized embedding/hidden
/// projection, residual gated MLP and vocabulary classifier tensors.
pub struct Predictor {
    width: usize,
    vocab: usize,
    hidden: usize,
    token_norm: Vec<f32>,
    state_norm: Vec<f32>,
    projection: Vec<f32>,
    projection_bias: Vec<f32>,
    gate: Vec<f32>,
    up: Vec<f32>,
    down: Vec<f32>,
    output: Vec<f32>,
    output_bias: Vec<f32>,
    fingerprint: [u8; 32],
    trunk: [u8; 32],
    limits: Limits,
}
impl Predictor {
    pub fn load(bytes: &[u8], model: &Model<'_>, limits: Limits) -> Result<Self> {
        if bytes.len() > limits.max_file_bytes {
            return Err(Error::Limit("predictor file"));
        }
        let g = aixr_gguf::parse(bytes, &Default::default())?;
        if metadata_string(&g, "general.architecture")? != "aixr-nextn-v1"
            || g.descriptors().len() != 9
        {
            return Err(Error::Metadata("predictor tensor set"));
        }
        strict_metadata(
            &g,
            &[
                "aixr.width",
                "aixr.vocab",
                "aixr.hidden",
                "aixr.trunk.sha256",
            ],
        )?;
        let width = metadata_usize(&g, "aixr.width")?;
        let vocab = metadata_usize(&g, "aixr.vocab")?;
        let hidden = metadata_usize(&g, "aixr.hidden")?;
        if width != model.config.width || vocab != model.config.vocab {
            return Err(Error::Metadata("predictor trunk geometry"));
        }
        let fingerprint = metadata_string(&g, "aixr.trunk.sha256")?;
        let want = model
            .fingerprint
            .iter()
            .map(|b| format!("{b:02x}"))
            .collect::<String>();
        if fingerprint != want {
            return Err(Error::Metadata("predictor trunk fingerprint"));
        }
        let mut count = 0;
        Ok(Self {
            width,
            vocab,
            hidden,
            token_norm: weights(&g, "nextn.enorm", &[width], &mut count, &limits)?,
            state_norm: weights(&g, "nextn.hnorm", &[width], &mut count, &limits)?,
            projection: weights(
                &g,
                "nextn.eh_proj",
                &[mul(width, 2)?, width],
                &mut count,
                &limits,
            )?,
            projection_bias: weights(&g, "nextn.eh_bias", &[width], &mut count, &limits)?,
            gate: weights(&g, "nextn.gate", &[width, hidden], &mut count, &limits)?,
            up: weights(&g, "nextn.up", &[width, hidden], &mut count, &limits)?,
            down: weights(&g, "nextn.down", &[hidden, width], &mut count, &limits)?,
            output: weights(&g, "nextn.output", &[width, vocab], &mut count, &limits)?,
            output_bias: weights(&g, "nextn.output_bias", &[vocab], &mut count, &limits)?,
            fingerprint: Sha256::digest(bytes).into(),
            trunk: model.fingerprint,
            limits,
        })
    }
    pub fn fingerprint(&self) -> [u8; 32] {
        self.fingerprint
    }
    pub fn trunk_identity(model: &Model<'_>) -> String {
        model
            .fingerprint
            .iter()
            .map(|b| format!("{b:02x}"))
            .collect()
    }
    fn project_state(&self, embedding: &[f32], hidden: &[f32]) -> Result<Vec<f32>> {
        if embedding.len() != self.width || hidden.len() != self.width {
            return Err(Error::Metadata("predictor hidden geometry"));
        }
        let mut state = rms(embedding, &self.token_norm, 1e-5)?;
        state.extend(rms(hidden, &self.state_norm, 1e-5)?);
        let mut state = affine(&self.projection, &self.projection_bias, &state)?;
        let mut gate = affine(&self.gate, &zeros(self.hidden)?, &state)?;
        let up = affine(&self.up, &zeros(self.hidden)?, &state)?;
        for (g, u) in gate.iter_mut().zip(up) {
            *g = *g / (1. + (-*g).exp()) * u;
        }
        let down = affine(&self.down, &zeros(self.width)?, &gate)?;
        for (x, d) in state.iter_mut().zip(down) {
            *x += d;
        }
        finite(&state)?;
        Ok(state)
    }
    pub fn predict(&self, embedding: &[f32], hidden: &[f32]) -> Result<(Vec<f32>, Vec<f32>)> {
        let state = self.project_state(embedding, hidden)?;
        let logits = affine(&self.output, &self.output_bias, &state)?;
        Ok((state, logits))
    }
}

#[derive(Clone, Copy, Debug)]
pub struct FitConfig {
    pub epochs: usize,
    pub learning_rate: f32,
    pub max_examples: usize,
    pub max_terms: usize,
}
#[derive(Clone, Copy, Debug)]
pub struct FitReport {
    pub examples: usize,
    pub steps: usize,
    pub initial_loss: f64,
    pub final_loss: f64,
    pub initial_matches: usize,
    pub final_matches: usize,
}
fn classifier_loss(rows: &[(Vec<f32>, usize)], w: &[f32], b: &[f32]) -> Result<(f64, usize)> {
    let mut loss = 0f64;
    let mut matches = 0;
    for (row, label) in rows {
        let y = affine(w, b, row)?;
        let max = y.iter().copied().fold(f32::NEG_INFINITY, f32::max);
        let sum = y.iter().map(|y| f64::from(*y - max).exp()).sum::<f64>();
        loss += sum.ln() + f64::from(max - y[*label]);
        matches += usize::from(greedy(&y)? == *label);
    }
    Ok((loss / rows.len() as f64, matches))
}
impl Predictor {
    /// Native distillation of the loaded predictor classifier from actual
    /// target decoder hidden states/greedy labels. All trunk and hidden
    /// projection tensors stay frozen; train the vocabulary head by CE SGD.
    /// Bounded work and transactional cancellation preserve old parameters.
    pub fn fit_classifier(
        &mut self,
        model: &Model<'_>,
        histories: &[&[usize]],
        cfg: FitConfig,
        mut cancelled: impl FnMut() -> bool,
    ) -> Result<FitReport> {
        if self.trunk != model.fingerprint
            || cfg.epochs == 0
            || cfg.epochs > 512
            || !cfg.learning_rate.is_finite()
            || cfg.learning_rate <= 0.
            || cfg.learning_rate > 1.
            || histories.is_empty()
        {
            return Err(Error::Metadata("predictor training config"));
        }
        let examples = histories.iter().try_fold(0usize, |n, h| add(n, h.len()))?;
        if examples == 0
            || examples > cfg.max_examples
            || mul(examples, self.width)? > model.config.max_elements
            || mul(
                mul(mul(examples, cfg.epochs)?, self.width)?,
                mul(self.vocab, 3)?,
            )? > cfg.max_terms.min(self.limits.max_work)
        {
            return Err(Error::Limit("predictor training work"));
        }
        let total_teacher = histories.iter().try_fold(0usize, |sum, h| {
            let per = mul(mul(2, model.query_width()?)?, model.config.layers)?;
            let sequence_terms = mul(mul(h.len(), add(h.len(), 1)?)? / 2, per)?;
            add(
                sum,
                add(mul(h.len(), model.projection_terms)?, sequence_terms)?,
            )
        })?;
        if total_teacher > self.limits.max_work {
            return Err(Error::Limit("predictor teacher work"));
        }
        let mut rows = Vec::new();
        rows.try_reserve_exact(examples)
            .map_err(|_| Error::Allocation)?;
        for history in histories {
            preflight(model, 0, history.len(), self.limits.max_work)?;
            let mut session = model.session()?;
            for &token in *history {
                if cancelled() {
                    return Err(Error::Cancelled);
                }
                let emb = embedding(model, &PromptItem::Token(token))?;
                let (logits, hidden) = session.step_input(emb.clone(), [session.position(); 3])?;
                rows.push((self.project_state(&emb, &hidden)?, greedy(&logits)?));
            }
        }
        let mut w = self.output.clone();
        let mut b = self.output_bias.clone();
        let (initial_loss, initial_matches) = classifier_loss(&rows, &w, &b)?;
        for _ in 0..cfg.epochs {
            for (row, label) in &rows {
                if cancelled() {
                    return Err(Error::Cancelled);
                }
                let logits = affine(&w, &b, row)?;
                let max = logits.iter().copied().fold(f32::NEG_INFINITY, f32::max);
                let sum = logits
                    .iter()
                    .map(|x| f64::from(*x - max).exp())
                    .sum::<f64>();
                for (i, (&logit, weights)) in logits
                    .iter()
                    .zip(w.chunks_exact_mut(self.width))
                    .enumerate()
                {
                    let err = (f64::from(logit - max).exp() / sum
                        - (if i == *label { 1. } else { 0. })) as f32;
                    b[i] -= cfg.learning_rate * err;
                    for (w, x) in weights.iter_mut().zip(row) {
                        *w -= cfg.learning_rate * err * x;
                    }
                }
                finite(&w)?;
                finite(&b)?;
            }
        }
        let (final_loss, final_matches) = classifier_loss(&rows, &w, &b)?;
        if cancelled() {
            return Err(Error::Cancelled);
        }
        let old_w = std::mem::replace(&mut self.output, w);
        let old_b = std::mem::replace(&mut self.output_bias, b);
        match self.export() {
            Ok(bytes) => self.fingerprint = Sha256::digest(bytes).into(),
            Err(error) => {
                self.output = old_w;
                self.output_bias = old_b;
                return Err(error);
            }
        }
        Ok(FitReport {
            examples,
            steps: mul(examples, cfg.epochs)?,
            initial_loss,
            final_loss,
            initial_matches,
            final_matches,
        })
    }
    /// Serialize the actually learned state in the same checked GGUF dialect.
    pub fn export(&self) -> Result<Vec<u8>> {
        use aixr_gguf::{
            writer::{self, TensorSpec},
            Type,
        };
        use std::collections::BTreeMap;
        let trunk = self
            .trunk
            .iter()
            .map(|b| format!("{b:02x}"))
            .collect::<String>();
        let meta = BTreeMap::from([
            ("general.architecture", Value::String("aixr-nextn-v1")),
            ("aixr.trunk.sha256", Value::String(&trunk)),
            (
                "aixr.width",
                Value::U32(u32::try_from(self.width).map_err(|_| Error::Overflow)?),
            ),
            (
                "aixr.vocab",
                Value::U32(u32::try_from(self.vocab).map_err(|_| Error::Overflow)?),
            ),
            (
                "aixr.hidden",
                Value::U32(u32::try_from(self.hidden).map_err(|_| Error::Overflow)?),
            ),
        ]);
        let tensors = BTreeMap::from([
            ("nextn.enorm", (vec![self.width], &self.token_norm)),
            ("nextn.hnorm", (vec![self.width], &self.state_norm)),
            (
                "nextn.eh_proj",
                (vec![mul(self.width, 2)?, self.width], &self.projection),
            ),
            ("nextn.eh_bias", (vec![self.width], &self.projection_bias)),
            ("nextn.gate", (vec![self.width, self.hidden], &self.gate)),
            ("nextn.up", (vec![self.width, self.hidden], &self.up)),
            ("nextn.down", (vec![self.hidden, self.width], &self.down)),
            ("nextn.output", (vec![self.width, self.vocab], &self.output)),
            ("nextn.output_bias", (vec![self.vocab], &self.output_bias)),
        ]);
        let specs = tensors
            .iter()
            .map(|(&name, (shape, _))| TensorSpec {
                name,
                dimensions: shape.clone(),
                dtype: Type::F32,
            })
            .collect();
        let plan = writer::plan(
            &meta,
            specs,
            &Default::default(),
            self.limits.max_file_bytes,
        )?;
        let mut out = Vec::new();
        plan.write_to(&mut out, |spec, sink| {
            for v in tensors[spec.name].1 {
                sink.write_all(&v.to_le_bytes())?;
            }
            Ok(())
        })
        .map_err(|e| Error::Tensor(e.to_string()))?;
        Ok(out)
    }
}
fn greedy(x: &[f32]) -> Result<usize> {
    finite(x)?;
    let mut best = 0;
    if x.is_empty() {
        return Err(Error::Metadata("empty predictor logits"));
    }
    for i in 1..x.len() {
        if x[i] > x[best] {
            best = i;
        }
    }
    Ok(best)
}
/// Reproducible independent uniform variates; all random state is committed
/// only together with a verified target block. Not a cryptographic RNG.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct SpecRng {
    state: u64,
}
impl SpecRng {
    pub fn seeded(seed: u64) -> Self {
        Self { state: seed }
    }
    fn uniform(&mut self) -> f64 {
        self.state = self.state.wrapping_add(0x9e3779b97f4a7c15);
        let mut z = self.state;
        z = (z ^ (z >> 30)).wrapping_mul(0xbf58476d1ce4e5b9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94d049bb133111eb);
        ((z ^ (z >> 31)) >> 11) as f64 * (1. / 9007199254740992.)
    }
}
pub fn probabilities(logits: &[f32]) -> Result<Vec<f64>> {
    finite(logits)?;
    if logits.is_empty() {
        return Err(Error::Metadata("empty speculative distribution"));
    }
    let max = logits.iter().copied().fold(f32::NEG_INFINITY, f32::max);
    let mut p = logits
        .iter()
        .map(|x| (f64::from(*x) - f64::from(max)).exp())
        .collect::<Vec<_>>();
    let sum = p.iter().sum::<f64>();
    if sum <= 0. || !sum.is_finite() {
        return Err(Error::Nonfinite);
    }
    p.iter_mut().for_each(|x| *x /= sum);
    Ok(p)
}
fn sample_mass(mass: &[f64], rng: &mut SpecRng) -> Result<usize> {
    let sum = mass.iter().sum::<f64>();
    if sum <= 0. || !sum.is_finite() || mass.iter().any(|x| !x.is_finite() || *x < 0.) {
        return Err(Error::Nonfinite);
    }
    let mut draw = rng.uniform() * sum;
    let mut last = None;
    for (i, &p) in mass.iter().enumerate() {
        if p > 0. {
            last = Some(i);
            if draw < p {
                return Ok(i);
            }
            draw -= p;
        }
    }
    last.ok_or(Error::Nonfinite)
}
pub struct NextNSession<'m, 'd, 'p> {
    target: Session<'m, 'd>,
    predictor: &'p Predictor,
    hidden: Vec<f32>,
    logits: Vec<f32>,
    last: usize,
}
#[derive(Debug)]
pub struct VerifiedBlock {
    pub proposed: Vec<usize>,
    pub committed: Vec<usize>,
    pub accepted: usize,
    pub target_logits: Vec<Vec<f32>>,
    pub draft_logits: Vec<Vec<f32>>,
    pub target_probabilities: Vec<Vec<f64>>,
    pub draft_probabilities: Vec<Vec<f64>>,
}
impl<'m, 'd, 'p> NextNSession<'m, 'd, 'p> {
    pub fn new(model: &'m Model<'d>, predictor: &'p Predictor, prompt: &[usize]) -> Result<Self> {
        if prompt.is_empty()
            || predictor.width != model.config.width
            || predictor.vocab != model.config.vocab
            || predictor.trunk != model.fingerprint
        {
            return Err(Error::Metadata("predictor prompt"));
        }
        preflight(model, 0, prompt.len(), predictor.limits.max_work)?;
        let mut target = model.session()?;
        let mut hidden = vec![];
        let mut logits = vec![];
        for &t in prompt {
            (logits, hidden) = target.step_input(
                embedding(model, &PromptItem::Token(t))?,
                [target.position(); 3],
            )?;
        }
        Ok(Self {
            target,
            predictor,
            hidden,
            logits,
            last: *prompt.last().unwrap(),
        })
    }
    pub fn position(&self) -> usize {
        self.target.position()
    }
    pub fn logits(&self) -> &[f32] {
        &self.logits
    }

    pub fn fork(&self) -> Result<Self> {
        Ok(Self {
            target: self.target.fork()?,
            predictor: self.predictor,
            hidden: self.hidden.clone(),
            logits: self.logits.clone(),
            last: self.last,
        })
    }
    pub fn snapshot(&self, max_bytes: usize) -> Result<Vec<u8>> {
        let target = self.target.snapshot(max_bytes)?;
        let size = add(
            add(
                add(88, target.len())?,
                mul(add(self.hidden.len(), self.logits.len())?, 4)?,
            )?,
            32,
        )?;
        if size > max_bytes {
            return Err(Error::Limit("nextN checkpoint bytes"));
        }
        let mut out = Vec::new();
        out.try_reserve_exact(size).map_err(|_| Error::Allocation)?;
        out.extend(b"AXNXST01");
        out.extend(self.target.model.fingerprint);
        out.extend(self.predictor.fingerprint);
        push_word(&mut out, self.last)?;
        push_word(&mut out, target.len())?;
        out.extend(target);
        finite(&self.hidden)?;
        finite(&self.logits)?;
        for x in self.hidden.iter().chain(&self.logits) {
            out.extend(x.to_le_bytes())
        }
        let digest = Sha256::digest(&out);
        out.extend(digest);
        Ok(out)
    }
    pub fn restore(
        model: &'m Model<'d>,
        predictor: &'p Predictor,
        bytes: &[u8],
        max_bytes: usize,
    ) -> Result<Self> {
        let raw = checked_payload(bytes, max_bytes, 88)?;
        if &raw[..8] != b"AXNXST01"
            || raw[8..40] != model.fingerprint
            || raw[40..72] != predictor.fingerprint
            || predictor.trunk != model.fingerprint
        {
            return Err(Error::Snapshot("nextN model/predictor identity"));
        }
        let mut cursor = 72;
        let last = read_word(raw, &mut cursor)?;
        let len = read_word(raw, &mut cursor)?;
        if last >= model.config.vocab {
            return Err(Error::Snapshot("nextN last token"));
        }
        let end = add(cursor, len)?;
        let target = model.restore_snapshot(
            raw.get(cursor..end)
                .ok_or(Error::Snapshot("nextN nested snapshot"))?,
            max_bytes,
        )?;
        if target.position() == 0 {
            return Err(Error::Snapshot("nextN empty target"));
        }
        cursor = end;
        let hidden = read_floats(raw, &mut cursor, predictor.width)?;
        let logits = read_floats(raw, &mut cursor, predictor.vocab)?;
        if cursor != raw.len() {
            return Err(Error::Snapshot("nextN trailing payload"));
        }
        Ok(Self {
            target,
            predictor,
            hidden,
            logits,
            last,
        })
    }
    /// Greedy learned proposals verified by actual target execution.
    /// On first mismatching draft, commit correct target token and stop.
    /// All results and cache mutation publish atomically.
    pub fn verify(
        &mut self,
        count: usize,
        cancelled: impl FnMut() -> bool,
    ) -> Result<VerifiedBlock> {
        self.verify_inner(count, None, cancelled)
    }
    /// Stochastic native speculative verification: proposals sampled from
    /// learned q, acceptance min(1,p/q), rejection from positive p-q.
    /// No bonus token for fully accepted blocks; caller controls budget.
    pub fn verify_sampled(
        &mut self,
        count: usize,
        rng: &mut SpecRng,
        cancelled: impl FnMut() -> bool,
    ) -> Result<VerifiedBlock> {
        self.verify_inner(count, Some(rng), cancelled)
    }
    fn verify_inner(
        &mut self,
        count: usize,
        rng: Option<&mut SpecRng>,
        mut cancelled: impl FnMut() -> bool,
    ) -> Result<VerifiedBlock> {
        let mut entropy = rng.as_deref().copied();
        if count == 0 || count > 64 {
            return Err(Error::Limit("MTP draft count"));
        }
        preflight(
            self.target.model,
            self.position(),
            count,
            self.predictor.limits.max_work,
        )?;
        let p = self.predictor;
        let per = add(
            add(
                mul(mul(p.width, p.width)?, 2)?,
                mul(mul(p.width, p.hidden)?, 3)?,
            )?,
            mul(p.width, p.vocab)?,
        )?;
        if mul(per, count)? > p.limits.max_work
            || mul(mul(count, p.vocab)?, 4)? > self.target.model.config.max_elements
        {
            return Err(Error::Limit("MTP predictor work"));
        }
        let mut proposal = Vec::new();
        let mut draft_logits = Vec::new();
        let mut draft_probabilities = Vec::new();
        let mut draft_state = self.hidden.clone();
        let mut token = self.last;
        for _ in 0..count {
            if cancelled() {
                return Err(Error::Cancelled);
            }
            let (state, logits) = p.predict(&self.target.model.embed(token)?, &draft_state)?;
            let distribution = probabilities(&logits)?;
            token = match &mut entropy {
                Some(rng) => sample_mass(&distribution, rng)?,
                None => greedy(&logits)?,
            };
            draft_probabilities.push(distribution);
            proposal.push(token);
            draft_logits.push(logits);
            draft_state = state;
        }
        let mut target = self.target.fork()?;
        let mut logits = self.logits.clone();
        let mut hidden = self.hidden.clone();
        let mut committed = Vec::new();
        let mut target_logits = Vec::new();
        let mut target_probabilities = Vec::new();
        let mut accepted = 0;
        for (i, &draft) in proposal.iter().enumerate() {
            if cancelled() {
                return Err(Error::Cancelled);
            }
            let distribution = probabilities(&logits)?;
            let (correct, accept) = if let Some(rng) = &mut entropy {
                let q = &draft_probabilities[i];
                let d = q[draft];
                if d <= 0. {
                    return Err(Error::Metadata("zero-mass proposal"));
                }
                let accept = rng.uniform() < (distribution[draft] / d).min(1.);
                if accept {
                    (draft, true)
                } else {
                    let residual = distribution
                        .iter()
                        .zip(q)
                        .map(|(p, q)| (p - q).max(0.))
                        .collect::<Vec<_>>();
                    (sample_mass(&residual, rng)?, false)
                }
            } else {
                let correct = greedy(&logits)?;
                (correct, correct == draft)
            };
            target_probabilities.push(distribution);
            target_logits.push(logits);
            committed.push(correct);
            (logits, hidden) =
                target.step_input(target.model.embed(correct)?, [target.position(); 3])?;
            if !accept {
                break;
            }
            accepted += 1;
        }
        if cancelled() {
            return Err(Error::Cancelled);
        }
        self.last = *committed.last().unwrap();
        self.target = target;
        self.logits = logits;
        self.hidden = hidden;
        if let Some(rng) = rng {
            *rng = entropy.expect("verified RNG state")
        };
        Ok(VerifiedBlock {
            proposed: proposal,
            committed,
            accepted,
            target_logits,
            draft_logits,
            target_probabilities,
            draft_probabilities,
        })
    }
}
