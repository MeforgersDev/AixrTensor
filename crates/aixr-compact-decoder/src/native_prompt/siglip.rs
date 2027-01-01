//! Actual SmolVLM/Idefics3 SigLIP vision weight profile. Borrowed matrices,
//! native RGB patch convolution, bidirectional ViT and pixel unshuffle.
//! Explicit cropped native position grid, not an official resize/tiling
//! pipeline. The canonical full image is supported subject to resource caps.
use super::{gelu, metadata_string, metadata_usize, Limits, MediaEmbedding, RgbImage};
use crate::{add, finite, mul, zeros, Error, Result};
use aixr_gguf::{Gguf, Type, Value};
use aixr_gguf_matmul::{Config, Limits as MatrixLimits, Matrix, Q8ActivationPolicy};

struct Linear<'a> {
    w: Matrix<'a>,
    b: Vec<f32>,
}
struct Norm {
    w: Vec<f32>,
    b: Vec<f32>,
}
struct Block<'a> {
    first: Norm,
    second: Norm,
    q: Linear<'a>,
    k: Linear<'a>,
    v: Linear<'a>,
    o: Linear<'a>,
    up: Linear<'a>,
    down: Linear<'a>,
}
struct WeightBudget {
    count: usize,
    bytes: usize,
    limits: Limits,
}
impl WeightBudget {
    fn take(&mut self, g: &Gguf<'_>, name: &str, shape: &[usize]) -> Result<()> {
        let t = g.tensor(name)?;
        if t.descriptor().dimensions != shape {
            return Err(Error::Tensor(name.into()));
        }
        self.count = add(self.count, t.descriptor().elements)?;
        self.bytes = add(self.bytes, t.descriptor().bytes)?;
        if self.count > self.limits.max_weights {
            return Err(Error::Limit("SigLIP weights"));
        }
        Ok(())
    }
    fn vector(&mut self, g: &Gguf<'_>, name: &str, n: usize) -> Result<Vec<f32>> {
        self.take(g, name, &[n])?;
        let out = g.tensor(name)?.decode()?;
        finite(&out)?;
        Ok(out)
    }
    fn matrix<'a>(
        &mut self,
        g: &Gguf<'a>,
        name: &str,
        shape: &[usize],
        cols: usize,
        rows: usize,
    ) -> Result<Matrix<'a>> {
        self.take(g, name, shape)?;
        let t = g.tensor(name)?;
        Ok(Matrix::new(
            t.descriptor().dtype,
            rows,
            cols,
            t.bytes(),
            MatrixLimits {
                max_weight_elements: self.limits.max_weights,
                ..Default::default()
            },
        )?)
    }
    fn linear<'a>(
        &mut self,
        g: &Gguf<'a>,
        name: &str,
        cols: usize,
        rows: usize,
    ) -> Result<Linear<'a>> {
        Ok(Linear {
            w: self.matrix(g, &format!("{name}.weight"), &[cols, rows], cols, rows)?,
            b: self.vector(g, &format!("{name}.bias"), rows)?,
        })
    }
    fn norm(&mut self, g: &Gguf<'_>, name: &str, n: usize) -> Result<Norm> {
        Ok(Norm {
            w: self.vector(g, &format!("{name}.weight"), n)?,
            b: self.vector(g, &format!("{name}.bias"), n)?,
        })
    }
}
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Geometry {
    pub position_grid: usize,
    pub patch: usize,
    pub width: usize,
    pub heads: usize,
    pub intermediate: usize,
    pub layers: usize,
    pub merge: usize,
    pub output_width: usize,
}
/// Numerical policy for centered, affine vision layer normalization.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum VisionNormalization {
    #[default]
    WideF64,
    /// Round the sum and centered differences to F32, reduce rounded squares
    /// in fixed groups of eight, accumulate group sums in F64, then apply
    /// F32 scaling and affine arithmetic.
    RoundedF32Group8,
}

/// Explicit bidirectional attention arithmetic; the fixed profile uses
/// 32-lane dot reductions and fixed exponential evaluation.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum VisionAttention {
    #[default]
    Native,
    FixedFma32,
}

#[derive(Clone, Copy, Debug, Default)]
pub struct VisionStats {
    pub patches: usize,
    pub projected_patches: usize,
    pub encoded_weight_bytes: usize,
    pub weight_elements: usize,
    pub multiply_adds: usize,
    pub attention_scores: usize,
    pub linear_calls: usize,
}
pub struct VisionOutput {
    pub features: Vec<f32>,
    pub embeddings: Vec<MediaEmbedding>,
    pub stats: VisionStats,
}
pub struct VisionModel<'a> {
    geom: Geometry,
    patch: Linear<'a>,
    positions: Matrix<'a>,
    blocks: Vec<Block<'a>>,
    post: Norm,
    projector: Matrix<'a>,
    mean: [f32; 3],
    std: [f32; 3],
    epsilon: f32,
    limits: Limits,
    bytes: usize,
    weight_elements: usize,
    q8_activation_policy: Option<Q8ActivationPolicy>,
    binary16_intermediates: bool,
    normalization: VisionNormalization,
    attention: VisionAttention,
}
fn metadata_triplet(g: &Gguf<'_>, name: &str) -> Result<[f32; 3]> {
    let Some(Value::Array { kind: 6, items }) = g.metadata.get(name) else {
        return Err(Error::Metadata("vision pixel profile"));
    };
    if items.len() != 3 {
        return Err(Error::Metadata("vision pixel channel count"));
    }
    let mut out = [0.; 3];
    for (o, v) in out.iter_mut().zip(items) {
        match v {
            Value::F32(x) => *o = *x,
            _ => return Err(Error::Metadata("vision pixel scalar")),
        }
    }
    finite(&out)?;
    Ok(out)
}
impl<'a> VisionModel<'a> {
    pub fn load(bytes: &'a [u8], limits: Limits) -> Result<Self> {
        if bytes.len() > limits.max_file_bytes {
            return Err(Error::Limit("vision checkpoint file"));
        }
        let g = aixr_gguf::parse(bytes, &Default::default())?;
        if metadata_string(&g, "general.architecture")? != "clip"
            || metadata_string(&g, "clip.projector_type")? != "idefics3"
            || g.metadata.get("clip.has_vision_encoder") != Some(&Value::Bool(true))
            || g.metadata.get("clip.use_gelu") != Some(&Value::Bool(true))
        {
            return Err(Error::Metadata("vision checkpoint profile"));
        }
        if metadata_string(&g, "general.type")? != "clip-vision" {
            return Err(Error::Metadata("vision-only type"));
        }
        const KNOWN: &[&str] = &[
            "clip.vision.projection_dim",
            "clip.has_vision_encoder",
            "clip.vision.image_size",
            "clip.vision.patch_size",
            "clip.vision.embedding_length",
            "clip.vision.feed_forward_length",
            "clip.vision.block_count",
            "clip.vision.attention.head_count",
            "clip.vision.image_mean",
            "clip.vision.image_std",
            "clip.projector_type",
            "clip.vision.attention.layer_norm_epsilon",
            "clip.vision.projector.scale_factor",
            "clip.use_gelu",
        ];
        if let Some(k) = g
            .metadata
            .keys()
            .find(|&&k| !k.starts_with("general.") && !KNOWN.contains(&k))
        {
            return Err(Error::UnknownMetadata((*k).into()));
        }
        let patch = metadata_usize(&g, "clip.vision.patch_size")?;
        let image = metadata_usize(&g, "clip.vision.image_size")?;
        let width = metadata_usize(&g, "clip.vision.embedding_length")?;
        let heads = metadata_usize(&g, "clip.vision.attention.head_count")?;
        let intermediate = metadata_usize(&g, "clip.vision.feed_forward_length")?;
        let layers = metadata_usize(&g, "clip.vision.block_count")?;
        let merge = metadata_usize(&g, "clip.vision.projector.scale_factor")?;
        let output_width = metadata_usize(&g, "clip.vision.projection_dim")?;
        if !image.is_multiple_of(patch)
            || !width.is_multiple_of(heads)
            || merge < 2
            || layers > 64
            || g.descriptors().len() != add(add(4, mul(layers, 16)?)?, 2)?
        {
            return Err(Error::Metadata("vision active tensor geometry"));
        }
        let position_grid = image / patch;
        let epsilon = match g.metadata.get("clip.vision.attention.layer_norm_epsilon") {
            Some(Value::F32(x)) if x.is_finite() && *x > 0. => *x,
            _ => return Err(Error::Metadata("vision epsilon")),
        };
        let mean = metadata_triplet(&g, "clip.vision.image_mean")?;
        let std = metadata_triplet(&g, "clip.vision.image_std")?;
        if std.iter().any(|x| *x <= 0.) {
            return Err(Error::Metadata("vision pixel std"));
        }
        let mut budget = WeightBudget {
            count: 0,
            bytes: 0,
            limits,
        };
        let patch_linear = Linear {
            w: budget.matrix(
                &g,
                "v.patch_embd.weight",
                &[patch, patch, 3, width],
                mul(mul(patch, patch)?, 3)?,
                width,
            )?,
            b: budget.vector(&g, "v.patch_embd.bias", width)?,
        };
        let positions = budget.matrix(
            &g,
            "v.position_embd.weight",
            &[width, mul(position_grid, position_grid)?],
            width,
            mul(position_grid, position_grid)?,
        )?;
        let mut blocks = Vec::new();
        blocks
            .try_reserve_exact(layers)
            .map_err(|_| Error::Allocation)?;
        for i in 0..layers {
            let prefix = format!("v.blk.{i}");
            // Legacy Idefics3 GGUF converters reversed FFN names. Resolve
            // solely by explicit shape contract, not by heuristic fallback.
            let up_name = format!("{prefix}.ffn_up");
            let down_name = format!("{prefix}.ffn_down");
            let (up, down) = if g
                .tensor(&format!("{up_name}.weight"))?
                .descriptor()
                .dimensions
                == [width, intermediate]
            {
                (up_name, down_name)
            } else {
                (down_name, up_name)
            };
            blocks.push(Block {
                first: budget.norm(&g, &format!("{prefix}.ln1"), width)?,
                second: budget.norm(&g, &format!("{prefix}.ln2"), width)?,
                q: budget.linear(&g, &format!("{prefix}.attn_q"), width, width)?,
                k: budget.linear(&g, &format!("{prefix}.attn_k"), width, width)?,
                v: budget.linear(&g, &format!("{prefix}.attn_v"), width, width)?,
                o: budget.linear(&g, &format!("{prefix}.attn_out"), width, width)?,
                up: budget.linear(&g, &up, width, intermediate)?,
                down: budget.linear(&g, &down, intermediate, width)?,
            });
        }
        let post = budget.norm(&g, "v.post_ln", width)?;
        let projection = mul(mul(merge, merge)?, width)?;
        let projector = budget.matrix(
            &g,
            "mm.model.fc.weight",
            &[projection, output_width],
            projection,
            output_width,
        )?;
        Ok(Self {
            geom: Geometry {
                position_grid,
                patch,
                width,
                heads,
                intermediate,
                layers,
                merge,
                output_width,
            },
            patch: patch_linear,
            positions,
            blocks,
            post,
            projector,
            mean,
            std,
            epsilon,
            limits,
            bytes: budget.bytes,
            weight_elements: budget.count,
            q8_activation_policy: None,
            binary16_intermediates: false,
            normalization: VisionNormalization::default(),
            attention: VisionAttention::default(),
        })
    }
    /// Explicit packed activation policy for Q8_0 projections. Floating
    /// and other weight formats retain the ordinary F32 activation path.
    pub fn with_q8_activations(self) -> Self {
        self.with_q8_activation_policy(Q8ActivationPolicy::ScalarNearestAway)
    }
    pub fn with_q8_activation_policy(mut self, policy: Q8ActivationPolicy) -> Self {
        self.q8_activation_policy = Some(policy);
        self
    }
    /// Explicit compact intermediate precision for patch input, attention
    /// keys/values and GELU. F32 accumulation is retained throughout.
    pub fn with_binary16_intermediates(mut self) -> Self {
        self.binary16_intermediates = true;
        self
    }
    /// Select the normalization rounding contract explicitly.
    pub fn with_normalization(mut self, policy: VisionNormalization) -> Self {
        self.normalization = policy;
        self
    }
    /// Select bidirectional attention arithmetic. Fixed-FMA mode rejects
    /// unsupported head geometry before any image projection is performed.
    pub fn with_attention(mut self, policy: VisionAttention) -> Self {
        self.attention = policy;
        self
    }
    pub fn geometry(&self) -> Geometry {
        self.geom
    }
    pub fn pixel_norm(&self) -> ([f32; 3], [f32; 3]) {
        (self.mean, self.std)
    }
    fn product(
        &self,
        mat: &Matrix<'_>,
        input: &[f32],
        n: usize,
        stats: &mut VisionStats,
    ) -> Result<Vec<f32>> {
        let work = mul(mul(mat.shape()[0], mat.shape()[1])?, n)?;
        if add(stats.multiply_adds, work)? > self.limits.max_work {
            return Err(Error::Limit("vision native matmul work"));
        }
        let config = Config {
            activation_tile: 8,
            limits: MatrixLimits {
                max_weight_elements: self.limits.max_weights,
                max_activation_elements: self.limits.max_work,
                max_output_elements: self.limits.max_work,
                max_multiply_adds: self.limits.max_work,
            },
        };
        let result = match self.q8_activation_policy {
            Some(policy) if mat.dtype() == Type::Q8_0 => {
                mat.matmul_q8_activation_with_policy(input, n, config, policy)?
            }
            _ => mat.matmul(input, n, config)?,
        };
        stats.multiply_adds = add(stats.multiply_adds, result.stats.multiply_adds)?;
        stats.linear_calls = add(stats.linear_calls, 1)?;
        Ok(result.values)
    }
    fn affine(
        &self,
        layer: &Linear<'_>,
        x: &[f32],
        n: usize,
        stats: &mut VisionStats,
    ) -> Result<Vec<f32>> {
        let mut y = self.product(&layer.w, x, n, stats)?;
        for row in y.chunks_exact_mut(layer.b.len()) {
            for (v, b) in row.iter_mut().zip(&layer.b) {
                *v += b;
            }
        }
        finite(&y)?;
        Ok(y)
    }
    /// Native projected image tile. Positions are taken from the exact
    /// checkpoint's learned grid, with explicitly selected crop origin in
    /// patch units. No implicit resize/interpolation or CLS token.
    pub fn encode_crop(
        &self,
        image: RgbImage<'_>,
        origin: [usize; 2],
        mut cancelled: impl FnMut() -> bool,
    ) -> Result<VisionOutput> {
        let g = self.geom;
        let pixels = mul(image.width, image.height)?;
        let stride = mul(image.width, 3)?;
        if image.width == 0
            || image.height == 0
            || pixels > self.limits.max_pixels
            || image.row_stride < stride
            || !image.width.is_multiple_of(g.patch)
            || !image.height.is_multiple_of(g.patch)
            || image.bytes.len() < add(mul(image.height - 1, image.row_stride)?, stride)?
        {
            return Err(Error::Metadata("vision crop shape/stride"));
        }
        let (rows, cols) = (image.height / g.patch, image.width / g.patch);
        if add(origin[0], rows)? > g.position_grid || add(origin[1], cols)? > g.position_grid {
            return Err(Error::Metadata("vision learned position crop"));
        }
        let n = mul(rows, cols)?;
        let projected = mul(rows.div_ceil(g.merge), cols.div_ceil(g.merge))?;
        if n > self.limits.max_patches || projected > self.limits.max_patches {
            return Err(Error::Limit("vision patch count"));
        }
        let patch_width = mul(mul(g.patch, g.patch)?, 3)?;
        let linear = add(
            mul(mul(n, g.width)?, patch_width)?,
            add(
                mul(
                    mul(n, g.layers)?,
                    add(
                        mul(mul(g.width, g.width)?, 4)?,
                        mul(mul(g.width, g.intermediate)?, 2)?,
                    )?,
                )?,
                mul(
                    mul(mul(mul(projected, g.merge)?, g.merge)?, g.width)?,
                    g.output_width,
                )?,
            )?,
        )?;
        let attention_positions = match self.attention {
            VisionAttention::Native => n,
            VisionAttention::FixedFma32 => {
                if !(g.width / g.heads).is_multiple_of(32) {
                    return Err(Error::Metadata("fixed vision attention head geometry"));
                }
                mul(n.div_ceil(32), 32)?
            }
        };
        // Fixed attention explicitly pads the value reduction; all padded
        // multiply-add terms are included in admission.
        let attention = mul(
            mul(mul(n, add(n, attention_positions)?)?, g.width)?,
            g.layers,
        )?;
        if add(linear, attention)? > self.limits.max_work {
            return Err(Error::Limit("vision aggregate work"));
        }
        if cancelled() {
            return Err(Error::Cancelled);
        }
        // CHW patch-local ordering matches ggml's [patch,patch,3,width].
        let mut input = zeros(mul(n, patch_width)?)?;
        for r in 0..rows {
            for c in 0..cols {
                for channel in 0..3 {
                    for y in 0..g.patch {
                        for x in 0..g.patch {
                            let at = (r * g.patch + y) * image.row_stride
                                + (c * g.patch + x) * 3
                                + channel;
                            input[(r * cols + c) * patch_width
                                + channel * g.patch * g.patch
                                + y * g.patch
                                + x] = (image.bytes[at] as f32 / 255. - self.mean[channel])
                                / self.std[channel];
                        }
                    }
                }
            }
        }
        let mut stats = VisionStats {
            patches: n,
            projected_patches: projected,
            encoded_weight_bytes: self.bytes,
            weight_elements: self.weight_elements,
            ..Default::default()
        };
        if self.binary16_intermediates {
            round_intermediate(&mut input)?;
        }
        let mut features = self.affine(&self.patch, &input, n, &mut stats)?;
        for r in 0..rows {
            for c in 0..cols {
                let pos = self
                    .positions
                    .row((origin[0] + r) * g.position_grid + origin[1] + c)?;
                for (x, p) in features[(r * cols + c) * g.width..(r * cols + c + 1) * g.width]
                    .iter_mut()
                    .zip(pos)
                {
                    *x += p;
                }
            }
        }
        for b in &self.blocks {
            if cancelled() {
                return Err(Error::Cancelled);
            }
            let norm = vision_layer_norm(
                &features,
                &b.first.w,
                &b.first.b,
                self.epsilon,
                self.normalization,
            )?;
            let q = self.affine(&b.q, &norm, n, &mut stats)?;
            let mut k = self.affine(&b.k, &norm, n, &mut stats)?;
            let mut v = self.affine(&b.v, &norm, n, &mut stats)?;
            if self.binary16_intermediates {
                round_intermediate(&mut k)?;
                round_intermediate(&mut v)?;
            }
            let attn = match self.attention {
                VisionAttention::Native => self_attention(&q, &k, &v, n, g.width, g.heads)?,
                VisionAttention::FixedFma32 => {
                    fixed_attention(&q, &k, &v, n, g.width, g.heads, &mut cancelled)?
                }
            };
            stats.attention_scores = add(stats.attention_scores, mul(mul(n, n)?, g.heads)?)?;
            let proj = self.affine(&b.o, &attn, n, &mut stats)?;
            for (x, y) in features.iter_mut().zip(proj) {
                *x += y
            }
            let norm = vision_layer_norm(
                &features,
                &b.second.w,
                &b.second.b,
                self.epsilon,
                self.normalization,
            )?;
            let mut h = self.affine(&b.up, &norm, n, &mut stats)?;
            h.iter_mut().for_each(|x| {
                *x = if self.binary16_intermediates {
                    gelu_binary16(*x)
                } else {
                    gelu(*x)
                }
            });
            let out = self.affine(&b.down, &h, n, &mut stats)?;
            for (x, y) in features.iter_mut().zip(out) {
                *x += y
            }
            finite(&features)?;
        }
        features = vision_layer_norm(
            &features,
            &self.post.w,
            &self.post.b,
            self.epsilon,
            self.normalization,
        )?;
        let merged = merge_patches(&features, rows, cols, g.width, g.merge)?;
        let out = self.product(&self.projector, &merged, projected, &mut stats)?;
        let mut embeddings = Vec::new();
        embeddings
            .try_reserve_exact(projected)
            .map_err(|_| Error::Allocation)?;
        for (i, values) in out.chunks_exact(g.output_width).enumerate() {
            embeddings.push(MediaEmbedding {
                row: i / cols.div_ceil(g.merge),
                col: i % cols.div_ceil(g.merge),
                values: values.to_vec(),
            });
        }
        if cancelled() {
            return Err(Error::Cancelled);
        }
        Ok(VisionOutput {
            features,
            embeddings,
            stats,
        })
    }
}
fn round_intermediate(values: &mut [f32]) -> Result<()> {
    for v in values.iter_mut() {
        *v = aixr_precision::F16::from_f32(*v).to_f32();
    }
    finite(values)
}
fn gelu_binary16(input: f32) -> f32 {
    if input <= -10. {
        return 0.;
    }
    if input >= 10. {
        return input;
    }
    aixr_precision::F16::from_f32(gelu(aixr_precision::F16::from_f32(input).to_f32())).to_f32()
}
/// Native row-wise layer normalization with an explicit arithmetic policy.
/// The rounded policy fixes reduction order independently of host ISA.
/// Unlike the default wide policy, intermediate rounding is deliberate.
/// Source comparison: pinned GGML contiguous F32 norm and eight-lane
/// centered variance; see the runtime reference notes.
pub fn vision_layer_norm(
    x: &[f32],
    weights: &[f32],
    bias: &[f32],
    eps: f32,
    policy: VisionNormalization,
) -> Result<Vec<f32>> {
    let width = weights.len();
    if width == 0
        || !x.len().is_multiple_of(width)
        || bias.len() != width
        || !eps.is_finite()
        || eps <= 0.
    {
        return Err(Error::Metadata("vision norm geometry or epsilon"));
    }
    finite(x)?;
    finite(weights)?;
    finite(bias)?;
    let mut out = zeros(x.len())?;
    for (r, y) in x.chunks_exact(width).zip(out.chunks_exact_mut(width)) {
        match policy {
            VisionNormalization::WideF64 => {
                let mean = r.iter().map(|x| f64::from(*x)).sum::<f64>() / width as f64;
                let variance = r
                    .iter()
                    .map(|x| (f64::from(*x) - mean).powi(2))
                    .sum::<f64>()
                    / width as f64;
                let inv = (variance + f64::from(eps)).sqrt().recip();
                for (((y, x), w), b) in y.iter_mut().zip(r).zip(weights).zip(bias) {
                    *y = ((f64::from(*x) - mean) * inv) as f32 * w + b;
                }
            }
            VisionNormalization::RoundedF32Group8 => {
                let mean = (r.iter().map(|&x| f64::from(x)).sum::<f64>() as f32) / width as f32;
                for (y, &x) in y.iter_mut().zip(r) {
                    *y = x - mean;
                }
                let mut total = 0.0f64;
                let (groups, tail) = y.as_chunks::<8>();
                for g in groups {
                    let p = g.map(|v| v * v);
                    let a = (p[0] + p[4]) + (p[2] + p[6]);
                    let b = (p[1] + p[5]) + (p[3] + p[7]);
                    total += f64::from(a + b);
                }
                for &v in tail {
                    total += f64::from(v * v);
                }
                let variance = (total / width as f64) as f32;
                let denom = variance + eps;
                if !denom.is_finite() || denom <= 0. {
                    return Err(Error::Nonfinite);
                }
                let scale = 1.0 / denom.sqrt();
                for ((y, w), b) in y.iter_mut().zip(weights).zip(bias) {
                    *y = (*y * scale) * w + b;
                }
            }
        }
    }
    finite(&out)?;
    Ok(out)
}
fn self_attention(
    q: &[f32],
    k: &[f32],
    v: &[f32],
    n: usize,
    width: usize,
    heads: usize,
) -> Result<Vec<f32>> {
    let hd = width / heads;
    let scale = (hd as f32).sqrt().recip();
    let mut out = zeros(mul(n, width)?)?;
    let mut scores = zeros(n)?;
    for row in 0..n {
        for head in 0..heads {
            let query = &q[row * width + head * hd..row * width + (head + 1) * hd];
            for (c, s) in scores.iter_mut().enumerate() {
                *s = query
                    .iter()
                    .zip(&k[c * width + head * hd..c * width + (head + 1) * hd])
                    .map(|(a, b)| a * b)
                    .sum::<f32>()
                    * scale;
            }
            finite(&scores)?;
            let max = scores.iter().copied().fold(f32::NEG_INFINITY, f32::max);
            for s in &mut scores {
                *s = (*s - max).exp();
            }
            let den = scores.iter().sum::<f32>();
            if !den.is_finite() || den <= 0. {
                return Err(Error::Nonfinite);
            }
            for (col, s) in scores.iter().enumerate() {
                for d in 0..hd {
                    out[row * width + head * hd + d] += s / den * v[col * width + head * hd + d];
                }
            }
        }
    }
    finite(&out)?;
    Ok(out)
}
/// Fixed-order bidirectional attention. No causal mask is introduced: only
/// padding lanes are excluded. Value columns are gathered once per head,
/// and each row can be cancelled before starting its score calculation.
fn fixed_attention(
    q: &[f32],
    k: &[f32],
    v: &[f32],
    n: usize,
    width: usize,
    heads: usize,
    mut cancelled: impl FnMut() -> bool,
) -> Result<Vec<f32>> {
    use crate::fma_profile::{fixed_fma32_dot, fixed_fma32_softmax};
    let cells = mul(n, width)?;
    if n == 0
        || heads == 0
        || width == 0
        || !width.is_multiple_of(heads)
        || !(width / heads).is_multiple_of(32)
        || q.len() != cells
        || k.len() != cells
        || v.len() != cells
    {
        return Err(Error::Metadata("fixed vision attention geometry"));
    }
    finite(q)?;
    finite(k)?;
    finite(v)?;
    let head_width = width / heads;
    let padded = mul(n.div_ceil(32), 32)?;
    let scale = 1.0 / (head_width as f32).sqrt();
    let mut out = zeros(cells)?;
    let mut scores = zeros(padded)?;
    let mut values = zeros(mul(head_width, padded)?)?;
    for head in 0..heads {
        for d in 0..head_width {
            for row in 0..n {
                values[d * padded + row] = v[row * width + head * head_width + d];
            }
        }
        for row in 0..n {
            if cancelled() {
                return Err(Error::Cancelled);
            }
            let begin = row * width + head * head_width;
            let query = &q[begin..begin + head_width];
            scores.fill(f32::NEG_INFINITY);
            for (key_row, score) in scores[..n].iter_mut().enumerate() {
                let start = key_row * width + head * head_width;
                *score = fixed_fma32_dot(query, &k[start..start + head_width])? * scale;
            }
            let probability = fixed_fma32_softmax(&scores)?;
            for (dst, value) in out[begin..begin + head_width]
                .iter_mut()
                .zip(values.chunks_exact(padded))
            {
                *dst = fixed_fma32_dot(value, &probability)?;
            }
        }
    }
    finite(&out)?;
    Ok(out)
}

/// Idefics3 spatial merge, explicit zero-pad edge patches. Inner layout:
/// [dy, dx, feature], output grid row-major. Checked integer geometry.
pub fn merge_patches(
    features: &[f32],
    rows: usize,
    cols: usize,
    width: usize,
    merge: usize,
) -> Result<Vec<f32>> {
    if rows == 0
        || cols == 0
        || width == 0
        || merge < 2
        || features.len() != mul(mul(rows, cols)?, width)?
    {
        return Err(Error::Metadata("pixel merge geometry"));
    }
    finite(features)?;
    let (out_rows, out_cols) = (rows.div_ceil(merge), cols.div_ceil(merge));
    let merged_width = mul(mul(width, merge)?, merge)?;
    let mut out = zeros(mul(mul(out_rows, out_cols)?, merged_width)?)?;
    for y in 0..rows {
        for x in 0..cols {
            let start = (y / merge * out_cols + x / merge) * merged_width
                + ((y % merge) * merge + x % merge) * width;
            let source = (y * cols + x) * width;
            out[start..start + width].copy_from_slice(&features[source..source + width]);
        }
    }
    Ok(out)
}

#[cfg(test)]
mod precision_tests {
    use super::*;
    #[test]
    fn binary16_profile_rounds_intermediate_and_gelu_boundaries() {
        let mut x = [1.0001, -0.3333333, 0., 65504.];
        round_intermediate(&mut x).unwrap();
        assert_eq!(x, [1., -0.33325195, 0., 65504.]);
        assert!(round_intermediate(&mut [f32::MAX]).is_err());
        assert_eq!(gelu_binary16(-10.), 0.);
        assert_eq!(gelu_binary16(10.), 10.);
        assert_eq!(gelu_binary16(0.), 0.);
        for value in [-4., -1.1, -0.3, 0.7, 2.25, 7.9] {
            let rounded = aixr_precision::F16::from_f32(value).to_f32() as f64;
            let expected = 0.5
                * rounded
                * (1.
                    + (0.7978845608028654 * rounded * (1. + 0.044715 * rounded * rounded)).tanh());
            let expected = aixr_precision::F16::from_f32(expected as f32).to_f32();
            assert!((gelu_binary16(value) - expected).abs() < 0.004);
        }
    }
}

#[cfg(test)]
mod arithmetic_tests {
    use super::*;

    #[test]
    fn rounded_norm_and_wide_norm_follow_affine_contract() {
        for width in [1, 3, 8, 9, 32, 65, 768] {
            let x: Vec<_> = (0..width * 3)
                .map(|i| ((i * 97 % 503) as f32 - 251.) / 53.)
                .collect();
            let w: Vec<_> = (0..width).map(|i| 0.5 + (i % 17) as f32 / 19.).collect();
            let b: Vec<_> = (0..width).map(|i| (i % 11) as f32 / 17. - 0.2).collect();
            for policy in [
                VisionNormalization::WideF64,
                VisionNormalization::RoundedF32Group8,
            ] {
                let out = vision_layer_norm(&x, &w, &b, 1e-5, policy).unwrap();
                for (row, y) in x.chunks_exact(width).zip(out.chunks_exact(width)) {
                    let mean = row.iter().map(|&v| f64::from(v)).sum::<f64>() / width as f64;
                    let variance = row
                        .iter()
                        .map(|&v| (f64::from(v) - mean).powi(2))
                        .sum::<f64>()
                        / width as f64;
                    for i in 0..width {
                        let expected = (f64::from(row[i]) - mean)
                            / (variance + f64::from(1e-5_f32)).sqrt()
                            * f64::from(w[i])
                            + f64::from(b[i]);
                        assert!((f64::from(y[i]) - expected).abs() < 2e-6);
                    }
                }
            }
        }
        assert!(vision_layer_norm(
            &[1.],
            &[1.],
            &[0.],
            0.,
            VisionNormalization::RoundedF32Group8
        )
        .is_err());
        assert!(vision_layer_norm(
            &[f32::NAN],
            &[1.],
            &[0.],
            1e-5,
            VisionNormalization::RoundedF32Group8
        )
        .is_err());
        assert!(vision_layer_norm(
            &[f32::MAX, -f32::MAX],
            &[1., 1.],
            &[0., 0.],
            1e-5,
            VisionNormalization::RoundedF32Group8
        )
        .is_err());
    }

    #[test]
    fn fixed_bidirectional_attention_matches_independent_f64_oracle() {
        for (n, hd, heads) in [(1, 32, 1), (7, 32, 2), (33, 64, 2), (65, 32, 1)] {
            let width = hd * heads;
            let q: Vec<_> = (0..n * width)
                .map(|i| ((i * 13 % 101) as f32 - 50.) / 97.)
                .collect();
            let k: Vec<_> = (0..n * width)
                .map(|i| ((i * 41 % 113) as f32 - 56.) / 107.)
                .collect();
            let v: Vec<_> = (0..n * width)
                .map(|i| ((i * 31 % 127) as f32 - 63.) / 83.)
                .collect();
            let out = fixed_attention(&q, &k, &v, n, width, heads, || false).unwrap();
            for row in 0..n {
                for h in 0..heads {
                    let mut scores: Vec<_> = (0..n)
                        .map(|j| {
                            (0..hd)
                                .map(|d| {
                                    f64::from(q[row * width + h * hd + d])
                                        * f64::from(k[j * width + h * hd + d])
                                })
                                .sum::<f64>()
                                / (hd as f64).sqrt()
                        })
                        .collect();
                    let peak = scores.iter().copied().fold(f64::NEG_INFINITY, f64::max);
                    scores.iter_mut().for_each(|s| *s = (*s - peak).exp());
                    let total = scores.iter().sum::<f64>();
                    for d in 0..hd {
                        let expected = (0..n)
                            .map(|j| scores[j] / total * f64::from(v[j * width + h * hd + d]))
                            .sum::<f64>();
                        assert!((f64::from(out[row * width + h * hd + d]) - expected).abs() < 2e-6);
                    }
                }
            }
            assert!(matches!(
                fixed_attention(&q, &k, &v, n, width, heads, || true),
                Err(Error::Cancelled)
            ));
        }
        assert!(fixed_attention(&[0.; 16], &[0.; 16], &[0.; 16], 1, 16, 1, || false).is_err());
    }
}
