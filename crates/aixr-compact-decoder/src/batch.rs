//! True CPU ragged batched prefill/decode. Each native matrix projection
//! receives all active sequences in one batched operation, reusing decoded
//! weight scalars per tile. Attention scores are packed by visible sequence
//! lengths (no cross-sequence or padded positions), and each sequence owns
//! a private/COW KV page view.
use super::{
    attention, bias, dot, gemma_gelu, head_norm, head_norm_with_reduction, norm, rms_normalize,
    rotary_recurrent_f32, rotate, rotate_axes, Cache, RmsReduction, RotaryArithmetic, Session,
};
use crate::native_prompt::{Positioned, PromptItem};
use crate::{add, finite, mul, zeros, Error, Model, Result};
use crate::{fma_profile, PrefillArithmetic};
use aixr_gguf_matmul::{Config as MatrixConfig, Matrix, Q8ActivationPolicy};

#[derive(Debug, Clone, Copy)]
pub struct BatchLimits {
    pub max_sequences: usize,
    pub max_tokens: usize,
    pub max_output_elements: usize,
    pub max_workspace_elements: usize,
    pub max_dot_terms: usize,
    pub activation_tile: usize,
}
impl Default for BatchLimits {
    fn default() -> Self {
        Self {
            max_sequences: 64,
            max_tokens: 4096,
            max_output_elements: 10_000_000,
            max_workspace_elements: 10_000_000,
            max_dot_terms: 2_000_000_000,
            activation_tile: 8,
        }
    }
}
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct BatchStats {
    pub rounds: usize,
    pub peak_active_sequences: usize,
    pub decoded_tokens: usize,
    pub actual_projection_dispatches: usize,
    pub actual_weight_scalar_decodes: usize,
    pub actual_projection_dot_terms: usize,
    pub actual_attention_dot_terms: usize,
    pub peak_packed_score_elements: usize,
    /// Conservative preflight scalar count, not measured RSS.
    pub workspace_bound_elements: usize,
}
pub struct BatchOutput {
    /// Input session order, then input token order, then logits. Empty inputs
    /// have empty output lists and are never executed by another active row.
    pub logits: Vec<Vec<Vec<f32>>>,
    pub stats: BatchStats,
}
impl<'data> Model<'data> {
    /// One actual batched projection execution per native weight and ragged
    /// round. All admission occurs first. If an operation fails, every input
    /// session reverts to its original visible KV prefix.
    pub fn append_batch(
        &self,
        sessions: &mut [&mut Session<'_, 'data>],
        tokens: &[&[usize]],
        limits: BatchLimits,
    ) -> Result<BatchOutput> {
        if sessions.len() != tokens.len()
            || sessions.len() > limits.max_sequences
            || limits.activation_tile == 0
        {
            return Err(Error::Limit("batch geometry"));
        }
        let c = &self.config;
        let mut total = 0;
        let mut projection_terms = 0;
        let mut attention_terms = 0;
        let mut starts = Vec::new();
        starts
            .try_reserve_exact(sessions.len())
            .map_err(|_| Error::Allocation)?;
        let mut score_bound = 0;
        for (s, t) in sessions.iter().zip(tokens) {
            if !std::ptr::eq(s.model, self) {
                return Err(Error::Metadata("batch model identity"));
            }
            let end = add(s.position, t.len())?;
            if end > c.max_sequence {
                return Err(Error::Limit("batch sequence"));
            }
            for &id in *t {
                if id >= c.vocab {
                    return Err(Error::InvalidToken(id));
                }
            }
            starts.push(s.position);
            total = add(total, t.len())?;
            projection_terms = add(projection_terms, mul(t.len(), self.projection_terms)?)?;
            if !t.is_empty() {
                score_bound = add(score_bound, end)?;
            }
            for position in s.position..end {
                attention_terms = add(
                    attention_terms,
                    mul(mul(mul(2, self.query_width()?)?, c.layers)?, position + 1)?,
                )?;
            }
        }
        let max_output = limits.max_output_elements.min(c.max_elements);
        if total > limits.max_tokens
            || mul(total, c.vocab)? > max_output
            || add(projection_terms, attention_terms)?
                > limits.max_dot_terms.min(self.max_dot_terms)
        {
            return Err(Error::Limit("batch work/output"));
        }
        // Conservatively bound simultaneously live logical matrix input,
        // output, residual, Q/K/V, FFN and packed score vectors per round.
        let q = self.query_width()?;
        let k = self.kv_width()?;
        let mut per = mul(8, c.width)?;
        for (coeff, dim) in [(4, q), (4, k), (6, c.hidden), (2, c.vocab)] {
            per = add(per, mul(coeff, dim)?)?;
        }
        let workspace = add(mul(per, sessions.len())?, score_bound)?;
        if workspace > limits.max_workspace_elements {
            return Err(Error::Limit("batch workspace"));
        }
        let mut result = Vec::new();
        result
            .try_reserve_exact(tokens.len())
            .map_err(|_| Error::Allocation)?;
        for (s, t) in sessions.iter_mut().zip(tokens) {
            let end = add(s.position, t.len())?;
            for cache in &mut s.cache {
                cache.reserve_tokens(end)?;
            }
            let mut row = Vec::new();
            row.try_reserve_exact(t.len())
                .map_err(|_| Error::Allocation)?;
            result.push(row);
        }
        let mut stats = BatchStats {
            workspace_bound_elements: workspace,
            ..Default::default()
        };
        let rounds = tokens.iter().map(|t| t.len()).max().unwrap_or(0);
        let matrix_config = MatrixConfig {
            activation_tile: limits.activation_tile,
            ..self.matrix_config
        };
        for round in 0..rounds {
            let active: Vec<usize> = tokens
                .iter()
                .enumerate()
                .filter_map(|(i, t)| (round < t.len()).then_some(i))
                .collect();
            match self.batch_round(sessions, tokens, round, &active, matrix_config, &mut stats) {
                Ok(output) => {
                    for (i, row) in active.into_iter().zip(output) {
                        result[i].push(row);
                        sessions[i].position += 1;
                    }
                }
                Err(e) => {
                    for (s, start) in sessions.iter_mut().zip(&starts) {
                        s.truncate(*start);
                    }
                    return Err(e);
                }
            }
        }
        debug_assert_eq!(stats.actual_projection_dot_terms, projection_terms);
        debug_assert_eq!(stats.actual_attention_dot_terms, attention_terms);
        Ok(BatchOutput {
            logits: result,
            stats,
        })
    }
    fn batch_project(
        &self,
        matrix: &Matrix<'_>,
        input: &[Vec<f32>],
        cfg: MatrixConfig,
        stats: &mut BatchStats,
    ) -> Result<Vec<Vec<f32>>> {
        self.project_rows(matrix, input, cfg, stats, None)
    }
    fn project_rows(
        &self,
        matrix: &Matrix<'_>,
        input: &[Vec<f32>],
        cfg: MatrixConfig,
        stats: &mut BatchStats,
        q8_activation_policy: Option<Q8ActivationPolicy>,
    ) -> Result<Vec<Vec<f32>>> {
        let [rows, cols] = matrix.shape();
        let count = mul(input.len(), cols)?;
        let mut flat = Vec::new();
        flat.try_reserve_exact(count)
            .map_err(|_| Error::Allocation)?;
        for row in input {
            if row.len() != cols {
                return Err(Error::Metadata("batch matrix input"));
            }
            flat.extend_from_slice(row);
        }
        let product = match q8_activation_policy {
            Some(policy) if matrix.dtype() == aixr_gguf::Type::Q8_0 => {
                matrix.matmul_q8_activation_with_policy(&flat, input.len(), cfg, policy)?
            }
            _ => matrix.matmul(&flat, input.len(), cfg)?,
        };
        stats.actual_projection_dispatches = add(stats.actual_projection_dispatches, 1)?;
        stats.actual_weight_scalar_decodes = add(
            stats.actual_weight_scalar_decodes,
            product.stats.scalar_weight_decodes,
        )?;
        stats.actual_projection_dot_terms = add(
            stats.actual_projection_dot_terms,
            product.stats.multiply_adds,
        )?;
        let mut output = Vec::new();
        output
            .try_reserve_exact(input.len())
            .map_err(|_| Error::Allocation)?;
        for row in product.values.chunks_exact(rows) {
            let mut out = Vec::new();
            out.try_reserve_exact(rows).map_err(|_| Error::Allocation)?;
            out.extend_from_slice(row);
            output.push(out);
        }
        Ok(output)
    }
    fn batch_round(
        &self,
        sessions: &mut [&mut Session<'_, 'data>],
        tokens: &[&[usize]],
        round: usize,
        active: &[usize],
        cfg: MatrixConfig,
        stats: &mut BatchStats,
    ) -> Result<Vec<Vec<f32>>> {
        if active.is_empty() {
            return Ok(Vec::new());
        }
        stats.rounds = add(stats.rounds, 1)?;
        stats.peak_active_sequences = stats.peak_active_sequences.max(active.len());
        stats.decoded_tokens = add(stats.decoded_tokens, active.len())?;
        let c = &self.config;
        let eps = c.epsilon as f32;
        let mut x = Vec::new();
        x.try_reserve_exact(active.len())
            .map_err(|_| Error::Allocation)?;
        for &i in active {
            let mut row = self.embed(tokens[i][round])?;
            if self.gemma {
                for value in &mut row {
                    *value *= (c.width as f32).sqrt();
                }
                finite(&row)?;
            }
            x.push(row);
        }
        for (l, layer) in self.layers.iter().enumerate() {
            let n = x
                .iter()
                .map(|r| norm(r, &layer.attention_norm, eps))
                .collect::<Result<Vec<_>>>()?;
            let mut q = self.batch_project(&layer.query, &n, cfg, stats)?;
            let mut k = self.batch_project(&layer.key, &n, cfg, stats)?;
            let mut v = self.batch_project(&layer.value, &n, cfg, stats)?;
            drop(n);
            for (j, &i) in active.iter().enumerate() {
                bias(&mut q[j], layer.query_bias.as_deref())?;
                bias(&mut k[j], layer.key_bias.as_deref())?;
                bias(&mut v[j], layer.value_bias.as_deref())?;
                head_norm(&mut q[j], layer.query_norm.as_deref(), self.head_dim, eps)?;
                head_norm(&mut k[j], layer.key_norm.as_deref(), self.head_dim, eps)?;
                let position = sessions[i].position;
                rotate(
                    &mut q[j],
                    self.head_dim,
                    &self.frequencies,
                    position,
                    self.split_half_rope,
                )?;
                rotate(
                    &mut k[j],
                    self.head_dim,
                    &self.frequencies,
                    position,
                    self.split_half_rope,
                )?;
                sessions[i].cache[l].append(&k[j], &v[j], self.kv_width()?, c.max_sequence)?;
                if self.gemma {
                    for value in &mut q[j] {
                        *value *= 1. / (self.head_dim as f32).sqrt();
                    }
                }
            }
            drop(k);
            drop(v);
            let caches: Vec<&Cache> = active.iter().map(|&i| &sessions[i].cache[l]).collect();
            let a = packed_attention(
                c.query_heads,
                c.kv_heads,
                self.head_dim,
                self.gemma,
                &q,
                &caches,
                stats,
            )?;
            drop(q);
            let a = self.batch_project(&layer.output, &a, cfg, stats)?;
            residual(&mut x, a)?;
            let n = x
                .iter()
                .map(|r| norm(r, &layer.ffn_norm, eps))
                .collect::<Result<Vec<_>>>()?;
            let mut gate = self.batch_project(&layer.gate, &n, cfg, stats)?;
            let up = self.batch_project(&layer.up, &n, cfg, stats)?;
            drop(n);
            for (g, u) in gate.iter_mut().zip(up) {
                for (g, u) in g.iter_mut().zip(u) {
                    if self.gemma {
                        *g = gemma_gelu(*g, self.gemma_fp16_gelu) * u;
                    } else {
                        let s = if *g >= 0. {
                            1. / (1. + (-*g).exp())
                        } else {
                            let exp = g.exp();
                            exp / (1. + exp)
                        };
                        *g = *g * s * u;
                    }
                }
            }
            let down = self.batch_project(&layer.down, &gate, cfg, stats)?;
            residual(&mut x, down)?;
        }
        let n = x
            .iter()
            .map(|r| norm(r, &self.final_norm, eps))
            .collect::<Result<Vec<_>>>()?;
        let mut logits = self.batch_project(&self.output, &n, cfg, stats)?;
        for row in &mut logits {
            bias(row, self.output_bias.as_deref())?;
        }
        Ok(logits)
    }
}
fn residual(x: &mut [Vec<f32>], rhs: Vec<Vec<f32>>) -> Result<()> {
    for (x, a) in x.iter_mut().zip(rhs) {
        for (v, a) in x.iter_mut().zip(a) {
            *v += a;
        }
        finite(x)?;
    }
    Ok(())
}
/// Packed CPU attention: offsets define pairwise-disjoint score intervals
/// for each visible sequence. Causality is represented by the actual visible
/// KV prefix; no other sequence or future token is reachable in q/k access.
fn packed_attention(
    q_heads: usize,
    kv_heads: usize,
    hd: usize,
    pre_scaled: bool,
    q: &[Vec<f32>],
    caches: &[&Cache],
    stats: &mut BatchStats,
) -> Result<Vec<Vec<f32>>> {
    let kw = mul(kv_heads, hd)?;
    let qw = mul(q_heads, hd)?;
    let mut offsets = Vec::with_capacity(caches.len() + 1);
    offsets.push(0usize);
    for cache in caches {
        offsets.push(add(
            *offsets.last().expect("offset origin"),
            cache.visible(),
        )?);
    }
    let total = *offsets.last().expect("offset terminator");
    stats.peak_packed_score_elements = stats.peak_packed_score_elements.max(total);
    stats.actual_attention_dot_terms =
        add(stats.actual_attention_dot_terms, mul(mul(2, qw)?, total)?)?;
    let mut scores = zeros(total)?;
    let mut output = (0..caches.len())
        .map(|_| zeros(qw))
        .collect::<Result<Vec<_>>>()?;
    let scale = if pre_scaled {
        1.
    } else {
        1. / (hd as f32).sqrt()
    };
    for head in 0..q_heads {
        let kh = head / (q_heads / kv_heads);
        for (seq, cache) in caches.iter().enumerate() {
            let query = &q[seq][head * hd..(head + 1) * hd];
            let segment = &mut scores[offsets[seq]..offsets[seq + 1]];
            for (s, k) in segment.iter_mut().zip(cache.keys(kw)) {
                *s = dot(query, &k[kh * hd..(kh + 1) * hd]) * scale;
            }
            finite(segment)?;
            let max = segment
                .iter()
                .copied()
                .reduce(f32::max)
                .ok_or(Error::Nonfinite)?;
            let mut sum = 0.;
            for s in segment.iter_mut() {
                *s = (*s - max).exp();
                sum += *s;
            }
            if !sum.is_finite() || sum <= 0. {
                return Err(Error::Nonfinite);
            }
            for (&s, v) in segment.iter().zip(cache.values(kw)) {
                let p = s / sum;
                for (out, &v) in output[seq][head * hd..(head + 1) * hd]
                    .iter_mut()
                    .zip(&v[kh * hd..(kh + 1) * hd])
                {
                    *out += p * v;
                }
            }
        }
    }
    for row in &output {
        finite(row)?;
    }
    Ok(output)
}

/// Bounded layer-major prefill of a single causal sequence. In contrast to
/// request batching, every row is a consecutive position of the same session.
#[derive(Debug, Clone, Copy)]
pub struct LayerPrefillOptions {
    pub max_tokens: usize,
    pub max_output_elements: usize,
    pub max_workspace_elements: usize,
    pub max_dot_terms: usize,
    pub activation_tile: usize,
    /// Explicitly quantize Q8_0 matrix activations; other weight formats
    /// retain their ordinary native activation product.
    pub q8_activation_policy: Option<Q8ActivationPolicy>,
    /// Explicit RMS reduction order for all normalization in this prefill.
    pub rms_reduction: RmsReduction,
    /// Explicit rotary angle and fused arithmetic policy.
    pub rotary_arithmetic: RotaryArithmetic,
    /// Explicit attention and SwiGLU evaluation order.
    pub arithmetic: PrefillArithmetic,
}
impl Default for LayerPrefillOptions {
    fn default() -> Self {
        Self {
            max_tokens: 1024,
            max_output_elements: 10_000_000,
            max_workspace_elements: 10_000_000,
            max_dot_terms: 2_000_000_000,
            activation_tile: 8,
            q8_activation_policy: None,
            rms_reduction: RmsReduction::default(),
            rotary_arithmetic: RotaryArithmetic::default(),
            arithmetic: PrefillArithmetic::default(),
        }
    }
}
pub struct LayerPrefillOutput {
    pub logits: Vec<Vec<f32>>,
    pub stats: BatchStats,
}
impl Session<'_, '_> {
    /// True layer-major same-sequence prefill. Projection work is batched
    /// across all admitted positions. Within each layer, each query sees
    /// only its own causal prefix as KV rows are appended in position order.
    /// All cache publication is transactional, including cancellation.
    pub fn append_positioned_layer_major(
        &mut self,
        items: &[Positioned],
        options: LayerPrefillOptions,
        mut cancelled: impl FnMut() -> bool,
    ) -> Result<LayerPrefillOutput> {
        let m = self.model;
        let c = &m.config;
        let n = items.len();
        let end = add(self.position, n)?;
        if options.activation_tile == 0
            || n > options.max_tokens
            || end > c.max_sequence
            || mul(n, c.vocab)? > options.max_output_elements.min(c.max_elements)
        {
            return Err(Error::Limit("layer prefill geometry/output"));
        }
        let projection = mul(n, m.projection_terms)?;
        let qw = m.query_width()?;
        let kw = m.kv_width()?;
        let fixed_math = options.arithmetic == PrefillArithmetic::FixedFma32;
        if fixed_math && (m.gemma || !m.head_dim.is_multiple_of(32) || !c.hidden.is_multiple_of(8))
        {
            return Err(Error::Metadata("fixed FMA prefill geometry/family"));
        }
        let mut expected_attention = 0;
        for pos in self.position..end {
            let visible = pos + 1;
            let value_terms = if fixed_math {
                fma_profile::padded_positions(visible)?
            } else {
                visible
            };
            expected_attention = add(
                expected_attention,
                mul(mul(qw, c.layers)?, add(visible, value_terms)?)?,
            )?;
        }
        if add(projection, expected_attention)? > m.max_dot_terms.min(options.max_dot_terms) {
            return Err(Error::Limit("layer prefill dot terms"));
        }
        // Logical scalar workspace; includes all simultaneous activation
        // rows and the largest temporary attention score vector.
        let mut per = mul(8, c.width)?;
        for (coefficient, dim) in [(4, qw), (4, kw), (6, c.hidden), (2, c.vocab)] {
            per = add(per, mul(coefficient, dim)?)?;
        }
        let score_workspace = if fixed_math {
            mul(3, fma_profile::padded_positions(end)?)?
        } else {
            end
        };
        let workspace = add(mul(per, n)?, score_workspace)?;
        if workspace > options.max_workspace_elements {
            return Err(Error::Limit("layer prefill workspace"));
        }
        let mut x = Vec::new();
        x.try_reserve_exact(n).map_err(|_| Error::Allocation)?;
        // Validate every input before staging any KV pages.
        for item in items {
            if cancelled() {
                return Err(Error::Cancelled);
            }
            if item.position.iter().any(|&p| p >= c.max_sequence) {
                return Err(Error::Limit("prefill axis position"));
            }
            let mut row = match &item.item {
                PromptItem::Token(id) => {
                    if *id >= c.vocab {
                        return Err(Error::InvalidToken(*id));
                    }
                    m.embed(*id)?
                }
                PromptItem::Media(media) => {
                    if media.values.len() != c.width {
                        return Err(Error::Metadata("prefill media width"));
                    }
                    finite(&media.values)?;
                    media.values.clone()
                }
            };
            if m.gemma {
                for value in &mut row {
                    *value *= (c.width as f32).sqrt();
                }
                finite(&row)?;
            }
            x.push(row);
        }
        let mut stats = BatchStats {
            workspace_bound_elements: workspace,
            ..Default::default()
        };
        if n == 0 {
            return Ok(LayerPrefillOutput {
                logits: vec![],
                stats,
            });
        }
        let mut next = self.fork()?;
        for cache in &mut next.cache {
            cache.reserve_tokens(end)?;
        }
        let cfg = MatrixConfig {
            activation_tile: options.activation_tile,
            ..m.matrix_config
        };
        let eps = c.epsilon as f32;
        stats.rounds = 1;
        stats.peak_active_sequences = 1;
        stats.decoded_tokens = n;
        for (index, layer) in m.layers.iter().enumerate() {
            if cancelled() {
                return Err(Error::Cancelled);
            }
            let normalized = x
                .iter()
                .map(|r| rms_normalize(r, &layer.attention_norm, eps, options.rms_reduction))
                .collect::<Result<Vec<_>>>()?;
            let mut q = m.project_rows(
                &layer.query,
                &normalized,
                cfg,
                &mut stats,
                options.q8_activation_policy,
            )?;
            let mut k = m.project_rows(
                &layer.key,
                &normalized,
                cfg,
                &mut stats,
                options.q8_activation_policy,
            )?;
            let mut v = m.project_rows(
                &layer.value,
                &normalized,
                cfg,
                &mut stats,
                options.q8_activation_policy,
            )?;
            drop(normalized);
            let mut attended = Vec::new();
            attended
                .try_reserve_exact(n)
                .map_err(|_| Error::Allocation)?;
            let cache = &mut next.cache[index];
            for (row, item) in items.iter().enumerate() {
                if cancelled() {
                    return Err(Error::Cancelled);
                }
                bias(&mut q[row], layer.query_bias.as_deref())?;
                bias(&mut k[row], layer.key_bias.as_deref())?;
                bias(&mut v[row], layer.value_bias.as_deref())?;
                head_norm_with_reduction(
                    &mut q[row],
                    layer.query_norm.as_deref(),
                    m.head_dim,
                    eps,
                    options.rms_reduction,
                )?;
                head_norm_with_reduction(
                    &mut k[row],
                    layer.key_norm.as_deref(),
                    m.head_dim,
                    eps,
                    options.rms_reduction,
                )?;
                for values in [&mut q[row], &mut k[row]] {
                    match options.rotary_arithmetic {
                        RotaryArithmetic::PrecomputedFrequencies => rotate_axes(
                            values,
                            m.head_dim,
                            &m.frequencies,
                            item.position,
                            m.split_half_rope,
                        )?,
                        RotaryArithmetic::RecurrentF32Fma => rotary_recurrent_f32(
                            values,
                            m.head_dim,
                            c.rope_base,
                            item.position,
                            m.split_half_rope,
                        )?,
                    }
                }
                cache.append(&k[row], &v[row], kw, c.max_sequence)?;
                if m.gemma {
                    for value in &mut q[row] {
                        *value *= 1. / (m.head_dim as f32).sqrt();
                    }
                }
                let visible = cache.visible();
                let value_terms = if fixed_math {
                    fma_profile::padded_positions(visible)?
                } else {
                    visible
                };
                stats.peak_packed_score_elements =
                    stats.peak_packed_score_elements.max(value_terms);
                stats.actual_attention_dot_terms = add(
                    stats.actual_attention_dot_terms,
                    mul(qw, add(visible, value_terms)?)?,
                )?;
                attended.push(if fixed_math {
                    fma_profile::attention(c, m.head_dim, &q[row], cache)?
                } else {
                    attention(c, m.head_dim, m.gemma, &q[row], cache)?
                });
            }
            drop(q);
            drop(k);
            drop(v);
            let output = m.project_rows(
                &layer.output,
                &attended,
                cfg,
                &mut stats,
                options.q8_activation_policy,
            )?;
            drop(attended);
            residual(&mut x, output)?;
            let normalized = x
                .iter()
                .map(|r| rms_normalize(r, &layer.ffn_norm, eps, options.rms_reduction))
                .collect::<Result<Vec<_>>>()?;
            let mut gate = m.project_rows(
                &layer.gate,
                &normalized,
                cfg,
                &mut stats,
                options.q8_activation_policy,
            )?;
            let up = m.project_rows(
                &layer.up,
                &normalized,
                cfg,
                &mut stats,
                options.q8_activation_policy,
            )?;
            drop(normalized);
            for (g, u) in gate.iter_mut().zip(up) {
                if fixed_math {
                    fma_profile::fixed_fma32_swiglu(g, &u)?;
                    continue;
                }
                for (g, u) in g.iter_mut().zip(u) {
                    if m.gemma {
                        *g = gemma_gelu(*g, m.gemma_fp16_gelu) * u;
                    } else {
                        let s = if *g >= 0. {
                            1. / (1. + (-*g).exp())
                        } else {
                            let e = g.exp();
                            e / (1. + e)
                        };
                        *g = *g * s * u;
                    }
                }
            }
            let down = m.project_rows(
                &layer.down,
                &gate,
                cfg,
                &mut stats,
                options.q8_activation_policy,
            )?;
            residual(&mut x, down)?;
        }
        let normalized = x
            .iter()
            .map(|r| rms_normalize(r, &m.final_norm, eps, options.rms_reduction))
            .collect::<Result<Vec<_>>>()?;
        let mut logits = m.project_rows(
            &m.output,
            &normalized,
            cfg,
            &mut stats,
            options.q8_activation_policy,
        )?;
        for row in &mut logits {
            bias(row, m.output_bias.as_deref())?;
        }
        if cancelled() {
            return Err(Error::Cancelled);
        }
        debug_assert_eq!(stats.actual_projection_dot_terms, projection);
        debug_assert_eq!(stats.actual_attention_dot_terms, expected_attention);
        next.position = end;
        *self = next;
        Ok(LayerPrefillOutput { logits, stats })
    }
}
