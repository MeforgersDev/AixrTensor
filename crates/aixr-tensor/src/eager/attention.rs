//! Unified dense/grouped attention admission and backend dispatch.
use super::*;

#[derive(Clone, Copy, Debug)]
pub struct EagerAttentionOptions<'a> {
    pub causal: bool,
    /// Shared [Q,K] or per-query-group [B,Hq,Q,K] logical allow mask.
    pub mask: Option<&'a [bool]>,
    pub scale: Option<f32>,
    /// Dense F32 Vulkan GQA partition controls; compact kernel uses one pass.
    pub partitions: u32,
    pub max_scratch_bytes: u64,
    /// Admission bound for total potential Q/K pairs (including batches/heads).
    pub max_pairs: usize,
}
impl Default for EagerAttentionOptions<'_> {
    fn default() -> Self {
        Self {
            causal: false,
            mask: None,
            scale: None,
            partitions: 1,
            max_scratch_bytes: 256 * 1024 * 1024,
            max_pairs: 64 * 1024 * 1024,
        }
    }
}
#[derive(Debug)]
pub struct EagerRaggedResult {
    pub output: EagerTensor,
    pub admitted_score_pairs: usize,
    pub evaluated_score_pairs: usize,
    pub work_bound: usize,
}
struct Geometry {
    batch: usize,
    hq: usize,
    hk: usize,
    q: usize,
    k: usize,
    d: usize,
    dv: usize,
    #[cfg(feature = "vulkan")]
    qgroups: usize,
    #[cfg(feature = "vulkan")]
    kgroups: usize,
    shared: bool,
}
impl Geometry {
    fn parse(
        query: &EagerTensor,
        key: &EagerTensor,
        value: &EagerTensor,
        o: EagerAttentionOptions<'_>,
    ) -> Result<Self> {
        let [batch, hq, q, d] = *query.shape() else {
            return Err(Error::Shape("query must be [B,Hq,Q,D]".into()));
        };
        let [kb, hk, k, kd] = *key.shape() else {
            return Err(Error::Shape("key must be [B,Hkv,K,D]".into()));
        };
        let [vb, vh, vk, dv] = *value.shape() else {
            return Err(Error::Shape("value must be [B,Hkv,K,Dv]".into()));
        };
        if batch != kb
            || batch != vb
            || hk != vh
            || k != vk
            || d != kd
            || d == 0
            || hq == 0
            || hk == 0
            || !hq.is_multiple_of(hk)
        {
            return Err(Error::Shape("GQA attention geometry mismatch".into()));
        }
        let qgroups = batch.checked_mul(hq).ok_or(Error::Overflow)?;
        #[cfg(feature = "vulkan")]
        let kgroups = batch.checked_mul(hk).ok_or(Error::Overflow)?;
        let per = q.checked_mul(k).ok_or(Error::Overflow)?;
        let total = qgroups.checked_mul(per).ok_or(Error::Overflow)?;
        if total > o.max_pairs {
            return Err(Error::InvalidArgument(
                "attention pair admission exceeded".into(),
            ));
        }
        if o.scale.is_some_and(|s| !s.is_finite() || s < 0.) || o.partitions == 0 {
            return Err(Error::InvalidArgument(
                "invalid attention scale or partition count".into(),
            ));
        }
        let shared = match o.mask {
            None => true,
            Some(m) if m.len() == per => true,
            Some(m) if m.len() == total => false,
            _ => return Err(Error::Shape("attention mask length mismatch".into())),
        };
        Layout::checked_numel(&[batch, hq, q, dv])?;
        Ok(Self {
            batch,
            hq,
            hk,
            q,
            k,
            d,
            dv,
            #[cfg(feature = "vulkan")]
            qgroups,
            #[cfg(feature = "vulkan")]
            kgroups,
            shared,
        })
    }
    fn output(&self) -> [usize; 4] {
        [self.batch, self.hq, self.q, self.dv]
    }
}
impl EagerTensor {
    /// Explicit rank-four dense GQA. CPU uses streaming row attention;
    /// GPU uses resident F32 or packed compact kernels. No cross-device fallback.
    pub fn attention(
        &self,
        key: &Self,
        value: &Self,
        o: EagerAttentionOptions<'_>,
    ) -> Result<Self> {
        if !self.device().same_context(&key.device())
            || !self.device().same_context(&value.device())
        {
            return Err(unsupported(
                "attention crosses device contexts; transfer explicitly",
            ));
        }
        let g = Geometry::parse(self, key, value, o)?;
        match self.device() {
            #[cfg(feature = "cuda")]
            EagerDevice::Cuda(backend) => {
                cuda_attention(self, key, value, &backend, &g, o, 0, 0, 1_000_000_000)
            }
            EagerDevice::Cpu => {
                if let (Some(q), Some(k), Some(v)) =
                    (self.as_dense(), key.as_dense(), value.as_dense())
                {
                    let group = g.hq / g.hk;
                    let q = q.reshape(&[g.batch, g.hk, group, g.q, g.d])?;
                    let k = k.reshape(&[g.batch, g.hk, 1, g.k, g.d])?;
                    let v = v.reshape(&[g.batch, g.hk, 1, g.k, g.dv])?;
                    let per_group = [g.batch, g.hk, group, g.q, g.k];
                    let shared = [g.q, g.k];
                    let mask = o.mask.map(|values| ops::AttentionMask {
                        values,
                        shape: if g.shared { &shared } else { &per_group },
                    });
                    let result = ops::scaled_dot_product_attention(
                        &q,
                        &k,
                        &v,
                        ops::AttentionOptions {
                            causal: o.causal,
                            mask,
                            scale: o.scale.map(f64::from),
                        },
                    )?;
                    return Ok(result.reshape(&g.output())?.into());
                }
                compact_cpu_attention(self, key, value, &g, o)
            }
            #[cfg(feature = "vulkan")]
            EagerDevice::Vulkan(backend) => resident_attention(self, key, value, &backend, &g, o),
        }
    }
    /// CPU packed-token ragged attention with native score/window/block masks.
    /// Currently requires dense F32/F64 inputs; compact conversion must be explicit.
    pub fn ragged_attention(
        &self,
        key: &Self,
        value: &Self,
        query_offsets: &[usize],
        key_offsets: &[usize],
        options: ops::RaggedAttentionOptions<'_>,
    ) -> Result<EagerRaggedResult> {
        let (Some(q), Some(k), Some(v)) = (self.as_dense(), key.as_dense(), value.as_dense())
        else {
            return Err(unsupported(
                "ragged attention currently requires dense CPU tensors",
            ));
        };
        let r =
            ops::ragged_scaled_dot_product_attention(q, k, v, query_offsets, key_offsets, options)?;
        Ok(EagerRaggedResult {
            output: r.output.into(),
            admitted_score_pairs: r.admitted_score_pairs,
            evaluated_score_pairs: r.evaluated_score_pairs,
            work_bound: r.work_bound,
        })
    }
}
/// Compact finite-profile inference uses the precision crate's direct
/// streaming primitive, retaining packed input storage.
fn compact_cpu_attention(
    q: &EagerTensor,
    k: &EagerTensor,
    v: &EagerTensor,
    g: &Geometry,
    o: EagerAttentionOptions<'_>,
) -> Result<EagerTensor> {
    let shared = [g.q, g.k];
    let per_group = [g.batch, g.hq, g.q, g.k];
    let options = diff_cpu_options(
        EagerAttentionDiffOptions {
            attention: o,
            ..Default::default()
        },
        g.shared,
        &shared,
        &per_group,
    );
    Ok(aixr_precision::compact_attention_forward(
        compact_operand(q)?,
        compact_operand(k)?,
        compact_operand(v)?,
        options,
    )
    .map_err(precision_error)?
    .into())
}

#[cfg(feature = "vulkan")]
fn resident_attention(
    q: &EagerTensor,
    k: &EagerTensor,
    v: &EagerTensor,
    b: &Arc<aixr_vulkan::VulkanBackend>,
    g: &Geometry,
    o: EagerAttentionOptions<'_>,
) -> Result<EagerTensor> {
    use aixr_vulkan::{AttentionMask, AttentionMaskLayout, AttentionOptions, AttentionShape};
    if g.batch == 0 {
        return Err(unsupported("resident GQA requires nonempty batch"));
    }
    let qrows = g.qgroups.checked_mul(g.q).ok_or(Error::Overflow)?;
    let krows = g.kgroups.checked_mul(g.k).ok_or(Error::Overflow)?;
    let q = resident_float(q, &[qrows, g.d])?;
    let k = resident_float(k, &[krows, g.d])?;
    let v = resident_float(v, &[krows, g.dv])?;
    let mask = o
        .mask
        .map(|m| b.upload_attention_mask(m))
        .transpose()
        .map_err(gpu_error)?;
    let options = AttentionOptions {
        causal: o.causal,
        scale: o.scale,
        mask: mask.as_ref().map(|buffer| AttentionMask {
            buffer,
            layout: if g.shared {
                AttentionMaskLayout::Shared
            } else {
                AttentionMaskLayout::PerBatch
            },
        }),
    };
    let shape = AttentionShape {
        batches: g.qgroups,
        query_rows: g.q,
        key_rows: g.k,
        head_width: g.d,
        value_width: g.dv,
    };
    let raw = match (&q, &k, &v) {
        (ResidentFloat::F32(q), ResidentFloat::F32(k), ResidentFloat::F32(v)) => {
            b.scaled_dot_product_attention_gqa_partitioned(
                q,
                k,
                v,
                shape,
                g.kgroups,
                options,
                o.partitions,
                o.max_scratch_bytes,
            )
            .map_err(gpu_error)?
            .output
        }
        _ => {
            if o.partitions != 1 {
                return Err(unsupported(
                    "compact attention has a single streaming dispatch",
                ));
            }
            b.compact_attention_buffers(
                q.operand(),
                k.operand(),
                v.operand(),
                shape,
                g.kgroups,
                options,
            )
            .map_err(gpu_error)?
        }
    };
    Ok(EagerTensor(Storage::Gpu(
        b.typed_f32_from_buffer(&raw, &g.output())
            .map_err(gpu_error)?,
        b.clone(),
    )))
}

/// Finite-profile differentiable attention options. CPU supports deterministic
/// probability dropout and causal offsets; GPU backward supports ordinary
/// causal/allow masks only, rejecting the unsupported options explicitly.
/// CPU and GPU work limits are conservative scalar arithmetic budgets.
#[derive(Clone, Copy, Debug, Default)]
pub struct EagerAttentionDiffOptions<'a> {
    pub attention: EagerAttentionOptions<'a>,
    pub causal_offset: usize,
    pub dropout: Option<ops::StreamingAttentionDropout>,
    pub limits: ops::StreamingAttentionLimits,
}
#[derive(Clone, Copy, Debug)]
pub struct EagerAttentionTangents<'a> {
    pub query: &'a EagerTensor,
    pub key: &'a EagerTensor,
    pub value: &'a EagerTensor,
}
#[derive(Debug)]
pub struct EagerAttentionGradients {
    pub query: EagerTensor,
    pub key: EagerTensor,
    pub value: EagerTensor,
}
impl From<ops::StreamingAttentionGradients> for EagerAttentionGradients {
    fn from(g: ops::StreamingAttentionGradients) -> Self {
        Self {
            query: g.query.into(),
            key: g.key.into(),
            value: g.value.into(),
        }
    }
}
#[derive(Debug)]
pub struct EagerRaggedGradients {
    pub gradients: EagerAttentionGradients,
    pub admitted_score_pairs: usize,
    pub evaluated_score_pairs: usize,
    pub work_bound: usize,
}
fn require_cpu_dense(input: &EagerTensor) -> Result<&Tensor> {
    input.as_dense().ok_or_else(||unsupported("this differentiable operation requires dense F32/F64; explicitly cast compact operands to F32 for higher derivatives"))
}
fn dense_tangents(t: EagerAttentionTangents<'_>) -> Result<ops::StreamingAttentionTangents<'_>> {
    Ok(ops::StreamingAttentionTangents {
        query: require_cpu_dense(t.query)?,
        key: require_cpu_dense(t.key)?,
        value: require_cpu_dense(t.value)?,
    })
}
fn diff_cpu_options<'a>(
    o: EagerAttentionDiffOptions<'a>,
    shared: bool,
    shape: &'a [usize],
    per_group: &'a [usize],
) -> ops::StreamingAttentionOptions<'a> {
    ops::StreamingAttentionOptions {
        causal: o.attention.causal,
        causal_offset: o.causal_offset,
        mask: o.attention.mask.map(|values| ops::AttentionMask {
            values,
            shape: if shared { shape } else { per_group },
        }),
        scale: o.attention.scale.map(f64::from),
        grouped_query_heads: true,
        dropout: o.dropout,
        limits: o.limits,
    }
}
impl EagerTensor {
    /// CPU finite-profile training forward. Equivalent training options must
    /// be supplied to backward/JVP, notably the dropout seed.
    pub fn attention_training_forward(
        &self,
        key: &Self,
        value: &Self,
        o: EagerAttentionDiffOptions<'_>,
    ) -> Result<Self> {
        let g = Geometry::parse(self, key, value, o.attention)?;
        #[cfg(feature = "cuda")]
        if let EagerDevice::Cuda(backend) = self.device() {
            if o.dropout.is_some() {
                return Err(unsupported("CUDA attention dropout unavailable"));
            }
            return cuda_attention(
                self,
                key,
                value,
                &backend,
                &g,
                o.attention,
                u64::try_from(o.causal_offset).map_err(|_| Error::Overflow)?,
                0,
                o.limits.max_work,
            );
        }
        let shared = [g.q, g.k];
        let per_group = [g.batch, g.hq, g.q, g.k];
        let options = diff_cpu_options(o, g.shared, &shared, &per_group);
        if [self, key, value].iter().any(|t| t.as_compact().is_some()) {
            return Ok(aixr_precision::compact_attention_forward(
                compact_operand(self)?,
                compact_operand(key)?,
                compact_operand(value)?,
                options,
            )
            .map_err(precision_error)?
            .into());
        }
        Ok(ops::streaming_attention_forward(
            require_cpu_dense(self)?,
            require_cpu_dense(key)?,
            require_cpu_dense(value)?,
            options,
        )?
        .into())
    }
    /// Streaming CPU VJP or resident native Vulkan backward. GPU gradients
    /// are F32 even for compact input; CPU compact gradients differentiate
    /// decoded numeric values via the native precision kernel. No host fallback.
    pub fn attention_backward(
        &self,
        key: &Self,
        value: &Self,
        upstream: &Self,
        o: EagerAttentionDiffOptions<'_>,
    ) -> Result<EagerAttentionGradients> {
        let g = Geometry::parse(self, key, value, o.attention)?;
        if upstream.shape() != g.output() {
            return Err(Error::Shape("attention upstream shape mismatch".into()));
        }
        if !self.device().same_context(&key.device())
            || !self.device().same_context(&value.device())
            || !self.device().same_context(&upstream.device())
        {
            return Err(unsupported("attention backward crosses device contexts"));
        }
        match self.device() {
            #[cfg(feature = "cuda")]
            EagerDevice::Cuda(backend) => cuda_attention_backward(
                self,
                key,
                value,
                upstream,
                &backend,
                &g,
                o,
                u64::try_from(o.causal_offset).map_err(|_| Error::Overflow)?,
                0,
            ),
            EagerDevice::Cpu => {
                let shared = [g.q, g.k];
                let per_group = [g.batch, g.hq, g.q, g.k];
                let options = diff_cpu_options(o, g.shared, &shared, &per_group);
                if [self, key, value].iter().any(|t| t.as_compact().is_some()) {
                    return Ok(aixr_precision::compact_attention_backward(
                        compact_operand(self)?,
                        compact_operand(key)?,
                        compact_operand(value)?,
                        require_cpu_dense(upstream)?,
                        options,
                    )
                    .map_err(precision_error)?
                    .into());
                }
                Ok(ops::streaming_attention_backward(
                    require_cpu_dense(self)?,
                    require_cpu_dense(key)?,
                    require_cpu_dense(value)?,
                    require_cpu_dense(upstream)?,
                    options,
                )?
                .into())
            }
            #[cfg(feature = "vulkan")]
            EagerDevice::Vulkan(backend) => {
                resident_attention_backward(self, key, value, upstream, &backend, &g, o)
            }
        }
    }
    /// Analytical streaming CPU JVP. No materialized Q×K state.
    pub fn attention_jvp(
        &self,
        key: &Self,
        value: &Self,
        tangents: EagerAttentionTangents<'_>,
        o: EagerAttentionDiffOptions<'_>,
    ) -> Result<Self> {
        let g = Geometry::parse(self, key, value, o.attention)?;
        let shared = [g.q, g.k];
        let per_group = [g.batch, g.hq, g.q, g.k];
        let options = diff_cpu_options(o, g.shared, &shared, &per_group);
        Ok(ops::streaming_attention_jvp(
            require_cpu_dense(self)?,
            require_cpu_dense(key)?,
            require_cpu_dense(value)?,
            dense_tangents(tangents)?,
            options,
        )?
        .into())
    }
    /// CPU directional derivative of the VJP; None upstream tangent computes
    /// the Hessian-vector product of the linear attention objective.
    pub fn attention_vjp_jvp(
        &self,
        key: &Self,
        value: &Self,
        upstream: &Self,
        tangents: EagerAttentionTangents<'_>,
        upstream_tangent: Option<&Self>,
        o: EagerAttentionDiffOptions<'_>,
    ) -> Result<EagerAttentionGradients> {
        let g = Geometry::parse(self, key, value, o.attention)?;
        let shared = [g.q, g.k];
        let per_group = [g.batch, g.hq, g.q, g.k];
        let options = diff_cpu_options(o, g.shared, &shared, &per_group);
        Ok(ops::streaming_attention_vjp_jvp(
            require_cpu_dense(self)?,
            require_cpu_dense(key)?,
            require_cpu_dense(value)?,
            require_cpu_dense(upstream)?,
            dense_tangents(tangents)?,
            upstream_tangent.map(require_cpu_dense).transpose()?,
            options,
        )?
        .into())
    }
    /// CPU packed ragged VJP, retaining native score-policy accounting.
    pub fn ragged_attention_backward(
        &self,
        key: &Self,
        value: &Self,
        upstream: &Self,
        query_offsets: &[usize],
        key_offsets: &[usize],
        options: ops::RaggedAttentionOptions<'_>,
    ) -> Result<EagerRaggedGradients> {
        let r = ops::ragged_scaled_dot_product_attention_backward(
            require_cpu_dense(self)?,
            require_cpu_dense(key)?,
            require_cpu_dense(value)?,
            require_cpu_dense(upstream)?,
            query_offsets,
            key_offsets,
            options,
        )?;
        Ok(EagerRaggedGradients {
            gradients: EagerAttentionGradients {
                query: r.query.into(),
                key: r.key.into(),
                value: r.value.into(),
            },
            admitted_score_pairs: r.admitted_score_pairs,
            evaluated_score_pairs: r.evaluated_score_pairs,
            work_bound: r.work_bound,
        })
    }
}

#[cfg(feature = "vulkan")]
fn resident_attention_backward(
    q: &EagerTensor,
    k: &EagerTensor,
    v: &EagerTensor,
    u: &EagerTensor,
    b: &Arc<aixr_vulkan::VulkanBackend>,
    g: &Geometry,
    o: EagerAttentionDiffOptions<'_>,
) -> Result<EagerAttentionGradients> {
    use aixr_vulkan::{
        AttentionBackwardLimits, AttentionMask, AttentionMaskLayout, AttentionOptions,
        AttentionShape,
    };
    let a = o.attention;
    if o.causal_offset != 0 || o.dropout.is_some() || a.partitions != 1 {
        return Err(unsupported("Vulkan backward supports top-left causal/allow masks, no dropout or multiple partitions"));
    }
    let mut payload = 0usize;
    for t in [q, k, v, u] {
        payload = payload
            .checked_add(t.logical_bytes()?)
            .ok_or(Error::Overflow)?;
    }
    for t in [q, k, v] {
        payload = payload
            .checked_add(
                Layout::checked_numel(t.shape())?
                    .checked_mul(4)
                    .ok_or(Error::Overflow)?,
            )
            .ok_or(Error::Overflow)?;
    }
    if payload > o.limits.max_payload_bytes {
        return Err(Error::InvalidArgument(
            "attention backward payload admission exceeded".into(),
        ));
    }
    let qrows = g.qgroups.checked_mul(g.q).ok_or(Error::Overflow)?;
    let krows = g.kgroups.checked_mul(g.k).ok_or(Error::Overflow)?;
    let qq = resident_float(q, &[qrows, g.d])?;
    let kk = resident_float(k, &[krows, g.d])?;
    let vv = resident_float(v, &[krows, g.dv])?;
    let uu = match &u.0 {
        Storage::Gpu(t, _) if u.dtype() == ElementType::F32 => {
            b.typed_f32_buffer(t).map_err(gpu_error)?
        }
        _ => {
            return Err(unsupported(
                "Vulkan backward requires resident F32 upstream",
            ))
        }
    };
    let mask = a
        .mask
        .map(|m| b.upload_attention_mask(m))
        .transpose()
        .map_err(gpu_error)?;
    let options = AttentionOptions {
        causal: a.causal,
        scale: a.scale,
        mask: mask.as_ref().map(|buffer| AttentionMask {
            buffer,
            layout: if g.shared {
                AttentionMaskLayout::Shared
            } else {
                AttentionMaskLayout::PerBatch
            },
        }),
    };
    let shape = AttentionShape {
        batches: g.qgroups,
        query_rows: g.q,
        key_rows: g.k,
        head_width: g.d,
        value_width: g.dv,
    };
    let limits = AttentionBackwardLimits {
        max_work_terms: u64::try_from(o.limits.max_work).unwrap_or(u64::MAX),
        max_scratch_bytes: a.max_scratch_bytes,
    };
    let r = b
        .attention_backward_buffers(
            qq.operand(),
            kk.operand(),
            vv.operand(),
            &uu,
            shape,
            g.kgroups,
            options,
            limits,
        )
        .map_err(gpu_error)?;
    let wrap = |raw: &aixr_vulkan::GpuBuffer, shape: &[usize]| -> Result<EagerTensor> {
        Ok(EagerTensor(Storage::Gpu(
            b.typed_f32_from_buffer(raw, shape).map_err(gpu_error)?,
            b.clone(),
        )))
    };
    Ok(EagerAttentionGradients {
        query: wrap(&r.dq, q.shape())?,
        key: wrap(&r.dk, k.shape())?,
        value: wrap(&r.dv, v.shape())?,
    })
}

/// Native resident ragged evidence. Score-pair upper bound is structural,
/// before window/causal filtering and without head/tile replication.
#[cfg(feature = "vulkan")]
#[derive(Debug)]
pub struct EagerResidentRaggedResult {
    pub output: EagerTensor,
    pub metadata_bytes: u64,
    pub score_pairs_upper: u64,
    pub work_terms: u64,
}
#[cfg(feature = "vulkan")]
impl EagerTensor {
    /// F32 token-major resident ragged forward. This explicitly uses the
    /// Vulkan structural contract (explicit Signed/Absolute ALiBi, query-block CSR,
    /// finite key bias and virtual zero-value sink logits).
    pub fn ragged_attention_vulkan(
        &self,
        key: &Self,
        value: &Self,
        layout: aixr_vulkan::RaggedAttentionLayout<'_>,
        options: aixr_vulkan::RaggedAttentionOptions<'_>,
        limits: aixr_vulkan::RaggedAttentionLimits,
    ) -> Result<EagerResidentRaggedResult> {
        let EagerDevice::Vulkan(b) = self.device() else {
            return Err(unsupported("resident ragged requires Vulkan F32 tensors"));
        };
        if !self.device().same_context(&key.device())
            || !self.device().same_context(&value.device())
        {
            return Err(unsupported("resident ragged crosses device contexts"));
        }
        let [tq, qh, d] = *self.shape() else {
            return Err(Error::Shape("ragged query must be [Tq,Hq,D]".into()));
        };
        let [tk, kh, kd] = *key.shape() else {
            return Err(Error::Shape("ragged key must be [Tk,Hkv,D]".into()));
        };
        let [tv, vh, dv] = *value.shape() else {
            return Err(Error::Shape("ragged value must be [Tk,Hkv,Dv]".into()));
        };
        if tk != tv
            || kh != vh
            || d != kd
            || layout.query_offsets.last() != Some(&tq)
            || layout.key_offsets.last() != Some(&tk)
        {
            return Err(Error::Shape(
                "resident ragged tensor/prefix geometry mismatch".into(),
            ));
        }
        let raw = |t: &EagerTensor| -> Result<aixr_vulkan::GpuBuffer> {
            if let Storage::Gpu(data, _) = &t.0 {
                if t.dtype() == ElementType::F32 {
                    return b.typed_f32_buffer(data).map_err(gpu_error);
                }
            }
            Err(unsupported(
                "resident ragged requires F32; explicitly convert compact tensors",
            ))
        };
        let q = raw(self)?;
        let k = raw(key)?;
        let v = raw(value)?;
        let shape = aixr_vulkan::RaggedAttentionShape {
            query_heads: qh,
            kv_heads: kh,
            head_width: d,
            value_width: dv,
        };
        let r = b
            .ragged_attention_buffers(&q, &k, &v, shape, layout, options, limits)
            .map_err(gpu_error)?;
        let result = b
            .typed_f32_from_buffer(&r.output, &[tq, qh, dv])
            .map_err(gpu_error)?;
        Ok(EagerResidentRaggedResult {
            output: Self(Storage::Gpu(result, b)),
            metadata_bytes: r.metadata_bytes,
            score_pairs_upper: r.score_pairs_upper,
            work_terms: r.work_terms,
        })
    }
}

#[cfg(feature = "cuda")]
#[allow(clippy::too_many_arguments)]
fn cuda_attention(
    q: &EagerTensor,
    k: &EagerTensor,
    v: &EagerTensor,
    backend: &Rc<aixr_cuda::Session>,
    g: &Geometry,
    o: EagerAttentionOptions<'_>,
    query_start: u64,
    key_start: u64,
    max_work_terms: u128,
) -> Result<EagerTensor> {
    if o.mask.is_some() || o.partitions != 1 {
        return Err(unsupported(
            "CUDA attention supports absolute-position causal or unmasked F32 only",
        ));
    }
    let raw = |x: &EagerTensor| -> Result<Rc<aixr_cuda::Buffer>> {
        if let Storage::Cuda(t, _, session) = &x.0 {
            if Rc::ptr_eq(session, backend) {
                return Ok(t.clone());
            }
        }
        Err(unsupported(
            "CUDA attention requires same-context F32 resident storage",
        ))
    };
    let qq = raw(q)?;
    let kk = raw(k)?;
    let vv = raw(v)?;
    let shape = aixr_cuda::AttentionShape {
        batch: g.batch,
        query_heads: g.hq,
        kv_heads: g.hk,
        query_rows: g.q,
        key_rows: g.k,
        key_width: g.d,
        value_width: g.dv,
    };
    let options = aixr_cuda::AttentionOptions {
        causal: o.causal,
        query_start,
        key_start,
        scale: o.scale,
        max_work_terms,
    };
    let output = backend
        .scaled_dot_product_attention(&qq, &kk, &vv, shape, options)
        .map_err(cuda_error)?;
    Ok(EagerTensor(Storage::Cuda(
        Rc::new(output),
        g.output().to_vec(),
        backend.clone(),
    )))
}
#[cfg(feature = "cuda")]
impl EagerTensor {
    /// Resident CUDA F32 GQA with explicit absolute query/key start offsets.
    /// The bounded native backend supports no arbitrary mask or dropout.
    #[allow(clippy::too_many_arguments)]
    pub fn attention_cuda_positions(
        &self,
        key: &Self,
        value: &Self,
        o: EagerAttentionOptions<'_>,
        query_start: u64,
        key_start: u64,
        max_work_terms: u128,
    ) -> Result<Self> {
        let EagerDevice::Cuda(backend) = self.device() else {
            return Err(unsupported("CUDA resident attention required"));
        };
        let g = Geometry::parse(self, key, value, o)?;
        cuda_attention(
            self,
            key,
            value,
            &backend,
            &g,
            o,
            query_start,
            key_start,
            max_work_terms,
        )
    }
}

#[cfg(feature = "vulkan")]
#[derive(Debug)]
pub struct EagerResidentRaggedGradients {
    pub gradients: EagerAttentionGradients,
    pub metadata_bytes: u64,
    pub scratch_bytes: u64,
    pub score_pairs_upper: u64,
    pub work_terms: u64,
}
#[cfg(feature = "vulkan")]
impl EagerTensor {
    /// Native F32 resident ragged backward, matching the supplied Vulkan
    /// forward geometry and score policy. No packed-input or host fallback.
    #[allow(clippy::too_many_arguments)]
    pub fn ragged_attention_backward_vulkan(
        &self,
        key: &Self,
        value: &Self,
        upstream: &Self,
        layout: aixr_vulkan::RaggedAttentionLayout<'_>,
        options: aixr_vulkan::RaggedAttentionOptions<'_>,
        limits: aixr_vulkan::RaggedAttentionLimits,
        max_scratch_bytes: u64,
    ) -> Result<EagerResidentRaggedGradients> {
        let EagerDevice::Vulkan(b) = self.device() else {
            return Err(unsupported("resident ragged backward requires Vulkan F32"));
        };
        if [key, value, upstream]
            .iter()
            .any(|t| !t.device().same_context(&self.device()))
        {
            return Err(unsupported(
                "resident ragged backward crosses device contexts",
            ));
        }
        let [tq, qh, d] = *self.shape() else {
            return Err(Error::Shape("ragged query must be [Tq,Hq,D]".into()));
        };
        let [tk, kh, kd] = *key.shape() else {
            return Err(Error::Shape("ragged key must be [Tk,Hkv,D]".into()));
        };
        let [tv, vh, dv] = *value.shape() else {
            return Err(Error::Shape("ragged value must be [Tk,Hkv,Dv]".into()));
        };
        if tk != tv
            || kh != vh
            || d != kd
            || layout.query_offsets.last() != Some(&tq)
            || layout.key_offsets.last() != Some(&tk)
            || upstream.shape() != [tq, qh, dv]
        {
            return Err(Error::Shape(
                "resident ragged backward geometry mismatch".into(),
            ));
        }
        let raw = |t: &EagerTensor| -> Result<aixr_vulkan::GpuBuffer> {
            if let Storage::Gpu(data, _) = &t.0 {
                if t.dtype() == ElementType::F32 {
                    return b.typed_f32_buffer(data).map_err(gpu_error);
                }
            }
            Err(unsupported(
                "resident ragged backward requires F32 operands",
            ))
        };
        let (q, k, v, u) = (raw(self)?, raw(key)?, raw(value)?, raw(upstream)?);
        let shape = aixr_vulkan::RaggedAttentionShape {
            query_heads: qh,
            kv_heads: kh,
            head_width: d,
            value_width: dv,
        };
        let r = b
            .ragged_attention_backward_buffers(
                &q,
                &k,
                &v,
                &u,
                shape,
                layout,
                options,
                limits,
                max_scratch_bytes,
            )
            .map_err(gpu_error)?;
        let wrap = |raw: &aixr_vulkan::GpuBuffer, t: &EagerTensor| -> Result<EagerTensor> {
            Ok(Self(Storage::Gpu(
                b.typed_f32_from_buffer(raw, t.shape()).map_err(gpu_error)?,
                b.clone(),
            )))
        };
        Ok(EagerResidentRaggedGradients {
            gradients: EagerAttentionGradients {
                query: wrap(&r.dq, self)?,
                key: wrap(&r.dk, key)?,
                value: wrap(&r.dv, value)?,
            },
            metadata_bytes: r.metadata_bytes,
            scratch_bytes: r.scratch_bytes,
            score_pairs_upper: r.score_pairs_upper,
            work_terms: r.work_terms,
        })
    }
}

/// Backend-specific evidence is kept separate; Vulkan's upper bound is
/// never relabeled as CPU exact evaluated dot count.
#[derive(Debug)]
pub enum EagerRaggedExecution {
    Cpu(EagerRaggedResult),
    #[cfg(feature = "vulkan")]
    Vulkan(EagerResidentRaggedResult),
}
#[derive(Debug)]
pub enum EagerRaggedGradientExecution {
    Cpu(EagerRaggedGradients),
    #[cfg(feature = "vulkan")]
    Vulkan(EagerResidentRaggedGradients),
}
impl EagerTensor {
    /// Common CPU ragged score policy with explicit, loss-aware native
    /// Vulkan mapping. Positions/block IDs must fit u32; unsupported -Inf
    /// bias exclusion rejects rather than silently altering the mask.
    pub fn ragged_attention_profile(
        &self,
        key: &Self,
        value: &Self,
        query_offsets: &[usize],
        key_offsets: &[usize],
        options: ops::RaggedAttentionOptions<'_>,
    ) -> Result<EagerRaggedExecution> {
        match self.device() {
            EagerDevice::Cpu => Ok(EagerRaggedExecution::Cpu(self.ragged_attention(
                key,
                value,
                query_offsets,
                key_offsets,
                options,
            )?)),
            #[cfg(feature = "vulkan")]
            EagerDevice::Vulkan(_) => {
                ragged_payload_admit(self, key, value, None, options.limits)?;
                let mapped = MappedRagged::new(query_offsets, key_offsets, options)?;
                let (layout, policy, limits) = mapped.views(query_offsets, key_offsets, options)?;
                Ok(EagerRaggedExecution::Vulkan(self.ragged_attention_vulkan(
                    key, value, layout, policy, limits,
                )?))
            }
            #[cfg(feature = "cuda")]
            EagerDevice::Cuda(_) => Err(unsupported("CUDA ragged attention unavailable")),
        }
    }
    /// Common ragged first-order VJP, preserving native backend evidence.
    #[allow(clippy::too_many_arguments)]
    pub fn ragged_attention_backward_profile(
        &self,
        key: &Self,
        value: &Self,
        upstream: &Self,
        query_offsets: &[usize],
        key_offsets: &[usize],
        options: ops::RaggedAttentionOptions<'_>,
        max_scratch_bytes: u64,
    ) -> Result<EagerRaggedGradientExecution> {
        #[cfg(not(feature = "vulkan"))]
        let _ = max_scratch_bytes;
        match self.device() {
            EagerDevice::Cpu => Ok(EagerRaggedGradientExecution::Cpu(
                self.ragged_attention_backward(
                    key,
                    value,
                    upstream,
                    query_offsets,
                    key_offsets,
                    options,
                )?,
            )),
            #[cfg(feature = "vulkan")]
            EagerDevice::Vulkan(_) => {
                ragged_payload_admit(self, key, value, Some(upstream), options.limits)?;
                let mapped = MappedRagged::new(query_offsets, key_offsets, options)?;
                let (layout, policy, limits) = mapped.views(query_offsets, key_offsets, options)?;
                Ok(EagerRaggedGradientExecution::Vulkan(
                    self.ragged_attention_backward_vulkan(
                        key,
                        value,
                        upstream,
                        layout,
                        policy,
                        limits,
                        max_scratch_bytes,
                    )?,
                ))
            }
            #[cfg(feature = "cuda")]
            EagerDevice::Cuda(_) => Err(unsupported("CUDA ragged backward unavailable")),
        }
    }
}

#[cfg(feature = "vulkan")]
fn ragged_payload_admit(
    q: &EagerTensor,
    k: &EagerTensor,
    v: &EagerTensor,
    u: Option<&EagerTensor>,
    limits: ops::RaggedAttentionLimits,
) -> Result<()> {
    let mut n = 0usize;
    for t in [q, k, v] {
        n = n
            .checked_add(Layout::checked_numel(t.shape())?)
            .ok_or(Error::Overflow)?
    }
    let [tq, hq, _] = *q.shape() else {
        return Err(Error::Shape("ragged rank three".into()));
    };
    let [_, _, dv] = *v.shape() else {
        return Err(Error::Shape("ragged rank three".into()));
    };
    let out = Layout::checked_numel(&[tq, hq, dv])?;
    let (input, output) = if let Some(u) = u {
        (
            n.checked_add(Layout::checked_numel(u.shape())?)
                .ok_or(Error::Overflow)?,
            n,
        )
    } else {
        (n, out)
    };
    if input > limits.max_input_elements || output > limits.max_output_elements {
        return Err(Error::InvalidArgument(
            "resident ragged payload limit exceeded".into(),
        ));
    }
    Ok(())
}

#[cfg(feature = "vulkan")]
struct MappedRagged {
    qstarts: Vec<u32>,
    kstarts: Vec<u32>,
    blocks: Option<(u32, Vec<u32>)>,
    slopes: Option<Vec<f32>>,
    bias: Option<Vec<f32>>,
    sinks: Option<Vec<f32>>,
}
#[cfg(feature = "vulkan")]
impl MappedRagged {
    fn new(q: &[usize], k: &[usize], o: ops::RaggedAttentionOptions<'_>) -> Result<Self> {
        if o.scale
            .is_some_and(|x| !x.is_finite() || x < 0. || !(x as f32).is_finite())
            || o.scores.softcap.is_some_and(|x| {
                !x.is_finite() || x <= 0. || !(x as f32).is_finite() || (x as f32) <= 0.
            })
        {
            return Err(Error::InvalidArgument("Vulkan ragged attention requires finite nonnegative F32 scale and positive F32 softcap".into()));
        }
        let seq = q
            .len()
            .checked_sub(1)
            .ok_or_else(|| Error::Shape("ragged prefixes missing".into()))?;
        if seq == 0 || q.len() != k.len() || o.positions.is_some_and(|p| p.len() != seq) {
            return Err(Error::Shape("ragged prefixes/positions mismatch".into()));
        }
        let mut words = q
            .len()
            .checked_add(k.len())
            .and_then(|n| n.checked_add(seq.checked_mul(2)?))
            .ok_or(Error::Overflow)?;
        for values in [o.scores.alibi_slopes, o.scores.key_bias, o.scores.sinks]
            .into_iter()
            .flatten()
        {
            words = words.checked_add(values.len()).ok_or(Error::Overflow)?
        }
        if let Some(m) = o.blocks {
            words = words
                .checked_add(q.len())
                .and_then(|n| n.checked_add(m.row_offsets.len()))
                .and_then(|n| n.checked_add(m.key_blocks.len()))
                .ok_or(Error::Overflow)?
        }
        if words > o.limits.max_metadata_elements {
            return Err(Error::InvalidArgument(
                "ragged metadata cap exceeded".into(),
            ));
        }
        let mut qstarts = Vec::new();
        let mut kstarts = Vec::new();
        qstarts
            .try_reserve_exact(seq)
            .map_err(|e| Error::Allocation(e.to_string()))?;
        kstarts
            .try_reserve_exact(seq)
            .map_err(|e| Error::Allocation(e.to_string()))?;
        for i in 0..seq {
            let p = o
                .positions
                .map_or(ops::RaggedPositions::default(), |p| p[i]);
            qstarts.push(u32::try_from(p.query_start).map_err(|_| Error::Overflow)?);
            kstarts.push(u32::try_from(p.key_start).map_err(|_| Error::Overflow)?);
        }
        let blocks = if let Some(m) = o.blocks {
            let mut ids = Vec::new();
            ids.try_reserve_exact(m.key_blocks.len())
                .map_err(|e| Error::Allocation(e.to_string()))?;
            for &i in m.key_blocks {
                ids.push(u32::try_from(i).map_err(|_| Error::Overflow)?)
            }
            Some((
                u32::try_from(m.block_size).map_err(|_| Error::Overflow)?,
                ids,
            ))
        } else {
            None
        };
        let score = |a: Option<&[f64]>, nonnegative: bool| -> Result<Option<Vec<f32>>> {
            a.map(|v|{
                let mut values=Vec::new();values.try_reserve_exact(v.len()).map_err(|e|Error::Allocation(e.to_string()))?;
                for &x in v{
                    let y=x as f32;
                    if !x.is_finite()||!y.is_finite()||nonnegative&&x<0.{
                        return Err(unsupported("Vulkan ragged score metadata must fit finite F32; -Inf bias exclusion needs explicit mask"))
                    }
                    values.push(y);
                }Ok(values)
            }).transpose()
        };
        Ok(Self {
            qstarts,
            kstarts,
            blocks,
            slopes: score(o.scores.alibi_slopes, true)?,
            bias: score(o.scores.key_bias, false)?,
            sinks: score(o.scores.sinks, false)?,
        })
    }
    fn views<'a>(
        &'a self,
        q: &'a [usize],
        k: &'a [usize],
        o: ops::RaggedAttentionOptions<'a>,
    ) -> Result<(
        aixr_vulkan::RaggedAttentionLayout<'a>,
        aixr_vulkan::RaggedAttentionOptions<'a>,
        aixr_vulkan::RaggedAttentionLimits,
    )> {
        let window = o
            .window
            .map(|(l, r)| -> Result<_> {
                Ok((
                    u32::try_from(l).map_err(|_| Error::Overflow)?,
                    u32::try_from(r).map_err(|_| Error::Overflow)?,
                ))
            })
            .transpose()?;
        let blocks = match (self.blocks.as_ref(), o.blocks) {
            (Some((size, ids)), Some(original)) => Some(aixr_vulkan::RaggedBlockCsr {
                query_block_size: 1,
                key_block_size: *size,
                row_offsets: original.row_offsets,
                key_blocks: ids,
            }),
            _ => None,
        };
        let layout = aixr_vulkan::RaggedAttentionLayout {
            query_offsets: q,
            key_offsets: k,
            query_starts: &self.qstarts,
            key_starts: &self.kstarts,
        };
        let policy = aixr_vulkan::RaggedAttentionOptions {
            causal: o.causal,
            window,
            blocks,
            alibi_slopes: self.slopes.as_deref(),
            alibi_distance: aixr_vulkan::RaggedAlibiDistance::Absolute,
            key_bias: self.bias.as_deref(),
            sink_logits: self.sinks.as_deref(),
            softcap: o.scores.softcap.map(|x| x as f32),
            scale: o.scale.map(|x| x as f32),
        };
        let limits = aixr_vulkan::RaggedAttentionLimits {
            max_metadata_bytes: u64::try_from(o.limits.max_metadata_elements)
                .map_err(|_| Error::Overflow)?
                .checked_mul(4)
                .ok_or(Error::Overflow)?,
            max_work_terms: u64::try_from(o.limits.max_work).map_err(|_| Error::Overflow)?,
        };
        Ok((layout, policy, limits))
    }
}

#[cfg(feature = "cuda")]
#[allow(clippy::too_many_arguments)]
fn cuda_attention_backward(
    q: &EagerTensor,
    k: &EagerTensor,
    v: &EagerTensor,
    u: &EagerTensor,
    b: &Rc<aixr_cuda::Session>,
    g: &Geometry,
    o: EagerAttentionDiffOptions<'_>,
    query_start: u64,
    key_start: u64,
) -> Result<EagerAttentionGradients> {
    if o.attention.mask.is_some() || o.attention.partitions != 1 || o.dropout.is_some() {
        return Err(unsupported(
            "CUDA backward supports causal/unmasked F32 only, no dropout or explicit mask",
        ));
    }
    let mut payload = 0usize;
    for t in [q, k, v, u, q, k, v] {
        payload = payload
            .checked_add(t.logical_bytes()?)
            .ok_or(Error::Overflow)?;
    }
    if payload > o.limits.max_payload_bytes {
        return Err(Error::InvalidArgument(
            "CUDA attention backward payload admission exceeded".into(),
        ));
    }
    let raw = |x: &EagerTensor| -> Result<Rc<aixr_cuda::Buffer>> {
        if let Storage::Cuda(t, _, session) = &x.0 {
            if Rc::ptr_eq(session, b) {
                return Ok(t.clone());
            }
        }
        Err(unsupported(
            "CUDA attention requires same-context F32 resident storage",
        ))
    };
    let (qq, kk, vv, uu) = (raw(q)?, raw(k)?, raw(v)?, raw(u)?);
    let shape = aixr_cuda::AttentionShape {
        batch: g.batch,
        query_heads: g.hq,
        kv_heads: g.hk,
        query_rows: g.q,
        key_rows: g.k,
        key_width: g.d,
        value_width: g.dv,
    };
    let options = aixr_cuda::AttentionBackwardOptions {
        attention: aixr_cuda::AttentionOptions {
            causal: o.attention.causal,
            query_start,
            key_start,
            scale: o.attention.scale,
            max_work_terms: o.limits.max_work,
        },
        max_scratch_bytes: usize::try_from(o.attention.max_scratch_bytes)
            .map_err(|_| Error::Overflow)?,
    };
    let r = b
        .scaled_dot_product_attention_backward(&qq, &kk, &vv, &uu, shape, options)
        .map_err(cuda_error)?;
    let wrap = |raw: aixr_cuda::Buffer, t: &EagerTensor| {
        EagerTensor(Storage::Cuda(Rc::new(raw), t.shape().to_vec(), b.clone()))
    };
    Ok(EagerAttentionGradients {
        query: wrap(r.dq, q),
        key: wrap(r.dk, k),
        value: wrap(r.dv, v),
    })
}
#[cfg(feature = "cuda")]
impl EagerTensor {
    /// Native CUDA first-order VJP with explicit absolute sequence positions.
    #[allow(clippy::too_many_arguments)]
    pub fn attention_backward_cuda_positions(
        &self,
        key: &Self,
        value: &Self,
        upstream: &Self,
        o: EagerAttentionDiffOptions<'_>,
        query_start: u64,
        key_start: u64,
    ) -> Result<EagerAttentionGradients> {
        let EagerDevice::Cuda(b) = self.device() else {
            return Err(unsupported("CUDA resident backward required"));
        };
        let g = Geometry::parse(self, key, value, o.attention)?;
        if upstream.shape() != g.output() {
            return Err(Error::Shape("attention upstream shape mismatch".into()));
        }
        cuda_attention_backward(
            self,
            key,
            value,
            upstream,
            &b,
            &g,
            o,
            query_start,
            key_start,
        )
    }
}
