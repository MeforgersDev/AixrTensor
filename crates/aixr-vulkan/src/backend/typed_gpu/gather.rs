//! Native I64-indexed gather. Exact signed index validation is performed on
//! device; only a single failure status is read back. No CPU index decoding,
//! index-to-float conversion, or silent host fallback.
use super::*;

#[derive(Clone, Copy)]
enum GatherKind {
    SameRank(usize),
    Axis(usize),
    Nd(usize),
}
struct GatherPlan {
    word: WordPlan,
    output: Vec<usize>,
    validation_only: bool,
    dtype: TypedDType,
}
impl GatherPlan {
    fn new(
        data: &[usize],
        ids: &[usize],
        dtype: TypedDType,
        kind: GatherKind,
        limits: TypedReductionLimits,
    ) -> Result<Self> {
        let (_, ds) = strides(data)?;
        let (id_count, _) = strides(ids)?;
        let (shape, mut params, validation_count, terms) = match kind {
            GatherKind::SameRank(axis) => {
                if axis >= data.len()
                    || data.len() != ids.len()
                    || data
                        .iter()
                        .zip(ids)
                        .enumerate()
                        .any(|(i, (a, b))| i != axis && a != b)
                {
                    return Err(Error::InvalidShape(
                        "typed gather axis/rank/non-axis extent mismatch".into(),
                    ));
                }
                let mut p = vec![0, 30, 0, dtype as u32, data.len() as u32, axis as u32];
                for i in (0..data.len()).rev() {
                    p.extend([ids[i] as u32, ds[i], data[i] as u32]);
                }
                (ids.to_vec(), p, 0, 1u64)
            }
            GatherKind::Axis(axis) => {
                if axis >= data.len() {
                    return Err(Error::InvalidShape(
                        "typed axis gather axis outside rank".into(),
                    ));
                }
                let mut out = data[..axis].to_vec();
                out.extend_from_slice(ids);
                out.extend_from_slice(&data[axis + 1..]);
                let (elements, _) = strides(&out)?;
                let block = if elements == 0 {
                    0
                } else {
                    strides(&data[axis + 1..])?.0 as u32
                };
                (
                    out,
                    vec![
                        0,
                        31,
                        0,
                        dtype as u32,
                        0,
                        id_count as u32,
                        data[axis] as u32,
                        block,
                        u32::from(elements == 0),
                    ],
                    id_count,
                    1,
                )
            }
            GatherKind::Nd(batch) => {
                if ids.is_empty() || batch >= ids.len() || batch > data.len() {
                    return Err(Error::InvalidShape(
                        "typed GatherNd invalid batch dimensions".into(),
                    ));
                }
                let tuple = ids[ids.len() - 1];
                if tuple == 0 || tuple > data.len() - batch || data[..batch] != ids[..batch] {
                    return Err(Error::InvalidShape(
                        "typed GatherNd tuple or prefix mismatch".into(),
                    ));
                }
                let queries = &ids[..ids.len() - 1];
                let (query_count, qs) = strides(queries)?;
                let mut out = queries.to_vec();
                out.extend_from_slice(&data[batch + tuple..]);
                let (elements, _) = strides(&out)?;
                let block = if elements == 0 {
                    0
                } else {
                    strides(&data[batch + tuple..])?.0 as u32
                };
                let mut p = vec![
                    0,
                    32,
                    0,
                    dtype as u32,
                    0,
                    tuple as u32,
                    batch as u32,
                    block,
                    u32::from(elements == 0),
                ];
                for i in batch..batch + tuple {
                    p.extend([data[i] as u32, ds[i]]);
                }
                for i in 0..batch {
                    p.extend([data[i] as u32, qs[i], ds[i]]);
                }
                (out, p, query_count, tuple as u64)
            }
        };
        let (count, _) = strides(&shape)?;
        let validation_only = count == 0 && validation_count != 0;
        let n = if validation_only {
            validation_count
        } else {
            count
        };
        let total_terms = (n as u64).checked_mul(terms).ok_or(Error::Overflow)?;
        for (name, requested, maximum) in [
            (
                "typed gather terms per lane",
                if n == 0 { 0 } else { terms },
                limits.max_terms_per_lane,
            ),
            (
                "typed gather total coordinate terms",
                total_terms,
                limits.max_total_terms,
            ),
        ] {
            if requested > maximum {
                return Err(Error::Limit {
                    name,
                    requested,
                    maximum,
                });
            }
        }
        params[0] = n as u32;
        let word = WordPlan {
            kernel: Kernel::TypedI64,
            shape: if validation_only {
                vec![n]
            } else {
                shape.clone()
            },
            elements: n,
            params,
            groups: [groups_for(n as u32, 64), 1, 1],
        };
        Ok(Self {
            word,
            output: shape,
            validation_only,
            dtype,
        })
    }
    fn device_check(&self, gpu: &VulkanBackend, data: &[usize], ids: &[usize]) -> Result<()> {
        gpu.validate_typed_shape_dtype(data, self.dtype)?;
        gpu.validate_typed_shape_dtype(ids, TypedDType::I64)?;
        gpu.validate_typed_shape_dtype(&self.output, self.dtype)?;
        if self.word.elements != 0 {
            gpu.validate_typed_shape_dtype(
                &self.word.shape,
                if self.validation_only {
                    TypedDType::Bool
                } else {
                    self.dtype
                },
            )?;
            memory::f32_buffer_bytes(self.word.params.len(), gpu.info().max_storage_buffer_range)?;
        }
        Ok(())
    }
}
impl VulkanBackend {
    fn gather_preflight(
        &self,
        data: &[usize],
        ids: &[usize],
        dtype: TypedDType,
        kind: GatherKind,
        limits: TypedReductionLimits,
    ) -> Result<Vec<usize>> {
        let plan = GatherPlan::new(data, ids, dtype, kind, limits)?;
        plan.device_check(self, data, ids)?;
        Ok(plan.output)
    }
    fn gather_device(
        &self,
        data: &GpuTypedTensor,
        ids: &GpuTypedTensor,
        kind: GatherKind,
        limits: TypedReductionLimits,
    ) -> Result<GpuTypedTensor> {
        self.typed_check(data)?;
        self.typed_check(ids)?;
        if ids.dtype != TypedDType::I64 {
            return Err(Error::Unsupported(
                "typed gather requires I64 indices".into(),
            ));
        }
        let plan = GatherPlan::new(data.shape(), ids.shape(), data.dtype, kind, limits)?;
        plan.device_check(self, data.shape(), ids.shape())?;
        if plan.validation_only {
            // Preserve CPU empty-output index validity semantics: execute
            // validation lanes and discard their tiny Boolean scratch.
            drop(self.dispatch_typed(data, ids, TypedDType::Bool, plan.word, true)?);
            return Ok(GpuTypedTensor {
                storage: self.empty_or_output(0)?,
                shape: plan.output,
                dtype: data.dtype,
            });
        }
        self.dispatch_typed(data, ids, data.dtype, plan.word, true)
    }
    /// Same-rank gather: replace one coordinate using an I64 index tensor.
    pub fn validate_typed_gather(
        &self,
        data: &[usize],
        ids: &[usize],
        axis: usize,
        dtype: TypedDType,
        limits: TypedReductionLimits,
    ) -> Result<Vec<usize>> {
        self.gather_preflight(data, ids, dtype, GatherKind::SameRank(axis), limits)
    }
    pub fn typed_gather(
        &self,
        data: &GpuTypedTensor,
        ids: &GpuTypedTensor,
        axis: usize,
        limits: TypedReductionLimits,
    ) -> Result<GpuTypedTensor> {
        self.gather_device(data, ids, GatherKind::SameRank(axis), limits)
    }
    /// Axis gather: data prefix + arbitrary-rank index shape + data suffix.
    pub fn validate_typed_gather_axis(
        &self,
        data: &[usize],
        ids: &[usize],
        axis: usize,
        dtype: TypedDType,
        limits: TypedReductionLimits,
    ) -> Result<Vec<usize>> {
        self.gather_preflight(data, ids, dtype, GatherKind::Axis(axis), limits)
    }
    pub fn typed_gather_axis(
        &self,
        data: &GpuTypedTensor,
        ids: &GpuTypedTensor,
        axis: usize,
        limits: TypedReductionLimits,
    ) -> Result<GpuTypedTensor> {
        self.gather_device(data, ids, GatherKind::Axis(axis), limits)
    }
    /// Coordinate gather with explicit batch prefix and tuple length.
    pub fn validate_typed_gather_nd(
        &self,
        data: &[usize],
        ids: &[usize],
        batch: usize,
        dtype: TypedDType,
        limits: TypedReductionLimits,
    ) -> Result<Vec<usize>> {
        self.gather_preflight(data, ids, dtype, GatherKind::Nd(batch), limits)
    }
    pub fn typed_gather_nd(
        &self,
        data: &GpuTypedTensor,
        ids: &GpuTypedTensor,
        batch: usize,
        limits: TypedReductionLimits,
    ) -> Result<GpuTypedTensor> {
        self.gather_device(data, ids, GatherKind::Nd(batch), limits)
    }
}
