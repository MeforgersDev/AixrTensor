//! Native F32 vector/matrix/batched contraction over typed leases. Leading
//! broadcast geometry is normalized with native remap, then one tiled
//! resident matmul kernel processes all contiguous batches.
use super::*;
struct Plan {
    a_normal: Vec<usize>,
    b_normal: Vec<usize>,
    a_expanded: Vec<usize>,
    b_expanded: Vec<usize>,
    output: Vec<usize>,
    batches: usize,
    m: usize,
    k: usize,
    n: usize,
    batched: bool,
}
impl Plan {
    fn new(a: &[usize], b: &[usize]) -> Result<Self> {
        strides(a)?;
        strides(b)?;
        if a.is_empty() || b.is_empty() {
            return Err(Error::InvalidShape(
                "typed F32 matmul rank >= 1 required".into(),
            ));
        }
        let av = a.len() == 1;
        let bv = b.len() == 1;
        let an = if av { vec![1, a[0]] } else { a.to_vec() };
        let bn = if bv { vec![b[0], 1] } else { b.to_vec() };
        let m = an[an.len() - 2];
        let k = an[an.len() - 1];
        let bk = bn[bn.len() - 2];
        let n = bn[bn.len() - 1];
        if k != bk {
            return Err(Error::InvalidShape(
                "typed F32 matmul contraction mismatch".into(),
            ));
        }
        let batch = broadcast_shape(&an[..an.len() - 2], &bn[..bn.len() - 2])?;
        let (batches, _) = strides(&batch)?;
        let mut ae = batch.clone();
        ae.extend([m, k]);
        let mut be = batch.clone();
        be.extend([k, n]);
        let mut output = batch.clone();
        if !av {
            output.push(m);
        }
        if !bv {
            output.push(n);
        }
        Ok(Self {
            a_normal: an,
            b_normal: bn,
            a_expanded: ae,
            b_expanded: be,
            output,
            batches,
            m,
            k,
            n,
            batched: !batch.is_empty(),
        })
    }
}
impl VulkanBackend {
    /// Returns logical output geometry and extra temporary resident bytes for
    /// expanded batch operands. Admission verifies tile launch geometry and
    /// scalar-work bounds before allocating or uploading anything.
    pub fn validate_typed_f32_matmul(
        &self,
        a: &[usize],
        b: &[usize],
        limits: TypedReductionLimits,
    ) -> Result<(Vec<usize>, u64)> {
        let p = Plan::new(a, b)?;
        self.validate_typed_shape_dtype(a, TypedDType::F32)?;
        self.validate_typed_shape_dtype(b, TypedDType::F32)?;
        let ac = self.validate_typed_shape_dtype(&p.a_expanded, TypedDType::F32)?;
        let bc = self.validate_typed_shape_dtype(&p.b_expanded, TypedDType::F32)?;
        let oc = self.validate_typed_shape_dtype(&p.output, TypedDType::F32)?;
        let (count, groups, kernel) = if p.batched {
            let s = BatchedMatmulShape::new(ac, bc, p.batches, p.m, p.k, p.n)?;
            (
                s.output_count,
                [groups_for(s.cols, 8), groups_for(s.rows, 8), s.batches],
                Kernel::BatchedMatmul,
            )
        } else {
            let s = MatmulShape::new(ac, bc, p.m, p.k, p.n)?;
            (
                s.output_count,
                [groups_for(s.cols, 8), groups_for(s.rows, 8), 1],
                Kernel::Matmul,
            )
        };
        if count != oc {
            return Err(Error::InvalidShape(
                "native F32 matmul metadata mismatch".into(),
            ));
        }
        let terms = if count == 0 { 0 } else { p.k as u64 };
        let total = terms.checked_mul(count as u64).ok_or(Error::Overflow)?;
        for (name, requested, maximum) in [
            (
                "typed F32 matmul terms per lane",
                terms,
                limits.max_terms_per_lane,
            ),
            (
                "typed F32 matmul total terms",
                total,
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
        kernel.check_descriptor_limits(&self.ctx)?;
        if count != 0 {
            check_dispatch(groups, self.info().max_compute_work_group_count)?;
        }
        let mut temp = 0u64;
        for (normal, expanded, count) in [
            (&p.a_normal, &p.a_expanded, ac),
            (&p.b_normal, &p.b_expanded, bc),
        ] {
            if normal != expanded {
                temp = temp
                    .checked_add(TypedDType::F32.resident_bytes_for(count.max(1))?)
                    .ok_or(Error::Overflow)?;
            }
        }
        Ok((p.output, temp))
    }
    pub fn typed_f32_matmul(
        &self,
        a: &GpuTypedTensor,
        b: &GpuTypedTensor,
        limits: TypedReductionLimits,
    ) -> Result<GpuTypedTensor> {
        self.typed_check(a)?;
        self.typed_check(b)?;
        if a.dtype != TypedDType::F32 || b.dtype != TypedDType::F32 {
            return Err(Error::Unsupported(
                "typed F32 matmul requires F32 operands".into(),
            ));
        }
        let (shape, _) = self.validate_typed_f32_matmul(a.shape(), b.shape(), limits)?;
        let p = Plan::new(a.shape(), b.shape())?;
        let left = self.typed_reshape(a, &p.a_normal)?;
        let right = self.typed_reshape(b, &p.b_normal)?;
        let left = if p.a_normal == p.a_expanded {
            left
        } else {
            self.typed_broadcast(&left, &p.a_expanded)?
        };
        let right = if p.b_normal == p.b_expanded {
            right
        } else {
            self.typed_broadcast(&right, &p.b_expanded)?
        };
        let storage = if p.batched {
            self.batched_matmul_buffers(&left.storage, &right.storage, p.batches, p.m, p.k, p.n)?
        } else {
            self.matmul_buffers(&left.storage, &right.storage, p.m, p.k, p.n)?
        };
        Ok(GpuTypedTensor {
            storage,
            shape,
            dtype: TypedDType::F32,
        })
    }
}
