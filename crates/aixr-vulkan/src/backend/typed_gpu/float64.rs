//! Direct native IEEE F64 arithmetic over existing two-word typed storage.
//! Pointwise and contraction broadcast offsets are evaluated in the shader;
//! no F32 conversion or host/device materialization. Ordered selected-axis
//! reductions and K-ascending products preserve the scalar reduction order.
use super::*;

fn unsupported(msg: &str) -> Error {
    Error::Unsupported(msg.into())
}
fn shape_error(msg: &str) -> Error {
    Error::InvalidShape(msg.into())
}
fn f64_only(a: &GpuTypedTensor) -> Result<()> {
    if a.dtype != TypedDType::F64 {
        Err(unsupported("native F64 requires F64 operands"))
    } else {
        Ok(())
    }
}
fn work(terms: u64, count: usize, limits: TypedReductionLimits) -> Result<()> {
    let total = terms.checked_mul(count as u64).ok_or(Error::Overflow)?;
    for (name, requested, maximum) in [
        (
            "native F64 terms per lane",
            terms,
            limits.max_terms_per_lane,
        ),
        ("native F64 total terms", total, limits.max_total_terms),
    ] {
        if requested > maximum {
            return Err(Error::Limit {
                name,
                requested,
                maximum,
            });
        }
    }
    Ok(())
}
fn plan(shape: Vec<usize>, params: Vec<u32>) -> Result<WordPlan> {
    let (elements, _) = strides(&shape)?;
    let groups = [
        groups_for(u32::try_from(elements).map_err(|_| Error::Overflow)?, 64),
        1,
        1,
    ];
    Ok(WordPlan {
        kernel: Kernel::TypedF64,
        shape,
        elements,
        params,
        groups,
    })
}
fn reduction_plan(
    shape: &[usize],
    axes: &[usize],
    keepdim: bool,
    op: RowReduction,
    limits: TypedReductionLimits,
) -> Result<WordPlan> {
    let op = match op {
        RowReduction::Sum => 0,
        RowReduction::Mean => 1,
        RowReduction::Min => 2,
        RowReduction::Max => 3,
        _ => {
            return Err(unsupported(
                "native F64 logarithmic reduction is not implemented",
            ))
        }
    };
    let (input_count, input_strides) = strides(shape)?;
    let mut selected = vec![false; shape.len()];
    for &axis in axes {
        if axis >= shape.len() || std::mem::replace(&mut selected[axis], true) {
            return Err(shape_error(
                "invalid or duplicate native F64 reduction axis",
            ));
        }
    }
    let out = shape
        .iter()
        .zip(&selected)
        .filter_map(|(&n, &r)| {
            if !r {
                Some(n)
            } else if keepdim {
                Some(1)
            } else {
                None
            }
        })
        .collect::<Vec<_>>();
    let (count, _) = strides(&out)?;
    let empty_lane = shape.iter().zip(&selected).any(|(&d, &r)| r && d == 0);
    if !axes.is_empty() && empty_lane && count != 0 && op >= 2 {
        return Err(shape_error("empty native F64 extrema"));
    }
    let width = if axes.is_empty() || empty_lane || count == 0 {
        0
    } else {
        shape
            .iter()
            .zip(&selected)
            .filter(|(_, r)| **r)
            .try_fold(1u32, |n, (&d, _)| {
                n.checked_mul(u32::try_from(d).map_err(|_| Error::Overflow)?)
                    .ok_or(Error::Overflow)
            })?
    };
    if !axes.is_empty()
        && u64::from(width)
            .checked_mul(count as u64)
            .ok_or(Error::Overflow)?
            != input_count as u64
    {
        return Err(shape_error("native F64 reduction geometry"));
    }
    work(u64::from(width), count, limits)?;
    let mut params = vec![count as u32, 30, width, op, 0, shape.len() as u32];
    for axis in (0..shape.len()).rev() {
        params.extend([
            shape[axis] as u32,
            input_strides[axis],
            u32::from(selected[axis]),
        ]);
    }
    plan(out, params)
}
fn matmul_plan(a: &[usize], b: &[usize], limits: TypedReductionLimits) -> Result<WordPlan> {
    let (_, ast) = strides(a)?;
    let (_, bst) = strides(b)?;
    if a.is_empty() || b.is_empty() {
        return Err(shape_error("native F64 matmul requires rank >=1"));
    }
    let av = a.len() == 1;
    let bv = b.len() == 1;
    let (m, k, ab) = if av {
        (1, a[0], &a[..0])
    } else {
        (a[a.len() - 2], a[a.len() - 1], &a[..a.len() - 2])
    };
    let (bk, n, bb) = if bv {
        (b[0], 1, &b[..0])
    } else {
        (b[b.len() - 2], b[b.len() - 1], &b[..b.len() - 2])
    };
    if bk != k {
        return Err(shape_error("native F64 matmul inner extent"));
    }
    let batch = broadcast_shape(ab, bb)?;
    let mut out = batch.clone();
    if !av {
        out.push(m);
    }
    if !bv {
        out.push(n);
    }
    let (count, _) = strides(&out)?;
    work(if count == 0 { 0 } else { k as u64 }, count, limits)?;
    let mut params = vec![
        count as u32,
        20,
        0,
        0,
        batch.len() as u32,
        m as u32,
        n as u32,
        k as u32,
    ];
    for axis in (0..batch.len()).rev() {
        let ai =
            axis.checked_sub(batch.len() - ab.len())
                .map_or(0, |i| if ab[i] == 1 { 0 } else { ast[i] });
        let bi =
            axis.checked_sub(batch.len() - bb.len())
                .map_or(0, |i| if bb[i] == 1 { 0 } else { bst[i] });
        params.extend([batch[axis] as u32, ai, bi]);
    }
    plan(out, params)
}
impl VulkanBackend {
    fn check_native_f64(&self) -> Result<()> {
        self.check_health()?;
        if !self.info().shader_float64 {
            return Err(unsupported(
                "native F64 arithmetic requires advertised shaderFloat64",
            ));
        }
        // Existing two-word F64 storage/layout currently shares the
        // admitted wide-integer storage path. This conservative requirement
        // is separate from the Float64-only arithmetic SPIR-V module.
        if !self.info().shader_int64 {
            return Err(unsupported(
                "existing F64 storage requires advertised shaderInt64",
            ));
        }
        Kernel::TypedF64.check_descriptor_limits(&self.ctx)
    }
    fn validate_f64_plan(&self, p: &WordPlan) -> Result<()> {
        self.check_native_f64()?;
        if self.validate_typed_shape_dtype(&p.shape, TypedDType::F64)? != p.elements {
            return Err(shape_error("native F64 plan geometry"));
        }
        if p.elements != 0 {
            check_dispatch(p.groups, self.info().max_compute_work_group_count)?;
            memory::f32_buffer_bytes(p.params.len(), self.info().max_storage_buffer_range)?;
        }
        Ok(())
    }
    pub fn validate_typed_f64_binary(
        &self,
        a: &[usize],
        b: &[usize],
        op: BinaryOp,
    ) -> Result<Vec<usize>> {
        self.check_native_f64()?;
        if matches!(op, BinaryOp::Equal | BinaryOp::Greater) {
            return Err(unsupported(
                "native F64 comparisons require explicit Bool output",
            ));
        }
        self.validate_typed_shape_dtype(a, TypedDType::F64)?;
        self.validate_typed_shape_dtype(b, TypedDType::F64)?;
        let out = broadcast_shape(a, b)?;
        let (count, _) = strides(&out)?;
        aligned_strides(a, &out)?;
        aligned_strides(b, &out)?;
        self.validate_typed_shape_dtype(&out, TypedDType::F64)?;
        if count != 0 {
            memory::f32_buffer_bytes(5 + 3 * out.len(), self.info().max_storage_buffer_range)?;
        }
        Ok(out)
    }
    pub fn typed_f64_binary(
        &self,
        op: BinaryOp,
        a: &GpuTypedTensor,
        b: &GpuTypedTensor,
    ) -> Result<GpuTypedTensor> {
        self.typed_check(a)?;
        self.typed_check(b)?;
        f64_only(a)?;
        f64_only(b)?;
        let shape = self.validate_typed_f64_binary(a.shape(), b.shape(), op)?;
        let mut p = WordPlan::new(a, b, shape, op as u32, TypedOverflow::Wrapping)?;
        p.kernel = Kernel::TypedF64;
        self.validate_f64_plan(&p)?;
        self.dispatch_typed(a, b, TypedDType::F64, p, false)
    }
    pub fn validate_typed_f64_unary(&self, shape: &[usize], op: UnaryOp) -> Result<()> {
        self.check_native_f64()?;
        if !matches!(
            op,
            UnaryOp::Neg | UnaryOp::Abs | UnaryOp::Relu | UnaryOp::Sqrt
        ) {
            return Err(unsupported(
                "native F64 transcendental unary rule unavailable",
            ));
        }
        self.validate_typed_shape_dtype(shape, TypedDType::F64)?;
        Ok(())
    }
    pub fn typed_f64_unary(&self, op: UnaryOp, a: &GpuTypedTensor) -> Result<GpuTypedTensor> {
        self.typed_check(a)?;
        f64_only(a)?;
        self.validate_typed_f64_unary(a.shape(), op)?;
        let mut p = WordPlan::new(
            a,
            a,
            a.shape().to_vec(),
            10 + op as u32,
            TypedOverflow::Wrapping,
        )?;
        p.kernel = Kernel::TypedF64;
        self.validate_f64_plan(&p)?;
        self.dispatch_typed(a, a, TypedDType::F64, p, false)
    }
    pub fn validate_typed_f64_reduction(
        &self,
        shape: &[usize],
        axes: &[usize],
        keepdim: bool,
        op: RowReduction,
        limits: TypedReductionLimits,
    ) -> Result<Vec<usize>> {
        self.check_native_f64()?;
        self.validate_typed_shape_dtype(shape, TypedDType::F64)?;
        let p = reduction_plan(shape, axes, keepdim, op, limits)?;
        self.validate_f64_plan(&p)?;
        Ok(p.shape)
    }
    pub fn typed_f64_reduce(
        &self,
        a: &GpuTypedTensor,
        axes: &[usize],
        keepdim: bool,
        op: RowReduction,
        limits: TypedReductionLimits,
    ) -> Result<GpuTypedTensor> {
        self.typed_check(a)?;
        f64_only(a)?;
        self.validate_typed_f64_reduction(a.shape(), axes, keepdim, op, limits)?;
        let p = reduction_plan(a.shape(), axes, keepdim, op, limits)?;
        if axes.is_empty() {
            return self.typed_reshape(a, &p.shape);
        }
        self.dispatch_typed(a, a, TypedDType::F64, p, false)
    }
    pub fn validate_typed_f64_matmul(
        &self,
        a: &[usize],
        b: &[usize],
        limits: TypedReductionLimits,
    ) -> Result<Vec<usize>> {
        self.check_native_f64()?;
        self.validate_typed_shape_dtype(a, TypedDType::F64)?;
        self.validate_typed_shape_dtype(b, TypedDType::F64)?;
        let p = matmul_plan(a, b, limits)?;
        self.validate_f64_plan(&p)?;
        Ok(p.shape)
    }
    pub fn typed_f64_matmul(
        &self,
        a: &GpuTypedTensor,
        b: &GpuTypedTensor,
        limits: TypedReductionLimits,
    ) -> Result<GpuTypedTensor> {
        self.typed_check(a)?;
        self.typed_check(b)?;
        f64_only(a)?;
        f64_only(b)?;
        self.validate_typed_f64_matmul(a.shape(), b.shape(), limits)?;
        let p = matmul_plan(a.shape(), b.shape(), limits)?;
        self.dispatch_typed(a, b, TypedDType::F64, p, false)
    }
}
