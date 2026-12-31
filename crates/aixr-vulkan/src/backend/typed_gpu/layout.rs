//! Explicit native materialization of arbitrary permutation and positive
//! slice layouts. No host transpose, no pretending a noncontiguous view is
//! contiguous; all addresses are bounded before dispatch.
use super::*;

fn remap(
    shape: Vec<usize>,
    physical_strides: &[u32],
    offset: u32,
    dtype: TypedDType,
) -> Result<WordPlan> {
    let (elements, _) = strides(&shape)?;
    if physical_strides.len() != shape.len() {
        return Err(Error::Internal("typed remap rank mismatch".into()));
    }
    let mut params = vec![
        elements as u32,
        25,
        TypedOverflow::Wrapping as u32,
        dtype as u32,
        shape.len() as u32,
    ];
    for i in (0..shape.len()).rev() {
        params.extend([shape[i] as u32, physical_strides[i], 0]);
    }
    params.push(offset);
    Ok(WordPlan {
        kernel: dtype.word_kernel(),
        shape,
        elements,
        params,
        groups: [groups_for(elements as u32, 64), 1, 1],
    })
}
fn permute(input: &[usize], axes: &[usize], dtype: TypedDType) -> Result<WordPlan> {
    if axes.len() != input.len() {
        return Err(Error::InvalidShape(
            "typed permutation rank mismatch".into(),
        ));
    }
    let (_, st) = strides(input)?;
    let mut seen = vec![false; input.len()];
    let mut shape = vec![];
    let mut out_strides = vec![];
    for &axis in axes {
        if axis >= input.len() || seen[axis] {
            return Err(Error::InvalidShape(
                "invalid or duplicate typed permutation axis".into(),
            ));
        }
        seen[axis] = true;
        shape.push(input[axis]);
        out_strides.push(st[axis]);
    }
    remap(shape, &out_strides, 0, dtype)
}
fn slice(
    input: &[usize],
    axis: usize,
    start: usize,
    end: usize,
    step: usize,
    dtype: TypedDType,
) -> Result<WordPlan> {
    if axis >= input.len() || start > end || end > input[axis] || step == 0 {
        return Err(Error::InvalidShape("invalid typed slice bounds".into()));
    }
    let (count, mut st) = strides(input)?;
    let mut shape = input.to_vec();
    shape[axis] = (end - start).div_ceil(step);
    let (elements, _) = strides(&shape)?;
    // Empty outputs never dereference input. For a one-element slice along
    // this axis its stride is irrelevant, even when step exceeds u32.
    if elements == 0 {
        return remap(shape, &st, 0, dtype);
    }
    let offset = st[axis]
        .checked_mul(u32::try_from(start).map_err(|_| Error::Overflow)?)
        .ok_or(Error::Overflow)?;
    st[axis] = if shape[axis] <= 1 {
        0
    } else {
        st[axis]
            .checked_mul(u32::try_from(step).map_err(|_| Error::Overflow)?)
            .ok_or(Error::Overflow)?
    };
    // Verify last reachable address for all axes (nonnegative strides).
    let span = shape.iter().zip(&st).try_fold(offset, |n, (&d, &s)| {
        let extent = u32::try_from(d - 1).map_err(|_| Error::Overflow)?;
        n.checked_add(extent.checked_mul(s).ok_or(Error::Overflow)?)
            .ok_or(Error::Overflow)
    })?;
    if span as usize >= count {
        return Err(Error::InvalidShape(
            "typed slice reachable span exceeds input".into(),
        ));
    }
    remap(shape, &st, offset, dtype)
}
impl VulkanBackend {
    fn validate_remap(&self, input: &[usize], plan: &WordPlan, dtype: TypedDType) -> Result<()> {
        self.validate_typed_shape_dtype(input, dtype)?;
        self.validate_typed_shape_dtype(&plan.shape, dtype)?;
        if plan.elements != 0 {
            memory::f32_buffer_bytes(plan.params.len(), self.info().max_storage_buffer_range)?;
        }
        Ok(())
    }
    /// Strict layout capability preflight; arbitrary validated axis
    /// permutations are materialized by a real native kernel.
    pub fn validate_typed_permute(
        &self,
        input: &[usize],
        axes: &[usize],
        dtype: TypedDType,
    ) -> Result<Vec<usize>> {
        let plan = permute(input, axes, dtype)?;
        self.validate_remap(input, &plan, dtype)?;
        Ok(plan.shape)
    }
    pub fn typed_permute(&self, input: &GpuTypedTensor, axes: &[usize]) -> Result<GpuTypedTensor> {
        self.typed_check(input)?;
        let plan = permute(input.shape(), axes, input.dtype)?;
        self.validate_remap(input.shape(), &plan, input.dtype)?;
        if axes.iter().copied().eq(0..axes.len()) {
            return Ok(input.clone());
        }
        self.dispatch_typed(input, input, input.dtype, plan, false)
    }
    /// Positive-step checked selection along a single axis; zero outputs
    /// skip shader dispatch. Scalar or negative-step slicing is unsupported.
    #[allow(clippy::too_many_arguments)]
    pub fn validate_typed_slice(
        &self,
        input: &[usize],
        axis: usize,
        start: usize,
        end: usize,
        step: usize,
        dtype: TypedDType,
    ) -> Result<Vec<usize>> {
        let plan = slice(input, axis, start, end, step, dtype)?;
        self.validate_remap(input, &plan, dtype)?;
        Ok(plan.shape)
    }
    pub fn typed_slice(
        &self,
        input: &GpuTypedTensor,
        axis: usize,
        start: usize,
        end: usize,
        step: usize,
    ) -> Result<GpuTypedTensor> {
        self.typed_check(input)?;
        let plan = slice(input.shape(), axis, start, end, step, input.dtype)?;
        self.validate_remap(input.shape(), &plan, input.dtype)?;
        if start == 0 && end == input.shape()[axis] && step == 1 {
            return Ok(input.clone());
        }
        self.dispatch_typed(input, input, input.dtype, plan, false)
    }
}
