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

/// Immutable typed logical layout. Strides and offsets are in scalar elements,
/// not bytes; dtype and computed aligned byte span belong to the owned view.
/// Non-injective layouts (broadcast/padding overlaps) are deliberately
/// read-only. No mutation through aliases or arbitrary native pointer import.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum TypedLayout {
    Affine {
        shape: Vec<usize>,
        strides: Vec<usize>,
        offset: usize,
    },
    /// A logical axis is split into outer tiles and an inner tile coordinate.
    /// Physically padded tails are never read; e.g. (N,C,H,W) / C4 storage
    /// can be addressed with outer C block stride and inner C lane stride.
    Blocked {
        shape: Vec<usize>,
        outer_strides: Vec<usize>,
        offset: usize,
        block_axis: usize,
        block: usize,
        inner_stride: usize,
    },
}
impl TypedLayout {
    pub fn shape(&self) -> &[usize] {
        match self {
            Self::Affine { shape, .. } | Self::Blocked { shape, .. } => shape,
        }
    }
}

/// Descriptor records one logical context, immutable backing payload and
/// layout. The byte span is the bounding interval of every reachable byte,
/// rounded to whole resident words separately for packed U8/Bool. Holes and
/// zero strides need not touch all bytes in that interval.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct TypedViewDescriptor {
    pub dtype: TypedDType,
    pub device_uuid: [u8; 16],
    pub session_id: u64,
    pub layout: TypedLayout,
    pub logical_elements: usize,
    pub storage_elements: usize,
    pub storage_resident_bytes: u64,
    pub storage_allocation_bytes: u64,
    pub logical_byte_span: std::ops::Range<u64>,
    pub aligned_word_byte_span: std::ops::Range<u64>,
}
/// Retains the original native immutable storage lease. materialize_typed_view
/// is the sole operation that creates dense output; views carry no handles
/// usable as raw or writable buffers.
#[derive(Clone, Debug)]
pub struct GpuTypedView {
    backing: GpuTypedTensor,
    descriptor: TypedViewDescriptor,
}
impl GpuTypedView {
    pub fn descriptor(&self) -> &TypedViewDescriptor {
        &self.descriptor
    }
}
struct CheckedLayout {
    shape: Vec<usize>,
    strides: Vec<u32>,
    offset: u32,
    block: Option<(usize, u32, u32)>,
    elements: usize,
    max_address: Option<u32>,
}
fn check_layout(layout: &TypedLayout, storage_elements: usize) -> Result<CheckedLayout> {
    let (shape, raw, offset, blocked) = match layout {
        TypedLayout::Affine {
            shape,
            strides,
            offset,
        } => (shape, strides, *offset, None),
        TypedLayout::Blocked {
            shape,
            outer_strides,
            offset,
            block_axis,
            block,
            inner_stride,
        } => (
            shape,
            outer_strides,
            *offset,
            Some((*block_axis, *block, *inner_stride)),
        ),
    };
    let (elements, _) = strides(shape)?;
    if raw.len() != shape.len() {
        return Err(Error::InvalidShape(
            "typed view stride rank mismatch".into(),
        ));
    }
    let stride: Vec<u32> = raw
        .iter()
        .map(|&s| u32::try_from(s).map_err(|_| Error::Overflow))
        .collect::<Result<_>>()?;
    let off = u32::try_from(offset).map_err(|_| Error::Overflow)?;
    let block = if let Some((axis, block, inner)) = blocked {
        if axis >= shape.len() || block == 0 {
            return Err(Error::InvalidShape(
                "typed blocked layout axis/size invalid".into(),
            ));
        }
        Some((
            axis,
            u32::try_from(block).map_err(|_| Error::Overflow)?,
            u32::try_from(inner).map_err(|_| Error::Overflow)?,
        ))
    } else {
        None
    };
    if offset > storage_elements {
        return Err(Error::InvalidShape(
            "typed view offset exceeds backing".into(),
        ));
    }
    let max_address = if elements == 0 {
        None
    } else {
        let mut hi = off;
        for (axis, (&dim, &s)) in shape.iter().zip(&stride).enumerate() {
            let tail = u32::try_from(dim - 1).map_err(|_| Error::Overflow)?;
            let extent = if let Some((block_axis, size, inner)) = block.filter(|b| b.0 == axis) {
                debug_assert_eq!(axis, block_axis);
                let tiles = tail / size;
                let remainder = tail % size;
                let final_tile = tiles
                    .checked_mul(s)
                    .and_then(|v| v.checked_add(remainder.checked_mul(inner)?))
                    .ok_or(Error::Overflow)?;
                // Arbitrary positive tile/inner strides can cause the prior
                // complete tile's last position to exceed the final partial
                // tile; bound both, not merely the last logical coordinate.
                let prior_tile = if tiles > 0 {
                    (tiles - 1)
                        .checked_mul(s)
                        .and_then(|v| v.checked_add((size - 1).checked_mul(inner)?))
                        .ok_or(Error::Overflow)?
                } else {
                    0
                };
                final_tile.max(prior_tile)
            } else {
                tail.checked_mul(s).ok_or(Error::Overflow)?
            };
            hi = hi.checked_add(extent).ok_or(Error::Overflow)?;
        }
        if hi as usize >= storage_elements {
            return Err(Error::InvalidShape(
                "typed view reachable span exceeds backing".into(),
            ));
        }
        Some(hi)
    };
    Ok(CheckedLayout {
        shape: shape.clone(),
        strides: stride,
        offset: off,
        block,
        elements,
        max_address,
    })
}
impl CheckedLayout {
    fn plan(&self, dtype: TypedDType) -> Result<WordPlan> {
        let mut p = remap(self.shape.clone(), &self.strides, self.offset, dtype)?;
        if let Some((axis, size, inner)) = self.block {
            p.params[1] = 43;
            // The shader visits axes in reverse, same as all remaps.
            p.params
                .extend([(self.shape.len() - 1 - axis) as u32, size, inner]);
        }
        Ok(p)
    }
}
impl VulkanBackend {
    /// Construct a checked immutable view without transferring/dispatching
    /// tensor contents. Padded, zero-stride, and blocked mappings retain the
    /// same actual backend allocation and device identity.
    pub fn typed_view(
        &self,
        backing: &GpuTypedTensor,
        layout: TypedLayout,
    ) -> Result<GpuTypedView> {
        self.typed_check(backing)?;
        let checked = check_layout(&layout, backing.len())?;
        self.validate_typed_shape_dtype(layout.shape(), backing.dtype())?;
        let p = checked.plan(backing.dtype())?;
        self.validate_remap(backing.shape(), &p, backing.dtype())?;
        let width = backing.dtype().logical_element_bytes();
        let start = u64::from(checked.offset) * width;
        let end = checked
            .max_address
            .map_or(start, |max| (u64::from(max) + 1) * width);
        let aligned = if checked.elements == 0 {
            start..start
        } else {
            (start / 4 * 4)..(end.div_ceil(4) * 4)
        };
        if aligned.end > backing.resident_bytes() {
            return Err(Error::Internal(
                "typed aligned span exceeds actual resident payload".into(),
            ));
        }
        let descriptor = TypedViewDescriptor {
            dtype: backing.dtype(),
            device_uuid: self.info().uuid,
            session_id: self.session_id(),
            layout,
            logical_elements: checked.elements,
            storage_elements: backing.len(),
            storage_resident_bytes: backing.resident_bytes(),
            storage_allocation_bytes: backing.allocation_bytes(),
            logical_byte_span: start..end,
            aligned_word_byte_span: aligned,
        };
        Ok(GpuTypedView {
            backing: backing.clone(),
            descriptor,
        })
    }
    /// Explicit materialization, preserving immutable backing through native
    /// dispatch and returning fresh contiguous storage. No alias mutation.
    pub fn materialize_typed_view(&self, view: &GpuTypedView) -> Result<GpuTypedTensor> {
        self.typed_check(&view.backing)?;
        let checked = check_layout(&view.descriptor.layout, view.backing.len())?;
        let plan = checked.plan(view.backing.dtype())?;
        self.validate_remap(view.backing.shape(), &plan, view.backing.dtype())?;
        // A complete dense view is just metadata and shares the lease.
        let (_, dense) = strides(&checked.shape)?;
        if checked.block.is_none()
            && checked.offset == 0
            && checked.elements == view.backing.len()
            && checked.strides == dense
        {
            return self.typed_reshape(&view.backing, &checked.shape);
        }
        self.dispatch_typed(
            &view.backing,
            &view.backing,
            view.backing.dtype(),
            plan,
            false,
        )
    }
}

#[cfg(test)]
mod owned_layout_tests {
    use super::*;
    #[test]
    fn partial_block_tail_requires_prior_full_tile_span() {
        let layout = TypedLayout::Blocked {
            shape: vec![5],
            outer_strides: vec![1],
            offset: 0,
            block_axis: 0,
            block: 4,
            inner_stride: 10,
        };
        // Last coordinate at 1, but prior complete tile touches address 30.
        assert!(check_layout(&layout, 30).is_err());
        assert_eq!(check_layout(&layout, 31).unwrap().max_address, Some(30));
        assert!(check_layout(
            &TypedLayout::Affine {
                shape: vec![2, 2],
                strides: vec![usize::MAX, 1],
                offset: 0
            },
            usize::MAX
        )
        .is_err());
    }
}
