//! Exact bitwise device selection, floating comparison and joins. The
//! conditional shader uses integer bit representations even for IEEE values.
use super::*;

impl VulkanBackend {
    fn validate_conditional_output(&self, s: &[usize], dt: TypedDType) -> Result<usize> {
        let n = self.validate_typed_shape_dtype(s, dt)?;
        Kernel::TypedConditional.check_descriptor_limits(&self.ctx)?;
        memory::f32_buffer_bytes(5 + 4 * s.len(), self.info().max_storage_buffer_range)?;
        Ok(n)
    }
    pub fn validate_typed_select(
        &self,
        mask: &[usize],
        a: &[usize],
        b: &[usize],
        dt: TypedDType,
    ) -> Result<Vec<usize>> {
        self.validate_typed_shape_dtype(mask, TypedDType::Bool)?;
        self.validate_typed_shape_dtype(a, dt)?;
        self.validate_typed_shape_dtype(b, dt)?;
        let shape = broadcast_shape(&broadcast_shape(a, b)?, mask)?;
        self.validate_conditional_output(&shape, dt)?;
        Ok(shape)
    }
    pub fn validate_typed_float_compare(
        &self,
        a: &[usize],
        b: &[usize],
        dt: TypedDType,
    ) -> Result<Vec<usize>> {
        if !dt.is_float() {
            return Err(Error::Unsupported(
                "floating comparison requires IEEE operands".into(),
            ));
        }
        self.validate_typed_shape_dtype(a, dt)?;
        self.validate_typed_shape_dtype(b, dt)?;
        let shape = broadcast_shape(a, b)?;
        self.validate_conditional_output(&shape, TypedDType::Bool)?;
        Ok(shape)
    }
    fn conditional_plan(
        &self,
        a: &GpuTypedTensor,
        b: &GpuTypedTensor,
        mask: Option<&GpuTypedTensor>,
        shape: Vec<usize>,
        op: u32,
        dt: TypedDType,
    ) -> Result<WordPlan> {
        let elements = self.validate_conditional_output(&shape, dt)?;
        let sa = aligned_strides(a.shape(), &shape)?;
        let sb = aligned_strides(b.shape(), &shape)?;
        let sc = if let Some(c) = mask {
            aligned_strides(c.shape(), &shape)?
        } else {
            vec![0; shape.len()]
        };
        let mut params = vec![elements as u32, op, 0, a.dtype as u32, shape.len() as u32];
        for axis in (0..shape.len()).rev() {
            params.extend([shape[axis] as u32, sa[axis], sb[axis], sc[axis]]);
        }
        Ok(WordPlan {
            kernel: Kernel::TypedConditional,
            shape,
            elements,
            params,
            groups: [groups_for(elements as u32, 64), 1, 1],
        })
    }
    pub fn typed_select(
        &self,
        mask: &GpuTypedTensor,
        a: &GpuTypedTensor,
        b: &GpuTypedTensor,
    ) -> Result<GpuTypedTensor> {
        self.binary_types(a, b)?;
        self.typed_check(mask)?;
        if mask.dtype != TypedDType::Bool {
            return Err(Error::Unsupported("typed select requires Bool mask".into()));
        }
        let shape = self.validate_typed_select(mask.shape(), a.shape(), b.shape(), a.dtype)?;
        let p = self.conditional_plan(a, b, Some(mask), shape, 0, a.dtype)?;
        self.dispatch_typed_extra(a, b, Some(mask), a.dtype, p, false)
    }
    pub(super) fn typed_float_compare(
        &self,
        op: TypedCompare,
        a: &GpuTypedTensor,
        b: &GpuTypedTensor,
    ) -> Result<GpuTypedTensor> {
        let shape = self.validate_typed_float_compare(a.shape(), b.shape(), a.dtype)?;
        let p = self.conditional_plan(a, b, None, shape, op as u32, TypedDType::Bool)?;
        self.dispatch_typed_extra(a, b, Some(a), TypedDType::Bool, p, false)
    }
    pub fn validate_typed_concat(
        &self,
        a: &[usize],
        b: &[usize],
        axis: usize,
        dt: TypedDType,
    ) -> Result<Vec<usize>> {
        self.validate_typed_shape_dtype(a, dt)?;
        self.validate_typed_shape_dtype(b, dt)?;
        if axis >= a.len()
            || a.len() != b.len()
            || a.iter()
                .zip(b)
                .enumerate()
                .any(|(i, (a, b))| i != axis && a != b)
        {
            return Err(Error::InvalidShape(
                "typed concatenate shape mismatch".into(),
            ));
        }
        let mut shape = a.to_vec();
        shape[axis] = shape[axis].checked_add(b[axis]).ok_or(Error::Overflow)?;
        self.validate_conditional_output(&shape, dt)?;
        // Shader uses width*inner for the row stride. Validate even if an
        // earlier axis is zero and would make the overall tensor empty.
        let (_, s) = strides(&shape)?;
        (shape[axis] as u32)
            .checked_mul(s[axis])
            .ok_or(Error::Overflow)?;
        Ok(shape)
    }
    pub fn typed_concat_pair(
        &self,
        a: &GpuTypedTensor,
        b: &GpuTypedTensor,
        axis: usize,
    ) -> Result<GpuTypedTensor> {
        self.binary_types(a, b)?;
        let shape = self.validate_typed_concat(a.shape(), b.shape(), axis, a.dtype)?;
        if a.shape[axis] == 0 {
            return self.typed_reshape(b, &shape);
        }
        if b.shape[axis] == 0 {
            return self.typed_reshape(a, &shape);
        }
        let (elements, s) = strides(&shape)?;
        let p = WordPlan {
            kernel: Kernel::TypedConditional,
            params: vec![
                elements as u32,
                1,
                0,
                a.dtype as u32,
                shape.len() as u32,
                a.shape[axis] as u32,
                b.shape[axis] as u32,
                s[axis],
            ],
            shape,
            elements,
            groups: [groups_for(elements as u32, 64), 1, 1],
        };
        self.dispatch_typed_extra(a, b, Some(a), a.dtype, p, false)
    }
}
