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

impl VulkanBackend {
    pub fn validate_typed_triangular(
        &self,
        shape: &[usize],
        diagonal_shape: &[usize],
        diagonal_dtype: TypedDType,
        dtype: TypedDType,
    ) -> Result<Vec<usize>> {
        if shape.len() < 2 || !diagonal_shape.is_empty() || diagonal_dtype != TypedDType::I64 {
            return Err(Error::InvalidShape(
                "triangular mask requires rank >= 2 and scalar I64 diagonal".into(),
            ));
        }
        self.validate_typed_shape_dtype(diagonal_shape, diagonal_dtype)?;
        self.validate_conditional_output(shape, dtype)?;
        memory::f32_buffer_bytes(8, self.info().max_storage_buffer_range)?;
        Ok(shape.to_vec())
    }

    /// Real device-side mask using exact bits and a resident signed diagonal.
    pub fn typed_triangular(
        &self,
        input: &GpuTypedTensor,
        diagonal: &GpuTypedTensor,
        upper: bool,
    ) -> Result<GpuTypedTensor> {
        self.typed_check(input)?;
        self.typed_check(diagonal)?;
        let shape = self.validate_typed_triangular(
            input.shape(),
            diagonal.shape(),
            diagonal.dtype,
            input.dtype,
        )?;
        let elements = self.validate_typed_shape_dtype(&shape, input.dtype)?;
        let rank = shape.len();
        let p = WordPlan {
            kernel: Kernel::TypedConditional,
            params: vec![
                elements as u32,
                2,
                0,
                input.dtype as u32,
                rank as u32,
                shape[rank - 2] as u32,
                shape[rank - 1] as u32,
                u32::from(upper),
            ],
            shape,
            elements,
            groups: [groups_for(elements as u32, 64), 1, 1],
        };
        self.dispatch_typed_extra(input, diagonal, Some(input), input.dtype, p, false)
    }

    /// Dynamic-axis scan admission. Empty tensors use a one-word device
    /// validation dispatch. Cap individual lanes to bound invocation time.
    pub fn validate_typed_cumulative_sum(
        &self,
        shape: &[usize],
        axis_shape: &[usize],
        axis_dtype: TypedDType,
        dtype: TypedDType,
        leading_axes: usize,
    ) -> Result<Vec<usize>> {
        if leading_axes >= shape.len()
            || !(axis_shape.is_empty() || axis_shape == [1])
            || !matches!(axis_dtype, TypedDType::I32 | TypedDType::I64)
            || dtype == TypedDType::Bool
        {
            return Err(Error::Unsupported(
                "unsupported typed Vulkan scan profile".into(),
            ));
        }
        self.validate_typed_shape_dtype(axis_shape, axis_dtype)?;
        let n = if dtype == TypedDType::F64 {
            if !self.info().shader_float64 {
                return Err(Error::Unsupported(
                    "native F64 scan requires shaderFloat64".into(),
                ));
            }
            Kernel::TypedF64.check_descriptor_limits(&self.ctx)?;
            self.validate_typed_shape_dtype(shape, dtype)?
        } else {
            self.validate_conditional_output(shape, dtype)?
        };
        if n == 0 {
            self.validate_conditional_output(&[], TypedDType::I32)?;
        }
        if let Some(&extent) = shape[leading_axes..]
            .iter()
            .max()
            .filter(|&&s| n != 0 && s > 65536)
        {
            return Err(Error::Limit {
                name: "typed Vulkan scan lane",
                requested: extent as u64,
                maximum: 65536,
            });
        }
        memory::f32_buffer_bytes(8 + 2 * shape.len(), self.info().max_storage_buffer_range)?;
        Ok(shape.to_vec())
    }

    /// Sequential scan per independent axis lane, with device-local dynamic
    /// axis/overflow validation. No tensor transfer occurs during execution.
    pub fn typed_cumulative_sum(
        &self,
        input: &GpuTypedTensor,
        axis: &GpuTypedTensor,
        leading_axes: usize,
        exclusive: bool,
        reverse: bool,
        overflow: TypedOverflow,
    ) -> Result<GpuTypedTensor> {
        self.typed_check(input)?;
        self.typed_check(axis)?;
        let shape = self.validate_typed_cumulative_sum(
            input.shape(),
            axis.shape(),
            axis.dtype,
            input.dtype,
            leading_axes,
        )?;
        let (elements, stride) = strides(&shape)?;
        if elements == 0 {
            let check = WordPlan {
                kernel: Kernel::TypedConditional,
                shape: vec![],
                elements: 1,
                params: vec![
                    1,
                    4,
                    0,
                    TypedDType::I32 as u32,
                    shape.len() as u32,
                    leading_axes as u32,
                    axis.dtype as u32,
                ],
                groups: [1, 1, 1],
            };
            self.dispatch_typed_extra(axis, axis, Some(axis), TypedDType::I32, check, true)?;
            return self.typed_reshape(input, &shape);
        }
        let f64_scan = input.dtype == TypedDType::F64;
        let mut params = vec![
            elements as u32,
            if f64_scan { 31 } else { 3 },
            overflow as u32,
            input.dtype as u32,
            shape.len() as u32,
            leading_axes as u32,
            axis.dtype as u32,
            u32::from(exclusive) | u32::from(reverse) << 1,
        ];
        for (&d, &s) in shape.iter().zip(&stride) {
            params.extend([d as u32, s]);
        }
        let max_lanes = elements
            / shape[leading_axes..]
                .iter()
                .copied()
                .min()
                .ok_or(Error::Overflow)?;
        let p = WordPlan {
            kernel: if f64_scan {
                Kernel::TypedF64
            } else {
                Kernel::TypedConditional
            },
            shape,
            elements,
            params,
            groups: [groups_for(max_lanes as u32, 64), 1, 1],
        };
        self.dispatch_typed_extra(
            input,
            axis,
            if f64_scan { None } else { Some(input) },
            input.dtype,
            p,
            true,
        )
    }
}

impl VulkanBackend {
    /// Shape-only one-hot admission. Payload and indices remain resident.
    pub fn validate_typed_one_hot(
        &self,
        indices_shape: &[usize],
        indices_dtype: TypedDType,
        values_shape: &[usize],
        values_dtype: TypedDType,
        depth: usize,
        axis: usize,
    ) -> Result<Vec<usize>> {
        if !matches!(
            indices_dtype,
            TypedDType::I32 | TypedDType::I64 | TypedDType::U8
        ) || values_shape != [2]
        {
            return Err(Error::Unsupported(
                "one-hot requires integer indices and [off,on] values".into(),
            ));
        }
        self.validate_typed_shape_dtype(indices_shape, indices_dtype)?;
        self.validate_typed_shape_dtype(values_shape, values_dtype)?;
        let shape = aixr_core::ops::one_hot_shape(indices_shape, depth, axis)
            .map_err(|e| Error::InvalidShape(e.to_string()))?;
        self.validate_conditional_output(&shape, values_dtype)?;
        memory::f32_buffer_bytes(7, self.info().max_storage_buffer_range)?;
        Ok(shape)
    }

    /// Device categorical encoding, all-out-of-range indices become off
    /// values. The payload is selected bitwise, never cast or multiplied.
    pub fn typed_one_hot(
        &self,
        indices: &GpuTypedTensor,
        values: &GpuTypedTensor,
        depth: usize,
        axis: usize,
    ) -> Result<GpuTypedTensor> {
        self.typed_check(indices)?;
        self.typed_check(values)?;
        let shape = self.validate_typed_one_hot(
            indices.shape(),
            indices.dtype,
            values.shape(),
            values.dtype,
            depth,
            axis,
        )?;
        let (elements, stride) = strides(&shape)?;
        let plan = WordPlan {
            kernel: Kernel::TypedConditional,
            params: vec![
                elements as u32,
                5,
                indices.dtype as u32,
                values.dtype as u32,
                shape.len() as u32,
                depth as u32,
                stride[axis],
            ],
            shape,
            elements,
            groups: [groups_for(elements as u32, 64), 1, 1],
        };
        self.dispatch_typed_extra(indices, values, Some(indices), values.dtype, plan, false)
    }
}

impl VulkanBackend {
    pub fn validate_typed_integer_range(
        &self,
        shape: &[usize],
        dtype: TypedDType,
        len: usize,
    ) -> Result<Vec<usize>> {
        if !shape.is_empty() || !matches!(dtype, TypedDType::I32 | TypedDType::I64) {
            return Err(Error::InvalidShape(
                "native range requires scalar I32/I64 inputs".into(),
            ));
        }
        self.validate_typed_shape_dtype(shape, dtype)?;
        self.validate_conditional_output(&[len], dtype)?;
        if len == 0 {
            self.validate_conditional_output(&[], TypedDType::I32)?;
        }
        Ok(vec![len])
    }
    /// Native exact integer generation and device-side specialized-length
    /// guard. Empty ranges use a one-word scratch validation dispatch.
    pub fn typed_integer_range(
        &self,
        start: &GpuTypedTensor,
        limit: &GpuTypedTensor,
        step: &GpuTypedTensor,
        len: usize,
    ) -> Result<GpuTypedTensor> {
        self.typed_check(start)?;
        self.typed_check(limit)?;
        self.typed_check(step)?;
        let dtype = start.dtype;
        if limit.dtype != dtype
            || step.dtype != dtype
            || !limit.shape().is_empty()
            || !step.shape().is_empty()
        {
            return Err(Error::InvalidShape(
                "range requires matching scalar inputs".into(),
            ));
        }
        let shape = self.validate_typed_integer_range(start.shape(), dtype, len)?;
        let elements = len.max(1);
        let p = WordPlan {
            kernel: Kernel::TypedConditional,
            shape: if len == 0 { vec![] } else { shape.clone() },
            elements,
            params: vec![elements as u32, 6, 0, dtype as u32, 1, len as u32],
            groups: [groups_for(elements as u32, 64), 1, 1],
        };
        let out = self.dispatch_typed_extra(
            start,
            limit,
            Some(step),
            if len == 0 { TypedDType::I32 } else { dtype },
            p,
            true,
        )?;
        if len == 0 {
            return Ok(GpuTypedTensor {
                storage: self.empty_or_output(0)?,
                shape,
                dtype,
            });
        }
        Ok(out)
    }
}

impl VulkanBackend {
    /// Float Range uses the ordered-addition reference profile. The guard
    /// bits determine the exact admitted length, and are checked against all
    /// three native scalar bindings before writing any result.
    pub fn validate_typed_float_range(
        &self,
        shape: &[usize],
        dtype: TypedDType,
        len: usize,
        bits: [u64; 3],
    ) -> Result<Vec<usize>> {
        if !shape.is_empty() {
            return Err(Error::InvalidShape(
                "float range requires scalar inputs".into(),
            ));
        }
        let (kernel, actual) = match dtype {
            TypedDType::F32 if bits.iter().all(|&v| u32::try_from(v).is_ok()) => {
                let [a, b, d] = bits.map(|v| f32::from_bits(v as u32));
                (
                    Kernel::TypedConditional,
                    aixr_core::ops::f32_range_len(a, b, d, 65536),
                )
            }
            TypedDType::F64 if self.info().shader_float64 => {
                let [a, b, d] = bits.map(f64::from_bits);
                (
                    Kernel::TypedRangeF64,
                    aixr_core::ops::f64_range_len(a, b, d, 65536),
                )
            }
            _ => {
                return Err(Error::Unsupported(
                    "unsupported native float range profile".into(),
                ))
            }
        };
        if actual.map_err(|e| Error::InvalidShape(e.to_string()))? != len {
            return Err(Error::InvalidShape(
                "float range specialized length mismatch".into(),
            ));
        }
        kernel.check_descriptor_limits(&self.ctx)?;
        self.validate_typed_shape_dtype(shape, dtype)?;
        self.validate_typed_shape_dtype(&[len], dtype)?;
        memory::f32_buffer_bytes(12, self.info().max_storage_buffer_range)?;
        Ok(vec![len])
    }
    pub fn typed_float_range(
        &self,
        start: &GpuTypedTensor,
        limit: &GpuTypedTensor,
        step: &GpuTypedTensor,
        len: usize,
        bits: [u64; 3],
    ) -> Result<GpuTypedTensor> {
        self.typed_check(start)?;
        self.typed_check(limit)?;
        self.typed_check(step)?;
        let dtype = start.dtype;
        if limit.dtype != dtype
            || step.dtype != dtype
            || !limit.shape().is_empty()
            || !step.shape().is_empty()
        {
            return Err(Error::InvalidShape(
                "range requires matching scalar inputs".into(),
            ));
        }
        let shape = self.validate_typed_float_range(start.shape(), dtype, len, bits)?;
        let mut params = vec![len.max(1) as u32, 7, 0, dtype as u32, 1, len as u32];
        for value in bits {
            params.extend([value as u32, (value >> 32) as u32]);
        }
        let p = WordPlan {
            kernel: if dtype == TypedDType::F64 {
                Kernel::TypedRangeF64
            } else {
                Kernel::TypedConditional
            },
            shape: if len == 0 { vec![] } else { shape.clone() },
            elements: len.max(1),
            params,
            groups: [1, 1, 1],
        };
        let out = self.dispatch_typed_extra(
            start,
            limit,
            Some(step),
            if len == 0 { TypedDType::I32 } else { dtype },
            p,
            true,
        )?;
        if len == 0 {
            return Ok(GpuTypedTensor {
                storage: self.empty_or_output(0)?,
                shape,
                dtype,
            });
        }
        Ok(out)
    }
}

impl VulkanBackend {
    // Bounded serial count keeps the device work deterministic and avoids
    // a host tensor download. Larger parallel scans are a separate profile.
    fn selection_count(&self, input: &GpuTypedTensor, len: usize) -> Result<usize> {
        const MAX_SELECTION: usize = 65_536;
        if len > input.len() || len > MAX_SELECTION {
            return Err(Error::Limit {
                name: "native dynamic selection count",
                requested: len as u64,
                maximum: input.len().min(MAX_SELECTION) as u64,
            });
        }
        if len == 0 {
            return Ok(0);
        }
        self.validate_conditional_output(&[], TypedDType::I32)?;
        let p = WordPlan {
            kernel: Kernel::TypedConditional,
            shape: vec![],
            elements: 1,
            params: vec![1, 15, 0, input.dtype as u32, 0, len as u32],
            groups: [1, 1, 1],
        };
        let scalar =
            self.dispatch_typed_extra(input, input, Some(input), TypedDType::I32, p, false)?;
        match self.download_words(&scalar.storage, true)?.as_slice() {
            [v] if (*v as usize) <= len => Ok(*v as usize),
            _ => Err(Error::Internal(
                "native selection cardinality outside input".into(),
            )),
        }
    }
    /// Exact row-major NonZero coordinates from resident values, with IEEE
    /// signed-zero and NaN handling by bits. Only a 4-byte count crosses back.
    pub fn typed_nonzero(
        &self,
        input: &GpuTypedTensor,
        max_output_elements: usize,
    ) -> Result<GpuTypedTensor> {
        self.typed_check(input)?;
        let rank = input.shape().len();
        // Validate required I64 capability before the first dispatch.
        self.validate_conditional_output(&[rank, 0], TypedDType::I64)?;
        let hits = self.selection_count(input, input.len())?;
        let shape = vec![rank, hits];
        let elements = self.validate_conditional_output(&shape, TypedDType::I64)?;
        if elements > max_output_elements {
            return Err(Error::Limit {
                name: "native NonZero output elements",
                requested: elements as u64,
                maximum: max_output_elements as u64,
            });
        }
        if elements == 0 {
            return Ok(GpuTypedTensor {
                storage: self.empty_or_output(0)?,
                shape,
                dtype: TypedDType::I64,
            });
        }
        let mut params = vec![
            1,
            16,
            0,
            input.dtype as u32,
            rank as u32,
            input.len() as u32,
            hits as u32,
        ];
        params.extend(input.shape().iter().map(|&v| v as u32));
        memory::f32_buffer_bytes(params.len(), self.info().max_storage_buffer_range)?;
        let p = WordPlan {
            kernel: Kernel::TypedConditional,
            shape,
            elements,
            params,
            groups: [1, 1, 1],
        };
        self.dispatch_typed_extra(input, input, Some(input), TypedDType::I64, p, false)
    }
    /// Device Compress with a resident rank-one BOOL mask. Omitted axis
    /// selects over flattened input; a supplied axis uses native row-major
    /// slices. Output cardinality is counted on-device before allocation.
    pub fn typed_compress(
        &self,
        input: &GpuTypedTensor,
        mask: &GpuTypedTensor,
        axis: Option<usize>,
        max_output_elements: usize,
    ) -> Result<GpuTypedTensor> {
        self.typed_check(input)?;
        self.typed_check(mask)?;
        if mask.dtype != TypedDType::Bool
            || mask.shape().len() != 1
            || axis.is_some_and(|i| i >= input.shape().len())
        {
            return Err(Error::InvalidShape(
                "native Compress axis or BOOL mask".into(),
            ));
        }
        if input.len() > 65_536 {
            return Err(Error::Limit {
                name: "native Compress input elements",
                requested: input.len() as u64,
                maximum: 65_536,
            });
        }
        let axis_len = axis.map_or(input.len(), |i| input.shape()[i]);
        let mask_len = axis_len.min(mask.len());
        let hits = self.selection_count(mask, mask_len)?;
        let mut shape = axis.map_or_else(|| vec![hits], |_| input.shape().to_vec());
        if let Some(i) = axis {
            shape[i] = hits;
        }
        let elements = self.validate_conditional_output(&shape, input.dtype)?;
        if elements > max_output_elements {
            return Err(Error::Limit {
                name: "native Compress output elements",
                requested: elements as u64,
                maximum: max_output_elements as u64,
            });
        }
        if elements == 0 {
            return Ok(GpuTypedTensor {
                storage: self.empty_or_output(0)?,
                shape,
                dtype: input.dtype,
            });
        }
        let (_, strides) = strides(input.shape())?;
        let inner = axis.map_or(1, |i| strides[i]);
        let outer = elements / (hits * inner as usize);
        let p = WordPlan {
            kernel: Kernel::TypedConditional,
            shape,
            elements,
            params: vec![
                outer as u32,
                17,
                0,
                input.dtype as u32,
                0,
                axis_len as u32,
                mask_len as u32,
                inner,
                hits as u32,
            ],
            groups: [groups_for(outer as u32, 64), 1, 1],
        };
        memory::f32_buffer_bytes(p.params.len(), self.info().max_storage_buffer_range)?;
        self.dispatch_typed_extra(input, mask, Some(input), input.dtype, p, false)
    }
}
