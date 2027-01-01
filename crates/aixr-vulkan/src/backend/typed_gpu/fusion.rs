//! Device execution of a bounded, checked pointwise SSA region.
use super::*;
/// Registers 0..3 identify external inputs; result of instruction i is
/// register 3+i. The final instruction is the output.
#[derive(Debug, Clone, Copy)]
pub enum F32FusionOp {
    Binary { op: BinaryOp, lhs: u8, rhs: u8 },
    Unary { op: UnaryOp, input: u8 },
}
impl VulkanBackend {
    pub fn validate_f32_fusion(
        &self,
        inputs: &[&[usize]],
        ops: &[F32FusionOp],
    ) -> Result<Vec<usize>> {
        if inputs.is_empty() || inputs.len() > 3 || ops.is_empty() || ops.len() > 16 {
            return Err(Error::InvalidShape(
                "f32 fusion input/instruction limit".into(),
            ));
        }
        let mut shape = inputs[0].to_vec();
        for s in inputs {
            self.validate_typed_shape_dtype(s, TypedDType::F32)?;
            shape = broadcast_shape(&shape, s)?;
        }
        self.validate_typed_shape_dtype(&shape, TypedDType::F32)?;
        Kernel::TypedFusedF32.check_descriptor_limits(&self.ctx)?;
        for (i, op) in ops.iter().enumerate() {
            let good = |r: u8| (r as usize) < inputs.len() || ((3..3 + i).contains(&(r as usize)));
            match *op {
                F32FusionOp::Unary { input, .. } if good(input) => {}
                F32FusionOp::Binary { op, lhs, rhs }
                    if good(lhs)
                        && good(rhs)
                        && !matches!(op, BinaryOp::Equal | BinaryOp::Greater) => {}
                _ => {
                    return Err(Error::InvalidShape(
                        "f32 fusion invalid SSA operand/op".into(),
                    ))
                }
            }
        }
        memory::f32_buffer_bytes(
            4 + 4 * shape.len() + 3 * ops.len(),
            self.info().max_storage_buffer_range,
        )?;
        Ok(shape)
    }
    pub fn typed_f32_fused(
        &self,
        inputs: &[&GpuTypedTensor],
        ops: &[F32FusionOp],
    ) -> Result<GpuTypedTensor> {
        for t in inputs {
            self.typed_check(t)?;
            if t.dtype() != TypedDType::F32 {
                return Err(Error::Unsupported("f32 fusion requires F32 inputs".into()));
            }
        }
        let shapes = inputs.iter().map(|t| t.shape()).collect::<Vec<_>>();
        let shape = self.validate_f32_fusion(&shapes, ops)?;
        let (elements, _) = strides(&shape)?;
        let mut p = vec![
            elements as u32,
            shape.len() as u32,
            ops.len() as u32,
            inputs.len() as u32,
        ];
        let mut maps = Vec::with_capacity(3);
        for s in shapes {
            maps.push(aligned_strides(s, &shape)?);
        }
        while maps.len() < 3 {
            maps.push(vec![0; shape.len()]);
        }
        for axis in (0..shape.len()).rev() {
            p.extend([
                shape[axis] as u32,
                maps[0][axis],
                maps[1][axis],
                maps[2][axis],
            ]);
        }
        for op in ops {
            match *op {
                F32FusionOp::Binary { op, lhs, rhs } => {
                    p.extend([op as u32, lhs as u32, rhs as u32])
                }
                F32FusionOp::Unary { op, input } => p.extend([16 + op as u32, input as u32, 0]),
            }
        }
        let plan = WordPlan {
            kernel: Kernel::TypedFusedF32,
            shape,
            elements,
            params: p,
            groups: [groups_for(elements as u32, 64), 1, 1],
        };
        let a = inputs[0];
        let b = inputs.get(1).copied().unwrap_or(a);
        let c = inputs.get(2).copied().unwrap_or(a);
        self.dispatch_typed_extra(a, b, Some(c), TypedDType::F32, plan, false)
    }
}
