use crate::error::reserve;
use crate::{CompiledFormula, FormulaError, Result, Type, Value};
use aixr_core::{DType, Layout, Tensor};

enum Column {
    F32(Vec<f32>),
    F64(Vec<f64>),
}
impl Column {
    fn from_tensor(t: &Tensor) -> Result<Self> {
        Ok(match t.dtype() {
            DType::F32 => Self::F32(t.to_vec_f32()?),
            DType::F64 => Self::F64(t.to_vec_f64()?),
        })
    }
    fn empty(ty: Type, n: usize) -> Result<Self> {
        Ok(match ty {
            Type::F32 => Self::F32(reserve(n, "formula F32 output storage")?),
            Type::F64 => Self::F64(reserve(n, "formula F64 output storage")?),
            Type::Bool => {
                return Err(FormulaError::Type {
                    node: None,
                    message: "core Tensor cannot store boolean formula outputs".into(),
                })
            }
        })
    }
    fn get(&self, i: usize) -> Value {
        match self {
            Self::F32(x) => Value::f32(x[i]),
            Self::F64(x) => Value::f64(x[i]),
        }
    }
    fn push(&mut self, value: Value) -> Result<()> {
        match (self, value) {
            (Self::F32(v), Value::F32Bits(x)) => v.push(f32::from_bits(x)),
            (Self::F64(v), Value::F64Bits(x)) => v.push(f64::from_bits(x)),
            _ => {
                return Err(FormulaError::Type {
                    node: None,
                    message: "formula tensor output dtype mismatch".into(),
                })
            }
        }
        Ok(())
    }
    fn into_tensor(self, shape: &[usize]) -> Result<Tensor> {
        Ok(match self {
            Self::F32(x) => Tensor::from_f32(x, shape)?,
            Self::F64(x) => Tensor::from_f64(x, shape)?,
        })
    }
}

impl CompiledFormula {
    /// Native pointwise CPU tensor evaluation. Every input tensor must have
    /// the same exact logical shape and declared floating dtype. Scalars and
    /// empty tensors are supported; noncontiguous tensors read in logical
    /// order. Boolean values can exist in the formula internally, but current
    /// core Tensor storage supports only floating inputs/outputs. Shapes are
    /// not implicitly broadcast.
    pub fn evaluate_tensors(&self, inputs: &[Tensor]) -> Result<Vec<Tensor>> {
        let shape = inputs.first().map_or(&[][..], Tensor::shape);
        self.evaluate_tensors_with_shape(inputs, shape)
    }

    /// Explicit shape form also permits a constant-only formula to be evaluated
    /// across an arbitrary bounded shape.
    pub fn evaluate_tensors_with_shape(
        &self,
        inputs: &[Tensor],
        shape: &[usize],
    ) -> Result<Vec<Tensor>> {
        if inputs.len() != self.inputs.len() {
            return Err(FormulaError::Input {
                index: inputs.len(),
                message: "tensor input count mismatch".into(),
            });
        }
        let n = Layout::checked_numel(shape)?;
        self.work(n, 1)?;
        let mut columns = reserve(inputs.len(), "formula tensor inputs")?;
        for (i, (spec, tensor)) in self.inputs.iter().zip(inputs).enumerate() {
            let expected = match spec.ty {
                Type::F32 => DType::F32,
                Type::F64 => DType::F64,
                Type::Bool => {
                    return Err(FormulaError::Input {
                        index: i,
                        message: "bool Tensor inputs unsupported by native storage".into(),
                    })
                }
            };
            if tensor.dtype() != expected || tensor.shape() != shape {
                return Err(FormulaError::Input {
                    index: i,
                    message: "tensor input dtype/shape mismatch".into(),
                });
            }
            columns.push(Column::from_tensor(tensor)?);
        }
        let mut outputs = reserve(self.outputs.len(), "formula tensor output columns")?;
        for ty in self.output_types() {
            outputs.push(Column::empty(ty, n)?);
        }
        let mut row = reserve(inputs.len(), "formula row inputs")?;
        for i in 0..n {
            row.clear();
            row.extend(columns.iter().map(|c| c.get(i)));
            let values = self.forward_values(&row)?;
            for (column, id) in outputs.iter_mut().zip(&self.outputs) {
                column.push(values[id.0])?;
            }
        }
        outputs
            .into_iter()
            .map(|column| column.into_tensor(shape))
            .collect()
    }
}
