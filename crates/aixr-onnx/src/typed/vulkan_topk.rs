//! Single-node ONNX TopK resident numerical route. Specialization admits
//! native shape/schema metadata only, never CPU tensor execution.
use super::*;
use aixr_vulkan::{TypedDType, TypedHostData, TypedValues, VulkanBackend};
use tg::{DType, Data};

fn gpu_err(e: aixr_vulkan::Error) -> crate::ImportError {
    invalid(format!("native TopK Vulkan: {e}"))
}

impl TypedOnnxModel {
    /// TopK opset semantics with dynamic host K metadata. Both outputs are
    /// computed on the selected device; no CPU computation or fallback.
    /// The separate native device API accepts resident input/output tensors.
    pub fn run_topk_vulkan(
        &self,
        external: &tg::TensorSet,
        bounds: &BTreeMap<String, ShapeBounds>,
        gpu: &VulkanBackend,
        max_scratch_bytes: u64,
    ) -> Result<tg::TensorSet> {
        if self.model.nodes.len() != 1 || self.model.outputs.len() != 2 {
            return Err(invalid("native TopK needs one node and two graph outputs"));
        }
        let mut n = self.model.nodes[0].clone();
        if n.op != "TopK"
            || n.inputs.len() != 2
            || n.outputs.len() != 2
            || n.outputs.iter().any(String::is_empty)
            || self
                .model
                .outputs
                .iter()
                .any(|out| !n.outputs.contains(&out.name))
        {
            return Err(invalid("native TopK requires named paired outputs"));
        }
        self.validate_bounds(bounds)?;
        // The ordinary exposed Graph specialization rejects dynamic K to
        // prevent stale metadata reuse. This single invocation snapshots
        // K just like TypedOnnxSession and never exposes the raw graph.
        let key = self.key_from(
            external
                .iter()
                .map(|(name, value)| (name, (value.shape.as_slice(), value.data.dtype()))),
            |name, len, _| match &external[name].data {
                Data::I64(v) if v.len() == len => Ok(MetaKey::I64(v.clone())),
                _ => Err(invalid("TopK external metadata length/dtype")),
            },
        )?;
        let (_, validated) = self.compile(&key, bounds)?;
        let get = |id: &str| {
            external
                .get(id)
                .or_else(|| self.model.constants.get(id))
                .ok_or_else(|| invalid("native TopK missing input"))
        };
        let x = get(&n.inputs[0])?;
        let k = get(&n.inputs[1])?;
        let Data::I64(ks) = &k.data else {
            return Err(invalid("TopK K must be I64"));
        };
        if k.shape != [1] || ks.len() != 1 {
            return Err(invalid("TopK K shape"));
        }
        let k = usize::try_from(ks[0]).map_err(|_| invalid("TopK K magnitude"))?;
        let axis = Compiler::axis(Compiler::take_int(&mut n, "axis", Some(-1))?, x.shape.len())?;
        let largest = Compiler::flag(&mut n, "largest", true)?;
        let _sorted = Compiler::flag(&mut n, "sorted", true)?;
        if !n.attrs.is_empty() {
            return Err(invalid("unsupported native TopK attributes"));
        }
        let dtype = match x.data.dtype() {
            DType::F32 => TypedDType::F32,
            DType::F64 => TypedDType::F64,
            DType::I64 => TypedDType::I64,
            DType::I32 => TypedDType::I32,
            DType::U8 => TypedDType::U8,
            DType::Bool => return Err(invalid("TopK numeric dtype")),
        };
        let plan = gpu
            .validate_typed_topk(&x.shape, dtype, axis, k, max_scratch_bytes)
            .map_err(gpu_err)?;
        for (i, out) in n.outputs.iter().enumerate() {
            let expected = validated
                .values()
                .get(out)
                .ok_or_else(|| invalid("native TopK output not admitted"))?;
            if expected.shape != plan.output_shape
                || expected.dtype != if i == 0 { x.data.dtype() } else { DType::I64 }
            {
                return Err(invalid("native TopK output spec mismatch"));
            }
        }
        let input = match &x.data {
            Data::F32(v) => gpu.upload_typed(
                TypedHostData::F32Bits(
                    &v.iter()
                        .map(|v| (v.value() as f32).to_bits())
                        .collect::<Vec<_>>(),
                ),
                &x.shape,
            ),
            Data::F64(v) => gpu.upload_typed(
                TypedHostData::F64Bits(&v.iter().map(|v| v.value().to_bits()).collect::<Vec<_>>()),
                &x.shape,
            ),
            Data::I32(v) => gpu.upload_typed(TypedHostData::I32(v), &x.shape),
            Data::I64(v) => gpu.upload_typed(TypedHostData::I64(v), &x.shape),
            Data::U8(v) => gpu.upload_typed(TypedHostData::U8(v), &x.shape),
            Data::Bool(_) => return Err(invalid("TopK numeric dtype")),
        }
        .map_err(gpu_err)?;
        let result = gpu
            .typed_topk(&input, axis, k, largest, max_scratch_bytes)
            .map_err(gpu_err)?;
        let data = match gpu.download_typed(&result.values).map_err(gpu_err)? {
            TypedValues::F32Bits(v) => Data::F32(
                v.into_iter()
                    .map(|b| tg::FloatScalar::from_value(f64::from(f32::from_bits(b))))
                    .collect(),
            ),
            TypedValues::F64Bits(v) => Data::F64(
                v.into_iter()
                    .map(|b| tg::FloatScalar::from_value(f64::from_bits(b)))
                    .collect(),
            ),
            TypedValues::I32(v) => Data::I32(v),
            TypedValues::I64(v) => Data::I64(v),
            TypedValues::U8(v) => Data::U8(v),
            _ => return Err(invalid("unexpected native TopK values dtype")),
        };
        let TypedValues::I64(indices) = gpu.download_typed(&result.indices).map_err(gpu_err)?
        else {
            return Err(invalid("unexpected native TopK index dtype"));
        };
        Ok(tg::TensorSet::from([
            (
                n.outputs[0].clone(),
                tg::Literal {
                    shape: plan.output_shape.clone(),
                    data,
                },
            ),
            (
                n.outputs[1].clone(),
                tg::Literal {
                    shape: plan.output_shape,
                    data: Data::I64(indices),
                },
            ),
        ]))
    }
}
