//! General strict native typed graph entry point. Value-dependent metadata is
//! snapshotted at every invocation just as in the CPU plan cache; the actual
//! numerical graph runs only on the explicitly selected Vulkan device.
use super::*;
impl TypedOnnxModel {
    fn compile_vulkan_graph(
        &self,
        external: &tg::TensorSet,
        bounds: &BTreeMap<String, ShapeBounds>,
    ) -> Result<tg::ValidatedGraph> {
        self.validate_bounds(bounds)?;
        if self.dynamic_selection() {
            return Err(invalid(
                "strict Vulkan data-dependent selection requires resident dynamic dispatch",
            ));
        }
        if self.dynamic_nms() {
            return Err(invalid(
                "strict Vulkan data-dependent NMS graph unsupported",
            ));
        }
        let key = self.key_from(
            external
                .iter()
                .map(|(name, v)| (name, (v.shape.as_slice(), v.data.dtype()))),
            |name, len, _| match &external[name].data {
                tg::Data::I64(v) if v.len() == len => Ok(MetaKey::I64(v.clone())),
                tg::Data::I32(v) if v.len() == len => Ok(MetaKey::I32(v.clone())),
                tg::Data::F64(v) if v.len() == len => Ok(MetaKey::F64(
                    v.iter().map(|x| x.value().to_bits()).collect(),
                )),
                tg::Data::F32(v) if v.len() == len => Ok(MetaKey::F32(
                    v.iter().map(|x| (x.value() as f32).to_bits()).collect(),
                )),
                _ => Err(invalid(
                    "strict Vulkan ONNX metadata element count mismatch",
                )),
            },
        )?;
        let (_, validated) = self.compile(&key, bounds)?;
        Ok(validated)
    }
    pub fn run_vulkan_graph(
        &self,
        external: &tg::TensorSet,
        bounds: &BTreeMap<String, ShapeBounds>,
        gpu: &aixr_vulkan::VulkanBackend,
        max_resident_bytes: u64,
    ) -> Result<tg::TypedVulkanReport> {
        let validated = self.compile_vulkan_graph(external, bounds)?;
        tg::execute_vulkan_validated(&validated, external, gpu, max_resident_bytes).map_err(err)
    }
    pub fn run_vulkan_graph_fused(
        &self,
        external: &tg::TensorSet,
        bounds: &BTreeMap<String, ShapeBounds>,
        gpu: &aixr_vulkan::VulkanBackend,
        max_resident_bytes: u64,
        cancel: &tg::CancellationToken,
    ) -> Result<(tg::TypedVulkanReport, tg::FusionReport)> {
        let validated = self.compile_vulkan_graph(external, bounds)?;
        tg::execute_vulkan_fused_validated(&validated, external, gpu, max_resident_bytes, cancel)
            .map_err(err)
    }
}
