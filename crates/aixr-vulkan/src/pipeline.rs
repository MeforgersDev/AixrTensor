use crate::{context::Context, memory::Allocation, Error, Result};
use ash::vk;
use std::sync::Arc;

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub(crate) enum Kernel {
    Binary,
    Unary,
    Matmul,
    BiasRelu,
    ReduceRows,
    SoftmaxRows,
    NormRows,
    BatchedMatmul,
    Attention,
    CompactAttention,
    RaggedAttention,
    RaggedBackwardStats,
    RaggedBackwardGrad,
    CompactElementwise,
    CompactValidate,
    CompactReduceRows,
    CompactNormRows,

    AttentionBackwardStats,
    AttentionBackwardGrad,
    AttentionPartition,
    AttentionPartitionMerge,
    AttentionPartitionTiled,
    QuantizedMatmul,
    CheckFinite,
    CompactMatmul,
    CompactCast,
    CheckIndices,
    Indexing,
    ScatterAdd,
    Conv2d,
    Conv2dImplicitGemm,
    Pool2d,
    NormRowsAffine,
    TypedWords,
    TypedConditional,
    TypedFusedF32,
    TypedI64,
    TypedF64,
    TypedRangeF64,
    TypedReduce,
    TypedScatter,
    TypedParallelReduce,
    TypedParallelReduce64,
    TypedTiledMatmul64,
    SparseMatmul,
    GgmlPacked,
    AddressReplay,
    IndirectPrepare,
    IndirectApply,
    SplitKPartial,
    SplitKReduce,
    StreamKPartial,
    ArgsortInit,
    ArgsortMerge,
    TopKSelect,
    PackedKvPack,
    PackedKvDecode,
    PackedKvAttention,
    PackedArenaAttention,
    PackedKvMerge,
    PackedOptimizer,
    Resample2d,
    ConvTranspose2d,
}
impl Kernel {
    pub(crate) fn name(self) -> &'static str {
        match self {
            Self::Binary => "Binary",
            Self::Unary => "Unary",
            Self::Matmul => "Matmul",
            Self::BiasRelu => "BiasRelu",
            Self::ReduceRows => "ReduceRows",
            Self::SoftmaxRows => "SoftmaxRows",
            Self::NormRows => "NormRows",
            Self::BatchedMatmul => "BatchedMatmul",
            Self::Attention => "Attention",
            Self::CompactAttention => "CompactAttention",
            Self::RaggedAttention => "RaggedAttention",
            Self::RaggedBackwardStats => "RaggedBackwardStats",
            Self::RaggedBackwardGrad => "RaggedBackwardGrad",
            Self::CompactElementwise => "CompactElementwise",
            Self::CompactValidate => "CompactValidate",
            Self::CompactReduceRows => "CompactReduceRows",
            Self::CompactNormRows => "CompactNormRows",

            Self::AttentionBackwardStats => "AttentionBackwardStats",
            Self::AttentionBackwardGrad => "AttentionBackwardGrad",
            Self::AttentionPartition => "AttentionPartition",
            Self::AttentionPartitionMerge => "AttentionPartitionMerge",
            Self::AttentionPartitionTiled => "AttentionPartitionTiled",
            Self::QuantizedMatmul => "QuantizedMatmul",
            Self::CheckFinite => "CheckFinite",
            Self::CompactMatmul => "CompactMatmul",
            Self::CompactCast => "CompactCast",
            Self::CheckIndices => "CheckIndices",
            Self::Indexing => "Indexing",
            Self::ScatterAdd => "ScatterAdd",
            Self::Conv2d => "Conv2d",
            Self::Conv2dImplicitGemm => "Conv2dImplicitGemm",
            Self::Pool2d => "Pool2d",
            Self::NormRowsAffine => "NormRowsAffine",
            Self::TypedWords => "TypedWords",
            Self::TypedConditional => "TypedConditional",
            Self::TypedFusedF32 => "TypedFusedF32",
            Self::TypedI64 => "TypedI64",
            Self::TypedF64 => "TypedF64",
            Self::TypedRangeF64 => "TypedRangeF64",
            Self::TypedReduce => "TypedReduce",
            Self::TypedScatter => "TypedScatter",
            Self::TypedParallelReduce => "TypedParallelReduce",
            Self::TypedParallelReduce64 => "TypedParallelReduce64",
            Self::TypedTiledMatmul64 => "TypedTiledMatmul64",
            Self::SparseMatmul => "SparseMatmul",
            Self::GgmlPacked => "GgmlPacked",
            Self::AddressReplay => "AddressReplay",
            Self::IndirectPrepare => "IndirectPrepare",
            Self::IndirectApply => "IndirectApply",
            Self::SplitKPartial => "SplitKPartial",
            Self::SplitKReduce => "SplitKReduce",
            Self::StreamKPartial => "StreamKPartial",
            Self::ArgsortInit => "ArgsortInit",
            Self::ArgsortMerge => "ArgsortMerge",
            Self::TopKSelect => "TopKSelect",
            Self::PackedKvPack => "PackedKvPack",
            Self::PackedKvDecode => "PackedKvDecode",
            Self::PackedKvAttention => "PackedKvAttention",
            Self::PackedArenaAttention => "PackedArenaAttention",
            Self::PackedKvMerge => "PackedKvMerge",
            Self::PackedOptimizer => "PackedOptimizer",
            Self::Resample2d => "Resample2d",
            Self::ConvTranspose2d => "ConvTranspose2d",
        }
    }
    pub(crate) fn cache_signature(h: &mut sha2::Sha256) {
        use sha2::Digest;
        for kernel in [
            Self::Binary,
            Self::Unary,
            Self::Matmul,
            Self::BiasRelu,
            Self::ReduceRows,
            Self::SoftmaxRows,
            Self::NormRows,
            Self::BatchedMatmul,
            Self::Attention,
            Self::CompactAttention,
            Self::RaggedAttention,
            Self::RaggedBackwardStats,
            Self::RaggedBackwardGrad,
            Self::CompactElementwise,
            Self::CompactValidate,
            Self::CompactReduceRows,
            Self::CompactNormRows,
            Self::AttentionBackwardStats,
            Self::AttentionBackwardGrad,
            Self::AttentionPartition,
            Self::AttentionPartitionMerge,
            Self::AttentionPartitionTiled,
            Self::QuantizedMatmul,
            Self::CheckFinite,
            Self::CompactMatmul,
            Self::CompactCast,
            Self::CheckIndices,
            Self::Indexing,
            Self::ScatterAdd,
            Self::Conv2d,
            Self::Conv2dImplicitGemm,
            Self::Pool2d,
            Self::NormRowsAffine,
            Self::TypedWords,
            Self::TypedConditional,
            Self::TypedFusedF32,
            Self::TypedI64,
            Self::TypedF64,
            Self::TypedRangeF64,
            Self::TypedReduce,
            Self::TypedScatter,
            Self::TypedParallelReduce,
            Self::TypedParallelReduce64,
            Self::TypedTiledMatmul64,
            Self::SparseMatmul,
            Self::GgmlPacked,
            Self::AddressReplay,
            Self::IndirectPrepare,
            Self::IndirectApply,
            Self::SplitKPartial,
            Self::SplitKReduce,
            Self::StreamKPartial,
            Self::ArgsortInit,
            Self::ArgsortMerge,
            Self::TopKSelect,
            Self::PackedKvPack,
            Self::PackedKvDecode,
            Self::PackedKvAttention,
            Self::PackedArenaAttention,
            Self::PackedKvMerge,
            Self::PackedOptimizer,
            Self::Resample2d,
            Self::ConvTranspose2d,
        ] {
            h.update(kernel.binding_count().to_le_bytes());
            h.update((kernel.code().len() as u64).to_le_bytes());
            h.update(kernel.code());
        }
        h.update(b"address-xor:binding0-storage:push16-compute");
        h.update(include_bytes!("../shaders/spv/address_xor.comp.spv"));
    }
    fn code(self) -> &'static [u8] {
        match self {
            Self::Binary => include_bytes!("../shaders/spv/binary.comp.spv"),
            Self::Unary => include_bytes!("../shaders/spv/unary.comp.spv"),
            Self::Matmul => include_bytes!("../shaders/spv/matmul.comp.spv"),
            Self::BiasRelu => include_bytes!("../shaders/spv/bias_relu.comp.spv"),
            Self::ReduceRows => include_bytes!("../shaders/spv/reduce_rows.comp.spv"),
            Self::SoftmaxRows => include_bytes!("../shaders/spv/softmax_rows.comp.spv"),
            Self::NormRows => include_bytes!("../shaders/spv/norm_rows.comp.spv"),
            Self::BatchedMatmul => include_bytes!("../shaders/spv/batched_matmul.comp.spv"),
            Self::Attention => include_bytes!("../shaders/spv/attention.comp.spv"),
            Self::CompactAttention => include_bytes!("../shaders/spv/compact_attention.comp.spv"),
            Self::RaggedAttention => include_bytes!("../shaders/spv/ragged_attention.comp.spv"),
            Self::RaggedBackwardStats => {
                include_bytes!("../shaders/spv/ragged_backward_stats.comp.spv")
            }
            Self::RaggedBackwardGrad => {
                include_bytes!("../shaders/spv/ragged_backward_grad.comp.spv")
            }
            Self::CompactElementwise => {
                include_bytes!("../shaders/spv/compact_elementwise.comp.spv")
            }
            Self::CompactValidate => include_bytes!("../shaders/spv/compact_validate.comp.spv"),
            Self::CompactReduceRows => {
                include_bytes!("../shaders/spv/compact_reduce_rows.comp.spv")
            }
            Self::CompactNormRows => include_bytes!("../shaders/spv/compact_norm_rows.comp.spv"),

            Self::AttentionBackwardStats => {
                include_bytes!("../shaders/spv/attention_backward_stats.comp.spv")
            }
            Self::AttentionBackwardGrad => {
                include_bytes!("../shaders/spv/attention_backward_grad.comp.spv")
            }
            Self::AttentionPartition => {
                include_bytes!("../shaders/spv/attention_partition.comp.spv")
            }
            Self::AttentionPartitionTiled => {
                include_bytes!("../shaders/spv/attention_partition_tiled.comp.spv")
            }
            Self::AttentionPartitionMerge => {
                include_bytes!("../shaders/spv/attention_partition_merge.comp.spv")
            }
            Self::QuantizedMatmul => include_bytes!("../shaders/spv/quantized_matmul.comp.spv"),
            Self::CheckFinite => include_bytes!("../shaders/spv/check_finite.comp.spv"),
            Self::CompactMatmul => include_bytes!("../shaders/spv/compact_matmul.comp.spv"),
            Self::CompactCast => include_bytes!("../shaders/spv/compact_cast.comp.spv"),
            Self::CheckIndices => include_bytes!("../shaders/spv/check_indices.comp.spv"),
            Self::Indexing => include_bytes!("../shaders/spv/indexing.comp.spv"),
            Self::ScatterAdd => include_bytes!("../shaders/spv/scatter_add.comp.spv"),
            Self::Conv2d => include_bytes!("../shaders/spv/conv2d.comp.spv"),
            Self::Conv2dImplicitGemm => {
                include_bytes!("../shaders/spv/conv2d_implicit_gemm.comp.spv")
            }
            Self::Pool2d => include_bytes!("../shaders/spv/pool2d.comp.spv"),
            Self::NormRowsAffine => include_bytes!("../shaders/spv/norm_rows_affine.comp.spv"),
            Self::TypedWords => include_bytes!("../shaders/spv/typed_words.comp.spv"),
            Self::TypedConditional => include_bytes!("../shaders/spv/typed_conditional.comp.spv"),
            Self::TypedFusedF32 => include_bytes!("../shaders/spv/typed_fused_f32.comp.spv"),
            Self::TypedI64 => include_bytes!("../shaders/spv/typed_i64.comp.spv"),
            Self::TypedF64 => include_bytes!("../shaders/spv/typed_f64.comp.spv"),
            Self::TypedRangeF64 => include_bytes!("../shaders/spv/typed_range_f64.comp.spv"),
            Self::TypedReduce => include_bytes!("../shaders/spv/typed_reduce.comp.spv"),
            Self::TypedScatter => include_bytes!("../shaders/spv/typed_scatter.comp.spv"),
            Self::TypedParallelReduce => {
                include_bytes!("../shaders/spv/typed_parallel_reduce.comp.spv")
            }
            Self::TypedParallelReduce64 => {
                include_bytes!("../shaders/spv/typed_parallel_reduce64.comp.spv")
            }
            Self::TypedTiledMatmul64 => {
                include_bytes!("../shaders/spv/typed_tiled_matmul64.comp.spv")
            }
            Self::SparseMatmul => include_bytes!("../shaders/spv/sparse_matmul.comp.spv"),
            Self::GgmlPacked => include_bytes!("../shaders/spv/ggml_packed.comp.spv"),
            Self::AddressReplay => include_bytes!("../shaders/spv/address_replay.comp.spv"),
            Self::IndirectPrepare => include_bytes!("../shaders/spv/indirect_prepare.comp.spv"),
            Self::IndirectApply => include_bytes!("../shaders/spv/indirect_apply.comp.spv"),
            Self::SplitKPartial => include_bytes!("../shaders/spv/split_k_partial.comp.spv"),
            Self::SplitKReduce => include_bytes!("../shaders/spv/split_k_reduce.comp.spv"),
            Self::StreamKPartial => include_bytes!("../shaders/spv/stream_k_partial.comp.spv"),
            Self::ArgsortInit => include_bytes!("../shaders/spv/argsort_init.comp.spv"),
            Self::ArgsortMerge => include_bytes!("../shaders/spv/argsort_merge.comp.spv"),
            Self::TopKSelect => include_bytes!("../shaders/spv/topk_select.comp.spv"),
            Self::PackedKvPack => include_bytes!("../shaders/spv/packed_kv_pack.comp.spv"),
            Self::PackedKvDecode => include_bytes!("../shaders/spv/packed_kv_decode.comp.spv"),
            Self::PackedKvAttention => {
                include_bytes!("../shaders/spv/packed_kv_attention.comp.spv")
            }
            Self::PackedArenaAttention => {
                include_bytes!("../shaders/spv/packed_arena_attention.comp.spv")
            }
            Self::PackedKvMerge => include_bytes!("../shaders/spv/packed_kv_merge.comp.spv"),
            Self::PackedOptimizer => include_bytes!("../shaders/spv/packed_optimizer.comp.spv"),
            Self::Resample2d => include_bytes!("../shaders/spv/resample2d.comp.spv"),
            Self::ConvTranspose2d => include_bytes!("../shaders/spv/conv_transpose2d.comp.spv"),
        }
    }
    pub(crate) fn binding_count(self) -> u32 {
        match self {
            Self::AttentionBackwardStats | Self::RaggedBackwardStats => 7,
            Self::AttentionBackwardGrad | Self::RaggedBackwardGrad => 8,
            Self::Attention
            | Self::CompactAttention
            | Self::RaggedAttention
            | Self::AttentionPartition
            | Self::AttentionPartitionTiled
            | Self::TypedScatter
            | Self::TypedConditional
            | Self::TypedRangeF64
            | Self::TypedFusedF32
            | Self::SparseMatmul => 6,
            Self::QuantizedMatmul | Self::PackedKvAttention | Self::PackedArenaAttention => 5,
            Self::ScatterAdd | Self::StreamKPartial => 5,
            Self::Conv2d | Self::Conv2dImplicitGemm | Self::ConvTranspose2d => 5,
            Self::NormRowsAffine
            | Self::TypedWords
            | Self::TypedReduce
            | Self::TypedI64
            | Self::TypedF64
            | Self::TypedParallelReduce
            | Self::TypedParallelReduce64
            | Self::TypedTiledMatmul64 => 5,
            _ => 4,
        }
    }
    pub(crate) fn check_descriptor_limits(self, ctx: &Context) -> Result<()> {
        let requested = self.binding_count();
        for (name, maximum) in [
            (
                "maxPerStageDescriptorStorageBuffers",
                ctx.info.max_per_stage_descriptor_storage_buffers,
            ),
            (
                "maxDescriptorSetStorageBuffers",
                ctx.info.max_descriptor_set_storage_buffers,
            ),
        ] {
            if requested > maximum {
                return Err(Error::Limit {
                    name,
                    requested: u64::from(requested),
                    maximum: u64::from(maximum),
                });
            }
        }
        Ok(())
    }
}

fn parse_spirv(bytes: &[u8]) -> Result<Vec<u32>> {
    let (chunks, remainder) = bytes.as_chunks::<4>();
    if !remainder.is_empty() || bytes.len() < 20 {
        return Err(Error::InvalidShader("bad word count".into()));
    }
    let words: Vec<u32> = chunks.iter().copied().map(u32::from_le_bytes).collect();
    if words[0] != 0x0723_0203 {
        return Err(Error::InvalidShader("bad SPIR-V magic".into()));
    }
    if words[1] > 0x0001_0300 {
        return Err(Error::InvalidShader(
            "requires newer than SPIR-V 1.3 (Vulkan 1.1)".into(),
        ));
    }
    Ok(words)
}

/// Persistent native pipeline resources. The context owns no pipelines, so this
/// Arc does not introduce a resource lifetime cycle.
pub(crate) struct Pipeline {
    ctx: Arc<Context>,
    pub(crate) pipeline: vk::Pipeline,
    pub(crate) layout: vk::PipelineLayout,
    set_layout: vk::DescriptorSetLayout,
    binding_count: u32,
}
impl Pipeline {
    pub(crate) fn new(ctx: Arc<Context>, kernel: Kernel) -> Result<Self> {
        ctx.check_health()?;
        kernel.check_descriptor_limits(&ctx)?;
        let binding_count = kernel.binding_count();
        Self::new_generated(ctx, kernel.code(), binding_count)
    }

    /// Create a pipeline from internally generated, verified SPIR-V.
    /// A generated graph fixes the storage-buffer ABI at compile time.
    pub(crate) fn new_generated(
        ctx: Arc<Context>,
        code: &[u8],
        binding_count: u32,
    ) -> Result<Self> {
        ctx.check_health()?;
        for (name, maximum) in [
            (
                "maxPerStageDescriptorStorageBuffers",
                ctx.info.max_per_stage_descriptor_storage_buffers,
            ),
            (
                "maxDescriptorSetStorageBuffers",
                ctx.info.max_descriptor_set_storage_buffers,
            ),
        ] {
            if binding_count == 0 || binding_count > maximum {
                return Err(Error::Limit {
                    name,
                    requested: binding_count.into(),
                    maximum: maximum.into(),
                });
            }
        }
        let words = parse_spirv(code)?;
        let bindings: Vec<_> = (0..binding_count)
            .map(|binding| {
                vk::DescriptorSetLayoutBinding::default()
                    .binding(binding)
                    .descriptor_type(vk::DescriptorType::STORAGE_BUFFER)
                    .descriptor_count(1)
                    .stage_flags(vk::ShaderStageFlags::COMPUTE)
            })
            .collect();
        let set_layout = unsafe {
            ctx.device.create_descriptor_set_layout(
                &vk::DescriptorSetLayoutCreateInfo::default().bindings(&bindings),
                None,
            )
        }
        .map_err(|e| Error::vk("vkCreateDescriptorSetLayout", e))?;
        // Use null handles temporarily in the RAII owner, so errors after the
        // first allocation clean up every successfully created object.
        let mut result = Self {
            ctx,
            pipeline: vk::Pipeline::null(),
            layout: vk::PipelineLayout::null(),
            set_layout,
            binding_count,
        };
        let layouts = [set_layout];
        result.layout = unsafe {
            result.ctx.device.create_pipeline_layout(
                &vk::PipelineLayoutCreateInfo::default().set_layouts(&layouts),
                None,
            )
        }
        .map_err(|e| Error::vk("vkCreatePipelineLayout", e))?;
        let shader = unsafe {
            result
                .ctx
                .device
                .create_shader_module(&vk::ShaderModuleCreateInfo::default().code(&words), None)
        }
        .map_err(|e| Error::vk("vkCreateShaderModule", e))?;
        let module = ShaderModule {
            ctx: &result.ctx,
            shader,
        };
        let entry = c"main";
        let info = [vk::ComputePipelineCreateInfo::default()
            .layout(result.layout)
            .stage(
                vk::PipelineShaderStageCreateInfo::default()
                    .stage(vk::ShaderStageFlags::COMPUTE)
                    .module(module.shader)
                    .name(entry),
            )];
        let cache = result
            .ctx
            .native_cache
            .lock()
            .map_err(|_| Error::Internal("native pipeline cache mutex poisoned".into()))?;
        let native_cache = cache
            .as_ref()
            .map_or(vk::PipelineCache::null(), |c| c.handle);
        let pipelines = unsafe {
            result
                .ctx
                .device
                .create_compute_pipelines(native_cache, &info, None)
        };
        drop(cache);
        match pipelines {
            Ok(pipelines) => {
                let Some(&pipe) = pipelines.first() else {
                    return Err(Error::Internal("empty pipeline creation".into()));
                };
                result.pipeline = pipe;
            }
            Err((partial, e)) => {
                if result.ctx.may_destroy() {
                    for p in partial.into_iter().filter(|p| *p != vk::Pipeline::null()) {
                        unsafe {
                            result.ctx.device.destroy_pipeline(p, None);
                        }
                    }
                }
                return Err(Error::vk("vkCreateComputePipelines", e));
            }
        }
        drop(module);
        Ok(result)
    }

    pub(crate) fn descriptors(&self, allocations: &[&Allocation]) -> Result<Descriptors> {
        self.ctx.check_health()?;
        if allocations.len() != self.binding_count as usize {
            return Err(Error::Internal("kernel descriptor count mismatch".into()));
        }
        let sizes = [vk::DescriptorPoolSize::default()
            .ty(vk::DescriptorType::STORAGE_BUFFER)
            .descriptor_count(self.binding_count)];
        let cached = self
            .ctx
            .transient
            .lock()
            .map_err(|_| Error::Internal("transient pool poisoned".into()))?
            .descriptor(self.binding_count);
        let pool = if let Some(pool) = cached {
            pool
        } else {
            let pool = unsafe {
                self.ctx.device.create_descriptor_pool(
                    &vk::DescriptorPoolCreateInfo::default()
                        .max_sets(1)
                        .pool_sizes(&sizes),
                    None,
                )
            }
            .map_err(|e| Error::vk("vkCreateDescriptorPool", e))?;
            self.ctx
                .transient
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner)
                .new_descriptor();
            pool
        };
        let mut desc = Descriptors {
            ctx: self.ctx.clone(),
            pool,
            set: vk::DescriptorSet::null(),
            binding_count: self.binding_count,
        };
        let layouts = [self.set_layout];
        let sets = unsafe {
            self.ctx.device.allocate_descriptor_sets(
                &vk::DescriptorSetAllocateInfo::default()
                    .descriptor_pool(pool)
                    .set_layouts(&layouts),
            )
        }
        .map_err(|e| Error::vk("vkAllocateDescriptorSets", e))?;
        desc.set = *sets
            .first()
            .ok_or_else(|| Error::Internal("empty descriptor allocation".into()))?;
        let infos: Vec<vk::DescriptorBufferInfo> = allocations
            .iter()
            .map(|alloc| {
                vk::DescriptorBufferInfo::default()
                    .buffer(alloc.buffer)
                    .offset(0)
                    .range(alloc.bytes)
            })
            .collect();
        let writes: Vec<_> = infos
            .iter()
            .enumerate()
            .map(|(binding, info)| {
                vk::WriteDescriptorSet::default()
                    .dst_set(desc.set)
                    .dst_binding(binding as u32)
                    .descriptor_type(vk::DescriptorType::STORAGE_BUFFER)
                    .buffer_info(std::slice::from_ref(info))
            })
            .collect();
        unsafe { self.ctx.device.update_descriptor_sets(&writes, &[]) };
        Ok(desc)
    }
}
struct ShaderModule<'a> {
    ctx: &'a Context,
    shader: vk::ShaderModule,
}
impl Drop for ShaderModule<'_> {
    fn drop(&mut self) {
        if self.ctx.may_destroy() {
            unsafe { self.ctx.device.destroy_shader_module(self.shader, None) }
        }
    }
}
impl Drop for Pipeline {
    fn drop(&mut self) {
        if self.ctx.may_destroy() {
            unsafe {
                if self.pipeline != vk::Pipeline::null() {
                    self.ctx.device.destroy_pipeline(self.pipeline, None);
                }
                if self.layout != vk::PipelineLayout::null() {
                    self.ctx.device.destroy_pipeline_layout(self.layout, None);
                }
                self.ctx
                    .device
                    .destroy_descriptor_set_layout(self.set_layout, None);
            }
        }
    }
}
pub(crate) struct Descriptors {
    ctx: Arc<Context>,
    pool: vk::DescriptorPool,
    pub(crate) set: vk::DescriptorSet,
    binding_count: u32,
}
impl Drop for Descriptors {
    fn drop(&mut self) {
        self.ctx
            .transient
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .return_descriptor(&self.ctx, self.binding_count, self.pool);
    }
}
#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn bundled_modules_have_valid_headers() {
        for kernel in [
            Kernel::Binary,
            Kernel::Unary,
            Kernel::Matmul,
            Kernel::BiasRelu,
            Kernel::ReduceRows,
            Kernel::SoftmaxRows,
            Kernel::NormRows,
            Kernel::BatchedMatmul,
            Kernel::Attention,
            Kernel::CompactAttention,
            Kernel::RaggedAttention,
            Kernel::RaggedBackwardStats,
            Kernel::RaggedBackwardGrad,
            Kernel::CompactElementwise,
            Kernel::CompactValidate,
            Kernel::CompactReduceRows,
            Kernel::CompactNormRows,
            Kernel::AttentionBackwardStats,
            Kernel::AttentionBackwardGrad,
            Kernel::QuantizedMatmul,
            Kernel::CheckFinite,
            Kernel::CompactMatmul,
            Kernel::CompactCast,
            Kernel::CheckIndices,
            Kernel::Indexing,
            Kernel::ScatterAdd,
            Kernel::Conv2d,
            Kernel::Pool2d,
            Kernel::NormRowsAffine,
            Kernel::TypedWords,
            Kernel::TypedI64,
            Kernel::TypedScatter,
            Kernel::TypedReduce,
            Kernel::TypedParallelReduce,
            Kernel::TypedParallelReduce64,
            Kernel::TypedTiledMatmul64,
            Kernel::SparseMatmul,
        ] {
            assert!(parse_spirv(kernel.code()).unwrap().len() > 5);
        }
        assert!(parse_spirv(&[0; 20]).is_err());
        assert!(parse_spirv(&[0; 19]).is_err());
        assert_eq!(Kernel::Attention.binding_count(), 6);
        assert_eq!(Kernel::BatchedMatmul.binding_count(), 4);
    }
}
