//! Canonical Q4/Q8 blockwise scaled dot products using real retained VNNI
//! packs. Q4 is unpacked once to signed native lane bytes, not F32 weights;
//! report the resulting 2x code expansion plus alignment and sums.
use super::{
    err, mul, product, reserve, ByteDotLhs, CompactDotCapabilities, CompactDotKernel,
    CompactDotLimits, Geometry, VnniDotRhs, LANES, VNNI_GROUP,
};
use crate::{CpuError, Result};
use aixr_quant::{PackedWeights, QuantFormat};

#[derive(Clone, Copy, Debug)]
pub struct BlockDotLimits {
    pub dot: CompactDotLimits,
    pub max_blocks: usize,
    pub max_scratch_bytes: usize,
}
impl Default for BlockDotLimits {
    fn default() -> Self {
        Self {
            dot: Default::default(),
            max_blocks: 4096,
            max_scratch_bytes: 64 << 20,
        }
    }
}
#[derive(Clone, Copy, Debug)]
pub struct BlockDotReport {
    pub kernel: CompactDotKernel,
    pub dimensions: [usize; 3],
    pub weight_format: QuantFormat,
    pub activation_format: QuantFormat,
    pub block_size: usize,
    pub blocks: usize,
    pub logical_products: u64,
    pub native_instructions: u64,
    pub native_lane_products: u64,
    pub original_weight_payload_bytes: usize,
    pub retained_pack_bytes: usize,
    pub scratch_bound_bytes: usize,
    pub output_bytes: usize,
}
pub struct BlockDotOutcome {
    pub values_f64: Vec<f64>,
    pub values_f32: Vec<f32>,
    pub report: BlockDotReport,
}
struct QuantBlock {
    dot: VnniDotRhs,
    scales: Vec<f32>,
}
pub struct BlockDotRhs {
    blocks: Vec<QuantBlock>,
    k: usize,
    n: usize,
    block_size: usize,
    format: QuantFormat,
    original_weight_payload_bytes: usize,
    retained_pack_bytes: usize,
}
fn quant_error(e: aixr_quant::QuantError) -> CpuError {
    CpuError::InvalidConfig(format!("packed block: {e}"))
}
impl BlockDotRhs {
    pub fn pack(weights: &PackedWeights, limits: BlockDotLimits) -> Result<Self> {
        if weights.shape().len() != 2 {
            return Err(CpuError::Shape("block dot requires RHS [N,K]".into()));
        }
        let k = weights.columns();
        let n = weights.rows();
        let block_size = weights.block_size();
        let count = weights.blocks_per_row();
        if count > limits.max_blocks {
            return Err(err("native block count exceeds cap"));
        }
        let mut retained = mul(count, std::mem::size_of::<QuantBlock>())?;
        for block in 0..count {
            let bk = block_size.min(k - block * block_size);
            let g = Geometry::new(bk, n, VNNI_GROUP)?;
            retained = retained
                .checked_add(g.packed)
                .and_then(|v| v.checked_add(n.checked_mul(12)?))
                .ok_or(CpuError::Overflow)?;
        }
        if retained > limits.dot.max_pack_bytes {
            return Err(err("native block retained bytes exceed cap"));
        }
        let mut blocks = Vec::new();
        blocks
            .try_reserve_exact(count)
            .map_err(|_| CpuError::Allocation { elements: count })?;
        for block in 0..count {
            let bk = block_size.min(k - block * block_size);
            i64::try_from(bk)
                .ok()
                .and_then(|k| k.checked_mul(32640))
                .ok_or(CpuError::Overflow)?;
            let g = Geometry::new(bk, n, VNNI_GROUP)?;
            let mut bytes = reserve(g.packed, 0i8)?;
            let mut sums = reserve(n, 0i64)?;
            let mut scales = reserve(n, 0f32)?;
            for c in 0..n {
                let row = weights.block(c, block).map_err(quant_error)?;
                scales[c] = row.scale();
                for p in 0..bk {
                    let code = row.code(p).map_err(quant_error)?;
                    bytes[g.position(p, c)] = code;
                    sums[c] += i64::from(code);
                }
            }
            blocks.push(QuantBlock {
                dot: VnniDotRhs {
                    g,
                    bytes,
                    column_sums: sums,
                },
                scales,
            });
        }
        // Count actual allocated capacity (not just logical lengths) for
        // all native packs and retained metadata.
        let actual = blocks.iter().try_fold(
            mul(blocks.capacity(), std::mem::size_of::<QuantBlock>())?,
            |total, b| {
                total
                    .checked_add(b.dot.bytes.capacity())
                    .and_then(|v| v.checked_add(b.dot.column_sums.capacity().checked_mul(8)?))
                    .and_then(|v| v.checked_add(b.scales.capacity().checked_mul(4)?))
                    .ok_or(CpuError::Overflow)
            },
        )?;
        if actual > limits.dot.max_pack_bytes {
            return Err(err("actual native block pack capacity exceeds cap"));
        }
        let original = weights
            .packed_bytes()
            .len()
            .checked_add(mul(weights.scales().len(), 4)?)
            .ok_or(CpuError::Overflow)?;
        Ok(Self {
            blocks,
            k,
            n,
            block_size,
            format: weights.format(),
            original_weight_payload_bytes: original,
            retained_pack_bytes: actual,
        })
    }
    /// The activation pack must use the same actual block boundaries, but
    /// can choose Q4 or Q8 independently. For every block, integer dot is
    /// computed exactly then scaled in F64, summed in declared block order.
    pub fn multiply(
        &self,
        activation: &PackedWeights,
        limits: BlockDotLimits,
        kernel: CompactDotKernel,
    ) -> Result<BlockDotOutcome> {
        if kernel != CompactDotKernel::Avx512Vnni && kernel != CompactDotKernel::ScalarReference {
            return Err(err("incompatible block dot kernel"));
        }
        if !CompactDotCapabilities::detect().supports(kernel) {
            return Err(CpuError::UnsupportedKernel(format!(
                "{kernel:?} unavailable"
            )));
        }
        let m = activation.rows();
        if activation.shape().len() != 2
            || activation.columns() != self.k
            || activation.block_size() != self.block_size
            || activation.blocks_per_row() != self.blocks.len()
        {
            return Err(CpuError::Shape(
                "block dot activation boundaries mismatch".into(),
            ));
        }
        let output = mul(m, self.n)?;
        let output_bytes = mul(output, 12)?;
        let logical = product(m, self.k, self.n)?;
        let mut instructions = 0u64;
        if kernel == CompactDotKernel::Avx512Vnni {
            for block in &self.blocks {
                instructions = instructions
                    .checked_add(product(m, block.dot.g.tiles, block.dot.g.groups)?)
                    .ok_or(CpuError::Overflow)?;
            }
        }
        let native_products = instructions
            .checked_mul((LANES * VNNI_GROUP) as u64)
            .ok_or(CpuError::Overflow)?;
        let lhs_elements = if output == 0 {
            0
        } else {
            mul(m, self.block_size.min(self.k))?
        };
        let scratch_bound = if self.k == 0 || output == 0 {
            0
        } else {
            lhs_elements
                .checked_add(mul(output, 8)?)
                .ok_or(CpuError::Overflow)?
        };
        if self.blocks.len() > limits.max_blocks
            || self.retained_pack_bytes > limits.dot.max_pack_bytes
            || output_bytes > limits.dot.max_output_bytes
            || scratch_bound > limits.max_scratch_bytes
            || logical > limits.dot.max_logical_products
            || native_products > limits.dot.max_native_lane_products
        {
            return Err(err("native block dot combined admission limit"));
        }
        let mut values_f64 = reserve(output, 0f64)?;
        let mut values_f32 = reserve(output, 0f32)?;
        let mut lhs = reserve(lhs_elements, 0i8)?;
        let actual_output = mul(values_f64.capacity(), 8)?
            .checked_add(mul(values_f32.capacity(), 4)?)
            .ok_or(CpuError::Overflow)?;
        if actual_output > limits.dot.max_output_bytes || lhs.capacity() > limits.max_scratch_bytes
        {
            return Err(err("native block actual output/scratch capacity exceeded"));
        }
        let mut actual_scratch = lhs.capacity();
        if output != 0 {
            for (index, block) in self.blocks.iter().enumerate() {
                let bk = block.dot.g.k;
                let count = mul(m, bk)?;
                for row in 0..m {
                    let view = activation.block(row, index).map_err(quant_error)?;
                    for p in 0..bk {
                        lhs[row * bk + p] = view.code(p).map_err(quant_error)?;
                    }
                }
                let part =
                    block
                        .dot
                        .multiply(ByteDotLhs::Signed(&lhs[..count]), m, limits.dot, kernel)?;
                actual_scratch = actual_scratch.max(
                    lhs.capacity()
                        .checked_add(mul(part.values.capacity(), 8)?)
                        .ok_or(CpuError::Overflow)?,
                );
                if actual_scratch > limits.max_scratch_bytes {
                    return Err(err("native block actual partial scratch capacity exceeded"));
                }
                for row in 0..m {
                    let sa = f64::from(activation.block(row, index).map_err(quant_error)?.scale());
                    for (col, &scale) in block.scales.iter().enumerate() {
                        let t = row * self.n + col;
                        values_f64[t] += part.values[t] as f64 * sa * f64::from(scale);
                    }
                }
            }
        }
        for (to, &from) in values_f32.iter_mut().zip(&values_f64) {
            *to = from as f32;
            if !to.is_finite() {
                return Err(err("native scaled block result outside F32 finite range"));
            }
        }
        Ok(BlockDotOutcome {
            values_f64,
            values_f32,
            report: BlockDotReport {
                kernel,
                dimensions: [m, self.k, self.n],
                weight_format: self.format,
                activation_format: activation.format(),
                block_size: self.block_size,
                blocks: self.blocks.len(),
                logical_products: logical,
                native_instructions: instructions,
                native_lane_products: native_products,
                original_weight_payload_bytes: self.original_weight_payload_bytes,
                retained_pack_bytes: self.retained_pack_bytes,
                scratch_bound_bytes: actual_scratch.max(scratch_bound),
                output_bytes: actual_output,
            },
        })
    }
}
