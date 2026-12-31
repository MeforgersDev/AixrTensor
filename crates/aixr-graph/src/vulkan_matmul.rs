//! Logical vector promotion and bounded batched matrix remapping.
//! Only integer offsets are computed on the host. Tensor values are copied
//! and multiplied on the device by the resident gather/matmul kernels.
use super::{views, Result, E};
use crate::schema::{FloatType, Limits};
use crate::validate::{broadcast_shape, ValueInfo};

#[derive(Debug, Clone)]
pub(super) struct BatchPlan {
    pub batches: usize,
    pub rows: usize,
    pub inner: usize,
    pub cols: usize,
    pub batch_shape: Vec<usize>,
    pub a_promoted: ValueInfo,
    pub b_promoted: ValueInfo,
    pub a_target: ValueInfo,
    pub b_target: ValueInfo,
}
fn count3(batch: usize, m: usize, n: usize) -> Result<usize> {
    let b =
        u32::try_from(batch).map_err(|_| E::Limit("Vulkan matmul batches exceed u32".into()))?;
    let m = u32::try_from(m).map_err(|_| E::Limit("Vulkan matmul dimension exceeds u32".into()))?;
    let n = u32::try_from(n).map_err(|_| E::Limit("Vulkan matmul dimension exceeds u32".into()))?;
    let matrix = m
        .checked_mul(n)
        .ok_or_else(|| E::Limit("Vulkan matmul matrix extent exceeds u32".into()))?;
    let total = b
        .checked_mul(matrix)
        .ok_or_else(|| E::Limit("Vulkan matmul batch extent exceeds u32".into()))?;
    Ok(total as usize)
}
fn meta(shape: Vec<usize>, elements: usize) -> ValueInfo {
    ValueInfo {
        shape,
        dtype: FloatType::F32,
        elements,
        strides: Vec::new(),
        contiguous: true,
    }
}
impl BatchPlan {
    pub fn new(a: &ValueInfo, b: &ValueInfo, out: &ValueInfo, limits: &Limits) -> Result<Self> {
        if a.shape.is_empty() || b.shape.is_empty() {
            return Err(E::Validation(
                "Vulkan matmul requires rank at least one".into(),
            ));
        }
        let a_vec = a.shape.len() == 1;
        let b_vec = b.shape.len() == 1;
        let mut a_shape = a.shape.clone();
        let mut b_shape = b.shape.clone();
        if a_vec {
            a_shape.insert(0, 1);
        }
        if b_vec {
            b_shape.push(1);
        }
        let ai = a_shape.len() - 2;
        let bi = b_shape.len() - 2;
        let (rows, inner, cols) = (a_shape[ai], a_shape[ai + 1], b_shape[bi + 1]);
        if inner != b_shape[bi] {
            return Err(E::Validation("Vulkan matmul contraction mismatch".into()));
        }
        let batch_shape = broadcast_shape(&a_shape[..ai], &b_shape[..bi])?;
        let batches = super::dims_product(&batch_shape)?;
        // Backend checks matrix extents before multiplication by batch count,
        // even for an empty leading dimension.
        let ac = count3(batches, rows, inner)?;
        let bc = count3(batches, inner, cols)?;
        let oc = count3(batches, rows, cols)?;
        let mut expected = batch_shape.clone();
        if !a_vec {
            expected.push(rows);
        }
        if !b_vec {
            expected.push(cols);
        }
        if out.shape != expected || out.elements != oc {
            return Err(E::Validation(
                "Vulkan matmul validated output mismatch".into(),
            ));
        }
        let mut a_target = batch_shape.clone();
        a_target.extend([rows, inner]);
        let mut b_target = batch_shape.clone();
        b_target.extend([inner, cols]);
        let p = Self {
            batches,
            rows,
            inner,
            cols,
            batch_shape,
            a_promoted: meta(a_shape, a.elements),
            b_promoted: meta(b_shape, b.elements),
            a_target: meta(a_target, ac),
            b_target: meta(b_target, bc),
        };
        // Expanded operands are temporary native buffers and metadata maps.
        // Cap both individually, and account cumulative extra work separately.
        for (src, dst) in p.pairs() {
            if dst.elements != src.elements && dst.elements > limits.max_elements {
                return Err(E::Limit(
                    "Vulkan broadcast matmul temporary exceeds per-tensor limit".into(),
                ));
            }
        }
        Ok(p)
    }
    fn pairs(&self) -> [(&ValueInfo, &ValueInfo); 2] {
        [
            (&self.a_promoted, &self.a_target),
            (&self.b_promoted, &self.b_target),
        ]
    }
    pub fn requires_remap(&self) -> bool {
        self.pairs()
            .into_iter()
            .any(|(src, dst)| src.elements != dst.elements)
    }
    pub fn extra_elements(&self) -> Result<usize> {
        self.pairs()
            .into_iter()
            .filter(|(a, b)| a.elements != b.elements)
            .try_fold(0usize, |total, (_, dst)| {
                // One F32 value and one u32 mapping word per expanded element.
                dst.elements
                    .checked_mul(2)
                    .and_then(|n| total.checked_add(n))
                    .ok_or_else(|| E::Limit("Vulkan matmul remap memory estimate overflow".into()))
            })
    }
    pub fn extra_work(&self) -> Result<u64> {
        self.pairs()
            .into_iter()
            .filter(|(a, b)| a.elements != b.elements)
            .try_fold(0u64, |total, (_, dst)| {
                total
                    .checked_add(views::map_work(dst)?)
                    .ok_or_else(|| E::Limit("Vulkan matmul remap work overflow".into()))
            })
    }
    pub fn maps(&self) -> Result<[Option<Vec<usize>>; 2]> {
        let [a, b] = self.pairs();
        fn map((src, dst): (&ValueInfo, &ValueInfo)) -> Result<Option<Vec<usize>>> {
            // Legal batch broadcasting with unchanged total count only inserts
            // or removes size-one axes, except an empty tensor (no values).
            if src.elements == dst.elements {
                return Ok(None);
            }
            Ok(Some(views::broadcast_indices(src, dst)?))
        }
        Ok([map(a)?, map(b)?])
    }
}
