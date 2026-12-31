//! Byte-arena index plans for leading-axis broadcast matmul and reductions.
use super::{add, bad, binary, ext, mul, read, Result};
use aixr_cpu_executor::{
    reduce_lane_f32, reduce_lane_f64, CancellationToken, ExecutorError, MatmulLayout, Reduction,
    ReductionLayout,
};
use aixr_graph::{
    schema::{FloatType, Node, Operation},
    validate::ValueInfo,
};
use aixr_memory::Buffer;

pub(crate) enum Indexed {
    Matmul(MatmulLayout),
    Reduce(ReductionLayout, Reduction),
}
pub(crate) fn prepare(
    n: &Node,
    a: &ValueInfo,
    b: Option<&ValueInfo>,
    out: &ValueInfo,
) -> Result<Option<Indexed>> {
    let reduce = match n.op {
        Operation::Matmul => {
            let b = b.ok_or_else(|| bad("missing matmul operand"))?;
            let layout = MatmulLayout::new(&a.shape, &b.shape).map_err(ext)?;
            if layout.output() != out.shape || layout.elements() != out.elements {
                return Err(bad("matmul layout disagrees with validated graph"));
            }
            return Ok(Some(Indexed::Matmul(layout)));
        }
        Operation::Sum => Reduction::Sum,
        Operation::Mean => Reduction::Mean,
        Operation::Max => Reduction::Max,
        Operation::Min => Reduction::Min,
        Operation::LogSumExp => Reduction::LogSumExp,
        _ => return Ok(None),
    };
    let axes = n
        .attrs
        .axes
        .as_deref()
        .ok_or_else(|| bad("missing reduction axes"))?;
    let layout = ReductionLayout::new(&a.shape, axes, n.attrs.keepdim.unwrap_or(false), reduce)
        .map_err(ext)?;
    if layout.output() != out.shape || layout.elements() != out.elements {
        return Err(bad("reduction layout disagrees with validated graph"));
    }
    Ok(Some(Indexed::Reduce(layout, reduce)))
}
impl Indexed {
    pub(crate) fn element(
        &self,
        i: usize,
        dt: FloatType,
        a: &Buffer,
        b: Option<&Buffer>,
        cancel: &CancellationToken,
    ) -> Result<f64> {
        match self {
            Indexed::Matmul(layout) => {
                let b = b.ok_or_else(|| bad("missing matmul buffer"))?;
                // Called only for valid output entries. A zero-width output
                // produces no tiles; K=0 returns zero without reading inputs.
                let (a_base, b_base) = layout.row_offsets(i / layout.cols()).map_err(ext)?;
                let cols = layout.cols();
                let col = i % cols;
                let mut sum = 0.;
                for p in 0..layout.contraction() {
                    if p % 128 == 0 {
                        cancel.check().map_err(ext)?;
                    }
                    let x = read(a, dt, add(a_base, p)?)?;
                    let y = read(b, dt, add(b_base, add(mul(p, cols)?, col)?)?)?;
                    sum = binary(Operation::Add, dt, sum, binary(Operation::Mul, dt, x, y)?)?;
                }
                Ok(sum)
            }
            Indexed::Reduce(layout, op) => {
                let read_value =
                    |index| read(a, dt, index).map_err(|e| ExecutorError::Task(e.to_string()));
                match dt {
                    FloatType::F32 => reduce_lane_f32(layout, *op, i, cancel, |index| {
                        read_value(index).map(|x| x as f32)
                    })
                    .map(f64::from)
                    .map_err(ext),
                    FloatType::F64 => {
                        reduce_lane_f64(layout, *op, i, cancel, read_value).map_err(ext)
                    }
                }
            }
        }
    }
}
