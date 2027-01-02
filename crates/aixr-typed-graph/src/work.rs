//! Bounded, data-independent work model for the typed native graph.
//!
//! Units charge logical scalar visits, arithmetic and output materialization;
//! they are not FLOP, CPU instruction, memory-traffic or wall-time counters.
//! The model assumes materialization even for views, counts repeated DAG
//! edges and repeated scatter updates, and never inspects index values.
//! Metadata work is independently bounded by rank, nodes and edges.
use crate::{bad, DType, Op, Result, ValueInfo};

fn unit(n: usize) -> Result<u64> {
    u64::try_from(n).map_err(|_| bad("scalar work conversion overflow"))
}

pub(crate) fn add(a: u64, b: u64) -> Result<u64> {
    a.checked_add(b).ok_or_else(|| bad("scalar work overflow"))
}

fn mul(a: u64, b: u64) -> Result<u64> {
    a.checked_mul(b).ok_or_else(|| bad("scalar work overflow"))
}

fn charge(total: &mut u64, pass_count: u64, elements: usize) -> Result<()> {
    *total = add(*total, mul(pass_count, unit(elements)?)?)?;
    Ok(())
}

/// The model is deliberately conservative for shape-only aliases and
/// comparisons lowered to several native operations. Every node consumes
/// at least one unit, including empty outputs; source/output visits are
/// included even if a particular native implementation can avoid them.
///
/// For matmul, the contraction K is taken from the last dimension of
/// the left operand, including vector promotion; output.elements already
/// includes the complete broadcast batch and vector squeezes. Empty
/// contractions charge output initialization, but no fictitious arithmetic.
///
/// For scatter, source updates are charged per occurrence, not per unique
/// destination. Coordinate planning validates every supplied I64 index,
/// including when the suffix is empty.
pub(crate) fn node_work(op: &Op, args: &[&ValueInfo], out: &ValueInfo) -> Result<u64> {
    use Op::*;
    let a = args[0];
    let mut w = 1;
    for v in args {
        charge(&mut w, 1, v.elements)?;
    }
    charge(&mut w, 1, out.elements)?;

    match op {
        FloatMatmul | IntegerMatmul { .. } => {
            let k = *a
                .shape
                .last()
                .ok_or_else(|| bad("matmul contraction rank missing"))?;
            let products = mul(unit(out.elements)?, unit(k)?)?;
            // One product and one accumulation per output per contraction
            // element, in addition to materialized operands and result.
            w = add(w, mul(2, products)?)?;
        }
        FloatReduce { .. }
        | FloatReduceAxes { .. }
        | IntegerReduce { .. }
        | IntegerReduceAxes { .. }
        | BoolReduce { .. }
        | BoolReduceAxes { .. } => {
            // Every input element can contribute to a reduction lane.
            // A second output pass covers initialization/final mean.
            charge(&mut w, 1, a.elements)?;
            charge(&mut w, 1, out.elements)?;
        }
        Concat { axis } | Stack { axis } => {
            // Empty-output native joins return early. A nonempty concat
            // still iterates over every operand for every outer block,
            // including operands whose own extent on the axis is zero.
            if out.elements != 0 {
                let outer = aixr_core::Layout::checked_numel(&out.shape[..*axis])?;
                w = add(w, mul(unit(outer)?, unit(args.len())?)?)?;
                charge(&mut w, 1, out.elements)?;
            }
        }
        Gather { .. } | IndexSelect { .. } | GatherAxis { .. } | GatherNd { .. } => {
            // Additional index validation pass and selected-element work.
            charge(&mut w, 1, args[1].elements)?;
            charge(&mut w, 2, out.elements)?;
        }
        IntegerScatterAdd { .. }
        | FloatScatterAdd { .. }
        | ScatterSet { .. }
        | IntegerScatterNdAdd { .. }
        | FloatScatterNdAdd { .. }
        | ScatterNdSet { .. } => {
            // Check addresses, copy base, then process every update
            // (including duplicates), even if there is a single target.
            charge(&mut w, 1, args[1].elements)?;
            charge(&mut w, 2, args[2].elements)?;
        }
        FloatBinary { .. } | IntegerBinary { .. } | Logical { .. } => {
            // Logical broadcast reads both operands per output, then
            // evaluates the scalar arithmetic/logical operation.
            charge(&mut w, 3, out.elements)?;
        }
        Compare { op } => {
            // Native float comparison may produce two masks, convert to
            // boolean and combine. No hidden conversion of index values.
            let passes = if a.dtype.is_float() {
                match op {
                    crate::Compare::Le | crate::Compare::Ge => 9,
                    crate::Compare::Ne => 5,
                    _ => 4,
                }
            } else if a.dtype == DType::Bool && *op == crate::Compare::Eq {
                4
            } else {
                3
            };
            charge(&mut w, passes, out.elements)?;
        }
        Select => charge(&mut w, 4, out.elements)?,
        CumulativeSum { .. } | Triangular { .. } => charge(&mut w, 2, out.elements)?,
        IntegerRange { .. } | FloatRange { .. } => charge(&mut w, 2, out.elements)?,
        OneHot { .. } => {
            charge(&mut w, 2, a.elements)?;
            charge(&mut w, 1, out.elements)?;
        }
        QuantizeLinearU8 { .. } | DequantizeLinearU8 { .. } => {
            charge(&mut w, 8, out.elements)?;
            charge(&mut w, 2, args[1].elements)?;
        }
        FloatPowI { .. } => charge(&mut w, 24, out.elements)?,
        FloatUnaryChain { steps } => {
            for step in steps {
                let passes = match step {
                    crate::FloatUnaryStep::PowI { .. } => 24,
                    _ => 1,
                };
                charge(&mut w, passes, out.elements)?;
            }
        }
        FloatUnary { .. } | FloatAssertFinite | IntegerUnary { .. } | Not | Cast { .. } => {
            charge(&mut w, 1, out.elements)?;
        }
        Slice { .. } | Reshape { .. } | Permute { .. } | Broadcast { .. } => {
            // Base source/output charge already reserves a possible copy
            // and logical expansion; no special zero-work metadata path.
        }
    }
    Ok(w)
}
pub(crate) fn io_work(elements: usize) -> Result<u64> {
    unit(elements)
}
