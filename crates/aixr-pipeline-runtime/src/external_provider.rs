//! Safe graph entry point for an explicitly registered native provider lease.
//! Graph admission precedes any native execution. This bounded dialect
//! deliberately rejects non-dense inputs and unsupported operations.
use crate::{bad, ext, Result};
use aixr_native_provider::{DType, Lease, Op, Tensor, Values};
use aixr_typed_graph as tg;
use std::{
    collections::BTreeMap,
    sync::atomic::{AtomicBool, Ordering},
};
fn from_binary(v: &tg::BinaryLiteral) -> Result<Tensor> {
    if !v.bytes.len().is_multiple_of(4) {
        return Err(bad("external provider byte width"));
    }
    let values = match v.dtype {
        tg::DType::F32 => Values::F32(
            v.bytes
                .as_chunks::<4>()
                .0
                .iter()
                .map(|b| f32::from_le_bytes(*b))
                .collect(),
        ),
        tg::DType::I32 => Values::I32(
            v.bytes
                .as_chunks::<4>()
                .0
                .iter()
                .map(|b| i32::from_le_bytes(*b))
                .collect(),
        ),
        _ => return Err(bad("external provider unsupported dtype")),
    };
    Tensor::new(v.shape.clone(), values).map_err(ext)
}
fn into_binary(t: Tensor) -> tg::BinaryLiteral {
    let shape = t.shape().to_vec();
    let (dtype, bytes) = match t.into_values() {
        Values::F32(v) => (
            tg::DType::F32,
            v.into_iter().flat_map(f32::to_le_bytes).collect(),
        ),
        Values::I32(v) => (
            tg::DType::I32,
            v.into_iter().flat_map(i32::to_le_bytes).collect(),
        ),
    };
    tg::BinaryLiteral {
        shape,
        dtype,
        bytes,
    }
}
#[derive(Debug, Clone)]
struct Step {
    id: String,
    inputs: Vec<String>,
    op: Op,
}
pub struct ExternalPlan {
    lease: Lease,
    feeds: BTreeMap<String, tg::ValueInfo>,
    steps: Vec<Step>,
    outputs: Vec<String>,
}
pub fn compile(lease: Lease, g: &tg::Graph, l: &tg::Limits) -> Result<ExternalPlan> {
    if !lease.is_active() {
        return Err(bad("external provider released"));
    }
    let v = tg::validate(g, l).map_err(ext)?;
    let cap = lease.capabilities();
    let mut feeds = BTreeMap::new();
    for input in &g.inputs {
        if input.constant.is_some() {
            return Err(bad("external graph constants unsupported"));
        }
        feeds.insert(input.id.clone(), v.values()[&input.id].clone());
    }
    for info in v.values().values() {
        let dtype = match info.dtype {
            tg::DType::F32 => 1,
            tg::DType::I32 => 2,
            _ => return Err(bad("external dtype")),
        };
        if cap.dtype_mask & (1 << dtype) == 0
            || info.shape.len() > cap.max_rank as usize
            || info.elements as u64 > cap.max_elements
        {
            return Err(bad("external graph manifest admission"));
        }
    }
    let mut steps = Vec::new();
    for &i in v.order() {
        let n = &g.nodes[i];
        let op = match n.op {
            tg::Op::FloatBinary {
                op: tg::Binary::Add,
            }
            | tg::Op::IntegerBinary {
                op: tg::IntegerBinary::Add,
                overflow: tg::Overflow::Checked,
            } => Op::Add,
            tg::Op::FloatBinary {
                op: tg::Binary::Mul,
            }
            | tg::Op::IntegerBinary {
                op: tg::IntegerBinary::Mul,
                overflow: tg::Overflow::Checked,
            } => Op::Mul,
            tg::Op::FloatUnary {
                op: tg::FloatUnary::Relu,
            } => Op::Relu,
            tg::Op::FloatMatmul => Op::Matmul,
            _ => return Err(bad("external graph unsupported operation")),
        };
        if cap.op_mask & (1 << (op as u32)) == 0 {
            return Err(bad("external graph op capability"));
        }
        let a = &v.values()[&n.inputs[0]];
        if n.inputs.len() == 2 {
            let b = &v.values()[&n.inputs[1]];
            if op == Op::Matmul && (a.shape.len() != 2 || b.shape.len() != 2)
                || op != Op::Matmul && a.shape != b.shape
            {
                return Err(bad("external graph unsupported broadcast/shape"));
            }
        }
        let dtype = |d| match d {
            tg::DType::F32 => DType::F32,
            tg::DType::I32 => DType::I32,
            _ => unreachable!("validated manifest"),
        };
        let other = n.inputs.get(1).map(|id| {
            let b = &v.values()[id];
            (dtype(b.dtype), b.shape.as_slice())
        });
        let shape = lease
            .query_shape(op, dtype(a.dtype), &a.shape, other)
            .map_err(ext)?;
        if shape != v.values()[&n.id].shape {
            return Err(bad("external native query changed output shape"));
        }
        steps.push(Step {
            id: n.id.clone(),
            inputs: n.inputs.clone(),
            op,
        });
    }
    Ok(ExternalPlan {
        lease,
        feeds,
        steps,
        outputs: g.outputs.clone(),
    })
}
impl ExternalPlan {
    pub fn execute(
        &self,
        feeds: &tg::BinaryTensorSet,
        cancel: &AtomicBool,
    ) -> Result<tg::BinaryTensorSet> {
        if !self.lease.is_active() {
            return Err(bad("external provider released"));
        }
        if cancel.load(Ordering::Acquire) {
            return Err(bad("external graph cancelled"));
        }
        if feeds.len() != self.feeds.len() {
            return Err(bad("external graph feed count"));
        }
        let mut values = BTreeMap::new();
        for (id, expect) in &self.feeds {
            let input = feeds.get(id).ok_or_else(|| bad("external input missing"))?;
            if input.shape != expect.shape || input.dtype != expect.dtype {
                return Err(bad("external feed contract"));
            }
            values.insert(id.clone(), from_binary(input)?);
        }
        for n in &self.steps {
            let output = self
                .lease
                .execute(
                    n.op,
                    &values[&n.inputs[0]],
                    n.inputs.get(1).map(|id| &values[id]),
                    cancel,
                )
                .map_err(ext)?;
            values.insert(n.id.clone(), output);
        }
        if !self.lease.is_active() {
            return Err(bad("external provider released"));
        }
        if cancel.load(Ordering::Acquire) {
            return Err(bad("external graph cancelled"));
        }
        Ok(self
            .outputs
            .iter()
            .map(|id| (id.clone(), into_binary(values[id].clone())))
            .collect())
    }
}
