//! Compile bounded F32 SSA regions from a validated DAG. A region never
//! consumes an externally observed intermediate. Unsupported operations
//! remain ordinary native dispatches, not CPU fallbacks.
use super::*;
use aixr_vulkan::F32FusionOp;
#[derive(Debug, Default, Clone, Copy, PartialEq, Eq, Serialize)]
pub struct FusionReport {
    pub fused_groups: usize,
    pub fused_nodes: usize,
    pub ordinary_nodes: usize,
}
pub(super) struct Region<'a> {
    pub start: usize,
    pub end: usize,
    pub inputs: Vec<&'a str>,
    pub ops: Vec<F32FusionOp>,
}
fn opcode(op: &Op, lhs: u8, rhs: Option<u8>) -> Option<F32FusionOp> {
    match op {
        Op::FloatBinary { op } => Some(F32FusionOp::Binary {
            op: f32_binary(*op),
            lhs,
            rhs: rhs?,
        }),
        Op::FloatUnary { op } => Some(F32FusionOp::Unary {
            op: f32_unary(*op).ok()?,
            input: lhs,
        }),
        _ => None,
    }
}
pub(super) fn compile<'a>(
    g: &'a ValidatedGraph,
    gpu: &VulkanBackend,
    all_uses: &BTreeMap<&str, usize>,
) -> Result<Vec<Region<'a>>> {
    let order = g.order();
    let mut result = Vec::new();
    let mut start = 0;
    while start < order.len() {
        let first = &g.graph.nodes[order[start]];
        let meta = &g.values[&first.id];
        if meta.dtype != DType::F32
            || !matches!(first.op, Op::FloatBinary { .. } | Op::FloatUnary { .. })
        {
            start += 1;
            continue;
        }
        let mut regs = BTreeMap::<&str, u8>::new();
        let mut inputs = Vec::new();
        let mut ops = Vec::new();
        let mut consumed = BTreeMap::<&str, usize>::new();
        let mut best = None;
        for end in start..order.len().min(start + 16) {
            let node = &g.graph.nodes[order[end]];
            let info = &g.values[&node.id];
            if info.dtype != DType::F32
                || info.shape != meta.shape
                || !matches!(node.op, Op::FloatBinary { .. } | Op::FloatUnary { .. })
            {
                break;
            }
            // Connect each additional node to at least one earlier value.
            if end > start
                && !node
                    .inputs
                    .iter()
                    .any(|id| regs.get(id.as_str()).is_some_and(|r| *r >= 3))
            {
                break;
            }
            let mut args = Vec::new();
            let mut admitted = true;
            for name in &node.inputs {
                let id = name.as_str();
                let r = if let Some(&r) = regs.get(id) {
                    if r >= 3 {
                        *consumed.entry(id).or_default() += 1;
                    }
                    r
                } else {
                    if inputs.len() == 3 {
                        admitted = false;
                        break;
                    }
                    let r = inputs.len() as u8;
                    inputs.push(id);
                    regs.insert(id, r);
                    r
                };
                args.push(r);
            }
            if !admitted {
                break;
            }
            let Some(op) = opcode(&node.op, args[0], args.get(1).copied()) else {
                break;
            };
            regs.insert(node.id.as_str(), 3 + ops.len() as u8);
            ops.push(op);
            if ops.len() < 2 {
                continue;
            }
            // Every intermediate's total use count (including exported graph
            // outputs) must be exactly its in-region consumer count.
            if order[start..end].iter().all(|&i| {
                let id = g.graph.nodes[i].id.as_str();
                all_uses.get(id).copied().unwrap_or(0) == consumed.get(id).copied().unwrap_or(0)
            }) {
                let shapes = inputs
                    .iter()
                    .map(|id| g.values[*id].shape.as_slice())
                    .collect::<Vec<_>>();
                let shape = vk(gpu.validate_f32_fusion(&shapes, &ops))?;
                if shape != meta.shape {
                    return Err(bad("compiled fusion shape disagrees with validated region"));
                }
                best = Some(Region {
                    start,
                    end: end + 1,
                    inputs: inputs.clone(),
                    ops: ops.clone(),
                });
            }
        }
        if let Some(region) = best {
            start = region.end;
            result.push(region);
        } else {
            start += 1;
        }
    }
    Ok(result)
}
