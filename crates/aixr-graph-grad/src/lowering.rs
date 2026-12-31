use super::*;
use aixr_graph::schema::Node;

pub(crate) fn admit(node: &Node, _validated: &ValidatedGraph) -> Result<()> {
    use Operation::*;
    let reason = match node.op {
        Add | Sub | Mul | Div | Maximum | Minimum | Matmul | Neg | Abs | Exp | Log | Sqrt
        | Relu | Sigmoid | Silu | Tanh | Clamp | LayerNorm | RmsNorm | Sum | Mean | Max | Min
        | Softmax | LogSoftmax | LogSumExp | Concat | Stack | IndexSelect | Gather | ScatterAdd
        | Reshape | Permute | Transpose | BroadcastTo | Slice | Contiguous | Cast | Conv2d
        | MaxPool2d | AvgPool2d | Attention => None,
        _ => Some("no exact direct Tape lowering implemented"),
    };
    if let Some(reason) = reason {
        return Err(Error::Unsupported {
            node: node.id.clone(),
            operation: node.op.name(),
            reason,
        });
    }
    Ok(())
}
pub(crate) fn lower(
    t: &mut Tape,
    n: &Node,
    args: &[Var],
    v: &ValidatedGraph,
    limits: &Limits,
) -> Result<Var> {
    use Operation::*;
    let a = &args[0];
    let attr = &n.attrs;
    // Attributes here are prevalidated by aixr-graph and the owned static
    // graph cannot mutate. Every match maps exactly to a native Tape op.
    if matches!(n.op, Conv2d | MaxPool2d | AvgPool2d | Attention) {
        return advanced::lower(t, n, args, v, limits);
    }
    let v = match n.op {
        Add => t.add(a, &args[1]),
        Sub => t.sub(a, &args[1]),
        Mul => t.mul(a, &args[1]),
        Div => t.div(a, &args[1]),
        Maximum => t.maximum(a, &args[1]),
        Minimum => t.minimum(a, &args[1]),
        Matmul => t.matmul(a, &args[1]),
        Neg => t.neg(a),
        Abs => t.abs(a),
        Exp => t.exp(a),
        Log => t.log(a),
        Sqrt => t.sqrt(a),
        Relu => t.relu(a),
        Sigmoid => t.sigmoid(a),
        Silu => t.silu(a),
        Tanh => t.tanh(a),
        Clamp => t.clamp(
            a,
            attr.lo.expect("validated lower bound").value(),
            attr.hi.expect("validated upper bound").value(),
        ),
        LayerNorm => t.layer_norm(
            a,
            attr.trailing_axes.expect("validated trailing axes"),
            attr.epsilon.expect("validated epsilon"),
            args.get(1),
            args.get(2),
        ),
        RmsNorm => t.rms_norm(
            a,
            attr.trailing_axes.expect("validated trailing axes"),
            attr.epsilon.expect("validated epsilon"),
            args.get(1),
        ),
        Sum | Mean | Max | Min | LogSumExp => {
            let axes = attr.axes.as_deref().expect("validated axes");
            let keep = attr.keepdim.unwrap_or(false);
            match n.op {
                Sum => t.sum(a, axes, keep),
                Mean => t.mean(a, axes, keep),
                Max => t.max(a, axes, keep),
                Min => t.min(a, axes, keep),
                LogSumExp => t.logsumexp(a, axes, keep),
                _ => unreachable!(),
            }
        }
        Softmax => t.softmax(a, attr.axis.expect("validated axis")),
        LogSoftmax => t.log_softmax(a, attr.axis.expect("validated axis")),
        Concat => t.concat(args, attr.axis.expect("validated axis")),
        Stack => t.stack(args, attr.axis.expect("validated axis")),
        IndexSelect => t.index_select(
            a,
            attr.axis.expect("validated axis"),
            attr.indices.as_deref().expect("validated indices"),
        ),
        Gather => t.gather(
            a,
            attr.axis.expect("validated axis"),
            attr.indices.as_deref().expect("validated indices"),
            attr.index_shape.as_deref().expect("validated index shape"),
        ),
        ScatterAdd => t.scatter_add(
            a,
            &args[1],
            attr.axis.expect("validated axis"),
            attr.indices.as_deref().expect("validated indices"),
        ),
        Reshape => t.reshape(a, attr.shape.as_deref().expect("validated shape")),
        Permute => t.permute(a, attr.axes.as_deref().expect("validated axes")),
        Transpose => {
            let axes = attr.axes.as_deref().expect("validated axes");
            t.transpose(a, axes[0], axes[1])
        }
        BroadcastTo => t.broadcast_to(a, attr.shape.as_deref().expect("validated shape")),
        Slice => t.slice(
            a,
            attr.axis.expect("validated axis"),
            attr.start.expect("validated start"),
            attr.end.expect("validated end"),
            attr.step.unwrap_or(1),
        ),
        Contiguous => t.contiguous(a),
        Cast => t.cast(a, attr.dtype.expect("validated dtype").core()),
        _ => {
            return Err(Error::Unsupported {
                node: n.id.clone(),
                operation: n.op.name(),
                reason: "not admitted",
            });
        }
    }?;
    Ok(v)
}
