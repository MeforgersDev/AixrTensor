use crate::{add, mul, Error, Limits, Operation, Reduction, Result, Statistics, Submission};
use aixr_core::{ops, Tensor};
fn finite(t: &Tensor) -> Result<()> {
    if t.to_vec_f64()?.iter().any(|x| !x.is_finite()) {
        return Err(Error::NonFinite);
    }
    Ok(())
}
fn fold(inputs: &[&Tensor], reduction: Reduction) -> Result<Tensor> {
    let mut result = inputs[0].contiguous()?;
    for &input in &inputs[1..] {
        result = match reduction {
            Reduction::Sum => ops::add(&result, input)?,
            Reduction::Product => ops::mul(&result, input)?,
            Reduction::Minimum => ops::minimum(&result, input)?,
            Reduction::Maximum => ops::maximum(&result, input)?,
        };
        finite(&result)?;
    }
    Ok(result)
}
pub(crate) fn execute(
    submitted: Vec<Option<Submission>>,
    generation: u64,
    world: usize,
    limits: Limits,
    input_bytes: usize,
    retained: usize,
) -> Result<(Vec<Tensor>, Statistics)> {
    let records: Vec<_> = submitted
        .into_iter()
        .collect::<Option<_>>()
        .ok_or(Error::Mismatch)?;
    let op = records[0].operation;
    if records.iter().any(|r| r.operation != op) {
        return Err(Error::Mismatch);
    }
    let inputs: Vec<_> = records.iter().filter_map(|r| r.input.as_ref()).collect();
    let first = *inputs.first().ok_or(Error::Mismatch)?;
    let element_bytes = first.dtype().size_bytes();
    if inputs
        .iter()
        .any(|t| t.shape() != first.shape() || t.dtype() != first.dtype())
    {
        return Err(Error::Mismatch);
    }
    let n = first.numel();
    let (output_elements, work) = match op {
        Operation::Broadcast { .. } => (mul(n, world)?, mul(n, 3)?),
        Operation::AllReduce(_) => (mul(n, world)?, mul(n, add(mul(world, 3)?, 1)?)?),
        Operation::AllGather { axis } => {
            let axis_size = *first
                .shape()
                .get(axis)
                .ok_or(Error::Invalid("all-gather axis"))?;
            mul(axis_size, world)?;
            (mul(mul(n, world)?, world)?, mul(mul(n, world)?, 3)?)
        }
        Operation::ReduceScatter { axis, .. } => {
            let axis_size = *first
                .shape()
                .get(axis)
                .ok_or(Error::Invalid("reduce-scatter axis"))?;
            if axis_size % world != 0 {
                return Err(Error::Invalid(
                    "reduce-scatter axis not divisible by world size",
                ));
            }
            (n, mul(n, add(mul(world, 3)?, 2)?)?)
        }
    };
    let output_bytes = mul(output_elements, element_bytes)?;
    if output_bytes > limits.max_output_bytes {
        return Err(Error::Limit("aggregate output bytes"));
    }
    if work > limits.max_work {
        return Err(Error::Limit("collective work"));
    }
    for t in &inputs {
        finite(t)?;
    }
    let outputs = match op {
        Operation::Broadcast { .. } => {
            let tensor = first.contiguous()?;
            vec![tensor; world]
        }
        Operation::AllReduce(reduction) => {
            let tensor = fold(&inputs, reduction)?;
            vec![tensor; world]
        }
        Operation::AllGather { axis } => {
            let result = ops::concat(&inputs, axis)?;
            vec![result; world]
        }
        Operation::ReduceScatter { axis, reduction } => {
            let result = fold(&inputs, reduction)?;
            let chunk = result.shape()[axis] / world;
            (0..world)
                .map(|rank| {
                    Ok(result
                        .slice(axis, rank * chunk, (rank + 1) * chunk, 1)?
                        .contiguous()?)
                })
                .collect::<Result<Vec<_>>>()?
        }
    };
    // Finiteness of each represented input and every arithmetic stage
    // is checked above; concat, slicing, copying and sharing are exact.
    let stats = Statistics {
        generation,
        world_size: world,
        input_bytes,
        retained_input_handle_bytes: retained,
        aggregate_output_logical_bytes: output_bytes,
        logical_work: work,
    };
    Ok((outputs, stats))
}
