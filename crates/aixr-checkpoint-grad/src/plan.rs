use crate::{Activation, Error, Result, Sequential, add, mul, reserve};
use aixr_core::{DType, Tensor};

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum CheckpointPolicy {
    SaveAll,
    /// Number of dense layers per segment (must be positive).
    Every(usize),
}

#[derive(Debug, Clone, Copy)]
pub struct Limits {
    pub max_layers: usize,
    pub max_tensor_elements: usize,
    pub max_parameter_elements: usize,
    /// Limit on tracked activation storage, not total process memory.
    pub max_activation_bytes: usize,
    /// Estimate of dense MACs for forward + backward + optional replay.
    pub max_macs: usize,
}
impl Default for Limits {
    fn default() -> Self {
        Self {
            max_layers: 1024,
            max_tensor_elements: 10_000_000,
            max_parameter_elements: 20_000_000,
            max_activation_bytes: 512 * 1024 * 1024,
            max_macs: 1_000_000_000,
        }
    }
}
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct MemoryPlan {
    pub boundaries: Vec<usize>,
    pub retained_activation_bytes: usize,
    pub peak_activation_bytes: usize,
    pub replayed_layers: usize,
    pub estimated_macs: usize,
}
pub(crate) fn make(
    model: &Sequential,
    input: &Tensor,
    policy: CheckpointPolicy,
    limits: Limits,
) -> Result<MemoryPlan> {
    let layers = model.layers();
    if input.dtype() != DType::F64
        || input.rank() != 2
        || input.is_empty()
        || input.shape()[1] != layers[0].input_width()
    {
        return Err(Error::Invalid(
            "input must be nonempty F64 batch matrix matching input width",
        ));
    }
    if layers.len() > limits.max_layers {
        return Err(Error::Limit("layers"));
    }
    if input.numel() > limits.max_tensor_elements
        || input.storage_len() > limits.max_tensor_elements
    {
        return Err(Error::Limit("input elements or storage"));
    }
    let stride = match policy {
        CheckpointPolicy::SaveAll => None,
        CheckpointPolicy::Every(0) => {
            return Err(Error::Invalid("checkpoint interval must be positive"));
        }
        CheckpointPolicy::Every(k) => Some(k),
    };
    let batch = input.shape()[0];
    let mut sizes = reserve(add(layers.len(), 1)?)?;
    sizes.push(input.storage_bytes());
    let mut additions = reserve(layers.len())?;
    let mut parameter_elements = 0;
    let mut macs = 0;
    for l in layers {
        let out = mul(batch, l.output_width())?;
        for count in [
            out,
            l.weight().numel(),
            l.weight().storage_len(),
            l.bias().numel(),
            l.bias().storage_len(),
        ] {
            if count > limits.max_tensor_elements {
                return Err(Error::Limit("tensor elements or storage"));
            }
        }
        parameter_elements = add(
            parameter_elements,
            add(l.weight().numel(), l.bias().numel())?,
        )?;
        if parameter_elements > limits.max_parameter_elements {
            return Err(Error::Limit("parameter elements"));
        }
        macs = add(macs, mul(mul(batch, l.input_width())?, l.output_width())?)?;
        let bytes = mul(out, DType::F64.size_bytes())?;
        sizes.push(bytes);
        additions.push(mul(
            bytes,
            if l.activation() == Activation::Identity {
                1
            } else {
                2
            },
        )?);
    }
    let estimated_macs = mul(macs, if stride.is_some() { 4 } else { 3 })?;
    if estimated_macs > limits.max_macs {
        return Err(Error::Limit("estimated MACs"));
    }
    let (boundaries, retained, peak, replayed_layers) = if let Some(k) = stride {
        let mut boundaries = reserve(add(layers.len(), 1)?)?;
        boundaries.push(0);
        let mut retained = sizes[0];
        let mut peak_forward = retained;
        let mut carry = 0;
        let mut max_segment = 0;
        let mut segment = 0;
        for (i, &new) in additions.iter().enumerate() {
            peak_forward = peak_forward.max(add(add(retained, carry)?, new)?);
            segment = add(segment, new)?;
            if (i + 1) % k == 0 || i + 1 == layers.len() {
                boundaries.push(i + 1);
                retained = add(retained, sizes[i + 1])?;
                max_segment = max_segment.max(segment);
                segment = 0;
                carry = 0;
            } else {
                carry = sizes[i + 1];
            }
        }
        (
            boundaries,
            retained,
            peak_forward.max(add(retained, max_segment)?),
            layers.len(),
        )
    } else {
        let retained = add(
            sizes[0],
            additions.iter().try_fold(0, |acc, &x| add(acc, x))?,
        )?;
        (Vec::new(), retained, retained, 0)
    };
    if peak > limits.max_activation_bytes {
        return Err(Error::Limit("tracked activation bytes"));
    }
    Ok(MemoryPlan {
        boundaries,
        retained_activation_bytes: retained,
        peak_activation_bytes: peak,
        replayed_layers,
        estimated_macs,
    })
}
