use crate::tape::{TapeKey, Var};
use aixr_core::{ops, DType, Error, Result, Tensor};
use std::sync::Arc;

/// Reduce a broadcasted logical gradient back to an operand's original shape.
///
/// This is the adjoint of trailing-dimension singleton broadcasting. Missing
/// leading axes and expanded singleton axes are summed. A singleton
/// broadcast to a zero-sized axis receives a zero gradient. The output shape
/// is exactly `target_shape`, including rank-zero scalars.
pub fn sum_to_shape(gradient: &Tensor, target_shape: &[usize]) -> Result<Tensor> {
    let source = gradient.shape();
    if target_shape.len() > source.len() {
        return Err(Error::Shape(format!(
            "cannot reduce rank {} gradient to rank {}",
            source.len(),
            target_shape.len()
        )));
    }
    let leading = source.len() - target_shape.len();
    let mut axes: Vec<usize> = (0..leading).collect();
    for (i, &target) in target_shape.iter().enumerate() {
        let axis = leading + i;
        let dim = source[axis];
        if dim == target {
            continue;
        }
        if target != 1 {
            return Err(Error::Shape(format!(
                "gradient dim {dim} at axis {axis} cannot reduce to {target}"
            )));
        }
        axes.push(axis);
    }

    let reduced = if axes.is_empty() {
        gradient.clone()
    } else {
        ops::sum(gradient, &axes, true)?
    };
    if reduced.shape() == target_shape {
        Ok(reduced)
    } else {
        reduced.contiguous()?.reshape(target_shape)
    }
}

pub(crate) fn allocate_slots(len: usize) -> Result<Vec<Option<Tensor>>> {
    let mut slots = Vec::new();
    slots
        .try_reserve_exact(len)
        .map_err(|_| Error::Allocation("gradient slot allocation".into()))?;
    slots.resize_with(len, || None);
    Ok(slots)
}

pub(crate) fn add_contribution(
    slots: &mut [Option<Tensor>],
    index: usize,
    value: Tensor,
) -> Result<()> {
    let slot = slots
        .get_mut(index)
        .ok_or_else(|| Error::Bounds("gradient index out of range".into()))?;
    let updated = match slot.as_ref() {
        Some(prior) => {
            if prior.shape() != value.shape() || prior.dtype() != value.dtype() {
                return Err(Error::Shape(
                    "gradient contributions must have identical shape and dtype".into(),
                ));
            }
            ops::add(prior, &value)?
        }
        None => value,
    };
    *slot = Some(updated);
    Ok(())
}

pub(crate) fn prepare_contribution(
    contribution: Tensor,
    expected_shape: &[usize],
    dtype: DType,
) -> Result<Tensor> {
    if contribution.shape() != expected_shape {
        return Err(Error::Shape(format!(
            "VJP produced shape {:?}, expected {expected_shape:?}",
            contribution.shape()
        )));
    }
    contribution.cast(dtype)
}

/// Gradient results for one or more backward calls on the same tape.
///
/// Gradients are stored in the variable's logical shape and original dtype.
/// Unreachable variables and constants have no stored gradient. A tape may
/// continue to append nodes after this result is created; use a new backward
/// result to query newly created variables.
#[derive(Debug)]
pub struct Gradients {
    pub(crate) tape: Arc<TapeKey>,
    pub(crate) slots: Vec<Option<Tensor>>,
}

impl Gradients {
    /// Get the gradient if the variable was connected to the backward root
    /// and has gradient tracking enabled. Invalid/foreign handles error.
    pub fn get(&self, variable: &Var) -> Result<Option<&Tensor>> {
        if !Arc::ptr_eq(&self.tape, &variable.tape) {
            return Err(Error::InvalidArgument(
                "variable belongs to another tape".into(),
            ));
        }
        self.slots
            .get(variable.index)
            .map(Option::as_ref)
            .ok_or_else(|| Error::Bounds("variable did not exist at backward time".into()))
    }

    /// Add all stored gradients from another backward call on this tape.
    /// Missing slots contribute nothing. The update is transactional: if
    /// validation or a native addition fails, `self` is unchanged.
    pub fn accumulate(&mut self, other: &Gradients) -> Result<()> {
        if !Arc::ptr_eq(&self.tape, &other.tape) {
            return Err(Error::InvalidArgument(
                "gradient sets belong to different tapes".into(),
            ));
        }
        let len = self.slots.len().max(other.slots.len());
        let mut new_slots = allocate_slots(len)?;
        for (i, value) in self.slots.iter().enumerate() {
            new_slots[i] = value.clone();
        }
        for (i, contribution) in other.slots.iter().enumerate() {
            if let Some(value) = contribution {
                add_contribution(&mut new_slots, i, value.clone())?;
            }
        }
        self.slots = new_slots;
        Ok(())
    }

    /// Clear stored gradients while retaining the validated tape identity and
    /// slot range.
    pub fn clear(&mut self) {
        self.slots.fill(None);
    }

    /// Number of variables with a computed gradient (including intermediates).
    pub fn populated(&self) -> usize {
        self.slots.iter().filter(|slot| slot.is_some()).count()
    }
}
