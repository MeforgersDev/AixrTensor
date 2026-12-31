use crate::{checked_area, filled, finite, Csr, Error, Float, Result, Tensor, Values};
/// Explicit axis; Rows reduces axis 0 (one result per column).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Axis {
    All,
    Rows,
    Columns,
}
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Reduction {
    Sum,
    Mean,
    Min,
    Max,
}
fn reduce<T: Float>(a: &Csr, v: &[T], axis: Axis, op: Reduction) -> Result<Tensor> {
    let (lanes, width) = match axis {
        Axis::All => (1, checked_area(a.rows, a.cols)?),
        Axis::Rows => (a.cols, a.rows),
        Axis::Columns => (a.rows, a.cols),
    };
    if width == 0 && lanes > 0 && matches!(op, Reduction::Min | Reduction::Max) {
        return Err(Error::InvalidArgument(
            "empty sparse extreme has no identity".into(),
        ));
    }
    let mut out = filled(lanes, T::ZERO)?;
    let mut counts = filled(lanes, 0usize)?;
    for r in 0..a.rows {
        for i in a.row_ptr[r]..a.row_ptr[r + 1] {
            let lane = match axis {
                Axis::All => 0,
                Axis::Rows => a.col_indices[i],
                Axis::Columns => r,
            };
            let x = v[i];
            let dst = &mut out[lane];
            match op {
                Reduction::Sum | Reduction::Mean => *dst = finite(*dst + x)?,
                Reduction::Min => {
                    if counts[lane] == 0 || x < *dst {
                        *dst = x;
                    }
                }
                Reduction::Max => {
                    if counts[lane] == 0 || x > *dst {
                        *dst = x;
                    }
                }
            }
            counts[lane] += 1;
        }
    }
    for (x, count) in out.iter_mut().zip(counts) {
        match op {
            Reduction::Mean => {
                *x = if width == 0 {
                    T::NAN
                } else {
                    *x / T::from_usize(width)
                }
            }
            Reduction::Min => {
                if count < width && *x > T::ZERO {
                    *x = T::ZERO;
                }
            }
            Reduction::Max => {
                if count < width && *x < T::ZERO {
                    *x = T::ZERO;
                }
            }
            Reduction::Sum => {}
        }
    }
    if axis == Axis::All {
        T::tensor(out, &[])
    } else {
        T::tensor(out, &[lanes])
    }
}
impl Csr {
    /// Reduces over the full logical matrix including implicit zeros. Empty sum
    /// is zero, empty mean NaN, and an empty min/max lane is an error.
    pub fn reduce(&self, axis: Axis, op: Reduction) -> Result<Tensor> {
        match &self.values {
            Values::F32(v) => reduce(self, v, axis, op),
            Values::F64(v) => reduce(self, v, axis, op),
        }
    }
}
