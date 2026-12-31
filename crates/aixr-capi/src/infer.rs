//! Only metadata inference to enforce the ABI quota before native math.
use crate::error::{Failure, Result, BOUNDS_ERROR, INVALID_ARGUMENT, OVERFLOW, SHAPE_ERROR};
use aixr_core::Layout;

pub fn broadcast(a: &[usize], b: &[usize]) -> Result<Vec<usize>> {
    let rank = a.len().max(b.len());
    let mut out = vec![1; rank];
    for i in 0..rank {
        let da = a.len().checked_sub(i + 1).map_or(1, |j| a[j]);
        let db = b.len().checked_sub(i + 1).map_or(1, |j| b[j]);
        out[rank - 1 - i] = if da == db {
            da
        } else if da == 1 {
            db
        } else if db == 1 {
            da
        } else {
            return Err(Failure::new(
                SHAPE_ERROR,
                "incompatible broadcast dimensions",
            ));
        };
    }
    Layout::checked_numel(&out)?;
    Ok(out)
}
pub fn matmul(a: &[usize], b: &[usize]) -> Result<(Vec<usize>, u64)> {
    if a.is_empty() || b.is_empty() {
        return Err(Failure::new(SHAPE_ERROR, "matmul requires rank >= 1"));
    }
    let av = a.len() == 1;
    let bv = b.len() == 1;
    let k = a[a.len() - 1];
    let bk = if bv { b[0] } else { b[b.len() - 2] };
    if k != bk {
        return Err(Failure::new(SHAPE_ERROR, "matmul contraction mismatch"));
    }
    let ab = if av { &[][..] } else { &a[..a.len() - 2] };
    let bb = if bv { &[][..] } else { &b[..b.len() - 2] };
    let mut out = broadcast(ab, bb)?;
    if !av {
        out.push(a[a.len() - 2]);
    }
    if !bv {
        out.push(b[b.len() - 1]);
    }
    let count = Layout::checked_numel(&out)?;
    let work = if count == 0 || k == 0 {
        0
    } else {
        let n = u64::try_from(count).map_err(|_| Failure::new(OVERFLOW, "matmul work overflow"))?;
        n.checked_mul(u64::try_from(k).map_err(|_| Failure::new(OVERFLOW, "matmul work overflow"))?)
            .and_then(|v| v.checked_mul(2))
            .ok_or_else(|| Failure::new(OVERFLOW, "matmul work overflow"))?
    };
    Ok((out, work))
}
pub fn reduce(shape: &[usize], axes: &[usize], keep: bool) -> Result<Vec<usize>> {
    let mut removed = vec![false; shape.len()];
    for &a in axes {
        if a >= shape.len() {
            return Err(Failure::new(BOUNDS_ERROR, "reduction axis outside rank"));
        }
        if removed[a] {
            return Err(Failure::new(INVALID_ARGUMENT, "duplicate reduction axis"));
        }
        removed[a] = true;
    }
    Ok(shape
        .iter()
        .enumerate()
        .filter_map(|(i, &d)| {
            if removed[i] {
                keep.then_some(1)
            } else {
                Some(d)
            }
        })
        .collect())
}
