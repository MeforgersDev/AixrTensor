//! Checked dense logical index plans, shared by native Tensor kernels and
//! prepared byte-arena execution. No batch expansion or index tables.
use crate::{CancellationToken, ExecutorError, Result};

fn shape_error(msg: &str) -> ExecutorError {
    aixr_core::Error::Shape(msg.into()).into()
}
fn mul(x: usize, y: usize) -> Result<usize> {
    x.checked_mul(y).ok_or(ExecutorError::Overflow)
}
fn add(x: usize, y: usize) -> Result<usize> {
    x.checked_add(y).ok_or(ExecutorError::Overflow)
}
fn elements(shape: &[usize]) -> Result<usize> {
    if shape.contains(&0) {
        return Ok(0);
    }
    shape.iter().copied().try_fold(1, mul)
}
fn dense_strides(shape: &[usize]) -> Result<Vec<usize>> {
    let mut out = vec![0; shape.len()];
    if shape.contains(&0) {
        return Ok(out);
    }
    let mut stride = 1;
    for (slot, &dim) in out.iter_mut().zip(shape).rev() {
        *slot = stride;
        stride = mul(stride, dim)?;
    }
    Ok(out)
}
fn offset(mut flat: usize, dims: &[usize], strides: &[usize]) -> Result<usize> {
    let mut off = 0;
    for (&dim, &stride) in dims.iter().zip(strides).rev() {
        if dim == 0 {
            return Err(shape_error("coordinate of empty tensor"));
        }
        off = add(off, mul(flat % dim, stride)?)?;
        flat /= dim;
    }
    if flat != 0 {
        return Err(shape_error("coordinate outside tensor"));
    }
    Ok(off)
}

#[derive(Debug, Clone)]
pub struct MatmulLayout {
    output: Vec<usize>,
    batch: Vec<usize>,
    a_strides: Vec<usize>,
    b_strides: Vec<usize>,
    m: usize,
    n: usize,
    k: usize,
    out_len: usize,
    rows: usize,
}
impl MatmulLayout {
    pub fn new(a: &[usize], b: &[usize]) -> Result<Self> {
        if a.is_empty() || b.is_empty() {
            return Err(shape_error("matmul requires rank >= 1"));
        }
        let av = a.len() == 1;
        let bv = b.len() == 1;
        let m = if av { 1 } else { a[a.len() - 2] };
        let k = a[a.len() - 1];
        let bk = if bv { b[0] } else { b[b.len() - 2] };
        let n = if bv { 1 } else { b[b.len() - 1] };
        if k != bk {
            return Err(shape_error("matmul contraction differs"));
        }
        let ab = if av { &[][..] } else { &a[..a.len() - 2] };
        let bb = if bv { &[][..] } else { &b[..b.len() - 2] };
        let rank = ab.len().max(bb.len());
        let mut batch = vec![1; rank];
        for (axis, dim) in batch.iter_mut().enumerate() {
            let x = if axis < rank - ab.len() {
                1
            } else {
                ab[axis - (rank - ab.len())]
            };
            let y = if axis < rank - bb.len() {
                1
            } else {
                bb[axis - (rank - bb.len())]
            };
            *dim = if x == y || y == 1 {
                x
            } else if x == 1 {
                y
            } else {
                return Err(shape_error("incompatible matmul batch dimensions"));
            };
        }
        let mut output = batch.clone();
        if !av {
            output.push(m);
        }
        if !bv {
            output.push(n);
        }
        let out_len = elements(&output)?;
        let (rows, a_strides, b_strides) = if out_len == 0 {
            (0, vec![0; rank], vec![0; rank])
        } else {
            // Contracting zero produces zeros without input offsets.
            let build = |shape: &[usize], prefix: &[usize]| -> Result<Vec<usize>> {
                let native = dense_strides(shape)?;
                let mut aligned = vec![0; rank];
                for (i, &d) in prefix.iter().enumerate() {
                    if d != 1 {
                        aligned[rank - prefix.len() + i] = native[i];
                    }
                }
                Ok(aligned)
            };
            let rows = out_len / n;
            if k == 0 {
                (rows, vec![0; rank], vec![0; rank])
            } else {
                (rows, build(a, ab)?, build(b, bb)?)
            }
        };
        Ok(Self {
            output,
            batch,
            a_strides,
            b_strides,
            m,
            n,
            k,
            out_len,
            rows,
        })
    }
    pub fn output(&self) -> &[usize] {
        &self.output
    }
    pub fn elements(&self) -> usize {
        self.out_len
    }
    pub fn rows(&self) -> usize {
        self.rows
    }
    pub fn cols(&self) -> usize {
        self.n
    }
    pub fn contraction(&self) -> usize {
        self.k
    }
    /// Dense A-row and B-matrix starting offsets for one promoted output row.
    pub fn row_offsets(&self, row: usize) -> Result<(usize, usize)> {
        if row >= self.rows {
            return Err(shape_error("matmul row out of bounds"));
        }
        if self.k == 0 {
            return Ok((0, 0));
        }
        let batch = row / self.m;
        let row = row % self.m;
        let a = add(
            offset(batch, &self.batch, &self.a_strides)?,
            mul(row, self.k)?,
        )?;
        let b = offset(batch, &self.batch, &self.b_strides)?;
        Ok((a, b))
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Reduction {
    Sum,
    Mean,
    Max,
    Min,
    LogSumExp,
}
#[derive(Debug, Clone)]
pub struct ReductionLayout {
    output: Vec<usize>,
    kept_dims: Vec<usize>,
    kept_strides: Vec<usize>,
    reduced_dims: Vec<usize>,
    reduced_strides: Vec<usize>,
    out_len: usize,
    lane_len: usize,
    identity: bool,
}
impl ReductionLayout {
    pub fn new(shape: &[usize], axes: &[usize], keepdim: bool, op: Reduction) -> Result<Self> {
        let mut selected = vec![false; shape.len()];
        for &axis in axes {
            let s = selected
                .get_mut(axis)
                .ok_or_else(|| shape_error("reduction axis out of bounds"))?;
            if *s {
                return Err(shape_error("duplicate reduction axis"));
            }
            *s = true;
        }
        let strides = dense_strides(shape)?;
        let mut output = Vec::new();
        let mut kept_dims = Vec::new();
        let mut kept_strides = Vec::new();
        let mut reduced_dims = Vec::new();
        let mut reduced_strides = Vec::new();
        for (i, &dim) in shape.iter().enumerate() {
            if selected[i] {
                if keepdim {
                    output.push(1);
                }
                reduced_dims.push(dim);
                reduced_strides.push(strides[i]);
            } else {
                output.push(dim);
                kept_dims.push(dim);
                kept_strides.push(strides[i]);
            }
        }
        let out_len = elements(&output)?;
        let lane_len = elements(&reduced_dims)?;
        if out_len != 0 && lane_len == 0 && matches!(op, Reduction::Max | Reduction::Min) {
            return Err(shape_error("max/min over empty reduction lane"));
        }
        Ok(Self {
            output,
            kept_dims,
            kept_strides,
            reduced_dims,
            reduced_strides,
            out_len,
            lane_len,
            identity: axes.is_empty(),
        })
    }
    pub fn output(&self) -> &[usize] {
        &self.output
    }
    pub fn elements(&self) -> usize {
        self.out_len
    }
    pub fn lane_elements(&self) -> usize {
        self.lane_len
    }
    pub fn identity(&self) -> bool {
        self.identity
    }
    pub fn lane_base(&self, flat: usize) -> Result<usize> {
        if flat >= self.out_len {
            return Err(shape_error("reduction output out of bounds"));
        }
        offset(flat, &self.kept_dims, &self.kept_strides)
    }
    /// In sorted input-axis row-major order, independent of user's axes order.
    pub fn source_index(&self, base: usize, within: usize) -> Result<usize> {
        if within >= self.lane_len {
            return Err(shape_error("reduction lane index out of bounds"));
        }
        add(
            base,
            offset(within, &self.reduced_dims, &self.reduced_strides)?,
        )
    }
}

macro_rules! reduce_lane {
    ($name:ident,$t:ty) => {
        /// Native deterministic reduction with cancellable traversal and no lane
        /// allocation. Read callback addresses dense logical elements.
        pub fn $name(
            layout: &ReductionLayout,
            op: Reduction,
            out: usize,
            cancel: &CancellationToken,
            mut read: impl FnMut(usize) -> Result<$t>,
        ) -> Result<$t> {
            cancel.check()?;
            let base = layout.lane_base(out)?;
            if layout.identity() {
                return read(base);
            }
            if layout.lane_elements() == 0 && matches!(op, Reduction::Max | Reduction::Min) {
                return Err(shape_error("max/min over empty reduction lane"));
            }
            let mut acc = match op {
                Reduction::Sum | Reduction::Mean => 0.,
                Reduction::Max | Reduction::LogSumExp => <$t>::NEG_INFINITY,
                Reduction::Min => <$t>::INFINITY,
            };
            for i in 0..layout.lane_elements() {
                if i % 256 == 0 {
                    cancel.check()?;
                }
                let x = read(layout.source_index(base, i)?)?;
                acc = match op {
                    Reduction::Sum | Reduction::Mean => acc + x,
                    Reduction::Max | Reduction::LogSumExp => {
                        if acc.is_nan() || x.is_nan() {
                            <$t>::NAN
                        } else if acc > x || (acc == x && !acc.is_sign_negative()) {
                            acc
                        } else {
                            x
                        }
                    }
                    Reduction::Min => {
                        if acc.is_nan() || x.is_nan() {
                            <$t>::NAN
                        } else if acc < x || (acc == x && acc.is_sign_negative()) {
                            acc
                        } else {
                            x
                        }
                    }
                };
            }
            if op == Reduction::Mean {
                acc = if layout.lane_elements() == 0 {
                    <$t>::NAN
                } else {
                    acc / layout.lane_elements() as $t
                };
            } else if op == Reduction::LogSumExp && acc.is_finite() {
                let mut total = 0.;
                for i in 0..layout.lane_elements() {
                    if i % 256 == 0 {
                        cancel.check()?;
                    }
                    total += (read(layout.source_index(base, i)?)? - acc).exp();
                }
                acc += total.ln();
            }
            Ok(acc)
        }
    };
}
reduce_lane!(reduce_lane_f32, f32);
reduce_lane!(reduce_lane_f64, f64);
