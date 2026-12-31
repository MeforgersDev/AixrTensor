//! Native vector/batch matrix and multi-axis reduction kernels over the persistent tile executor.
use crate::{
    reduce_lane_f32, reduce_lane_f64, reserved, CancellationToken, CpuPool, ExecutorError,
    MatmulLayout, Reduction, ReductionLayout, Result,
};
use aixr_core::{DType, Tensor};
use std::{
    ops::{Add, Mul},
    sync::Arc,
};
trait Float: Copy + Default + Add<Output = Self> + Mul<Output = Self> + Send + Sync + 'static {
    fn read(t: &Tensor) -> aixr_core::Result<Vec<Self>>;
    fn tensor(v: Vec<Self>, shape: &[usize]) -> aixr_core::Result<Tensor>;
    fn lane(
        layout: &ReductionLayout,
        op: Reduction,
        i: usize,
        cancel: &CancellationToken,
        values: &[Self],
    ) -> Result<Self>;
}
macro_rules! float {
    ($t:ty,$read:ident,$new:ident,$lane:ident) => {
        impl Float for $t {
            fn read(t: &Tensor) -> aixr_core::Result<Vec<Self>> {
                t.$read()
            }
            fn tensor(v: Vec<Self>, shape: &[usize]) -> aixr_core::Result<Tensor> {
                Tensor::$new(v, shape)
            }
            fn lane(
                layout: &ReductionLayout,
                op: Reduction,
                i: usize,
                cancel: &CancellationToken,
                values: &[Self],
            ) -> Result<Self> {
                $lane(layout, op, i, cancel, |j| {
                    values
                        .get(j)
                        .copied()
                        .ok_or_else(|| ExecutorError::Task("reduction input index".into()))
                })
            }
        }
    };
}
float!(f32, to_vec_f32, from_f32, reduce_lane_f32);
float!(f64, to_vec_f64, from_f64, reduce_lane_f64);
fn matrix(t: &Tensor) -> Result<(usize, usize)> {
    let &[m, n] = t.shape() else {
        return Err(aixr_core::Error::Shape("executor kernel requires rank two".into()).into());
    };
    Ok((m, n))
}
fn mul(m: usize, n: usize) -> Result<usize> {
    m.checked_mul(n).ok_or(ExecutorError::Overflow)
}
fn join<T>(parts: Vec<Vec<T>>, len: usize) -> Result<Vec<T>> {
    let mut out = reserved(len)?;
    for p in parts {
        out.extend(p);
    }
    if out.len() != len {
        return Err(ExecutorError::Task("unexpected tile output size".into()));
    }
    Ok(out)
}
/// Native strict F32/F64 matrix multiplication. Deterministic row tiles.
/// Each element is accumulated in ascending K order, never reduced across
/// workers. Mixed inputs promote to F64; logical views are materialized.
/// Cancellation is checked between rows and bounded K blocks.
pub fn matmul(
    pool: &CpuPool,
    a: &Tensor,
    b: &Tensor,
    tile_rows: usize,
    cancel: &CancellationToken,
) -> Result<Tensor> {
    if tile_rows == 0 {
        return Err(ExecutorError::InvalidConfig(
            "tile rows must be positive".into(),
        ));
    }
    cancel.check()?;
    let layout = MatmulLayout::new(a.shape(), b.shape())?;
    match a.dtype().promote(b.dtype()) {
        DType::F32 => gemm::<f32>(pool, a, b, layout, tile_rows, cancel),
        DType::F64 => gemm::<f64>(pool, a, b, layout, tile_rows, cancel),
    }
}
fn gemm<T: Float>(
    pool: &CpuPool,
    a: &Tensor,
    b: &Tensor,
    layout: MatmulLayout,
    tile_rows: usize,
    cancel: &CancellationToken,
) -> Result<Tensor> {
    let len = layout.elements();
    let shape = layout.output().to_vec();
    if len == 0 {
        return Ok(T::tensor(Vec::new(), &shape)?);
    }
    let (rows, k, n) = (layout.rows(), layout.contraction(), layout.cols());
    let av = Arc::new(T::read(a)?);
    let bv = Arc::new(T::read(b)?);
    cancel.check()?;
    let parts = pool.map_tiles(rows, tile_rows, cancel, move |tile, token| {
        let count = mul(tile.end - tile.start, n)?;
        let mut out = reserved(count)?;
        out.resize(count, T::default());
        for (local, r) in tile.range().enumerate() {
            token.check()?;
            let (a_base, b_base) = layout.row_offsets(r)?;
            let row = &mut out[local * n..(local + 1) * n];
            for p in 0..k {
                if p % 32 == 0 {
                    token.check()?;
                }
                let x = av[a_base + p];
                let bv = &bv[b_base + p * n..b_base + (p + 1) * n];
                for (c, &y) in row.iter_mut().zip(bv) {
                    *c = *c + x * y;
                }
            }
        }
        Ok(out)
    })?;
    let out = join(parts, len)?;
    cancel.check()?;
    Ok(T::tensor(out, &shape)?)
}

/// Direct multi-axis native reduction. Noncontiguous inputs materialize in
/// logical order, workers own disjoint output lanes, no cross-worker sums.
pub fn reduce(
    pool: &CpuPool,
    a: &Tensor,
    axes: &[usize],
    keepdim: bool,
    op: Reduction,
    tile_elements: usize,
    cancel: &CancellationToken,
) -> Result<Tensor> {
    if tile_elements == 0 {
        return Err(ExecutorError::InvalidConfig(
            "tile elements must be positive".into(),
        ));
    }
    cancel.check()?;
    let layout = ReductionLayout::new(a.shape(), axes, keepdim, op)?;
    match a.dtype() {
        DType::F32 => reduce_typed::<f32>(pool, a, layout, op, tile_elements, cancel),
        DType::F64 => reduce_typed::<f64>(pool, a, layout, op, tile_elements, cancel),
    }
}
fn reduce_typed<T: Float>(
    pool: &CpuPool,
    a: &Tensor,
    layout: ReductionLayout,
    op: Reduction,
    tile: usize,
    cancel: &CancellationToken,
) -> Result<Tensor> {
    let len = layout.elements();
    let shape = layout.output().to_vec();
    if len == 0 {
        return Ok(T::tensor(Vec::new(), &shape)?);
    }
    let av = Arc::new(T::read(a)?);
    cancel.check()?;
    let parts = pool.map_tiles(len, tile, cancel, move |tile, token| {
        let mut out = reserved(tile.end - tile.start)?;
        for i in tile.range() {
            out.push(T::lane(&layout, op, i, token, &av)?);
        }
        Ok(out)
    })?;
    let out = join(parts, len)?;
    cancel.check()?;
    Ok(T::tensor(out, &shape)?)
}
/// Sum every row in native arithmetic with deterministic column order.
pub fn sum_rows(
    pool: &CpuPool,
    a: &Tensor,
    tile_rows: usize,
    cancel: &CancellationToken,
) -> Result<Tensor> {
    if tile_rows == 0 {
        return Err(ExecutorError::InvalidConfig(
            "tile rows must be positive".into(),
        ));
    }
    cancel.check()?;
    let (m, n) = matrix(a)?;
    match a.dtype() {
        DType::F32 => sum::<f32>(pool, a, m, n, tile_rows, cancel),
        DType::F64 => sum::<f64>(pool, a, m, n, tile_rows, cancel),
    }
}
fn sum<T: Float>(
    pool: &CpuPool,
    a: &Tensor,
    m: usize,
    n: usize,
    tile_rows: usize,
    cancel: &CancellationToken,
) -> Result<Tensor> {
    let av = Arc::new(T::read(a)?);
    cancel.check()?;
    let parts = pool.map_tiles(m, tile_rows, cancel, move |tile, token| {
        let mut out = reserved(tile.end - tile.start)?;
        for r in tile.range() {
            token.check()?;
            let mut sum = T::default();
            for (i, &x) in av[r * n..(r + 1) * n].iter().enumerate() {
                if i % 4096 == 0 {
                    token.check()?;
                }
                sum = sum + x;
            }
            out.push(sum);
        }
        Ok(out)
    })?;
    let out = join(parts, m)?;
    cancel.check()?;
    Ok(T::tensor(out, &[m])?)
}
