//! Native multi-level packed matrix contraction. Same-dtype strided
//! operands stay borrowed: only bounded cache panels are repacked.
//! Arithmetic is strictly ordered in K (separate multiply/add).
use super::{initialized, Float};
use crate::{Error, Result};

/// Read-only rectangular region of a validated physical tensor allocation.
/// Zero strides are valid for broadcast axes.
#[derive(Clone, Copy)]
pub(super) struct MatrixView<'a, T> {
    data: &'a [T],
    offset: usize,
    pub(super) rows: usize,
    pub(super) cols: usize,
    row_stride: usize,
    col_stride: usize,
}
impl<'a, T: Copy> MatrixView<'a, T> {
    pub(super) fn new(
        data: &'a [T],
        offset: usize,
        rows: usize,
        cols: usize,
        rs: usize,
        cs: usize,
    ) -> Result<Self> {
        if rows == 0 || cols == 0 {
            if offset > data.len() {
                return Err(Error::Bounds("empty matrix view offset".into()));
            }
        } else {
            let last = offset
                .checked_add((rows - 1).checked_mul(rs).ok_or(Error::Overflow)?)
                .and_then(|v| v.checked_add((cols - 1).checked_mul(cs)?))
                .ok_or(Error::Overflow)?;
            if last >= data.len() {
                return Err(Error::Bounds("matrix panel view exceeds storage".into()));
            }
        }
        Ok(Self {
            data,
            offset,
            rows,
            cols,
            row_stride: rs,
            col_stride: cs,
        })
    }
    pub(super) fn dense(data: &'a [T], rows: usize, cols: usize) -> Result<Self> {
        if rows.checked_mul(cols) != Some(data.len()) {
            return Err(Error::Shape("dense panel extent".into()));
        }
        Self::new(data, 0, rows, cols, cols, 1)
    }
    #[inline]
    fn at(self, r: usize, c: usize) -> T {
        self.data[self.offset + r * self.row_stride + c * self.col_stride]
    }
    fn pack_row(self, r: usize, c: usize, dst: &mut [T]) {
        if self.col_stride == 1 {
            let start = self.offset + r * self.row_stride + c;
            dst.copy_from_slice(&self.data[start..start + dst.len()]);
        } else {
            for (j, v) in dst.iter_mut().enumerate() {
                *v = self.at(r, c + j);
            }
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Isa {
    Portable,
    Avx2,
    Avx512,
}
fn isa() -> Isa {
    #[cfg(target_arch = "x86_64")]
    if std::is_x86_feature_detected!("avx512f") {
        return Isa::Avx512;
    }
    #[cfg(any(target_arch = "x86_64", target_arch = "x86"))]
    if std::is_x86_feature_detected!("avx2") {
        return Isa::Avx2;
    }
    Isa::Portable
}
#[derive(Clone, Copy)]
struct Geometry {
    mr: usize,
    nr: usize,
    mc: usize,
    nc: usize,
    kc: usize,
}
impl Geometry {
    fn for_type<T>(kernel: Isa) -> Self {
        let width = std::mem::size_of::<T>();
        let (mr, nr) = match kernel {
            Isa::Avx512 => (8, 128 / width),
            Isa::Avx2 => (4, 64 / width),
            Isa::Portable => (4, 8),
        };
        // Two 128/256-wide cache panels cover multiple microtiles without
        // allocating a complete matrix. F64 uses the same byte-scale budget.
        Self {
            mr,
            nr,
            mc: 128,
            nc: 256,
            kc: if width == 4 { 256 } else { 128 },
        }
    }
    fn a_capacity(self) -> Result<usize> {
        self.mc
            .div_ceil(self.mr)
            .checked_mul(self.mr)
            .and_then(|v| v.checked_mul(self.kc))
            .ok_or(Error::Overflow)
    }
    fn b_capacity(self) -> Result<usize> {
        self.nc
            .div_ceil(self.nr)
            .checked_mul(self.nr)
            .and_then(|v| v.checked_mul(self.kc))
            .ok_or(Error::Overflow)
    }
}
/// Static initial route policy, not an empirical speedup claim.
pub(super) fn use_packed(m: usize, k: usize, n: usize) -> bool {
    isa() != Isa::Portable
        && m >= 8
        && k >= 32
        && n >= 16
        && m.saturating_mul(k).saturating_mul(n) >= 262_144
}

fn direct<T: Float>(a: MatrixView<'_, T>, b: MatrixView<'_, T>, c: &mut [T]) {
    let n = b.cols;
    // Transposed dense weights are contiguous along K. One/few-token
    // inference reads the original rows directly, without full transpose.
    if b.row_stride == 1 && a.rows <= 8 {
        for i in 0..a.rows {
            for j in 0..n {
                let mut v = T::ZERO;
                for p in 0..a.cols {
                    v = v + a.at(i, p) * b.at(p, j);
                }
                c[i * n + j] = v;
            }
        }
    } else {
        for i in 0..a.rows {
            let dst = &mut c[i * n..(i + 1) * n];
            for p in 0..a.cols {
                let x = a.at(i, p);
                for (j, z) in dst.iter_mut().enumerate() {
                    *z = *z + x * b.at(p, j);
                }
            }
        }
    }
}
struct Tile<'a, T> {
    a: &'a [T],
    b: &'a [T],
    c: &'a mut [T],
    depth: usize,
    rows: usize,
    cols: usize,
    stride: usize,
}
type TileKernel<T> = fn(Tile<'_, T>, Geometry, Isa);

fn pack_left<T: Float>(
    view: MatrixView<'_, T>,
    out: &mut [T],
    row: usize,
    k: usize,
    rows: usize,
    depth: usize,
    g: Geometry,
) {
    for tile in 0..rows.div_ceil(g.mr) {
        let valid = (rows - tile * g.mr).min(g.mr);
        let dst = &mut out[tile * depth * g.mr..(tile + 1) * depth * g.mr];
        for p in 0..depth {
            let lane = &mut dst[p * g.mr..(p + 1) * g.mr];
            for (r, v) in lane[..valid].iter_mut().enumerate() {
                *v = view.at(row + tile * g.mr + r, k + p);
            }
            lane[valid..].fill(T::ZERO);
        }
    }
}
fn pack_right<T: Float>(
    view: MatrixView<'_, T>,
    out: &mut [T],
    col: usize,
    k: usize,
    cols: usize,
    depth: usize,
    g: Geometry,
) {
    for tile in 0..cols.div_ceil(g.nr) {
        let valid = (cols - tile * g.nr).min(g.nr);
        let dst = &mut out[tile * depth * g.nr..(tile + 1) * depth * g.nr];
        for p in 0..depth {
            let lane = &mut dst[p * g.nr..(p + 1) * g.nr];
            view.pack_row(k + p, col + tile * g.nr, &mut lane[..valid]);
            lane[valid..].fill(T::ZERO);
        }
    }
}

fn multiply<T: Float>(
    a: MatrixView<'_, T>,
    b: MatrixView<'_, T>,
    c: &mut [T],
    kernel: TileKernel<T>,
) -> Result<()> {
    if a.cols != b.rows || a.rows.checked_mul(b.cols) != Some(c.len()) {
        return Err(Error::Shape("panel matrix contraction geometry".into()));
    }
    if c.is_empty() || a.cols == 0 {
        return Ok(());
    }
    let selected = isa();
    if !use_packed(a.rows, a.cols, b.cols) {
        direct(a, b, c);
        return Ok(());
    }
    let g = Geometry::for_type::<T>(selected);
    // Scratch is an optional optimization, never a prerequisite for a
    // mathematically valid contraction. If the allocator refuses a bounded
    // panel, use the ordered direct view path with no temporary matrix.
    let (mut ap, mut bp) = match (
        initialized(g.a_capacity()?, T::ZERO),
        initialized(g.b_capacity()?, T::ZERO),
    ) {
        (Ok(ap), Ok(bp)) => (ap, bp),
        _ => {
            direct(a, b, c);
            return Ok(());
        }
    };
    let n = b.cols;
    // N/K panels: B is packed once then reused across every M-block.
    // In each M-block, one packed A panel is reused over all N microtiles.
    // K blocks always advance; padding is never part of a returned lane.
    for jc in (0..n).step_by(g.nc) {
        let nc = (n - jc).min(g.nc);
        for pc in (0..a.cols).step_by(g.kc) {
            let kc = (a.cols - pc).min(g.kc);
            pack_right(b, &mut bp, jc, pc, nc, kc, g);
            for ic in (0..a.rows).step_by(g.mc) {
                let mc = (a.rows - ic).min(g.mc);
                pack_left(a, &mut ap, ic, pc, mc, kc, g);
                for it in 0..mc.div_ceil(g.mr) {
                    let rows = (mc - it * g.mr).min(g.mr);
                    let a_panel = &ap[it * kc * g.mr..(it + 1) * kc * g.mr];
                    for jt in 0..nc.div_ceil(g.nr) {
                        let cols = (nc - jt * g.nr).min(g.nr);
                        let b_panel = &bp[jt * kc * g.nr..(jt + 1) * kc * g.nr];
                        let start = (ic + it * g.mr) * n + jc + jt * g.nr;
                        let end = start + (rows - 1) * n + cols;
                        kernel(
                            Tile {
                                a: a_panel,
                                b: b_panel,
                                c: &mut c[start..end],
                                depth: kc,
                                rows,
                                cols,
                                stride: n,
                            },
                            g,
                            selected,
                        );
                    }
                }
            }
        }
    }
    Ok(())
}

fn portable_tile<T: Float>(t: Tile<'_, T>, g: Geometry) {
    for r in 0..t.rows {
        for p in 0..t.depth {
            let x = t.a[p * g.mr + r];
            for j in 0..t.cols {
                let dst = &mut t.c[r * t.stride + j];
                *dst = *dst + x * t.b[p * g.nr + j];
            }
        }
    }
}
#[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
mod x86 {
    use super::*;
    #[cfg(target_arch = "x86")]
    use std::arch::x86::*;
    #[cfg(target_arch = "x86_64")]
    use std::arch::x86_64::*;
    macro_rules! micro {
        ($name:ident,$ty:ty,$feature:literal,$mr:expr,$lanes:expr,
        $zero:ident,$load:ident,$store:ident,$broadcast:ident,$mul:ident,$add:ident) => {
            #[target_feature(enable=$feature)]
            unsafe fn $name(t: Tile<'_, $ty>) {
                // SAFETY: the dispatch wrapper checks extents and ISA.
                // Packed A/B have complete, initialized padded microtiles.
                // Partial output rows and columns are copied through a
                // fixed local vector; never load/store outside the view.
                unsafe {
                    let mut acc = [[$zero(); 2]; $mr];
                    for (r, ar) in acc[..t.rows].iter_mut().enumerate() {
                        for (w, v) in ar.iter_mut().enumerate() {
                            let col = w * $lanes;
                            if col >= t.cols {
                                continue;
                            }
                            let count = (t.cols - col).min($lanes);
                            let ptr = t.c.as_ptr().add(r * t.stride + col);
                            if count == $lanes {
                                *v = $load(ptr);
                            } else {
                                let mut scratch = [0 as $ty; $lanes];
                                scratch[..count].copy_from_slice(
                                    &t.c[r * t.stride + col..r * t.stride + col + count],
                                );
                                *v = $load(scratch.as_ptr());
                            }
                        }
                    }
                    for p in 0..t.depth {
                        let bp = t.b.as_ptr().add(p * 2 * $lanes);
                        let b0 = $load(bp);
                        let b1 = $load(bp.add($lanes));
                        let ap = t.a.as_ptr().add(p * $mr);
                        for (r, ar) in acc.iter_mut().enumerate() {
                            let x = $broadcast(*ap.add(r));
                            ar[0] = $add(ar[0], $mul(x, b0));
                            ar[1] = $add(ar[1], $mul(x, b1));
                        }
                    }
                    for (r, ar) in acc[..t.rows].iter().enumerate() {
                        for (w, &v) in ar.iter().enumerate() {
                            let col = w * $lanes;
                            if col >= t.cols {
                                continue;
                            }
                            let count = (t.cols - col).min($lanes);
                            if count == $lanes {
                                $store(t.c.as_mut_ptr().add(r * t.stride + col), v);
                            } else {
                                let mut scratch = [0 as $ty; $lanes];
                                $store(scratch.as_mut_ptr(), v);
                                t.c[r * t.stride + col..r * t.stride + col + count]
                                    .copy_from_slice(&scratch[..count]);
                            }
                        }
                    }
                }
            }
        };
    }
    micro!(
        avx_f32,
        f32,
        "avx2",
        4,
        8,
        _mm256_setzero_ps,
        _mm256_loadu_ps,
        _mm256_storeu_ps,
        _mm256_set1_ps,
        _mm256_mul_ps,
        _mm256_add_ps
    );
    micro!(
        avx_f64,
        f64,
        "avx2",
        4,
        4,
        _mm256_setzero_pd,
        _mm256_loadu_pd,
        _mm256_storeu_pd,
        _mm256_set1_pd,
        _mm256_mul_pd,
        _mm256_add_pd
    );
    #[cfg(target_arch = "x86_64")]
    micro!(
        wide_f32,
        f32,
        "avx512f",
        8,
        16,
        _mm512_setzero_ps,
        _mm512_loadu_ps,
        _mm512_storeu_ps,
        _mm512_set1_ps,
        _mm512_mul_ps,
        _mm512_add_ps
    );
    #[cfg(target_arch = "x86_64")]
    micro!(
        wide_f64,
        f64,
        "avx512f",
        8,
        8,
        _mm512_setzero_pd,
        _mm512_loadu_pd,
        _mm512_storeu_pd,
        _mm512_set1_pd,
        _mm512_mul_pd,
        _mm512_add_pd
    );
    macro_rules! dispatch {
        ($name:ident,$t:ty,$avx:ident,$wide:ident) => {
            pub(super) fn $name(t: Tile<'_, $t>, g: Geometry, selected: Isa) {
                assert!((1..=g.mr).contains(&t.rows) && (1..=g.nr).contains(&t.cols));
                assert_eq!(t.depth.checked_mul(g.mr), Some(t.a.len()));
                assert_eq!(t.depth.checked_mul(g.nr), Some(t.b.len()));
                assert!(t.stride >= t.cols);
                assert_eq!(
                    (t.rows - 1)
                        .checked_mul(t.stride)
                        .and_then(|v| v.checked_add(t.cols)),
                    Some(t.c.len())
                );
                // Explicit independent feature check at the unsafe boundary.
                #[cfg(target_arch = "x86_64")]
                if selected == Isa::Avx512 {
                    assert!(std::is_x86_feature_detected!("avx512f"));
                    assert_eq!((g.mr, g.nr), (8, 128 / std::mem::size_of::<$t>()));
                    unsafe {
                        $wide(t);
                    }
                    return;
                }
                if selected == Isa::Avx2 {
                    assert!(std::is_x86_feature_detected!("avx2"));
                    assert_eq!((g.mr, g.nr), (4, 64 / std::mem::size_of::<$t>()));
                    unsafe {
                        $avx(t);
                    }
                    return;
                }
                portable_tile(t, g);
            }
        };
    }
    dispatch!(tile_f32, f32, avx_f32, wide_f32);
    dispatch!(tile_f64, f64, avx_f64, wide_f64);
}
macro_rules! entry {
    ($name:ident,$ty:ty,$tile:ident) => {
        pub(super) fn $name(
            a: MatrixView<'_, $ty>,
            b: MatrixView<'_, $ty>,
            c: &mut [$ty],
        ) -> Result<()> {
            #[cfg(any(target_arch = "x86_64", target_arch = "x86"))]
            {
                multiply(a, b, c, x86::$tile)
            }
            #[cfg(not(any(target_arch = "x86_64", target_arch = "x86")))]
            {
                multiply(a, b, c, |t, g, _| portable_tile(t, g))
            }
        }
    };
}
entry!(matrix_f32, f32, tile_f32);
entry!(matrix_f64, f64, tile_f64);

#[derive(Clone, Copy)]
struct RightPanel {
    column: usize,
    depth_start: usize,
    columns: usize,
    depth: usize,
    start: usize,
    length: usize,
}
struct PackedRight<T> {
    kernel: Isa,
    geometry: Geometry,
    panels: Vec<RightPanel>,
    payload: Vec<T>,
    bytes: usize,
}
impl<T: Float> PackedRight<T> {
    fn new(view: MatrixView<'_, T>, max_bytes: usize) -> Result<Self> {
        let kernel = isa();
        let geometry = Geometry::for_type::<T>(kernel);
        let g = geometry;
        // Preflight all panel payload and metadata before any allocation.
        let panel_count = view
            .cols
            .div_ceil(g.nc)
            .checked_mul(view.rows.div_ceil(g.kc))
            .ok_or(Error::Overflow)?;
        let padded_n = view
            .cols
            .div_ceil(g.nr)
            .checked_mul(g.nr)
            .ok_or(Error::Overflow)?;
        let elements = view.rows.checked_mul(padded_n).ok_or(Error::Overflow)?;
        let bytes = elements
            .checked_mul(std::mem::size_of::<T>())
            .and_then(|x| {
                x.checked_add(panel_count.checked_mul(std::mem::size_of::<RightPanel>())?)
            })
            .ok_or(Error::Overflow)?;
        if bytes > max_bytes {
            return Err(Error::Allocation("prepared RHS exceeds byte budget".into()));
        }
        let mut panels = Vec::new();
        panels
            .try_reserve_exact(panel_count)
            .map_err(|_| Error::Allocation("prepared RHS metadata".into()))?;
        let mut payload = initialized(elements, T::ZERO)?;
        let mut start = 0usize;
        for column in (0..view.cols).step_by(g.nc) {
            let columns = (view.cols - column).min(g.nc);
            for depth_start in (0..view.rows).step_by(g.kc) {
                let depth = (view.rows - depth_start).min(g.kc);
                let length = columns.div_ceil(g.nr) * g.nr * depth;
                pack_right(
                    view,
                    &mut payload[start..start + length],
                    column,
                    depth_start,
                    columns,
                    depth,
                    g,
                );
                panels.push(RightPanel {
                    column,
                    depth_start,
                    columns,
                    depth,
                    start,
                    length,
                });
                start += length;
            }
        }
        debug_assert_eq!(start, payload.len());
        Ok(Self {
            kernel,
            geometry,
            panels,
            payload,
            bytes,
        })
    }
    fn execute(
        &self,
        a: MatrixView<'_, T>,
        c: &mut [T],
        n: usize,
        kernel: TileKernel<T>,
    ) -> Result<()> {
        let g = self.geometry;
        if c.is_empty() || a.cols == 0 {
            return Ok(());
        }
        let mut ap = initialized(g.a_capacity()?, T::ZERO)?;
        for p in &self.panels {
            let bp = &self.payload[p.start..p.start + p.length];
            for ic in (0..a.rows).step_by(g.mc) {
                let mc = (a.rows - ic).min(g.mc);
                pack_left(a, &mut ap, ic, p.depth_start, mc, p.depth, g);
                for it in 0..mc.div_ceil(g.mr) {
                    let rows = (mc - it * g.mr).min(g.mr);
                    let ap = &ap[it * p.depth * g.mr..(it + 1) * p.depth * g.mr];
                    for jt in 0..p.columns.div_ceil(g.nr) {
                        let cols = (p.columns - jt * g.nr).min(g.nr);
                        let bp = &bp[jt * p.depth * g.nr..(jt + 1) * p.depth * g.nr];
                        let start = (ic + it * g.mr) * n + p.column + jt * g.nr;
                        let end = start + (rows - 1) * n + cols;
                        kernel(
                            Tile {
                                a: ap,
                                b: bp,
                                c: &mut c[start..end],
                                depth: p.depth,
                                rows,
                                cols,
                                stride: n,
                            },
                            g,
                            self.kernel,
                        );
                    }
                }
            }
        }
        Ok(())
    }
}
enum PreparedStorage {
    F32(PackedRight<f32>),
    F64(PackedRight<f64>),
}

/// Immutable, reusable right-hand-side panels for standard native matmul.
/// The original matrix is not retained. Panel cost is charged before any
/// allocation; each call packs only its own left-hand panels.
#[derive(Clone)]
pub struct PreparedMatmul {
    storage: PreparedStorageHandle,
    shape: [usize; 2],
}
#[derive(Clone)]
struct PreparedStorageHandle(std::sync::Arc<PreparedStorage>);
impl std::fmt::Debug for PreparedMatmul {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("PreparedMatmul")
            .field("shape", &self.shape)
            .field("dtype", &self.dtype())
            .field("packed_bytes", &self.packed_bytes())
            .finish()
    }
}
#[derive(Debug)]
pub struct PreparedMatmulOutcome {
    pub tensor: crate::Tensor,
    pub worker_partitions: usize,
    pub packed_rhs_bytes: usize,
    pub left_materialized: bool,
}
impl PreparedMatmul {
    /// Prepare a rank-two floating weight matrix using bounded immutable panels.
    /// Noncontiguous RHS uses its validated physical strides without expansion.
    pub fn new(rhs: &crate::Tensor, max_packed_bytes: usize) -> Result<Self> {
        let shape: [usize; 2] = rhs
            .shape()
            .try_into()
            .map_err(|_| Error::Shape("prepared RHS must be rank 2".into()))?;
        let storage = match rhs.dtype() {
            crate::DType::F32 => PreparedStorage::F32(PackedRight::new(
                MatrixView::new(
                    rhs.storage_f32()
                        .ok_or_else(|| Error::DType("prepared RHS dtype".into()))?,
                    rhs.layout().offset(),
                    shape[0],
                    shape[1],
                    rhs.strides()[0],
                    rhs.strides()[1],
                )?,
                max_packed_bytes,
            )?),
            crate::DType::F64 => PreparedStorage::F64(PackedRight::new(
                MatrixView::new(
                    rhs.storage_f64()
                        .ok_or_else(|| Error::DType("prepared RHS dtype".into()))?,
                    rhs.layout().offset(),
                    shape[0],
                    shape[1],
                    rhs.strides()[0],
                    rhs.strides()[1],
                )?,
                max_packed_bytes,
            )?),
        };
        Ok(Self {
            storage: PreparedStorageHandle(std::sync::Arc::new(storage)),
            shape,
        })
    }
    pub fn dtype(&self) -> crate::DType {
        match self.storage.0.as_ref() {
            PreparedStorage::F32(_) => crate::DType::F32,
            PreparedStorage::F64(_) => crate::DType::F64,
        }
    }
    pub fn shape(&self) -> [usize; 2] {
        self.shape
    }
    /// Payload and panel descriptor bytes, excluding allocator objects.
    pub fn packed_bytes(&self) -> usize {
        match self.storage.0.as_ref() {
            PreparedStorage::F32(p) => p.bytes,
            PreparedStorage::F64(p) => p.bytes,
        }
    }
    pub fn shares_panels(&self, other: &Self) -> bool {
        std::sync::Arc::ptr_eq(&self.storage.0, &other.storage.0)
    }
    /// Execute a vector or batched left operand with matching floating dtype.
    /// A noncontiguous left view is materialized once; immutable packed RHS
    /// panels are shared by all output-row workers.
    pub fn execute(
        &self,
        lhs: &crate::Tensor,
        policy: super::math::MatmulExecution,
    ) -> Result<PreparedMatmulOutcome> {
        if lhs.shape().last() != Some(&self.shape[0]) {
            return Err(Error::Shape(
                "prepared RHS contracting dimension mismatch".into(),
            ));
        }
        if lhs.dtype() != self.dtype() {
            return Err(Error::DType(
                "prepared RHS dtype mismatch; cast explicitly".into(),
            ));
        }
        match self.storage.0.as_ref() {
            PreparedStorage::F32(p) => {
                #[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
                {
                    execute_prepared(lhs, p, self.shape, policy, x86::tile_f32)
                }
                #[cfg(not(any(target_arch = "x86", target_arch = "x86_64")))]
                {
                    execute_prepared(lhs, p, self.shape, policy, |t, g, _| portable_tile(t, g))
                }
            }
            PreparedStorage::F64(p) => {
                #[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
                {
                    execute_prepared(lhs, p, self.shape, policy, x86::tile_f64)
                }
                #[cfg(not(any(target_arch = "x86", target_arch = "x86_64")))]
                {
                    execute_prepared(lhs, p, self.shape, policy, |t, g, _| portable_tile(t, g))
                }
            }
        }
    }
}

fn execute_prepared<T: Float + Send + Sync>(
    lhs: &crate::Tensor,
    p: &PackedRight<T>,
    shape: [usize; 2],
    policy: super::math::MatmulExecution,
    kernel: TileKernel<T>,
) -> Result<PreparedMatmulOutcome> {
    let [k, n] = shape;
    let mut outshape = lhs.shape().to_vec();
    *outshape
        .last_mut()
        .ok_or_else(|| Error::Shape("prepared left rank".into()))? = n;
    let out_len = super::checked_numel(&outshape)?;
    let rows = out_len.checked_div(n).unwrap_or(0);
    let (workers, _lease) =
        super::math::reserve_workers(policy, super::math::worker_limit(policy, rows, k, n)?);
    let mut output = initialized(out_len, T::ZERO)?;
    if output.is_empty() || k == 0 {
        return Ok(PreparedMatmulOutcome {
            tensor: T::tensor(output, &outshape)?,
            worker_partitions: 0,
            packed_rhs_bytes: p.bytes,
            left_materialized: false,
        });
    }
    let av = T::matmul_read(lhs)?;
    let materialized = matches!(&av, std::borrow::Cow::Owned(_));
    let worker_partitions =
        super::math::execute_row_partitions(&mut output, n, workers, |first, part| {
            let count = part.len() / n;
            let start = first * k;
            let a = MatrixView::dense(&av[start..start + count * k], count, k)?;
            p.execute(a, part, n, kernel)
        })?;
    Ok(PreparedMatmulOutcome {
        tensor: T::tensor(output, &outshape)?,
        worker_partitions,
        packed_rhs_bytes: p.bytes,
        left_materialized: materialized,
    })
}
