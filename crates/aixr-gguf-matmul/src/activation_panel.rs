//! Transposed activation panels expose independent batch rows as contiguous
//! SIMD lanes. Compact weights are decoded once per tile and never expanded
//! to a dense matrix. Native F32 K-order arithmetic is preserved.
use super::*;

/// Fixed scratch cap independent of user-sized tensor or activation tile.
/// If the configured tile doesn't fit, the original scalar path is used.
const MAX_PANEL_BYTES: usize = 2 * 1024 * 1024;
pub(super) struct ActivationPanel {
    values: Vec<f32>,
    accum: Vec<f32>,
    max_rows: usize,
    cols: usize,
}
impl ActivationPanel {
    pub(super) fn new(cols: usize, tile: usize, weight_rows: usize) -> Option<Self> {
        if tile < 4 || weight_rows < 8 || cols < 32 {
            return None;
        }
        let elements = cols.checked_mul(tile)?;
        let bytes = elements.checked_add(tile)?.checked_mul(4)?;
        if bytes > MAX_PANEL_BYTES {
            return None;
        }
        let mut values = Vec::new();
        if values.try_reserve_exact(elements).is_err() {
            return None;
        }
        values.resize(elements, 0.);
        let mut accum = Vec::new();
        if accum.try_reserve_exact(tile).is_err() {
            return None;
        }
        accum.resize(tile, 0.);
        Some(Self {
            values,
            accum,
            max_rows: tile,
            cols,
        })
    }
    /// Cache-friendly blocked transpose of only the current activation tile.
    /// Last tiles are packed at their actual row count (no padded reads).
    fn pack(&mut self, src: &[f32], rows: usize) {
        debug_assert!(rows <= self.max_rows);
        debug_assert_eq!(rows.checked_mul(self.cols), Some(src.len()));
        const COL_BLOCK: usize = 64;
        const ROW_BLOCK: usize = 16;
        for cc in (0..self.cols).step_by(COL_BLOCK) {
            for rr in (0..rows).step_by(ROW_BLOCK) {
                for c in cc..(cc + COL_BLOCK).min(self.cols) {
                    for r in rr..(rr + ROW_BLOCK).min(rows) {
                        self.values[c * rows + r] = src[r * self.cols + c];
                    }
                }
            }
        }
    }
    pub(super) fn product(
        &mut self,
        matrix: &Matrix<'_>,
        src: &[f32],
        out: &mut [f32],
        rows: usize,
    ) {
        assert_eq!(src.len(), rows * matrix.cols);
        assert_eq!(out.len(), rows * matrix.rows);
        self.pack(src, rows);
        for (r, weights) in matrix.bytes.chunks_exact(matrix.row_bytes).enumerate() {
            let accum = &mut self.accum[..rows];
            accum.fill(0.);
            visit_row(matrix.dtype, weights, |col, w| {
                let activations = &self.values[col * rows..(col + 1) * rows];
                for (z, &x) in accum.iter_mut().zip(activations) {
                    *z += x * w;
                }
            });
            for (b, &v) in accum.iter().enumerate() {
                out[b * matrix.rows + r] = v;
            }
        }
    }
}
