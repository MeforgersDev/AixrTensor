use crate::{Granularity, QuantError, QuantFormat, Result};

pub(crate) fn mul(a: usize, b: usize) -> Result<usize> {
    a.checked_mul(b).ok_or(QuantError::Overflow)
}
pub(crate) fn add(a: usize, b: usize) -> Result<usize> {
    a.checked_add(b).ok_or(QuantError::Overflow)
}
pub(crate) fn numel(shape: &[usize]) -> Result<usize> {
    if shape.contains(&0) {
        return Ok(0);
    }
    shape.iter().try_fold(1usize, |x, &y| mul(x, y))
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) struct Layout {
    pub shape: Vec<usize>,
    pub rows: usize,
    pub columns: usize,
    pub block_size: usize,
    pub blocks_per_row: usize,
    pub row_bytes: usize,
    pub full_block_bytes: usize,
    pub scale_count: usize,
    pub payload_bytes: usize,
    pub elements: usize,
}

impl Layout {
    pub fn new(shape: &[usize], format: QuantFormat, granularity: Granularity) -> Result<Self> {
        if shape.is_empty() || shape.len() > aixr_core::MAX_RANK {
            return Err(QuantError::InvalidShape(
                "packed tensors require rank 1..=MAX_RANK".into(),
            ));
        }
        let columns = shape[shape.len() - 1];
        // Keep the prefix row count representable even for zero columns.
        let rows = numel(&shape[..shape.len() - 1])?;
        let block_size = granularity.effective_block(columns)?;
        let full_blocks = columns / block_size;
        let remainder = columns % block_size;
        let blocks_per_row = add(full_blocks, usize::from(remainder != 0))?;
        let full_block_bytes = format.packed_len(block_size);
        let row_bytes = add(
            mul(full_blocks, full_block_bytes)?,
            format.packed_len(remainder),
        )?;
        let scale_count = mul(rows, blocks_per_row)?;
        let payload_bytes = mul(rows, row_bytes)?;
        let elements = mul(rows, columns)?;
        // A valid Rust Vec<T> must fit in isize::MAX bytes, including
        // scales; validate before requesting an allocation.
        let scale_bytes = mul(scale_count, std::mem::size_of::<f32>())?;
        if payload_bytes > isize::MAX as usize || scale_bytes > isize::MAX as usize {
            return Err(QuantError::Overflow);
        }
        Ok(Self {
            shape: shape.to_vec(),
            rows,
            columns,
            block_size,
            blocks_per_row,
            row_bytes,
            full_block_bytes,
            scale_count,
            payload_bytes,
            elements,
        })
    }
    pub fn block_start(&self, block: usize) -> usize {
        block * self.block_size
    }
    pub fn block_len(&self, block: usize) -> usize {
        self.block_size.min(self.columns - self.block_start(block))
    }
    pub fn scale_index(&self, row: usize, block: usize) -> usize {
        row * self.blocks_per_row + block
    }
    pub fn byte_start(&self, row: usize, block: usize) -> usize {
        row * self.row_bytes + block * self.full_block_bytes
    }
    pub fn block_bytes(
        &self,
        format: QuantFormat,
        row: usize,
        block: usize,
    ) -> std::ops::Range<usize> {
        let start = self.byte_start(row, block);
        start..start + format.packed_len(self.block_len(block))
    }
    pub fn check_index(&self, row: usize, column: usize) -> Result<()> {
        if row >= self.rows || column >= self.columns {
            Err(QuantError::IndexOutOfBounds)
        } else {
            Ok(())
        }
    }
    pub fn check_block(&self, row: usize, block: usize) -> Result<()> {
        if row >= self.rows || block >= self.blocks_per_row {
            Err(QuantError::IndexOutOfBounds)
        } else {
            Ok(())
        }
    }
}
