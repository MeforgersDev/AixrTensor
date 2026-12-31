use crate::{Error, Result};

/// Limit rank to bound metadata sizes. Dimensions themselves are not capped;
/// checked numel, span and byte arithmetic enforce representability.
pub const MAX_RANK: usize = 64;

/// An immutable, validated logical shape, element-stride and storage offset.
///
/// Strides are nonnegative. Zero strides represent read-only broadcasting.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Layout {
    shape: Vec<usize>,
    strides: Vec<usize>,
    offset: usize,
    numel: usize,
    max_offset: Option<usize>,
}

impl Layout {
    /// Returns a validated logical element count.
    ///
    /// Rank-zero shapes represent scalars (one element); any zero axis
    /// represents an empty tensor, regardless of other axis lengths.
    pub fn checked_numel(shape: &[usize]) -> Result<usize> {
        Self::check_rank(shape)?;
        if shape.contains(&0) {
            return Ok(0);
        }
        shape
            .iter()
            .try_fold(1usize, |n, &dim| n.checked_mul(dim).ok_or(Error::Overflow))
    }

    fn check_rank(shape: &[usize]) -> Result<()> {
        if shape.len() > MAX_RANK {
            return Err(Error::Shape(format!(
                "rank {} exceeds maximum {MAX_RANK}",
                shape.len()
            )));
        }
        Ok(())
    }

    /// Produce canonical row-major strides. For an empty shape whose unused
    /// suffix products overflow, zero strides represent its empty index set.
    fn row_major_strides(shape: &[usize], numel: usize) -> Result<Vec<usize>> {
        let mut strides = vec![0; shape.len()];
        let mut stride = 1usize;
        for i in (0..shape.len()).rev() {
            strides[i] = stride;
            match stride.checked_mul(shape[i]) {
                Some(n) => stride = n,
                None if numel == 0 => {
                    return Ok(vec![0; shape.len()]);
                }
                None => return Err(Error::Overflow),
            }
        }
        Ok(strides)
    }

    /// Construct a contiguous zero-offset layout for an independent storage
    /// allocation of exactly shape.numel elements.
    pub fn contiguous(shape: &[usize]) -> Result<Self> {
        let numel = Self::checked_numel(shape)?;
        let strides = Self::row_major_strides(shape, numel)?;
        Self::new(shape, &strides, 0, numel)
    }

    /// Validate a strided layout against an element-count boundary.
    ///
    /// A non-empty layout must have its largest addressed element strictly
    /// inside storage. Empty layouts access no elements and may point one
    /// past the allocation. This method does not expose mutable aliases.
    pub fn new(
        shape: &[usize],
        strides: &[usize],
        offset: usize,
        storage_len: usize,
    ) -> Result<Self> {
        let numel = Self::checked_numel(shape)?;
        if strides.len() != shape.len() {
            return Err(Error::Shape(format!(
                "{} strides for rank {}",
                strides.len(),
                shape.len()
            )));
        }
        let max_offset = if numel == 0 {
            if offset > storage_len {
                return Err(Error::Bounds(format!(
                    "empty offset {offset} exceeds storage length {storage_len}"
                )));
            }
            None
        } else {
            let max = shape
                .iter()
                .zip(strides)
                .try_fold(offset, |last, (&dim, &stride)| {
                    (dim - 1)
                        .checked_mul(stride)
                        .and_then(|extent| last.checked_add(extent))
                        .ok_or(Error::Overflow)
                })?;
            if max >= storage_len {
                return Err(Error::Bounds(format!(
                    "element offset {max} is outside storage length {storage_len}"
                )));
            }
            Some(max)
        };
        Ok(Self {
            shape: shape.to_vec(),
            strides: strides.to_vec(),
            offset,
            numel,
            max_offset,
        })
    }

    pub fn shape(&self) -> &[usize] {
        &self.shape
    }

    pub fn strides(&self) -> &[usize] {
        &self.strides
    }

    pub const fn offset(&self) -> usize {
        self.offset
    }

    pub fn rank(&self) -> usize {
        self.shape.len()
    }

    pub const fn numel(&self) -> usize {
        self.numel
    }

    pub const fn is_empty(&self) -> bool {
        self.numel == 0
    }

    /// Inclusive largest element offset, or None for empty index sets.
    pub const fn max_offset(&self) -> Option<usize> {
        self.max_offset
    }

    /// True if logical row-major indexing traverses adjacent storage
    /// elements. Singleton axis strides are immaterial; empty is contiguous.
    pub fn is_contiguous(&self) -> bool {
        if self.numel == 0 {
            return true;
        }
        let mut expected = 1usize;
        for (&dim, &stride) in self.shape.iter().zip(&self.strides).rev() {
            if dim > 1 && stride != expected {
                return false;
            }
            // The validated shape's total numel already fits usize.
            expected *= dim;
        }
        true
    }

    /// Returns the logical element offset for a rank-matched multi-index.
    pub fn index_offset(&self, indices: &[usize]) -> Result<usize> {
        if indices.len() != self.rank() {
            return Err(Error::Shape(format!(
                "{} indices for rank {}",
                indices.len(),
                self.rank()
            )));
        }
        indices
            .iter()
            .zip(self.shape.iter().zip(&self.strides))
            .try_fold(self.offset, |offset, (&index, (&dim, &stride))| {
                if index >= dim {
                    return Err(Error::Bounds(format!(
                        "index {index} exceeds dimension {dim}"
                    )));
                }
                index
                    .checked_mul(stride)
                    .and_then(|n| offset.checked_add(n))
                    .ok_or(Error::Overflow)
            })
    }

    /// Returns the storage offset for a flat *logical* row-major index.
    pub fn linear_offset(&self, flat: usize) -> Result<usize> {
        if flat >= self.numel {
            return Err(Error::Bounds(format!(
                "flat index {flat} exceeds tensor length {}",
                self.numel
            )));
        }
        if self.is_contiguous() {
            // Adjacent logical offsets were bounded by the constructor.
            Ok(self.offset + flat)
        } else {
            Ok(self.valid_linear_offset(flat))
        }
    }

    // Preconditions: flat < numel, shape/span were checked by constructor.
    // Every intermediate sum is bounded by the validated largest offset.
    fn valid_linear_offset(&self, mut flat: usize) -> usize {
        let mut offset = self.offset;
        for (&dim, &stride) in self.shape.iter().zip(&self.strides).rev() {
            let i = flat % dim;
            flat /= dim;
            offset += i * stride;
        }
        offset
    }

    /// Iterate validated storage offsets in logical row-major order without
    /// materializing index vectors.
    pub fn logical_offsets(&self) -> LogicalOffsets<'_> {
        LogicalOffsets {
            layout: self,
            front: 0,
            back: self.numel,
            contiguous: self.is_contiguous(),
        }
    }

    /// Reshape a logically contiguous view without allocation.
    pub(crate) fn reshaped(&self, shape: &[usize], storage_len: usize) -> Result<Self> {
        let numel = Self::checked_numel(shape)?;
        if numel != self.numel {
            return Err(Error::Shape(format!(
                "cannot reshape {} elements into {numel}",
                self.numel
            )));
        }
        if !self.is_contiguous() {
            return Err(Error::InvalidArgument(
                "reshape requires contiguous logical order; call contiguous() first".into(),
            ));
        }
        let strides = Self::row_major_strides(shape, numel)?;
        Self::new(shape, &strides, self.offset, storage_len)
    }

    pub(crate) fn permuted(&self, axes: &[usize], storage_len: usize) -> Result<Self> {
        if axes.len() != self.rank() {
            return Err(Error::Shape(format!(
                "{} permutation axes for rank {}",
                axes.len(),
                self.rank()
            )));
        }
        let mut seen = vec![false; self.rank()];
        let mut shape = Vec::with_capacity(self.rank());
        let mut strides = Vec::with_capacity(self.rank());
        for &axis in axes {
            if axis >= self.rank() {
                return Err(Error::Bounds(format!(
                    "axis {axis} exceeds rank {}",
                    self.rank()
                )));
            }
            if seen[axis] {
                return Err(Error::InvalidArgument(format!(
                    "permutation repeats axis {axis}"
                )));
            }
            seen[axis] = true;
            shape.push(self.shape[axis]);
            strides.push(self.strides[axis]);
        }
        Self::new(&shape, &strides, self.offset, storage_len)
    }

    pub(crate) fn transposed(&self, a: usize, b: usize, storage_len: usize) -> Result<Self> {
        if a >= self.rank() || b >= self.rank() {
            return Err(Error::Bounds(format!(
                "transpose axes {a}, {b} outside rank {}",
                self.rank()
            )));
        }
        let mut axes: Vec<usize> = (0..self.rank()).collect();
        axes.swap(a, b);
        self.permuted(&axes, storage_len)
    }

    pub(crate) fn broadcasted(&self, target: &[usize], storage_len: usize) -> Result<Self> {
        Self::checked_numel(target)?;
        if target.len() < self.rank() {
            return Err(Error::Shape(format!(
                "cannot broadcast rank {} into rank {}",
                self.rank(),
                target.len()
            )));
        }
        let prefix = target.len() - self.rank();
        let mut strides = vec![0; target.len()];
        for (i, &source_dim) in self.shape.iter().enumerate() {
            let target_dim = target[prefix + i];
            if source_dim == target_dim {
                strides[prefix + i] = self.strides[i];
            } else if source_dim != 1 {
                return Err(Error::Shape(format!(
                    "cannot broadcast dimension {source_dim} into {target_dim}"
                )));
            }
        }
        Self::new(target, &strides, self.offset, storage_len)
    }

    pub(crate) fn sliced(
        &self,
        axis: usize,
        start: usize,
        end: usize,
        step: usize,
        storage_len: usize,
    ) -> Result<Self> {
        let dim = self.shape.get(axis).copied().ok_or_else(|| {
            Error::Bounds(format!("slice axis {axis} exceeds rank {}", self.rank()))
        })?;
        if step == 0 {
            return Err(Error::InvalidArgument("slice step must be positive".into()));
        }
        if start > end || end > dim {
            return Err(Error::Bounds(format!(
                "invalid slice {start}..{end} on dimension {dim}"
            )));
        }
        let span = end - start;
        // Avoid the classic ceil division overflow (span + step - 1).
        let len = span.div_ceil(step);
        let mut shape = self.shape.clone();
        shape[axis] = len;
        let new_numel = Self::checked_numel(&shape)?;
        let mut strides = self.strides.clone();
        // Singleton and empty axes never advance, so a very large step
        // may be represented by zero if its otherwise-unused stride overflows.
        strides[axis] = match self.strides[axis].checked_mul(step) {
            Some(stride) => stride,
            None if len <= 1 || new_numel == 0 => 0,
            None => return Err(Error::Overflow),
        };
        // An empty slice has no addressable elements. Keep the old safe
        // offset instead of advancing past a possibly strided storage end.
        let offset = if new_numel == 0 {
            self.offset
        } else {
            start
                .checked_mul(self.strides[axis])
                .and_then(|delta| self.offset.checked_add(delta))
                .ok_or(Error::Overflow)?
        };
        Self::new(&shape, &strides, offset, storage_len)
    }
}

/// Exact-size bidirectional iteration over a validated logical index set.
#[derive(Debug, Clone)]
pub struct LogicalOffsets<'a> {
    layout: &'a Layout,
    front: usize,
    back: usize,
    contiguous: bool,
}

impl LogicalOffsets<'_> {
    fn offset(&self, flat: usize) -> usize {
        if self.contiguous {
            self.layout.offset + flat
        } else {
            self.layout.valid_linear_offset(flat)
        }
    }
}

impl Iterator for LogicalOffsets<'_> {
    type Item = usize;

    fn next(&mut self) -> Option<Self::Item> {
        if self.front == self.back {
            return None;
        }
        let offset = self.offset(self.front);
        self.front += 1;
        Some(offset)
    }

    fn size_hint(&self) -> (usize, Option<usize>) {
        let len = self.back - self.front;
        (len, Some(len))
    }

    fn nth(&mut self, n: usize) -> Option<Self::Item> {
        if n >= self.len() {
            self.front = self.back;
            None
        } else {
            self.front += n;
            self.next()
        }
    }
}

impl DoubleEndedIterator for LogicalOffsets<'_> {
    fn next_back(&mut self) -> Option<Self::Item> {
        if self.front == self.back {
            return None;
        }
        self.back -= 1;
        Some(self.offset(self.back))
    }
}

impl ExactSizeIterator for LogicalOffsets<'_> {}
impl std::iter::FusedIterator for LogicalOffsets<'_> {}
