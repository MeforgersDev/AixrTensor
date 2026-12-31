use aixr_core::{Error, Result};

/// Explicit logical attention permission mask. A true entry allows a key;
/// false entries receive exactly zero probability in finite-input attention.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct AttentionMask {
    rows: usize,
    cols: usize,
    allowed: Vec<bool>,
}
impl AttentionMask {
    pub fn new(rows: usize, cols: usize, allowed: Vec<bool>) -> Result<Self> {
        let size = rows.checked_mul(cols).ok_or(Error::Overflow)?;
        if allowed.len() != size {
            return Err(Error::Shape("attention mask shape/data mismatch".into()));
        }
        Ok(Self {
            rows,
            cols,
            allowed,
        })
    }
    pub fn allow_all(rows: usize, cols: usize) -> Result<Self> {
        let size = rows.checked_mul(cols).ok_or(Error::Overflow)?;
        let mut data = Vec::new();
        data.try_reserve_exact(size)
            .map_err(|_| Error::Allocation("attention mask".into()))?;
        data.resize(size, true);
        Self::new(rows, cols, data)
    }
    /// Causal mask in absolute token positions, including rectangular
    /// query/key lengths used during prefix decoding. A query at
    /// query_offset+i may attend to key_offset+j iff key position <= query.
    pub fn causal(
        rows: usize,
        cols: usize,
        query_offset: usize,
        key_offset: usize,
    ) -> Result<Self> {
        if rows > 0 {
            query_offset.checked_add(rows - 1).ok_or(Error::Overflow)?;
        }
        if cols > 0 {
            key_offset.checked_add(cols - 1).ok_or(Error::Overflow)?;
        }
        let size = rows.checked_mul(cols).ok_or(Error::Overflow)?;
        let mut data = Vec::new();
        data.try_reserve_exact(size)
            .map_err(|_| Error::Allocation("causal attention mask".into()))?;
        for i in 0..rows {
            for j in 0..cols {
                data.push(key_offset + j <= query_offset + i);
            }
        }
        Self::new(rows, cols, data)
    }
    pub fn rows(&self) -> usize {
        self.rows
    }
    pub fn cols(&self) -> usize {
        self.cols
    }
    pub fn data(&self) -> &[bool] {
        &self.allowed
    }
    pub fn allows(&self, row: usize, col: usize) -> Result<bool> {
        if row >= self.rows || col >= self.cols {
            return Err(Error::Bounds("attention mask index outside extent".into()));
        }
        Ok(self.allowed[row * self.cols + col])
    }
    pub(crate) fn row_has_key(&self, row: usize) -> bool {
        self.allowed[row * self.cols..(row + 1) * self.cols]
            .iter()
            .any(|&x| x)
    }
    /// Intersection of two masks; dimensions must agree exactly.
    pub fn and(&self, other: &Self) -> Result<Self> {
        if (self.rows, self.cols) != (other.rows, other.cols) {
            return Err(Error::Shape(
                "cannot combine different attention mask shapes".into(),
            ));
        }
        let mut allowed = Vec::new();
        allowed
            .try_reserve_exact(self.allowed.len())
            .map_err(|_| Error::Allocation("combined attention mask".into()))?;
        allowed.extend(
            self.allowed
                .iter()
                .zip(&other.allowed)
                .map(|(&a, &b)| a && b),
        );
        Self::new(self.rows, self.cols, allowed)
    }
}
