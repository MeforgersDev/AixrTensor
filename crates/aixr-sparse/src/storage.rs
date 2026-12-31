use crate::{checked_area, filled, finite, reserved, DType, Error, Float, Result, Tensor, Values};

/// Canonically sorted row-major coordinates. Only finite nonzero values are stored.
#[derive(Debug, Clone, PartialEq)]
pub struct Coo {
    rows: usize,
    cols: usize,
    row_indices: Vec<usize>,
    col_indices: Vec<usize>,
    values: Values,
}

/// Compressed sparse row matrix with strictly increasing columns in each row.
#[derive(Debug, Clone, PartialEq)]
pub struct Csr {
    pub(crate) rows: usize,
    pub(crate) cols: usize,
    pub(crate) row_ptr: Vec<usize>,
    pub(crate) col_indices: Vec<usize>,
    pub(crate) values: Values,
}

/// In-memory logical buffers; excludes allocation capacity and container headers.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct StorageReport {
    pub elements: usize,
    pub nonzeros: usize,
    pub density: f64,
    pub dense_bytes: usize,
    pub values_bytes: usize,
    pub index_bytes: usize,
    pub total_bytes: usize,
}
fn report(
    rows: usize,
    cols: usize,
    nnz: usize,
    dtype: DType,
    indices: usize,
) -> Result<StorageReport> {
    let elements = checked_area(rows, cols)?;
    let width = match dtype {
        DType::F32 => 4,
        DType::F64 => 8,
    };
    let dense_bytes = elements.checked_mul(width).ok_or(Error::Overflow)?;
    let values_bytes = nnz.checked_mul(width).ok_or(Error::Overflow)?;
    let index_bytes = indices
        .checked_mul(std::mem::size_of::<usize>())
        .ok_or(Error::Overflow)?;
    let total_bytes = values_bytes
        .checked_add(index_bytes)
        .ok_or(Error::Overflow)?;
    Ok(StorageReport {
        elements,
        nonzeros: nnz,
        density: if elements == 0 {
            0.0
        } else {
            nnz as f64 / elements as f64
        },
        dense_bytes,
        values_bytes,
        index_bytes,
        total_bytes,
    })
}

fn canonicalize<T: Float>(
    rows: usize,
    cols: usize,
    ri: &[usize],
    ci: &[usize],
    v: &[T],
) -> Result<(Vec<usize>, Vec<usize>, Vec<T>)> {
    checked_area(rows, cols)?;
    if ri.len() != ci.len() || ri.len() != v.len() {
        return Err(Error::Shape("COO buffer lengths differ".into()));
    }
    let mut order = reserved(v.len())?;
    for i in 0..v.len() {
        if ri[i] >= rows || ci[i] >= cols {
            return Err(Error::Bounds("COO coordinate outside matrix".into()));
        }
        finite(v[i])?;
        order.push(i);
    }
    // Original position breaks ties: duplicates sum in supplied order, even
    // when the sorting algorithm reorders equal primary keys.
    order.sort_unstable_by_key(|&i| (ri[i], ci[i], i));
    let (mut r, mut c, mut values) = (reserved(v.len())?, reserved(v.len())?, reserved(v.len())?);
    let mut iter = order.into_iter().peekable();
    while let Some(i) = iter.next() {
        let mut total = v[i];
        while let Some(&j) = iter.peek() {
            if (ri[i], ci[i]) != (ri[j], ci[j]) {
                break;
            }
            total = finite(total + v[j])?;
            iter.next();
        }
        if total != T::ZERO {
            r.push(ri[i]);
            c.push(ci[i]);
            values.push(total);
        }
    }
    Ok((r, c, values))
}
impl Coo {
    /// Input order defines duplicate addition order, in the native dtype.
    pub fn from_f32(
        rows: usize,
        cols: usize,
        ri: &[usize],
        ci: &[usize],
        values: &[f32],
    ) -> Result<Self> {
        let (row_indices, col_indices, v) = canonicalize(rows, cols, ri, ci, values)?;
        Ok(Self {
            rows,
            cols,
            row_indices,
            col_indices,
            values: Values::F32(v),
        })
    }
    pub fn from_f64(
        rows: usize,
        cols: usize,
        ri: &[usize],
        ci: &[usize],
        values: &[f64],
    ) -> Result<Self> {
        let (row_indices, col_indices, v) = canonicalize(rows, cols, ri, ci, values)?;
        Ok(Self {
            rows,
            cols,
            row_indices,
            col_indices,
            values: Values::F64(v),
        })
    }
    pub fn shape(&self) -> [usize; 2] {
        [self.rows, self.cols]
    }
    pub fn dtype(&self) -> DType {
        self.values.dtype()
    }
    pub fn nnz(&self) -> usize {
        self.values.len()
    }
    pub fn row_indices(&self) -> &[usize] {
        &self.row_indices
    }
    pub fn col_indices(&self) -> &[usize] {
        &self.col_indices
    }
    pub fn values_f32(&self) -> Option<&[f32]> {
        match &self.values {
            Values::F32(v) => Some(v),
            _ => None,
        }
    }
    pub fn values_f64(&self) -> Option<&[f64]> {
        match &self.values {
            Values::F64(v) => Some(v),
            _ => None,
        }
    }
    pub fn storage_report(&self) -> Result<StorageReport> {
        report(
            self.rows,
            self.cols,
            self.nnz(),
            self.dtype(),
            self.nnz().checked_mul(2).ok_or(Error::Overflow)?,
        )
    }
    pub fn into_csr(self) -> Result<Csr> {
        let mut ptr = filled(self.rows.checked_add(1).ok_or(Error::Overflow)?, 0usize)?;
        for &row in &self.row_indices {
            ptr[row + 1] += 1;
        }
        for i in 1..ptr.len() {
            ptr[i] = ptr[i].checked_add(ptr[i - 1]).ok_or(Error::Overflow)?;
        }
        Ok(Csr {
            rows: self.rows,
            cols: self.cols,
            row_ptr: ptr,
            col_indices: self.col_indices,
            values: self.values,
        })
    }
}

fn validate<T: Float>(rows: usize, cols: usize, p: &[usize], ci: &[usize], v: &[T]) -> Result<()> {
    checked_area(rows, cols)?;
    if p.len() != rows.checked_add(1).ok_or(Error::Overflow)? || ci.len() != v.len() {
        return Err(Error::Shape("invalid CSR buffer lengths".into()));
    }
    if p[0] != 0 || p[rows] != v.len() {
        return Err(Error::InvalidArgument(
            "CSR pointers must start at zero and end at nnz".into(),
        ));
    }
    for pair in p.windows(2) {
        if pair[0] > pair[1] || pair[1] > v.len() {
            return Err(Error::InvalidArgument("invalid CSR row pointer".into()));
        }
        let row = &ci[pair[0]..pair[1]];
        if row.iter().any(|&c| c >= cols) {
            return Err(Error::Bounds("CSR column outside matrix".into()));
        }
        if row.windows(2).any(|w| w[0] >= w[1]) {
            return Err(Error::InvalidArgument(
                "CSR row columns must strictly increase".into(),
            ));
        }
    }
    for &x in v {
        finite(x)?;
        if x == T::ZERO {
            return Err(Error::InvalidArgument(
                "canonical CSR cannot store explicit zero".into(),
            ));
        }
    }
    Ok(())
}
fn dense_parts<T: Float>(
    rows: usize,
    cols: usize,
    v: &[T],
) -> Result<(Vec<usize>, Vec<usize>, Vec<T>)> {
    let mut ptr = reserved(rows.checked_add(1).ok_or(Error::Overflow)?)?;
    let mut ci = Vec::new();
    let mut values = Vec::new();
    ptr.push(0);
    for r in 0..rows {
        for c in 0..cols {
            let x = finite(v[r * cols + c])?;
            if x != T::ZERO {
                ci.try_reserve(1)
                    .map_err(|e| Error::Allocation(e.to_string()))?;
                values
                    .try_reserve(1)
                    .map_err(|e| Error::Allocation(e.to_string()))?;
                ci.push(c);
                values.push(x);
            }
        }
        ptr.push(ci.len());
    }
    Ok((ptr, ci, values))
}
impl Csr {
    pub fn from_f32(
        rows: usize,
        cols: usize,
        row_ptr: Vec<usize>,
        col_indices: Vec<usize>,
        values: Vec<f32>,
    ) -> Result<Self> {
        validate(rows, cols, &row_ptr, &col_indices, &values)?;
        Ok(Self {
            rows,
            cols,
            row_ptr,
            col_indices,
            values: Values::F32(values),
        })
    }
    pub fn from_f64(
        rows: usize,
        cols: usize,
        row_ptr: Vec<usize>,
        col_indices: Vec<usize>,
        values: Vec<f64>,
    ) -> Result<Self> {
        validate(rows, cols, &row_ptr, &col_indices, &values)?;
        Ok(Self {
            rows,
            cols,
            row_ptr,
            col_indices,
            values: Values::F64(values),
        })
    }
    pub fn from_dense(t: &Tensor) -> Result<Self> {
        let &[rows, cols] = t.shape() else {
            return Err(Error::Shape("sparse matrix requires rank two".into()));
        };
        let (row_ptr, col_indices, values) = match t.dtype() {
            DType::F32 => {
                let (p, c, v) = dense_parts(rows, cols, &t.to_vec_f32()?)?;
                (p, c, Values::F32(v))
            }
            DType::F64 => {
                let (p, c, v) = dense_parts(rows, cols, &t.to_vec_f64()?)?;
                (p, c, Values::F64(v))
            }
        };
        Ok(Self {
            rows,
            cols,
            row_ptr,
            col_indices,
            values,
        })
    }
    pub fn shape(&self) -> [usize; 2] {
        [self.rows, self.cols]
    }
    pub fn dtype(&self) -> DType {
        self.values.dtype()
    }
    pub fn nnz(&self) -> usize {
        self.values.len()
    }
    pub fn row_ptr(&self) -> &[usize] {
        &self.row_ptr
    }
    pub fn col_indices(&self) -> &[usize] {
        &self.col_indices
    }
    pub fn values_f32(&self) -> Option<&[f32]> {
        match &self.values {
            Values::F32(v) => Some(v),
            _ => None,
        }
    }
    pub fn values_f64(&self) -> Option<&[f64]> {
        match &self.values {
            Values::F64(v) => Some(v),
            _ => None,
        }
    }
    pub fn get_f64(&self, row: usize, col: usize) -> Result<f64> {
        if row >= self.rows || col >= self.cols {
            return Err(Error::Bounds("sparse coordinate outside matrix".into()));
        }
        let start = self.row_ptr[row];
        Ok(
            match self.col_indices[start..self.row_ptr[row + 1]].binary_search(&col) {
                Ok(i) => self.values.f64(start + i),
                Err(_) => 0.0,
            },
        )
    }
    pub fn storage_report(&self) -> Result<StorageReport> {
        report(
            self.rows,
            self.cols,
            self.nnz(),
            self.dtype(),
            self.row_ptr
                .len()
                .checked_add(self.nnz())
                .ok_or(Error::Overflow)?,
        )
    }
    pub fn to_dense(&self) -> Result<Tensor> {
        fn fill<T: Float>(a: &Csr, v: &[T]) -> Result<Tensor> {
            let mut data = filled(checked_area(a.rows, a.cols)?, T::ZERO)?;
            for r in 0..a.rows {
                for i in a.row_ptr[r]..a.row_ptr[r + 1] {
                    data[r * a.cols + a.col_indices[i]] = v[i];
                }
            }
            T::tensor(data, &a.shape())
        }
        match &self.values {
            Values::F32(v) => fill(self, v),
            Values::F64(v) => fill(self, v),
        }
    }
    pub fn to_coo(&self) -> Result<Coo> {
        let mut row_indices = reserved(self.nnz())?;
        for r in 0..self.rows {
            for _ in self.row_ptr[r]..self.row_ptr[r + 1] {
                row_indices.push(r);
            }
        }
        let mut col_indices = reserved(self.nnz())?;
        col_indices.extend_from_slice(&self.col_indices);
        let values = match &self.values {
            Values::F32(v) => {
                let mut d = reserved(v.len())?;
                d.extend_from_slice(v);
                Values::F32(d)
            }
            Values::F64(v) => {
                let mut d = reserved(v.len())?;
                d.extend_from_slice(v);
                Values::F64(d)
            }
        };
        Ok(Coo {
            rows: self.rows,
            cols: self.cols,
            row_indices,
            col_indices,
            values,
        })
    }
    /// Counting transpose, O(rows + columns + nnz) with no dense matrix.
    pub fn transpose(&self) -> Result<Self> {
        let mut row_ptr = filled(self.cols.checked_add(1).ok_or(Error::Overflow)?, 0usize)?;
        for &c in &self.col_indices {
            row_ptr[c + 1] += 1;
        }
        for i in 1..row_ptr.len() {
            row_ptr[i] = row_ptr[i]
                .checked_add(row_ptr[i - 1])
                .ok_or(Error::Overflow)?;
        }
        let mut next = reserved(self.cols)?;
        next.extend_from_slice(&row_ptr[..self.cols]);
        let mut ci = filled(self.nnz(), 0usize)?;
        let mut permutation = filled(self.nnz(), 0usize)?;
        for r in 0..self.rows {
            for (i, &c) in self
                .col_indices
                .iter()
                .enumerate()
                .take(self.row_ptr[r + 1])
                .skip(self.row_ptr[r])
            {
                let dst = next[c];
                next[c] += 1;
                ci[dst] = r;
                permutation[dst] = i;
            }
        }
        let values = match &self.values {
            Values::F32(v) => {
                let mut d = reserved(v.len())?;
                d.extend(permutation.into_iter().map(|i| v[i]));
                Values::F32(d)
            }
            Values::F64(v) => {
                let mut d = reserved(v.len())?;
                d.extend(permutation.into_iter().map(|i| v[i]));
                Values::F64(d)
            }
        };
        Ok(Self {
            rows: self.cols,
            cols: self.rows,
            row_ptr,
            col_indices: ci,
            values,
        })
    }
}
