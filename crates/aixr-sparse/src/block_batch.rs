//! Real block-compressed and batched sparse CPU paths. Stored blocks contain
//! complete row-major tiles (padding outside matrix bounds is zero and is
//! never contracted or differentiated). Strict finite arithmetic and
//! deterministic contraction order match the existing canonical CSR path.
use crate::{
    checked_area, filled, finite, reserved, Csr, DType, Error, Float, Result, Tensor, Values,
};
use std::collections::BTreeMap;
fn add(a: usize, b: usize) -> Result<usize> {
    a.checked_add(b).ok_or(Error::Overflow)
}
fn mul(a: usize, b: usize) -> Result<usize> {
    a.checked_mul(b).ok_or(Error::Overflow)
}
fn width(dtype: DType) -> usize {
    match dtype {
        DType::F32 => 4,
        DType::F64 => 8,
    }
}
fn shape(message: &str) -> Error {
    Error::Shape(message.into())
}
fn invalid(message: &str) -> Error {
    Error::InvalidArgument(message.into())
}
fn cap(v: usize, l: usize, msg: &str) -> Result<()> {
    if v > l {
        Err(invalid(msg))
    } else {
        Ok(())
    }
}

/// Block-row-compressed finite sparse matrix with canonical sorted block
/// columns. Interior zero lanes remain explicit trainable structural entries.
#[derive(Debug, Clone, PartialEq)]
pub struct BlockCsr {
    rows: usize,
    cols: usize,
    block_rows: usize,
    block_cols: usize,
    ptr: Vec<usize>,
    indices: Vec<usize>,
    values: Values,
}
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct BlockStorageReport {
    pub matrix_elements: usize,
    pub stored_blocks: usize,
    pub stored_lanes: usize,
    pub valid_structural_lanes: usize,
    pub value_bytes: usize,
    pub index_bytes: usize,
    /// Actual logical lengths of retained native payload/index arrays.
    pub sparse_bytes: usize,
    pub equivalent_dense_bytes: usize,
}
trait Scalar: Float {
    fn values(v: &Values) -> Result<&[Self]>;
    fn vector(t: &Tensor) -> Result<Vec<Self>>;
    fn owned(v: Vec<Self>) -> Values;
}
macro_rules! impl_scalar {
    ($t:ty,$k:ident,$method:ident) => {
        impl Scalar for $t {
            fn values(v: &Values) -> Result<&[Self]> {
                if let Values::$k(x) = v {
                    Ok(x)
                } else {
                    Err(invalid("sparse value dtype mismatch"))
                }
            }
            fn vector(t: &Tensor) -> Result<Vec<Self>> {
                t.$method()
            }
            fn owned(v: Vec<Self>) -> Values {
                Values::$k(v)
            }
        }
    };
}
impl_scalar!(f32, F32, to_vec_f32);
impl_scalar!(f64, F64, to_vec_f64);
fn validate_bsr<T: Float>(
    matrix: [usize; 2],
    block: [usize; 2],
    ptr: &[usize],
    indices: &[usize],
    values: &[T],
) -> Result<()> {
    checked_area(matrix[0], matrix[1])?;
    let [br, bc] = block;
    if br == 0 || bc == 0 {
        return Err(shape("block extents must be positive"));
    }
    let area = mul(br, bc)?;
    let nr = matrix[0].div_ceil(br);
    let nc = matrix[1].div_ceil(bc);
    if ptr.len() != add(nr, 1)?
        || ptr.first() != Some(&0)
        || ptr.last() != Some(&indices.len())
        || values.len() != mul(indices.len(), area)?
    {
        return Err(shape("block CSR row pointer/value lengths inconsistent"));
    }
    for r in 0..nr {
        let (start, end) = (ptr[r], ptr[r + 1]);
        if start > end || end > indices.len() {
            return Err(shape("invalid block CSR row pointer"));
        }
        let mut previous = None;
        for (j, &c) in indices.iter().enumerate().take(end).skip(start) {
            if c >= nc || previous.is_some_and(|p| p >= c) {
                return Err(invalid("block columns must be sorted unique and in bounds"));
            }
            previous = Some(c);
            let row0 = mul(r, br)?;
            let col0 = mul(c, bc)?;
            let valid_r = br.min(matrix[0] - row0);
            let valid_c = bc.min(matrix[1] - col0);
            for i in 0..br {
                for k in 0..bc {
                    let x = finite(values[j * area + i * bc + k])?;
                    if (i >= valid_r || k >= valid_c) && x != T::ZERO {
                        return Err(invalid("block tail padding must be zero"));
                    }
                }
            }
        }
    }
    Ok(())
}
impl BlockCsr {
    fn new<T: Scalar>(
        matrix: [usize; 2],
        block: [usize; 2],
        ptr: Vec<usize>,
        indices: Vec<usize>,
        values: Vec<T>,
    ) -> Result<Self> {
        validate_bsr(matrix, block, &ptr, &indices, &values)?;
        Ok(Self {
            rows: matrix[0],
            cols: matrix[1],
            block_rows: block[0],
            block_cols: block[1],
            ptr,
            indices,
            values: T::owned(values),
        })
    }
    pub fn from_f32(
        matrix: [usize; 2],
        block: [usize; 2],
        ptr: Vec<usize>,
        indices: Vec<usize>,
        values: Vec<f32>,
    ) -> Result<Self> {
        Self::new(matrix, block, ptr, indices, values)
    }
    pub fn from_f64(
        matrix: [usize; 2],
        block: [usize; 2],
        ptr: Vec<usize>,
        indices: Vec<usize>,
        values: Vec<f64>,
    ) -> Result<Self> {
        Self::new(matrix, block, ptr, indices, values)
    }
    pub fn shape(&self) -> [usize; 2] {
        [self.rows, self.cols]
    }
    pub fn block_shape(&self) -> [usize; 2] {
        [self.block_rows, self.block_cols]
    }
    pub fn dtype(&self) -> DType {
        self.values.dtype()
    }
    pub fn ptr(&self) -> &[usize] {
        &self.ptr
    }
    pub fn indices(&self) -> &[usize] {
        &self.indices
    }
    pub fn values_f32(&self) -> Option<&[f32]> {
        if let Values::F32(x) = &self.values {
            Some(x)
        } else {
            None
        }
    }
    pub fn values_f64(&self) -> Option<&[f64]> {
        if let Values::F64(x) = &self.values {
            Some(x)
        } else {
            None
        }
    }
    pub fn storage_report(&self) -> Result<BlockStorageReport> {
        let matrix_elements = mul(self.rows, self.cols)?;
        let value_bytes = mul(self.values.len(), width(self.dtype()))?;
        let index_bytes = mul(
            add(self.ptr.len(), self.indices.len())?,
            std::mem::size_of::<usize>(),
        )?;
        Ok(BlockStorageReport {
            matrix_elements,
            stored_blocks: self.indices.len(),
            stored_lanes: self.values.len(),
            valid_structural_lanes: self.valid_lanes()?,
            value_bytes,
            index_bytes,
            sparse_bytes: add(value_bytes, index_bytes)?,
            equivalent_dense_bytes: mul(matrix_elements, width(self.dtype()))?,
        })
    }
    fn valid_lanes(&self) -> Result<usize> {
        let mut count = 0usize;
        for r in 0..self.rows.div_ceil(self.block_rows) {
            let nr = self.block_rows.min(self.rows - r * self.block_rows);
            for &c in &self.indices[self.ptr[r]..self.ptr[r + 1]] {
                count = add(
                    count,
                    mul(nr, self.block_cols.min(self.cols - c * self.block_cols))?,
                )?;
            }
        }
        Ok(count)
    }
    /// Convert existing canonical CSR directly to block storage. A caller
    /// supplied lane cap is checked at every newly allocated sparse block.
    /// No dense source matrix is materialized.
    pub fn from_csr(csr: &Csr, block: [usize; 2], max_stored_lanes: usize) -> Result<Self> {
        match &csr.values {
            Values::F32(v) => Self::from_csr_typed(csr, block, max_stored_lanes, v),
            Values::F64(v) => Self::from_csr_typed(csr, block, max_stored_lanes, v),
        }
    }
    fn from_csr_typed<T: Scalar>(
        csr: &Csr,
        block: [usize; 2],
        max: usize,
        v: &[T],
    ) -> Result<Self> {
        let [br, bc] = block;
        if br == 0 || bc == 0 {
            return Err(shape("zero block extent"));
        }
        let area = mul(br, bc)?;
        let mut blocks: BTreeMap<(usize, usize), Vec<T>> = BTreeMap::new();
        for r in 0..csr.rows {
            for idx in csr.row_ptr[r]..csr.row_ptr[r + 1] {
                let c = csr.col_indices[idx];
                let key = (r / br, c / bc);
                if !blocks.contains_key(&key) {
                    cap(
                        mul(add(blocks.len(), 1)?, area)?,
                        max,
                        "block conversion stored lane cap",
                    )?;
                    blocks.insert(key, filled(area, T::ZERO)?);
                }
                blocks.get_mut(&key).expect("allocated")[(r % br) * bc + c % bc] = v[idx];
            }
        }
        let mut ptr = filled(add(csr.rows.div_ceil(br), 1)?, 0usize)?;
        let mut indices = reserved(blocks.len())?;
        let mut values = reserved(mul(blocks.len(), area)?)?;
        for ((r, c), value) in blocks {
            ptr[r + 1] = add(ptr[r + 1], 1)?;
            indices.push(c);
            values.extend(value);
        }
        for i in 1..ptr.len() {
            ptr[i] = add(ptr[i], ptr[i - 1])?;
        }
        Self::new([csr.rows, csr.cols], block, ptr, indices, values)
    }
}
#[derive(Debug, Clone, PartialEq)]
pub enum SparseMatrix {
    Csr(Csr),
    Block(BlockCsr),
}
impl From<Csr> for SparseMatrix {
    fn from(v: Csr) -> Self {
        Self::Csr(v)
    }
}
impl From<BlockCsr> for SparseMatrix {
    fn from(v: BlockCsr) -> Self {
        Self::Block(v)
    }
}
impl SparseMatrix {
    pub fn shape(&self) -> [usize; 2] {
        match self {
            Self::Csr(v) => v.shape(),
            Self::Block(v) => v.shape(),
        }
    }
    pub fn dtype(&self) -> DType {
        match self {
            Self::Csr(v) => v.dtype(),
            Self::Block(v) => v.dtype(),
        }
    }
    pub fn stored_lanes(&self) -> usize {
        match self {
            Self::Csr(v) => v.nnz(),
            Self::Block(v) => v.values.len(),
        }
    }
    pub fn valid_lanes(&self) -> Result<usize> {
        match self {
            Self::Csr(v) => Ok(v.nnz()),
            Self::Block(v) => v.valid_lanes(),
        }
    }
    pub fn storage_bytes(&self) -> Result<usize> {
        match self {
            Self::Csr(v) => Ok(v.storage_report()?.total_bytes),
            Self::Block(v) => Ok(v.storage_report()?.sparse_bytes),
        }
    }
    fn values(&self) -> &Values {
        match self {
            Self::Csr(v) => &v.values,
            Self::Block(v) => &v.values,
        }
    }
    fn gradient_shape(&self) -> Vec<usize> {
        match self {
            Self::Csr(v) => vec![v.nnz()],
            Self::Block(v) => vec![v.indices.len(), v.block_rows, v.block_cols],
        }
    }
    /// Row-major ordered valid structural lanes; padding is never visited.
    fn visit<T: Scalar>(
        &self,
        mut f: impl FnMut(usize, usize, usize, T) -> Result<()>,
    ) -> Result<()> {
        let values = T::values(self.values())?;
        match self {
            Self::Csr(v) => {
                for r in 0..v.rows {
                    for i in v.row_ptr[r]..v.row_ptr[r + 1] {
                        f(r, v.col_indices[i], i, values[i])?;
                    }
                }
            }
            Self::Block(v) => {
                let br = v.block_rows;
                let bc = v.block_cols;
                let area = mul(br, bc)?;
                for block_r in 0..v.rows.div_ceil(br) {
                    let row0 = block_r * br;
                    for row in 0..br.min(v.rows - row0) {
                        for i in v.ptr[block_r]..v.ptr[block_r + 1] {
                            let col0 = v.indices[i] * bc;
                            for col in 0..bc.min(v.cols - col0) {
                                let lane = i * area + row * bc + col;
                                f(row0 + row, col0 + col, lane, values[lane])?;
                            }
                        }
                    }
                }
            }
        }
        Ok(())
    }
}
/// One explicit batch extent. All matrices may have different sparse
/// patterns, including mixed CSR and BSR, but share shape and exact dtype.
#[derive(Debug, Clone, PartialEq)]
pub struct SparseBatch {
    rows: usize,
    cols: usize,
    dtype: DType,
    matrices: Vec<SparseMatrix>,
}
impl SparseBatch {
    pub fn new(shape: [usize; 2], dtype: DType, matrices: Vec<SparseMatrix>) -> Result<Self> {
        mul(mul(shape[0], shape[1])?, matrices.len())?;
        if matrices
            .iter()
            .any(|m| m.shape() != shape || m.dtype() != dtype)
        {
            return Err(shape_error());
        }
        Ok(Self {
            rows: shape[0],
            cols: shape[1],
            dtype,
            matrices,
        })
    }
    pub fn shape(&self) -> [usize; 3] {
        [self.matrices.len(), self.rows, self.cols]
    }
    pub fn dtype(&self) -> DType {
        self.dtype
    }
    pub fn matrices(&self) -> &[SparseMatrix] {
        &self.matrices
    }
    pub fn retained_storage_bytes(&self) -> Result<usize> {
        self.matrices
            .iter()
            .try_fold(0, |s, m| add(s, m.storage_bytes()?))
    }
    pub fn dense_equivalent_bytes(&self) -> Result<usize> {
        mul(
            mul(mul(self.matrices.len(), self.rows)?, self.cols)?,
            width(self.dtype),
        )
    }
}
fn shape_error() -> Error {
    shape("sparse batch matrices must share exact shape and dtype")
}

#[derive(Debug, Clone, Copy)]
pub struct SparseBudget {
    pub max_layers: usize,
    pub max_batch: usize,
    pub max_dimension: usize,
    pub max_elements: usize,
    pub max_resident_logical_bytes: usize,
    pub max_scalar_work: usize,
}
impl Default for SparseBudget {
    fn default() -> Self {
        Self {
            max_layers: 64,
            max_batch: 1024,
            max_dimension: 1_048_576,
            max_elements: 16_777_216,
            max_resident_logical_bytes: 512 * 1024 * 1024,
            max_scalar_work: 1_000_000_000,
        }
    }
}
#[derive(Debug, Clone, PartialEq, Eq)]
struct Layer {
    rhs_shape: Vec<usize>,
    batch: usize,
    rhs_batch: usize,
    out_shape: [usize; 3],
    valid_lanes: usize,
    out_elements: usize,
    rhs_elements: usize,
}
fn extent(s: &[usize], l: &SparseBudget) -> Result<usize> {
    for &d in s {
        cap(d, l.max_dimension, "sparse dimension cap")?;
    }
    let n = aixr_core::Layout::checked_numel(s)?;
    cap(n, l.max_elements, "sparse logical element cap")?;
    Ok(n)
}
fn batch_extent(a: usize, b: usize) -> Result<usize> {
    if a == b {
        Ok(a)
    } else if a == 1 {
        Ok(b)
    } else if b == 1 {
        Ok(a)
    } else {
        Err(shape("sparse and dense batch extent mismatch"))
    }
}
impl SparseBatch {
    fn plan(&self, rhs_shape: &[usize], l: &SparseBudget) -> Result<Layer> {
        let (rhs_batch, k, n) = match *rhs_shape {
            [k, n] => (1, k, n),
            [b, k, n] => (b, k, n),
            _ => return Err(shape("sparse batch RHS requires rank2 or rank3")),
        };
        if k != self.cols {
            return Err(shape("sparse contraction shape mismatch"));
        }
        let rhs_elements = extent(rhs_shape, l)?;
        let _ = extent(&[self.rows, self.cols], l)?;
        let batch = batch_extent(self.matrices.len(), rhs_batch)?;
        cap(batch, l.max_batch, "sparse batch cap")?;
        let out_shape = [batch, self.rows, n];
        let out_elements = extent(&out_shape, l)?;
        let mut valid_lanes = 0usize;
        for b in 0..batch {
            let m = &self.matrices[if self.matrices.len() == 1 { 0 } else { b }];
            valid_lanes = add(valid_lanes, m.valid_lanes()?)?;
        }
        for m in &self.matrices {
            cap(m.stored_lanes(), l.max_elements, "sparse stored lane cap")?;
        }
        Ok(Layer {
            rhs_shape: rhs_shape.to_vec(),
            batch,
            rhs_batch,
            out_shape,
            valid_lanes,
            out_elements,
            rhs_elements,
        })
    }
    fn forward_typed<T: Scalar>(&self, l: &Layer, rhs: &Tensor) -> Result<Tensor> {
        let n = l.out_shape[2];
        let mut out = filled(l.out_elements, T::ZERO)?;
        let rhs = T::vector(rhs)?;
        for &v in &rhs {
            finite(v)?;
        }
        let per_rhs = mul(self.cols, n)?;
        let per_out = mul(self.rows, n)?;
        for b in 0..l.batch {
            let m = &self.matrices[if self.matrices.len() == 1 { 0 } else { b }];
            let base_rhs = if l.rhs_batch == 1 { 0 } else { b * per_rhs };
            let base_out = b * per_out;
            m.visit::<T>(|r, k, _, w| {
                for j in 0..n {
                    let i = base_out + r * n + j;
                    out[i] = finite(out[i] + finite(w * rhs[base_rhs + k * n + j])?)?;
                }
                Ok(())
            })?;
        }
        T::tensor(out, &l.out_shape)
    }
    fn forward(&self, l: &Layer, rhs: &Tensor) -> Result<Tensor> {
        if rhs.dtype() != self.dtype || rhs.shape() != l.rhs_shape {
            return Err(shape("sparse actual RHS shape/dtype differs from plan"));
        }
        match self.dtype {
            DType::F32 => self.forward_typed::<f32>(l, rhs),
            DType::F64 => self.forward_typed::<f64>(l, rhs),
        }
    }
    fn backward_typed<T: Scalar>(
        &self,
        l: &Layer,
        rhs: &Tensor,
        seed: &Tensor,
    ) -> Result<SparseLayerGradient> {
        let n = l.out_shape[2];
        let rhs = T::vector(rhs)?;
        let seed = T::vector(seed)?;
        for &v in rhs.iter().chain(&seed) {
            finite(v)?;
        }
        let mut grad_rhs = filled(l.rhs_elements, T::ZERO)?;
        let mut grad_values = self
            .matrices
            .iter()
            .map(|m| filled(m.stored_lanes(), T::ZERO))
            .collect::<Result<Vec<_>>>()?;
        let per_rhs = mul(self.cols, n)?;
        let per_out = mul(self.rows, n)?;
        for b in 0..l.batch {
            let s = if self.matrices.len() == 1 { 0 } else { b };
            let m = &self.matrices[s];
            let base_rhs = if l.rhs_batch == 1 { 0 } else { b * per_rhs };
            let base_out = b * per_out;
            m.visit::<T>(|r, k, lane, w| {
                let mut dot = T::ZERO;
                for j in 0..n {
                    let dy = seed[base_out + r * n + j];
                    let q = base_rhs + k * n + j;
                    dot = finite(dot + finite(dy * rhs[q])?)?;
                    grad_rhs[q] = finite(grad_rhs[q] + finite(w * dy)?)?;
                }
                grad_values[s][lane] = finite(grad_values[s][lane] + dot)?;
                Ok(())
            })?;
        }
        let value_gradients = grad_values
            .into_iter()
            .zip(&self.matrices)
            .map(|(v, m)| T::tensor(v, &m.gradient_shape()))
            .collect::<Result<Vec<_>>>()?;
        Ok(SparseLayerGradient {
            value_gradients,
            rhs_gradient: T::tensor(grad_rhs, &l.rhs_shape)?,
        })
    }
    fn backward(&self, l: &Layer, rhs: &Tensor, seed: &Tensor) -> Result<SparseLayerGradient> {
        if rhs.dtype() != self.dtype
            || rhs.shape() != l.rhs_shape
            || seed.dtype() != self.dtype
            || seed.shape() != l.out_shape
        {
            return Err(shape("sparse VJP shape/dtype mismatch"));
        }
        match self.dtype {
            DType::F32 => self.backward_typed::<f32>(l, rhs, seed),
            DType::F64 => self.backward_typed::<f64>(l, rhs, seed),
        }
    }
}
pub struct SparseLayerGradient {
    /// One exact stored-pattern gradient per matrix. CSR shape [nnz];
    /// BSR shape [blocks, block_rows, block_cols]. Tail padding is zero.
    pub value_gradients: Vec<Tensor>,
    pub rhs_gradient: Tensor,
}
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct SparsePlanStats {
    pub layers: usize,
    pub retained_sparse_bytes: usize,
    pub equivalent_dense_weight_bytes: usize,
    pub forward_scalar_work: usize,
    pub backward_scalar_work: usize,
    /// Conservative native logical payload allocation bounds (counts copies,
    /// activation tape, output gradients, and retained weights). Not RSS or
    /// real accelerator memory measurements.
    pub forward_logical_byte_bound: usize,
    pub training_logical_byte_bound: usize,
}
pub struct SparseGraphExecution {
    pub output: Tensor,
    pub executed_layers: usize,
    pub stats: SparsePlanStats,
}
pub struct SparseGraphGradients {
    pub output: Tensor,
    pub input_gradient: Tensor,
    pub layer_value_gradients: Vec<Vec<Tensor>>,
    pub executed_forward_layers: usize,
    pub executed_backward_layers: usize,
    pub stats: SparsePlanStats,
}
/// A reusable checked native sparse matmul chain. Concrete sparse patterns
/// are owned by the plan, never converted to a dense left operand. Forward
/// executes each native product and reverse accumulates original stored-lane
/// gradients and dense RHS gradients, including shared batch reductions.
pub struct SparseGraphPlan {
    layers: Vec<SparseBatch>,
    plans: Vec<Layer>,
    input_shape: Vec<usize>,
    dtype: DType,
    stats: SparsePlanStats,
    budget: SparseBudget,
}
impl SparseGraphPlan {
    pub fn new(
        layers: Vec<SparseBatch>,
        input_shape: Vec<usize>,
        dtype: DType,
        budget: SparseBudget,
    ) -> Result<Self> {
        if layers.is_empty() {
            return Err(shape("sparse graph requires at least one layer"));
        }
        cap(layers.len(), budget.max_layers, "sparse graph layer cap")?;
        let initial = extent(&input_shape, &budget)?;
        let mut current = input_shape.clone();
        let mut plans = reserved(layers.len())?;
        let (
            mut retained,
            mut dense,
            mut forward,
            mut backward,
            mut activation_bytes,
            mut grad_bytes,
            mut peak_tmp,
        ) = (0, 0, 0, 0, mul(initial, width(dtype))?, 0, 0);
        for layer in &layers {
            if layer.dtype != dtype {
                return Err(shape("sparse graph mixed dtype forbidden"));
            }
            let p = layer.plan(&current, &budget)?;
            // No dense left product cost. Count every native stored structural
            // multiply-add and every input/output visit.
            let contractions = mul(p.valid_lanes, p.out_shape[2])?;
            forward = add(
                forward,
                add(
                    add(mul(contractions, 2)?, p.valid_lanes)?,
                    add(p.rhs_elements, p.out_elements)?,
                )?,
            )?;
            backward = add(
                backward,
                add(
                    add(mul(contractions, 4)?, p.valid_lanes)?,
                    add(p.rhs_elements, p.out_elements)?,
                )?,
            )?;
            retained = add(retained, layer.retained_storage_bytes()?)?;
            dense = add(dense, layer.dense_equivalent_bytes()?)?;
            let rhs = mul(p.rhs_elements, width(dtype))?;
            let output = mul(p.out_elements, width(dtype))?;
            activation_bytes = add(activation_bytes, output)?;
            let val_grad = layer
                .matrices
                .iter()
                .try_fold(0, |s, m| add(s, mul(m.stored_lanes(), width(dtype))?))?;
            grad_bytes = add(grad_bytes, val_grad)?;
            // Forward native temporary RHS copy + native output allocation;
            // graph's caller holds the previous activation while dispatching.
            peak_tmp = peak_tmp.max(add(mul(rhs, 2)?, output)?);
            current = p.out_shape.to_vec();
            plans.push(p);
        }
        cap(forward, budget.max_scalar_work, "sparse forward work cap")?;
        let forward_logical_byte_bound =
            add(add(retained, peak_tmp)?, mul(initial, width(dtype))?)?;
        cap(
            forward_logical_byte_bound,
            budget.max_resident_logical_bytes,
            "sparse graph forward byte cap",
        )?;
        // Retained native activations, all pattern gradients, and worst
        // temporary RHS/seed copies + previous/new gradient while backpropagating.
        let largest_dense = plans
            .iter()
            .try_fold(mul(initial, width(dtype))?, |max, p| {
                Ok::<_, Error>(max.max(mul(p.rhs_elements.max(p.out_elements), width(dtype))?))
            })?;
        let training_logical_byte_bound = add(
            add(add(retained, activation_bytes)?, grad_bytes)?,
            mul(largest_dense, 5)?,
        )?;
        let stats = SparsePlanStats {
            layers: layers.len(),
            retained_sparse_bytes: retained,
            equivalent_dense_weight_bytes: dense,
            forward_scalar_work: forward,
            backward_scalar_work: backward,
            forward_logical_byte_bound,
            training_logical_byte_bound,
        };
        Ok(Self {
            layers,
            plans,
            input_shape,
            dtype,
            stats,
            budget,
        })
    }
    pub fn stats(&self) -> SparsePlanStats {
        self.stats
    }
    pub fn output_shape(&self) -> [usize; 3] {
        self.plans.last().unwrap().out_shape
    }
    fn check_input(&self, x: &Tensor) -> Result<()> {
        if x.dtype() != self.dtype || x.shape() != self.input_shape {
            Err(shape("sparse graph actual input shape/dtype mismatch"))
        } else {
            Ok(())
        }
    }
    pub fn execute(&self, input: &Tensor) -> Result<SparseGraphExecution> {
        self.check_input(input)?;
        let mut value = input.clone();
        for (layer, p) in self.layers.iter().zip(&self.plans) {
            value = layer.forward(p, &value)?;
        }
        Ok(SparseGraphExecution {
            output: value,
            executed_layers: self.layers.len(),
            stats: self.stats,
        })
    }
    pub fn execute_with_vjp(&self, input: &Tensor, seed: &Tensor) -> Result<SparseGraphGradients> {
        self.check_input(input)?;
        if seed.dtype() != self.dtype || seed.shape() != self.output_shape() {
            return Err(shape("sparse graph output cotangent metadata mismatch"));
        }
        cap(
            add(
                self.stats.forward_scalar_work,
                self.stats.backward_scalar_work,
            )?,
            self.budget.max_scalar_work,
            "sparse graph training work cap",
        )?;
        cap(
            self.stats.training_logical_byte_bound,
            self.budget.max_resident_logical_bytes,
            "sparse graph training byte cap",
        )?;
        let mut tape = reserved(add(self.layers.len(), 1)?)?;
        tape.push(input.clone());
        for (layer, p) in self.layers.iter().zip(&self.plans) {
            tape.push(layer.forward(p, tape.last().expect("input retained"))?);
        }
        let output = tape.pop().expect("computed output");
        let mut gradient = seed.clone();
        let mut layers = reserved(self.layers.len())?;
        for i in (0..self.layers.len()).rev() {
            let next = self.layers[i].backward(&self.plans[i], &tape[i], &gradient)?;
            gradient = next.rhs_gradient;
            layers.push(next.value_gradients);
        }
        layers.reverse();
        Ok(SparseGraphGradients {
            output,
            input_gradient: gradient,
            layer_value_gradients: layers,
            executed_forward_layers: self.layers.len(),
            executed_backward_layers: self.layers.len(),
            stats: self.stats,
        })
    }
}
