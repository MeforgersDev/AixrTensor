//! Direct borrowed compact GGUF weight matrix product. Native F32 activation,
//! F32 accumulation in increasing inner-index order. No activation quantization.
use aixr_gguf::{IqGridBlock, KBlock, LowBitBlock, TensorData, Type};
use aixr_precision::{Bf16, F16};
mod activation_panel;
mod q8_activation;
pub use q8_activation::Q8ActivationPolicy;

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum Error {
    Shape,
    Length { expected: usize, actual: usize },
    Overflow,
    Limit(&'static str),
    InvalidTile,
    UnsupportedActivationPolicy,
    NonfiniteWeight,
    InvalidPackedMetadata,
    NonfiniteActivation,
    NonfiniteOutput,
    Allocation,
}
impl std::fmt::Display for Error {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "{self:?}")
    }
}
impl std::error::Error for Error {}
pub type Result<T> = std::result::Result<T, Error>;
fn mul(a: usize, b: usize) -> Result<usize> {
    a.checked_mul(b).ok_or(Error::Overflow)
}

#[derive(Debug, Clone, Copy)]
pub struct Limits {
    pub max_weight_elements: usize,
    pub max_activation_elements: usize,
    pub max_output_elements: usize,
    pub max_multiply_adds: usize,
}
impl Default for Limits {
    fn default() -> Self {
        Self {
            max_weight_elements: 100_000_000,
            max_activation_elements: 10_000_000,
            max_output_elements: 10_000_000,
            max_multiply_adds: 2_000_000_000,
        }
    }
}
#[derive(Debug, Clone, Copy)]
pub struct Config {
    /// Number of independent activation rows per tile. Each weight scalar is
    /// decoded once per tile and used by each activation row; no dense block.
    pub activation_tile: usize,
    pub limits: Limits,
}
impl Default for Config {
    fn default() -> Self {
        Self {
            activation_tile: 8,
            limits: Limits::default(),
        }
    }
}

/// Logical row-major [rows,cols] matrix. GGUF dimensions are [cols,rows].
/// Borrows immutable backing bytes; constructor checks exact size and finite
/// encoded scales/elements. No dense materialization.
#[derive(Debug, Clone, Copy)]
pub struct Matrix<'a> {
    dtype: Type,
    rows: usize,
    cols: usize,
    bytes: &'a [u8],
    elements: usize,
    row_bytes: usize,
}
impl<'a> Matrix<'a> {
    pub fn new(
        dtype: Type,
        rows: usize,
        cols: usize,
        bytes: &'a [u8],
        limits: Limits,
    ) -> Result<Self> {
        if rows == 0 || cols == 0 {
            return Err(Error::Shape);
        }
        let (block, width) = dtype.block();
        if !cols.is_multiple_of(block) {
            return Err(Error::Shape);
        }
        let elements = mul(rows, cols)?;
        if elements > limits.max_weight_elements {
            return Err(Error::Limit("weights"));
        }
        let row_bytes = mul(cols / block, width)?;
        let expected = mul(rows, row_bytes)?;
        if bytes.len() != expected {
            return Err(Error::Length {
                expected,
                actual: bytes.len(),
            });
        }
        // Quantized blocks have finite FP16 scale and bounded integer
        // coefficients, so their decoded F32 products cannot overflow.
        let finite = match dtype {
            Type::F32 => bytes
                .as_chunks::<4>()
                .0
                .iter()
                .all(|b| f32::from_le_bytes(*b).is_finite()),
            Type::F16 => bytes
                .as_chunks::<2>()
                .0
                .iter()
                .all(|b| half(*b).is_finite()),
            Type::Bf16 => bytes
                .as_chunks::<2>()
                .0
                .iter()
                .all(|b| bf16(*b).is_finite()),
            Type::Q4_0 => bytes
                .as_chunks::<18>()
                .0
                .iter()
                .all(|b| half([b[0], b[1]]).is_finite()),
            Type::Q2K | Type::Q3K | Type::Q4K | Type::Q5K | Type::Q6K | Type::Q8K => {
                for block in bytes.chunks_exact(width) {
                    let view =
                        KBlock::new(dtype, block).map_err(|_| Error::InvalidPackedMetadata)?;
                    if !view.has_finite_scales() {
                        return Err(Error::NonfiniteWeight);
                    }
                }
                true
            }
            Type::Iq2Xxs
            | Type::Iq2Xs
            | Type::Iq3Xxs
            | Type::Iq1S
            | Type::Iq3S
            | Type::Iq2S
            | Type::Iq1M => {
                for block in bytes.chunks_exact(width) {
                    let reader =
                        IqGridBlock::new(dtype, block).map_err(|_| Error::InvalidPackedMetadata)?;
                    if !reader.has_finite_scale() {
                        return Err(Error::NonfiniteWeight);
                    }
                }
                true
            }
            Type::Tq1_0 | Type::Tq2_0 | Type::Ptq1_0 | Type::Iq4Nl | Type::Iq4Xs => {
                for block in bytes.chunks_exact(width) {
                    let reader =
                        LowBitBlock::new(dtype, block).map_err(|_| Error::InvalidPackedMetadata)?;
                    if !reader.has_finite_scale() {
                        return Err(Error::NonfiniteWeight);
                    }
                }
                true
            }
            Type::Q8_0 => bytes
                .as_chunks::<34>()
                .0
                .iter()
                .all(|b| half([b[0], b[1]]).is_finite()),
        };
        if !finite {
            return Err(Error::NonfiniteWeight);
        }
        Ok(Self {
            dtype,
            rows,
            cols,
            bytes,
            elements,
            row_bytes,
        })
    }
    pub fn from_tensor(tensor: &TensorData<'a, '_>, limits: Limits) -> Result<Self> {
        let d = tensor.descriptor();
        let [cols, rows] = d.dimensions.as_slice() else {
            return Err(Error::Shape);
        };
        Self::new(d.dtype, *rows, *cols, tensor.bytes(), limits)
    }
    pub fn shape(&self) -> [usize; 2] {
        [self.rows, self.cols]
    }
    pub fn dtype(&self) -> Type {
        self.dtype
    }
    pub fn bytes(&self) -> &'a [u8] {
        self.bytes
    }
    /// Decode exactly one selected logical row, without materializing any
    /// other weights. Used for compact token embeddings.
    pub fn row(&self, index: usize) -> Result<Vec<f32>> {
        if index >= self.rows {
            return Err(Error::Shape);
        }
        let mut out = Vec::new();
        out.try_reserve_exact(self.cols)
            .map_err(|_| Error::Allocation)?;
        visit_row(
            self.dtype,
            &self.bytes[index * self.row_bytes..(index + 1) * self.row_bytes],
            |_, weight| out.push(weight),
        );
        Ok(out)
    }
    pub fn matmul(&self, activation: &[f32], batch: usize, config: Config) -> Result<Product> {
        if config.activation_tile == 0 {
            return Err(Error::InvalidTile);
        }
        if self.elements > config.limits.max_weight_elements {
            return Err(Error::Limit("weights"));
        }
        let inputs = mul(batch, self.cols)?;
        let outputs = mul(batch, self.rows)?;
        let terms = mul(batch, self.elements)?;
        if inputs > config.limits.max_activation_elements {
            return Err(Error::Limit("activations"));
        }
        if outputs > config.limits.max_output_elements {
            return Err(Error::Limit("outputs"));
        }
        if terms > config.limits.max_multiply_adds {
            return Err(Error::Limit("multiply-adds"));
        }
        if activation.len() != inputs {
            return Err(Error::Length {
                expected: inputs,
                actual: activation.len(),
            });
        }
        if !activation.iter().all(|v| v.is_finite()) {
            return Err(Error::NonfiniteActivation);
        }
        let stats = Stats {
            shape: [batch, self.rows, self.cols],
            weight_payload_bytes: self.bytes.len(),
            activation_payload_bytes: mul(inputs, 4)?,
            output_payload_bytes: mul(outputs, 4)?,
            dense_f32_weight_equivalent_bytes: mul(self.elements, 4)?,
            scalar_weight_decodes: mul(self.elements, batch.div_ceil(config.activation_tile))?,
            multiply_adds: terms,
        };
        let mut output = Vec::new();
        output
            .try_reserve_exact(outputs)
            .map_err(|_| Error::Allocation)?;
        output.resize(outputs, 0.0);
        // A bounded transposed activation panel keeps independent batch
        // lanes contiguous and makes every decoded compact coefficient
        // reusable without strided output updates. Small or oversized
        // tiles use the original allocation-free scalar path.
        let mut panel = activation_panel::ActivationPanel::new(
            self.cols,
            batch.min(config.activation_tile),
            self.rows,
        );
        for tile_start in (0..batch).step_by(config.activation_tile) {
            let tile_end = tile_start.saturating_add(config.activation_tile).min(batch);
            if let Some(p) = panel.as_mut().filter(|_| tile_end - tile_start >= 4) {
                p.product(
                    self,
                    &activation[tile_start * self.cols..tile_end * self.cols],
                    &mut output[tile_start * self.rows..tile_end * self.rows],
                    tile_end - tile_start,
                );
                continue;
            }
            for (r, row) in self.bytes.chunks_exact(self.row_bytes).enumerate() {
                visit_row(self.dtype, row, |col, weight| {
                    for b in tile_start..tile_end {
                        let idx = b * self.rows + r;
                        output[idx] += activation[b * self.cols + col] * weight;
                    }
                });
            }
        }
        if !output.iter().all(|v| v.is_finite()) {
            return Err(Error::NonfiniteOutput);
        }
        Ok(Product {
            values: output,
            stats,
        })
    }
    pub fn matvec(&self, activation: &[f32], config: Config) -> Result<Product> {
        self.matmul(activation, 1, config)
    }
}
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Stats {
    /// [activation batch, weight rows, inner dimension].
    pub shape: [usize; 3],
    pub weight_payload_bytes: usize,
    pub activation_payload_bytes: usize,
    pub output_payload_bytes: usize,
    /// Hypothetical dense F32 weight payload; not allocated by matmul.
    pub dense_f32_weight_equivalent_bytes: usize,
    /// Actual logical decoded scalar count, excluding constructor validation.
    pub scalar_weight_decodes: usize,
    pub multiply_adds: usize,
}
#[derive(Debug, Clone, PartialEq)]
pub struct Product {
    pub values: Vec<f32>,
    pub stats: Stats,
}
fn half(b: [u8; 2]) -> f32 {
    F16::from_bits(u16::from_le_bytes(b)).to_f32()
}
fn bf16(b: [u8; 2]) -> f32 {
    Bf16::from_bits(u16::from_le_bytes(b)).to_f32()
}

/// Visit columns in strictly increasing matrix index, even for packed
/// Q4_0 (all low nibbles then all high nibbles per block).
fn visit_row(dtype: Type, row: &[u8], mut visit: impl FnMut(usize, f32)) {
    match dtype {
        Type::F32 => {
            for (i, b) in row.as_chunks::<4>().0.iter().enumerate() {
                visit(i, f32::from_le_bytes(*b));
            }
        }
        Type::F16 => {
            for (i, b) in row.as_chunks::<2>().0.iter().enumerate() {
                visit(i, half(*b));
            }
        }
        Type::Bf16 => {
            for (i, b) in row.as_chunks::<2>().0.iter().enumerate() {
                visit(i, bf16(*b));
            }
        }
        Type::Q4_0 => {
            for (block, b) in row.as_chunks::<18>().0.iter().enumerate() {
                let scale = half([b[0], b[1]]);
                for (half_index, shift) in [0, 4].into_iter().enumerate() {
                    for (i, &q) in b[2..].iter().enumerate() {
                        let val = i32::from((q >> shift) & 15) - 8;
                        visit(block * 32 + half_index * 16 + i, scale * val as f32);
                    }
                }
            }
        }
        Type::Q2K | Type::Q3K | Type::Q4K | Type::Q5K | Type::Q6K | Type::Q8K => {
            for (block, b) in row.chunks_exact(dtype.block().1).enumerate() {
                let view = KBlock::new(dtype, b).expect("validated matrix layout");
                for (i, weight) in view.values().enumerate() {
                    visit(block * 256 + i, weight);
                }
            }
        }
        Type::Iq2Xxs
        | Type::Iq2Xs
        | Type::Iq3Xxs
        | Type::Iq1S
        | Type::Iq3S
        | Type::Iq2S
        | Type::Iq1M => {
            for (block, b) in row.chunks_exact(dtype.block().1).enumerate() {
                for (i, w) in IqGridBlock::new(dtype, b)
                    .expect("validated matrix")
                    .values()
                    .enumerate()
                {
                    visit(block * 256 + i, w);
                }
            }
        }
        Type::Tq1_0 | Type::Tq2_0 | Type::Ptq1_0 | Type::Iq4Nl | Type::Iq4Xs => {
            for (block, b) in row.chunks_exact(dtype.block().1).enumerate() {
                let reader = LowBitBlock::new(dtype, b).expect("validated matrix");
                for (i, w) in reader.values().enumerate() {
                    visit(block * dtype.block().0 + i, w);
                }
            }
        }
        Type::Q8_0 => {
            for (block, b) in row.as_chunks::<34>().0.iter().enumerate() {
                let scale = half([b[0], b[1]]);
                for (i, &q) in b[2..].iter().enumerate() {
                    visit(block * 32 + i, scale * (q as i8) as f32);
                }
            }
        }
    }
}
