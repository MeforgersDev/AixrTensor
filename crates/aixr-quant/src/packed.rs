use crate::layout::Layout;
use crate::{filled, reserved, Granularity, QuantError, QuantFormat, Result};
use aixr_core::{DType, Tensor};

/// An immutable validated packed block. Its byte slice contains exactly the
/// encoded values in this block plus, for odd Q4 blocks, one zero padding
/// nibble. The returned scale is applied uniformly to every code.
#[derive(Debug, Clone, Copy)]
pub struct BlockView<'a> {
    format: QuantFormat,
    bytes: &'a [u8],
    scale: f32,
    len: usize,
}
impl<'a> BlockView<'a> {
    pub fn format(&self) -> QuantFormat {
        self.format
    }
    pub fn len(&self) -> usize {
        self.len
    }
    pub fn is_empty(&self) -> bool {
        self.len == 0
    }
    pub fn scale(&self) -> f32 {
        self.scale
    }
    pub fn packed_bytes(&self) -> &'a [u8] {
        self.bytes
    }
    pub fn code(&self, index: usize) -> Result<i8> {
        if index >= self.len {
            return Err(QuantError::IndexOutOfBounds);
        }
        Ok(self.code_unchecked(index))
    }
    pub fn value_f64(&self, index: usize) -> Result<f64> {
        Ok(f64::from(self.code(index)?) * f64::from(self.scale))
    }
    pub(crate) fn code_unchecked(&self, index: usize) -> i8 {
        self.format.read(self.bytes, index)
    }
}

/// Canonical symmetric quantized tensor storage. All fields remain private
/// so subsequent kernels can rely on checked layout, payload and scale
/// invariants.
#[derive(Debug, Clone, PartialEq)]
pub struct PackedWeights {
    pub(crate) format: QuantFormat,
    pub(crate) granularity: Granularity,
    pub(crate) layout: Layout,
    pub(crate) scales: Vec<f32>,
    pub(crate) payload: Vec<u8>,
}

/// Choose the smallest representable positive F32 scale at or above the
/// ideal endpoint scale. If ideal underflows even in F64, the smallest
/// positive F32 subnormal is still a valid (if coarse) scale.
fn scale_up(maximum: f64, max_code: i8, row: usize, block: usize) -> Result<f32> {
    if maximum == 0.0 {
        return Ok(0.0);
    }
    let requested = maximum / f64::from(max_code);
    let mut scale = requested as f32;
    if scale == 0.0 {
        scale = f32::from_bits(1);
    } else if f64::from(scale) * f64::from(max_code) < maximum {
        // Positive finite F32 bit patterns are monotonically ordered.
        scale = f32::from_bits(scale.to_bits() + 1);
    }
    if !scale.is_finite() || scale <= 0.0 {
        return Err(QuantError::ScaleOutOfRange { row, block });
    }
    Ok(scale)
}

impl PackedWeights {
    /// Quantize values in logical row-major order. Reject NaN, ±Inf and
    /// blocks needing an unrepresentable F32 scale. Rounding is nearest
    /// with exact halfway cases away from zero. The endpoint scale is
    /// rounded upward, and quantization error is bounded by about half a
    /// scale unit per element (subject to floating-point arithmetic).
    pub fn quantize(input: &Tensor, format: QuantFormat, granularity: Granularity) -> Result<Self> {
        let layout = Layout::new(input.shape(), format, granularity)?;
        let values = input.to_vec_f64()?;
        Self::quantize_values(&values, format, granularity, layout)
    }

    /// Quantize a native F64 slice whose shape describes logical row-major
    /// values. There is no intermediate dense tensor conversion.
    pub fn quantize_f64(
        values: &[f64],
        shape: &[usize],
        format: QuantFormat,
        granularity: Granularity,
    ) -> Result<Self> {
        let layout = Layout::new(shape, format, granularity)?;
        Self::quantize_values(values, format, granularity, layout)
    }

    fn quantize_values(
        values: &[f64],
        format: QuantFormat,
        granularity: Granularity,
        layout: Layout,
    ) -> Result<Self> {
        if values.len() != layout.elements {
            return Err(QuantError::CountMismatch {
                field: "dense input",
                expected: layout.elements,
                actual: values.len(),
            });
        }
        if let Some(index) = values.iter().position(|x| !x.is_finite()) {
            return Err(QuantError::NonFiniteInput { index });
        }
        let mut scales = reserved(layout.scale_count)?;
        let mut payload = filled(layout.payload_bytes, 0u8)?;
        if layout.scale_count != 0 {
            let qmax = format.max_code();
            for row in 0..layout.rows {
                let row_start = row * layout.columns;
                for block in 0..layout.blocks_per_row {
                    let start = row_start + layout.block_start(block);
                    let end = start + layout.block_len(block);
                    let lane = &values[start..end];
                    let max_abs = lane.iter().fold(0.0f64, |m, x| m.max(x.abs()));
                    let scale = scale_up(max_abs, qmax, row, block)?;
                    scales.push(scale);
                    if scale == 0.0 {
                        continue;
                    }
                    let bytes = &mut payload[layout.block_bytes(format, row, block)];
                    for (i, &x) in lane.iter().enumerate() {
                        let q = (x / f64::from(scale))
                            .round()
                            .clamp(f64::from(-qmax), f64::from(qmax))
                            as i8;
                        format.write(bytes, i, q);
                    }
                }
            }
        }
        // Construction uses the same validator as external packed inputs.
        Self::from_validated_parts(format, granularity, layout, scales, payload)
    }

    /// Import canonical caller-supplied packed bytes/scales. Counts, scales,
    /// unused codes, zero-block invariants and odd-nibble padding are checked
    /// before exposing a usable PackedWeights handle.
    pub fn from_packed(
        shape: &[usize],
        format: QuantFormat,
        granularity: Granularity,
        scales: Vec<f32>,
        payload: Vec<u8>,
    ) -> Result<Self> {
        let layout = Layout::new(shape, format, granularity)?;
        Self::from_validated_parts(format, granularity, layout, scales, payload)
    }

    pub(crate) fn from_validated_parts(
        format: QuantFormat,
        granularity: Granularity,
        layout: Layout,
        scales: Vec<f32>,
        payload: Vec<u8>,
    ) -> Result<Self> {
        if scales.len() != layout.scale_count {
            return Err(QuantError::CountMismatch {
                field: "scales",
                expected: layout.scale_count,
                actual: scales.len(),
            });
        }
        if payload.len() != layout.payload_bytes {
            return Err(QuantError::CountMismatch {
                field: "packed payload",
                expected: layout.payload_bytes,
                actual: payload.len(),
            });
        }
        if layout.scale_count != 0 {
            for row in 0..layout.rows {
                for block in 0..layout.blocks_per_row {
                    let scale = scales[layout.scale_index(row, block)];
                    if !scale.is_finite() || scale.is_sign_negative() {
                        return Err(QuantError::InvalidScale { row, block });
                    }
                    let bytes = &payload[layout.block_bytes(format, row, block)];
                    let len = layout.block_len(block);
                    if format == QuantFormat::Q4
                        && len % 2 == 1
                        && bytes[bytes.len() - 1] & 0xf0 != 0
                    {
                        return Err(QuantError::NonzeroPadding { row, block });
                    }
                    for i in 0..len {
                        let code = format.read(bytes, i);
                        let column = layout.block_start(block) + i;
                        if !format.valid_code(code) {
                            return Err(QuantError::InvalidCode { row, column, code });
                        }
                        if scale == 0.0 && code != 0 {
                            return Err(QuantError::NonzeroCodeInZeroBlock { row, column });
                        }
                    }
                }
            }
        }
        Ok(Self {
            format,
            granularity,
            layout,
            scales,
            payload,
        })
    }

    pub fn shape(&self) -> &[usize] {
        &self.layout.shape
    }
    pub fn format(&self) -> QuantFormat {
        self.format
    }
    pub fn granularity(&self) -> Granularity {
        self.granularity
    }
    pub fn rows(&self) -> usize {
        self.layout.rows
    }
    pub fn columns(&self) -> usize {
        self.layout.columns
    }
    pub fn numel(&self) -> usize {
        self.layout.elements
    }
    pub fn is_empty(&self) -> bool {
        self.numel() == 0
    }
    pub fn block_size(&self) -> usize {
        self.layout.block_size
    }
    pub fn blocks_per_row(&self) -> usize {
        self.layout.blocks_per_row
    }
    pub fn scales(&self) -> &[f32] {
        &self.scales
    }
    pub fn packed_bytes(&self) -> &[u8] {
        &self.payload
    }

    pub fn block(&self, row: usize, block: usize) -> Result<BlockView<'_>> {
        self.layout.check_block(row, block)?;
        Ok(self.block_unchecked(row, block))
    }
    pub(crate) fn block_unchecked(&self, row: usize, block: usize) -> BlockView<'_> {
        BlockView {
            format: self.format,
            bytes: &self.payload[self.layout.block_bytes(self.format, row, block)],
            scale: self.scales[self.layout.scale_index(row, block)],
            len: self.layout.block_len(block),
        }
    }
    pub fn code(&self, row: usize, column: usize) -> Result<i8> {
        self.layout.check_index(row, column)?;
        let block = column / self.layout.block_size;
        let local = column % self.layout.block_size;
        self.block_unchecked(row, block).code(local)
    }
    pub fn value_f64(&self, row: usize, column: usize) -> Result<f64> {
        self.layout.check_index(row, column)?;
        self.value_f64_unchecked(row, column)
    }
    pub(crate) fn value_f64_unchecked(&self, row: usize, column: usize) -> Result<f64> {
        let block = column / self.layout.block_size;
        let local = column % self.layout.block_size;
        self.block_unchecked(row, block).value_f64(local)
    }

    /// Reference dequantization for validation, inspection and generic
    /// dense operators. F64 decode computes scale*code in F64. F32 decode
    /// rejects a code/scale combination outside finite F32 range.
    pub fn dequantize(&self, dtype: DType) -> Result<Tensor> {
        match dtype {
            DType::F64 => {
                let mut values = reserved(self.numel())?;
                if self.layout.scale_count != 0 {
                    for row in 0..self.rows() {
                        for block in 0..self.blocks_per_row() {
                            let view = self.block_unchecked(row, block);
                            for i in 0..view.len() {
                                values.push(
                                    f64::from(view.scale()) * f64::from(view.code_unchecked(i)),
                                );
                            }
                        }
                    }
                }
                Ok(Tensor::from_f64(values, self.shape())?)
            }
            DType::F32 => {
                let mut values = reserved(self.numel())?;
                if self.layout.scale_count != 0 {
                    for row in 0..self.rows() {
                        for block in 0..self.blocks_per_row() {
                            let view = self.block_unchecked(row, block);
                            for i in 0..view.len() {
                                let y = view.scale() * f32::from(view.code_unchecked(i));
                                if !y.is_finite() {
                                    return Err(QuantError::UnsupportedPrecision(
                                        "decoded weight exceeds finite F32 range".into(),
                                    ));
                                }
                                values.push(y);
                            }
                        }
                    }
                }
                Ok(Tensor::from_f32(values, self.shape())?)
            }
        }
    }
}
