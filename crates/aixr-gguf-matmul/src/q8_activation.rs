//! Explicit packed Q8_0 activation product, separate from default native F32
//! activations. This is a selectable numerical policy, not an implicit
//! approximation or fallback.
use super::*;
#[path = "q8_fused_simd.rs"]
mod fused_simd;

/// Explicit rounding and accumulation order for packed activations.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Q8ActivationPolicy {
    /// Scalar binary16 scales, ties away and one F32 sum per block.
    ScalarNearestAway,
    /// Nearest-even signed bytes, eight independent four-product F32
    /// fused accumulation lanes and a fixed horizontal reduction.
    /// The numerical order is portable; it does not require AVX2.
    FusedEightLaneNearestEven,
    /// Force portable evaluation of the identical fused arithmetic.
    FusedEightLaneNearestEvenPortable,
}
struct ActivationBlock {
    scale: f32,
    values: [i8; 32],
}
impl ActivationBlock {
    fn encode(row: &[f32; 32], policy: Q8ActivationPolicy) -> Result<Self> {
        let max = row.iter().map(|x| x.abs()).fold(0., f32::max);
        let d = max / 127.;
        let scale = F16::from_f32(d).to_f32();
        if !scale.is_finite() {
            return Err(Error::NonfiniteActivation);
        }
        let values = if scale == 0. {
            [0; 32]
        } else {
            match policy {
                Q8ActivationPolicy::ScalarNearestAway => {
                    let inv = 1. / d;
                    row.map(|x| (x * inv).round().clamp(-127., 127.) as i8)
                }
                Q8ActivationPolicy::FusedEightLaneNearestEven
                | Q8ActivationPolicy::FusedEightLaneNearestEvenPortable => {
                    let inv = 127. / max;
                    row.map(|x| (x * inv).round_ties_even().clamp(-127., 127.) as i8)
                }
            }
        };
        Ok(Self { scale, values })
    }
}
impl Matrix<'_> {
    /// Quantize each activation independently in blocks of 32, using one
    /// binary16 scale and nearest-with-ties-away signed integers. Use exact
    /// signed integer block dot products, then accumulate scaled F32 blocks.
    /// A tile bounds temporary activation memory; encoded weights remain
    /// borrowed throughout. This method supports Q8_0 and Q4_0 signed blocks.
    pub fn matmul_q8_activation(
        &self,
        activation: &[f32],
        batch: usize,
        config: Config,
    ) -> Result<Product> {
        self.matmul_q8_activation_with_policy(
            activation,
            batch,
            config,
            Q8ActivationPolicy::ScalarNearestAway,
        )
    }
    pub fn matmul_q8_activation_with_policy(
        &self,
        activation: &[f32],
        batch: usize,
        config: Config,
        policy: Q8ActivationPolicy,
    ) -> Result<Product> {
        if !matches!(self.dtype, Type::Q8_0 | Type::Q4_0) {
            return Err(Error::UnsupportedActivationPolicy);
        }
        if config.activation_tile == 0 {
            return Err(Error::InvalidTile);
        }
        let inputs = mul(batch, self.cols)?;
        let outputs = mul(batch, self.rows)?;
        let terms = mul(batch, self.elements)?;
        if self.elements > config.limits.max_weight_elements
            || inputs > config.limits.max_activation_elements
            || outputs > config.limits.max_output_elements
            || terms > config.limits.max_multiply_adds
        {
            return Err(Error::Limit("Q8 activation product"));
        }
        if activation.len() != inputs {
            return Err(Error::Length {
                expected: inputs,
                actual: activation.len(),
            });
        }
        if activation.iter().any(|x| !x.is_finite()) {
            return Err(Error::NonfiniteActivation);
        }
        let per_row = self.cols / 32;
        let mut packed = Vec::new();
        packed
            .try_reserve_exact(mul(batch.min(config.activation_tile), per_row)?)
            .map_err(|_| Error::Allocation)?;
        let fused = policy != Q8ActivationPolicy::ScalarNearestAway;
        let use_simd =
            policy == Q8ActivationPolicy::FusedEightLaneNearestEven && fused_simd::available();
        let exact_simd = policy != Q8ActivationPolicy::FusedEightLaneNearestEvenPortable
            && fused_simd::exact_available();
        let block_width = self.dtype.block().1;
        let mut lanes = Vec::new();
        if fused {
            lanes
                .try_reserve_exact(batch.min(config.activation_tile))
                .map_err(|_| Error::Allocation)?;
        }
        let mut output = Vec::new();
        output
            .try_reserve_exact(outputs)
            .map_err(|_| Error::Allocation)?;
        output.resize(outputs, 0.);
        for start in (0..batch).step_by(config.activation_tile) {
            let end = start.saturating_add(config.activation_tile).min(batch);
            packed.clear();
            for block in activation[start * self.cols..end * self.cols]
                .as_chunks::<32>()
                .0
            {
                packed.push(ActivationBlock::encode(block, policy)?);
            }
            for (r, row) in self.bytes.chunks_exact(self.row_bytes).enumerate() {
                if fused {
                    lanes.clear();
                    lanes.resize(end - start, [0f32; 8]);
                }
                for (block_index, w) in row.chunks_exact(block_width).enumerate() {
                    let weight_scale = half([w[0], w[1]]);
                    let codes: [u8; 32] = match self.dtype {
                        Type::Q8_0 => w[2..].try_into().expect("checked Q8 block"),
                        Type::Q4_0 => fused_simd::unpack_q4(
                            w[2..].try_into().expect("checked Q4 block"),
                            exact_simd,
                        ),
                        _ => unreachable!("checked packed activation weight type"),
                    };
                    for b in start..end {
                        let a = &packed[(b - start) * per_row + block_index];
                        let scale = weight_scale * a.scale;
                        match policy {
                            Q8ActivationPolicy::ScalarNearestAway => {
                                let dot = fused_simd::exact_dot(&codes, &a.values, exact_simd);
                                output[b * self.rows + r] += scale * dot as f32;
                            }
                            Q8ActivationPolicy::FusedEightLaneNearestEven
                            | Q8ActivationPolicy::FusedEightLaneNearestEvenPortable => {
                                fused_simd::update(
                                    &mut lanes[b - start],
                                    &codes,
                                    &a.values,
                                    scale,
                                    use_simd,
                                );
                            }
                        }
                    }
                }
                if fused {
                    for b in start..end {
                        let p = lanes[b - start];
                        output[b * self.rows + r] =
                            ((p[0] + p[4]) + (p[2] + p[6])) + ((p[1] + p[5]) + (p[3] + p[7]));
                    }
                }
            }
        }
        if output.iter().any(|x| !x.is_finite()) {
            return Err(Error::NonfiniteOutput);
        }
        Ok(Product {
            values: output,
            stats: Stats {
                shape: [batch, self.rows, self.cols],
                weight_payload_bytes: self.bytes.len(),
                activation_payload_bytes: mul(inputs, 4)?,
                output_payload_bytes: mul(outputs, 4)?,
                dense_f32_weight_equivalent_bytes: mul(self.elements, 4)?,
                scalar_weight_decodes: mul(self.elements, batch.div_ceil(config.activation_tile))?,
                multiply_adds: terms,
            },
        })
    }
}
#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn ties_away_zero_underflow_and_nonfinite_scale() {
        let mut a = [0.; 32];
        a[0] = 127.;
        a[1] = 0.5;
        a[2] = -0.5;
        a[3] = 1.5;
        a[4] = -1.5;
        let x = ActivationBlock::encode(&a, Q8ActivationPolicy::ScalarNearestAway).unwrap();
        assert_eq!(x.scale, 1.);
        assert_eq!(&x.values[..5], &[127, 1, -1, 2, -2]);
        let fused =
            ActivationBlock::encode(&a, Q8ActivationPolicy::FusedEightLaneNearestEven).unwrap();
        assert_eq!(&fused.values[..5], &[127, 0, 0, 2, -2]);
        assert_eq!(
            ActivationBlock::encode(&[0.; 32], Q8ActivationPolicy::ScalarNearestAway)
                .unwrap()
                .values,
            [0; 32]
        );
        assert_eq!(
            ActivationBlock::encode(
                &[f32::MIN_POSITIVE; 32],
                Q8ActivationPolicy::ScalarNearestAway
            )
            .unwrap()
            .scale,
            0.
        );
        assert!(
            ActivationBlock::encode(&[f32::MAX; 32], Q8ActivationPolicy::ScalarNearestAway)
                .is_err()
        );
    }
}
