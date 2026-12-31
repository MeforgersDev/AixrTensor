//! Versioned deterministic, bounded parameter and optimizer checkpoint.
//! All tensor shapes/types and canonical parameter order come from a
//! caller-compiled graph; the checkpoint never controls tensor allocation
//! extents. FNV identifies accidental corruption, not authentication.
use super::*;

const MAGIC: &[u8; 8] = b"AXACCUM1";
const HEADER: usize = 88;
const CHECKSUM: usize = 8;

fn hash(bytes: &[u8]) -> u64 {
    bytes.iter().fold(0xcbf29ce484222325, |h, b| {
        (h ^ u64::from(*b)).wrapping_mul(0x100000001b3)
    })
}

fn checkpoint_len(plan: &GraphGrad, optimizer: GraphOptimizer) -> Result<usize> {
    let mut bytes = checked_add(HEADER, CHECKSUM)?;
    for id in plan.trainable_ids() {
        let info = &plan.validated.values[id];
        let size = checked_mul(info.elements, info.dtype.byte_size())?;
        bytes = checked_add(bytes, size)?;
        if matches!(optimizer, GraphOptimizer::AdamW(_)) {
            bytes = checked_add(bytes, checked_add(8, checked_mul(size, 2)?)?)?;
        }
    }
    if bytes > plan.limits.max_checkpoint_bytes {
        return Err(Error::Limit("accumulation checkpoint bytes"));
    }
    Ok(bytes)
}
fn write_u64(out: &mut Vec<u8>, value: u64) {
    out.extend_from_slice(&value.to_le_bytes());
}
fn write_scalar(out: &mut Vec<u8>, dtype: FloatType, value: f64) -> Result<()> {
    let value = dtype.round(value);
    if !value.is_finite() {
        return Err(Error::NonFinite("checkpoint value".into()));
    }
    match dtype {
        FloatType::F32 => out.extend_from_slice(&(value as f32).to_le_bytes()),
        FloatType::F64 => out.extend_from_slice(&value.to_le_bytes()),
    }
    Ok(())
}
fn write_tensor(out: &mut Vec<u8>, tensor: &Tensor) -> Result<()> {
    match tensor.dtype() {
        DType::F32 => {
            let slice = tensor
                .as_f32_slice()?
                .ok_or_else(|| invalid("noncontiguous optimizer state"))?;
            for &v in slice {
                write_scalar(out, FloatType::F32, f64::from(v))?;
            }
        }
        DType::F64 => {
            let slice = tensor
                .as_f64_slice()?
                .ok_or_else(|| invalid("noncontiguous optimizer state"))?;
            for &v in slice {
                write_scalar(out, FloatType::F64, v)?;
            }
        }
    }
    Ok(())
}

struct Reader<'a> {
    bytes: &'a [u8],
    offset: usize,
}
impl<'a> Reader<'a> {
    fn take(&mut self, count: usize) -> Result<&'a [u8]> {
        let end = checked_add(self.offset, count)?;
        let value = self
            .bytes
            .get(self.offset..end)
            .ok_or(Error::Corrupt("truncated accumulation checkpoint"))?;
        self.offset = end;
        Ok(value)
    }
    fn u64(&mut self) -> Result<u64> {
        Ok(u64::from_le_bytes(
            self.take(8)?.try_into().expect("8 checked bytes"),
        ))
    }
    fn f64(&mut self) -> Result<f64> {
        let value = f64::from_bits(self.u64()?);
        if !value.is_finite() {
            return Err(Error::Corrupt("nonfinite checkpoint hyperparameter"));
        }
        Ok(value)
    }
    fn scalar(&mut self, dtype: FloatType) -> Result<f64> {
        let value = match dtype {
            FloatType::F32 => f64::from(f32::from_le_bytes(
                self.take(4)?.try_into().expect("4 checked bytes"),
            )),
            FloatType::F64 => f64::from_bits(self.u64()?),
        };
        if !value.is_finite() {
            return Err(Error::Corrupt("nonfinite checkpoint tensor"));
        }
        Ok(value)
    }
    fn parameter(&mut self, info: &aixr_graph::validate::ValueInfo) -> Result<TensorData> {
        let mut data = reserve(info.elements)?;
        for _ in 0..info.elements {
            data.push(Scalar::from_value(self.scalar(info.dtype)?));
        }
        Ok(TensorData {
            shape: info.shape.clone(),
            dtype: info.dtype,
            data,
        })
    }
    fn tensor(&mut self, info: &aixr_graph::validate::ValueInfo) -> Result<Tensor> {
        Ok(match info.dtype {
            FloatType::F32 => {
                let mut data = reserve(info.elements)?;
                for _ in 0..info.elements {
                    data.push(self.scalar(info.dtype)? as f32);
                }
                Tensor::from_f32(data, &info.shape)?
            }
            FloatType::F64 => {
                let mut data = reserve(info.elements)?;
                for _ in 0..info.elements {
                    data.push(self.scalar(info.dtype)?);
                }
                Tensor::from_f64(data, &info.shape)?
            }
        })
    }
}

impl AccumulatingTrainer {
    /// Canonical little-endian state. Checkpoints contain the current
    /// committed step, parameter data and optimizer hyperparameters,
    /// per-parameter AdamW step counters and moments, with the graph and
    /// trainable-ID fingerprint. No feed, Tape or executable code is saved.
    pub fn to_bytes(&self) -> Result<Vec<u8>> {
        let length = checkpoint_len(&self.plan, self.config.optimizer)?;
        let mut out = reserve(length)?;
        out.extend_from_slice(MAGIC);
        write_u64(&mut out, self.plan.fingerprint);
        write_u64(&mut out, self.steps);
        let (tag, lr, decay, b1, b2, eps) = match self.config.optimizer {
            GraphOptimizer::Sgd(c) => (0, c.learning_rate, c.weight_decay, 0., 0., 0.),
            GraphOptimizer::AdamW(c) => (
                1,
                c.learning_rate,
                c.weight_decay,
                c.beta1,
                c.beta2,
                c.epsilon,
            ),
        };
        write_u64(&mut out, tag);
        for v in [lr, decay, b1, b2, eps] {
            write_u64(&mut out, v.to_bits());
        }
        write_u64(&mut out, u64::from(self.config.clip_global_norm.is_some()));
        write_u64(
            &mut out,
            self.config.clip_global_norm.unwrap_or(0.).to_bits(),
        );
        debug_assert_eq!(out.len(), HEADER);
        for id in self.plan.trainable_ids() {
            let param = &self.parameters[id];
            for scalar in &param.data {
                write_scalar(&mut out, param.dtype, scalar.value())?;
            }
            if let OptimizerState::AdamW(states) = &self.optimizer {
                let state = &states[id];
                write_u64(&mut out, state.step_count());
                write_tensor(&mut out, state.first_moment())?;
                write_tensor(&mut out, state.second_moment())?;
            }
        }
        let checksum = hash(&out);
        write_u64(&mut out, checksum);
        if out.len() != length {
            return Err(invalid("accumulation checkpoint internal length mismatch"));
        }
        Ok(out)
    }

    /// Restores only state defined by the compiled graph. The caller's
    /// current limits are authoritative; serialized state cannot relax
    /// them. Validate total record length before allocating parameters or
    /// optimizer tensors. FNV is not a cryptographic trust boundary.
    pub fn from_bytes(plan: GraphGrad, bytes: &[u8], limits: AccumulationLimits) -> Result<Self> {
        if bytes.len() > plan.limits.max_checkpoint_bytes {
            return Err(Error::Limit("accumulation checkpoint bytes"));
        }
        if bytes.len() < HEADER + CHECKSUM {
            return Err(Error::Corrupt("accumulation checkpoint size"));
        }
        let end = bytes.len() - CHECKSUM;
        let checksum = u64::from_le_bytes(bytes[end..].try_into().expect("eight bytes"));
        if hash(&bytes[..end]) != checksum {
            return Err(Error::Corrupt("accumulation checkpoint checksum"));
        }
        let mut r = Reader {
            bytes: &bytes[..end],
            offset: 0,
        };
        if r.take(8)? != MAGIC || r.u64()? != plan.fingerprint {
            return Err(Error::Corrupt("accumulation checkpoint graph or version"));
        }
        let steps = r.u64()?;
        if steps > plan.limits.max_steps {
            return Err(Error::Limit("training steps"));
        }
        let tag = r.u64()?;
        let learning_rate = r.f64()?;
        let weight_decay = r.f64()?;
        let beta1 = r.f64()?;
        let beta2 = r.f64()?;
        let epsilon = r.f64()?;
        let optimizer = match tag {
            0 if [beta1, beta2, epsilon].iter().all(|v| v.to_bits() == 0) => {
                GraphOptimizer::Sgd(SgdConfig {
                    learning_rate,
                    weight_decay,
                })
            }
            1 => GraphOptimizer::AdamW(AdamWConfig {
                learning_rate,
                weight_decay,
                beta1,
                beta2,
                epsilon,
            }),
            _ => return Err(Error::Corrupt("accumulation checkpoint optimizer")),
        };
        let clip_tag = r.u64()?;
        let clip = r.f64()?;
        let clip_global_norm = match clip_tag {
            0 if clip.to_bits() == 0 => None,
            1 => Some(clip),
            _ => return Err(Error::Corrupt("accumulation checkpoint clipping")),
        };
        let config = AccumulationConfig {
            optimizer,
            clip_global_norm,
        };
        validate_config(&plan, config, limits)?;
        if checkpoint_len(&plan, optimizer)? != bytes.len() {
            return Err(Error::Corrupt("accumulation checkpoint payload length"));
        }
        let mut parameters = BTreeMap::new();
        let mut states = BTreeMap::new();
        for id in plan.trainable_ids() {
            let info = &plan.validated.values[id];
            let parameter = r.parameter(info)?;
            parameters.insert(id.to_owned(), parameter);
            if let GraphOptimizer::AdamW(config) = optimizer {
                let step = r.u64()?;
                if step > steps {
                    return Err(Error::Corrupt("optimizer counter exceeds logical steps"));
                }
                let m = r.tensor(info)?;
                let v = r.tensor(info)?;
                let state = AdamWState::from_parts(m, v, step)?;
                AdamW::from_state(config, state.clone())?;
                states.insert(id.to_owned(), state);
            }
        }
        if r.offset != end {
            return Err(Error::Corrupt("accumulation checkpoint trailing bytes"));
        }
        plan.validate_parameters(&parameters)?;
        let optimizer = match optimizer {
            GraphOptimizer::Sgd(_) => OptimizerState::Sgd,
            GraphOptimizer::AdamW(_) => OptimizerState::AdamW(states),
        };
        Ok(Self {
            plan,
            parameters,
            config,
            limits,
            optimizer,
            steps,
        })
    }
}
