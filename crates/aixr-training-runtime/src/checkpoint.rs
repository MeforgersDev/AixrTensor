//! Data-only bounded little-endian binary format. FNV-1a detects accidental
//! corruption and identifies a supplied dataset; neither is authentication.
use super::*;
use crate::data::{HASH_INIT, hash_bytes};
use aixr_checkpoint_grad::Activation;
use std::{
    fs::{self, File, OpenOptions},
    io::{Read, Write},
    path::{Path, PathBuf},
    sync::atomic::{AtomicU64, Ordering},
};

const MAGIC: &[u8; 8] = b"AXTRAIN1";
const VERSION: u64 = 1;
static NONCE: AtomicU64 = AtomicU64::new(0);

struct Writer {
    bytes: Vec<u8>,
    limit: usize,
}
impl Writer {
    fn bytes(&mut self, v: &[u8]) -> Result<()> {
        if add(self.bytes.len(), v.len())? > self.limit {
            return Err(Error::Limit("checkpoint bytes"));
        }
        self.bytes
            .try_reserve(v.len())
            .map_err(|_| Error::Allocation)?;
        self.bytes.extend_from_slice(v);
        Ok(())
    }
    fn u64(&mut self, v: u64) -> Result<()> {
        self.bytes(&v.to_le_bytes())
    }
    fn usize(&mut self, v: usize) -> Result<()> {
        self.u64(u64::try_from(v).map_err(|_| Error::Overflow)?)
    }
    fn f64(&mut self, v: f64) -> Result<()> {
        if !v.is_finite() {
            return Err(Error::NonFinite("checkpoint scalar"));
        }
        self.u64(v.to_bits())
    }
    fn tensor(&mut self, t: &Tensor) -> Result<()> {
        // Shape is derived from the validated layer metadata; no redundant
        // tensor sizes that could disagree with the architecture.
        for x in t.to_vec_f64()? {
            self.f64(x)?;
        }
        Ok(())
    }
    fn moment(&mut self, state: &AdamWState) -> Result<()> {
        self.u64(state.step_count())?;
        self.tensor(state.first_moment())?;
        self.tensor(state.second_moment())
    }
}
struct Reader<'a> {
    bytes: &'a [u8],
    at: usize,
}
impl<'a> Reader<'a> {
    fn bytes(&mut self, n: usize) -> Result<&'a [u8]> {
        let end = add(self.at, n)?;
        let v = self
            .bytes
            .get(self.at..end)
            .ok_or(Error::Corrupt("truncated record"))?;
        self.at = end;
        Ok(v)
    }
    fn u64(&mut self) -> Result<u64> {
        Ok(u64::from_le_bytes(
            self.bytes(8)?.try_into().expect("eight bytes"),
        ))
    }
    fn usize(&mut self) -> Result<usize> {
        usize::try_from(self.u64()?).map_err(|_| Error::Overflow)
    }
    fn f64(&mut self) -> Result<f64> {
        let x = f64::from_bits(self.u64()?);
        if !x.is_finite() {
            return Err(Error::Corrupt("nonfinite scalar"));
        }
        Ok(x)
    }
    fn boolean(&mut self) -> Result<bool> {
        match self.u64()? {
            0 => Ok(false),
            1 => Ok(true),
            _ => Err(Error::Corrupt("boolean tag")),
        }
    }
    fn tensor(&mut self, shape: &[usize], elements: usize) -> Result<Tensor> {
        let bytes = self.bytes(mul(elements, 8)?)?;
        let mut values = reserve(elements)?;
        for pair in bytes.as_chunks::<8>().0 {
            let x = f64::from_bits(u64::from_le_bytes(*pair));
            if !x.is_finite() {
                return Err(Error::Corrupt("nonfinite tensor"));
            }
            values.push(x);
        }
        Ok(Tensor::from_f64(values, shape)?)
    }
    fn moment(&mut self, shape: &[usize], elements: usize, steps: u64) -> Result<AdamWState> {
        if self.u64()? != steps {
            return Err(Error::Corrupt("AdamW step counters differ"));
        }
        let m = self.tensor(shape, elements)?;
        let v = self.tensor(shape, elements)?;
        Ok(AdamWState::from_parts(m, v, steps)?)
    }
}
fn encode_config(w: &mut Writer, c: Config) -> Result<()> {
    w.usize(c.batch_size)?;
    w.usize(c.micro_batch_size)?;
    w.u64(u64::from(c.shuffle))?;
    w.usize(match c.checkpoint_policy {
        CheckpointPolicy::SaveAll => 0,
        CheckpointPolicy::Every(n) => n,
    })?;
    match c.optimizer {
        OptimizerConfig::Sgd {
            learning_rate,
            weight_decay,
        } => {
            w.u64(0)?;
            w.f64(learning_rate)?;
            w.f64(weight_decay)?;
        }
        OptimizerConfig::AdamW(c) => {
            w.u64(1)?;
            for v in [c.learning_rate, c.beta1, c.beta2, c.epsilon, c.weight_decay] {
                w.f64(v)?;
            }
        }
    }
    w.u64(u64::from(c.clip_global_norm.is_some()))?;
    if let Some(v) = c.clip_global_norm {
        w.f64(v)?;
    }
    Ok(())
}
fn decode_config(r: &mut Reader<'_>) -> Result<Config> {
    let batch_size = r.usize()?;
    let micro_batch_size = r.usize()?;
    let shuffle = r.boolean()?;
    let checkpoint_policy = match r.usize()? {
        0 => CheckpointPolicy::SaveAll,
        n => CheckpointPolicy::Every(n),
    };
    let optimizer = match r.u64()? {
        0 => OptimizerConfig::Sgd {
            learning_rate: r.f64()?,
            weight_decay: r.f64()?,
        },
        1 => OptimizerConfig::AdamW(AdamWConfig {
            learning_rate: r.f64()?,
            beta1: r.f64()?,
            beta2: r.f64()?,
            epsilon: r.f64()?,
            weight_decay: r.f64()?,
        }),
        _ => return Err(Error::Corrupt("optimizer tag")),
    };
    let clip_global_norm = if r.boolean()? { Some(r.f64()?) } else { None };
    Ok(Config {
        batch_size,
        micro_batch_size,
        shuffle,
        checkpoint_policy,
        optimizer,
        clip_global_norm,
    })
}
fn activation_tag(a: Activation) -> u64 {
    match a {
        Activation::Identity => 0,
        Activation::Tanh => 1,
        Activation::Relu => 2,
        Activation::Sigmoid => 3,
        Activation::Silu => 4,
    }
}
fn decode_activation(t: u64) -> Result<Activation> {
    Ok(match t {
        0 => Activation::Identity,
        1 => Activation::Tanh,
        2 => Activation::Relu,
        3 => Activation::Sigmoid,
        4 => Activation::Silu,
        _ => return Err(Error::Corrupt("activation tag")),
    })
}
fn validate_sampler(
    rows: usize,
    config: Config,
    steps: u64,
    epoch: u64,
    cursor: usize,
    order: &[usize],
    limits: Limits,
) -> Result<()> {
    if config.batch_size == 0
        || config.micro_batch_size == 0
        || config.micro_batch_size > config.batch_size
        || config.batch_size > limits.max_batch_rows
        || config.batch_size.div_ceil(config.micro_batch_size) > limits.max_micro_batches
    {
        return Err(Error::Corrupt("batch configuration"));
    }
    if rows == 0
        || cursor >= rows
        || !cursor.is_multiple_of(config.batch_size)
        || order.len() != rows
        || steps > limits.max_steps
    {
        return Err(Error::Corrupt("sampler counters"));
    }
    let batches = u64::try_from(rows.div_ceil(config.batch_size)).map_err(|_| Error::Overflow)?;
    let in_epoch = u64::try_from(cursor / config.batch_size).map_err(|_| Error::Overflow)?;
    if epoch
        .checked_mul(batches)
        .and_then(|n| n.checked_add(in_epoch))
        != Some(steps)
    {
        return Err(Error::Corrupt("inconsistent epoch/step/cursor"));
    }
    let mut seen = reserve(rows)?;
    seen.resize(rows, false);
    for (position, &index) in order.iter().enumerate() {
        if index >= rows || seen[index] || (!config.shuffle && index != position) {
            return Err(Error::Corrupt("sampler order"));
        }
        seen[index] = true;
    }
    Ok(())
}
impl Session {
    /// Save architecture, parameters, optimizer config + moments, exact
    /// RNG state and current permutation/cursor. Dataset values are excluded.
    pub fn to_bytes(&self) -> Result<Vec<u8>> {
        let mut w = Writer {
            bytes: Vec::new(),
            limit: self.limits.max_checkpoint_bytes,
        };
        w.bytes(MAGIC)?;
        w.u64(VERSION)?;
        w.u64(self.dataset.fingerprint())?;
        w.usize(self.dataset.rows())?;
        w.usize(self.dataset.input_width())?;
        w.usize(self.dataset.output_width())?;
        encode_config(&mut w, self.config)?;
        w.u64(self.epoch)?;
        w.u64(self.steps)?;
        w.usize(self.cursor)?;
        w.u64(self.rng.state())?;
        for &index in &self.order {
            w.usize(index)?;
        }
        w.usize(self.model.layers().len())?;
        for (i, l) in self.model.layers().iter().enumerate() {
            w.usize(l.input_width())?;
            w.usize(l.output_width())?;
            w.u64(activation_tag(l.activation()))?;
            w.tensor(l.weight())?;
            w.tensor(l.bias())?;
            if let OptimizerState::AdamW(states) = &self.optimizer {
                w.moment(&states[i][0])?;
                w.moment(&states[i][1])?;
            }
        }
        let checksum = hash_bytes(HASH_INIT, &w.bytes);
        w.u64(checksum)?;
        Ok(w.bytes)
    }
    /// Load under caller-provided limits, never trusting allocation sizes
    /// from serialized metadata. The dataset fingerprint is a non-cryptographic
    /// consistency check, not an adversarial identity or signature.
    pub fn from_bytes(bytes: &[u8], dataset: Dataset, limits: Limits) -> Result<Self> {
        if bytes.len() > limits.max_checkpoint_bytes {
            return Err(Error::Limit("checkpoint bytes"));
        }
        dataset.validate(limits)?;
        let end = bytes
            .len()
            .checked_sub(8)
            .ok_or(Error::Corrupt("missing checksum"))?;
        let body = &bytes[..end];
        let checksum = u64::from_le_bytes(bytes[end..].try_into().expect("eight bytes"));
        if hash_bytes(HASH_INIT, body) != checksum {
            return Err(Error::Corrupt("checksum"));
        }
        let mut r = Reader { bytes: body, at: 0 };
        if r.bytes(MAGIC.len())? != MAGIC || r.u64()? != VERSION {
            return Err(Error::Corrupt("magic/version"));
        }
        if r.u64()? != dataset.fingerprint()
            || r.usize()? != dataset.rows()
            || r.usize()? != dataset.input_width()
            || r.usize()? != dataset.output_width()
        {
            return Err(Error::Corrupt("dataset mismatch"));
        }
        let config = decode_config(&mut r)?;
        let epoch = r.u64()?;
        let steps = r.u64()?;
        let cursor = r.usize()?;
        let rng = SeededRng::from_state(r.u64()?);
        let mut order = reserve(dataset.rows())?;
        for _ in 0..dataset.rows() {
            order.push(r.usize()?);
        }
        validate_sampler(dataset.rows(), config, steps, epoch, cursor, &order, limits)?;
        let count = r.usize()?;
        if count == 0 || count > limits.replay.max_layers {
            return Err(Error::Limit("checkpoint layers"));
        }
        let mut layers = reserve(count)?;
        let mut states = reserve(count)?;
        let mut total = 0;
        let mut expect_input = dataset.input_width();
        for _ in 0..count {
            let i = r.usize()?;
            let o = r.usize()?;
            let act = decode_activation(r.u64()?)?;
            if i != expect_input || o == 0 {
                return Err(Error::Corrupt("layer widths"));
            }
            let n = mul(i, o)?;
            total = add(total, add(n, o)?)?;
            if n > limits.replay.max_tensor_elements
                || o > limits.replay.max_tensor_elements
                || total > limits.replay.max_parameter_elements
            {
                return Err(Error::Limit("checkpoint parameters"));
            }
            let w = r.tensor(&[i, o], n)?;
            let b = r.tensor(&[o], o)?;
            if let OptimizerConfig::AdamW(c) = config.optimizer {
                let w = r.moment(&[i, o], n, steps)?;
                let b = r.moment(&[o], o, steps)?;
                AdamW::from_state(c, w.clone())?;
                AdamW::from_state(c, b.clone())?;
                states.push([w, b]);
            }
            layers.push(DenseLayer::new(w, b, act)?);
            expect_input = o;
        }
        if r.at != body.len() {
            return Err(Error::Corrupt("trailing checkpoint data"));
        }
        let model = Sequential::new(layers)?;
        validate(&model, &dataset, config, limits)?;
        let optimizer = match config.optimizer {
            OptimizerConfig::Sgd { .. } => OptimizerState::new(&model, config.optimizer)?,
            OptimizerConfig::AdamW(_) => OptimizerState::AdamW(states),
        };
        Ok(Self {
            model,
            dataset,
            config,
            limits,
            optimizer,
            rng,
            order,
            cursor,
            epoch,
            steps,
        })
    }

    /// Atomic replacement with a unique, create-new temporary file in the
    /// destination directory. Syncs file contents before rename. This does
    /// not promise filesystem crash durability (directory fsync omitted).
    pub fn save(&self, path: impl AsRef<Path>) -> Result<()> {
        let path = path.as_ref();
        let bytes = self.to_bytes()?;
        let filename = path
            .file_name()
            .ok_or(Error::Invalid("checkpoint filename"))?;
        let parent = path.parent().unwrap_or(Path::new("."));
        let mut tmp: PathBuf = parent.into();
        let mut name = filename.to_os_string();
        name.push(format!(
            ".tmp-{}-{}",
            std::process::id(),
            NONCE.fetch_add(1, Ordering::Relaxed)
        ));
        tmp.push(name);
        let mut file = OpenOptions::new().write(true).create_new(true).open(&tmp)?;
        let result = (|| -> Result<()> {
            file.write_all(&bytes)?;
            file.sync_all()?;
            drop(file);
            fs::rename(&tmp, path)?;
            Ok(())
        })();
        if result.is_err() {
            let _ = fs::remove_file(&tmp);
        }
        result
    }
    pub fn load(path: impl AsRef<Path>, dataset: Dataset, limits: Limits) -> Result<Self> {
        let file = File::open(path)?;
        let limit = u64::try_from(limits.max_checkpoint_bytes).map_err(|_| Error::Overflow)?;
        if file.metadata()?.len() > limit {
            return Err(Error::Limit("checkpoint file bytes"));
        }
        let mut bytes = Vec::new();
        let mut reader = file.take(limit.checked_add(1).ok_or(Error::Overflow)?);
        // read_to_end's allocation is bounded by take; reject growth beyond
        // the caller's limit even if the file was replaced while reading.
        reader.read_to_end(&mut bytes)?;
        if bytes.len() > limits.max_checkpoint_bytes {
            return Err(Error::Limit("checkpoint file bytes"));
        }
        Self::from_bytes(&bytes, dataset, limits)
    }
}
