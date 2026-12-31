//! Versioned, bounded binary training checkpoint. The format is data-only:
//! fixed little-endian integers, explicit tags, UTF-8 names, and raw IEEE
//! tensor elements. No arbitrary code execution or object deserialization.

use crate::model::{linear_names, Parameter};
use crate::optimizer::Optimizer;
use crate::{Activation, LayerSpec, OptimizerConfig, SeededRng, Sequential, Trainer};
use aixr_autograd::{AdamWConfig, AdamWState};
use aixr_core::{DType, Error, Layout, Result, Tensor, MAX_RANK};
use std::ffi::OsString;
use std::fs::{self, File, OpenOptions};
use std::io::{self, Read, Write};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};

const MAGIC: &[u8; 8] = b"AIXRNN01";
const VERSION: u16 = 1;
const HEADER: usize = 8 + 2 + 8 + 8;
static TEMP_NONCE: AtomicU64 = AtomicU64::new(0);

/// Explicit resource limits checked before decoding variable-sized data,
/// allocating tensor storage or reconstructing model topology.
#[derive(Debug, Clone, Copy)]
pub struct CheckpointLimits {
    pub max_file_bytes: usize,
    pub max_layers: usize,
    pub max_parameters: usize,
    pub max_tensor_elements: usize,
    pub max_axis: usize,
    pub max_rank: usize,
    pub max_name_bytes: usize,
}
impl Default for CheckpointLimits {
    fn default() -> Self {
        Self {
            max_file_bytes: 128 * 1024 * 1024,
            max_layers: 4096,
            max_parameters: 8192,
            max_tensor_elements: 16 * 1024 * 1024,
            max_axis: 16 * 1024 * 1024,
            max_rank: MAX_RANK,
            max_name_bytes: 256,
        }
    }
}
impl CheckpointLimits {
    fn check_dimension(self, n: usize) -> Result<()> {
        if n > self.max_axis {
            return Err(Error::Bounds(
                "checkpoint dimension exceeds configured limit".into(),
            ));
        }
        Ok(())
    }
    fn check_shape(self, shape: &[usize]) -> Result<usize> {
        if shape.len() > self.max_rank.min(MAX_RANK) {
            return Err(Error::Bounds(
                "checkpoint rank exceeds configured limit".into(),
            ));
        }
        for &dim in shape {
            self.check_dimension(dim)?;
        }
        let n = Layout::checked_numel(shape)?;
        if n > self.max_tensor_elements {
            return Err(Error::Bounds(
                "checkpoint tensor exceeds element limit".into(),
            ));
        }
        Ok(n)
    }
}

fn fail(message: impl Into<String>) -> Error {
    Error::InvalidArgument(message.into())
}
fn io_error(context: &str, error: io::Error) -> Error {
    fail(format!("checkpoint {context}: {error}"))
}

/// FNV-1a 64-bit checksum for accidental corruption detection; it is not
/// cryptographic authentication and must not be used as a trust signature.
fn checksum(bytes: &[u8]) -> u64 {
    let mut h = 0xcbf2_9ce4_8422_2325u64;
    for &b in bytes {
        h ^= u64::from(b);
        h = h.wrapping_mul(0x100_0000_01b3);
    }
    h
}

struct Encoder {
    bytes: Vec<u8>,
    limit: usize,
}
impl Encoder {
    fn new(limit: usize) -> Self {
        Self {
            bytes: Vec::new(),
            limit,
        }
    }
    fn append(&mut self, bytes: &[u8]) -> Result<()> {
        let len = self
            .bytes
            .len()
            .checked_add(bytes.len())
            .ok_or(Error::Overflow)?;
        if len > self.limit {
            return Err(Error::Bounds("checkpoint exceeds file bound".into()));
        }
        self.bytes
            .try_reserve(bytes.len())
            .map_err(|_| Error::Allocation("checkpoint encoded bytes".into()))?;
        self.bytes.extend_from_slice(bytes);
        Ok(())
    }
    fn u8(&mut self, v: u8) -> Result<()> {
        self.append(&[v])
    }
    fn u64(&mut self, v: u64) -> Result<()> {
        self.append(&v.to_le_bytes())
    }
    fn usize(&mut self, v: usize) -> Result<()> {
        self.u64(u64::try_from(v).map_err(|_| Error::Overflow)?)
    }
    fn f64(&mut self, v: f64) -> Result<()> {
        self.append(&v.to_bits().to_le_bytes())
    }
    fn boolean(&mut self, v: bool) -> Result<()> {
        self.u8(u8::from(v))
    }
    fn string(&mut self, s: &str, limits: CheckpointLimits) -> Result<()> {
        if s.len() > limits.max_name_bytes {
            return Err(Error::Bounds("checkpoint name exceeds limit".into()));
        }
        self.usize(s.len())?;
        self.append(s.as_bytes())
    }
    fn dtype(&mut self, dtype: DType) -> Result<()> {
        self.u8(match dtype {
            DType::F32 => 1,
            DType::F64 => 2,
        })
    }
    fn tensor(&mut self, t: &Tensor, limits: CheckpointLimits) -> Result<()> {
        let n = limits.check_shape(t.shape())?;
        let byte_count = n
            .checked_mul(t.dtype().size_bytes())
            .ok_or(Error::Overflow)?;
        if byte_count > self.limit.saturating_sub(self.bytes.len()) {
            return Err(Error::Bounds(
                "checkpoint tensor bytes exceed remaining file limit".into(),
            ));
        }
        self.dtype(t.dtype())?;
        self.usize(t.rank())?;
        for &dim in t.shape() {
            self.usize(dim)?;
        }
        match t.dtype() {
            DType::F32 => {
                for x in t.to_vec_f32()? {
                    self.append(&x.to_bits().to_le_bytes())?;
                }
            }
            DType::F64 => {
                for x in t.to_vec_f64()? {
                    self.f64(x)?;
                }
            }
        }
        Ok(())
    }
}

struct Decoder<'a> {
    bytes: &'a [u8],
    position: usize,
}
impl<'a> Decoder<'a> {
    fn new(bytes: &'a [u8]) -> Self {
        Self { bytes, position: 0 }
    }
    fn remaining(&self) -> usize {
        self.bytes.len() - self.position
    }
    fn take(&mut self, n: usize) -> Result<&'a [u8]> {
        let end = self.position.checked_add(n).ok_or(Error::Overflow)?;
        let data = self
            .bytes
            .get(self.position..end)
            .ok_or_else(|| fail("truncated checkpoint payload"))?;
        self.position = end;
        Ok(data)
    }
    fn u8(&mut self) -> Result<u8> {
        Ok(self.take(1)?[0])
    }
    fn u64(&mut self) -> Result<u64> {
        let bytes: [u8; 8] = self
            .take(8)?
            .try_into()
            .map_err(|_| fail("truncated u64"))?;
        Ok(u64::from_le_bytes(bytes))
    }
    fn usize(&mut self) -> Result<usize> {
        usize::try_from(self.u64()?).map_err(|_| Error::Overflow)
    }
    fn f64(&mut self) -> Result<f64> {
        Ok(f64::from_bits(self.u64()?))
    }
    fn boolean(&mut self) -> Result<bool> {
        match self.u8()? {
            0 => Ok(false),
            1 => Ok(true),
            _ => Err(fail("invalid boolean tag")),
        }
    }
    fn dtype(&mut self) -> Result<DType> {
        match self.u8()? {
            1 => Ok(DType::F32),
            2 => Ok(DType::F64),
            _ => Err(Error::DType("unknown checkpoint dtype tag".into())),
        }
    }
    fn string(&mut self, limits: CheckpointLimits) -> Result<String> {
        let n = self.usize()?;
        if n > limits.max_name_bytes {
            return Err(Error::Bounds("checkpoint name exceeds limit".into()));
        }
        let data = self.take(n)?;
        let s =
            std::str::from_utf8(data).map_err(|_| fail("checkpoint name is not valid UTF-8"))?;
        if s.is_empty() {
            return Err(fail("checkpoint name must not be empty"));
        }
        Ok(s.to_owned())
    }
    fn tensor(&mut self, limits: CheckpointLimits) -> Result<Tensor> {
        let dtype = self.dtype()?;
        let rank = self.usize()?;
        if rank > limits.max_rank.min(MAX_RANK) {
            return Err(Error::Bounds(
                "checkpoint rank exceeds configured limit".into(),
            ));
        }
        let mut shape = Vec::new();
        shape
            .try_reserve_exact(rank)
            .map_err(|_| Error::Allocation("checkpoint tensor shape".into()))?;
        for _ in 0..rank {
            shape.push(self.usize()?);
        }
        let n = limits.check_shape(&shape)?;
        let byte_count = n.checked_mul(dtype.size_bytes()).ok_or(Error::Overflow)?;
        // Establish all file bounds before allocating potentially large data.
        let raw = self.take(byte_count)?;
        match dtype {
            DType::F32 => {
                let mut values = Vec::new();
                values
                    .try_reserve_exact(n)
                    .map_err(|_| Error::Allocation("checkpoint F32 tensor".into()))?;
                for &chunk in raw.as_chunks::<4>().0 {
                    let bits = u32::from_le_bytes(chunk);
                    values.push(f32::from_bits(bits));
                }
                Tensor::from_f32(values, &shape)
            }
            DType::F64 => {
                let mut values = Vec::new();
                values
                    .try_reserve_exact(n)
                    .map_err(|_| Error::Allocation("checkpoint F64 tensor".into()))?;
                for &chunk in raw.as_chunks::<8>().0 {
                    let bits = u64::from_le_bytes(chunk);
                    values.push(f64::from_bits(bits));
                }
                Tensor::from_f64(values, &shape)
            }
        }
    }
}

fn encode_config(e: &mut Encoder, c: OptimizerConfig) -> Result<()> {
    match c {
        OptimizerConfig::Sgd {
            learning_rate,
            weight_decay,
        } => {
            e.u8(1)?;
            e.f64(learning_rate)?;
            e.f64(weight_decay)
        }
        OptimizerConfig::AdamW(c) => {
            e.u8(2)?;
            e.f64(c.learning_rate)?;
            e.f64(c.beta1)?;
            e.f64(c.beta2)?;
            e.f64(c.epsilon)?;
            e.f64(c.weight_decay)
        }
    }
}
fn decode_config(d: &mut Decoder<'_>) -> Result<OptimizerConfig> {
    match d.u8()? {
        1 => Ok(OptimizerConfig::Sgd {
            learning_rate: d.f64()?,
            weight_decay: d.f64()?,
        }),
        2 => Ok(OptimizerConfig::AdamW(AdamWConfig {
            learning_rate: d.f64()?,
            beta1: d.f64()?,
            beta2: d.f64()?,
            epsilon: d.f64()?,
            weight_decay: d.f64()?,
        })),
        _ => Err(fail("unknown optimizer tag")),
    }
}

fn activation_tag(a: Activation) -> u8 {
    match a {
        Activation::Relu => 1,
        Activation::Tanh => 2,
        Activation::Sigmoid => 3,
        Activation::Silu => 4,
    }
}
fn decode_activation(d: &mut Decoder<'_>) -> Result<Activation> {
    match d.u8()? {
        1 => Ok(Activation::Relu),
        2 => Ok(Activation::Tanh),
        3 => Ok(Activation::Sigmoid),
        4 => Ok(Activation::Silu),
        _ => Err(fail("unknown activation tag")),
    }
}

/// Compute expected parameter descriptors directly from layer metadata.
/// This validates architectural sizes before any parameter tensor is read.
fn expected_parameters(
    input: usize,
    specs: &[LayerSpec],
    limits: CheckpointLimits,
) -> Result<Vec<(String, Vec<usize>)>> {
    limits.check_dimension(input)?;
    if input == 0 {
        return Err(Error::Shape(
            "checkpoint input feature count is zero".into(),
        ));
    }
    let mut in_features = input;
    let mut expected = Vec::new();
    for (i, spec) in specs.iter().enumerate() {
        match spec {
            LayerSpec::Linear {
                output_features,
                bias,
            } => {
                let out = *output_features;
                if out == 0 {
                    return Err(Error::Shape("checkpoint linear output is zero".into()));
                }
                let dims = vec![in_features, out];
                limits.check_shape(&dims)?;
                let names = linear_names(i, *bias);
                let count = expected
                    .len()
                    .checked_add(names.len())
                    .ok_or(Error::Overflow)?;
                if count > limits.max_parameters {
                    return Err(Error::Bounds(
                        "checkpoint parameter count exceeds limit".into(),
                    ));
                }
                expected
                    .try_reserve_exact(names.len())
                    .map_err(|_| Error::Allocation("checkpoint parameter descriptors".into()))?;
                expected.push((names[0].clone(), dims));
                if *bias {
                    limits.check_shape(&[out])?;
                    expected.push((names[1].clone(), vec![out]));
                }
                in_features = out;
            }
            LayerSpec::Activation(_) => {}
            LayerSpec::Dropout { probability } => {
                if !probability.is_finite() || !(0.0..1.0).contains(probability) {
                    return Err(fail("checkpoint dropout probability outside [0,1)"));
                }
            }
        }
    }
    Ok(expected)
}

fn encode_payload(trainer: &Trainer, limits: CheckpointLimits) -> Result<Vec<u8>> {
    let max_payload = limits
        .max_file_bytes
        .checked_sub(HEADER)
        .ok_or_else(|| Error::Bounds("file limit smaller than checkpoint header".into()))?;
    let model = &trainer.model;
    if model.layers().len() > limits.max_layers {
        return Err(Error::Bounds("checkpoint layer count exceeds limit".into()));
    }
    let expected = expected_parameters(model.input_features(), model.layers(), limits)?;
    if expected.len() != model.parameters().len()
        || trainer.optimizer.states.len() != expected.len()
    {
        return Err(Error::Shape(
            "model/optimizer parameter count mismatch".into(),
        ));
    }
    let mut e = Encoder::new(max_payload);
    e.dtype(model.dtype())?;
    e.usize(model.input_features())?;
    e.u64(model.init_rng.state())?;
    e.u64(trainer.rng.state())?;
    e.u64(trainer.step)?;
    e.u64(trainer.epochs)?;
    encode_config(&mut e, trainer.optimizer.config)?;
    e.usize(model.layers().len())?;
    for spec in model.layers() {
        match spec {
            LayerSpec::Linear {
                output_features,
                bias,
            } => {
                e.u8(1)?;
                e.usize(*output_features)?;
                e.boolean(*bias)?;
            }
            LayerSpec::Activation(a) => {
                e.u8(2)?;
                e.u8(activation_tag(*a))?;
            }
            LayerSpec::Dropout { probability } => {
                e.u8(3)?;
                e.f64(*probability)?;
            }
        }
    }
    e.usize(expected.len())?;
    for (p, (name, shape)) in model.parameters().ordered().iter().zip(&expected) {
        if p.name() != name || p.value().shape() != shape || p.value().dtype() != model.dtype() {
            return Err(Error::Shape("model parameter descriptor mismatch".into()));
        }
        e.string(p.name(), limits)?;
        e.boolean(p.trainable())?;
        e.tensor(p.value(), limits)?;
    }
    e.usize(trainer.optimizer.states.len())?;
    for state in &trainer.optimizer.states {
        match state {
            None => e.u8(0)?,
            Some(state) => {
                if state.step_count() > trainer.step {
                    return Err(fail("optimizer parameter step exceeds trainer step"));
                }
                e.u8(1)?;
                e.u64(state.step_count())?;
                e.tensor(state.first_moment(), limits)?;
                e.tensor(state.second_moment(), limits)?;
            }
        }
    }
    Ok(e.bytes)
}

fn decode_payload(payload: &[u8], limits: CheckpointLimits) -> Result<Trainer> {
    let mut d = Decoder::new(payload);
    let dtype = d.dtype()?;
    let input = d.usize()?;
    limits.check_dimension(input)?;
    let init_rng = d.u64()?;
    let train_rng = d.u64()?;
    let step = d.u64()?;
    let epochs = d.u64()?;
    if epochs > step {
        return Err(fail("checkpoint epochs exceed completed training steps"));
    }
    let config = decode_config(&mut d)?;
    config.validate(dtype)?;
    let layers = d.usize()?;
    if layers > limits.max_layers || layers > d.remaining() {
        return Err(Error::Bounds(
            "checkpoint layer count exceeds bounds".into(),
        ));
    }
    let mut specs = Vec::new();
    specs
        .try_reserve_exact(layers)
        .map_err(|_| Error::Allocation("checkpoint layer specs".into()))?;
    for _ in 0..layers {
        specs.push(match d.u8()? {
            1 => LayerSpec::Linear {
                output_features: d.usize()?,
                bias: d.boolean()?,
            },
            2 => LayerSpec::Activation(decode_activation(&mut d)?),
            3 => LayerSpec::Dropout {
                probability: d.f64()?,
            },
            _ => return Err(fail("unknown layer tag")),
        });
    }
    let expected = expected_parameters(input, &specs, limits)?;
    let count = d.usize()?;
    if count != expected.len() || count > limits.max_parameters {
        return Err(Error::Shape(
            "checkpoint parameter count differs from layer topology".into(),
        ));
    }
    let mut params = Vec::new();
    params
        .try_reserve_exact(count)
        .map_err(|_| Error::Allocation("checkpoint parameters".into()))?;
    for (name, shape) in &expected {
        let loaded_name = d.string(limits)?;
        if loaded_name != *name {
            return Err(fail(format!(
                "checkpoint ordered parameter {loaded_name} should be {name}"
            )));
        }
        let trainable = d.boolean()?;
        let value = d.tensor(limits)?;
        if value.dtype() != dtype || value.shape() != shape {
            return Err(Error::Shape(format!(
                "checkpoint parameter {name} shape/dtype mismatch"
            )));
        }
        params.push(Parameter::from_parts(loaded_name, value, trainable));
    }
    let model = Sequential::from_parts(input, dtype, init_rng, specs, params)?;
    let state_count = d.usize()?;
    if state_count != count {
        return Err(Error::Shape(
            "checkpoint optimizer state count mismatch".into(),
        ));
    }
    let mut states = Vec::new();
    states
        .try_reserve_exact(count)
        .map_err(|_| Error::Allocation("checkpoint optimizer slots".into()))?;
    for p in model.parameters().ordered() {
        let tag = d.u8()?;
        match (config, tag) {
            (OptimizerConfig::Sgd { .. }, 0) => states.push(None),
            (OptimizerConfig::AdamW(_), 1) => {
                let local_step = d.u64()?;
                if local_step > step {
                    return Err(fail("optimizer parameter step exceeds trainer step"));
                }
                let m = d.tensor(limits)?;
                let v = d.tensor(limits)?;
                crate::model::validate_same(p.value(), &m)?;
                crate::model::validate_same(p.value(), &v)?;
                states.push(Some(AdamWState::from_parts(m, v, local_step)?));
            }
            _ => {
                return Err(fail(
                    "optimizer state tag differs from configured optimizer",
                ))
            }
        }
    }
    if d.remaining() != 0 {
        return Err(fail("unexpected bytes after checkpoint payload"));
    }
    let optimizer = Optimizer::from_states(config, states, model.parameters(), dtype)?;
    Ok(Trainer {
        model,
        optimizer,
        rng: SeededRng::from_state(train_rng),
        step,
        epochs,
    })
}

fn read_u64(bytes: &[u8]) -> Result<u64> {
    Ok(u64::from_le_bytes(
        bytes
            .try_into()
            .map_err(|_| fail("truncated checkpoint header"))?,
    ))
}

impl Trainer {
    pub fn to_checkpoint_bytes(&self, limits: CheckpointLimits) -> Result<Vec<u8>> {
        let payload = encode_payload(self, limits)?;
        let mut file = Encoder::new(limits.max_file_bytes);
        file.append(MAGIC)?;
        file.append(&VERSION.to_le_bytes())?;
        file.usize(payload.len())?;
        file.u64(checksum(&payload))?;
        file.append(&payload)?;
        Ok(file.bytes)
    }

    pub fn from_checkpoint_bytes(bytes: &[u8], limits: CheckpointLimits) -> Result<Self> {
        if bytes.len() > limits.max_file_bytes {
            return Err(Error::Bounds(
                "checkpoint exceeds configured file size".into(),
            ));
        }
        if bytes.len() < HEADER {
            return Err(fail("truncated checkpoint header"));
        }
        if &bytes[..8] != MAGIC {
            return Err(fail("invalid checkpoint magic"));
        }
        let version = u16::from_le_bytes(
            bytes[8..10]
                .try_into()
                .map_err(|_| fail("truncated version"))?,
        );
        if version != VERSION {
            return Err(Error::Unsupported(format!("checkpoint version {version}")));
        }
        let payload_len =
            usize::try_from(read_u64(&bytes[10..18])?).map_err(|_| Error::Overflow)?;
        if payload_len != bytes.len() - HEADER {
            return Err(fail("checkpoint payload length mismatch"));
        }
        let payload = &bytes[HEADER..];
        if checksum(payload) != read_u64(&bytes[18..26])? {
            return Err(fail("checkpoint checksum mismatch"));
        }
        decode_payload(payload, limits)
    }

    /// Write and synchronize a uniquely created temporary file in the same
    /// directory, then atomically rename it onto the target. On write or
    /// rename failure the temporary file is removed and the old target is
    /// retained. Directory fsync is attempted on Unix; persistence through
    /// sudden power loss remains dependent on the filesystem/OS.
    pub fn save_checkpoint(&self, path: impl AsRef<Path>) -> Result<()> {
        self.save_checkpoint_with_limits(path, CheckpointLimits::default())
    }

    pub fn save_checkpoint_with_limits(
        &self,
        path: impl AsRef<Path>,
        limits: CheckpointLimits,
    ) -> Result<()> {
        let bytes = self.to_checkpoint_bytes(limits)?;
        atomic_write(path.as_ref(), &bytes)
    }

    pub fn load_checkpoint(path: impl AsRef<Path>) -> Result<Self> {
        Self::load_checkpoint_with_limits(path, CheckpointLimits::default())
    }

    pub fn load_checkpoint_with_limits(
        path: impl AsRef<Path>,
        limits: CheckpointLimits,
    ) -> Result<Self> {
        let bytes = read_bounded(path.as_ref(), limits.max_file_bytes)?;
        Self::from_checkpoint_bytes(&bytes, limits)
    }
}

fn parent_dir(path: &Path) -> &Path {
    path.parent()
        .filter(|p| !p.as_os_str().is_empty())
        .unwrap_or_else(|| Path::new("."))
}

fn temporary_file(path: &Path) -> Result<(PathBuf, File)> {
    let name = path
        .file_name()
        .ok_or_else(|| fail("checkpoint path requires a filename"))?;
    for _ in 0..32 {
        let nonce = TEMP_NONCE.fetch_add(1, Ordering::Relaxed);
        let mut temporary = OsString::from(".");
        temporary.push(name);
        temporary.push(format!(".aixrnn.{}.{}.tmp", std::process::id(), nonce));
        let temporary = parent_dir(path).join(temporary);
        match OpenOptions::new()
            .write(true)
            .create_new(true)
            .open(&temporary)
        {
            Ok(file) => return Ok((temporary, file)),
            Err(e) if e.kind() == io::ErrorKind::AlreadyExists => continue,
            Err(e) => return Err(io_error("temporary file creation", e)),
        }
    }
    Err(fail("could not choose a unique checkpoint temporary file"))
}
fn atomic_write(path: &Path, bytes: &[u8]) -> Result<()> {
    let (temporary, mut file) = temporary_file(path)?;
    let write = file.write_all(bytes).and_then(|_| file.sync_all());
    drop(file);
    if let Err(e) = write {
        let _ = fs::remove_file(&temporary);
        return Err(io_error("write", e));
    }
    if let Err(e) = fs::rename(&temporary, path) {
        let _ = fs::remove_file(&temporary);
        return Err(io_error("atomic rename", e));
    }
    #[cfg(unix)]
    {
        // Directory sync is best effort after the visible atomic commit.
        // The completed rename cannot be rolled back safely if it fails.
        if let Ok(directory) = File::open(parent_dir(path)) {
            let _ = directory.sync_all();
        }
    }
    Ok(())
}
fn read_bounded(path: &Path, limit: usize) -> Result<Vec<u8>> {
    let mut file = File::open(path).map_err(|e| io_error("open", e))?;
    let size = usize::try_from(file.metadata().map_err(|e| io_error("metadata", e))?.len())
        .map_err(|_| Error::Overflow)?;
    if size > limit {
        return Err(Error::Bounds(
            "checkpoint file exceeds configured limit".into(),
        ));
    }
    let mut bytes = Vec::new();
    bytes
        .try_reserve_exact(size)
        .map_err(|_| Error::Allocation("checkpoint input buffer".into()))?;
    let mut chunk = [0u8; 8192];
    loop {
        let n = file.read(&mut chunk).map_err(|e| io_error("read", e))?;
        if n == 0 {
            break;
        }
        let total = bytes.len().checked_add(n).ok_or(Error::Overflow)?;
        if total > limit {
            return Err(Error::Bounds(
                "checkpoint grew beyond configured limit".into(),
            ));
        }
        bytes
            .try_reserve(n)
            .map_err(|_| Error::Allocation("checkpoint growing input buffer".into()))?;
        bytes.extend_from_slice(&chunk[..n]);
    }
    Ok(bytes)
}
