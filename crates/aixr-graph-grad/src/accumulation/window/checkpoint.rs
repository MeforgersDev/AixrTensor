//! Exact little-endian incremental-window checkpoint. Caller supplies the
//! compiled graph and configuration; canonical group bytes must match.
//! Allocation dimensions derive only from the validated plan. A corruption
//! checksum detects accidental damage (not authentication).
use super::*;

const MAGIC: &[u8; 8] = b"AXWIN001";
fn hash(bytes: &[u8]) -> u64 {
    bytes.iter().fold(0xcbf29ce484222325, |h, b| {
        (h ^ u64::from(*b)).wrapping_mul(0x100000001b3)
    })
}
struct Writer {
    bytes: Vec<u8>,
    cap: usize,
}
impl Writer {
    fn new(cap: usize) -> Self {
        Self {
            bytes: Vec::new(),
            cap,
        }
    }
    fn add(&mut self, bytes: &[u8]) -> Result<()> {
        if checked_add(self.bytes.len(), bytes.len())? > self.cap {
            return Err(Error::Limit("window checkpoint bytes"));
        }
        self.bytes
            .try_reserve(bytes.len())
            .map_err(|_| Error::Allocation)?;
        self.bytes.extend_from_slice(bytes);
        Ok(())
    }
    fn u64(&mut self, v: u64) -> Result<()> {
        self.add(&v.to_le_bytes())
    }
    fn usize(&mut self, v: usize) -> Result<()> {
        self.u64(u64::try_from(v).map_err(|_| Error::Overflow)?)
    }
    fn f64(&mut self, v: f64) -> Result<()> {
        if !v.is_finite() {
            return Err(Error::NonFinite("checkpoint number".into()));
        }
        self.u64(v.to_bits())
    }
    fn string(&mut self, v: &str) -> Result<()> {
        self.usize(v.len())?;
        self.add(v.as_bytes())
    }
    fn flag(&mut self, v: bool) -> Result<()> {
        self.add(&[u8::from(v)])
    }
    fn tensor(&mut self, t: &Tensor) -> Result<()> {
        for v in t.to_vec_f64()? {
            if !v.is_finite() {
                return Err(Error::NonFinite("checkpoint tensor".into()));
            }
            match t.dtype() {
                DType::F32 => self.add(&(v as f32).to_le_bytes())?,
                DType::F64 => self.f64(v)?,
            }
        }
        Ok(())
    }
    fn optional(&mut self, t: Option<&Tensor>) -> Result<()> {
        self.flag(t.is_some())?;
        if let Some(t) = t {
            self.tensor(t)?;
        }
        Ok(())
    }
}
struct Reader<'a> {
    bytes: &'a [u8],
    offset: usize,
}
impl Reader<'_> {
    fn take(&mut self, n: usize) -> Result<&[u8]> {
        let e = checked_add(self.offset, n)?;
        let b = self
            .bytes
            .get(self.offset..e)
            .ok_or(Error::Corrupt("truncated window checkpoint"))?;
        self.offset = e;
        Ok(b)
    }
    fn u64(&mut self) -> Result<u64> {
        Ok(u64::from_le_bytes(
            self.take(8)?.try_into().expect("eight bytes"),
        ))
    }
    fn usize(&mut self) -> Result<usize> {
        usize::try_from(self.u64()?).map_err(|_| Error::Overflow)
    }
    fn f64(&mut self) -> Result<f64> {
        let x = f64::from_bits(self.u64()?);
        if !x.is_finite() {
            return Err(Error::Corrupt("nonfinite window value"));
        }
        Ok(x)
    }
    fn flag(&mut self) -> Result<bool> {
        match self.take(1)?[0] {
            0 => Ok(false),
            1 => Ok(true),
            _ => Err(Error::Corrupt("window boolean tag")),
        }
    }
    fn tensor(&mut self, shape: &[usize], n: usize, dtype: DType) -> Result<Tensor> {
        let size = dtype.size_bytes();
        let b = self.take(checked_mul(n, size)?)?;
        let mut values = reserve(n)?;
        match dtype {
            DType::F32 => {
                for chunk in b.as_chunks::<4>().0 {
                    values.push(f64::from(f32::from_le_bytes(*chunk)));
                }
            }
            DType::F64 => {
                for chunk in b.as_chunks::<8>().0 {
                    values.push(f64::from_le_bytes(*chunk));
                }
            }
        }
        if values.iter().any(|v| !v.is_finite()) {
            return Err(Error::Corrupt("nonfinite window tensor"));
        }
        tensor(dtype, shape, values)
    }
    fn optional(&mut self, shape: &[usize], n: usize, dtype: DType) -> Result<Option<Tensor>> {
        if self.flag()? {
            Ok(Some(self.tensor(shape, n, dtype)?))
        } else {
            Ok(None)
        }
    }
}
fn config_bytes(config: &WindowConfig, cap: usize) -> Result<Vec<u8>> {
    let mut w = Writer::new(cap);
    w.flag(config.clip_global_norm.is_some())?;
    if let Some(x) = config.clip_global_norm {
        w.f64(x)?;
    }
    w.usize(config.groups.len())?;
    for g in &config.groups {
        w.string(&g.id)?;
        w.usize(g.parameters.len())?;
        for id in &g.parameters {
            w.string(id)?;
        }
        w.f64(g.learning_rate)?;
        w.f64(g.weight_decay)?;
        w.flag(g.moment_dtype == DType::F64)?;
        match g.algorithm {
            GroupAlgorithm::MomentumSgd {
                momentum,
                dampening,
                nesterov,
            } => {
                w.add(&[0])?;
                w.f64(momentum)?;
                w.f64(dampening)?;
                w.flag(nesterov)?;
            }
            GroupAlgorithm::AdamW {
                beta1,
                beta2,
                epsilon,
                amsgrad,
            } => {
                w.add(&[1])?;
                w.f64(beta1)?;
                w.f64(beta2)?;
                w.f64(epsilon)?;
                w.flag(amsgrad)?;
            }
        }
        match g.schedule {
            LearningRateSchedule::Constant => w.add(&[0])?,
            LearningRateSchedule::WarmupCosine {
                warmup_updates,
                decay_updates,
                min_lr_ratio,
            } => {
                w.add(&[1])?;
                w.u64(warmup_updates)?;
                w.u64(decay_updates)?;
                w.f64(min_lr_ratio)?;
            }
            LearningRateSchedule::StepDecay {
                every_updates,
                factor,
            } => {
                w.add(&[2])?;
                w.u64(every_updates)?;
                w.f64(factor)?;
            }
        }
    }
    Ok(w.bytes)
}
impl WindowTrainer {
    pub fn to_bytes(&self) -> Result<Vec<u8>> {
        self.snapshot_bytes(true)
    }
    pub(super) fn snapshot_bytes(&self, include_window: bool) -> Result<Vec<u8>> {
        let cap = self.plan.limits.max_checkpoint_bytes;
        let mut w = Writer::new(cap);
        w.add(MAGIC)?;
        w.u64(self.plan.fingerprint)?;
        w.u64(self.step)?;
        let config = config_bytes(&self.config, cap)?;
        w.usize(config.len())?;
        w.add(&config)?;
        for id in self.plan.trainable_ids() {
            w.flag(self.frozen.contains(id))?;
            w.tensor(&from_data(&self.parameters[id])?)?;
            let slot = self.slots.get(id);
            w.flag(slot.is_some())?;
            if let Some(s) = slot {
                w.u64(s.step)?;
                for t in [&s.first, &s.second, &s.maximum] {
                    w.optional(t.as_ref())?;
                }
            }
        }
        w.flag(include_window && self.window.is_some())?;
        if let Some(v) = self.window.as_ref().filter(|_| include_window) {
            let loss = self
                .plan
                .graph
                .outputs
                .iter()
                .position(|out| out == &v.loss)
                .ok_or_else(|| invalid("missing window loss"))?;
            w.usize(loss)?;
            w.usize(v.count)?;
            w.f64(v.max_weight)?;
            w.f64(v.scaled_weight_sum)?;
            w.f64(v.mean_loss)?;
            w.usize(v.reverse_passes)?;
            w.usize(v.peak_tape_nodes)?;
            w.u64(v.extra_work)?;
            for id in self.plan.trainable_ids() {
                w.optional(v.gradients[id].as_ref())?;
            }
        }
        let checksum = hash(&w.bytes);
        w.u64(checksum)?;
        Ok(w.bytes)
    }
    /// Restore one exact trainer/window snapshot. Configuration order and
    /// group identities are part of the schema; current limits still govern.
    pub fn from_bytes(plan: GraphGrad, config: WindowConfig, bytes: &[u8]) -> Result<Self> {
        let ownership = config_validate(&plan, &config)?;
        let cap = plan.limits.max_checkpoint_bytes;
        if bytes.len() > cap {
            return Err(Error::Limit("window checkpoint bytes"));
        }
        let end = bytes
            .len()
            .checked_sub(8)
            .ok_or(Error::Corrupt("window checkpoint length"))?;
        let checksum = u64::from_le_bytes(bytes[end..].try_into().expect("eight bytes"));
        if checksum != hash(&bytes[..end]) {
            return Err(Error::Corrupt("window checkpoint checksum"));
        }
        let mut r = Reader {
            bytes: &bytes[..end],
            offset: 0,
        };
        if r.take(8)? != MAGIC || r.u64()? != plan.fingerprint {
            return Err(Error::Corrupt("window graph/version mismatch"));
        }
        let step = r.u64()?;
        if step > plan.limits.max_steps {
            return Err(Error::Limit("training steps"));
        }
        let expected = config_bytes(&config, cap)?;
        let length = r.usize()?;
        if length != expected.len() || r.take(length)? != expected {
            return Err(Error::Corrupt("window optimizer configuration"));
        }
        let mut parameters = TensorSet::new();
        let mut slots = BTreeMap::new();
        let mut frozen = BTreeSet::new();
        let mut state_elements = 0;
        for id in plan.trainable_ids() {
            if r.flag()? {
                frozen.insert(id.to_owned());
            }
            let info = &plan.validated.values[id];
            let param = r.tensor(&info.shape, info.elements, info.dtype.core())?;
            parameters.insert(id.to_owned(), to_data(&param)?);
            if !r.flag()? {
                continue;
            }
            let counter = r.u64()?;
            if counter == 0 || counter > step {
                return Err(Error::Corrupt("window parameter counter"));
            }
            let g = &config.groups[ownership[id]];
            let first = r.optional(&info.shape, info.elements, g.moment_dtype)?;
            let second = r.optional(&info.shape, info.elements, g.moment_dtype)?;
            let maximum = r.optional(&info.shape, info.elements, g.moment_dtype)?;
            let matches = match g.algorithm {
                GroupAlgorithm::MomentumSgd { momentum, .. } => {
                    first.is_some() == (momentum != 0.) && second.is_none() && maximum.is_none()
                }
                GroupAlgorithm::AdamW { amsgrad, .. } => {
                    first.is_some() && second.is_some() && maximum.is_some() == amsgrad
                }
            };
            if !matches {
                return Err(Error::Corrupt("window slot schema"));
            }
            if let Some(v) = &second {
                let v = v.to_vec_f64()?;
                if v.iter().any(|x| *x < 0.) {
                    return Err(Error::Corrupt("negative second moment"));
                }
                if let Some(m) = &maximum
                    && m.to_vec_f64()?.iter().zip(&v).any(|(m, v)| m < v)
                {
                    return Err(Error::Corrupt("AMSGrad maximum below variance"));
                }
            }
            state_elements = checked_add(
                state_elements,
                checked_mul(info.elements, slots_per_parameter(g.algorithm))?,
            )?;
            slots.insert(
                id.to_owned(),
                GroupSlot {
                    step: counter,
                    first,
                    second,
                    maximum,
                },
            );
        }
        if state_elements > config.limits.max_optimizer_state_elements {
            return Err(Error::Limit("window optimizer elements"));
        }
        let window = if r.flag()? {
            if step == plan.limits.max_steps {
                return Err(Error::Corrupt("window exceeds step limit"));
            }
            let output = r.usize()?;
            let loss = plan
                .graph
                .outputs
                .get(output)
                .ok_or(Error::Corrupt("window loss index"))?
                .clone();
            if !plan.validated.values[&loss].shape.is_empty() {
                return Err(Error::Corrupt("non-scalar window loss"));
            }
            let count = r.usize()?;
            let max_weight = r.f64()?;
            let scaled_weight_sum = r.f64()?;
            let mean_loss = r.f64()?;
            let reverse_passes = r.usize()?;
            let peak_tape_nodes = r.usize()?;
            let extra_work = r.u64()?;
            if count > config.limits.max_microbatches
                || reverse_passes > count
                || peak_tape_nodes > plan.expansion.tape_nodes
                || (count == 0
                    && (max_weight != 0.
                        || scaled_weight_sum != 0.
                        || mean_loss != 0.
                        || reverse_passes != 0
                        || peak_tape_nodes != 0
                        || extra_work != 0))
                || (count > 0
                    && (max_weight <= 0.
                        || scaled_weight_sum < 1.
                        || scaled_weight_sum > count as f64))
            {
                return Err(Error::Corrupt("window progress metadata"));
            }
            let mut gradients = BTreeMap::new();
            for id in plan.trainable_ids() {
                let info = &plan.validated.values[id];
                let gradient = r.optional(&info.shape, info.elements, DType::F64)?;
                if gradient.is_some() && (count == 0 || reverse_passes == 0 || frozen.contains(id))
                {
                    return Err(Error::Corrupt("window gradient state"));
                }
                gradients.insert(id.to_owned(), gradient);
            }
            Some(Window {
                loss,
                count,
                max_weight,
                scaled_weight_sum,
                mean_loss,
                reverse_passes,
                peak_tape_nodes,
                extra_work,
                gradients,
            })
        } else {
            None
        };
        if r.offset != end {
            return Err(Error::Corrupt("window checkpoint trailing data"));
        }
        let trainer = Self {
            plan,
            config,
            ownership,
            parameters,
            frozen,
            slots,
            step,
            window,
        };
        trainer.plan.validate_parameters(&trainer.parameters)?;
        if let Some(w) = &trainer.window
            && w.count != 0
            && trainer
                .estimate_work(w.count)?
                .checked_add(w.extra_work)
                .ok_or(Error::Overflow)?
                > trainer.config.limits.max_step_work
        {
            return Err(Error::Limit(
                "window training work including rematerialization",
            ));
        }
        Ok(trainer)
    }
}
