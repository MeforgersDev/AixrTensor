use super::*;
const MAGIC: &[u8; 8] = b"AXPOLICY";
const HEADER: usize = 8 + 18 * 8;
const TRAILER: usize = 8;
fn hash(bytes: &[u8]) -> u64 {
    bytes.iter().fold(0xcbf29ce484222325, |h, b| {
        (h ^ u64::from(*b)).wrapping_mul(0x100000001b3)
    })
}
fn put(out: &mut Vec<u8>, v: u64) {
    out.extend_from_slice(&v.to_le_bytes());
}
fn exponent(v: u64) -> Result<i16> {
    i16::try_from(v as i64).map_err(|_| Error::Corrupt("loss scale exponent"))
}
impl ManagedTrainer {
    /// Fixed policy header, nested validated native optimizer checkpoint,
    /// and corruption checksum. Compact words are deterministically encoded
    /// again from the F32 masters, not trusted from checkpoint input.
    pub fn to_bytes(&self) -> Result<Vec<u8>> {
        let payload = self.inner.to_bytes()?;
        let length = checked_add(checked_add(HEADER, TRAILER)?, payload.len())?;
        if length > self.inner.plan.limits.max_checkpoint_bytes {
            return Err(Error::Limit("managed checkpoint bytes"));
        }
        let mut out = reserve(length)?;
        out.extend_from_slice(MAGIC);
        put(&mut out, 1); // format version
        let (tag, a, b, c) = match self.policy.schedule {
            LearningRateSchedule::Constant => (0, 0, 0, 0),
            LearningRateSchedule::WarmupCosine {
                warmup_updates,
                decay_updates,
                min_lr_ratio,
            } => (1, warmup_updates, decay_updates, min_lr_ratio.to_bits()),
            LearningRateSchedule::StepDecay {
                every_updates,
                factor,
            } => (2, every_updates, 0, factor.to_bits()),
        };
        for v in [tag, a, b, c] {
            put(&mut out, v);
        }
        put(
            &mut out,
            match self.policy.parameter_storage {
                ParameterStorage::Native => 0,
                ParameterStorage::F16 => 1,
                ParameterStorage::Bf16 => 2,
            },
        );
        let (config, state) = match (self.policy.loss_scale, self.scale) {
            (Some(c), Some(s)) => (
                [
                    1,
                    c.initial_exponent as i64 as u64,
                    c.min_exponent as i64 as u64,
                    c.max_exponent as i64 as u64,
                    c.growth_interval,
                    u64::from(c.growth_exponents),
                    u64::from(c.backoff_exponents),
                ],
                [
                    s.exponent as i64 as u64,
                    s.consecutive_successes,
                    s.skipped_updates,
                ],
            ),
            (None, None) => ([0; 7], [0; 3]),
            _ => return Err(invalid("loss scale state/config mismatch")),
        };
        for v in config.into_iter().chain(state) {
            put(&mut out, v);
        }
        put(
            &mut out,
            u64::try_from(payload.len()).map_err(|_| Error::Overflow)?,
        );
        put(&mut out, 0); // reserved
        debug_assert_eq!(out.len(), HEADER);
        out.extend_from_slice(&payload);
        let checksum = hash(&out);
        put(&mut out, checksum);
        Ok(out)
    }
    /// The caller owns graph and current limits. Invalid metadata, length,
    /// scaler state, or a checkpoint attempting to exceed current caps is
    /// rejected before creating compact buffers.
    pub fn from_bytes(
        plan: GraphGrad,
        bytes: &[u8],
        limits: AccumulationLimits,
        max_compact_bytes: usize,
    ) -> Result<Self> {
        if bytes.len() > plan.limits.max_checkpoint_bytes {
            return Err(Error::Limit("managed checkpoint bytes"));
        }
        if bytes.len() < HEADER + TRAILER || &bytes[..8] != MAGIC {
            return Err(Error::Corrupt("managed checkpoint header"));
        }
        let end = bytes.len() - TRAILER;
        if u64::from_le_bytes(bytes[end..].try_into().expect("eight bytes")) != hash(&bytes[..end])
        {
            return Err(Error::Corrupt("managed checkpoint checksum"));
        }
        let field = |i: usize| {
            u64::from_le_bytes(
                bytes[8 + i * 8..16 + i * 8]
                    .try_into()
                    .expect("header field checked"),
            )
        };
        if field(0) != 1 || field(17) != 0 {
            return Err(Error::Corrupt("managed checkpoint version/reserved"));
        }
        let schedule = match field(1) {
            0 if [2, 3, 4].into_iter().all(|i| field(i) == 0) => LearningRateSchedule::Constant,
            1 => LearningRateSchedule::WarmupCosine {
                warmup_updates: field(2),
                decay_updates: field(3),
                min_lr_ratio: f64::from_bits(field(4)),
            },
            2 if field(3) == 0 => LearningRateSchedule::StepDecay {
                every_updates: field(2),
                factor: f64::from_bits(field(4)),
            },
            _ => return Err(Error::Corrupt("managed checkpoint schedule")),
        };
        let parameter_storage = match field(5) {
            0 => ParameterStorage::Native,
            1 => ParameterStorage::F16,
            2 => ParameterStorage::Bf16,
            _ => return Err(Error::Corrupt("managed parameter storage")),
        };
        let (loss_scale, scale) = match field(6) {
            0 if (7..16).all(|i| field(i) == 0) => (None, None),
            1 => {
                let c = LossScaleConfig {
                    initial_exponent: exponent(field(7))?,
                    min_exponent: exponent(field(8))?,
                    max_exponent: exponent(field(9))?,
                    growth_interval: field(10),
                    growth_exponents: u16::try_from(field(11))
                        .map_err(|_| Error::Corrupt("loss scale growth"))?,
                    backoff_exponents: u16::try_from(field(12))
                        .map_err(|_| Error::Corrupt("loss scale backoff"))?,
                };
                c.validate()?;
                let s = LossScaleState {
                    exponent: exponent(field(13))?,
                    consecutive_successes: field(14),
                    skipped_updates: field(15),
                };
                if !(c.min_exponent..=c.max_exponent).contains(&s.exponent)
                    || s.consecutive_successes >= c.growth_interval
                {
                    return Err(Error::Corrupt("invalid loss scale state"));
                }
                (Some(c), Some(s))
            }
            _ => return Err(Error::Corrupt("loss scale tag")),
        };
        let payload_len = usize::try_from(field(16)).map_err(|_| Error::Overflow)?;
        if checked_add(HEADER, payload_len)? != end {
            return Err(Error::Corrupt("managed payload length"));
        }
        let policy = TrainingPolicy {
            schedule,
            parameter_storage,
            loss_scale,
        };
        policy.validate(&plan)?;
        let inner = AccumulatingTrainer::from_bytes(plan, &bytes[HEADER..end], limits)?;
        if scale.is_some_and(|s| s.consecutive_successes > inner.steps) {
            return Err(Error::Corrupt(
                "loss scale successes exceed committed steps",
            ));
        }
        let packed = compact_parameters(
            &inner.parameters,
            policy.parameter_storage,
            max_compact_bytes,
        )?;
        Ok(Self {
            inner,
            policy,
            scale,
            packed,
            compact_budget: max_compact_bytes,
        })
    }
}
