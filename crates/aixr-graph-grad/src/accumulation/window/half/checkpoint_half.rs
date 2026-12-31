//! Loss scale configuration/state wraps the exact native window
//! checkpoint. Graph/config identity is verified by the underlying format.
use super::*;
const MAGIC: &[u8; 8] = b"AXHALF01";
const HEADER: usize = 8 + 8 * 11;
fn hash(bytes: &[u8]) -> u64 {
    bytes.iter().fold(0xcbf29ce484222325, |h, b| {
        (h ^ u64::from(*b)).wrapping_mul(0x100000001b3)
    })
}
fn exponent_bits(exponent: i16) -> u64 {
    u64::from(u16::from_le_bytes(exponent.to_le_bytes()))
}
fn config_words(format: FloatFormat, c: LossScaleConfig) -> [u64; 7] {
    [
        if format == FloatFormat::F16 { 0 } else { 1 },
        exponent_bits(c.initial_exponent),
        exponent_bits(c.min_exponent),
        exponent_bits(c.max_exponent),
        c.growth_interval,
        u64::from(c.growth_exponents),
        u64::from(c.backoff_exponents),
    ]
}
impl HalfWindowTrainer {
    pub fn to_bytes(&self) -> Result<Vec<u8>> {
        let inner = self.inner.to_bytes()?;
        let length = checked_add(HEADER, checked_add(inner.len(), 8)?)?;
        if length > self.inner.plan.limits.max_checkpoint_bytes {
            return Err(Error::Limit("compact training checkpoint bytes"));
        }
        let mut out = reserve(length)?;
        out.extend_from_slice(MAGIC);
        for w in config_words(self.format, self.scaler) {
            out.extend_from_slice(&w.to_le_bytes());
        }
        for w in [
            exponent_bits(self.scale.exponent),
            self.scale.consecutive_successes,
            self.scale.skipped_updates,
            u64::try_from(inner.len()).map_err(|_| Error::Overflow)?,
        ] {
            out.extend_from_slice(&w.to_le_bytes());
        }
        debug_assert_eq!(out.len(), HEADER);
        out.extend_from_slice(&inner);
        let h = hash(&out);
        out.extend_from_slice(&h.to_le_bytes());
        Ok(out)
    }
    pub fn from_bytes(
        plan: GraphGrad,
        config: WindowConfig,
        format: FloatFormat,
        limits: HalfExecutionLimits,
        scaler: LossScaleConfig,
        bytes: &[u8],
    ) -> Result<Self> {
        admit(&plan, format, limits, scaler)?;
        if bytes.len() > plan.limits.max_checkpoint_bytes {
            return Err(Error::Limit("compact training checkpoint bytes"));
        }
        if bytes.len() < HEADER + 8 || &bytes[..8] != MAGIC {
            return Err(Error::Corrupt("compact training checkpoint header"));
        }
        let end = bytes.len() - 8;
        let checksum = u64::from_le_bytes(bytes[end..].try_into().expect("eight bytes"));
        if hash(&bytes[..end]) != checksum {
            return Err(Error::Corrupt("compact training checkpoint checksum"));
        }
        let word = |i: usize| {
            u64::from_le_bytes(
                bytes[8 + i * 8..16 + i * 8]
                    .try_into()
                    .expect("header field"),
            )
        };
        if config_words(format, scaler)
            .iter()
            .enumerate()
            .any(|(i, w)| word(i) != *w)
        {
            return Err(Error::Corrupt("compact training scaler config"));
        }
        let exp = u16::try_from(word(7))
            .map_err(|_| Error::Corrupt("compact training scale exponent"))?;
        let exponent = i16::from_le_bytes(exp.to_le_bytes());
        let state = LossScaleState {
            exponent,
            consecutive_successes: word(8),
            skipped_updates: word(9),
        };
        if exponent < scaler.min_exponent
            || exponent > scaler.max_exponent
            || state.consecutive_successes >= scaler.growth_interval
        {
            return Err(Error::Corrupt("compact training scaler state"));
        }
        let len = usize::try_from(word(10)).map_err(|_| Error::Overflow)?;
        if checked_add(HEADER, len)? != end {
            return Err(Error::Corrupt("compact trainer payload length"));
        }
        let inner = WindowTrainer::from_bytes(plan, config, &bytes[HEADER..end])?;
        if state.consecutive_successes > inner.steps() {
            return Err(Error::Corrupt("compact scaler success count"));
        }
        validate_master(inner.parameters(), format)?;
        Ok(Self {
            inner,
            format,
            limits,
            scaler,
            scale: state,
        })
    }
}
