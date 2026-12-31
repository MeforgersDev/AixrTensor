//! Versioned bounded data-only SGD parameter checkpoint, using the existing
//! graph safetensors parser/encoder. The caller supplies the compiled graph.
use super::*;
use aixr_graph::io::{encode_safetensors, parse_safetensors};

const MAGIC: &[u8; 8] = b"AXGRAD01";
const HEADER: usize = 48;
const INIT: u64 = 0xcbf29ce484222325;
fn hash(mut h: u64, bytes: &[u8]) -> u64 {
    for &b in bytes {
        h = (h ^ u64::from(b)).wrapping_mul(0x100000001b3);
    }
    h
}
pub(crate) fn fingerprint(
    graph: &Graph,
    trainable: &BTreeSet<String>,
    limits: &Limits,
) -> Result<u64> {
    let canonical = serde_json::to_vec(graph)?;
    if canonical.len() > limits.graph.graph_file_bytes {
        return Err(Error::Limit("canonical graph bytes"));
    }
    let mut h = hash(INIT, &canonical);
    for id in trainable {
        h = hash(h, &[0]);
        h = hash(h, id.as_bytes());
    }
    Ok(h)
}
fn u64_at(bytes: &[u8], offset: usize) -> Result<u64> {
    Ok(u64::from_le_bytes(
        bytes
            .get(offset..offset + 8)
            .ok_or(Error::Corrupt("truncated header"))?
            .try_into()
            .expect("eight bytes"),
    ))
}
impl Trainer {
    pub fn to_bytes(&self) -> Result<Vec<u8>> {
        let mut lim = self.plan.limits.graph.clone();
        // Parameters follow graph input limits rather than graph output count.
        lim.max_outputs = lim.max_inputs;
        let available = self
            .plan
            .limits
            .max_checkpoint_bytes
            .checked_sub(HEADER + 8)
            .ok_or(Error::Limit("checkpoint bytes"))?;
        lim.input_file_bytes = lim.input_file_bytes.min(available);
        let payload = encode_safetensors(&self.parameters, &lim)?;
        let total = HEADER
            .checked_add(payload.len())
            .and_then(|x| x.checked_add(8))
            .ok_or(Error::Overflow)?;
        if total > self.plan.limits.max_checkpoint_bytes {
            return Err(Error::Limit("checkpoint bytes"));
        }
        let mut out = reserve(total)?;
        out.extend_from_slice(MAGIC);
        for v in [
            self.plan.fingerprint,
            self.steps,
            self.config.learning_rate.to_bits(),
            self.config.weight_decay.to_bits(),
            u64::try_from(payload.len()).map_err(|_| Error::Overflow)?,
        ] {
            out.extend_from_slice(&v.to_le_bytes());
        }
        out.extend_from_slice(&payload);
        let checksum = hash(INIT, &out);
        out.extend_from_slice(&checksum.to_le_bytes());
        Ok(out)
    }
    pub fn from_bytes(plan: GraphGrad, bytes: &[u8]) -> Result<Self> {
        if bytes.len() > plan.limits.max_checkpoint_bytes {
            return Err(Error::Limit("checkpoint bytes"));
        }
        if bytes.len() < HEADER + 8 || bytes.get(..8) != Some(MAGIC) {
            return Err(Error::Corrupt("magic/truncated"));
        }
        let end = bytes.len() - 8;
        if hash(INIT, &bytes[..end]) != u64_at(bytes, end)? {
            return Err(Error::Corrupt("checksum"));
        }
        if u64_at(bytes, 8)? != plan.fingerprint {
            return Err(Error::Corrupt("graph/trainable mismatch"));
        }
        let steps = u64_at(bytes, 16)?;
        if steps > plan.limits.max_steps {
            return Err(Error::Limit("steps"));
        }
        let config = SgdConfig {
            learning_rate: f64::from_bits(u64_at(bytes, 24)?),
            weight_decay: f64::from_bits(u64_at(bytes, 32)?),
        };
        config.optimizer()?;
        let length = usize::try_from(u64_at(bytes, 40)?).map_err(|_| Error::Overflow)?;
        if HEADER.checked_add(length) != Some(end) {
            return Err(Error::Corrupt("payload length"));
        }
        let mut lim = plan.limits.graph.clone();
        lim.max_total_elements = lim
            .max_total_elements
            .min(plan.limits.max_trainable_elements);
        let parameters = parse_safetensors(&bytes[HEADER..end], &lim)?;
        let mut trainer = Self::new(plan, parameters, config)?;
        trainer.steps = steps;
        Ok(trainer)
    }
}
