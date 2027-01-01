//! Lazy virtual byte array spanning independent immutable snapshots and
//! backend stores. Layer order defines overlap precedence (last wins).
//! Read-only by construction: cross-store writes would require distributed
//! commit/explicit partial-failure semantics and are not silently emulated.
use super::*;
#[derive(Clone)]
pub struct Layer {
    pub source: Arc<KvArray>,
    pub snapshot: ArraySnapshot,
    pub source_start: usize,
    pub destination_start: usize,
    pub len: usize,
}
#[derive(Clone, Copy, Debug)]
pub struct VirtualLimits {
    pub max_layers: usize,
    pub max_len: usize,
    pub max_read_bytes: usize,
}
pub struct VirtualArray {
    len: usize,
    fill: u8,
    layers: Vec<Layer>,
    limits: VirtualLimits,
}
impl VirtualArray {
    pub fn new(len: usize, fill: u8, layers: Vec<Layer>, limits: VirtualLimits) -> Result<Self> {
        if limits.max_layers == 0
            || limits.max_layers > 4096
            || limits.max_read_bytes == 0
            || limits.max_read_bytes > 64 << 20
            || len > limits.max_len
            || layers.len() > limits.max_layers
        {
            return Err(KvError::Limit("virtual array limits"));
        }
        for layer in &layers {
            if layer
                .source_start
                .checked_add(layer.len)
                .is_none_or(|n| n > layer.snapshot.len())
                || layer
                    .destination_start
                    .checked_add(layer.len)
                    .is_none_or(|n| n > len)
            {
                return Err(KvError::Range);
            }
            // Bounds/ownership check on empty gather; no source payload I/O.
            layer.source.gather(
                &layer.snapshot,
                &[],
                &RequestContext::new(Duration::from_secs(1))?,
            )?;
        }
        Ok(Self {
            len,
            fill,
            layers,
            limits,
        })
    }
    pub fn len(&self) -> usize {
        self.len
    }
    pub fn is_empty(&self) -> bool {
        self.len == 0
    }
    /// Lazy strided selection in either direction. Zero stride is permitted
    /// as a repeated index. Each touched source chunk is fetched once per
    /// selected layer; untouched sources and occluded ranges remain unread.
    pub fn read_strided(
        &self,
        start: usize,
        count: usize,
        step: i64,
        ctx: &RequestContext,
    ) -> Result<Vec<u8>> {
        ctx.check()?;
        if count > self.limits.max_read_bytes {
            return Err(KvError::Limit("virtual read size"));
        }
        if count == 0 {
            if start > self.len {
                return Err(KvError::Range);
            }
            return Ok(vec![]);
        }
        let last = (start as i128)
            .checked_add(
                (count as i128 - 1)
                    .checked_mul(step as i128)
                    .ok_or(KvError::Range)?,
            )
            .ok_or(KvError::Range)?;
        if start >= self.len || last < 0 || last >= self.len as i128 {
            return Err(KvError::Range);
        }
        let mut assignments: Vec<Vec<(usize, usize)>> = vec![Vec::new(); self.layers.len()];
        for i in 0..count {
            ctx.check()?;
            let index = (start as i128 + i as i128 * step as i128) as usize;
            if let Some((layer_idx, layer)) =
                self.layers.iter().enumerate().rev().find(|(_, layer)| {
                    index >= layer.destination_start && index - layer.destination_start < layer.len
                })
            {
                assignments[layer_idx]
                    .push((i, layer.source_start + index - layer.destination_start));
            }
        }
        let mut output = vec![self.fill; count];
        for (layer, items) in self.layers.iter().zip(assignments) {
            if items.is_empty() {
                continue;
            }
            ctx.check()?;
            let indices = items.iter().map(|(_, index)| *index).collect::<Vec<_>>();
            let bytes = layer.source.gather(&layer.snapshot, &indices, ctx)?;
            for ((dest, _), value) in items.into_iter().zip(bytes) {
                output[dest] = value;
            }
        }
        Ok(output)
    }
    /// Explicitly reject writable virtual arrays until cross-store commit
    /// semantics can be proven. No partial writes or silent materialization.
    pub fn write(&self, _offset: usize, _data: &[u8]) -> Result<()> {
        Err(KvError::Invalid("virtual array is read-only"))
    }
}
