//! Compact native CPU KV context shift. Prefix rows keep their positions;
//! surviving suffix keys are rephased to new positions and values retained.
//! This is cache eviction, not recomputation of the retained hidden states.
use super::{Cache, Session, PAGE_TOKENS};
use crate::{add, finite, mul, zeros, Error, Result};

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct ContextShiftReport {
    pub previous_position: usize,
    pub position: usize,
    pub kept_prefix: usize,
    pub discarded: usize,
    pub rephased_tokens: usize,
    pub shared_prefix_pages: usize,
    /// Exact allocated-capacity bytes of newly constructed pages, excluding
    /// allocations of small vector metadata and one temporary key row.
    pub rebuilt_page_bytes: usize,
    pub logical_payload_bytes: usize,
}
fn rephase(
    row: &mut [f32],
    head: usize,
    frequencies: &[f32],
    old: usize,
    new: usize,
    split_half: bool,
) -> Result<()> {
    if head == 0
        || !row.len().is_multiple_of(head)
        || frequencies.len() > head / 2
        || !head.is_multiple_of(2)
    {
        return Err(Error::Metadata("shift rotary shape"));
    }
    finite(row)?;
    // The corresponding native CPU model rotates by an f32 position*freq.
    // Difference these rounded phases in F64 to avoid cancellation error.
    for h in row.chunks_exact_mut(head) {
        for (i, f) in frequencies.iter().enumerate() {
            let old_phase = old as f32 * f;
            let new_phase = new as f32 * f;
            let (s, c) = (f64::from(new_phase) - f64::from(old_phase)).sin_cos();
            let (a, b) = if split_half {
                (i, i + head / 2)
            } else {
                (i * 2, i * 2 + 1)
            };
            let (x, y) = (f64::from(h[a]), f64::from(h[b]));
            h[a] = (x * c - y * s) as f32;
            h[b] = (x * s + y * c) as f32;
        }
    }
    finite(row)
}
impl Session<'_, '_> {
    /// Remove exactly `discard` committed rows immediately after `keep`.
    /// Preserve full prefix pages through Arc sharing; build replacement
    /// suffix pages transactionally. `max_rebuilt_page_bytes` limits the
    /// total new payload capacity (a partial old prefix page may be copied).
    /// New tokens resume at the shortened position. Their logits intentionally
    /// differ from replay over only the retained token IDs.
    pub fn shift_context(
        &mut self,
        keep: usize,
        discard: usize,
        max_rebuilt_page_bytes: usize,
    ) -> Result<ContextShiftReport> {
        let old = self.position;
        let cut = add(keep, discard)?;
        if cut > old {
            return Err(Error::Metadata("context shift range"));
        }
        let position = old - discard;
        let surviving = old - cut;
        let width = self.model.kv_width()?;
        let layers = self.cache.len();
        let logical = mul(mul(mul(2, position)?, width)?, mul(layers, 4)?)?;
        // No new backing is required for a no-op or simple suffix truncation.
        if discard == 0 || surviving == 0 {
            if discard != 0 {
                self.rewind(position)?;
            }
            return Ok(ContextShiftReport {
                previous_position: old,
                position,
                kept_prefix: keep,
                discarded: discard,
                rephased_tokens: 0,
                shared_prefix_pages: mul(layers, position / PAGE_TOKENS)?,
                rebuilt_page_bytes: 0,
                logical_payload_bytes: logical,
            });
        }
        let complete_prefix = keep / PAGE_TOKENS;
        let first_rebuilt = mul(complete_prefix, PAGE_TOKENS)?;
        // Each new page capacity follows the actual cache allocator policy.
        let last_page = position.div_ceil(PAGE_TOKENS);
        let mut planned = 0usize;
        for p in complete_prefix..last_page {
            let start = mul(p, PAGE_TOKENS)?;
            let capacity = PAGE_TOKENS.min(self.model.config.max_sequence - start);
            planned = add(planned, mul(mul(capacity, width)?, 8)?)?;
        }
        planned = mul(planned, layers)?;
        if planned > max_rebuilt_page_bytes {
            return Err(Error::Limit("context shift rebuilt page bytes"));
        }
        let mut replacement = Vec::<Cache>::new();
        replacement
            .try_reserve_exact(layers)
            .map_err(|_| Error::Allocation)?;
        let mut actual = 0;
        for cache in &self.cache {
            if cache.visible() != old {
                return Err(Error::Metadata("context shift cache size"));
            }
            let mut c = cache.fork()?;
            c.truncate(first_rebuilt);
            c.reserve_tokens(position)?;
            let mut row = zeros(width)?;
            // Copy partial kept prefix without re-rotating it; shifted suffix
            // rows are copied directly from the original cache, without replay.
            for (i, (k, v)) in cache
                .keys(width)
                .zip(cache.values(width))
                .enumerate()
                .skip(first_rebuilt)
            {
                if (keep..cut).contains(&i) {
                    continue;
                }
                row.copy_from_slice(k);
                if i >= cut {
                    rephase(
                        &mut row,
                        self.model.head_dim,
                        &self.model.frequencies,
                        i,
                        i - discard,
                        self.model.split_half_rope,
                    )?;
                }
                c.append(&row, v, width, self.model.config.max_sequence)?;
            }
            if c.visible() != position {
                return Err(Error::Metadata("shift result size"));
            }
            for p in c.pages().iter().skip(complete_prefix) {
                actual = add(actual, p.bytes()?)?;
            }
            if actual > max_rebuilt_page_bytes {
                return Err(Error::Limit("context shift actual backing bytes"));
            }
            replacement.push(c);
        }
        self.cache = replacement;
        self.position = position;
        Ok(ContextShiftReport {
            previous_position: old,
            position,
            kept_prefix: keep,
            discarded: discard,
            rephased_tokens: surviving,
            shared_prefix_pages: mul(layers, complete_prefix)?,
            rebuilt_page_bytes: actual,
            logical_payload_bytes: logical,
        })
    }
}
