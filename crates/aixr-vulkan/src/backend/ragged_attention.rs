//! Packed token-major native ragged attention with bounded structural plan.
use super::*;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct RaggedAttentionShape {
    pub query_heads: usize,
    pub kv_heads: usize,
    pub head_width: usize,
    pub value_width: usize,
}

/// Prefixes are global packed token offsets (length sequences+1), starting
/// at zero. Absolute starts are local sequence positions, one per sequence.
#[derive(Debug, Clone, Copy)]
pub struct RaggedAttentionLayout<'a> {
    pub query_offsets: &'a [usize],
    pub key_offsets: &'a [usize],
    pub query_starts: &'a [u32],
    pub key_starts: &'a [u32],
}

/// CSR rows are query blocks concatenated in sequence order; key block IDs
/// are local to that sequence. Rows must have sorted unique block IDs.
/// Empty rows and short tail blocks are supported.
#[derive(Debug, Clone, Copy)]
pub struct RaggedBlockCsr<'a> {
    pub query_block_size: u32,
    pub key_block_size: u32,
    pub row_offsets: &'a [usize],
    pub key_blocks: &'a [u32],
}

#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub enum RaggedAlibiDistance {
    #[default]
    Signed,
    Absolute,
}

#[derive(Debug, Clone, Copy, Default)]
pub struct RaggedAttentionOptions<'a> {
    pub causal: bool,
    /// Inclusive left/right windows in absolute token coordinates.
    pub window: Option<(u32, u32)>,
    pub blocks: Option<RaggedBlockCsr<'a>>,
    /// Finite per-query-head ALiBi slopes; add slope*(key_pos-query_pos).
    pub alibi_slopes: Option<&'a [f32]>,
    /// Signed: slope*(key-query); Absolute: -slope*abs(key-query).
    pub alibi_distance: RaggedAlibiDistance,
    /// Optional finite additive score bias per global packed key token.
    pub key_bias: Option<&'a [f32]>,
    /// Optional finite per-query-head final logit for a virtual V=0 sink.
    /// Its probability is included in normalization, with no real K/V.
    pub sink_logits: Option<&'a [f32]>,
    /// Positive normal F32 cap; applies after scaling and ALiBi.
    pub softcap: Option<f32>,
    pub scale: Option<f32>,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct RaggedAttentionLimits {
    pub max_metadata_bytes: u64,
    pub max_work_terms: u64,
}

#[derive(Debug)]
pub struct RaggedAttentionResult {
    pub output: GpuBuffer,
    /// Exact structural metadata bytes, excluding fixed 88-byte params.
    pub metadata_bytes: u64,
    /// Query-key pairs before window/causal filtering, including CSR
    /// selection but excluding head and output tile replication.
    pub score_pairs_upper: u64,
    pub work_terms: u64,
}
#[derive(Debug)]
pub struct RaggedAttentionBackwardResult {
    pub dq: GpuBuffer,
    pub dk: GpuBuffer,
    pub dv: GpuBuffer,
    pub metadata_bytes: u64,
    pub scratch_bytes: u64,
    pub score_pairs_upper: u64,
    pub work_terms: u64,
}

struct RaggedPrepared {
    table: Vec<u32>,
    params: [u32; 22],
    out_count: usize,
    groups: [u32; 3],
    pairs: u64,
    dense_pairs: u64,
    bytes: u64,
    work_terms: u64,
}
fn u32_bound(x: usize) -> Result<u32> {
    u32::try_from(x).map_err(|_| Error::Overflow)
}
fn prefix_ok(p: &[usize]) -> bool {
    p.first() == Some(&0) && p.windows(2).all(|w| w[0] <= w[1])
}
fn add_words(a: usize, b: usize) -> Result<usize> {
    a.checked_add(b).ok_or(Error::Overflow)
}

impl VulkanBackend {
    /// Actual token-major F32 resident ragged attention with CSR skipping.
    /// Q [total_q,Hq,D], K [total_k,Hkv,D], V [total_k,Hkv,Dv].
    /// Output [total_q,Hq,Dv]. Prefixes, positions and block IDs are checked
    /// host structural metadata; all numerical attention work is Vulkan.
    /// Uses finite input validation and rejects nonfinite scores/outputs.
    #[allow(clippy::too_many_arguments)]
    pub fn ragged_attention_buffers(
        &self,
        query: &GpuBuffer,
        key: &GpuBuffer,
        value: &GpuBuffer,
        shape: RaggedAttentionShape,
        layout: RaggedAttentionLayout<'_>,
        options: RaggedAttentionOptions<'_>,
        limits: RaggedAttentionLimits,
    ) -> Result<RaggedAttentionResult> {
        let prepared =
            self.prepare_ragged_attention(query, key, value, shape, layout, options, limits)?;
        let RaggedPrepared {
            table,
            params,
            out_count,
            groups,
            pairs,
            bytes,
            work_terms,
            ..
        } = prepared;
        if out_count != 0 {
            Kernel::RaggedAttention.check_descriptor_limits(&self.ctx)?;
            check_dispatch(groups, self.info().max_compute_work_group_count)?;
        }
        let output = self.empty_or_output(out_count)?;
        if out_count != 0 {
            self.require_finite(query, "ragged attention query")?;
            self.require_finite(key, "ragged attention key")?;
            self.require_finite(value, "ragged attention value")?;
            let metadata = self.upload_params(&table)?;
            self.dispatch_allocations(
                Kernel::RaggedAttention,
                &[
                    &query.allocation,
                    &key.allocation,
                    &value.allocation,
                    &metadata,
                ],
                &output,
                &params,
                groups,
            )?;
            self.require_finite(&output, "ragged attention result")?;
        }
        Ok(RaggedAttentionResult {
            output,
            metadata_bytes: if out_count == 0 { 0 } else { bytes },
            score_pairs_upper: pairs,
            work_terms,
        })
    }

    #[allow(clippy::too_many_arguments)]
    fn prepare_ragged_attention(
        &self,
        query: &GpuBuffer,
        key: &GpuBuffer,
        value: &GpuBuffer,
        shape: RaggedAttentionShape,
        layout: RaggedAttentionLayout<'_>,
        options: RaggedAttentionOptions<'_>,
        limits: RaggedAttentionLimits,
    ) -> Result<RaggedPrepared> {
        self.check(query)?;
        self.check(key)?;
        self.check(value)?;
        let seqs = layout.query_starts.len();
        if seqs == 0
            || layout.key_starts.len() != seqs
            || layout.query_offsets.len() != add_words(seqs, 1)?
            || layout.key_offsets.len() != add_words(seqs, 1)?
        {
            return Err(Error::InvalidShape(
                "invalid ragged sequence prefixes/starts".into(),
            ));
        }
        let prefix_len = seqs + 1;
        let base = add_words(
            prefix_len.checked_mul(2).ok_or(Error::Overflow)?,
            seqs.checked_mul(2).ok_or(Error::Overflow)?,
        )?;
        let with_csr = if let Some(csr) = options.blocks {
            add_words(
                add_words(add_words(base, prefix_len)?, csr.row_offsets.len())?,
                csr.key_blocks.len(),
            )?
        } else {
            base
        };
        let words = add_words(
            add_words(
                add_words(with_csr, options.alibi_slopes.map_or(0, |a| a.len()))?,
                options.key_bias.map_or(0, |a| a.len()),
            )?,
            options.sink_logits.map_or(0, |a| a.len()),
        )?;
        let bytes = (u32_bound(words)? as u64) * 4;
        if bytes > limits.max_metadata_bytes {
            return Err(Error::Limit {
                name: "ragged attention metadata bytes",
                requested: bytes,
                maximum: limits.max_metadata_bytes,
            });
        }
        memory::f32_buffer_bytes(words, self.info().max_storage_buffer_range)?;
        if !prefix_ok(layout.query_offsets) || !prefix_ok(layout.key_offsets) {
            return Err(Error::InvalidShape(
                "ragged prefixes must be monotonic from zero".into(),
            ));
        }
        let totalq = u32_bound(layout.query_offsets[seqs])?;
        let totalk = u32_bound(layout.key_offsets[seqs])?;
        let qh = u32_bound(shape.query_heads)?;
        let kh = u32_bound(shape.kv_heads)?;
        let d = u32_bound(shape.head_width)?;
        let w = u32_bound(shape.value_width)?;
        if qh == 0
            || kh == 0
            || !qh.is_multiple_of(kh)
            || d == 0
            || w == 0
            || query.len() != checked_count3(totalq, qh, d)?
            || key.len() != checked_count3(totalk, kh, d)?
            || value.len() != checked_count3(totalk, kh, w)?
        {
            return Err(Error::InvalidShape("ragged GQA shape mismatch".into()));
        }
        let out_count = checked_count3(totalq, qh, w)?;
        let scale = options
            .scale
            .unwrap_or_else(|| (1.0 / f64::from(d).sqrt()) as f32);
        if !scale.is_finite() || scale < 0.0 || (scale != 0.0 && !scale.is_normal()) {
            return Err(Error::InvalidShape(
                "ragged attention scale must be zero or positive normal F32".into(),
            ));
        }
        if options.softcap.is_some_and(|x| x <= 0.0 || !x.is_normal()) {
            return Err(Error::InvalidShape(
                "softcap must be positive normal F32".into(),
            ));
        }
        if options
            .alibi_slopes
            .is_some_and(|a| a.len() != shape.query_heads || a.iter().any(|x| !x.is_finite()))
        {
            return Err(Error::InvalidShape(
                "ALiBi requires one finite slope per query head".into(),
            ));
        }
        if options
            .key_bias
            .is_some_and(|a| a.len() != totalk as usize || a.iter().any(|x| !x.is_finite()))
        {
            return Err(Error::InvalidShape(
                "key bias requires one finite value per packed key token".into(),
            ));
        }
        if options
            .sink_logits
            .is_some_and(|a| a.len() != qh as usize || a.iter().any(|x| !x.is_finite()))
        {
            return Err(Error::InvalidShape(
                "sink logits require one finite value per query head".into(),
            ));
        }
        if let Some(csr) = options.blocks {
            if csr.query_block_size == 0
                || csr.key_block_size == 0
                || !prefix_ok(csr.row_offsets)
                || csr.row_offsets.last() != Some(&csr.key_blocks.len())
            {
                return Err(Error::InvalidShape("invalid ragged CSR block table".into()));
            }
        }

        let mut rows = 0usize;
        let mut pairs = 0u64;
        let mut dense_pairs = 0u64;
        for seq in 0..seqs {
            let qn = layout.query_offsets[seq + 1] - layout.query_offsets[seq];
            let kn = layout.key_offsets[seq + 1] - layout.key_offsets[seq];
            dense_pairs = dense_pairs
                .checked_add((qn as u64).checked_mul(kn as u64).ok_or(Error::Overflow)?)
                .ok_or(Error::Overflow)?;
            for (start, n) in [(layout.query_starts[seq], qn), (layout.key_starts[seq], kn)] {
                if n != 0 {
                    start
                        .checked_add(u32_bound(n - 1)?)
                        .ok_or(Error::Overflow)?;
                }
            }
            if let Some(csr) = options.blocks {
                let qbs = csr.query_block_size as usize;
                let kbs = csr.key_block_size as usize;
                let count = qn.div_ceil(qbs);
                let next = rows.checked_add(count).ok_or(Error::Overflow)?;
                if next >= csr.row_offsets.len() {
                    return Err(Error::InvalidShape(
                        "CSR query-block row count mismatch".into(),
                    ));
                }
                for r in rows..next {
                    let span = &csr.key_blocks[csr.row_offsets[r]..csr.row_offsets[r + 1]];
                    if !span.windows(2).all(|w| w[0] < w[1])
                        || span.iter().any(|&x| x as usize >= kn.div_ceil(kbs))
                    {
                        return Err(Error::InvalidShape(
                            "CSR keys must be sorted unique local block IDs".into(),
                        ));
                    }
                    let qrows = (qn - (r - rows) * qbs).min(qbs);
                    for &block in span {
                        let from = (block as usize).checked_mul(kbs).ok_or(Error::Overflow)?;
                        let krows = (kn - from).min(kbs);
                        pairs = pairs
                            .checked_add(
                                (qrows as u64)
                                    .checked_mul(krows as u64)
                                    .ok_or(Error::Overflow)?,
                            )
                            .ok_or(Error::Overflow)?;
                    }
                }
                rows = next;
            } else {
                pairs = pairs
                    .checked_add((qn as u64).checked_mul(kn as u64).ok_or(Error::Overflow)?)
                    .ok_or(Error::Overflow)?;
            }
        }
        if options
            .blocks
            .is_some_and(|csr| csr.row_offsets.len() != rows + 1)
        {
            return Err(Error::InvalidShape(
                "CSR query-block row count mismatch".into(),
            ));
        }
        let tiles = groups_for(w, 64);
        let work_terms = pairs
            .checked_mul(u64::from(qh))
            .and_then(|v| v.checked_mul(u64::from(tiles)))
            .and_then(|v| v.checked_mul(u64::from(d) + u64::from(w) + 64))
            .and_then(|v| v.checked_add(out_count as u64))
            .and_then(|v| v.checked_add(words as u64))
            .and_then(|v| {
                v.checked_add(2 * (query.len() as u64 + key.len() as u64 + value.len() as u64))
            })
            .ok_or(Error::Overflow)?;
        if work_terms > limits.max_work_terms {
            return Err(Error::Limit {
                name: "ragged attention work terms",
                requested: work_terms,
                maximum: limits.max_work_terms,
            });
        }
        let groups = [totalq, qh, tiles];
        memory::f32_buffer_bytes(out_count, self.info().max_storage_buffer_range)?;
        // Metadata is validated and budgeted before allocating its host/device representation.
        let mut table = Vec::new();
        table
            .try_reserve_exact(words)
            .map_err(|e| Error::Internal(format!("ragged attention metadata allocation: {e}")))?;
        table.extend(layout.query_offsets.iter().map(|&n| n as u32));
        let k_off = u32_bound(table.len())?;
        table.extend(layout.key_offsets.iter().map(|&n| n as u32));
        let q_start = u32_bound(table.len())?;
        table.extend_from_slice(layout.query_starts);
        let k_start = u32_bound(table.len())?;
        table.extend_from_slice(layout.key_starts);
        let mut flags = u32::from(options.causal);
        let (left, right) = options.window.unwrap_or((0, 0));
        if options.window.is_some() {
            flags |= 2;
        }
        let (mut block_prefix, mut row_off, mut block_ids, mut qbs, mut kbs) = (0, 0, 0, 0, 0);
        if let Some(csr) = options.blocks {
            flags |= 4;
            qbs = csr.query_block_size;
            kbs = csr.key_block_size;
            block_prefix = u32_bound(table.len())?;
            let mut cumulative = 0usize;
            table.push(0);
            for pair in layout.query_offsets.windows(2) {
                cumulative = cumulative
                    .checked_add((pair[1] - pair[0]).div_ceil(qbs as usize))
                    .ok_or(Error::Overflow)?;
                table.push(u32_bound(cumulative)?);
            }
            row_off = u32_bound(table.len())?;
            for &n in csr.row_offsets {
                table.push(u32_bound(n)?);
            }
            block_ids = u32_bound(table.len())?;
            table.extend_from_slice(csr.key_blocks);
        }
        let mut slopes = 0;
        if let Some(alibi) = options.alibi_slopes {
            flags |= 8;
            slopes = u32_bound(table.len())?;
            table.extend(alibi.iter().map(|x| x.to_bits()));
            if options.alibi_distance == RaggedAlibiDistance::Absolute {
                flags |= 32;
            }
        }
        let mut bias = 0;
        if let Some(values) = options.key_bias {
            flags |= 64;
            bias = u32_bound(table.len())?;
            table.extend(values.iter().map(|x| x.to_bits()));
        }
        let mut sinks = 0;
        if let Some(values) = options.sink_logits {
            flags |= 128;
            sinks = u32_bound(table.len())?;
            table.extend(values.iter().map(|x| x.to_bits()));
        }
        let cap = options.softcap.unwrap_or(0.0);
        if options.softcap.is_some() {
            flags |= 16;
        }
        if table.len() != words {
            return Err(Error::Internal("ragged metadata length mismatch".into()));
        }
        let seq_count = u32_bound(seqs)?;
        let params = [
            seq_count,
            totalq,
            qh,
            kh,
            d,
            w,
            scale.to_bits(),
            flags,
            left,
            right,
            cap.to_bits(),
            k_off,
            q_start,
            k_start,
            block_prefix,
            row_off,
            block_ids,
            slopes,
            qbs,
            kbs,
            bias,
            sinks,
        ];
        Ok(RaggedPrepared {
            table,
            params,
            out_count,
            groups,
            pairs,
            dense_pairs,
            bytes,
            work_terms,
        })
    }

    /// F32 native ragged attention backward through scaled logits,
    /// constant ALiBi/bias/sink and optional softcap. The existing forward
    /// admission/metadata builder is reused exactly. Scalar-owned reduction
    /// loops recompute logits/dP on selected pairs (CSR membership via
    /// binary search); no Q×K storage, no atomics or host numerical work.
    #[allow(clippy::too_many_arguments)]
    pub fn ragged_attention_backward_buffers(
        &self,
        query: &GpuBuffer,
        key: &GpuBuffer,
        value: &GpuBuffer,
        grad_out: &GpuBuffer,
        shape: RaggedAttentionShape,
        layout: RaggedAttentionLayout<'_>,
        options: RaggedAttentionOptions<'_>,
        limits: RaggedAttentionLimits,
        max_scratch_bytes: u64,
    ) -> Result<RaggedAttentionBackwardResult> {
        self.check(grad_out)?;
        let prepared =
            self.prepare_ragged_attention(query, key, value, shape, layout, options, limits)?;
        let RaggedPrepared {
            table,
            params,
            out_count,
            pairs,
            dense_pairs,
            bytes,
            work_terms: forward_work,
            ..
        } = prepared;
        if grad_out.len() != out_count {
            return Err(Error::InvalidShape(
                "ragged upstream gradient length mismatch".into(),
            ));
        }
        let qb = checked_count(params[1], params[2])?;
        let scratch = qb.checked_mul(3).ok_or(Error::Overflow)?;
        u32_bound(scratch)?;
        let scratch_bytes = if scratch == 0 {
            0
        } else {
            memory::f32_buffer_bytes(scratch, self.info().max_storage_buffer_range)?
        };
        if scratch_bytes > max_scratch_bytes {
            return Err(Error::Limit {
                name: "ragged backward scratch bytes",
                requested: scratch_bytes,
                maximum: max_scratch_bytes,
            });
        }
        // Charge dense metadata membership probes (up to 32 binary search
        // steps), plus actual selected-pair numeric recomputation work.
        let d = u64::from(params[4]);
        let w = u64::from(params[5]);
        let heads = u64::from(params[2]);
        let owners = 1 + 2 * d + w;
        let estimate = |pairs: u64, terms: u64| {
            pairs
                .checked_mul(heads)
                .and_then(|n| n.checked_mul(owners))
                .and_then(|n| n.checked_mul(terms))
                .ok_or(Error::Overflow)
        };
        let probes = estimate(dense_pairs, if options.blocks.is_some() { 48 } else { 16 })?;
        let numerical = estimate(pairs, d + w + 48)?;
        let work_terms = forward_work
            .checked_add(probes)
            .and_then(|n| n.checked_add(numerical))
            .and_then(|n| {
                n.checked_add(
                    4 * (query.len() as u64
                        + key.len() as u64
                        + value.len() as u64
                        + grad_out.len() as u64),
                )
            })
            .ok_or(Error::Overflow)?;
        if work_terms > limits.max_work_terms {
            return Err(Error::Limit {
                name: "ragged backward work terms",
                requested: work_terms,
                maximum: limits.max_work_terms,
            });
        }
        for (count, kernel) in [
            (qb, Kernel::RaggedBackwardStats),
            (query.len(), Kernel::RaggedBackwardGrad),
            (key.len(), Kernel::RaggedBackwardGrad),
            (value.len(), Kernel::RaggedBackwardGrad),
        ] {
            if count != 0 {
                kernel.check_descriptor_limits(&self.ctx)?;
                check_dispatch(
                    [groups_for(u32_bound(count)?, 64), 1, 1],
                    self.info().max_compute_work_group_count,
                )?;
                memory::f32_buffer_bytes(count, self.info().max_storage_buffer_range)?;
            }
        }
        self.require_finite(query, "ragged backward query")?;
        self.require_finite(key, "ragged backward key")?;
        self.require_finite(value, "ragged backward value")?;
        self.require_finite(grad_out, "ragged backward upstream")?;
        let dq = self.empty_or_output(query.len())?;
        let dk = self.empty_or_output(key.len())?;
        let dv = self.empty_or_output(value.len())?;
        let empty = dq.is_empty() && dk.is_empty() && dv.is_empty();
        if !empty {
            let metadata = self.upload_params(&table)?;
            let stats = self.empty_or_output(scratch)?;
            let inputs = [
                &*query.allocation,
                &*key.allocation,
                &*value.allocation,
                &*grad_out.allocation,
                &*metadata,
            ];
            if qb != 0 {
                self.dispatch_allocations(
                    Kernel::RaggedBackwardStats,
                    &inputs,
                    &stats,
                    &params,
                    [groups_for(qb as u32, 64), 1, 1],
                )?;
                self.require_finite(&stats, "ragged backward row summaries")?;
            }
            let inputs = [
                inputs[0],
                inputs[1],
                inputs[2],
                inputs[3],
                inputs[4],
                &*stats.allocation,
            ];
            for (mode, output) in [(0, &dq), (1, &dk), (2, &dv)] {
                if output.is_empty() {
                    continue;
                }
                let mut p = params.to_vec();
                p.push(mode);
                self.dispatch_allocations(
                    Kernel::RaggedBackwardGrad,
                    &inputs,
                    output,
                    &p,
                    [groups_for(output.len() as u32, 64), 1, 1],
                )?;
                self.require_finite(output, "ragged backward result")?;
            }
        }
        Ok(RaggedAttentionBackwardResult {
            dq,
            dk,
            dv,
            metadata_bytes: if empty { 0 } else { bytes },
            scratch_bytes,
            score_pairs_upper: pairs,
            work_terms,
        })
    }
}
