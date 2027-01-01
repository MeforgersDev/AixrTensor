//! Native wave-batched request decode. One base projection covers every
//! active row in the wave; heterogeneous LoRA matrices are grouped by
//! immutable adapter identity, then their deltas are re-ordered on device.
//! Attention uses each request's isolated causal cache. The only CPU data
//! are token IDs, scheduling metadata, and scalar finiteness flags.
use super::*;
use std::collections::BTreeMap;

#[derive(Debug, Clone, Copy)]
pub struct GroupedBatchLimits {
    pub max_requests: usize,
    pub max_total_tokens: usize,
    /// Admitted largest dense wave payload, including intermediate width
    /// and requested outputs. The backend also enforces actual arena caps.
    pub max_wave_elements: usize,
    pub max_total_dot_terms: usize,
}
impl Default for GroupedBatchLimits {
    fn default() -> Self {
        Self {
            max_requests: 128,
            max_total_tokens: 4096,
            max_wave_elements: 1 << 24,
            max_total_dot_terms: 2_000_000_000,
        }
    }
}
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct GroupedBatchReport {
    pub waves: usize,
    pub tokens: usize,
    pub max_active: usize,
    pub base_projection_dispatches: usize,
    pub adapter_matmul_dispatches: usize,
    pub adapter_projection_groups: usize,
    pub isolated_base_projection_calls: usize,
    pub isolated_adapter_matmul_calls: usize,
    pub native_dispatches: u64,
    pub native_submissions: u64,
    pub tensor_upload_bytes: u64,
    pub parameter_upload_bytes: u64,
    pub device_copy_bytes: u64,
    pub validation_readback_bytes: u64,
    pub explicit_logit_readback_bytes: u64,
    pub logical_prefix_copy_bytes: usize,
}
struct Lane {
    token: usize,
    position: usize,
    cache: Cache,
    adapter: Option<AdapterLease>,
}
fn add_count(dst: &mut usize, amount: usize) -> Result<()> {
    *dst = checked_add(*dst, amount)?;
    Ok(())
}
fn check_cancel(cancel: &mut impl FnMut() -> bool) -> Result<()> {
    if cancel() {
        Err(Error::Cancelled)
    } else {
        Ok(())
    }
}
fn pack(gpu: &VulkanBackend, rows: &[&GpuBuffer]) -> Result<GpuBuffer> {
    if rows.len() == 1 {
        Ok(rows[0].clone())
    } else {
        Ok(gpu.stack_device_buffers(rows, TransferBudget::UNLIMITED)?)
    }
}
fn split(gpu: &VulkanBackend, buf: GpuBuffer, rows: usize, width: usize) -> Result<Vec<GpuBuffer>> {
    if rows == 1 {
        if buf.len() != width {
            return Err(Error::Invalid("grouped row width"));
        }
        Ok(vec![buf])
    } else {
        Ok(gpu.split_device_rows(&buf, rows, width, TransferBudget::UNLIMITED)?)
    }
}
fn project_rows(
    gpu: &VulkanBackend,
    matrix: &DeviceMatrix,
    x: &GpuBuffer,
    rows: usize,
) -> Result<GpuBuffer> {
    if rows == 1 {
        return matrix.project(gpu, x);
    }
    if x.len() != checked_mul(rows, matrix.cols)? {
        return Err(Error::Invalid("grouped projection geometry"));
    }
    Ok(match &matrix.storage {
        MatrixStorage::Ggml(w) => gpu.ggml_matmul_buffers(x, w, rows, GgmlWorkLimit::default())?,
        MatrixStorage::Dense(w) => {
            let trans = gpu.transpose_matrix_buffer(x, rows, matrix.cols)?;
            let out = gpu.matmul_buffers(w, &trans, matrix.rows, matrix.cols, rows)?;
            gpu.transpose_matrix_buffer(&out, matrix.rows, rows)?
        }
        MatrixStorage::Compact(w) => {
            let trans = gpu.transpose_matrix_buffer(x, rows, matrix.cols)?;
            let out = gpu.compact_matmul_buffers(
                GpuCompactOperand::Compact(w),
                GpuCompactOperand::F32(&trans),
                matrix.rows,
                matrix.cols,
                rows,
            )?;
            gpu.transpose_matrix_buffer(&out, matrix.rows, rows)?
        }
    })
}
fn adapter_rows(
    gpu: &VulkanBackend,
    p: &RequestProjection,
    inputs: &[&GpuBuffer],
) -> Result<GpuBuffer> {
    if inputs.len() == 1 {
        let h = gpu.matmul_buffers(&p.a, inputs[0], p.rank, p.input, 1)?;
        let d = gpu.matmul_buffers(&p.b, &h, p.output, p.rank, 1)?;
        return Ok(gpu.binary_buffers(BinaryOp::Mul, &d, &p.scale)?);
    }
    let x = pack(gpu, inputs)?;
    let x = gpu.transpose_matrix_buffer(&x, inputs.len(), p.input)?;
    let h = gpu.matmul_buffers(&p.a, &x, p.rank, p.input, inputs.len())?;
    let d = gpu.matmul_buffers(&p.b, &h, p.output, p.rank, inputs.len())?;
    let d = gpu.transpose_matrix_buffer(&d, p.output, inputs.len())?;
    // Native repeat of immutable output-vector scaling; no per-request
    // scale tensor upload and no intermediate tensor readback.
    let scale = pack(gpu, &vec![&p.scale; inputs.len()])?;
    Ok(gpu.binary_buffers(BinaryOp::Mul, &d, &scale)?)
}
struct Wave<'a, F> {
    gpu: &'a VulkanBackend,
    leases: Vec<Option<AdapterLease>>,
    report: &'a mut GroupedBatchReport,
    validation: &'a mut u64,
    cancel: &'a mut F,
}
impl<F: FnMut() -> bool> Wave<'_, F> {
    fn project(
        &mut self,
        matrix: &DeviceMatrix,
        inputs: &[GpuBuffer],
        bias: Option<&GpuBuffer>,
        name: &str,
    ) -> Result<Vec<GpuBuffer>> {
        check_cancel(self.cancel)?;
        if inputs.len() != self.leases.len() {
            return Err(Error::Invalid("grouped input count"));
        }
        let count = inputs.len();
        let refs = inputs.iter().collect::<Vec<_>>();
        let stacked = pack(self.gpu, &refs)?;
        let mut base = project_rows(self.gpu, matrix, &stacked, count)?;
        add_count(&mut self.report.base_projection_dispatches, 1)?;
        add_count(&mut self.report.isolated_base_projection_calls, count)?;
        if let Some(b) = bias {
            base = self.gpu.add_bias_buffers(&base, b, count, matrix.rows)?;
        }
        // Group by exact content identity. Acquired leases bind identical
        // bytes and native context; separate equal leases are safe here.
        let mut grouped: BTreeMap<[u8; 32], (&RequestProjection, Vec<usize>)> = BTreeMap::new();
        for (i, a) in self.leases.iter().enumerate() {
            if let Some((a, p)) = a
                .as_ref()
                .and_then(|a| a.0.projections.get(name).map(|p| (a, p)))
            {
                let (_, indices) = grouped
                    .entry(a.identity())
                    .or_insert_with(|| (p, Vec::new()));
                indices.push(i);
            }
        }
        if !grouped.is_empty() {
            let mut slots = Vec::with_capacity(count);
            slots.resize_with(count, || None);
            for (p, indices) in grouped.values() {
                check_cancel(self.cancel)?;
                let selected = indices.iter().map(|&i| &inputs[i]).collect::<Vec<_>>();
                let delta = adapter_rows(self.gpu, p, &selected)?;
                add_count(&mut self.report.adapter_projection_groups, 1)?;
                add_count(&mut self.report.adapter_matmul_dispatches, 2)?;
                add_count(
                    &mut self.report.isolated_adapter_matmul_calls,
                    checked_mul(indices.len(), 2)?,
                )?;
                let rows = split(self.gpu, delta, selected.len(), matrix.rows)?;
                for (&i, row) in indices.iter().zip(rows) {
                    slots[i] = Some(row);
                }
            }
            // Device-native scatter/gather: restore original request order
            // by packing selected row allocations into destination offsets.
            // The single zero row (if required) is explicit setup traffic.
            let zero = if slots.iter().any(Option::is_none) {
                Some(self.gpu.upload(&constant(matrix.rows, 0.)?)?)
            } else {
                None
            };
            let ordered = slots
                .iter()
                .map(|s| {
                    s.as_ref()
                        .or(zero.as_ref())
                        .ok_or(Error::Invalid("missing grouped delta"))
                })
                .collect::<Result<Vec<_>>>()?;
            let delta = pack(self.gpu, &ordered)?;
            base = self.gpu.binary_buffers(BinaryOp::Add, &base, &delta)?;
        }
        ensure_finite(self.gpu, &base, "grouped projection", self.validation)?;
        split(self.gpu, base, count, matrix.rows)
    }
    fn norm_rows(
        &mut self,
        values: &[GpuBuffer],
        scale: &GpuBuffer,
        width: usize,
        eps: f32,
    ) -> Result<Vec<GpuBuffer>> {
        let count = values.len();
        let joined = pack(self.gpu, &values.iter().collect::<Vec<_>>())?;
        let out = norm(self.gpu, &joined, scale, count, width, eps, self.validation)?;
        split(self.gpu, out, count, width)
    }
    fn binary_rows(
        &mut self,
        left: &[GpuBuffer],
        right: &[GpuBuffer],
        width: usize,
        op: BinaryOp,
    ) -> Result<Vec<GpuBuffer>> {
        if left.len() != right.len() {
            return Err(Error::Invalid("grouped residual arity"));
        }
        let l = pack(self.gpu, &left.iter().collect::<Vec<_>>())?;
        let r = pack(self.gpu, &right.iter().collect::<Vec<_>>())?;
        let z = self.gpu.binary_buffers(op, &l, &r)?;
        ensure_finite(self.gpu, &z, "grouped binary", self.validation)?;
        split(self.gpu, z, left.len(), width)
    }
}

fn attention_lane(
    model: &VulkanModel,
    layer: &DeviceLayer,
    lane: &mut Lane,
    layer_id: usize,
    qkv: (GpuBuffer, GpuBuffer, GpuBuffer),
    coefficients: &RotaryStep,
    validation: &mut u64,
) -> Result<GpuBuffer> {
    let (mut q, mut k, v) = qkv;
    let gpu = &model.gpu;
    let c = &model.config;
    let hd = model.hd;
    let eps = c.epsilon as f32;
    if let Some(w) = &layer.query_norm {
        q = norm(gpu, &q, w, c.query_heads, hd, eps, validation)?;
    }
    if let Some(w) = &layer.key_norm {
        k = norm(gpu, &k, w, c.kv_heads, hd, eps, validation)?;
    }
    q = model
        .rotary
        .apply(gpu, &q, &coefficients.cos_q, &coefficients.sin_q)?;
    k = model
        .rotary
        .apply(gpu, &k, &coefficients.cos_kv, &coefficients.sin_kv)?;
    ensure_finite(gpu, &q, "grouped rotary query", validation)?;
    ensure_finite(gpu, &k, "grouped rotary key", validation)?;
    if let Some(g) = &model.gemma {
        q = gpu.binary_buffers(BinaryOp::Mul, &q, &g.query_scale)?;
    }
    let group = c.query_heads / c.kv_heads;
    let mut heads_out = Vec::new();
    for (h, head) in lane.cache[layer_id].iter_mut().enumerate() {
        let start = h * hd;
        let end = start + hd;
        let hk = gpu
            .copy_device_buffer(&k, start..end, TransferBudget::UNLIMITED)?
            .0;
        let hv = gpu
            .copy_device_buffer(&v, start..end, TransferBudget::UNLIMITED)?
            .0;
        let next = append_head(gpu, head.as_ref(), hk, hv, lane.position, hd)?;
        let q_start = h * group * hd;
        let q_end = q_start + group * hd;
        let query = gpu
            .copy_device_buffer(&q, q_start..q_end, TransferBudget::UNLIMITED)?
            .0;
        let attended = gpu.scaled_dot_product_attention_buffers(
            &query,
            &next.key,
            &next.value,
            AttentionShape {
                batches: 1,
                query_rows: group,
                key_rows: lane.position + 1,
                head_width: hd,
                value_width: hd,
            },
            AttentionOptions {
                causal: false,
                mask: None,
                scale: Some(if model.gemma.is_some() {
                    1.
                } else {
                    1. / (hd as f32).sqrt()
                }),
            },
        )?;
        *head = Some(next);
        heads_out.push(attended);
    }
    if heads_out.is_empty() {
        return Err(Error::Invalid("grouped attention heads"));
    }
    let out = pack(gpu, &heads_out.iter().collect::<Vec<_>>())?;
    ensure_finite(gpu, &out, "grouped attention", validation)?;
    Ok(out)
}
fn native_wave(
    model: &VulkanModel,
    lanes: &mut [Lane],
    report: &mut GroupedBatchReport,
    validation: &mut u64,
    cancel: &mut impl FnMut() -> bool,
) -> Result<Vec<GpuBuffer>> {
    let gpu = &model.gpu;
    let c = &model.config;
    let eps = c.epsilon as f32;
    let mut state = reserve(lanes.len())?;
    let mut rotary = reserve(lanes.len())?;
    for lane in lanes.iter() {
        check_cancel(cancel)?;
        let mut x = model.embedding.embedding(gpu, lane.token)?;
        if let Some(g) = &model.gemma {
            x = gpu.binary_buffers(BinaryOp::Mul, &x, &g.embedding_scale)?;
        }
        ensure_finite(gpu, &x, "grouped embedding", validation)?;
        state.push(x);
        rotary.push(model.rotary.step(gpu, lane.position)?);
    }
    let mut wave = Wave {
        gpu,
        leases: lanes.iter().map(|x| x.adapter.clone()).collect(),
        report,
        validation,
        cancel,
    };
    for (i, layer) in model.layers.iter().enumerate() {
        check_cancel(wave.cancel)?;
        let n = wave.norm_rows(&state, &layer.attention_norm, c.width, eps)?;
        let q = wave.project(
            &layer.query,
            &n,
            layer.query_bias.as_ref(),
            &format!("blk.{i}.attn_q"),
        )?;
        let k = wave.project(
            &layer.key,
            &n,
            layer.key_bias.as_ref(),
            &format!("blk.{i}.attn_k"),
        )?;
        let v = wave.project(
            &layer.value,
            &n,
            layer.value_bias.as_ref(),
            &format!("blk.{i}.attn_v"),
        )?;
        let mut attended = reserve(lanes.len())?;
        for (j, ((q, k), v)) in q.into_iter().zip(k).zip(v).enumerate() {
            check_cancel(wave.cancel)?;
            attended.push(attention_lane(
                model,
                layer,
                &mut lanes[j],
                i,
                (q, k, v),
                &rotary[j],
                wave.validation,
            )?);
        }
        let a = wave.project(
            &layer.output,
            &attended,
            None,
            &format!("blk.{i}.attn_output"),
        )?;
        state = wave.binary_rows(&state, &a, c.width, BinaryOp::Add)?;
        let n = wave.norm_rows(&state, &layer.ffn_norm, c.width, eps)?;
        let gate = wave.project(&layer.gate, &n, None, &format!("blk.{i}.ffn_gate"))?;
        let up = wave.project(&layer.up, &n, None, &format!("blk.{i}.ffn_up"))?;
        let gate = pack(gpu, &gate.iter().collect::<Vec<_>>())?;
        let up = pack(gpu, &up.iter().collect::<Vec<_>>())?;
        // Gemma's GELU coefficients are row-width buffers. Apply per-row
        // rather than broadcast an incompatible coefficient shape.
        let gate = match &model.gemma {
            None => gpu.unary_buffer(UnaryOp::Silu, &gate)?,
            Some(g) => {
                let rows = split(gpu, gate, lanes.len(), layer.gate.rows)?;
                let activated = rows
                    .iter()
                    .map(|r| g.gelu(gpu, r))
                    .collect::<Result<Vec<_>>>()?;
                pack(gpu, &activated.iter().collect::<Vec<_>>())?
            }
        };
        let ff = gpu.binary_buffers(BinaryOp::Mul, &gate, &up)?;
        ensure_finite(gpu, &ff, "grouped FFN", wave.validation)?;
        let ff = split(gpu, ff, lanes.len(), layer.gate.rows)?;
        let down = wave.project(&layer.down, &ff, None, &format!("blk.{i}.ffn_down"))?;
        state = wave.binary_rows(&state, &down, c.width, BinaryOp::Add)?;
    }
    let n = wave.norm_rows(&state, &model.final_norm, c.width, eps)?;
    wave.project(
        model.merged_output.as_ref().unwrap_or(&model.output),
        &n,
        model.output_bias.as_ref(),
        "output",
    )
}

fn preflight(
    sessions: &[Session<'_>],
    tokens: &[&[usize]],
    limits: GroupedBatchLimits,
) -> Result<usize> {
    if sessions.is_empty()
        || sessions.len() != tokens.len()
        || sessions.len() > limits.max_requests
        || limits.max_requests > 4096
    {
        return Err(Error::Limit("grouped request count"));
    }
    let m = sessions[0].model;
    if m.adapter.is_some() {
        return Err(Error::Unsupported(
            "legacy mutable head adapter not supported by grouped request decode",
        ));
    }
    let mut total = 0usize;
    let mut terms = 0usize;
    let mut maxactive = 0usize;
    for (s, t) in sessions.iter().zip(tokens) {
        if !std::ptr::eq(m, s.model) {
            return Err(Error::Invalid("grouped request model identity"));
        }
        s.preflight(t)?;
        total = checked_add(total, t.len())?;
        maxactive = checked_add(maxactive, usize::from(!t.is_empty()))?;
        let projection = checked_add(
            m.projection_terms,
            s.request_adapter.as_ref().map_or(0, |a| a.0.terms),
        )?;
        terms = checked_add(terms, checked_mul(t.len(), projection)?)?;
        let cost = checked_mul(
            checked_mul(checked_mul(m.config.query_heads, m.hd)?, 2)?,
            m.config.layers,
        )?;
        for pos in s.position..checked_add(s.position, t.len())? {
            terms = checked_add(terms, checked_mul(pos + 1, cost)?)?;
        }
    }
    let mut width = m.config.width.max(m.config.vocab);
    for layer in &m.layers {
        for matrix in [
            &layer.query,
            &layer.key,
            &layer.value,
            &layer.output,
            &layer.gate,
            &layer.up,
            &layer.down,
        ] {
            width = width.max(matrix.rows).max(matrix.cols);
        }
    }
    if total > limits.max_total_tokens
        || terms > limits.max_total_dot_terms
        || checked_mul(maxactive, width)? > limits.max_wave_elements
    {
        return Err(Error::Limit("grouped batch token/work/wave cap"));
    }
    if checked_mul(total, m.config.vocab)? > m.limits.max_output_elements {
        return Err(Error::Limit("grouped output elements"));
    }
    Ok(total)
}
struct CandidateBatch<'a> {
    sessions: Vec<Session<'a>>,
    outputs: Vec<Vec<GpuBuffer>>,
    report: GroupedBatchReport,
    before: aixr_vulkan::ExecutionStats,
}
fn build<'a>(
    sessions: &[Session<'a>],
    tokens: &[&[usize]],
    limits: GroupedBatchLimits,
    cancel: &mut impl FnMut() -> bool,
) -> Result<CandidateBatch<'a>> {
    let total = preflight(sessions, tokens, limits)?;
    check_cancel(cancel)?;
    let m = sessions[0].model;
    let before = m.gpu.stats();
    let mut candidates = sessions.iter().map(Session::fork).collect::<Vec<_>>();
    let mut outputs = tokens.iter().map(|_| Vec::new()).collect::<Vec<_>>();
    let mut report = GroupedBatchReport {
        tokens: total,
        ..Default::default()
    };
    let mut validation = 0;
    let rounds = tokens.iter().map(|x| x.len()).max().unwrap_or(0);
    for round in 0..rounds {
        check_cancel(cancel)?;
        let active = tokens
            .iter()
            .enumerate()
            .filter_map(|(i, t)| t.get(round).map(|&token| (i, token)))
            .collect::<Vec<_>>();
        report.max_active = report.max_active.max(active.len());
        let mut lanes = reserve(active.len())?;
        for &(i, token) in &active {
            let s = &candidates[i];
            let prefix = checked_mul(
                checked_mul(
                    checked_mul(checked_mul(s.position, m.config.layers)?, m.config.kv_heads)?,
                    m.hd,
                )?,
                8,
            )?;
            add_count(&mut report.logical_prefix_copy_bytes, prefix)?;
            lanes.push(Lane {
                token,
                position: s.position,
                cache: s.cache.clone(),
                adapter: s.request_adapter.clone(),
            });
        }
        let result = native_wave(m, &mut lanes, &mut report, &mut validation, cancel)?;
        check_cancel(cancel)?;
        for (((i, _), lane), out) in active.into_iter().zip(lanes).zip(result) {
            candidates[i].cache = lane.cache;
            candidates[i].position += 1;
            outputs[i].push(out);
        }
        add_count(&mut report.waves, 1)?;
    }
    report.validation_readback_bytes = validation;
    Ok(CandidateBatch {
        sessions: candidates,
        outputs,
        report,
        before,
    })
}
fn publish<'a>(
    sessions: &mut [Session<'a>],
    batch: CandidateBatch<'a>,
    readback: u64,
) -> Result<(Vec<Vec<GpuBuffer>>, GroupedBatchReport)> {
    let payloads = batch
        .sessions
        .iter()
        .map(Session::cache_payload_bytes)
        .collect::<Result<Vec<_>>>()?;
    let mut report = batch.report;
    let after = sessions[0].model.gpu.stats();
    let before = batch.before;
    report.native_dispatches = after.dispatches.saturating_sub(before.dispatches);
    report.native_submissions = after.submissions.saturating_sub(before.submissions);
    report.tensor_upload_bytes = after
        .tensor_upload_bytes
        .saturating_sub(before.tensor_upload_bytes);
    report.parameter_upload_bytes = after
        .parameter_upload_bytes
        .saturating_sub(before.parameter_upload_bytes);
    report.device_copy_bytes = after
        .device_copy_bytes
        .saturating_sub(before.device_copy_bytes);
    report.validation_readback_bytes = report.validation_readback_bytes.saturating_add(
        after
            .validation_download_bytes
            .saturating_sub(before.validation_download_bytes),
    );
    report.explicit_logit_readback_bytes = readback;
    for (((old, new), out), payload) in sessions
        .iter_mut()
        .zip(batch.sessions)
        .zip(&batch.outputs)
        .zip(payloads)
    {
        old.cache = new.cache;
        old.position = new.position;
        // Global dispatch/transfer counters belong to the grouped Report,
        // not each individual request. Preserve per-request token/cache.
        old.report = DecodeReport {
            tokens: out.len(),
            cache_payload_bytes: payload,
            ..Default::default()
        };
    }
    Ok((batch.outputs, report))
}
/// Native resident grouped decoding, with atomic all-request publication
/// after the final cancellation check. Explicit output download is caller-owned.
pub fn append_grouped_requests_device<'a>(
    sessions: &mut [Session<'a>],
    tokens: &[&[usize]],
    limits: GroupedBatchLimits,
    mut cancel: impl FnMut() -> bool,
) -> Result<(Vec<Vec<GpuBuffer>>, GroupedBatchReport)> {
    let batch = build(sessions, tokens, limits, &mut cancel)?;
    check_cancel(&mut cancel)?;
    publish(sessions, batch, 0)
}
/// Same native grouped execution with explicit final-logit readback;
/// failures or cancellation before publish leave every original KV intact.
pub fn append_grouped_requests<'a>(
    sessions: &mut [Session<'a>],
    tokens: &[&[usize]],
    limits: GroupedBatchLimits,
    mut cancel: impl FnMut() -> bool,
) -> Result<(Vec<Vec<Vec<f32>>>, GroupedBatchReport)> {
    let batch = build(sessions, tokens, limits, &mut cancel)?;
    let gpu = &sessions[0].model.gpu;
    let mut result = reserve(batch.outputs.len())?;
    let mut bytes = 0u64;
    for rows in &batch.outputs {
        let mut collected = reserve(rows.len())?;
        for row in rows {
            check_cancel(&mut cancel)?;
            let values = gpu.download(row)?;
            if values.iter().any(|v| !v.is_finite()) {
                return Err(Error::NonFinite("grouped logit readback"));
            }
            bytes = bytes
                .checked_add(row.logical_bytes())
                .ok_or(Error::Overflow)?;
            collected.push(values);
        }
        result.push(collected);
    }
    check_cancel(&mut cancel)?;
    let (_, report) = publish(sessions, batch, bytes)?;
    Ok((result, report))
}
