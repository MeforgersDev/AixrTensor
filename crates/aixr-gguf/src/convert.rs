//! A bounded two-pass mixed-precision converter, with a real activation
//! second-moment profile and measured per-weight reconstruction error. The
//! measured diagonal error is a proxy, not a claim of entire model accuracy.
use crate::{
    encoder::{decode_block, encode_block, EncodeType},
    writer::{self, TensorSpec, WritePlan, WriteResult},
    Error, Gguf, Limits, Result, TensorData, Type, Value,
};
use std::{
    collections::{BTreeMap, BTreeSet},
    io::Write,
    path::Path,
};

#[derive(Debug, Clone)]
pub struct Calibration {
    importance: Vec<f64>,
    samples: usize,
}
impl Calibration {
    /// Activation row moments E[x_j^2]. Normalize by maximum so scores
    /// remain stable for very large finite f32 activations. The corresponding
    /// weighted relative error is invariant under this common scaling.
    pub fn from_rows(width: usize, rows: &[f32], max_samples: usize) -> Result<Self> {
        if width == 0
            || rows.is_empty()
            || !rows.len().is_multiple_of(width)
            || rows.len() / width > max_samples
            || rows.iter().any(|x| !x.is_finite())
        {
            return Err(Error::Invalid("calibration rows"));
        }
        let mut importance = Vec::new();
        importance
            .try_reserve_exact(width)
            .map_err(|_| Error::Limit("calibration allocation"))?;
        importance.resize(width, 0.);
        for row in rows.chunks_exact(width) {
            for (m, &x) in importance.iter_mut().zip(row) {
                let x = f64::from(x);
                *m += x * x;
            }
        }
        let max = importance.iter().copied().fold(0., f64::max);
        if max == 0. || !max.is_finite() {
            return Err(Error::Invalid("calibration has no finite energy"));
        }
        for m in &mut importance {
            *m /= max;
        }
        Ok(Self {
            importance,
            samples: rows.len() / width,
        })
    }
    pub fn importance(&self) -> &[f64] {
        &self.importance
    }
    pub fn samples(&self) -> usize {
        self.samples
    }
}
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct ErrorGate {
    pub max_abs: f64,
    pub max_relative_l2: f64,
    pub max_weighted_relative_l2: f64,
}
impl ErrorGate {
    fn validate(self) -> Result<()> {
        if [
            self.max_abs,
            self.max_relative_l2,
            self.max_weighted_relative_l2,
        ]
        .iter()
        .all(|x| x.is_finite() && *x >= 0.)
        {
            Ok(())
        } else {
            Err(Error::Invalid("error gate"))
        }
    }
    fn accepts(self, m: Metrics) -> bool {
        m.max_abs <= self.max_abs
            && m.relative_l2 <= self.max_relative_l2
            && m.weighted_relative_l2 <= self.max_weighted_relative_l2
    }
}
#[derive(Debug, Clone)]
pub struct Rule {
    pub candidates: Vec<EncodeType>,
    pub gate: ErrorGate,
    /// If no format qualifies, keep exact original bytes only when explicitly
    /// allowed. This never permits a failing encoding to be published.
    pub preserve_on_failure: bool,
}
impl Rule {
    fn validate(&self) -> Result<()> {
        self.gate.validate()?;
        if self.candidates.is_empty() || self.candidates.len() > 10 {
            return Err(Error::Invalid("candidate count"));
        }
        let mut seen = BTreeSet::new();
        if self
            .candidates
            .iter()
            .any(|f| !seen.insert(f.dtype().wire_id()))
        {
            return Err(Error::Invalid("duplicate candidate"));
        }
        Ok(())
    }
}
#[derive(Debug, Clone)]
pub struct Policy {
    /// Default applies to rank-2 or higher weights, preserving vectors.
    pub matrix: Rule,
    /// Exact tensor names; unknown names are rejected (no typo silently
    /// turns into a different quantization policy).
    pub per_tensor: BTreeMap<String, Rule>,
    /// GGUF 'blk.N.' prefix, overridden by exact tensor names.
    pub per_layer: BTreeMap<usize, Rule>,
    /// Optional per-matrix calibration profiles, using native GGUF fastest
    /// dimension (matrix input width) in original coordinate order.
    pub calibration: BTreeMap<String, Calibration>,
    pub max_total_elements: usize,
    pub max_candidate_elements: usize,
    pub max_output_bytes: usize,
}
#[derive(Debug, Clone, Copy, PartialEq, Default)]
pub struct Metrics {
    pub elements: usize,
    pub max_abs: f64,
    pub relative_l2: f64,
    pub weighted_relative_l2: f64,
    pub rmse: f64,
}
#[derive(Debug, Clone, PartialEq)]
pub enum CandidateStatus {
    Measured { metrics: Metrics, accepted: bool },
    IncompatibleWidth,
    NotSmaller,
    EncodingRejected(&'static str),
}
#[derive(Debug, Clone, PartialEq)]
pub struct CandidateReport {
    pub format: EncodeType,
    pub bytes: Option<usize>,
    pub status: CandidateStatus,
}
#[derive(Debug, Clone, PartialEq)]
pub enum Decision {
    PreserveVector,
    PreserveFallback,
    Convert(EncodeType),
    PreserveExplicit,
}
#[derive(Debug, Clone, PartialEq)]
pub struct TensorReport {
    pub name: String,
    pub layer: Option<usize>,
    pub input_type: Type,
    pub output_type: Type,
    pub input_bytes: usize,
    pub output_bytes: usize,
    pub calibration_samples: usize,
    pub decision: Decision,
    pub candidates: Vec<CandidateReport>,
}
#[derive(Debug, Clone, PartialEq)]
pub struct ConversionReport {
    pub tensors: Vec<TensorReport>,
    pub input_payload_bytes: usize,
    pub output_payload_bytes: usize,
    pub output_file_bytes: usize,
    pub candidate_elements: usize,
    pub calibration_profiles: usize,
}
struct Moments {
    n: usize,
    abs: f64,
    err: f64,
    base: f64,
    werr: f64,
    wbase: f64,
}
fn ratio(n: f64, d: f64) -> f64 {
    if d == 0. {
        if n == 0. {
            0.
        } else {
            f64::INFINITY
        }
    } else {
        (n / d).sqrt()
    }
}
impl Moments {
    fn new() -> Self {
        Self {
            n: 0,
            abs: 0.,
            err: 0.,
            base: 0.,
            werr: 0.,
            wbase: 0.,
        }
    }
    fn add(&mut self, x: f32, y: f32, w: f64) -> Result<()> {
        if !x.is_finite() || !y.is_finite() {
            return Err(Error::Invalid("nonfinite candidate"));
        }
        let x = f64::from(x);
        let y = f64::from(y);
        let e = x - y;
        self.n += 1;
        self.abs = self.abs.max(e.abs());
        self.err += e * e;
        self.base += x * x;
        self.werr += w * e * e;
        self.wbase += w * x * x;
        Ok(())
    }
    fn finish(self) -> Metrics {
        Metrics {
            elements: self.n,
            max_abs: self.abs,
            relative_l2: ratio(self.err, self.base),
            weighted_relative_l2: ratio(self.werr, self.wbase),
            rmse: if self.n == 0 {
                0.
            } else {
                (self.err / self.n as f64).sqrt()
            },
        }
    }
}
/// Block cursor decodes at most a single source block and a single destination
/// block at a time, including conversion from pre-existing grouped formats.
struct Cursor<'a> {
    dtype: Type,
    remaining: &'a [u8],
    buf: [f32; 256],
    pos: usize,
    n: usize,
}
impl<'a> Cursor<'a> {
    fn new(t: &TensorData<'a, '_>) -> Self {
        Self {
            dtype: t.descriptor().dtype,
            remaining: t.bytes(),
            buf: [0.; 256],
            pos: 0,
            n: 0,
        }
    }
    fn read(&mut self, out: &mut [f32]) -> Result<()> {
        let mut done = 0;
        while done < out.len() {
            if self.pos == self.n {
                let (n, b) = self.dtype.block();
                let raw = self.remaining.get(..b).ok_or(Error::Truncated)?;
                self.remaining = &self.remaining[b..];
                self.n = n;
                self.pos = 0;
                decode_block(self.dtype, raw, &mut self.buf[..n])?;
            }
            let n = (out.len() - done).min(self.n - self.pos);
            out[done..done + n].copy_from_slice(&self.buf[self.pos..self.pos + n]);
            self.pos += n;
            done += n;
        }
        Ok(())
    }
    fn exhausted(&self) -> bool {
        self.remaining.is_empty() && self.pos == self.n
    }
}
fn converted(
    t: &TensorData<'_, '_>,
    format: EncodeType,
    calibration: Option<&Calibration>,
    mut bytes: impl FnMut(&[u8]) -> WriteResult<()>,
) -> WriteResult<Metrics> {
    let (n, b) = format.dtype().block();
    let d = t.descriptor();
    let width = d.dimensions[0];
    let mut c = Cursor::new(t);
    let mut x = [0.; 256];
    let mut y = [0.; 256];
    let mut w = [1.; 256];
    let mut packed = [0; 292];
    let mut m = Moments::new();
    for i in (0..d.elements).step_by(n) {
        c.read(&mut x[..n])?;
        if let Some(cal) = calibration {
            w[..n].copy_from_slice(&cal.importance[(i % width)..(i % width) + n]);
        }
        encode_block(format, &x[..n], &w[..n], &mut packed[..b])?;
        decode_block(format.dtype(), &packed[..b], &mut y[..n])?;
        for (&x, (&y, &w)) in x[..n].iter().zip(y[..n].iter().zip(&w[..n])) {
            m.add(x, y, w)?;
        }
        bytes(&packed[..b])?;
    }
    if !c.exhausted() {
        return Err(Error::Invalid("incomplete tensor conversion").into());
    }
    Ok(m.finish())
}
fn output_size(elements: usize, dtype: Type) -> Result<usize> {
    let (n, b) = dtype.block();
    (elements / n).checked_mul(b).ok_or(Error::Overflow)
}
fn layer(name: &str) -> Option<usize> {
    name.strip_prefix("blk.")?.split_once('.')?.0.parse().ok()
}
fn validate_policy(g: &Gguf<'_>, policy: &Policy, limits: &Limits) -> Result<()> {
    if g.is_borrowed_index() {
        return Err(Error::Invalid("borrowed layout needs explicit conversion"));
    }
    if policy.max_total_elements == 0
        || policy.max_candidate_elements == 0
        || policy.max_output_bytes == 0
    {
        return Err(Error::Invalid("conversion limits"));
    }
    policy.matrix.validate()?;
    for (name, rule) in &policy.per_tensor {
        g.tensor(name)?;
        rule.validate()?;
    }
    let layers: BTreeSet<_> = g
        .descriptors()
        .iter()
        .filter_map(|t| layer(t.name))
        .collect();
    for (i, r) in &policy.per_layer {
        if !layers.contains(i) {
            return Err(Error::Invalid("unknown layer override"));
        }
        r.validate()?;
    }
    for (name, cal) in &policy.calibration {
        let d = g.tensor(name)?;
        if d.descriptor().dimensions.len() < 2
            || d.descriptor().dimensions[0] != cal.importance.len()
        {
            return Err(Error::Invalid("calibration width"));
        }
    }
    let mut n = 0usize;
    for d in g.descriptors() {
        n = n.checked_add(d.elements).ok_or(Error::Overflow)?;
        if d.elements > limits.max_elements || n > policy.max_total_elements {
            return Err(Error::Limit("conversion elements"));
        }
    }
    if g.metadata.keys().any(|k| k.starts_with("split.")) {
        return Err(Error::Invalid("unjoined shard metadata"));
    }
    Ok(())
}
fn format_type(d: Type) -> Option<EncodeType> {
    Some(match d {
        Type::F32 => EncodeType::F32,
        Type::F16 => EncodeType::F16,
        Type::Bf16 => EncodeType::Bf16,
        Type::Q4_0 => EncodeType::Q4_0,
        Type::Q8_0 => EncodeType::Q8_0,
        Type::Q2K => EncodeType::Q2K,
        Type::Q3K => EncodeType::Q3K,
        Type::Q4K => EncodeType::Q4K,
        Type::Q5K => EncodeType::Q5K,
        Type::Q6K => EncodeType::Q6K,
        Type::Tq1_0 => EncodeType::Tq1_0,
        Type::Tq2_0 => EncodeType::Tq2_0,
        Type::Ptq1_0 => EncodeType::Ptq1_0,
        Type::Iq4Nl => EncodeType::Iq4Nl,
        Type::Iq4Xs => EncodeType::Iq4Xs,
        Type::Iq2Xxs => EncodeType::Iq2Xxs,
        Type::Iq2Xs => EncodeType::Iq2Xs,
        Type::Iq3Xxs => EncodeType::Iq3Xxs,
        Type::Iq1S => EncodeType::Iq1S,
        Type::Iq3S => EncodeType::Iq3S,
        Type::Iq2S => EncodeType::Iq2S,
        Type::Iq1M => EncodeType::Iq1M,
        Type::Q8K => return None,
    })
}
/// Prepared conversion holds the exact immutable source and policy reference;
/// its measured plan cannot be accidentally applied to stale changed bytes.
pub struct Conversion<'a, 'b> {
    source: &'b Gguf<'a>,
    policy: &'b Policy,
    write: WritePlan<'a>,
    report: ConversionReport,
}
impl Conversion<'_, '_> {
    pub fn report(&self) -> &ConversionReport {
        &self.report
    }
    pub fn write_to(&self, sink: impl Write) -> WriteResult<()> {
        self.write
            .write_to(sink, |spec, sink| self.payload(spec, sink))
    }
    pub fn write_atomic(&self, path: &Path) -> WriteResult<()> {
        self.write
            .write_atomic(path, |spec, sink| self.payload(spec, sink))
    }
    fn payload(&self, spec: &TensorSpec<'_>, sink: &mut dyn Write) -> WriteResult<()> {
        let t = self.source.tensor(spec.name)?;
        let r = &self.report.tensors[*self
            .source
            .index
            .get(spec.name)
            .ok_or(Error::MissingTensor)?];
        if let Decision::Convert(format) = r.decision {
            let m = converted(&t, format, self.policy.calibration.get(spec.name), |raw| {
                sink.write_all(raw)?;
                Ok(())
            })?;
            if !r.candidates.iter().any(|c|c.format==format&&matches!(c.status,CandidateStatus::Measured{metrics,accepted:true} if metrics==m)){
                return Err(Error::Invalid("conversion replay mismatch").into())
            }
        } else {
            sink.write_all(t.bytes())?;
        }
        Ok(())
    }
}
pub fn prepare<'a, 'b>(
    source: &'b Gguf<'a>,
    policy: &'b Policy,
    limits: &Limits,
) -> WriteResult<Conversion<'a, 'b>> {
    validate_policy(source, policy, limits)?;
    let mut report = ConversionReport {
        tensors: Vec::new(),
        input_payload_bytes: 0,
        output_payload_bytes: 0,
        output_file_bytes: 0,
        candidate_elements: 0,
        calibration_profiles: policy.calibration.len(),
    };
    let mut specs = Vec::new();
    let mut predominance = BTreeMap::<u32, (usize, EncodeType)>::new();
    for d in source.descriptors() {
        let l = layer(d.name);
        let calibration = policy.calibration.get(d.name);
        let explicit = policy
            .per_tensor
            .get(d.name)
            .or_else(|| l.and_then(|l| policy.per_layer.get(&l)));
        // Layer rules never touch norm/bias vectors by default; an explicit
        // tensor rule can deliberately convert vectors.
        let chosen_rule = policy
            .per_tensor
            .get(d.name)
            .or(if d.dimensions.len() >= 2 {
                explicit.or(Some(&policy.matrix))
            } else {
                None
            });
        let mut r = TensorReport {
            name: d.name.to_owned(),
            layer: l,
            input_type: d.dtype,
            output_type: d.dtype,
            input_bytes: d.bytes,
            output_bytes: d.bytes,
            calibration_samples: calibration.map_or(0, Calibration::samples),
            decision: Decision::PreserveVector,
            candidates: Vec::new(),
        };
        if let Some(rule) = chosen_rule {
            let mut best: Option<(usize, EncodeType)> = None;
            for &format in &rule.candidates {
                let dtype = format.dtype();
                if d.dimensions[0] % dtype.block().0 != 0 {
                    r.candidates.push(CandidateReport {
                        format,
                        bytes: None,
                        status: CandidateStatus::IncompatibleWidth,
                    });
                    continue;
                }
                let bytes = output_size(d.elements, dtype)?;
                let status = if bytes > d.bytes {
                    CandidateStatus::NotSmaller
                } else if dtype == d.dtype {
                    // Exact preserved bytes, no decode/re-encode of an
                    // already quantized or NaN-containing original.
                    let metrics = Metrics {
                        elements: d.elements,
                        ..Metrics::default()
                    };
                    if best.is_none_or(|(n, _)| bytes < n) {
                        best = Some((bytes, format))
                    }
                    CandidateStatus::Measured {
                        metrics,
                        accepted: true,
                    }
                } else {
                    report.candidate_elements = report
                        .candidate_elements
                        .checked_add(d.elements)
                        .ok_or(Error::Overflow)?;
                    if report.candidate_elements > policy.max_candidate_elements {
                        return Err(Error::Limit("candidate elements").into());
                    }
                    match converted(&source.tensor(d.name)?, format, calibration, |_| Ok(())) {
                        Ok(metrics) => {
                            let accepted = rule.gate.accepts(metrics);
                            if accepted && best.is_none_or(|(n, _)| bytes < n) {
                                best = Some((bytes, format))
                            }
                            CandidateStatus::Measured { metrics, accepted }
                        }
                        Err(writer::WriteError::Format(Error::Invalid(msg))) => {
                            CandidateStatus::EncodingRejected(msg)
                        }
                        Err(e) => return Err(e),
                    }
                };
                r.candidates.push(CandidateReport {
                    format,
                    bytes: Some(bytes),
                    status,
                });
            }
            match best {
                Some((n, f)) => {
                    r.output_bytes = n;
                    r.output_type = f.dtype();
                    r.decision = if f.dtype() == d.dtype {
                        Decision::PreserveExplicit
                    } else {
                        Decision::Convert(f)
                    };
                }
                None if rule.preserve_on_failure => r.decision = Decision::PreserveFallback,
                None => return Err(Error::Invalid("no qualifying quantization format").into()),
            }
        }
        // "Mostly" metadata records the format contributing most logical
        // matrix elements; actual tensor descriptor types remain authoritative.
        if d.dimensions.len() >= 2 {
            if let Some(f) = format_type(r.output_type) {
                let entry = predominance.entry(f.file_type()).or_insert((0, f));
                entry.0 = entry.0.checked_add(d.elements).ok_or(Error::Overflow)?;
            }
        }
        report.input_payload_bytes = report
            .input_payload_bytes
            .checked_add(r.input_bytes)
            .ok_or(Error::Overflow)?;
        report.output_payload_bytes = report
            .output_payload_bytes
            .checked_add(r.output_bytes)
            .ok_or(Error::Overflow)?;
        specs.push(TensorSpec {
            name: d.name,
            dimensions: d.dimensions.clone(),
            dtype: r.output_type,
        });
        report.tensors.push(r);
    }
    let mut metadata = source.metadata.clone();
    if let Some((&ft, _)) = predominance
        .iter()
        .max_by_key(|(ft, (n, _))| (*n, std::cmp::Reverse(**ft)))
    {
        metadata.insert("general.file_type", Value::U32(ft));
    }
    if specs.iter().any(|t| t.dtype.is_quantized()) {
        metadata.insert("general.quantization_version", Value::U32(2));
    }
    let write = writer::plan(&metadata, specs, limits, policy.max_output_bytes)?;
    report.output_file_bytes = write.total_bytes();
    Ok(Conversion {
        source,
        policy,
        write,
        report,
    })
}
