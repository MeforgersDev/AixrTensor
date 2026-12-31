use crate::error::*;
use aixr_typed_graph::{
    CancellationToken, DType, Data, ExecutionReport, Graph, Limits, Literal, SessionConfig,
    SessionError, TensorSet, TypedSession, WorkerConfig,
};
use serde::de::{Error as DeError, MapAccess, Visitor};
use serde::{Deserialize, Deserializer};
use std::{collections::BTreeMap, fmt};
pub const GRAPH_CAP: usize = 8 * 1024 * 1024;
pub const INPUT_CAP: usize = 32 * 1024 * 1024;
pub const GRAPH_LOGICAL_CAP: usize = 128 * 1024 * 1024;
pub const MAX_RESULT_BYTES: usize = 64 * 1024 * 1024;
pub struct Session {
    pub worker: TypedSession,
    pub output_names: Vec<String>,
    pub charge: usize,
    pub result_charge: usize,
}
pub struct OwnedResult {
    pub native_job_id: u64,
    pub worker_thread: String,
    pub names: Vec<String>,
    pub report: ExecutionReport,
    pub charge: usize,
}
fn err(code: Status, e: impl fmt::Display) -> Failure {
    Failure::new(code, e.to_string())
}
fn checked_add(a: usize, b: usize) -> Result<usize> {
    a.checked_add(b)
        .ok_or_else(|| Failure::new(OVERFLOW, "byte accounting overflow"))
}
fn limits(budget: usize) -> Limits {
    Limits {
        max_inputs: 256,
        max_nodes: 1024,
        max_outputs: 256,
        max_edges: 4096,
        max_rank: 16,
        max_elements: 8_388_608,
        max_logical_bytes: budget.min(GRAPH_LOGICAL_CAP),
        max_scalar_work: Limits::default().max_scalar_work,
        max_id_bytes: 128,
        max_file_bytes: GRAPH_CAP,
    }
}
// Deserialize the exact typed map rather than an intermediate floating or
// generic Value tree. Reject duplicate input names instead of silently
// overwriting an earlier literal.
struct UniqueInputs(TensorSet);
impl<'de> Deserialize<'de> for UniqueInputs {
    fn deserialize<D: Deserializer<'de>>(d: D) -> std::result::Result<Self, D::Error> {
        struct V;
        impl<'de> Visitor<'de> for V {
            type Value = UniqueInputs;
            fn expecting(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
                f.write_str("object mapping unique names to typed literals")
            }
            fn visit_map<A: MapAccess<'de>>(
                self,
                mut a: A,
            ) -> std::result::Result<Self::Value, A::Error> {
                let mut out = BTreeMap::new();
                while let Some(key) = a.next_key::<String>()? {
                    if key.is_empty() || key.contains('\0') || key.len() > 128 || out.len() >= 256 {
                        return Err(A::Error::custom("invalid input name/count"));
                    }
                    if out.contains_key(&key) {
                        return Err(A::Error::custom("duplicate input name"));
                    }
                    out.insert(key, a.next_value::<Literal>()?);
                }
                Ok(UniqueInputs(out))
            }
        }
        d.deserialize_map(V)
    }
}
impl Session {
    pub fn compile(bytes: &[u8], budget: usize) -> Result<Self> {
        if bytes.len() > GRAPH_CAP || bytes.is_empty() {
            return Err(Failure::new(LIMIT, "graph byte cap or empty graph"));
        }
        let g: Graph = serde_json::from_slice(bytes).map_err(|e| err(PARSE, e))?;
        // Enforce per-axis cap too, including empty shapes; bounds native
        // shape metadata used by broadcast/gather/reduction.
        for i in &g.inputs {
            if i.shape.iter().any(|&d| d > 8_388_608) {
                return Err(Failure::new(LIMIT, "input dimension exceeds limit"));
            }
        }
        if g.inputs.iter().any(|i| i.id.contains('\0'))
            || g.nodes.iter().any(|i| i.id.contains('\0'))
            || g.outputs.iter().any(|i| i.contains('\0'))
        {
            return Err(Failure::new(VALIDATION, "NUL in graph id"));
        }
        let names = g.outputs.clone();
        let worker = TypedSession::new(
            &g,
            &limits(budget),
            SessionConfig {
                workers: WorkerConfig {
                    workers: 2,
                    queue_capacity: 6,
                },
                max_inflight_jobs: 8,
                max_inflight_logical_bytes: 512 * 1024 * 1024,
            },
        )
        .map_err(native_error)?;
        let graph = worker.graph();
        if graph
            .values()
            .values()
            .any(|v| v.shape.iter().any(|&d| d > 8_388_608))
        {
            return Err(Failure::new(LIMIT, "derived dimension exceeds limit"));
        }
        // Charge full static cumulative graph logical bytes + serialized
        // byte length. Conservative proxy, not real allocator/RSS cap.
        let charge = checked_add(bytes.len(), graph.total_logical_bytes())?;
        let mut result_charge = 0;
        for n in &names {
            let v = graph
                .values()
                .get(n)
                .ok_or_else(|| Failure::new(INTERNAL, "validated output missing"))?;
            result_charge = checked_add(result_charge, v.logical_bytes)?;
        }
        if result_charge > MAX_RESULT_BYTES {
            return Err(Failure::new(LIMIT, "result logical byte cap"));
        }
        Ok(Self {
            worker,
            output_names: names,
            charge,
            result_charge,
        })
    }
    pub fn run(&self, input: &[u8], cancel: &CancellationToken) -> Result<OwnedResult> {
        if input.len() > INPUT_CAP || input.is_empty() {
            return Err(Failure::new(LIMIT, "input byte cap or empty input"));
        }
        let UniqueInputs(inputs) = serde_json::from_slice(input).map_err(|e| err(PARSE, e))?;
        let job = self.worker.run(inputs, cancel).map_err(native_error)?;
        let report = job.execution;
        if report.device != "cpu:typed_native" || report.fallback_used {
            return Err(Failure::new(
                INTERNAL,
                "unexpected native backend or fallback",
            ));
        }
        let mut actual = 0;
        for name in &self.output_names {
            let v = report
                .outputs
                .get(name)
                .ok_or_else(|| Failure::new(INTERNAL, "native output absent"))?;
            actual = checked_add(
                actual,
                v.data
                    .len()
                    .checked_mul(v.data.dtype().bytes())
                    .ok_or_else(|| Failure::new(OVERFLOW, "output byte overflow"))?,
            )?;
        }
        if actual != self.result_charge || report.outputs.len() != self.output_names.len() {
            return Err(Failure::new(
                INTERNAL,
                "native output count or bytes differ from validated graph",
            ));
        }
        Ok(OwnedResult {
            native_job_id: job.job_id,
            worker_thread: job.worker_thread,
            names: self.output_names.clone(),
            report,
            charge: actual,
        })
    }
}
impl OwnedResult {
    pub fn output(&self, index: usize) -> Result<(&str, &Literal)> {
        let name = self
            .names
            .get(index)
            .ok_or_else(|| Failure::new(BOUNDS_ERROR, "output index outside result"))?;
        let v = self
            .report
            .outputs
            .get(name)
            .ok_or_else(|| Failure::new(INTERNAL, "native result output missing"))?;
        Ok((name, v))
    }
}
pub fn kind(d: DType) -> u32 {
    match d {
        DType::I32 => 1,
        DType::I64 => 2,
        DType::U8 => 3,
        DType::Bool => 4,
        DType::F32 => 5,
        DType::F64 => 6,
    }
}
pub fn copy_data(
    data: &Data,
    k: u32,
    dst: *mut std::ffi::c_void,
    capacity: usize,
    required: *mut usize,
) -> Result<()> {
    use crate::pointers;
    if k != kind(data.dtype()) {
        return Err(Failure::new(
            DTYPE_ERROR,
            "read dtype differs from native result",
        ));
    }
    pointers::validate(required, 1)?;
    let n = data
        .len()
        .checked_mul(data.dtype().bytes())
        .ok_or_else(|| Failure::new(OVERFLOW, "result bytes overflow"))?;
    if dst.is_null() && capacity != 0 {
        return Err(Failure::new(NULL_POINTER, "null nonempty output"));
    }
    if !dst.is_null() && capacity >= n {
        match data {
            Data::I32(_) => pointers::validate(dst.cast::<i32>(), data.len())?,
            Data::I64(_) => pointers::validate(dst.cast::<i64>(), data.len())?,
            Data::F32(_) => pointers::validate(dst.cast::<f32>(), data.len())?,
            Data::F64(_) => pointers::validate(dst.cast::<f64>(), data.len())?,
            _ => pointers::validate(dst.cast::<u8>(), data.len())?,
        }
    }
    // SAFETY: public C caller guarantees the valid writable range.
    unsafe { pointers::write_one(required, n)? };
    if dst.is_null() && capacity == 0 {
        return Ok(());
    }
    if capacity < n {
        return Err(Failure::new(
            BUFFER_TOO_SMALL,
            "insufficient output byte capacity",
        ));
    }
    if n == 0 {
        return Ok(());
    }
    macro_rules! copy {
        ($src:expr,$t:ty) => {
            unsafe { std::ptr::copy_nonoverlapping($src.as_ptr(), dst.cast::<$t>(), $src.len()) }
        };
    }
    match data {
        Data::I32(v) => copy!(v, i32),
        Data::I64(v) => copy!(v, i64),
        Data::U8(v) => copy!(v, u8),
        Data::Bool(v) => {
            for (i, b) in v.iter().enumerate() {
                unsafe { dst.cast::<u8>().add(i).write(u8::from(*b)) }
            }
        }
        Data::F32(v) => {
            for (i, b) in v.iter().enumerate() {
                unsafe { dst.cast::<f32>().add(i).write(b.value() as f32) }
            }
        }
        Data::F64(v) => {
            for (i, b) in v.iter().enumerate() {
                unsafe { dst.cast::<f64>().add(i).write(b.value()) }
            }
        }
    }
    Ok(())
}
fn native_error(e: SessionError) -> Failure {
    let status = match &e {
        SessionError::InvalidConfig(_) | SessionError::Capacity { .. } => LIMIT,
        SessionError::Preflight(_) => VALIDATION,
        SessionError::Overflow => OVERFLOW,
        SessionError::InvalidInput(_) | SessionError::Execution(_) => EXECUTION,
        SessionError::Cancelled => CANCELLED,
        SessionError::Executor(_) => EXECUTION,
        SessionError::Internal(_) => INTERNAL,
    };
    err(status, e)
}
