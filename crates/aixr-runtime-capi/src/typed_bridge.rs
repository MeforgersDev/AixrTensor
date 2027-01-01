//! Typed extension of the existing asynchronous runtime bridge. Shares the
//! same native Runtime, session map, dispatch pause, host pool and result quota.
use super::*;
use crate::typed_abi::TypedSessionConfig;
use aixr_runtime::{typed_graph as tg, TypedJobPhase, TypedJobStatus, TypedRuntimeReport};
use serde::de::{Deserialize, Deserializer, Error as DeError, MapAccess, Visitor};
use std::{fmt, mem::size_of};

pub(super) struct TypedSessionRecord {
    output_names: Vec<String>,
}
pub(super) struct TypedJobRecord {
    pub(super) owner: SessionId,
    native: rt::TypedJobId,
}
pub(crate) struct TypedResultRecord {
    pub(crate) status: TypedJobStatus,
    pub(crate) report: TypedRuntimeReport,
    names: Vec<String>,
    _quota: ResultQuota,
}

struct UniqueInputs(tg::TensorSet);
impl<'de> Deserialize<'de> for UniqueInputs {
    fn deserialize<D: Deserializer<'de>>(d: D) -> std::result::Result<Self, D::Error> {
        struct V;
        impl<'de> Visitor<'de> for V {
            type Value = UniqueInputs;
            fn expecting(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
                f.write_str("object mapping unique tensor IDs to typed literals")
            }
            fn visit_map<A: MapAccess<'de>>(
                self,
                mut map: A,
            ) -> std::result::Result<Self::Value, A::Error> {
                let mut values = tg::TensorSet::new();
                let max = tg::Limits::default().max_inputs;
                while let Some(name) = map.next_key::<String>()? {
                    if name.is_empty()
                        || name.len() > 128
                        || name.contains('\0')
                        || values.len() >= max
                    {
                        return Err(A::Error::custom("input name/count outside bounds"));
                    }
                    if values.contains_key(&name) {
                        return Err(A::Error::custom("duplicate tensor input identity"));
                    }
                    values.insert(name, map.next_value::<tg::Literal>()?);
                }
                Ok(UniqueInputs(values))
            }
        }
        d.deserialize_map(V)
    }
}
fn typed_session(s: &State, owner: SessionId) -> Result<rt::SessionId> {
    let native = session(s, owner)?;
    if !s.typed_sessions.contains_key(&owner) {
        return Err(err(
            UNSUPPORTED,
            "session is not a native typed graph session",
        ));
    }
    Ok(native)
}
fn typed_job(s: &State, owner: SessionId, id: JobId) -> Result<rt::TypedJobId> {
    let j = s
        .typed_jobs
        .get(&id)
        .ok_or_else(|| err(HANDLE, "invalid/stale or foreign typed job token"))?;
    if j.owner != owner {
        return Err(err(FOREIGN, "typed job belongs to another session"));
    }
    Ok(j.native)
}
impl Bridge {
    pub(crate) fn open_typed(&self, graph: &[u8], config: TypedSessionConfig) -> Result<SessionId> {
        self.open_typed_device(graph, config, self.runtime.cpu_device(), 0, None)
    }
    pub(crate) fn open_typed_vulkan(
        &self,
        graph: &[u8],
        config: TypedSessionConfig,
        adapter_index: usize,
        max_resident_word_bytes: u64,
    ) -> Result<SessionId> {
        let device = self
            .runtime
            .find_device(&format!("vulkan:{adapter_index}"))?;
        self.open_typed_device(graph, config, device, max_resident_word_bytes, None)
    }
    pub(crate) fn open_typed_vulkan_fence(
        &self,
        graph: &[u8],
        config: TypedSessionConfig,
        adapter_index: usize,
        max_resident_word_bytes: u64,
        limits: rt::NativeFenceLimits,
        windowed: bool,
    ) -> Result<SessionId> {
        let device = self
            .runtime
            .find_device(&format!("vulkan:{adapter_index}"))?;
        self.open_typed_device(
            graph,
            config,
            device,
            max_resident_word_bytes,
            Some((limits, windowed)),
        )
    }
    fn open_typed_device(
        &self,
        graph: &[u8],
        config: TypedSessionConfig,
        device: rt::DeviceId,
        max_resident_word_bytes: u64,
        native_fence: Option<(rt::NativeFenceLimits, bool)>,
    ) -> Result<SessionId> {
        let mut s = self.lock();
        if s.closed {
            return Err(err(SHUTDOWN, "runtime closed"));
        }
        if graph.is_empty() || graph.len() > self.config.max_graph_bytes {
            return Err(err(LIMIT, "typed graph byte limit or empty graph"));
        }
        let graph: tg::Graph =
            serde_json::from_slice(graph).map_err(|e| err(PARSE, e.to_string()))?;
        if graph.inputs.iter().any(|i| i.id.contains('\0'))
            || graph.nodes.iter().any(|i| i.id.contains('\0'))
            || graph.outputs.iter().any(|i| i.contains('\0'))
        {
            return Err(err(VALIDATION, "NUL in typed graph identity"));
        }
        let mut l = tg::Limits::default();
        l.max_inputs = l.max_inputs.min(self.config.max_inputs);
        l.max_nodes = l.max_nodes.min(self.config.max_nodes);
        l.max_outputs = l.max_outputs.min(self.config.max_outputs);
        l.max_rank = l.max_rank.min(self.config.max_rank);
        l.max_elements = l.max_elements.min(self.config.max_elements);
        l.max_file_bytes = l.max_file_bytes.min(self.config.max_graph_bytes);
        l.max_logical_bytes = l.max_logical_bytes.min(self.config.max_graph_logical_bytes);
        let native_config = config.native(self.config)?;
        let id = SessionId { token: token(1)? };
        let native = match native_fence {
            Some((c, true)) => self.runtime.open_typed_session_native_fence_windowed(
                device,
                &graph,
                &l,
                native_config,
                max_resident_word_bytes,
                c,
            )?,
            Some((c, false)) => self.runtime.open_typed_session_native_fence(
                device,
                &graph,
                &l,
                native_config,
                max_resident_word_bytes,
                c,
            )?,
            None => self.runtime.open_typed_session_with_device_budget(
                device,
                &graph,
                &l,
                native_config,
                max_resident_word_bytes,
            )?,
        };
        s.sessions.insert(id, native);
        s.typed_sessions.insert(
            id,
            TypedSessionRecord {
                output_names: graph.outputs,
            },
        );
        Ok(id)
    }
    pub(crate) fn submit_typed(&self, owner: SessionId, input: &[u8]) -> Result<JobId> {
        let mut s = self.lock();
        let native_session = typed_session(&s, owner)?;
        if input.is_empty() || input.len() > self.config.max_input_bytes {
            return Err(err(
                LIMIT,
                "typed input byte limit or empty input (use {} for no inputs)",
            ));
        }
        let UniqueInputs(input) =
            serde_json::from_slice(input).map_err(|e| err(PARSE, e.to_string()))?;
        let id = JobId { token: token(2)? };
        let native = self.runtime.submit_typed_job(native_session, input)?;
        s.typed_jobs.insert(id, TypedJobRecord { owner, native });
        Ok(id)
    }
    pub(crate) fn set_typed_completion_callback(
        &self,
        owner: SessionId,
        id: JobId,
        callback: impl FnOnce(rt::TypedJobStatus) + Send + 'static,
    ) -> Result<()> {
        let (session, job) = self.typed_event(owner, id)?;
        Ok(self
            .runtime
            .set_typed_completion_callback(session, job, callback)?)
    }
    fn typed_event(&self, owner: SessionId, id: JobId) -> Result<(rt::SessionId, rt::TypedJobId)> {
        let s = self.lock();
        Ok((typed_session(&s, owner)?, typed_job(&s, owner, id)?))
    }
    pub(crate) fn poll_typed(&self, owner: SessionId, id: JobId) -> Result<TypedJobStatus> {
        let (session, job) = self.typed_event(owner, id)?;
        Ok(self.runtime.typed_job_status(session, job)?)
    }
    pub(crate) fn wait_typed(
        &self,
        owner: SessionId,
        id: JobId,
        timeout: Duration,
    ) -> Result<TypedJobStatus> {
        let (session, job) = self.typed_event(owner, id)?;
        // No bridge or global registry lock retained during native wait.
        Ok(self.runtime.wait_typed_job(session, job, timeout)?)
    }
    pub(crate) fn cancel_typed(&self, owner: SessionId, id: JobId) -> Result<u32> {
        let (session, job) = self.typed_event(owner, id)?;
        Ok(match self.runtime.request_typed_cancel(session, job)? {
            rt::TypedCancelResult::CancelledQueued => CANCELLED_QUEUED,
            rt::TypedCancelResult::RequestedRunning => CANCEL_REQUESTED,
            rt::TypedCancelResult::AlreadyTerminal => ALREADY_TERMINAL,
            rt::TypedCancelResult::MarkedReserved => {
                return Err(err(
                    INTERNAL,
                    "unexpected reserved job in asynchronous C bridge",
                ))
            }
        })
    }
    pub(crate) fn take_typed(&self, owner: SessionId, id: JobId) -> Result<ResultId> {
        let s = self.lock();
        let session = typed_session(&s, owner)?;
        let job = typed_job(&s, owner, id)?;
        let status = self.runtime.typed_job_status(session, job)?;
        match status.phase {
            TypedJobPhase::Succeeded if !status.result_available => {
                return Err(err(ALREADY_TAKEN, "typed result already transferred"))
            }
            TypedJobPhase::Succeeded => {}
            TypedJobPhase::Failed | TypedJobPhase::Cancelled => {
                return Err(err(NO_RESULT, "failed/cancelled typed job has no result"))
            }
            _ => return Err(err(NOT_TERMINAL, "typed job is not terminal")),
        }
        let names = s.typed_sessions[&owner].output_names.clone();
        if names.len() != status.output_count {
            return Err(err(INTERNAL, "typed output count mismatch"));
        }
        // Bound retained payloads independently of the runtime's admission
        // charge, which is released by result transfer. Float Scalar storage
        // can be wider than F32 elements; count its actual type-size ratio.
        // Includes a conservative independent per-output metadata allowance.
        let scalar_scale = size_of::<tg::FloatScalar>()
            .div_ceil(size_of::<f32>())
            .max(1);
        let charge = status
            .logical_reservation
            .output_bytes
            .checked_mul(scalar_scale)
            .and_then(|b| names.len().checked_mul(1024).and_then(|n| b.checked_add(n)))
            .ok_or_else(|| err(OVERFLOW, "typed owned result quota overflow"))?;
        let mut registry = global();
        check_result_quota(&registry, charge)?;
        // Reserve registry capacity/token before consuming the native result;
        // quota rejection leaves the result available for later transfer.
        let result = ResultId { token: token(3)? };
        let report = self.runtime.take_typed_result(session, job)?;
        let quota = acquire_result_quota(&mut registry, charge);
        registry.typed_results.insert(
            result,
            Arc::new(TypedResultRecord {
                status,
                report,
                names,
                _quota: quota,
            }),
        );
        Ok(result)
    }
    pub(crate) fn release_typed_job(&self, owner: SessionId, id: JobId) -> Result<()> {
        let mut s = self.lock();
        let session = typed_session(&s, owner)?;
        let job = typed_job(&s, owner, id)?;
        if !self
            .runtime
            .typed_job_status(session, job)?
            .phase
            .is_terminal()
        {
            return Err(err(
                NOT_TERMINAL,
                "typed job must be terminal before release",
            ));
        }
        self.runtime.release_typed_job(session, job)?;
        s.typed_jobs.remove(&id);
        Ok(())
    }
    pub(crate) fn typed_stats(&self) -> rt::TypedRuntimeStats {
        self.runtime.typed_stats()
    }
}
pub(crate) fn typed_result(id: ResultId) -> Result<Arc<TypedResultRecord>> {
    global()
        .typed_results
        .get(&id)
        .cloned()
        .ok_or_else(|| err(HANDLE, "invalid/stale typed result token"))
}
pub(crate) fn release_typed_result(id: ResultId) -> Result<()> {
    let mut registry = global();
    let record = registry
        .typed_results
        .remove(&id)
        .ok_or_else(|| err(HANDLE, "invalid/stale typed result token"))?;
    drop(registry);
    drop(record);
    Ok(())
}
impl TypedResultRecord {
    pub(crate) fn output(&self, index: usize) -> Result<(&str, &tg::Literal)> {
        let name = self
            .names
            .get(index)
            .ok_or_else(|| err(BOUNDS, "typed result output index"))?;
        let output = self
            .report
            .report
            .execution
            .outputs
            .get(name)
            .ok_or_else(|| err(INTERNAL, "native typed output missing"))?;
        Ok((name, output))
    }
}
