//! Bounded native GPU regional control flow. All numerical carries and
//! lexical captures remain device tensors. Only scalar branch/loop control
//! values are explicitly read, and loop indices are uploaded as scalars.
use super::*;
use aixr_vulkan::{GpuTypedTensor, TypedDType, TypedHostData, TypedValues, VulkanBackend};
use tg::{resident::ResidentSet, CancellationToken};

#[derive(Debug)]
pub struct ResidentRegionReport {
    pub outputs: ResidentSet,
    pub trace: RegionTrace,
    pub validated_worst_case_stages: u64,
    pub validated_worst_case_scalar_work: u64,
    /// Conservative aggregate native payload reservation across every admitted
    /// stage and worst-case repeat, not a measured physical peak.
    pub admitted_native_word_bytes: u64,
    pub control_readback_bytes: u64,
    pub iteration_index_upload_bytes: u64,
}
fn from_native(dt: TypedDType) -> Result<DType> {
    Ok(match dt {
        TypedDType::F32 => DType::F32,
        TypedDType::F64 => DType::F64,
        TypedDType::I32 => DType::I32,
        TypedDType::I64 => DType::I64,
        TypedDType::Bool => DType::Bool,
        TypedDType::U8 => DType::U8,
        _ => return Err(invalid("regional unsupported native input dtype")),
    })
}
fn get<'a>(s: &'a ResidentSet, id: &str) -> Result<&'a GpuTypedTensor> {
    s.get(id)
        .ok_or_else(|| invalid("resident region value unavailable"))
}
fn put(s: &mut ResidentSet, id: String, v: GpuTypedTensor, p: &Plan) -> Result<()> {
    let info = p.scope.info(&id)?;
    if info.shape != v.shape() || info.dtype != from_native(v.dtype())? || s.insert(id, v).is_some()
    {
        return Err(invalid("resident region metadata/SSA invariant"));
    }
    Ok(())
}
fn checkpoint(cancel: &CancellationToken) -> Result<()> {
    if cancel.is_cancelled() {
        Err(invalid("resident control cancelled"))
    } else {
        Ok(())
    }
}
fn upload(gpu: &VulkanBackend, v: &BinaryLiteral) -> Result<GpuTypedTensor> {
    let shape = &v.shape;
    match v.dtype {
        DType::F32 => gpu.upload_typed(
            TypedHostData::F32Bits(
                &v.bytes
                    .as_chunks::<4>()
                    .0
                    .iter()
                    .map(|x| u32::from_le_bytes(*x))
                    .collect::<Vec<_>>(),
            ),
            shape,
        ),
        DType::F64 => gpu.upload_typed(
            TypedHostData::F64Bits(
                &v.bytes
                    .as_chunks::<8>()
                    .0
                    .iter()
                    .map(|x| u64::from_le_bytes(*x))
                    .collect::<Vec<_>>(),
            ),
            shape,
        ),
        DType::I32 => gpu.upload_typed(
            TypedHostData::I32(
                &v.bytes
                    .as_chunks::<4>()
                    .0
                    .iter()
                    .map(|x| i32::from_le_bytes(*x))
                    .collect::<Vec<_>>(),
            ),
            shape,
        ),
        DType::I64 => gpu.upload_typed(
            TypedHostData::I64(
                &v.bytes
                    .as_chunks::<8>()
                    .0
                    .iter()
                    .map(|x| i64::from_le_bytes(*x))
                    .collect::<Vec<_>>(),
            ),
            shape,
        ),
        DType::Bool => gpu.upload_typed(
            TypedHostData::Bool(&v.bytes.iter().map(|&x| x != 0).collect::<Vec<_>>()),
            shape,
        ),
        DType::U8 => gpu.upload_typed(TypedHostData::U8(&v.bytes), shape),
    }
    .map_err(|e| invalid(e.to_string()))
}
fn native_type(dt: DType) -> TypedDType {
    match dt {
        DType::F32 => TypedDType::F32,
        DType::F64 => TypedDType::F64,
        DType::I32 => TypedDType::I32,
        DType::I64 => TypedDType::I64,
        DType::Bool => TypedDType::Bool,
        DType::U8 => TypedDType::U8,
    }
}
// Both branches and all loop bodies are admitted before any native work.
// Aggregate bound over stages is conservative even if regions retire
// temporary tensors. Backend allocation ledger enforces physical budgets.
fn admit(p: &Plan, gpu: &VulkanBackend, l: &RegionLimits, max: u64) -> Result<u64> {
    let mut total = 0;
    for v in p.own_constants.values() {
        let dt = native_type(v.dtype);
        let n = gpu
            .validate_typed_shape_dtype(&v.shape, dt)
            .map_err(|e| invalid(e.to_string()))?;
        total = checked_u64(
            total,
            dt.resident_bytes_for(n.max(1))
                .map_err(|e| invalid(e.to_string()))?,
        )?;
    }
    for step in &p.steps {
        let n = match step {
            Step::Native { plan, .. } => {
                tg::validate_vulkan(plan, gpu, max).map_err(|e| invalid(e.to_string()))?
            }
            Step::If {
                then, otherwise, ..
            } => admit(then, gpu, l, max)?.max(admit(otherwise, gpu, l, max)?),
            Step::KnownIf { branch, .. } => admit(branch, gpu, l, max)?,
            Step::Alias { .. } => 0,
            Step::Loop { body, .. } => checked_u64(admit(body, gpu, l, max)?, 8)?
                .checked_mul(l.max_loop_iterations as u64)
                .ok_or_else(|| invalid("native loop budget overflow"))?,
        };
        total = checked_u64(total, n)?;
        if total > max {
            return Err(invalid("native regional aggregate word budget"));
        }
    }
    Ok(total)
}
struct Run<'a> {
    gpu: &'a VulkanBackend,
    limits: &'a RegionLimits,
    max: u64,
    cancel: &'a CancellationToken,
    trace: RegionTrace,
    control_bytes: u64,
    index_bytes: u64,
}
impl Run<'_> {
    fn cond(&mut self, v: &GpuTypedTensor) -> Result<bool> {
        if v.dtype() != TypedDType::Bool || !v.shape().is_empty() {
            return Err(invalid("native Bool condition"));
        }
        self.control_bytes = checked_u64(self.control_bytes, 4)?;
        match self
            .gpu
            .download_typed(v)
            .map_err(|e| invalid(e.to_string()))?
        {
            TypedValues::Bool(x) if x.len() == 1 => Ok(x[0]),
            _ => Err(invalid("native invalid condition")),
        }
    }
    fn trip(&mut self, v: &GpuTypedTensor) -> Result<usize> {
        if v.dtype() != TypedDType::I64 || !v.shape().is_empty() {
            return Err(invalid("native I64 trip"));
        }
        self.control_bytes = checked_u64(self.control_bytes, 8)?;
        match self
            .gpu
            .download_typed(v)
            .map_err(|e| invalid(e.to_string()))?
        {
            TypedValues::I64(x) if x.len() == 1 => {
                let n = usize::try_from(x[0]).map_err(|_| invalid("negative native trip"))?;
                if n > self.limits.max_loop_iterations {
                    return Err(invalid("native loop exceeds iteration cap"));
                }
                Ok(n)
            }
            _ => Err(invalid("native invalid trip")),
        }
    }
    fn execute(&mut self, p: &Plan, mut store: ResidentSet) -> Result<ResidentSet> {
        checkpoint(self.cancel)?;
        for (id, v) in &p.own_constants {
            put(&mut store, id.clone(), upload(self.gpu, v)?, p)?;
        }
        for s in &p.steps {
            checkpoint(self.cancel)?;
            let (output, value) = match s {
                Step::Native {
                    plan,
                    feeds,
                    output,
                    ..
                } => {
                    let inputs = feeds
                        .iter()
                        .map(|id| Ok((id.clone(), get(&store, id)?.clone())))
                        .collect::<Result<ResidentSet>>()?;
                    let mut v = tg::resident::execute_validated_region(
                        plan,
                        &inputs,
                        self.gpu,
                        self.max,
                        self.cancel,
                    )
                    .map_err(|e| invalid(e.to_string()))?;
                    self.trace.native_stages = checked_u64(self.trace.native_stages, 1)?;
                    self.trace.native_nodes =
                        checked_u64(self.trace.native_nodes, plan.order().len() as u64)?;
                    (
                        output,
                        v.remove(output)
                            .ok_or_else(|| invalid("native region missing output"))?,
                    )
                }
                Step::If {
                    cond,
                    then,
                    otherwise,
                    output,
                } => {
                    let take = self.cond(get(&store, cond)?)?;
                    let branch = if take {
                        self.trace.then_branches = checked_u64(self.trace.then_branches, 1)?;
                        then
                    } else {
                        self.trace.else_branches = checked_u64(self.trace.else_branches, 1)?;
                        otherwise
                    };
                    let mut v = self.execute(branch, store.clone())?;
                    (
                        output,
                        v.remove(&branch.outputs[0])
                            .ok_or_else(|| invalid("native branch missing output"))?,
                    )
                }
                Step::KnownIf {
                    take_then,
                    branch,
                    output,
                } => {
                    if *take_then {
                        self.trace.then_branches = checked_u64(self.trace.then_branches, 1)?;
                    } else {
                        self.trace.else_branches = checked_u64(self.trace.else_branches, 1)?;
                    }
                    let mut v = self.execute(branch, store.clone())?;
                    (
                        output,
                        v.remove(&branch.outputs[0])
                            .ok_or_else(|| invalid("native known branch missing output"))?,
                    )
                }
                Step::Alias { source, output } => (output, get(&store, source)?.clone()),
                Step::Loop {
                    trip,
                    cond,
                    initial,
                    body,
                    body_inputs,
                    output,
                } => {
                    let n = self.trip(get(&store, trip)?)?;
                    let mut predicate = get(&store, cond)?.clone();
                    let mut active = self.cond(&predicate)?;
                    let mut carry = get(&store, initial)?.clone();
                    for i in 0..n {
                        if !active {
                            break;
                        }
                        checkpoint(self.cancel)?;
                        self.trace.loop_iterations = checked_u64(self.trace.loop_iterations, 1)?;
                        let mut state = store.clone();
                        let index = self
                            .gpu
                            .upload_typed(TypedHostData::I64(&[i as i64]), &[])
                            .map_err(|e| invalid(e.to_string()))?;
                        self.index_bytes = checked_u64(self.index_bytes, 8)?;
                        state.insert(body_inputs[0].clone(), index);
                        state.insert(body_inputs[1].clone(), predicate);
                        state.insert(body_inputs[2].clone(), carry);
                        let mut result = self.execute(body, state)?;
                        predicate = result
                            .remove(&body.outputs[0])
                            .ok_or_else(|| invalid("native loop predicate missing"))?;
                        carry = result
                            .remove(&body.outputs[1])
                            .ok_or_else(|| invalid("native loop carry missing"))?;
                        active = self.cond(&predicate)?;
                    }
                    (output, carry)
                }
            };
            if self.trace.native_stages > self.limits.max_native_stages {
                return Err(invalid("native stage limit"));
            }
            put(&mut store, output.clone(), value, p)?;
        }
        p.outputs
            .iter()
            .map(|id| Ok((id.clone(), get(&store, id)?.clone())))
            .collect()
    }
}
impl TypedControlModel {
    pub fn run_vulkan_resident(
        &self,
        inputs: &ResidentSet,
        gpu: &VulkanBackend,
        max_resident_bytes: u64,
        cancel: &CancellationToken,
    ) -> Result<ResidentRegionReport> {
        checkpoint(cancel)?;
        if inputs.len() != self.model.inputs.len() {
            return Err(invalid("native control input count"));
        }
        let mut parameters = Vec::new();
        let mut input_bytes = 0u64;
        for d in &self.model.inputs {
            let v = get(inputs, &d.name)?;
            gpu.typed_reshape(v, v.shape())
                .map_err(|e| invalid(e.to_string()))?;
            parameters.push(
                tg::native_value_info(v.shape().to_vec(), from_native(v.dtype())?, &self.limits)
                    .map_err(|e| invalid(e.to_string()))?,
            );
            input_bytes = checked_u64(
                input_bytes,
                v.dtype()
                    .resident_bytes_for(v.len().max(1))
                    .map_err(|e| invalid(e.to_string()))?,
            )?;
        }
        // Optimization is disabled here: no CPU constant-folded numerical
        // stage and no unvalidated predicate cache may enter the GPU path.
        let mut optimization = Optimization {
            enabled: false,
            trace: RegionOptimizationTrace::default(),
        };
        let p = compile(
            &self.model,
            &Scope::default(),
            &parameters,
            &self.limits,
            &self.region,
            0,
            &mut optimization,
        )?;
        let admitted = checked_u64(
            input_bytes,
            admit(&p, gpu, &self.region, max_resident_bytes)?,
        )?;
        if admitted > max_resident_bytes {
            return Err(invalid("native control aggregate budget"));
        }
        let mut runtime = Run {
            gpu,
            limits: &self.region,
            max: max_resident_bytes,
            cancel,
            trace: RegionTrace::default(),
            control_bytes: 0,
            index_bytes: 0,
        };
        let outputs = runtime.execute(&p, inputs.clone())?;
        checkpoint(cancel)?;
        Ok(ResidentRegionReport {
            outputs,
            trace: runtime.trace,
            validated_worst_case_stages: p.cost.stages,
            validated_worst_case_scalar_work: p.cost.work,
            admitted_native_word_bytes: admitted,
            control_readback_bytes: runtime.control_bytes,
            iteration_index_upload_bytes: runtime.index_bytes,
        })
    }
}
