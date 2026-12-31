//! Actual resident-buffer Vulkan matmul microbenchmark. A correctness check is
//! required before warmups or measured dispatches. All durations are host wall
//! clock (including allocation, queue submission, and fence waits); neither
//! software Vulkan nor these timings qualify a physical GPU's kernel speed.
use crate::{
    error::{GraphError as E, Result},
    execute::VulkanReport,
    oracle::{compare_outputs, reference_outputs},
    schema::{FloatType, Graph, Limits, Scalar, TensorData, TensorSet},
};
use aixr_vulkan::{AdapterPolicy, VulkanBackend};
use serde::Serialize;
use std::time::Instant;

#[derive(Debug, Serialize)]
pub struct WallTiming {
    pub min_ns: u128,
    pub median_ns: u128,
    pub p95_ns: u128,
    pub max_ns: u128,
}
fn summarize(samples: &[u128]) -> WallTiming {
    let mut sorted = samples.to_vec();
    sorted.sort_unstable();
    let n = sorted.len();
    WallTiming {
        min_ns: sorted[0],
        median_ns: sorted[(n - 1) / 2],
        p95_ns: sorted[(95 * n).div_ceil(100) - 1],
        max_ns: sorted[n - 1],
    }
}
#[derive(Debug, Serialize)]
pub struct ResidentMatmulReport {
    pub operation: &'static str,
    pub dtype: FloatType,
    pub device: String,
    pub shape: [usize; 3],
    pub evidence_class: &'static str,
    pub timing_scope: &'static str,
    pub verified_before_timing: bool,
    pub verified_after_timing: bool,
    pub warmup_count: usize,
    pub measured_count: usize,
    pub device_initialization_ns: u128,
    pub input_upload_ns: u128,
    pub cold_operator_ns: u128,
    pub first_readback_ns: u128,
    pub warmup_total_ns: u128,
    pub repeated_operator_wall: WallTiming,
    pub final_readback_ns: u128,
    pub measured_dispatches: u64,
    pub measured_tensor_upload_bytes: u64,
    pub measured_download_bytes: u64,
    /// Dense FLOPs divided by measured synchronous host wall time, emitted
    /// only for a reported physical adapter. Not a GPU timestamp throughput.
    pub physical_adapter_host_wall_gflops: Option<f64>,
    pub vulkan: VulkanReport,
}
fn gpu_error(label: &str, error: impl std::fmt::Display) -> E {
    E::Execution {
        node: label.into(),
        detail: error.to_string(),
    }
}
fn output(values: Vec<f32>, m: usize, n: usize) -> TensorSet {
    TensorSet::from([(
        "C".into(),
        TensorData {
            shape: vec![m, n],
            dtype: FloatType::F32,
            data: values
                .into_iter()
                .map(|x| Scalar::from_value(f64::from(x)))
                .collect(),
        },
    )])
}

pub struct ResidentConfig {
    pub adapter_index: usize,
    pub allow_software: bool,
    pub m: usize,
    pub n: usize,
    pub k: usize,
    pub warmups: usize,
    pub iterations: usize,
}

/// Only accepts a verified canonical A/B→C matmul graph with F32 data and
/// explicit dimensions. No host-to-device tensor upload/download occurs in
/// the measured loop; per-dispatch parameter upload remains in the backend's
/// separately accounted parameter bytes.
pub fn benchmark_resident_matmul(
    graph: &Graph,
    inputs: &TensorSet,
    limits: &Limits,
    config: ResidentConfig,
) -> Result<ResidentMatmulReport> {
    let ResidentConfig {
        adapter_index,
        allow_software,
        m,
        n,
        k,
        warmups,
        iterations,
    } = config;
    if [m, n, k].contains(&0) || iterations == 0 || iterations > 1000 || warmups > 100 {
        return Err(E::Limit(
            "invalid resident benchmark dimensions/repeats".into(),
        ));
    }
    let plan = crate::validate(graph, limits)?;
    if graph.nodes.len() != 1
        || graph.nodes[0].id != "C"
        || graph.nodes[0].op != crate::schema::Operation::Matmul
        || graph.nodes[0].inputs != ["A", "B"]
        || graph.outputs != ["C"]
        || graph.inputs.len() != 2
        || plan
            .values
            .get("A")
            .is_none_or(|v| v.shape != [m, k] || v.dtype != FloatType::F32)
        || plan
            .values
            .get("B")
            .is_none_or(|v| v.shape != [k, n] || v.dtype != FloatType::F32)
    {
        return Err(E::Validation(
            "resident benchmark requires canonical F32 A[m,k] × B[k,n] graph".into(),
        ));
    }
    let repeats = (warmups + iterations + 2) as u64;
    if plan
        .estimated_scalar_work
        .checked_mul(repeats)
        .is_none_or(|n| n > limits.max_scalar_work)
    {
        return Err(E::Limit(
            "resident benchmark aggregate scalar work exceeds limit".into(),
        ));
    }
    let expected = reference_outputs(graph, inputs, limits)?;
    let resolved = crate::execute::resolve_inputs(graph, inputs, limits)?;
    let input_values = |id: &str| -> Result<Vec<f32>> {
        Ok(resolved
            .get(id)
            .ok_or_else(|| E::Validation(format!("missing benchmark input {id}")))?
            .data
            .iter()
            .map(|v| v.value() as f32)
            .collect())
    };
    let a_host = input_values("A")?;
    let b_host = input_values("B")?;
    let init = Instant::now();
    let backend = VulkanBackend::new(
        adapter_index,
        if allow_software {
            AdapterPolicy::AnyVulkan
        } else {
            AdapterPolicy::PhysicalGpuOnly
        },
    )
    .map_err(|err| gpu_error("benchmark device init", err))?;
    let device_initialization_ns = init.elapsed().as_nanos();
    let upload = Instant::now();
    let a = backend
        .upload(&a_host)
        .map_err(|e| gpu_error("upload A", e))?;
    let b = backend
        .upload(&b_host)
        .map_err(|e| gpu_error("upload B", e))?;
    let input_upload_ns = upload.elapsed().as_nanos();
    let cold = Instant::now();
    let cold_buffer = backend
        .matmul_buffers(&a, &b, m, k, n)
        .map_err(|e| gpu_error("cold matmul", e))?;
    let cold_operator_ns = cold.elapsed().as_nanos();
    let read = Instant::now();
    let cold_output = backend
        .download(&cold_buffer)
        .map_err(|e| gpu_error("cold readback", e))?;
    let first_readback_ns = read.elapsed().as_nanos();
    drop(cold_buffer);
    let before = compare_outputs(&output(cold_output, m, n), &expected, None)?;
    if !before.passed {
        return Err(E::Verification(format!(
            "resident matmul failed pre-timing oracle: {:?}",
            before.checks
        )));
    }
    let warm = Instant::now();
    for _ in 0..warmups {
        let _ = backend
            .matmul_buffers(&a, &b, m, k, n)
            .map_err(|e| gpu_error("warmup matmul", e))?;
    }
    let warmup_total_ns = warm.elapsed().as_nanos();
    let baseline = backend.stats();
    let mut samples = Vec::with_capacity(iterations);
    let mut last = None;
    for i in 0..iterations {
        let timer = Instant::now();
        let computed = backend
            .matmul_buffers(&a, &b, m, k, n)
            .map_err(|e| gpu_error("measured matmul", e))?;
        samples.push(timer.elapsed().as_nanos());
        if i + 1 == iterations {
            last = Some(computed);
        }
    }
    let repeated = backend.stats();
    let measured_dispatches = repeated
        .dispatches
        .checked_sub(baseline.dispatches)
        .ok_or_else(|| E::Verification("dispatch counters decreased".into()))?;
    let measured_tensor_upload_bytes = repeated
        .tensor_upload_bytes
        .checked_sub(baseline.tensor_upload_bytes)
        .ok_or_else(|| E::Verification("upload counters decreased".into()))?;
    let measured_download_bytes = repeated
        .download_bytes
        .checked_sub(baseline.download_bytes)
        .ok_or_else(|| E::Verification("download counters decreased".into()))?;
    if measured_dispatches != iterations as u64
        || measured_tensor_upload_bytes != 0
        || measured_download_bytes != 0
    {
        return Err(E::Verification(
            "resident measured loop performed an unexpected transfer/dispatch count".into(),
        ));
    }
    let read = Instant::now();
    let last = last.ok_or_else(|| E::Verification("no measured output".into()))?;
    let last_values = backend
        .download(&last)
        .map_err(|e| gpu_error("final readback", e))?;
    let final_readback_ns = read.elapsed().as_nanos();
    let after = compare_outputs(&output(last_values, m, n), &expected, None)?;
    if !after.passed {
        return Err(E::Verification(format!(
            "resident matmul failed post-timing oracle: {:?}",
            after.checks
        )));
    }
    let stats = backend.stats();
    let adapter = crate::vulkan::adapter_report(backend.info());
    let physical = adapter.physical_gpu;
    let repeated_operator_wall = summarize(&samples);
    let physical_adapter_host_wall_gflops = if physical && repeated_operator_wall.median_ns != 0 {
        Some(plan.estimated_scalar_work as f64 / repeated_operator_wall.median_ns as f64)
    } else {
        None
    };
    Ok(ResidentMatmulReport{
        operation:"matmul",dtype:FloatType::F32,device:format!("vulkan:{adapter_index}"),shape:[m,n,k],
        evidence_class:if physical{"physical_adapter_host_wall_measurement"}else{"software_or_nonphysical_vulkan_correctness_only"},
        timing_scope:"synchronous host wall allocation + submission + fence; resident input tensors; shader timestamp unavailable",
        verified_before_timing:true,verified_after_timing:true,warmup_count:warmups,measured_count:iterations,
        device_initialization_ns,input_upload_ns,cold_operator_ns,first_readback_ns,warmup_total_ns,
        repeated_operator_wall,final_readback_ns,measured_dispatches,measured_tensor_upload_bytes,measured_download_bytes,
        physical_adapter_host_wall_gflops,
        vulkan:VulkanReport{
            adapter,dispatches:stats.dispatches,tensor_upload_bytes:stats.tensor_upload_bytes,mask_upload_bytes:0,index_upload_bytes:0,validation_download_bytes:stats.validation_download_bytes,
            parameter_upload_bytes:stats.parameter_upload_bytes,download_bytes:stats.download_bytes,
            submissions:stats.submissions,host_submit_wait_ns:stats.host_submit_wait_ns,
        },
    })
}
