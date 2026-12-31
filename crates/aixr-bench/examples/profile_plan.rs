//! Actual measurement -> planner admission, not a claim of measured GPU
//! execution or an optimized placement result.
use aixr_bench::{measure_cpu_profile, Config, ProfileConfig, Workload};
use aixr_core::DType;
use aixr_plan::{
    schedule::{schedule, Graph, Input, PlanOptions, Task},
    topology::{Backend, DeviceProfile, Evidence, ProfilePolicy, Timing, Topology},
    DeviceId, TaskId, ValueId,
};
use std::collections::{BTreeMap, BTreeSet};

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let id = std::env::args()
        .nth(1)
        .ok_or("usage: profile_plan DEVICE_FINGERPRINT")?;
    let config = Config {
        workload: Workload::Matmul {
            m: 128,
            k: 96,
            n: 64,
        },
        dtype: DType::F32,
        seed: 42,
        warmup: 5,
        samples: 31,
    };
    let obs = measure_cpu_profile(ProfileConfig {
        case: config.clone(),
        device_fingerprint: id.clone(),
        scratch_budget_bytes: 128 * 1024,
    })?;
    let timestamp = match obs.profile.evidence {
        Evidence::Measured {
            captured_unix_s, ..
        } => captured_unix_s,
        Evidence::Synthetic => return Err("unexpected synthetic profile".into()),
    };
    let mut topology = Topology::new();
    topology.add_device(DeviceProfile {
        id: DeviceId(0),
        backend: Backend::Cpu,
        fingerprint: id,
        memory_budget: 1 << 20,
        staging_budget: 0,
        allocation_alignment: 64,
        queue_busy_until_ns: 0,
        host: true,
        kernels: BTreeMap::from([(obs.key.clone(), obs.profile.clone())]),
    })?;
    let g = Graph {
        inputs: vec![
            Input {
                id: ValueId(0),
                bytes: 128 * 96 * 4,
                device: DeviceId(0),
            },
            Input {
                id: ValueId(1),
                bytes: 96 * 64 * 4,
                device: DeviceId(0),
            },
        ],
        tasks: vec![Task {
            id: TaskId(0),
            kernel: obs.key.clone(),
            inputs: vec![ValueId(0), ValueId(1)],
            output: ValueId(2),
            output_bytes: 128 * 64 * 4,
            permitted_devices: BTreeSet::from([DeviceId(0)]),
        }],
        retain: BTreeSet::from([ValueId(2)]),
    };
    let plan = schedule(
        &g,
        &topology,
        PlanOptions {
            policy: ProfilePolicy::MeasurementRequired {
                now_unix_s: timestamp,
                max_age_s: 60,
            },
            timing: Timing::WarmP95,
            route_combination_limit: 16,
        },
    )?;
    assert_eq!(plan.steps[0].estimate.kernel_ns, obs.profile.warm_p95_ns);
    println!(
        "Conformance: {} values, max_abs={:.8e}, input={}",
        obs.candidate_conformance.elements,
        obs.candidate_conformance.max_abs_error,
        obs.input_fingerprint
    );
    println!(
        "{}; warm median/p95={}/{} ns, fresh median/p95={}/{} ns",
        obs.measurement_scope,
        obs.profile.warm_p50_ns,
        obs.profile.warm_p95_ns,
        obs.profile.cold_p50_ns,
        obs.profile.cold_p95_ns
    );
    println!("Native profile selected: {:?}, measured-sample p95 estimate={} ns, predicted makespan={} ns, transfer={} B",plan.steps[0].device,plan.steps[0].estimate.kernel_ns,plan.makespan_ns,plan.transfer_bytes);
    println!(
        "Raw warm samples ns: {:?}\nRaw fresh samples ns: {:?}",
        obs.warm.samples_ns, obs.fresh.samples_ns
    );
    Ok(())
}
