use aixr_bench::{measure_cpu_profile, Config, ProfileConfig, Workload};
use aixr_core::DType;
use aixr_plan::{
    schedule::{replay, schedule, Graph, Input, PlanOptions, Task},
    topology::{Backend, DeviceProfile, Evidence, ProfilePolicy, Timing, Topology},
    DeviceId, TaskId, ValueId,
};
use std::collections::{BTreeMap, BTreeSet};

fn observe(dtype: DType) -> ProfileConfig {
    ProfileConfig {
        case: Config {
            workload: Workload::Matmul { m: 3, n: 5, k: 7 },
            dtype,
            seed: 17,
            samples: 5,
            warmup: 2,
        },
        device_fingerprint: "actual-local-test-cpu".into(),
        scratch_budget_bytes: 1024,
    }
}

#[test]
fn real_cpu_profile_drives_measurement_only_planner() {
    for dtype in [DType::F32, DType::F64] {
        let cfg = observe(dtype);
        let obs = measure_cpu_profile(cfg.clone()).unwrap();
        assert!(obs.candidate_conformance.passed);
        assert_eq!(obs.candidate_conformance.elements, 15);
        assert_eq!(obs.key.input_shapes, vec![vec![3, 7], vec![7, 5]]);
        assert_eq!(obs.warm.samples_ns.len(), 5);
        assert_eq!(obs.fresh.samples_ns.len(), 5);
        let Evidence::Measured {
            captured_unix_s,
            samples,
            fingerprint,
        } = obs.profile.evidence.clone()
        else {
            panic!("synthetic profile")
        };
        assert_eq!(samples, 5);
        assert_eq!(fingerprint, cfg.device_fingerprint);
        assert_eq!(
            obs.profile.warm_p95_ns,
            *obs.warm.samples_ns.iter().max().unwrap()
        );
        assert_eq!(
            obs.profile.cold_p95_ns,
            *obs.fresh.samples_ns.iter().max().unwrap()
        );
        let elem = dtype.size_bytes() as u64;
        let mut topo = Topology::new();
        topo.add_device(DeviceProfile {
            id: DeviceId(7),
            backend: Backend::Cpu,
            fingerprint,
            memory_budget: 8192,
            staging_budget: 0,
            allocation_alignment: 8,
            queue_busy_until_ns: 42,
            host: true,
            kernels: BTreeMap::from([(obs.key.clone(), obs.profile.clone())]),
        })
        .unwrap();
        let graph = Graph {
            inputs: vec![
                Input {
                    id: ValueId(0),
                    bytes: 21 * elem,
                    device: DeviceId(7),
                },
                Input {
                    id: ValueId(1),
                    bytes: 35 * elem,
                    device: DeviceId(7),
                },
            ],
            tasks: vec![Task {
                id: TaskId(1),
                kernel: obs.key,
                inputs: vec![ValueId(0), ValueId(1)],
                output: ValueId(2),
                output_bytes: 15 * elem,
                permitted_devices: BTreeSet::from([DeviceId(7)]),
            }],
            retain: BTreeSet::from([ValueId(2)]),
        };
        let options = PlanOptions {
            policy: ProfilePolicy::MeasurementRequired {
                now_unix_s: captured_unix_s,
                max_age_s: 0,
            },
            timing: Timing::WarmP95,
            route_combination_limit: 4,
        };
        let result = schedule(&graph, &topo, options).unwrap();
        assert_eq!(result.steps[0].estimate.kernel_ns, obs.profile.warm_p95_ns);
        assert_eq!(result.makespan_ns, 42 + obs.profile.warm_p95_ns);
        assert_eq!(result.transfer_bytes, 0);
        replay(&graph, &topo, options, &result).unwrap();
        let stale = PlanOptions {
            policy: ProfilePolicy::MeasurementRequired {
                now_unix_s: captured_unix_s + 1,
                max_age_s: 0,
            },
            ..options
        };
        assert!(schedule(&graph, &topo, stale).is_err());
    }
}

#[test]
fn invalid_fingerprint_and_excessive_fresh_preparation_reject_before_allocation() {
    let mut cfg = observe(DType::F32);
    cfg.device_fingerprint = "\ninvalid".into();
    assert!(measure_cpu_profile(cfg).is_err());
    let mut cfg = observe(DType::F32);
    cfg.case.warmup = 0;
    assert!(measure_cpu_profile(cfg).is_err());
    let mut cfg = observe(DType::F32);
    cfg.case.samples = 501;
    assert!(measure_cpu_profile(cfg).is_err());
    let mut cfg = observe(DType::F64);
    cfg.case.workload = Workload::Matmul {
        m: 0,
        k: 1_000_000,
        n: 2,
    };
    cfg.case.samples = 10;
    assert!(measure_cpu_profile(cfg).is_err());
}
