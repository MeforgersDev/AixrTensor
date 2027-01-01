#![cfg(feature = "vulkan-training")]
use aixr_collective::{Limits as RankLimits, LoopbackConfig, LoopbackCoordinator, LoopbackRank};
use aixr_training_runtime::vulkan_training::*;
use aixr_vulkan::{AdapterKind, AdapterPolicy, VulkanBackend, enumerate_devices};
use std::{
    collections::BTreeMap,
    process::{Command, Stdio},
    time::Duration,
};
const TOKEN: [u8; 16] = [23; 16];
const TIMEOUT: Duration = Duration::from_secs(30);
fn shape(r: usize, c: usize) -> Shape {
    Shape { rows: r, cols: c }
}
fn plan() -> Plan {
    Plan::compile(
        vec![
            Node::Input { shape: shape(1, 2) },
            Node::Input { shape: shape(1, 3) },
            Node::Parameter {
                name: "weight".into(),
                shape: shape(2, 3),
                trainable: true,
            },
            Node::Parameter {
                name: "bias".into(),
                shape: shape(1, 3),
                trainable: true,
            },
            Node::Matmul { left: 0, right: 2 },
            Node::Bias { input: 4, bias: 3 },
            Node::Binary {
                op: Binary::Sub,
                left: 5,
                right: 1,
            },
            Node::Binary {
                op: Binary::Mul,
                left: 6,
                right: 6,
            },
            Node::Mean { input: 7 },
        ],
        8,
        Limits::default(),
    )
    .unwrap()
}
fn example(rank: usize, step: usize) -> (Vec<f32>, Vec<f32>) {
    (
        vec![(rank + 1) as f32 / 8., (step + 1) as f32 / 7.],
        (0..3).map(|j| (j + rank + 1) as f32 / 9.).collect(),
    )
}
fn oracle(weights: &[f32], world: usize, step: usize) -> (Vec<f64>, f64) {
    let mut g = vec![0.; 9];
    let mut loss = 0.;
    let mut n = 0.;
    for rank in 0..world - 1 {
        let (x, y) = example(rank, step);
        for c in 0..3 {
            let pred = f64::from(weights[c])
                + f64::from(x[0]) * f64::from(weights[3 + c])
                + f64::from(x[1]) * f64::from(weights[6 + c]);
            let d = pred - f64::from(y[c]);
            loss += d * d / 3.;
            g[c] += 2. * d / 3.;
            for k in 0..2 {
                g[3 + k * 3 + c] += 2. * d * f64::from(x[k]) / 3.;
            }
        }
        n += 1.;
    }
    for v in &mut g {
        *v /= n;
    }
    (g, loss / n)
}
#[test]
#[ignore = "actual OS Vulkan ranks"]
fn child() {
    let world: usize = std::env::var("AIXR_SHARD_WORLD").unwrap().parse().unwrap();
    let id: usize = std::env::var("AIXR_SHARD_ID").unwrap().parse().unwrap();
    let addr = std::env::var("AIXR_SHARD_ADDR").unwrap().parse().unwrap();
    let mut rank =
        LoopbackRank::connect(addr, id, world, TOKEN, RankLimits::default(), TIMEOUT).unwrap();
    let dev = enumerate_devices()
        .unwrap()
        .into_iter()
        .find(|d| d.kind == AdapterKind::SoftwareCpu)
        .unwrap();
    let gpu =
        VulkanBackend::new_expected_uuid(dev.index, dev.uuid, AdapterPolicy::AnyVulkan).unwrap();
    let initial = BTreeMap::from([
        ("bias".into(), vec![0.01, -0.02, 0.03]),
        ("weight".into(), vec![0.1, -0.2, 0.15, 0.25, -0.12, 0.08]),
    ]);
    let config = AdamW {
        learning_rate: 0.02,
        beta1: 0.9,
        beta2: 0.99,
        epsilon: 1e-6,
        weight_decay: 0.01,
    };
    let mut trainer = ShardedDeviceTrainer::new(
        gpu,
        plan(),
        &initial,
        config,
        id,
        world,
        DeviceShardLimits::default(),
    )
    .unwrap();
    let mut full: Vec<f32> = initial.values().flatten().copied().collect();
    let mut first = [0.; 9];
    let mut second = [0.; 9];
    let mut comparisons = 0;
    let initial_local = trainer.owned_weights().to_vec();
    // A malformed rank input rejects transaction globally before publication.
    let bad = if id == 0 {
        vec![vec![1.], vec![1., 2., 3.]]
    } else {
        let (x, y) = example(id, 0);
        vec![x, y]
    };
    assert_eq!(
        trainer.train_step(&mut rank, &bad, 1, TIMEOUT).unwrap(),
        DeviceShardStep::SkippedInvalid
    );
    assert_eq!(trainer.owned_weights(), initial_local);
    assert_eq!(trainer.step_count(), 0);
    for step in 0..3 {
        let inputs = if id + 1 == world {
            vec![]
        } else {
            let (x, y) = example(id, step);
            vec![x, y]
        };
        let samples = u64::from(id + 1 != world);
        let result = trainer
            .train_step(&mut rank, &inputs, samples, TIMEOUT)
            .unwrap();
        let DeviceShardStep::Applied {
            step: actual_step,
            global_samples,
            mean_loss,
            owned_parameters,
            ..
        } = result
        else {
            panic!("{result:?}")
        };
        assert_eq!(actual_step, step as u64 + 1);
        assert_eq!(global_samples, (world - 1) as u64);
        let (g, loss) = oracle(&full, world, step);
        assert!((loss - mean_loss).abs() < 2e-6);
        for i in 0..9 {
            let b1 = f64::from(config.beta1);
            let b2 = f64::from(config.beta2);
            first[i] = b1 * first[i] + (1. - b1) * g[i];
            second[i] = b2 * second[i] + (1. - b2) * g[i] * g[i];
            let update = (first[i] / (1. - b1.powf(actual_step as f64)))
                / ((second[i] / (1. - b2.powf(actual_step as f64))).sqrt()
                    + f64::from(config.epsilon))
                + f64::from(config.weight_decay) * f64::from(full[i]);
            full[i] = (f64::from(full[i]) - f64::from(config.learning_rate) * update) as f32;
        }
        let range = trainer.owned_range();
        assert_eq!(range.len(), owned_parameters);
        for ((&a, &b), i) in trainer
            .owned_weights()
            .iter()
            .zip(&full[range.clone()])
            .zip(range)
        {
            assert!((a - b).abs() < 3e-6, "parameter {i}: {a} vs {b}");
            comparisons += 1;
        }
        let (m, v) = trainer.owned_moments();
        for (j, i) in trainer.owned_range().enumerate() {
            assert!((m[j] - first[i]).abs() < 3e-6);
            assert!((v[j] - second[i]).abs() < 3e-6);
            comparisons += 2;
        }
    }
    rank.finish(TIMEOUT).unwrap();
    println!(
        "rank {id} actual Vulkan sharded model {comparisons} independent parameter/moment checks"
    );
}
#[test]
#[ignore = "actual OS Vulkan ranks"]
fn actual_gpu_rank_sharded_compiled_graph() {
    for world in [2, 4] {
        let coordinator = LoopbackCoordinator::bind(
            world,
            TOKEN,
            LoopbackConfig {
                startup_timeout: TIMEOUT,
                generation_timeout: TIMEOUT,
                ..Default::default()
            },
        )
        .unwrap();
        let addr = coordinator.address().unwrap();
        let server = std::thread::spawn(move || coordinator.run());
        let children: Vec<_> = (0..world)
            .map(|id| {
                Command::new(std::env::current_exe().unwrap())
                    .args(["--ignored", "--exact", "child", "--nocapture"])
                    .env("AIXR_SHARD_WORLD", world.to_string())
                    .env("AIXR_SHARD_ID", id.to_string())
                    .env("AIXR_SHARD_ADDR", addr.to_string())
                    .stdout(Stdio::piped())
                    .stderr(Stdio::piped())
                    .spawn()
                    .unwrap()
            })
            .collect();
        for child in children {
            let out = child.wait_with_output().unwrap();
            assert!(
                out.status.success(),
                "{} {}",
                String::from_utf8_lossy(&out.stdout),
                String::from_utf8_lossy(&out.stderr)
            );
            println!("{}", String::from_utf8_lossy(&out.stdout));
        }
        assert!(server.join().unwrap().is_ok());
    }
}

fn layered_program(input: usize, output: usize, activate: bool) -> DeviceLayerProgram {
    let mut nodes = vec![
        Node::Input {
            shape: shape(1, input),
        },
        Node::Parameter {
            name: "bias".into(),
            shape: shape(1, output),
            trainable: true,
        },
        Node::Parameter {
            name: "weight".into(),
            shape: shape(input, output),
            trainable: true,
        },
        Node::Matmul { left: 0, right: 2 },
        Node::Bias { input: 3, bias: 1 },
    ];
    if activate {
        nodes.push(Node::Unary {
            op: Unary::Tanh,
            input: 4,
        });
    }
    let output_node = nodes.len() - 1;
    nodes.push(Node::Sum { input: output_node });
    DeviceLayerProgram {
        plan: Plan::compile(nodes, output_node + 1, Limits::default()).unwrap(),
        output: output_node,
        initial: BTreeMap::from([
            (
                "bias".into(),
                (0..output).map(|i| ((i as f32) - 0.5) * 0.03).collect(),
            ),
            (
                "weight".into(),
                (0..input * output)
                    .map(|i| ((i * 7 % 13) as f32 - 6.) / 19.)
                    .collect(),
            ),
        ]),
    }
}
fn layer_example(rank: usize, step: usize) -> (Vec<f32>, Vec<f32>) {
    (
        vec![0.15 + rank as f32 / 11., -0.2 + step as f32 / 9.],
        vec![rank as f32 / 17., 0.3 - step as f32 / 13.],
    )
}
fn layer_oracle(w: &[Vec<f32>], world: usize, step: usize) -> (Vec<Vec<f64>>, f64) {
    let mut grads = vec![vec![0.; 9], vec![0.; 8]];
    let mut loss = 0.;
    for rank in 0..world - 1 {
        let (x, y) = layer_example(rank, step);
        let x = x.iter().map(|v| f64::from(*v)).collect::<Vec<_>>();
        let h = (0..3)
            .map(|c| {
                (f64::from(w[0][c]) + x[0] * f64::from(w[0][3 + c]) + x[1] * f64::from(w[0][6 + c]))
                    .tanh()
            })
            .collect::<Vec<_>>();
        let mut dh = [0.; 3];
        for c in 0..2 {
            let pred = f64::from(w[1][c])
                + (0..3)
                    .map(|j| h[j] * f64::from(w[1][2 + j * 2 + c]))
                    .sum::<f64>();
            let d = pred - f64::from(y[c]);
            loss += d * d / 2.;
            grads[1][c] += d;
            for j in 0..3 {
                grads[1][2 + j * 2 + c] += h[j] * d;
                dh[j] += d * f64::from(w[1][2 + j * 2 + c]);
            }
        }
        for c in 0..3 {
            let d = dh[c] * (1. - h[c] * h[c]);
            grads[0][c] += d;
            for j in 0..2 {
                grads[0][3 + j * 3 + c] += x[j] * d;
            }
        }
    }
    let count = (world - 1) as f64;
    for v in grads.iter_mut().flatten() {
        *v /= count;
    }
    (grads, loss / count)
}
#[test]
#[ignore = "actual OS Vulkan ranks"]
fn layered_child() {
    let world: usize = std::env::var("AIXR_SHARD_WORLD").unwrap().parse().unwrap();
    let id: usize = std::env::var("AIXR_SHARD_ID").unwrap().parse().unwrap();
    let addr = std::env::var("AIXR_SHARD_ADDR").unwrap().parse().unwrap();
    let mut rank =
        LoopbackRank::connect(addr, id, world, TOKEN, RankLimits::default(), TIMEOUT).unwrap();
    let d = enumerate_devices()
        .unwrap()
        .into_iter()
        .find(|d| d.kind == AdapterKind::SoftwareCpu)
        .unwrap();
    let gpu = VulkanBackend::new_expected_uuid(d.index, d.uuid, AdapterPolicy::AnyVulkan).unwrap();
    let programs = vec![layered_program(2, 3, true), layered_program(3, 2, false)];
    let mut w = programs
        .iter()
        .map(|p| p.initial.values().flatten().copied().collect::<Vec<_>>())
        .collect::<Vec<_>>();
    let config = AdamW {
        learning_rate: 0.02,
        beta1: 0.9,
        beta2: 0.99,
        epsilon: 1e-6,
        weight_decay: 0.01,
    };
    let mut trainer = LayeredShardedDeviceTrainer::new(
        gpu,
        programs,
        config,
        id,
        world,
        LayeredDeviceLimits::default(),
    )
    .unwrap();
    let mut first = vec![vec![0.; 9], vec![0.; 8]];
    let mut second = first.clone();
    let before = trainer.layer_shard(0).unwrap().owned_weights().to_vec();
    let bad = if id == 0 {
        Some((&[1.][..], &[1., 2.][..]))
    } else {
        None
    };
    assert_eq!(
        trainer.train_step(&mut rank, bad, TIMEOUT).unwrap(),
        LayeredDeviceStep::SkippedInvalid
    );
    assert_eq!(trainer.layer_shard(0).unwrap().owned_weights(), before);
    assert_eq!(trainer.step_count(), 0);
    let mut checked = 0;
    for step in 0..3 {
        let (x, y) = layer_example(id, step);
        let local = (id + 1 < world).then_some((x.as_slice(), y.as_slice()));
        let LayeredDeviceStep::Applied(r) = trainer.train_step(&mut rank, local, TIMEOUT).unwrap()
        else {
            panic!("no update");
        };
        assert_eq!(r.layer_gathers, 4);
        assert_eq!(r.layer_reductions, 2);
        assert_eq!(r.global_samples, (world - 1) as u64);
        assert_eq!(r.step, step as u64 + 1);
        assert!(r.peak_full_parameter_elements < 17);
        let (g, loss) = layer_oracle(&w, world, step);
        assert!((r.mean_loss - loss).abs() < 3e-6);
        let b1 = f64::from(config.beta1);
        let b2 = f64::from(config.beta2);
        for j in 0..2 {
            for i in 0..w[j].len() {
                first[j][i] = b1 * first[j][i] + (1. - b1) * g[j][i];
                second[j][i] = b2 * second[j][i] + (1. - b2) * g[j][i] * g[j][i];
                let upd = (first[j][i] / (1. - b1.powf(r.step as f64)))
                    / ((second[j][i] / (1. - b2.powf(r.step as f64))).sqrt()
                        + f64::from(config.epsilon))
                    + f64::from(config.weight_decay) * f64::from(w[j][i]);
                w[j][i] = (f64::from(w[j][i]) - f64::from(config.learning_rate) * upd) as f32;
            }
            let layer = trainer.layer_shard(j).unwrap();
            let (m, v) = layer.owned_moments();
            for (a, i) in layer.owned_range().enumerate() {
                assert!((layer.owned_weights()[a] - w[j][i]).abs() < 3e-6);
                assert!((m[a] - first[j][i]).abs() < 3e-6);
                assert!((v[a] - second[j][i]).abs() < 3e-6);
                checked += 3;
            }
        }
    }
    rank.finish(TIMEOUT).unwrap();
    println!(
        "Vulkan layered rank {id}/{world}: {checked} independent F64 parameter and moment checks."
    );
}
#[test]
#[ignore = "actual OS Vulkan ranks"]
fn actual_gpu_layerwise_fsdp_compiled_graph() {
    for world in [2, 4] {
        let coordinator = LoopbackCoordinator::bind(
            world,
            TOKEN,
            LoopbackConfig {
                startup_timeout: TIMEOUT,
                generation_timeout: TIMEOUT,
                ..Default::default()
            },
        )
        .unwrap();
        let addr = coordinator.address().unwrap();
        let server = std::thread::spawn(move || coordinator.run());
        let children = (0..world)
            .map(|id| {
                Command::new(std::env::current_exe().unwrap())
                    .args(["--ignored", "--exact", "layered_child", "--nocapture"])
                    .env("AIXR_SHARD_WORLD", world.to_string())
                    .env("AIXR_SHARD_ID", id.to_string())
                    .env("AIXR_SHARD_ADDR", addr.to_string())
                    .stdout(Stdio::piped())
                    .stderr(Stdio::piped())
                    .spawn()
                    .unwrap()
            })
            .collect::<Vec<_>>();
        for child in children {
            let out = child.wait_with_output().unwrap();
            assert!(
                out.status.success(),
                "{} {}",
                String::from_utf8_lossy(&out.stdout),
                String::from_utf8_lossy(&out.stderr)
            );
            println!("{}", String::from_utf8_lossy(&out.stdout));
        }
        assert!(server.join().unwrap().is_ok());
    }
}
