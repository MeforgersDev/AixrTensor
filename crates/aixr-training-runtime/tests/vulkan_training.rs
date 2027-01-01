#![cfg(feature = "vulkan-training")]
use aixr_training_runtime::vulkan_training::*;
use aixr_vulkan::{AdapterKind, AdapterPolicy, VulkanBackend, enumerate_devices};
use std::collections::BTreeMap;
fn backend() -> VulkanBackend {
    let index = std::env::var("AIXR_VULKAN_TEST_DEVICE").map_or(0, |x| x.parse().unwrap());
    let devs = enumerate_devices().unwrap();
    let dev = &devs[index];
    let policy = if std::env::var_os("AIXR_REQUIRE_PHYSICAL_GPU").is_some() {
        AdapterPolicy::PhysicalGpuOnly
    } else {
        AdapterPolicy::AnyVulkan
    };
    let gpu = VulkanBackend::new_expected_uuid(index, dev.uuid, policy).unwrap();
    if std::env::var_os("AIXR_TEST_REQUIRE_SOFTWARE").is_some() {
        assert_eq!(gpu.info().kind, AdapterKind::SoftwareCpu);
    }
    eprintln!(
        "Vulkan training adapter={} {:?} {:02x?}",
        gpu.info().name,
        gpu.info().kind,
        gpu.info().uuid
    );
    gpu
}
fn shape(rows: usize, cols: usize) -> Shape {
    Shape { rows, cols }
}
fn param(name: &str, rows: usize, cols: usize, trainable: bool) -> Node {
    Node::Parameter {
        name: name.into(),
        shape: shape(rows, cols),
        trainable,
    }
}
fn binary(op: Binary, left: usize, right: usize) -> Node {
    Node::Binary { op, left, right }
}
fn unary(op: Unary, input: usize) -> Node {
    Node::Unary { op, input }
}
fn near(a: &[f32], b: &[f64], tol: f64, max: &mut f64) -> usize {
    assert_eq!(a.len(), b.len());
    for (&x, &y) in a.iter().zip(b) {
        let e = (f64::from(x) - y).abs();
        assert!(
            x.is_finite() && e <= tol + tol * y.abs(),
            "{x} vs {y}, abs {e}"
        );
        *max = max.max(e);
    }
    a.len()
}
fn matmul(a: &[f64], b: &[f64], m: usize, k: usize, n: usize) -> Vec<f64> {
    let mut out = vec![0.; m * n];
    for i in 0..m {
        for j in 0..n {
            for q in 0..k {
                out[i * n + j] += a[i * k + q] * b[q * n + j];
            }
        }
    }
    out
}
fn f64s(a: &[f32]) -> Vec<f64> {
    a.iter().map(|&x| f64::from(x)).collect()
}
fn fd(mut a: Vec<f64>, mut f: impl FnMut(&[f64]) -> f64) -> Vec<f64> {
    let mut out = vec![0.; a.len()];
    for i in 0..a.len() {
        let old = a[i];
        let eps = 1e-5;
        a[i] = old + eps;
        let hi = f(&a);
        a[i] = old - eps;
        let lo = f(&a);
        a[i] = old;
        out[i] = (hi - lo) / (2. * eps);
    }
    out
}
#[test]
#[ignore = "requires actual native Vulkan"]
fn native_reverse_dag_all_supported_operations_and_finite_difference() {
    let gpu = backend();
    // Shared nodes create genuine fork/join derivative accumulation.
    let nodes = vec![
        Node::Input { shape: shape(2, 3) },
        param("weight", 3, 2, true),
        param("bias", 1, 2, true),
        Node::Matmul { left: 0, right: 1 },
        Node::Bias { input: 3, bias: 2 },
        unary(Unary::Exp, 4),
        unary(Unary::Log, 5),
        unary(Unary::Sqrt, 5),
        unary(Unary::Tanh, 4),
        unary(Unary::Sigmoid, 4),
        unary(Unary::Silu, 4),
        unary(Unary::Relu, 4),
        unary(Unary::Neg, 6),
        binary(Binary::Add, 7, 8),
        binary(Binary::Add, 13, 9),
        binary(Binary::Add, 14, 10),
        binary(Binary::Add, 15, 11),
        binary(Binary::Sub, 16, 12),
        binary(Binary::Mul, 17, 17),
        binary(Binary::Div, 18, 5),
        Node::Transpose { input: 19 },
        Node::Sum { input: 20 },
        Node::Mean { input: 19 },
        binary(Binary::Add, 21, 22),
    ];
    let plan = Plan::compile(nodes, 23, Limits::default()).unwrap();
    let initial = BTreeMap::from([
        ("weight".into(), vec![0.25, -0.15, 0.17, 0.29, -0.21, 0.11]),
        ("bias".into(), vec![0.13, -0.27]),
    ]);
    let w = f64s(&initial["weight"]);
    let b = f64s(&initial["bias"]);
    let x = vec![0.3, 0.1, -0.25, -0.16, 0.37, 0.21];
    let xf = f64s(&x);
    let oracle = |w: &[f64], b: &[f64]| {
        let z = matmul(&xf, w, 2, 3, 2);
        let reduced = z
            .iter()
            .enumerate()
            .map(|(i, &v)| {
                let v = v + b[i % 2];
                let ex = v.exp();
                let sig = 1. / (1. + (-v).exp());
                let t = ex.sqrt() + v.tanh() + sig + v * sig + v.max(0.) + ex.ln();
                t * t / ex
            })
            .sum::<f64>();
        reduced + reduced / 4.
    };
    let trainer = Trainer::new(gpu.clone(), plan, &initial, AdamW::default()).unwrap();
    let input = trainer.upload_inputs(&[x]).unwrap();
    let before = gpu.stats();
    let grad = trainer.gradients_device(&input).unwrap();
    let after = gpu.stats();
    assert_eq!(grad.trainable.len(), 2);
    assert_eq!(
        after.download_bytes - before.download_bytes,
        grad.validation_readback_bytes
    );
    assert!(after.dispatches > before.dispatches);
    let mut max = 0.;
    let mut count = near(
        &gpu.download(&grad.loss).unwrap(),
        &[oracle(&w, &b)],
        2e-5,
        &mut max,
    );
    count += near(
        &gpu.download(&grad.trainable["weight"]).unwrap(),
        &fd(w.clone(), |v| oracle(v, &b)),
        2e-4,
        &mut max,
    );
    count += near(
        &gpu.download(&grad.trainable["bias"]).unwrap(),
        &fd(b.clone(), |v| oracle(&w, v)),
        2e-4,
        &mut max,
    );
    eprintln!(
        "native reverse DAG independent objective+gradient scalars={count}, max_abs={max:.12e}, validated_scalar_bytes={}",
        grad.validation_readback_bytes
    );
}
fn lora_fixture() -> (LoraPlan, BTreeMap<String, Vec<f32>>, Vec<Vec<f32>>) {
    let plan = LoraPlan::compile(
        2,
        3,
        2,
        vec![
            LoraAdapter {
                name: "task".into(),
                rank: 2,
                alpha: 2.5,
                trainable: true,
            },
            LoraAdapter {
                name: "frozen".into(),
                rank: 1,
                alpha: 0.5,
                trainable: false,
            },
        ],
        Limits::default(),
    )
    .unwrap();
    let initial = BTreeMap::from([
        (
            "base.weight".into(),
            vec![0.2, -0.17, 0.1, 0.3, -0.21, 0.27],
        ),
        ("task.a".into(), vec![0.13, -0.24, 0.2, 0.11, -0.17, 0.21]),
        ("task.b".into(), vec![0.24, -0.16, 0.1, 0.27]),
        ("frozen.a".into(), vec![0.2, -0.1, 0.15]),
        ("frozen.b".into(), vec![0.21, 0.12]),
    ]);
    (
        plan,
        initial,
        vec![
            vec![0.5, 0.1, -0.3, -0.21, 0.6, 0.23],
            vec![0.17, -0.31, -0.22, 0.33],
        ],
    )
}
fn lora_oracle(x: &[f64], base: &[f64], a: &[f64], b: &[f64], fa: &[f64], fb: &[f64]) -> Vec<f64> {
    let w = matmul(x, base, 2, 3, 2);
    let xa = matmul(x, a, 2, 3, 2);
    let delta = matmul(&xa, b, 2, 2, 2);
    let frozen = matmul(&matmul(x, fa, 2, 3, 1), fb, 2, 1, 2);
    w.iter()
        .zip(delta)
        .zip(frozen)
        .map(|((&v, d), f)| v + 1.25 * d + 0.5 * f)
        .collect()
}
#[test]
#[ignore = "requires actual native Vulkan"]
fn native_lora_frozen_registry_adamw_checkpoint_and_merge_checked_against_f64() {
    let gpu = backend();
    let (plan, initial, feeds) = lora_fixture();
    let optimizer = AdamW {
        learning_rate: 0.035,
        beta1: 0.81,
        beta2: 0.94,
        epsilon: 1e-6,
        weight_decay: 0.018,
    };
    let mut trainer = Trainer::new(gpu.clone(), plan.plan.clone(), &initial, optimizer).unwrap();
    let mut replay = Trainer::new(gpu.clone(), plan.plan.clone(), &initial, optimizer).unwrap();
    let input = trainer.upload_inputs(&feeds).unwrap();
    let base = f64s(&initial["base.weight"]);
    let fa = f64s(&initial["frozen.a"]);
    let fb = f64s(&initial["frozen.b"]);
    let x = f64s(&feeds[0]);
    let target = f64s(&feeds[1]);
    let mut a = f64s(&initial["task.a"]);
    let mut b = f64s(&initial["task.b"]);
    let loss = |a: &[f64], b: &[f64]| {
        lora_oracle(&x, &base, a, b, &fa, &fb)
            .iter()
            .zip(&target)
            .map(|(p, t)| (p - t).powi(2))
            .sum::<f64>()
            / 4.
    };
    let initial_loss = loss(&a, &b);
    let mut ma = vec![0.; a.len()];
    let mut va = ma.clone();
    let mut mb = vec![0.; b.len()];
    let mut vb = mb.clone();
    let mut max = 0f64;
    let mut count = 0usize;
    let mut last_loss = 0f32;
    for step in 1..=24 {
        let ga = fd(a.clone(), |v| loss(v, &b));
        let gb = fd(b.clone(), |v| loss(&a, v));
        // Compare actual native derivative before update to independent F64 FD.
        let grad = trainer.gradients_device(&input).unwrap();
        assert_eq!(
            grad.trainable.keys().cloned().collect::<Vec<_>>(),
            ["task.a", "task.b"]
        );
        count += near(
            &gpu.download(&grad.trainable["task.a"]).unwrap(),
            &ga,
            5e-5,
            &mut max,
        );
        count += near(
            &gpu.download(&grad.trainable["task.b"]).unwrap(),
            &gb,
            5e-5,
            &mut max,
        );
        count += near(
            &gpu.download(&grad.loss).unwrap(),
            &[loss(&a, &b)],
            5e-5,
            &mut max,
        );
        drop(grad);
        let before = gpu.stats();
        let report = trainer.step_device(&input).unwrap();
        let after = gpu.stats();
        assert_eq!(report.step, step);
        assert_eq!(report.frozen_parameters, 3);
        assert_eq!(report.trainable_parameters, 2);
        assert_eq!(
            after.download_bytes - before.download_bytes,
            report.explicit_scalar_readback_bytes
        );
        assert!(report.native_dispatches > 0 && report.persistent_moment_bytes == 80);
        last_loss = report.loss;
        for (weight, moment, variance, gradient) in [
            (&mut a, &mut ma, &mut va, ga),
            (&mut b, &mut mb, &mut vb, gb),
        ] {
            for (((w, m), v), g) in weight.iter_mut().zip(moment).zip(variance).zip(gradient) {
                *m = f64::from(optimizer.beta1) * *m + f64::from(1. - optimizer.beta1) * g;
                *v = f64::from(optimizer.beta2) * *v + f64::from(1. - optimizer.beta2) * g * g;
                let mh = *m / (1. - f64::from(optimizer.beta1).powf(step as f64));
                let vh = *v / (1. - f64::from(optimizer.beta2).powf(step as f64));
                *w -= f64::from(optimizer.learning_rate)
                    * (mh / (vh.sqrt() + f64::from(optimizer.epsilon))
                        + f64::from(optimizer.weight_decay) * *w);
            }
        }
        for (name, w, m, v) in [("task.a", &a, &ma, &va), ("task.b", &b, &mb, &vb)] {
            count += near(&trainer.parameter(name).unwrap(), w, 8e-5, &mut max);
            let (mm, vv) = trainer.moments_device(name).unwrap().unwrap();
            count += near(&gpu.download(&mm).unwrap(), m, 8e-5, &mut max);
            count += near(&gpu.download(&vv).unwrap(), v, 8e-5, &mut max);
        }
        for name in ["base.weight", "frozen.a", "frozen.b"] {
            assert_eq!(trainer.parameter(name).unwrap(), initial[name]);
            assert!(trainer.moments_device(name).unwrap().is_none());
        }
        if step == 4 {
            let ck = trainer.checkpoint().unwrap();
            replay.restore_checkpoint(&ck).unwrap();
            assert_eq!(replay.checkpoint().unwrap(), ck);
            let mut corrupt = ck.clone();
            corrupt[80] ^= 1;
            let before = gpu.stats();
            assert!(replay.restore_checkpoint(&corrupt).is_err());
            assert_eq!(gpu.stats(), before);
            // Different frozen base must not accept the checkpoint, even with
            // matching layout/optimizer.
            let mut modified = initial.clone();
            modified.get_mut("base.weight").unwrap()[0] += 0.01;
            let mut wrong =
                Trainer::new(gpu.clone(), plan.plan.clone(), &modified, optimizer).unwrap();
            let before = gpu.stats();
            assert!(wrong.restore_checkpoint(&ck).is_err());
            assert_eq!(gpu.stats(), before);
        }
        if step > 4 {
            replay.step_device(&input).unwrap();
            assert_eq!(replay.checkpoint().unwrap(), trainer.checkpoint().unwrap());
        }
    }
    assert!(
        f64::from(last_loss) < initial_loss * 0.3,
        "loss {initial_loss} -> {last_loss}"
    );
    let unmerged = trainer.evaluate_device(&input, plan.prediction).unwrap();
    let merged = plan.merged_weight_device(&trainer).unwrap();
    let merged_logits = gpu.matmul_buffers(&input[0], &merged, 2, 3, 2).unwrap();
    let expected = lora_oracle(&x, &base, &a, &b, &fa, &fb);
    count += near(&gpu.download(&unmerged).unwrap(), &expected, 8e-5, &mut max);
    count += near(
        &gpu.download(&merged_logits).unwrap(),
        &expected,
        8e-5,
        &mut max,
    );
    let un = f64s(&gpu.download(&unmerged).unwrap());
    count += near(&gpu.download(&merged_logits).unwrap(), &un, 2e-6, &mut max);
    let ck = trainer.checkpoint().unwrap();
    let bad = gpu.upload(&[f32::NAN, 0., 0., 0., 0., 0.]).unwrap();
    assert!(trainer.step_device(&[bad, input[1].clone()]).is_err());
    assert_eq!(trainer.checkpoint().unwrap(), ck);
    eprintln!(
        "native AdamW/LoRA 24 updates independent scalar checks={count}, max_abs={max:.12e}, initial_loss={initial_loss:.8} final_loss={last_loss:.8}, checkpoint_bytes={}",
        ck.len()
    );
}
#[test]
fn verifier_rejects_invalid_shapes_rate_limits_and_disconnected_parameters() {
    let input = Node::Input { shape: shape(2, 2) };
    let p = param("p", 2, 2, true);
    let graph = vec![
        input.clone(),
        p.clone(),
        Node::Matmul { left: 0, right: 1 },
        Node::Mean { input: 2 },
    ];
    assert!(Plan::compile(graph.clone(), 3, Limits::default()).is_ok());
    assert!(
        Plan::compile(
            graph.clone(),
            3,
            Limits {
                max_dot_terms: 1,
                ..Default::default()
            }
        )
        .is_err()
    );
    assert!(
        Plan::compile(
            graph.clone(),
            3,
            Limits {
                max_logical_bytes: 1,
                ..Default::default()
            }
        )
        .is_err()
    );
    assert!(
        Plan::compile(
            vec![input.clone(), p.clone(), Node::Mean { input: 0 }],
            2,
            Limits::default()
        )
        .is_err()
    );
    assert!(
        Plan::compile(
            vec![
                input.clone(),
                p.clone(),
                Node::Matmul { left: 0, right: 3 },
                Node::Mean { input: 2 }
            ],
            3,
            Limits::default()
        )
        .is_err()
    );
    assert!(
        Plan::compile(
            vec![
                input.clone(),
                p.clone(),
                param("p", 2, 2, true),
                Node::Mean { input: 1 }
            ],
            3,
            Limits::default()
        )
        .is_err()
    );
    assert!(
        Plan::compile(
            vec![
                input,
                p,
                Node::Constant {
                    shape: shape(1, 1),
                    values: vec![f32::NAN]
                },
                Node::Mean { input: 1 }
            ],
            3,
            Limits::default()
        )
        .is_err()
    );
}
