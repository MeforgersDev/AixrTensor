use aixr_autograd::AdamWConfig;
use aixr_checkpoint_grad::{Activation, CheckpointPolicy, DenseLayer, Sequential};
use aixr_core::{DType, Tensor};
use aixr_training_runtime::{Config, Dataset, Error, Limits, OptimizerConfig, Session};

fn tensor(v: Vec<f64>, s: &[usize]) -> Tensor {
    Tensor::from_f64(v, s).unwrap()
}
fn vals(t: &Tensor) -> Vec<f64> {
    t.to_vec_f64().unwrap()
}
fn close(a: f64, b: f64, t: f64) {
    assert!((a - b).abs() <= t * (1. + b.abs()), "{a} != {b} tol {t}");
}
fn exact(a: &Tensor, b: &Tensor) {
    assert_eq!(a.shape(), b.shape());
    assert!(
        vals(a)
            .iter()
            .zip(vals(b))
            .all(|(&a, b)| a.to_bits() == b.to_bits())
    );
}
fn equal(a: &Session, b: &Session) {
    assert_eq!(a.steps(), b.steps());
    assert_eq!(a.epoch(), b.epoch());
    assert_eq!(a.row_offset(), b.row_offset());
    assert_eq!(a.next_indices(), b.next_indices());
    for (a, b) in a.model().layers().iter().zip(b.model().layers()) {
        exact(a.weight(), b.weight());
        exact(a.bias(), b.bias());
    }
    match (a.adamw_states(), b.adamw_states()) {
        (Some(a), Some(b)) => {
            for (a, b) in a.iter().flatten().zip(b.iter().flatten()) {
                assert_eq!(a.step_count(), b.step_count());
                exact(a.first_moment(), b.first_moment());
                exact(a.second_moment(), b.second_moment());
            }
        }
        (None, None) => {}
        _ => panic!("optimizer kind differs"),
    }
}
fn model() -> Sequential {
    Sequential::new(vec![
        DenseLayer::new(
            tensor(vec![0.1, -0.4, 0.5, 0.2, 0.3, -0.1], &[2, 3]),
            tensor(vec![0.1, -0.2, 0.15], &[3]),
            Activation::Tanh,
        )
        .unwrap(),
        DenseLayer::new(
            tensor(vec![0.2, -0.1, 0.25], &[3, 1]),
            tensor(vec![0.05], &[1]),
            Activation::Identity,
        )
        .unwrap(),
    ])
    .unwrap()
}
fn data() -> Dataset {
    let input = vec![
        -1., 0.2, 0.5, 1., 1.5, -0.4, -0.4, -0.7, 1.1, 1.2, -0.8, -0.1, 0.3, -0.9,
    ];
    let target = input
        .as_chunks::<2>()
        .0
        .iter()
        .map(|x| 0.8 * x[0] - 0.4 * x[1] + 0.3)
        .collect();
    Dataset::new(
        tensor(input, &[7, 2]),
        tensor(target, &[7, 1]),
        Limits::default(),
    )
    .unwrap()
}
fn cfg(policy: CheckpointPolicy) -> Config {
    Config {
        batch_size: 4,
        micro_batch_size: 3,
        shuffle: true,
        checkpoint_policy: policy,
        optimizer: OptimizerConfig::AdamW(AdamWConfig {
            learning_rate: 0.03,
            weight_decay: 0.001,
            ..Default::default()
        }),
        clip_global_norm: Some(2.),
    }
}

fn fixed_loss(s: &Session) -> f64 {
    (s.batch_gradient(&[0, 1, 2, 3]).unwrap().mean_squared_error * 4.
        + s.batch_gradient(&[4, 5, 6]).unwrap().mean_squared_error * 3.)
        / 7.
}
#[test]
fn deterministic_saved_replay_and_mid_epoch_resume() {
    let mut saved = Session::new(
        model(),
        data(),
        cfg(CheckpointPolicy::SaveAll),
        74,
        Limits::default(),
    )
    .unwrap();
    let mut replay = Session::new(
        model(),
        data(),
        cfg(CheckpointPolicy::Every(1)),
        74,
        Limits::default(),
    )
    .unwrap();
    let full_before = fixed_loss(&replay);
    let mut retained = None;
    let mut first = 0.;
    let mut last = 0.;
    let mut epoch_indices: Vec<usize> = Vec::new();
    for i in 0..161 {
        let a = saved.step().unwrap();
        let b = replay.step().unwrap();
        assert_eq!(a.indices, b.indices);
        assert_eq!(
            a.mean_squared_error.to_bits(),
            b.mean_squared_error.to_bits()
        );
        assert_eq!(
            a.unclipped_gradient_norm.to_bits(),
            b.unclipped_gradient_norm.to_bits()
        );
        assert_eq!(a.gradient_scale.to_bits(), b.gradient_scale.to_bits());
        assert_eq!(a.statistics.replayed_layers, 0);
        assert_eq!(b.statistics.replayed_layers, b.statistics.forward_layers);
        equal(&saved, &replay);
        epoch_indices.extend(&b.indices);
        if replay.row_offset() == 0 {
            epoch_indices.sort_unstable();
            assert_eq!(epoch_indices, (0..7).collect::<Vec<usize>>());
            epoch_indices.clear();
        }
        if i == 0 {
            first = b.mean_squared_error;
        }
        last = b.mean_squared_error;
        if i == 30 {
            assert_ne!(replay.row_offset(), 0);
            let bytes = replay.to_bytes().unwrap();
            let restored = Session::from_bytes(&bytes, data(), Limits::default()).unwrap();
            assert_eq!(bytes, restored.to_bytes().unwrap());
            retained = Some(restored);
        } else if let Some(restored) = &mut retained {
            assert_eq!(b, restored.step().unwrap());
            equal(&replay, restored);
            assert_eq!(replay.to_bytes().unwrap(), restored.to_bytes().unwrap());
        }
    }
    assert!(last < first * 0.03, "{first} -> {last}");
    let full_after = fixed_loss(&replay);
    close(full_after, fixed_loss(&saved), 0.);
    assert!(full_after < full_before * 0.01);
    println!("Fixed complete data MSE {full_before:.12e} -> {full_after:.12e}");
    println!(
        "AdamW replay/saved exact 161 steps, resume 130 steps, MSE {first:.12e} -> {last:.12e}"
    );
}
#[test]
fn logical_microbatch_gradient_and_sgd_finite_differences() {
    let x = [
        -1., 0.2, 0.5, 1., 1.5, -0.4, -0.4, -0.7, 1.1, 1.2, -0.8, -0.1, 0.3, -0.9,
    ];
    let y: Vec<_> = x
        .as_chunks::<2>()
        .0
        .iter()
        .map(|x| 0.8 * x[0] - 0.4 * x[1] + 0.3)
        .collect();
    let m = model();
    let ids = [0, 5, 6, 1];
    let mut c = cfg(CheckpointPolicy::Every(1));
    c.shuffle = false;
    c.clip_global_norm = None;
    c.optimizer = OptimizerConfig::Sgd {
        learning_rate: 0.05,
        weight_decay: 0.,
    };
    let a = Session::new(m.clone(), data(), c, 42, Limits::default()).unwrap();
    let b = Session::new(
        m.clone(),
        data(),
        Config {
            micro_batch_size: 4,
            ..c
        },
        42,
        Limits::default(),
    )
    .unwrap();
    let g = a.batch_gradient(&ids).unwrap();
    let g2 = b.batch_gradient(&ids).unwrap();
    close(g.mean_squared_error, g2.mean_squared_error, 0.);
    assert_eq!(g.statistics.microbatches, 2);
    assert_eq!(g2.statistics.microbatches, 1);
    // Independent scalar model and MSE. Parameter order: first W,b, second W,b.
    let params: Vec<f64> = m
        .layers()
        .iter()
        .flat_map(|l| vals(l.weight()).into_iter().chain(vals(l.bias())))
        .collect();
    let scalar_loss = |p: &[f64]| {
        ids.iter()
            .map(|&i| {
                let h = (0..3)
                    .map(|j| (p[j] * x[2 * i] + p[3 + j] * x[2 * i + 1] + p[6 + j]).tanh())
                    .collect::<Vec<_>>();
                let prediction = p[12] + (0..3).map(|j| p[9 + j] * h[j]).sum::<f64>();
                (prediction - y[i]).powi(2)
            })
            .sum::<f64>()
            / ids.len() as f64
    };
    close(g.mean_squared_error, scalar_loss(&params), 1e-15);
    let flattened: Vec<_> = g
        .layers
        .iter()
        .flat_map(|l| vals(&l.weight).into_iter().chain(vals(&l.bias)))
        .collect();
    let whole: Vec<_> = g2
        .layers
        .iter()
        .flat_map(|l| vals(&l.weight).into_iter().chain(vals(&l.bias)))
        .collect();
    let mut max_error = 0_f64;
    for (i, &analytic) in flattened.iter().enumerate() {
        close(analytic, whole[i], 1e-14);
        let mut p = params.clone();
        let mut q = params.clone();
        let h = 1e-5;
        p[i] += h;
        q[i] -= h;
        let fd = (scalar_loss(&p) - scalar_loss(&q)) / (2. * h);
        close(analytic, fd, 1e-9);
        max_error = max_error.max((fd - analytic).abs());
    }
    println!("Unequal microbatches independent scalar central FD max error {max_error:.3e}");
    let mut a = a;
    let grad = a.batch_gradient(a.next_indices()).unwrap();
    a.step().unwrap();
    for ((old, new), g) in m.layers().iter().zip(a.model().layers()).zip(grad.layers) {
        for (&w, (n, g)) in vals(old.weight())
            .iter()
            .zip(vals(new.weight()).into_iter().zip(vals(&g.weight)))
        {
            close(n, w - 0.05 * g, 1e-15);
        }
        for (&b, (n, g)) in vals(old.bias())
            .iter()
            .zip(vals(new.bias()).into_iter().zip(vals(&g.bias)))
        {
            close(n, b - 0.05 * g, 1e-15);
        }
    }
}
#[test]
fn analytic_adamw_updates_and_clipping() {
    let m = Sequential::new(vec![
        DenseLayer::new(
            tensor(vec![0.5], &[1, 1]),
            tensor(vec![-0.1], &[1]),
            Activation::Identity,
        )
        .unwrap(),
    ])
    .unwrap();
    let d = Dataset::new(
        tensor(vec![2.], &[1, 1]),
        tensor(vec![3.], &[1, 1]),
        Limits::default(),
    )
    .unwrap();
    let c = AdamWConfig {
        learning_rate: 0.03,
        beta1: 0.8,
        beta2: 0.9,
        epsilon: 1e-6,
        weight_decay: 0.02,
    };
    let mut session = Session::new(
        m,
        d,
        Config {
            batch_size: 1,
            micro_batch_size: 1,
            shuffle: false,
            checkpoint_policy: CheckpointPolicy::Every(1),
            optimizer: OptimizerConfig::AdamW(c),
            clip_global_norm: Some(1.),
        },
        3,
        Limits::default(),
    )
    .unwrap();
    let mut p = [0.5, -0.1];
    let mut m = [0., 0.];
    let mut v = [0., 0.];
    for step in 1..=15 {
        let residual = 2. * p[0] + p[1] - 3.;
        let grads = [4. * residual, 2. * residual];
        let norm: f64 = f64::hypot(grads[0], grads[1]);
        let scale = (1. / norm).min(1.);
        let result = session.step().unwrap();
        close(result.mean_squared_error, residual * residual, 1e-14);
        close(result.gradient_scale, scale, 1e-14);
        for i in 0..2 {
            let g = grads[i] * scale;
            m[i] = c.beta1 * m[i] + (1. - c.beta1) * g;
            v[i] = c.beta2 * v[i] + (1. - c.beta2) * g * g;
            let mh = m[i] / (1. - c.beta1.powi(step));
            let vh = v[i] / (1. - c.beta2.powi(step));
            p[i] = p[i] * (1. - c.learning_rate * c.weight_decay)
                - c.learning_rate * mh / (vh.sqrt() + c.epsilon);
            let state = &session.adamw_states().unwrap()[0][i];
            close(vals(state.first_moment())[0], m[i], 1e-14);
            close(vals(state.second_moment())[0], v[i], 1e-14);
        }
        close(vals(session.model().layers()[0].weight())[0], p[0], 1e-14);
        close(vals(session.model().layers()[0].bias())[0], p[1], 1e-14);
    }
    println!(
        "Native clipped AdamW independent recurrence after 15 steps: {:?}",
        p
    );
}
#[test]
fn atomic_file_resume_and_invalid_file() {
    let mut s = Session::new(
        model(),
        data(),
        cfg(CheckpointPolicy::Every(1)),
        44,
        Limits::default(),
    )
    .unwrap();
    s.step().unwrap();
    let path = std::env::temp_dir().join(format!(
        "aixr-training-runtime-{}.axtrain",
        std::process::id()
    ));
    s.save(&path).unwrap();
    let mut r = Session::load(&path, data(), Limits::default()).unwrap();
    equal(&s, &r);
    assert_eq!(s.step().unwrap(), r.step().unwrap());
    s.save(&path).unwrap();
    assert_eq!(
        Session::load(&path, data(), Limits::default())
            .unwrap()
            .to_bytes()
            .unwrap(),
        s.to_bytes().unwrap()
    );
    assert!(
        Session::load(
            &path,
            data(),
            Limits {
                max_checkpoint_bytes: 8,
                ..Limits::default()
            }
        )
        .is_err()
    );
    std::fs::remove_file(path).unwrap();
}
// Recompute non-cryptographic checksum so adversarial structural cases reach
// the parser rather than simply being rejected as checksum mismatches.
fn resign(bytes: &mut [u8]) {
    let n = bytes.len() - 8;
    let mut h = 0xcbf29ce484222325_u64;
    for &b in &bytes[..n] {
        h = (h ^ u64::from(b)).wrapping_mul(0x100000001b3);
    }
    bytes[n..].copy_from_slice(&h.to_le_bytes());
}
#[test]
fn malformed_checkpoint_rejected_even_with_checksum() {
    let s = Session::new(
        model(),
        data(),
        cfg(CheckpointPolicy::Every(1)),
        11,
        Limits::default(),
    )
    .unwrap();
    let bytes = s.to_bytes().unwrap();
    for n in 0..bytes.len() {
        assert!(Session::from_bytes(&bytes[..n], data(), Limits::default()).is_err());
    }
    let mut bad = bytes.clone();
    bad[16] ^= 1;
    assert!(Session::from_bytes(&bad, data(), Limits::default()).is_err());
    // v1 with AdamW + clipping: header(48), config(96), counters(32), order(56), layer count(8).
    // Offsets: version 8, dataset digest 16, batch 48, shuffle 64,
    // optimizer tag 80, clip tag 128, epoch 144, cursor 160, order 176, count 232, first layer width 240.
    for (offset, val) in [
        (8, 99),
        (16, 0),
        (48, 0),
        (64, 2),
        (80, 99),
        (128, 3),
        (144, 1),
        (160, 1),
        (176, 99),
        (232, u64::MAX),
        (240, u64::MAX),
        (256, 99),
        (264, f64::NAN.to_bits()),
        (336, 1),
        (392, (-1_f64).to_bits()),
    ] {
        let mut bad = bytes.clone();
        bad[offset..offset + 8].copy_from_slice(&val.to_le_bytes());
        resign(&mut bad);
        assert!(
            Session::from_bytes(&bad, data(), Limits::default()).is_err(),
            "offset {offset}"
        );
    }
    let mut trailing = bytes[..bytes.len() - 8].to_vec();
    trailing.push(0);
    trailing.extend([0; 8]);
    resign(&mut trailing);
    assert!(Session::from_bytes(&trailing, data(), Limits::default()).is_err());
    assert!(
        Session::from_bytes(
            &bytes,
            data(),
            Limits {
                max_checkpoint_bytes: bytes.len() - 1,
                ..Limits::default()
            }
        )
        .is_err()
    );
    let wrong = Dataset::new(
        Tensor::ones(&[7, 2], DType::F64).unwrap(),
        Tensor::ones(&[7, 1], DType::F64).unwrap(),
        Limits::default(),
    )
    .unwrap();
    assert!(Session::from_bytes(&bytes, wrong, Limits::default()).is_err());
}
#[test]
fn failed_step_transactional_and_limits() {
    let model = Sequential::new(vec![
        DenseLayer::new(
            tensor(vec![1e150], &[1, 1]),
            tensor(vec![0.], &[1]),
            Activation::Identity,
        )
        .unwrap(),
    ])
    .unwrap();
    let d = Dataset::new(
        tensor(vec![1e150], &[1, 1]),
        tensor(vec![0.], &[1, 1]),
        Limits::default(),
    )
    .unwrap();
    let mut c = cfg(CheckpointPolicy::Every(1));
    c.batch_size = 1;
    c.micro_batch_size = 1;
    let mut s = Session::new(model, d, c, 0, Limits::default()).unwrap();
    let before = s.to_bytes().unwrap();
    assert!(matches!(s.step(), Err(Error::NonFinite(_))));
    assert_eq!(s.to_bytes().unwrap(), before);
    let limits = Limits {
        max_steps: 0,
        ..Limits::default()
    };
    let mut s = Session::new(
        self::model(),
        data(),
        cfg(CheckpointPolicy::Every(1)),
        1,
        limits,
    )
    .unwrap();
    let before = s.to_bytes().unwrap();
    assert!(matches!(s.step(), Err(Error::Limit(_))));
    assert_eq!(before, s.to_bytes().unwrap());
    assert!(
        Session::new(
            self::model(),
            data(),
            cfg(CheckpointPolicy::Every(1)),
            1,
            Limits {
                max_step_macs: 1,
                ..Limits::default()
            }
        )
        .is_err()
    );
    let mut bad = cfg(CheckpointPolicy::Every(1));
    bad.micro_batch_size = 0;
    assert!(Session::new(self::model(), data(), bad, 1, Limits::default()).is_err());
}
