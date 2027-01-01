use aixr_collective::{
    PackedAlgorithm, PackedGradient, PackedOptimizer, PackedOptimizerLimits, PackedParameter,
    PackedStep, PackedStepOptions,
};
fn groups() -> Vec<PackedAlgorithm> {
    vec![
        PackedAlgorithm::AdamW {
            learning_rate: 0.02,
            beta1: 0.84,
            beta2: 0.97,
            epsilon: 1e-8,
            weight_decay: 0.04,
        },
        PackedAlgorithm::Sgd {
            learning_rate: 0.015,
            momentum: 0.9,
            nesterov: true,
            weight_decay: 0.02,
        },
        PackedAlgorithm::Sgd {
            learning_rate: 0.01,
            momentum: 0.,
            nesterov: false,
            weight_decay: 0.,
        },
        PackedAlgorithm::AdamW {
            learning_rate: 0.003,
            beta1: 0.92,
            beta2: 0.99,
            epsilon: 1e-6,
            weight_decay: 0.,
        },
    ]
}
fn close(a: f64, b: f64) {
    assert!((a - b).abs() < 2e-12 * (1. + a.abs()), "{a} != {b}");
}
#[derive(Clone, Debug, PartialEq)]
struct Reference {
    p: Vec<f64>,
    m: Vec<f64>,
    v: Vec<f64>,
    step: u64,
}
#[test]
fn independent_irregular_groups_all_steps() {
    let groups = groups();
    let parameters: Vec<_> = (0..137)
        .map(|i| {
            let shape = match i % 7 {
                0 => vec![],
                1 => vec![0, 2],
                2 => vec![1],
                3 => vec![2, 5],
                4 => vec![3, 7],
                5 => vec![13],
                _ => vec![5, 5, 3],
            };
            let n = shape.iter().product::<usize>();
            PackedParameter {
                id: 2000 + i as u64 * 31,
                group: i % 4,
                shape,
                values: (0..n)
                    .map(|j| ((i * 17 + j * 7) as f64 * 0.09).cos())
                    .collect(),
            }
        })
        .collect();
    let total = parameters.iter().map(|p| p.values.len()).sum::<usize>();
    let mut refs: Vec<_> = parameters
        .iter()
        .map(|p| Reference {
            p: p.values.clone(),
            m: vec![0.; p.values.len()],
            v: vec![0.; p.values.len()],
            step: 0,
        })
        .collect();
    let mut opt = PackedOptimizer::new(
        parameters.clone(),
        groups.clone(),
        PackedOptimizerLimits {
            tile_elements: 11,
            ..Default::default()
        },
    )
    .unwrap();
    let plan = opt.memory();
    assert_eq!(plan.logical_elements, total);
    assert_eq!(plan.total_numeric_capacity_bytes, total * 56);
    let mut comparisons = 0;
    let mut tiles = 0;
    for t in 0..15 {
        let loss_scale = if t % 2 == 0 { 64. } else { 1. };
        let max_norm = if t % 3 == 0 { Some(3.25) } else { None };
        let gs: Vec<_> = parameters
            .iter()
            .enumerate()
            .filter(|(i, _)| (i + t) % 5 != 0)
            .map(|(i, p)| {
                (
                    i,
                    (0..p.values.len())
                        .map(|j| ((i * 13 + j * 3 + t * 5) as f64 * 0.11).sin() * loss_scale)
                        .collect::<Vec<_>>(),
                )
            })
            .collect();
        let mut input: Vec<_> = gs
            .iter()
            .map(|(i, g)| PackedGradient {
                id: parameters[*i].id,
                values: g,
            })
            .collect();
        input.reverse();
        let norm = gs
            .iter()
            .flat_map(|(_, v)| v)
            .map(|x| (x / loss_scale).powi(2))
            .sum::<f64>()
            .sqrt();
        let factor = max_norm.map_or(1.0f64, |mx: f64| (mx / norm).min(1.));
        let result = opt
            .step(
                &input,
                PackedStepOptions {
                    loss_scale,
                    max_norm,
                },
            )
            .unwrap();
        let PackedStep::Applied {
            active_tensors,
            active_elements,
            tiles: count,
            unclipped_norm,
            clip_factor,
        } = result
        else {
            panic!()
        };
        assert_eq!(active_tensors, gs.len());
        assert_eq!(
            active_elements,
            gs.iter().map(|(_, g)| g.len()).sum::<usize>()
        );
        assert_eq!(
            count,
            gs.iter().map(|(_, g)| g.len().div_ceil(11)).sum::<usize>()
        );
        tiles += count;
        close(norm, unclipped_norm);
        close(factor, clip_factor);
        for (i, g) in &gs {
            let r = &mut refs[*i];
            r.step += 1;
            for (j, raw) in g.iter().enumerate() {
                let x = raw / loss_scale * factor;
                match groups[parameters[*i].group] {
                    PackedAlgorithm::AdamW {
                        learning_rate,
                        beta1,
                        beta2,
                        epsilon,
                        weight_decay,
                    } => {
                        r.m[j] = beta1 * r.m[j] + (1. - beta1) * x;
                        r.v[j] = beta2 * r.v[j] + (1. - beta2) * x * x;
                        let corrected = r.m[j] / (1. - beta1.powf(r.step as f64));
                        let v = r.v[j] / (1. - beta2.powf(r.step as f64));
                        r.p[j] -= learning_rate * weight_decay * r.p[j]
                            + learning_rate * corrected / (v.sqrt() + epsilon);
                    }
                    PackedAlgorithm::Sgd {
                        learning_rate,
                        momentum,
                        nesterov,
                        weight_decay,
                    } => {
                        let x = x + weight_decay * r.p[j];
                        r.m[j] = momentum * r.m[j] + x;
                        r.p[j] -= learning_rate
                            * if nesterov {
                                x + momentum * r.m[j]
                            } else {
                                r.m[j]
                            };
                    }
                }
            }
        }
        for (i, r) in refs.iter().enumerate() {
            let id = parameters[i].id;
            assert_eq!(opt.tensors()[i].step, r.step);
            let (m, v) = opt.moments(id).unwrap();
            for j in 0..r.p.len() {
                close(opt.parameters(id).unwrap()[j], r.p[j]);
                close(m[j], r.m[j]);
                close(v[j], r.v[j]);
                comparisons += 3;
            }
        }
        assert_eq!(opt.memory(), plan);
    }
    println!("137 tensors, {total} scalars, 15 updates, {comparisons} independent parameter/moment comparisons, {tiles} active tiles, {} preallocated numeric bytes",plan.total_numeric_capacity_bytes);
}
fn snapshot(o: &PackedOptimizer) -> Vec<Reference> {
    o.tensors()
        .iter()
        .map(|t| {
            let (m, v) = o.moments(t.id).unwrap();
            Reference {
                p: o.parameters(t.id).unwrap().to_vec(),
                m: m.to_vec(),
                v: v.to_vec(),
                step: t.step,
            }
        })
        .collect()
}
#[test]
fn atomic_overflow_stale_scratch_and_limits() {
    let params = vec![
        PackedParameter {
            id: 5,
            shape: vec![2],
            group: 1,
            values: vec![0.2, 0.4],
        },
        PackedParameter {
            id: 7,
            shape: vec![1],
            group: 0,
            values: vec![0.1],
        },
    ];
    assert!(PackedOptimizer::new(
        params.clone(),
        groups(),
        PackedOptimizerLimits {
            max_arena_bytes: 3 * 56 - 1,
            ..Default::default()
        }
    )
    .is_err());
    let mut o = PackedOptimizer::new(params, groups(), PackedOptimizerLimits::default()).unwrap();
    let original = snapshot(&o);
    let bad = PackedGradient {
        id: 7,
        values: &[f64::NAN],
    };
    let good = PackedGradient {
        id: 5,
        values: &[1., 2.],
    };
    assert_eq!(
        o.step(&[good, bad], PackedStepOptions::default()).unwrap(),
        PackedStep::SkippedOverflow
    );
    assert_eq!(snapshot(&o), original);
    let finite_but_overflow = PackedGradient {
        id: 7,
        values: &[1e300],
    };
    assert_eq!(
        o.step(&[good, finite_but_overflow], PackedStepOptions::default())
            .unwrap(),
        PackedStep::SkippedOverflow
    );
    assert_eq!(snapshot(&o), original);
    assert!(o.step(&[good, good], PackedStepOptions::default()).is_err());
    assert!(o
        .step(
            &[PackedGradient {
                id: 7,
                values: &[1., 2.]
            }],
            PackedStepOptions::default()
        )
        .is_err());
    assert!(o
        .step(
            &[PackedGradient {
                id: 8,
                values: &[1.]
            }],
            PackedStepOptions::default()
        )
        .is_err());
    assert_eq!(snapshot(&o), original);
    assert_eq!(
        o.step(&[], PackedStepOptions::default()).unwrap(),
        PackedStep::Empty
    );
    assert!(matches!(
        o.step(
            &[good, finite_but_overflow],
            PackedStepOptions {
                loss_scale: 1.,
                max_norm: Some(1.)
            }
        )
        .unwrap(),
        PackedStep::Applied { .. }
    ));
    assert_eq!(o.tensors()[0].step, 1);
    assert_eq!(o.tensors()[1].step, 1);
    let old = snapshot(&o);
    o.step(
        &[PackedGradient {
            id: 7,
            values: &[0.],
        }],
        PackedStepOptions::default(),
    )
    .unwrap();
    assert_eq!(snapshot(&o)[0], old[0]);
    assert_eq!(o.tensors()[1].step, 2);
}
