use aixr_vulkan::*;
fn open() -> VulkanBackend {
    let devices = enumerate_devices().unwrap();
    let i = std::env::var("AIXR_VULKAN_TEST_DEVICE")
        .ok()
        .and_then(|x| x.parse().ok())
        .unwrap_or(0);
    if std::env::var_os("AIXR_TEST_REQUIRE_SOFTWARE").is_some() {
        assert_eq!(devices[i].kind, AdapterKind::SoftwareCpu);
    }
    VulkanBackend::new_expected_uuid(i, devices[i].uuid, AdapterPolicy::AnyVulkan).unwrap()
}
#[test]
#[ignore = "real native Vulkan"]
fn heterogeneous_resident_optimizer_atomic_oracle() {
    let b = open();
    let slots: Vec<_> = (0..257)
        .map(|i| PackedGpuSlot {
            elements: i * 13 % 37,
            algorithm: if i % 3 == 0 {
                PackedGpuAlgorithm::AdamW {
                    learning_rate: 0.012,
                    beta1: 0.8,
                    beta2: 0.91,
                    epsilon: 1e-5,
                    weight_decay: 0.02,
                }
            } else {
                PackedGpuAlgorithm::Sgd {
                    learning_rate: 0.003,
                    momentum: if i % 3 == 1 { 0.7 } else { 0. },
                    weight_decay: 0.01,
                    nesterov: i % 3 == 1,
                }
            },
        })
        .collect();
    let n = slots.iter().map(|s| s.elements).sum::<usize>();
    let p: Vec<_> = (0..n).map(|i| (i as f32 % 45. - 22.) / 19.).collect();
    let mut opt = b
        .create_packed_optimizer(&p, &slots, 24 * n as u64)
        .unwrap();
    let allocated = opt.allocation_bytes();
    let snapshot = b
        .copy_packed_optimizer_parameters(&opt, TransferBudget::UNLIMITED)
        .unwrap();
    let mut ref_state = vec![0f64; 3 * n];
    ref_state[..n]
        .iter_mut()
        .zip(&p)
        .for_each(|(x, p)| *x = *p as f64);
    let mut steps = vec![0u64; slots.len()];
    let mut compared = 0;
    let mut max = 0f64;
    for t in 0..19 {
        let active: Vec<_> = (0..slots.len()).map(|i| (t + i) % 5 != 0).collect();
        let g: Vec<_> = (0..n)
            .map(|i| ((i * 29 + t * 17) % 181) as f32 / 70. - 1.1)
            .collect();
        let mult = if t % 2 == 0 { 0.25f32 } else { 0.6f32 };
        let gradient = b.upload(&g).unwrap();
        let before = b.stats();
        let r = b
            .step_packed_optimizer(&mut opt, &gradient, &active, mult)
            .unwrap();
        let after = b.stats();
        assert_eq!(r.candidate_dispatches, 1);
        assert_eq!(after.dispatches - before.dispatches, 2);
        assert_eq!(after.tensor_upload_bytes - before.tensor_upload_bytes, 0);
        assert_eq!(after.download_bytes - before.download_bytes, 4);
        assert_eq!(
            after.validation_download_bytes - before.validation_download_bytes,
            4
        );
        assert_eq!(opt.logical_arena_bytes(), 24 * n as u64);
        assert_eq!(opt.allocation_bytes(), allocated);
        let mut offset = 0;
        for (k, s) in slots.iter().enumerate() {
            if active[k] && s.elements > 0 {
                steps[k] += 1;
                for i in offset..offset + s.elements {
                    let mut grad = g[i] as f64 * mult as f64;
                    let p = ref_state[i];
                    let m = ref_state[n + i];
                    let v = ref_state[2 * n + i];
                    match s.algorithm {
                        PackedGpuAlgorithm::AdamW {
                            learning_rate,
                            beta1,
                            beta2,
                            epsilon,
                            weight_decay,
                        } => {
                            let (lr, b1, b2, eps, wd) = (
                                learning_rate as f64,
                                beta1 as f64,
                                beta2 as f64,
                                epsilon as f64,
                                weight_decay as f64,
                            );
                            let mom = b1 * m + (1. - b1) * grad;
                            let variance = b2 * v + (1. - b2) * grad * grad;
                            let a = mom / (1. - b1.powf(steps[k] as f64));
                            let c = variance / (1. - b2.powf(steps[k] as f64));
                            ref_state[i] = p * (1. - lr * wd) - lr * a / (c.sqrt() + eps);
                            ref_state[n + i] = mom;
                            ref_state[2 * n + i] = variance;
                        }
                        PackedGpuAlgorithm::Sgd {
                            learning_rate,
                            momentum,
                            weight_decay,
                            nesterov,
                        } => {
                            grad += weight_decay as f64 * p;
                            let mu = momentum as f64;
                            if mu != 0. {
                                let next = mu * m + grad;
                                ref_state[n + i] = next;
                                grad = if nesterov { grad + mu * next } else { next };
                            }
                            ref_state[i] = p - learning_rate as f64 * grad;
                        }
                    }
                }
            }
            offset += s.elements;
        }
        assert_eq!(opt.steps(), &steps);
        for (a, e) in b
            .download_packed_optimizer(&opt)
            .unwrap()
            .iter()
            .zip(&ref_state)
        {
            let err = (*a as f64 - *e).abs();
            max = max.max(err);
            assert!(err <= 2e-5 + 2e-5 * e.abs(), "{a} {e} {err}");
            compared += 1;
        }
    }
    assert_eq!(b.download(&snapshot).unwrap(), p);
    let old = b.download_packed_optimizer(&opt).unwrap();
    let old_steps = opt.steps().to_vec();
    let mut grad = vec![1.; n];
    grad[n - 1] = f32::NAN;
    let active = vec![true; slots.len()];
    let invalid = b.upload(&grad).unwrap();
    assert!(matches!(
        b.step_packed_optimizer(&mut opt, &invalid, &active, 1.),
        Err(Error::NonFinite { .. })
    ));
    assert_eq!(b.download_packed_optimizer(&opt).unwrap(), old);
    assert_eq!(opt.steps(), old_steps);
    // All finite input but late Adam variance overflow: no publication.
    let mut huge = vec![1.; n];
    let mut offset = 0;
    for slot in &slots {
        if matches!(slot.algorithm, PackedGpuAlgorithm::AdamW { .. }) && slot.elements > 0 {
            huge[offset] = f32::MAX;
        }
        offset += slot.elements;
    }
    assert!(matches!(
        b.step_packed_optimizer(&mut opt, &b.upload(&huge).unwrap(), &active, 1.),
        Err(Error::NonFinite { .. })
    ));
    assert_eq!(b.download_packed_optimizer(&opt).unwrap(), old);
    assert_eq!(opt.steps(), old_steps);
    let inactive = vec![false; slots.len()];
    let before = b.stats();
    assert_eq!(
        b.step_packed_optimizer(&mut opt, &invalid, &inactive, 1.)
            .unwrap()
            .candidate_dispatches,
        0
    );
    assert_eq!(b.stats().dispatches, before.dispatches);
    assert!(b
        .create_packed_optimizer(&p, &slots, 24 * n as u64 - 1)
        .is_err());
    assert!(b
        .step_packed_optimizer(&mut opt, &invalid, &active, 0.)
        .is_err());
    let nothing = vec![PackedGpuSlot {
        elements: 0,
        algorithm: slots[0].algorithm,
    }];
    let mut empty = b.create_packed_optimizer(&[], &nothing, 8).unwrap();
    assert_eq!(
        b.step_packed_optimizer(&mut empty, &b.upload(&[]).unwrap(), &[true], 1.)
            .unwrap()
            .candidate_dispatches,
        0
    );
    println!("packed GPU: {} slots, {n} elements, {compared} independent F64 comparisons, max abs {max:e}; 19 candidate dispatches, 19 validation dispatches, 76 validation bytes",slots.len());
}

#[test]
#[ignore = "real native Vulkan"]
fn actual_packed_checkpoint_resume_and_corruption() {
    use sha2::{Digest, Sha256};
    let b = open();
    let slots = [
        PackedGpuSlot {
            elements: 7,
            algorithm: PackedGpuAlgorithm::AdamW {
                learning_rate: 0.012,
                beta1: 0.85,
                beta2: 0.98,
                epsilon: 1e-6,
                weight_decay: 0.01,
            },
        },
        PackedGpuSlot {
            elements: 0,
            algorithm: PackedGpuAlgorithm::Sgd {
                learning_rate: 0.03,
                momentum: 0.7,
                weight_decay: 0.,
                nesterov: true,
            },
        },
        PackedGpuSlot {
            elements: 11,
            algorithm: PackedGpuAlgorithm::Sgd {
                learning_rate: 0.03,
                momentum: 0.7,
                weight_decay: 0.02,
                nesterov: true,
            },
        },
        PackedGpuSlot {
            elements: 13,
            algorithm: PackedGpuAlgorithm::Sgd {
                learning_rate: 0.03,
                momentum: 0.,
                weight_decay: 0.,
                nesterov: false,
            },
        },
    ];
    let n = 31;
    let init: Vec<_> = (0..n).map(|i| i as f32 / 11. - 1.).collect();
    let mut opt = b.create_packed_optimizer(&init, &slots, 4096).unwrap();
    for t in 0..7 {
        let g = b
            .upload(
                &(0..n)
                    .map(|i| (i + t) as f32 / 33. - 0.7)
                    .collect::<Vec<_>>(),
            )
            .unwrap();
        b.step_packed_optimizer(&mut opt, &g, &[t % 2 == 0, true, true, t % 3 == 0], 0.25)
            .unwrap();
    }
    let wire = b.checkpoint_packed_optimizer(&opt, 4096).unwrap();
    let expected = 24 + 40 * slots.len() + 12 * n + 32;
    assert_eq!(wire.len(), expected);
    let before = b.stats();
    assert!(b
        .restore_packed_optimizer(&wire, &slots, wire.len() - 1, 4096)
        .is_err());
    assert!(b.restore_packed_optimizer(&wire, &slots, 4096, 1).is_err());
    assert!(b.checkpoint_packed_optimizer(&opt, 1).is_err());
    let mut wrong = slots;
    wrong[0].elements += 1;
    assert!(b
        .restore_packed_optimizer(&wire, &wrong, 4096, 4096)
        .is_err());
    for index in [0, 11, 20, 24, 48, 62, 65, wire.len() - 33, wire.len() - 1] {
        let mut bad = wire.clone();
        bad[index] ^= 1;
        assert!(b
            .restore_packed_optimizer(&bad, &slots, 4096, 4096)
            .is_err());
    }
    // Rehash deliberately forged metadata and invalid numerical moments.
    let rehash = |w: &mut Vec<u8>| {
        let n = w.len() - 32;
        let h = Sha256::digest(&w[..n]);
        w[n..].copy_from_slice(&h);
    };
    let mut invalid = wire.clone();
    invalid[24 + 40 + 32..24 + 40 + 40].copy_from_slice(&1u64.to_le_bytes());
    rehash(&mut invalid);
    assert!(b
        .restore_packed_optimizer(&invalid, &slots, 4096, 4096)
        .is_err());
    let mut invalid = wire.clone();
    let p = 24 + 40 * slots.len() + 8 * n;
    invalid[p..p + 4].copy_from_slice(&(-1f32).to_le_bytes());
    rehash(&mut invalid);
    assert!(b
        .restore_packed_optimizer(&invalid, &slots, 4096, 4096)
        .is_err());
    assert_eq!(b.stats().tensor_upload_bytes, before.tensor_upload_bytes);
    assert_eq!(b.stats().download_bytes, before.download_bytes);
    let mut restored = b
        .restore_packed_optimizer(&wire, &slots, 4096, 4096)
        .unwrap();
    assert_eq!(
        b.checkpoint_packed_optimizer(&restored, 4096).unwrap(),
        wire
    );
    let mut exact = 0;
    for t in 7..21 {
        let g = b
            .upload(
                &(0..n)
                    .map(|i| (i * 11 + t * 17) as f32 / 133. - 0.7)
                    .collect::<Vec<_>>(),
            )
            .unwrap();
        for s in [&mut opt, &mut restored] {
            b.step_packed_optimizer(s, &g, &[t % 2 == 0, true, true, t % 3 == 0], 0.25)
                .unwrap();
        }
        assert_eq!(
            b.checkpoint_packed_optimizer(&restored, 4096).unwrap(),
            b.checkpoint_packed_optimizer(&opt, 4096).unwrap()
        );
        exact += 3 * n;
    }
    println!("packed optimizer checkpoint: {expected} bytes; {exact} bit-exact continuation scalars plus step metadata, tamper+caps rejected before device transfer");
}
