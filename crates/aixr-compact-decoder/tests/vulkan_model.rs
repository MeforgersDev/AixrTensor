#![cfg(feature = "vulkan-model")]
#[path = "../../aixr-model-loader/tests/support/llama.rs"]
mod support;
use aixr_compact_decoder::vulkan_model::{Error, Limits as DeviceLimits, VulkanModel};
use aixr_compact_decoder::{load_gemma, load_llama, load_qwen2, load_qwen3, Limits};
use aixr_vulkan::{
    enumerate_devices, AdapterKind, AdapterPolicy, AdapterSelector, MemoryBudget, VulkanBackend,
};
use support::*;
fn backend() -> VulkanBackend {
    let index = std::env::var("AIXR_VULKAN_TEST_DEVICE").map_or(0, |v| v.parse().unwrap());
    let devices = enumerate_devices().unwrap();
    let device = &devices[index];
    let policy = if std::env::var_os("AIXR_REQUIRE_PHYSICAL_GPU").is_some() {
        AdapterPolicy::PhysicalGpuOnly
    } else {
        AdapterPolicy::AnyVulkan
    };
    let gpu = VulkanBackend::new_expected_uuid(index, device.uuid, policy).unwrap();
    if std::env::var_os("AIXR_TEST_REQUIRE_SOFTWARE").is_some() {
        assert_eq!(gpu.info().kind, AdapterKind::SoftwareCpu);
    }
    eprintln!(
        "Vulkan model adapter={} kind={:?} uuid={:02x?}",
        gpu.info().name,
        gpu.info().kind,
        gpu.info().uuid
    );
    gpu
}
fn near(a: &[Vec<f32>], expected: &[Vec<f64>], max: &mut f64) -> usize {
    assert_eq!(a.len(), expected.len());
    let mut count = 0;
    for (row, reference) in a.iter().zip(expected) {
        assert_eq!(row.len(), reference.len());
        for (&v, &r) in row.iter().zip(reference) {
            let e = (f64::from(v) - r).abs();
            assert!(
                v.is_finite() && e <= 3e-6 + 3e-6 * r.abs(),
                "{v} != {r}, abs={e}"
            );
            *max = max.max(e);
            count += 1;
        }
    }
    count
}
#[test]
#[ignore = "requires actual Vulkan compute device"]
fn strict_gpu_llama_qwen_and_gemma_full_step_resident_compact_and_independent_oracle() {
    let gpu = backend();
    let mut max = 0f64;
    let mut values = 0;
    let mut fixtures = Vec::new();
    for (tied, mixed, heads) in [(true, false, 1), (false, true, 2)] {
        let mut f = fixture(tied, heads);
        if mixed {
            f.mixed_precision();
        }
        fixtures.push(("llama", f, mixed));
    }
    for (arch, hd, kv, tied) in [
        ("qwen2", 4, 1, false),
        ("qwen3", 6, 1, false),
        ("gemma", 4, 2, true),
    ] {
        let mut f = if arch == "qwen2" {
            qwen2_fixture(tied, kv, true)
        } else {
            new_family_fixture(arch, tied, kv, hd, false)
        };
        f.mixed_precision();
        fixtures.push((arch, f, true));
    }
    for (arch, f, mixed) in fixtures {
        let bytes = f.encode();
        let native = match arch {
            "llama" => load_llama(&bytes, &Limits::default()),
            "qwen2" => load_qwen2(&bytes, &Limits::default()),
            "qwen3" => load_qwen3(&bytes, &Limits::default()),
            "gemma" => load_gemma(&bytes, &Limits::default()),
            _ => unreachable!(),
        }
        .unwrap();
        let cpu = native.session().unwrap().append(&TOKENS).unwrap();
        let actual = VulkanModel::upload(&native, gpu.clone(), DeviceLimits::default()).unwrap();
        assert_eq!(actual.identity(), native.identity());
        assert_eq!(
            actual.report().tied_embedding_output,
            native.weight_report().tied_output
        );
        assert_eq!(
            actual.report().actual_tensor_upload_bytes,
            actual.report().resident_logical_bytes as u64
        );
        if mixed {
            assert!(actual.report().compact_matrix_bytes > 0);
            assert!(
                actual.report().dense_matrix_bytes + actual.report().compact_matrix_word_bytes
                    < actual.report().dense_matrix_equivalent_bytes
            );
        } else {
            assert_eq!(actual.report().compact_matrix_bytes, 0);
        }
        let mut session = actual.session().unwrap();
        let start = gpu.stats();
        let resident = session.append_device(&TOKENS).unwrap();
        let stats = session.report();
        let end = gpu.stats();
        assert!(stats.native_dispatches > 0 && stats.native_submissions > 0);
        assert_eq!(stats.explicit_logit_readback_bytes, 0);
        assert_eq!(
            end.download_bytes - start.download_bytes,
            stats.explicit_validation_bytes + stats.backend_validation_bytes
        );
        let expected_input = if mixed { TOKENS.len() * V * 4 } else { 0 };
        assert_eq!(stats.input_upload_bytes, expected_input as u64);
        assert_eq!(
            stats.cache_payload_bytes,
            2 * L * TOKENS.len() * native.kv_width().unwrap() * 4
        );
        assert_eq!(
            stats.logical_prefix_copy_bytes,
            2 * L * (TOKENS.len() * (TOKENS.len() - 1) / 2) * native.kv_width().unwrap() * 4
        );
        let got = resident
            .iter()
            .map(|r| gpu.download(r).unwrap())
            .collect::<Vec<_>>();
        values += near(&got, &f.oracle(&TOKENS, true), &mut max);
        let cpu64 = cpu
            .iter()
            .map(|r| r.iter().map(|&x| f64::from(x)).collect())
            .collect::<Vec<Vec<f64>>>();
        values += near(&got, &cpu64, &mut max);
        let mut step = actual.session().unwrap();
        let first = step.append(&TOKENS[..2]).unwrap();
        assert_eq!(first, got[..2]);
        let mut fork = step.fork();
        assert_eq!(step.append(&TOKENS[2..]).unwrap(), got[2..]);
        assert_eq!(fork.append(&TOKENS[2..4]).unwrap(), got[2..4]);
        fork.rewind(2).unwrap();
        assert_eq!(fork.append(&TOKENS[2..]).unwrap(), got[2..]);
        assert_eq!(step.position(), TOKENS.len());
        assert!(matches!(step.append(&[0, V]), Err(Error::InvalidToken(_))));
        assert_eq!(step.position(), TOKENS.len());
        step.reset();
        assert_eq!(step.position(), 0);
        assert_eq!(step.cache_payload_bytes().unwrap(), 0);
        assert_eq!(step.decode(TOKENS[0]).unwrap(), got[0]);
        eprintln!("{arch} mixed={mixed} logits={} resident={} cache={} dispatch={} validation={} input_upload={} prefix_copy={}", got.len()*V,actual.report().resident_logical_bytes, stats.cache_payload_bytes,stats.native_dispatches,stats.explicit_validation_bytes+stats.backend_validation_bytes,stats.input_upload_bytes,stats.logical_prefix_copy_bytes);
    }
    assert_eq!(gpu.memory_usage().device.live_bytes, 0);
    eprintln!("native Vulkan decoder independent F64 and CPU comparisons: {values}, maximum abs {max:.12e}");
}
#[test]
#[ignore = "requires actual Vulkan compute device"]
fn native_model_admission_rejects_before_upload_and_failed_budget_is_atomic() {
    let gpu = backend();
    let bytes = fixture(true, K).encode();
    let native = load_llama(&bytes, &Limits::default()).unwrap();
    let before = gpu.stats();
    for limits in [
        DeviceLimits {
            max_resident_bytes: 1,
            ..Default::default()
        },
        DeviceLimits {
            max_cache_bytes: 1,
            ..Default::default()
        },
        DeviceLimits {
            max_dot_terms: 0,
            ..Default::default()
        },
    ] {
        assert!(VulkanModel::upload(&native, gpu.clone(), limits).is_err());
        assert_eq!(gpu.stats(), before);
    }
    let m = VulkanModel::upload(
        &native,
        gpu.clone(),
        DeviceLimits {
            max_append_tokens: 2,
            ..Default::default()
        },
    )
    .unwrap();
    let mut s = m.session().unwrap();
    let before = gpu.stats();
    assert!(s.append(&TOKENS[..3]).is_err());
    assert_eq!(gpu.stats(), before);
    assert_eq!(s.position(), 0);
    let result = s.decode(1).unwrap();
    let adapter = enumerate_devices()
        .unwrap()
        .into_iter()
        .find(|x| x.uuid == gpu.info().uuid)
        .unwrap();
    let budget = MemoryBudget {
        max_device_bytes: m.report().actual_device_live_delta_bytes + 256,
        max_staging_bytes: 1 << 20,
        max_total_bytes: 1 << 22,
        max_allocations: 10000,
    };
    let constrained = VulkanBackend::open_with_memory_budget(
        AdapterSelector::Uuid(adapter.uuid),
        AdapterPolicy::AnyVulkan,
        budget,
    )
    .unwrap();
    let tight = VulkanModel::upload(&native, constrained.clone(), DeviceLimits::default()).unwrap();
    let mut tight_session = tight.session().unwrap();
    assert!(tight_session.append(&[1, 3]).is_err());
    assert_eq!(tight_session.position(), 0);
    assert_eq!(tight_session.cache_payload_bytes().unwrap(), 0);
    assert_eq!(
        constrained.memory_usage().device.live_bytes,
        tight.report().actual_device_live_delta_bytes
    );
    let mut f = new_family_fixture("gemma", true, 1, 4, false);
    f.mixed_precision();
    let bytes = f.encode();
    let g = load_gemma(&bytes, &Limits::default())
        .unwrap()
        .with_gemma_fp16_gelu()
        .unwrap();
    let before = gpu.stats();
    assert!(matches!(
        VulkanModel::upload(&g, gpu.clone(), DeviceLimits::default()),
        Err(Error::Unsupported(_))
    ));
    assert_eq!(gpu.stats(), before);
    let mut restored = s.fork();
    restored.rewind(0).unwrap();
    assert_eq!(result, restored.decode(1).unwrap());
}

#[cfg(feature = "vulkan-adapter-training")]
#[test]
#[ignore = "needs actual Vulkan ICD for decoder features and AdamW"]
fn actual_decoder_frozen_hidden_head_lora_training_load_and_merge() {
    use aixr_compact_decoder::vulkan_adapter::OutputAdapter;
    use aixr_compact_decoder::vulkan_model::AdapterPolicy;
    use aixr_training_runtime::vulkan_training::{AdamW, LoraAdapter, LoraPlan, Trainer};
    use aixr_vulkan::AxisShape;
    use std::collections::BTreeMap;
    let gpu = backend();
    let bytes = fixture(true, K).encode();
    let native = load_llama(&bytes, &Limits::default()).unwrap();
    let mut model = VulkanModel::upload(&native, gpu.clone(), DeviceLimits::default()).unwrap();
    let base_id = model.identity();
    let tokens = &TOKENS[..3];
    let features = model
        .session()
        .unwrap()
        .append_features_device(tokens)
        .unwrap();
    let base_logits = features
        .iter()
        .map(|p| gpu.download(&p.logits).unwrap())
        .collect::<Vec<_>>();
    let mut input = features[0].features.clone();
    for (i, v) in features.iter().enumerate().skip(1) {
        input = gpu
            .concat_axis_buffers(
                &input,
                &v.features,
                AxisShape {
                    outer: 1,
                    axis: i,
                    inner: D,
                },
                1,
            )
            .unwrap();
    }
    let base_weight = gpu
        .download(&model.frozen_dense_output_device().unwrap())
        .unwrap();
    let targets = base_logits
        .iter()
        .flatten()
        .enumerate()
        .map(|(i, &v)| v + ((i * 17 % 11) as f32 - 5.) * 0.025)
        .collect::<Vec<_>>();
    let target = gpu.upload(&targets).unwrap();
    let rank = 2;
    let plan = LoraPlan::compile(
        tokens.len(),
        D,
        V,
        vec![LoraAdapter {
            name: "head".into(),
            rank,
            alpha: 2.,
            trainable: true,
        }],
        Default::default(),
    )
    .unwrap();
    let initial = BTreeMap::from([
        ("base.weight".into(), base_weight.clone()),
        (
            "head.a".into(),
            (0..D * rank)
                .map(|i| ((i * 7 % 13) as f32 - 6.) * 0.02)
                .collect(),
        ),
        ("head.b".into(), vec![0.; rank * V]),
    ]);
    let mut trainer = Trainer::new(
        gpu.clone(),
        plan.plan.clone(),
        &initial,
        AdamW {
            learning_rate: 0.04,
            ..Default::default()
        },
    )
    .unwrap();
    let before = trainer
        .evaluate_device(&[input.clone(), target.clone()], plan.prediction)
        .unwrap();
    let before = gpu.download(&before).unwrap();
    let mut losses = Vec::new();
    for _ in 0..12 {
        losses.push(
            trainer
                .step_device(&[input.clone(), target.clone()])
                .unwrap()
                .loss,
        );
    }
    assert!(losses[11] < losses[0]);
    assert_eq!(trainer.parameter("base.weight").unwrap(), base_weight);
    let trained = trainer
        .evaluate_device(&[input, target], plan.prediction)
        .unwrap();
    let trained = gpu.download(&trained).unwrap();
    assert!(trained
        .iter()
        .zip(before)
        .any(|(a, b)| (a - b).abs() > 1e-4));
    let a = trainer.parameter("head.a").unwrap();
    let b = trainer.parameter("head.b").unwrap();
    let adapter = OutputAdapter::new(base_id, D, V, rank, 2., a, b).unwrap();
    let wire = adapter.encode(1 << 20).unwrap();
    let decoded = OutputAdapter::decode(&wire, 1 << 20, 1 << 16).unwrap();
    assert_eq!(adapter, decoded);
    // Bounded malformed wire and checksum, wrong owning model identity.
    for len in 0..wire.len() {
        assert!(OutputAdapter::decode(&wire[..len], 1 << 20, 1 << 16).is_err());
    }
    let mut corrupt = wire.clone();
    corrupt[75] ^= 1;
    assert!(OutputAdapter::decode(&corrupt, 1 << 20, 1 << 16).is_err());
    let wrong = OutputAdapter::new(
        [7; 32],
        D,
        V,
        rank,
        2.,
        decoded.a().to_vec(),
        decoded.b().to_vec(),
    )
    .unwrap();
    let before = gpu.stats();
    assert!(model.attach_output_adapter(&wrong).is_err());
    assert_eq!(gpu.stats(), before);
    model.attach_output_adapter(&decoded).unwrap();
    assert_ne!(model.identity(), base_id);
    let unmerged_id = model.identity();
    assert_eq!(model.adapter_report().policy, AdapterPolicy::OutputUnmerged);
    let unmerged = model
        .session()
        .unwrap()
        .append_features_device(tokens)
        .unwrap();
    for (old, new) in features.iter().zip(&unmerged) {
        assert_eq!(
            gpu.download(&old.features).unwrap(),
            gpu.download(&new.features).unwrap()
        );
    }
    let unmerged_values = unmerged
        .iter()
        .flat_map(|v| gpu.download(&v.logits).unwrap())
        .collect::<Vec<_>>();
    let mut max = 0f32;
    for (&a, &b) in unmerged_values.iter().zip(&trained) {
        max = max.max((a - b).abs());
        assert!((a - b).abs() < 3e-6);
    }
    model.merge_output_adapter().unwrap();
    assert_ne!(model.identity(), unmerged_id);
    assert_eq!(
        model.adapter_report().policy,
        AdapterPolicy::OutputMergedDense
    );
    let merged = model
        .session()
        .unwrap()
        .append_features_device(tokens)
        .unwrap();
    for (old, new) in features.iter().zip(&merged) {
        assert_eq!(
            gpu.download(&old.features).unwrap(),
            gpu.download(&new.features).unwrap()
        );
    }
    let merged_values = merged
        .iter()
        .flat_map(|v| gpu.download(&v.logits).unwrap())
        .collect::<Vec<_>>();
    for (&a, &b) in merged_values.iter().zip(&trained) {
        max = max.max((a - b).abs());
        assert!((a - b).abs() < 4e-6);
    }
    assert_eq!(
        gpu.download(&model.frozen_dense_output_device().unwrap())
            .unwrap(),
        base_weight
    );
    model.detach_output_adapter();
    assert_eq!(model.identity(), base_id);
    assert_eq!(
        model.session().unwrap().append(tokens).unwrap(),
        base_logits
    );
    // Public native head-training entry: exact base-bound initialized
    // registry, resident features, export, and transactional replay.
    let mut public = aixr_compact_decoder::vulkan_adapter::HeadTrainer::new(
        &model,
        decoded.clone(),
        tokens.len(),
        AdamW::default(),
        Default::default(),
    )
    .unwrap();
    let mut x = features[0].features.clone();
    for (i, v) in features.iter().enumerate().skip(1) {
        x = gpu
            .concat_axis_buffers(
                &x,
                &v.features,
                AxisShape {
                    outer: 1,
                    axis: i,
                    inner: D,
                },
                1,
            )
            .unwrap();
    }
    let y = gpu.upload(&targets).unwrap();
    let next = public.step_device(&x, &y).unwrap();
    assert_eq!(next.step, 1);
    let checkpoint = public.checkpoint().unwrap();
    let mut replay = aixr_compact_decoder::vulkan_adapter::HeadTrainer::new(
        &model,
        decoded,
        tokens.len(),
        AdamW::default(),
        Default::default(),
    )
    .unwrap();
    replay.restore_checkpoint(&checkpoint).unwrap();
    assert_eq!(replay.step_count(), 1);
    assert_eq!(replay.checkpoint().unwrap(), checkpoint);
    assert_eq!(
        public.export_adapter().unwrap(),
        replay.export_adapter().unwrap()
    );
    assert_eq!(
        gpu.download(&public.prediction_device(&x, &y).unwrap())
            .unwrap(),
        gpu.download(&replay.prediction_device(&x, &y).unwrap())
            .unwrap()
    );
    eprintln!("actual decoder-token native frozen head training 12 updates: loss {:.9e}→{:.9e}, {} merge/unmerged logits, max abs {:.9e}, adapter wire {} B",losses[0],losses[11],trained.len()*2,max,wire.len());
}
