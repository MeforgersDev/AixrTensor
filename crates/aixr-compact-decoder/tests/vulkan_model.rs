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

#[test]
#[ignore = "requires actual Vulkan compute device"]
fn native_request_adapters_all_projections_import_lru_and_oracle() {
    use aixr_compact_decoder::vulkan_adapter::{ModelAdapter, ProjectionAdapter};
    use aixr_compact_decoder::vulkan_model::{AdapterBank, AdapterBankLimits};
    use std::collections::BTreeMap;
    let gpu = backend();
    let f = fixture(false, 1);
    let bytes = f.encode();
    let cpu = load_llama(&bytes, &Limits::default()).unwrap();
    let model = VulkanModel::upload(&cpu, gpu.clone(), DeviceLimits::default()).unwrap();
    let mut adapters = Vec::new();
    let mut refs = Vec::new();
    for variant in 0..3 {
        let mut merged = f.clone();
        let mut tensors = BTreeMap::new();
        let mut raw = BTreeMap::new();
        for (name, t) in &f.tensors {
            let Some(n) = name.strip_suffix(".weight") else {
                continue;
            };
            if t.shape.len() != 2 || !(n.starts_with("blk.") || n == "output") {
                continue;
            }
            let input = t.shape[0];
            let output = t.shape[1];
            let rank = variant + 1;
            let a = (0..input * rank)
                .map(|i| ((i * 3 + variant + 2) % 13) as f32 / 64. - 0.09375)
                .collect::<Vec<_>>();
            let b = (0..output * rank)
                .map(|i| ((i * 7 + variant + 1) % 11) as f32 / 64. - 0.078125)
                .collect::<Vec<_>>();
            for o in 0..output {
                for i in 0..input {
                    let delta = (0..rank)
                        .map(|r| f64::from(b[o * rank + r]) * f64::from(a[r * input + i]))
                        .sum::<f64>()
                        * (3. / rank as f64);
                    merged.tensors.get_mut(name).unwrap().values[o * input + i] += delta as f32;
                }
            }
            tensors.insert(
                format!("{name}.lora_a"),
                Tensor {
                    shape: vec![input, rank],
                    dtype: 0,
                    values: a.clone(),
                },
            );
            tensors.insert(
                format!("{name}.lora_b"),
                Tensor {
                    shape: vec![rank, output],
                    dtype: 0,
                    values: b.clone(),
                },
            );
            raw.insert(
                n.to_string(),
                ProjectionAdapter {
                    input,
                    output,
                    rank,
                    alpha: 3.,
                    a,
                    b,
                },
            );
        }
        let adapterfile = Fixture {
            meta: BTreeMap::from([
                ("general.type".into(), Meta::s("adapter")),
                ("general.architecture".into(), Meta::s("llama")),
                ("adapter.type".into(), Meta::s("lora")),
                ("adapter.lora.alpha".into(), Meta::F(3.)),
            ]),
            tensors,
            kv_heads: 1,
        }
        .encode();
        let mut comparison = merged.oracle(&TOKENS, true);
        if let Some(reference) = std::env::var_os("AIXR_LORA_REFERENCE") {
            let path = std::env::temp_dir()
                .join(format!("aixr-lora-ref-{}-{variant}", std::process::id()));
            std::fs::create_dir_all(&path).unwrap();
            let basepath = path.join("base.gguf");
            let adapterpath = path.join("adapter.gguf");
            std::fs::write(&basepath, &bytes).unwrap();
            std::fs::write(&adapterpath, &adapterfile).unwrap();
            let result = std::process::Command::new(reference)
                .arg(&basepath)
                .args(TOKENS.iter().map(usize::to_string))
                .env("AIXR_REFERENCE_LORA", &adapterpath)
                .output()
                .unwrap();
            std::fs::remove_dir_all(&path).unwrap();
            assert!(
                result.status.success(),
                "{}",
                String::from_utf8_lossy(&result.stderr)
            );
            let expected = merged.oracle(&TOKENS, true);
            let mut matched = 0;
            let mut max = 0.;
            for line in String::from_utf8(result.stdout).unwrap().lines() {
                let cols = line.split(',').collect::<Vec<_>>();
                let row = cols[1].parse::<usize>().unwrap();
                let values = cols[2..]
                    .iter()
                    .map(|x| x.parse::<f32>().unwrap())
                    .collect::<Vec<_>>();
                matched += near(
                    std::slice::from_ref(&values),
                    &expected[row..row + 1],
                    &mut max,
                );
                if cols[0] == "full" {
                    comparison[row] = values.iter().map(|&v| f64::from(v)).collect();
                }
            }
            assert_eq!(matched, 2 * TOKENS.len() * V);
            eprintln!("same actual llama.cpp adapter GGUF rank={}: {matched} full/step logits, independent F64 max={max}",variant+1);
        }
        let imported = ModelAdapter::from_gguf(
            &adapterfile,
            model.base_identity(),
            &Default::default(),
            1 << 20,
        )
        .unwrap();
        assert_eq!(
            imported.identity().unwrap(),
            ModelAdapter {
                base: model.base_identity(),
                projections: raw
            }
            .identity()
            .unwrap()
        );
        assert_eq!(imported.projections.len(), 15);
        if variant == 2 {
            let mut payload = Vec::new();
            let mut desc = Vec::new();
            for (name, p) in &imported.projections {
                let base = if name == "output" {
                    "base_model.model.lm_head".to_owned()
                } else {
                    let (n, part) = name.strip_prefix("blk.").unwrap().split_once('.').unwrap();
                    let suffix = match part {
                        "attn_q" => "self_attn.q_proj",
                        "attn_k" => "self_attn.k_proj",
                        "attn_v" => "self_attn.v_proj",
                        "attn_output" => "self_attn.o_proj",
                        "ffn_gate" => "mlp.gate_proj",
                        "ffn_up" => "mlp.up_proj",
                        "ffn_down" => "mlp.down_proj",
                        _ => unreachable!(),
                    };
                    format!("base_model.model.model.layers.{n}.{suffix}")
                };
                for (suffix, rows, cols, values) in [
                    ("lora_A", p.rank, p.input, &p.a),
                    ("lora_B", p.output, p.rank, &p.b),
                ] {
                    let start = payload.len();
                    for v in values {
                        payload.extend(v.to_le_bytes());
                    }
                    let end = payload.len();
                    desc.push(format!(r#""{base}.{suffix}.weight":{{"dtype":"F32","shape":[{rows},{cols}],"data_offsets":[{start},{end}]}}"#));
                }
            }
            let header = format!("{{{}}}", desc.join(","));
            let mut file = (header.len() as u64).to_le_bytes().to_vec();
            file.extend(header.as_bytes());
            file.extend(payload);
            let config = br#"{"peft_type":"LORA","r":3,"lora_alpha":3,"bias":"none"}"#;
            let from_peft = ModelAdapter::from_peft_config(
                &file,
                config,
                model.base_identity(),
                None,
                &Default::default(),
            )
            .unwrap();
            assert_eq!(from_peft.identity().unwrap(), imported.identity().unwrap());
            adapters.push(from_peft);
        } else {
            adapters.push(imported);
        }

        refs.push(comparison);
    }
    let mut bank = AdapterBank::new(AdapterBankLimits {
        max_entries: 2,
        max_bytes: 1 << 20,
    })
    .unwrap();
    let a = bank.acquire(&model, &adapters[0]).unwrap();
    let b = bank.acquire(&model, &adapters[1]).unwrap();
    let other = VulkanModel::upload(&cpu, backend(), DeviceLimits::default()).unwrap();
    assert!(other.session_with_adapter(a.clone()).is_err());
    drop(other);
    let mut one = model.session_with_adapter(a.clone()).unwrap();
    let mut two = model.session_with_adapter(b.clone()).unwrap();
    assert!(bank.acquire(&model, &adapters[2]).is_err());
    let before = bank.report();
    assert_eq!(
        bank.acquire(&model, &adapters[0]).unwrap().identity(),
        a.identity()
    );
    assert_eq!(bank.report().hits, before.hits + 1);
    let mut max = 0.;
    let mut count = 0;
    count += near(&one.append(&TOKENS[..3]).unwrap(), &refs[0][..3], &mut max);
    count += near(&two.append(&TOKENS[..3]).unwrap(), &refs[1][..3], &mut max);
    let mut same = model.session_with_adapter(a.clone()).unwrap();
    same.reuse_prefix_from(&one, 2).unwrap();
    assert!(same.reuse_prefix_from(&two, 2).is_err());
    count += near(&same.append(&TOKENS[2..]).unwrap(), &refs[0][2..], &mut max);
    drop(same);
    let mut batch = [one.fork(), two.fork()];
    let ragged = aixr_compact_decoder::vulkan_model::append_request_batch(
        &mut batch,
        &[&TOKENS[3..5], &TOKENS[3..]],
        5,
    )
    .unwrap();
    count += near(&ragged[0], &refs[0][3..5], &mut max);
    count += near(&ragged[1], &refs[1][3..], &mut max);
    let pos = batch[0].position();
    assert!(aixr_compact_decoder::vulkan_model::append_request_batch(
        &mut batch,
        &[&[1], &[usize::MAX]],
        2
    )
    .is_err());
    assert_eq!(batch[0].position(), pos);
    drop(batch);
    let mut fork = one.fork();
    count += near(&one.append(&TOKENS[3..]).unwrap(), &refs[0][3..], &mut max);
    count += near(&fork.append(&TOKENS[3..]).unwrap(), &refs[0][3..], &mut max);
    count += near(&two.append(&TOKENS[3..]).unwrap(), &refs[1][3..], &mut max);
    drop(one);
    drop(fork);
    drop(a);
    let c = bank.acquire(&model, &adapters[2]).unwrap();
    assert_eq!(bank.report().evictions, 1);
    count += near(
        &model
            .session_with_adapter(c)
            .unwrap()
            .append(&TOKENS)
            .unwrap(),
        &refs[2],
        &mut max,
    );
    assert_eq!(
        model.session().unwrap().append(&TOKENS).unwrap().len(),
        TOKENS.len()
    );
    let mut bad_shape = adapters[0].clone();
    let projection = bad_shape.projections.get_mut("blk.0.attn_q").unwrap();
    projection.input += 1;
    projection.a.push(0.);
    assert!(bank.acquire(&model, &bad_shape).is_err());
    let mut bad = adapters[0].clone();
    bad.base = [0; 32];
    assert!(bank.acquire(&model, &bad).is_err());
    eprintln!("native request adapters all 15 projections, {count} same-input logits (actual llama.cpp if reference enabled, otherwise independent F64) max={max}, cache={:?}",bank.report());
}

#[test]
fn peft_safetensors_pair_import_and_rotary_rows() {
    use aixr_compact_decoder::vulkan_adapter::ModelAdapter;
    let header = r#"{"base_model.model.model.layers.0.self_attn.q_proj.lora_A.weight":{"dtype":"F32","shape":[2,4],"data_offsets":[0,32]},"base_model.model.model.layers.0.self_attn.q_proj.lora_B.weight":{"dtype":"F32","shape":[4,2],"data_offsets":[32,64]}}"#;
    let mut data = (header.len() as u64).to_le_bytes().to_vec();
    data.extend(header.as_bytes());
    for i in 0..16 {
        data.extend((i as f32).to_le_bytes());
    }
    let a = ModelAdapter::from_peft(&data, [3; 32], 4., Some((1, 1)), &Default::default()).unwrap();
    let config = br#"{"peft_type":"LORA","r":2,"lora_alpha":4,"bias":"none","use_dora":false}"#;
    assert_eq!(
        ModelAdapter::from_peft_config(&data, config, [3; 32], Some((1, 1)), &Default::default())
            .unwrap()
            .identity()
            .unwrap(),
        a.identity().unwrap()
    );
    let invalid = br#"{"peft_type":"LORA","r":2,"lora_alpha":4,"use_dora":true}"#;
    assert!(
        ModelAdapter::from_peft_config(&data, invalid, [3; 32], None, &Default::default()).is_err()
    );
    let p = &a.projections["blk.0.attn_q"];
    assert_eq!(p.a, (0..8).map(|i| i as f32).collect::<Vec<_>>());
    assert_eq!(p.b, [8., 9., 12., 13., 10., 11., 14., 15.]);
    assert!(ModelAdapter::from_peft(
        &data[..data.len() - 1],
        [3; 32],
        4.,
        None,
        &Default::default()
    )
    .is_err());
}

#[test]
#[ignore = "requires actual Vulkan compute device"]
fn grouped_native_mixed_rank_ragged_requests_vs_isolated() {
    use aixr_compact_decoder::vulkan_adapter::{ModelAdapter, ProjectionAdapter};
    use aixr_compact_decoder::vulkan_model::{
        append_grouped_requests, append_grouped_requests_device, AdapterBank, AdapterBankLimits,
        GroupedBatchLimits,
    };
    use std::collections::BTreeMap;
    let gpu = backend();
    for compact in [false, true] {
        let mut f = fixture(false, 1);
        if compact {
            f.mixed_precision();
        }
        let bytes = f.encode();
        let cpu = load_llama(&bytes, &Limits::default()).unwrap();
        let model = VulkanModel::upload(&cpu, gpu.clone(), DeviceLimits::default()).unwrap();
        let mut bank = AdapterBank::new(AdapterBankLimits {
            max_entries: 3,
            max_bytes: 1 << 20,
        })
        .unwrap();
        let mut leases = Vec::new();
        let mut references = Vec::new();
        for rank in [1, 2, 3] {
            let mut projections = BTreeMap::new();
            let mut merged = f.clone();
            for (name, tensor) in &f.tensors {
                let Some(n) = name.strip_suffix(".weight") else {
                    continue;
                };
                if tensor.shape.len() != 2 || !(n.starts_with("blk.") || n == "output") {
                    continue;
                }
                let input = tensor.shape[0];
                let output = tensor.shape[1];
                let a = (0..input * rank)
                    .map(|i| ((i * 5 + rank) % 13) as f32 / 64. - 0.09375)
                    .collect::<Vec<_>>();
                let b = (0..output * rank)
                    .map(|i| ((i * 3 + rank) % 11) as f32 / 64. - 0.078125)
                    .collect::<Vec<_>>();
                for o in 0..output {
                    for i in 0..input {
                        let d = (0..rank)
                            .map(|r| f64::from(b[o * rank + r]) * f64::from(a[r * input + i]))
                            .sum::<f64>()
                            * (3. / rank as f64);
                        merged.tensors.get_mut(name).unwrap().values[o * input + i] += d as f32;
                    }
                }
                projections.insert(
                    n.to_owned(),
                    ProjectionAdapter {
                        input,
                        output,
                        rank,
                        alpha: 3.,
                        a,
                        b,
                    },
                );
            }
            let adapter = ModelAdapter {
                base: model.base_identity(),
                projections,
            };
            leases.push(bank.acquire(&model, &adapter).unwrap());
            references.push(merged.oracle(&TOKENS, true));
        }
        let base = f.oracle(&TOKENS, true);
        let n = 8;
        let mut sessions = Vec::new();
        let mut pre = Vec::new();
        let mut query = Vec::new();
        for i in 0..n {
            let mut s = if i % 4 == 3 {
                model.session().unwrap()
            } else {
                model.session_with_adapter(leases[i % 4].clone()).unwrap()
            };
            let prefix = i % 3;
            s.append_device(&TOKENS[..prefix]).unwrap();
            let amount = 1 + (i % 3);
            pre.push(prefix);
            query.push(&TOKENS[prefix..prefix + amount]);
            sessions.push(s);
        }
        let preflight_stats = gpu.stats();
        for limits in [
            GroupedBatchLimits {
                max_wave_elements: 1,
                ..Default::default()
            },
            GroupedBatchLimits {
                max_total_tokens: 0,
                ..Default::default()
            },
            GroupedBatchLimits {
                max_total_dot_terms: 1,
                ..Default::default()
            },
            GroupedBatchLimits {
                max_requests: 1,
                ..Default::default()
            },
        ] {
            assert!(
                append_grouped_requests_device(&mut sessions, &query, limits, || false).is_err()
            );
        }
        assert!(matches!(
            append_grouped_requests_device(
                &mut sessions,
                &query,
                GroupedBatchLimits::default(),
                || true
            ),
            Err(Error::Cancelled)
        ));
        let mut invalid = query.clone();
        invalid[0] = &[usize::MAX];
        assert!(append_grouped_requests_device(
            &mut sessions,
            &invalid,
            GroupedBatchLimits::default(),
            || false
        )
        .is_err());
        assert_eq!(gpu.stats(), preflight_stats);
        assert_eq!(
            sessions.iter().map(|s| s.position()).collect::<Vec<_>>(),
            pre
        );
        let mut solo = sessions.iter().map(|x| x.fork()).collect::<Vec<_>>();
        let before = gpu.stats();
        let individual = solo
            .iter_mut()
            .zip(&query)
            .map(|(s, t)| s.append_device(t).unwrap())
            .collect::<Vec<_>>();
        let after = gpu.stats();
        let independent_dispatches = after.dispatches - before.dispatches;
        let independent_submissions = after.submissions - before.submissions;
        let independent_upload_bytes = after.tensor_upload_bytes - before.tensor_upload_bytes;
        let independent_copy_bytes = after.device_copy_bytes - before.device_copy_bytes;
        let before = gpu.stats();
        let (actual, r) = append_grouped_requests_device(
            &mut sessions,
            &query,
            GroupedBatchLimits::default(),
            || false,
        )
        .unwrap();
        let after = gpu.stats();
        assert_eq!(r.native_dispatches, after.dispatches - before.dispatches);
        assert_eq!(r.explicit_logit_readback_bytes, 0);
        assert_eq!(
            after.download_bytes - before.download_bytes,
            r.validation_readback_bytes
        );
        assert_eq!(r.base_projection_dispatches, 15 * 3);
        assert!(r.base_projection_dispatches < r.isolated_base_projection_calls);
        assert!(r.adapter_matmul_dispatches < r.isolated_adapter_matmul_calls);
        assert!(
            r.native_dispatches < independent_dispatches,
            "grouped {} vs solo {independent_dispatches}",
            r.native_dispatches
        );
        let mut count = 0;
        let mut max = 0.;
        let mut direct = 0f32;
        for i in 0..n {
            let a = actual[i]
                .iter()
                .map(|b| gpu.download(b).unwrap())
                .collect::<Vec<_>>();
            let b = individual[i]
                .iter()
                .map(|b| gpu.download(b).unwrap())
                .collect::<Vec<_>>();
            for (left, right) in a.iter().flatten().zip(b.iter().flatten()) {
                direct = direct.max((left - right).abs());
                assert!((left - right).abs() < 3e-6);
            }
            let reference = if i % 4 == 3 {
                &base
            } else {
                &references[i % 4]
            };
            count += near(&a, &reference[pre[i]..pre[i] + query[i].len()], &mut max);
            assert_eq!(sessions[i].position(), solo[i].position());
        }
        // Cancel after genuine native work; every original cache remains
        // untouched. Retrying produces the same next output as solo.
        let mut cancel_batch = [sessions[0].fork(), sessions[1].fork()];
        let pos = cancel_batch
            .iter()
            .map(|x| x.position())
            .collect::<Vec<_>>();
        let next = [&TOKENS[pos[0]..pos[0] + 1], &TOKENS[pos[1]..pos[1] + 1]];
        let before = gpu.stats();
        let mut checks = 0;
        let err = append_grouped_requests(
            &mut cancel_batch,
            &next,
            GroupedBatchLimits::default(),
            || {
                checks += 1;
                checks > 12
            },
        );
        assert!(matches!(err, Err(Error::Cancelled)));
        assert!(gpu.stats().dispatches > before.dispatches);
        assert_eq!(
            cancel_batch
                .iter()
                .map(|s| s.position())
                .collect::<Vec<_>>(),
            pos
        );
        let (out, _) = append_grouped_requests(
            &mut cancel_batch,
            &next,
            GroupedBatchLimits::default(),
            || false,
        )
        .unwrap();
        for i in 0..2 {
            let expected = sessions[i].fork().append(next[i]).unwrap();
            assert_eq!(out[i].len(), expected.len());
            for (a, b) in out[i].iter().flatten().zip(expected.iter().flatten()) {
                assert!((a - b).abs() < 3e-6);
            }
        }
        eprintln!("grouped native model compact={compact} exact bounded math={count} max F64={max} solo max={direct}; base projections {}→{}, adapter matmuls {}→{}, native dispatches {independent_dispatches}→{}, submissions {independent_submissions}→{}, upload {independent_upload_bytes}→{}, device copies {independent_copy_bytes}→{}",r.isolated_base_projection_calls,r.base_projection_dispatches,r.isolated_adapter_matmul_calls,r.adapter_matmul_dispatches,r.native_dispatches,r.native_submissions,r.tensor_upload_bytes,r.device_copy_bytes);
    }
}
