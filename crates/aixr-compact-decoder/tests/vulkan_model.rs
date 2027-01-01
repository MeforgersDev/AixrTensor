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

/// Independent oracle quantization, matching the declared row scale and
/// ties-to-even code selection, not using any packed backend kernel.
fn kv_quantize(row: &mut [f64], format: aixr_vulkan::PackedKvFormat) {
    let bound = match format {
        aixr_vulkan::PackedKvFormat::Q8 => 127.,
        aixr_vulkan::PackedKvFormat::Q4 => 7.,
    };
    let maximum = row.iter().map(|v| (*v as f32).abs()).fold(0f32, f32::max);
    let scale = if maximum == 0. {
        1.
    } else {
        (maximum / bound).max(f32::MIN_POSITIVE)
    };
    for v in row {
        *v = f64::from(((*v as f32) / scale).clamp(-bound, bound).round_ties_even())
            * f64::from(scale);
    }
}
#[test]
#[ignore = "requires actual Vulkan compute device"]
fn strict_packed_cache_full_model_oracle_rewind_and_mixed_grouping() {
    use aixr_compact_decoder::vulkan_model::{
        append_grouped_requests, CacheFormat, GroupedBatchLimits,
    };
    use aixr_vulkan::PackedKvFormat;
    let gpu = backend();
    let mut count = 0;
    let mut max = 0f64;
    let mut packed = 0usize;
    let mut dense = 0usize;
    for heads in [1, 2] {
        let fixture = fixture(false, heads);
        let bytes = fixture.encode();
        let cpu = load_llama(&bytes, &Limits::default()).unwrap();
        let model = VulkanModel::upload(&cpu, gpu.clone(), DeviceLimits::default()).unwrap();
        for fmt in [PackedKvFormat::Q8, PackedKvFormat::Q4] {
            let format = CacheFormat::Packed(fmt);
            let mut session = model.session_with_cache_format(format).unwrap();
            let actual = session.append(&TOKENS).unwrap();
            let expected = fixture.oracle_with_kv(&TOKENS, true, |row| kv_quantize(row, fmt));
            for (a, e) in actual.iter().zip(expected) {
                for (&a, e) in a.iter().zip(e) {
                    let diff = (f64::from(a) - e).abs();
                    max = max.max(diff);
                    assert!(
                        diff < 1e-4 + 1e-4 * e.abs(),
                        "packed full model {fmt:?} {heads}: actual {a}, expected {e}"
                    );
                    count += 1;
                }
            }
            let mut fork = session.fork();
            fork.rewind(3).unwrap();
            let replay = fork.append(&TOKENS[3..]).unwrap();
            assert_eq!(replay, actual[3..]);
            let expected_bytes = TOKENS.len() * L * heads * 2 * fmt.row_bytes(D / Q).unwrap();
            assert_eq!(session.cache_payload_bytes().unwrap(), expected_bytes);
            assert!(session.cache_allocation_bytes().unwrap() >= expected_bytes as u64);
            packed += expected_bytes;
            dense += TOKENS.len() * L * heads * D / Q * 8;
            assert!(session
                .reuse_prefix_from(&model.session().unwrap(), 0)
                .is_err());
            assert_eq!(session.position(), TOKENS.len());
            let mut group = vec![
                model.session_with_cache_format(format).unwrap(),
                model.session().unwrap(),
            ];
            let mut dense_ref = model.session().unwrap();
            let (actual_group, report) = append_grouped_requests(
                &mut group,
                &[&TOKENS[..4], &TOKENS[2..]],
                GroupedBatchLimits::default(),
                || false,
            )
            .unwrap();
            let expected_dense = dense_ref.append(&TOKENS[2..]).unwrap();
            for (a, b) in actual_group[0]
                .iter()
                .flatten()
                .zip(actual[..4].iter().flatten())
                .chain(
                    actual_group[1]
                        .iter()
                        .flatten()
                        .zip(expected_dense.iter().flatten()),
                )
            {
                assert!((a - b).abs() < 2e-6);
                count += 1;
            }
            assert_eq!(report.max_active, 2);
            assert!(report.native_dispatches > 0);
        }
    }
    assert!(packed < dense);
    eprintln!("native model packed cache {count} comparisons; max quantized F64 {max}; {packed}/{dense} actual resident logical payload bytes");
}

#[test]
#[ignore = "requires actual Vulkan compute device"]
fn actual_continuous_ragged_request_arrival_preempt_replay_and_rng() {
    use aixr_compact_decoder::vulkan_model::{
        CacheFormat, ContinuousEvent, ContinuousFinish, ContinuousLimits, ContinuousOptions,
        ContinuousSampling, ContinuousScheduler,
    };
    use aixr_vulkan::PackedKvFormat;
    let gpu = backend();
    let fixture = fixture(false, 1);
    let bytes = fixture.encode();
    let cpu = load_llama(&bytes, &Limits::default()).unwrap();
    let model = VulkanModel::upload(&cpu, gpu.clone(), DeviceLimits::default()).unwrap();
    let mut comparisons = 0usize;
    for format in [
        CacheFormat::F32,
        CacheFormat::Packed(PackedKvFormat::Q8),
        CacheFormat::Packed(PackedKvFormat::Q4),
    ] {
        let row_bytes = match format {
            CacheFormat::F32 => D / Q * 4,
            CacheFormat::Packed(f) => f.row_bytes(D / Q).unwrap(),
        };
        let per = L * 2 * row_bytes;
        let limits = ContinuousLimits {
            max_live_requests: 6,
            max_tracked_requests: 8,
            max_retained_kv_bytes: per * 6,
            max_transaction_kv_bytes: per * 12,
            max_request_evaluations: 100,
            ..Default::default()
        };
        let options = |seed, max| ContinuousOptions {
            max_new_tokens: max,
            eos: None,
            deadline: None,
            sampling: ContinuousSampling::Temperature {
                temperature: 0.4,
                seed,
            },
        };
        // Independent uninterrupted request runs use the exact same seeded
        // sampling contract. Check preemption and arrival don't change it.
        let prompts = [vec![1, 3, 4], vec![8, 2], vec![5, 7, 1, 2]];
        let mut reference = Vec::new();
        for (i, prompt) in prompts.iter().enumerate() {
            let mut solo = ContinuousScheduler::with_cache_format(&model, limits, format).unwrap();
            let id = solo
                .admit(prompt, options(313 + i as u64, 3), None)
                .unwrap();
            let mut ticks = 0;
            while solo.active_requests() != 0 {
                ticks += 1;
                assert!(ticks <= 20);
                solo.tick(ticks, || false).unwrap();
            }
            let actual = solo.reap(id).unwrap();
            // Independent layer-major F64 full recomputation, independent
            // seeded sampler and no GPU-derived logits. Both isolated and
            // preempted requests must follow the same token trajectory.
            let mut known = prompt.clone();
            let mut state = 313 + i as u64;
            let mut expected = Vec::new();
            for _ in 0..3 {
                let logits = match format {
                    CacheFormat::F32 => fixture.oracle(&known, true),
                    CacheFormat::Packed(fmt) => {
                        fixture.oracle_with_kv(&known, true, |row| kv_quantize(row, fmt))
                    }
                };
                let row = logits.last().unwrap();
                let maximum = row.iter().copied().fold(f64::NEG_INFINITY, f64::max);
                let probs = row
                    .iter()
                    .map(|&v| ((v - maximum) / 0.4).exp())
                    .collect::<Vec<_>>();
                state = state.wrapping_add(0x9e3779b97f4a7c15);
                let mut u = state;
                u = (u ^ (u >> 30)).wrapping_mul(0xbf58476d1ce4e5b9);
                u = (u ^ (u >> 27)).wrapping_mul(0x94d049bb133111eb);
                u ^= u >> 31;
                let draw = ((u >> 11) as f64 / (1u64 << 53) as f64) * probs.iter().sum::<f64>();
                let mut cumulative = 0.;
                let token = probs
                    .iter()
                    .position(|&p| {
                        cumulative += p;
                        draw < cumulative
                    })
                    .unwrap();
                expected.push(token);
                known.push(token);
            }
            assert_eq!(actual, expected);
            reference.push(actual);
        }
        let mut scheduler = ContinuousScheduler::with_cache_format(&model, limits, format).unwrap();
        let a = scheduler.admit(&prompts[0], options(313, 3), None).unwrap();
        let b = scheduler.admit(&prompts[1], options(314, 3), None).unwrap();
        let cancelled = scheduler.admit(&[2], options(900, 2), None).unwrap();
        let mut replay = 0;
        let mut preempt = 0;
        let mut max_group = 0;
        let mut native_dispatches = 0;
        let mut explicit_reads = 0;
        let mut tick = 1;
        let mut third = None;
        while scheduler.active_requests() != 0 {
            if tick == 2 {
                // Cancel after one actual grouped computation.
                assert_eq!(
                    scheduler.cancel(cancelled).unwrap(),
                    ContinuousEvent::Finished {
                        id: cancelled,
                        reason: ContinuousFinish::Cancelled
                    }
                );
                third = Some(scheduler.admit(&prompts[2], options(315, 3), None).unwrap());
            }
            if tick == 3 {
                let before = scheduler.status(a).unwrap();
                assert!(matches!(
                    scheduler.tick(tick, || true),
                    Err(Error::Cancelled)
                ));
                assert_eq!(scheduler.status(a).unwrap(), before);
            }
            let report = scheduler.tick(tick, || false).unwrap();
            assert!(report.retained_kv_bytes <= limits.max_retained_kv_bytes);
            assert!(report.transaction_kv_bytes <= limits.max_transaction_kv_bytes);
            assert!(report.device_live_bytes_after <= report.device_peak_live_bytes);
            for event in report.events {
                match event {
                    ContinuousEvent::Evaluated { replay: true, .. } => replay += 1,
                    ContinuousEvent::Preempted { released_bytes, .. } => {
                        assert!(released_bytes > 0);
                        preempt += 1;
                    }
                    _ => {}
                }
            }
            max_group = max_group.max(report.native.max_active);
            native_dispatches += report.native.native_dispatches;
            explicit_reads += report.native.explicit_logit_readback_bytes;
            tick += 1;
            assert!(tick < 100, "scheduler starvation");
        }
        assert!(preempt > 0 && replay > 0 && max_group >= 2);
        assert!(native_dispatches > 0 && explicit_reads > 0);
        for (id, expected) in [a, b, third.unwrap()].into_iter().zip(reference) {
            assert_eq!(
                scheduler.status(id).unwrap().finish,
                Some(ContinuousFinish::TokenLimit)
            );
            assert_eq!(scheduler.generated(id).unwrap(), expected);
            comparisons += expected.len();
            assert_eq!(scheduler.reap(id).unwrap(), expected);
        }
        assert_eq!(scheduler.retained_kv_bytes().unwrap(), 0);
        let overdue = scheduler
            .admit(
                &[1],
                ContinuousOptions {
                    deadline: Some(tick + 1),
                    ..options(1, 1)
                },
                None,
            )
            .unwrap();
        let report = scheduler.tick(tick + 1, || false).unwrap();
        assert!(report.events.contains(&ContinuousEvent::Finished {
            id: overdue,
            reason: ContinuousFinish::Deadline
        }));
        assert_eq!(report.native.native_dispatches, 0);
        assert!(scheduler.tick(tick, || false).is_err());
        eprintln!("continuous {format:?}: {preempt} preemptions, {replay} replayed evals, max wave {max_group}, {native_dispatches} native dispatches, {explicit_reads} sampled logit readback bytes");
    }
    assert_eq!(comparisons, 27);
}

#[test]
#[ignore = "requires actual Vulkan compute device"]
fn native_packed_snapshot_roundtrip_exact_and_invalid_preflight() {
    use aixr_compact_decoder::vulkan_model::CacheFormat;
    use aixr_vulkan::PackedKvFormat;
    use sha2::{Digest, Sha256};
    let gpu = backend();
    let fixture = fixture(false, 1);
    let bytes = fixture.encode();
    let cpu = load_llama(&bytes, &Limits::default()).unwrap();
    let model = VulkanModel::upload(&cpu, gpu.clone(), DeviceLimits::default()).unwrap();
    let mut comparisons = 0;
    for format in [
        CacheFormat::F32,
        CacheFormat::Packed(PackedKvFormat::Q8),
        CacheFormat::Packed(PackedKvFormat::Q4),
    ] {
        let mut src = model.session_with_cache_format(format).unwrap();
        let full = src.append(&TOKENS).unwrap();
        src.rewind(3).unwrap();
        let payload = src.cache_payload_bytes().unwrap();
        let before = gpu.stats().download_bytes;
        let snapshot = src.snapshot_cache(4096).unwrap();
        assert_eq!(gpu.stats().download_bytes - before, payload as u64);
        assert_eq!(snapshot.len(), 106 + 32 + payload);
        assert!(src.snapshot_cache(snapshot.len() - 1).is_err());
        let mut dest = model.session_with_cache_format(format).unwrap();
        let before = gpu.stats().tensor_upload_bytes;
        dest.restore_cache(&snapshot, 4096).unwrap();
        assert_eq!(gpu.stats().tensor_upload_bytes - before, payload as u64);
        assert_eq!(dest.position(), 3);
        assert_eq!(dest.snapshot_cache(4096).unwrap(), snapshot);
        let logits = dest.append(&TOKENS[3..]).unwrap();
        assert_eq!(logits, full[3..]);
        comparisons += logits.iter().map(Vec::len).sum::<usize>();
        let current = dest.snapshot_cache(4096).unwrap();
        let stats = gpu.stats();
        // Invalid checksum and intentional malformed packed scale/F32
        // nonfinite payload with a recomputed checksum must both fail.
        let mut invalid = snapshot.clone();
        invalid[110] ^= 0xA5;
        assert!(dest.restore_cache(&invalid, 4096).is_err());
        invalid[106..110].copy_from_slice(&f32::INFINITY.to_bits().to_le_bytes());
        let pos = invalid.len() - 32;
        let digest = Sha256::digest(&invalid[..pos]);
        invalid[pos..].copy_from_slice(&digest);
        assert!(dest.restore_cache(&invalid, 4096).is_err());
        assert_eq!(gpu.stats().tensor_upload_bytes, stats.tensor_upload_bytes);
        assert_eq!(gpu.stats().dispatches, stats.dispatches);
        assert_eq!(dest.snapshot_cache(4096).unwrap(), current);
        let empty = model
            .session_with_cache_format(format)
            .unwrap()
            .snapshot_cache(4096)
            .unwrap();
        dest.restore_cache(&empty, 4096).unwrap();
        assert_eq!(dest.position(), 0);
        eprintln!("native snapshot {format:?}: {payload} resident bytes, exact wire roundtrip, no expanded KV");
    }
    assert_eq!(comparisons, 81);
}

#[test]
#[ignore = "requires actual Vulkan compute device"]
fn packed_model_admission_allows_budget_that_rejects_dense() {
    use aixr_compact_decoder::vulkan_model::CacheFormat;
    use aixr_vulkan::PackedKvFormat;
    let gpu = backend();
    let fixture = fixture(false, 1);
    let bytes = fixture.encode();
    let cpu = load_llama(&bytes, &Limits::default()).unwrap();
    let fmt = PackedKvFormat::Q8;
    let limits = DeviceLimits {
        max_cache_bytes: T * L * 2 * fmt.row_bytes(D / Q).unwrap(),
        ..Default::default()
    };
    let before = gpu.stats();
    assert!(VulkanModel::upload(&cpu, gpu.clone(), limits).is_err());
    assert_eq!(before.tensor_upload_bytes, gpu.stats().tensor_upload_bytes);
    let model =
        VulkanModel::upload_for_cache(&cpu, gpu.clone(), limits, CacheFormat::Packed(fmt)).unwrap();
    assert_eq!(model.default_cache_format(), CacheFormat::Packed(fmt));
    assert!(model.session_with_cache_format(CacheFormat::F32).is_err());
    let mut session = model.session().unwrap();
    let actual = session.append(&TOKENS[..2]).unwrap();
    let expected = fixture.oracle_with_kv(&TOKENS[..2], true, |row| kv_quantize(row, fmt));
    let mut max = 0.;
    assert_eq!(near(&actual, &expected, &mut max), 18);
    assert!(session.cache_payload_bytes().unwrap() <= limits.max_cache_bytes);
}

#[test]
#[ignore = "requires actual Vulkan compute device"]
fn native_packed_long_context_page_cow_partition_merge_and_snapshot() {
    use aixr_compact_decoder::vulkan_model::{CacheFormat, NATIVE_PACKED_PAGE_ROWS};
    use aixr_vulkan::PackedKvFormat;
    let gpu = backend();
    let mut fixture = fixture(false, 1);
    let n = NATIVE_PACKED_PAGE_ROWS;
    fixture
        .meta
        .insert("llama.context_length".into(), Meta::U((n + 5) as u32));
    let bytes = fixture.encode();
    let cpu = load_llama(&bytes, &Limits::default()).unwrap();
    let model = VulkanModel::upload(&cpu, gpu.clone(), DeviceLimits::default()).unwrap();
    let tokens = (0..n + 3).map(|i| (i * 7 + 3) % V).collect::<Vec<_>>();
    let mut compared = 0;
    let mut max = 0f64;
    for fmt in [PackedKvFormat::Q8, PackedKvFormat::Q4] {
        let format = CacheFormat::Packed(fmt);
        let mut session = model.session_with_cache_format(format).unwrap();
        let initial = session.append(&tokens[..n]).unwrap();
        let initial_pages = session.packed_cache_pages().unwrap();
        assert_eq!(initial_pages, L * 2);
        let branch = session.fork();
        assert_eq!(
            session.shared_packed_cache_pages(&branch).unwrap(),
            initial_pages
        );
        let mut tail = session.append(&tokens[n..n + 1]).unwrap();
        assert_eq!(session.report().logical_prefix_copy_bytes, 0);
        assert_eq!(session.packed_cache_pages().unwrap(), initial_pages * 2);
        assert_eq!(
            session.shared_packed_cache_pages(&branch).unwrap(),
            initial_pages
        );
        tail.extend(session.append(&tokens[n + 1..]).unwrap());
        let row_bytes = fmt.row_bytes(D / Q).unwrap() * 2 * L;
        assert_eq!(session.report().logical_prefix_copy_bytes, 3 * row_bytes);
        let expected = fixture.oracle_with_kv(&tokens, true, |row| kv_quantize(row, fmt));
        for (actual, expected) in initial
            .iter()
            .chain(&tail)
            .flatten()
            .zip(expected.iter().flatten())
        {
            let diff = (f64::from(*actual) - *expected).abs();
            max = max.max(diff);
            assert!(
                diff < 5e-5 + 5e-5 * expected.abs(),
                "long packed model {fmt:?} {actual} {expected}"
            );
            compared += 1;
        }
        let snapshot = session.snapshot_cache(1 << 20).unwrap();
        let mut restored = model.session_with_cache_format(format).unwrap();
        restored.restore_cache(&snapshot, 1 << 20).unwrap();
        assert_eq!(restored.snapshot_cache(1 << 20).unwrap(), snapshot);
        restored.rewind(n + 1).unwrap();
        let replay = restored.append(&tokens[n + 1..]).unwrap();
        assert_eq!(replay, tail[1..]);
        assert_eq!(branch.position(), n);
        assert_eq!(session.position(), n + 3);
        eprintln!("packed long {fmt:?}: native pages {}, shared prefix {}, payload {}, actual backing {} B",session.packed_cache_pages().unwrap(),session.shared_packed_cache_pages(&branch).unwrap(),session.cache_payload_bytes().unwrap(),session.cache_allocation_bytes().unwrap());
    }
    eprintln!("packed multi-page full model: {compared} independent F64 logits, max abs {max}");
}

#[test]
#[ignore = "requires actual Vulkan compute device"]
fn shared_arena_model_sessions_forks_grouped_and_recovery() {
    use aixr_compact_decoder::vulkan_model::{
        append_grouped_requests, CacheFormat, GroupedBatchLimits, NATIVE_PACKED_PAGE_ROWS,
    };
    use aixr_vulkan::PackedKvFormat;
    let gpu = backend();
    let mut f = fixture(false, 1);
    let n = NATIVE_PACKED_PAGE_ROWS;
    f.meta
        .insert("llama.context_length".into(), Meta::U((n + 5) as u32));
    let bytes = f.encode();
    let cpu = load_llama(&bytes, &Limits::default()).unwrap();
    let model = VulkanModel::upload(&cpu, gpu.clone(), DeviceLimits::default()).unwrap();
    let tokens = (0..n + 3).map(|i| (i * 7 + 3) % V).collect::<Vec<_>>();
    let mut checked = 0;
    let mut max = 0.0f64;
    for fmt in [PackedKvFormat::Q8, PackedKvFormat::Q4] {
        let arena = model.create_packed_cache_arena(fmt, 32, 1 << 20).unwrap();
        let mut s = model.session_with_packed_cache_arena(&arena).unwrap();
        let prior = s.append(&tokens[..n]).unwrap();
        assert_eq!(arena.stats().unwrap().live_pages, L);
        let fork = s.fork();
        assert_eq!(arena.stats().unwrap().live_pages, L);
        let tail = s.append(&tokens[n..]).unwrap();
        assert_eq!(arena.stats().unwrap().live_pages, L * 2);
        assert_eq!(s.shared_packed_cache_pages(&fork).unwrap(), L * 2);
        let oracle = f.oracle_with_kv(&tokens, true, |row| kv_quantize(row, fmt));
        for (&actual, want) in prior
            .iter()
            .chain(&tail)
            .flatten()
            .zip(oracle.iter().flatten())
        {
            let err = (f64::from(actual) - want).abs();
            max = max.max(err);
            assert!(err < 5e-5 + 5e-5 * want.abs());
            checked += 1;
        }
        let snap = s.snapshot_cache(1 << 20).unwrap();
        // Exact wire representation portable across separate page allocators.
        let mut ordinary = model
            .session_with_cache_format(CacheFormat::Packed(fmt))
            .unwrap();
        ordinary.restore_cache(&snap, 1 << 20).unwrap();
        assert_eq!(ordinary.snapshot_cache(1 << 20).unwrap(), snap);
        let mut restored = model.session_with_packed_cache_arena(&arena).unwrap();
        restored.restore_cache(&snap, 1 << 20).unwrap();
        assert_eq!(restored.snapshot_cache(1 << 20).unwrap(), snap);
        restored.rewind(n + 1).unwrap();
        let replay = restored.append(&tokens[n + 1..]).unwrap();
        assert_eq!(replay, tail[1..]);
        assert_eq!(restored.snapshot_cache(1 << 20).unwrap(), snap);
        let mut sessions = vec![
            fork.fork(),
            model.session_with_packed_cache_arena(&arena).unwrap(),
        ];
        let (batch, _) = append_grouped_requests(
            &mut sessions,
            &[&tokens[n..n + 2], &tokens[..2]],
            GroupedBatchLimits::default(),
            || false,
        )
        .unwrap();
        for (a, b) in batch[0]
            .iter()
            .flatten()
            .zip(tail[..2].iter().flatten())
            .chain(batch[1].iter().flatten().zip(prior[..2].iter().flatten()))
        {
            assert!((a - b).abs() < 2e-6);
            checked += 1;
        }
        assert!(arena.stats().unwrap().reused_slots > 0);
        let tiny = model.create_packed_cache_arena(fmt, L, 1 << 20).unwrap();
        let mut exhausted = model.session_with_packed_cache_arena(&tiny).unwrap();
        exhausted.append(&tokens[..1]).unwrap();
        let before = exhausted.snapshot_cache(1 << 20).unwrap();
        assert!(exhausted.append(&tokens[1..2]).is_err());
        assert_eq!(exhausted.position(), 1);
        assert_eq!(exhausted.snapshot_cache(1 << 20).unwrap(), before);
        assert_eq!(tiny.stats().unwrap().live_pages, L);
        drop(exhausted);
        assert_eq!(tiny.stats().unwrap().live_pages, 0);
        drop(sessions);
        drop(restored);
        drop(fork);
        drop(s);
        assert_eq!(arena.stats().unwrap().live_pages, 0);
    }
    println!("Shared arena model Q4/Q8: {checked} independent and grouped logit checks, max error {max:e}; exact snapshot/replay, exhaustion rollback and reclaimed slots.");
}

#[test]
#[ignore = "requires actual Vulkan compute device"]
fn shared_arena_continuous_scheduler_independent_greedy_requests() {
    use aixr_compact_decoder::vulkan_model::{
        ContinuousLimits, ContinuousOptions, ContinuousSampling, ContinuousScheduler,
    };
    use aixr_vulkan::PackedKvFormat;
    let gpu = backend();
    let f = fixture(false, 1);
    let bytes = f.encode();
    let cpu = load_llama(&bytes, &Limits::default()).unwrap();
    let model = VulkanModel::upload(&cpu, gpu, DeviceLimits::default()).unwrap();
    for fmt in [PackedKvFormat::Q4, PackedKvFormat::Q8] {
        let arena = model.create_packed_cache_arena(fmt, 16, 1 << 20).unwrap();
        let mut sched = ContinuousScheduler::with_packed_cache_arena(
            &model,
            ContinuousLimits::default(),
            &arena,
        )
        .unwrap();
        let prompts = [vec![1, 3], vec![5, 7, 1]];
        let ids = prompts
            .iter()
            .map(|p| {
                sched
                    .admit(
                        p,
                        ContinuousOptions {
                            max_new_tokens: 2,
                            eos: None,
                            deadline: None,
                            sampling: ContinuousSampling::Greedy,
                        },
                        None,
                    )
                    .unwrap()
            })
            .collect::<Vec<_>>();
        let mut t = 0;
        while sched.active_requests() != 0 {
            t += 1;
            assert!(t < 20);
            sched.tick(t, || false).unwrap();
        }
        for (id, prompt) in ids.into_iter().zip(prompts) {
            let mut context = prompt;
            let mut expected = vec![];
            for _ in 0..2 {
                let logits = f.oracle_with_kv(&context, true, |row| kv_quantize(row, fmt));
                let row = logits.last().unwrap();
                let token = row
                    .iter()
                    .enumerate()
                    .max_by(|(a, x), (b, y)| x.total_cmp(y).then_with(|| b.cmp(a)))
                    .unwrap()
                    .0;
                expected.push(token);
                context.push(token);
            }
            assert_eq!(sched.reap(id).unwrap(), expected);
        }
        assert_eq!(arena.stats().unwrap().live_pages, 0);
        assert!(arena.stats().unwrap().peak_live_pages >= L * 2);
    }
}

#[test]
#[ignore = "requires actual Vulkan and host/disk tier"]
fn transformer_projection_offload_native_dense_and_compact_grouped() {
    use aixr_compact_decoder::vulkan_model::{
        append_grouped_requests, CacheFormat, GroupedBatchLimits, ModelOffloadLimits,
    };
    use aixr_memory::tier::TierLimits;
    struct Temp(std::path::PathBuf);
    impl Drop for Temp {
        fn drop(&mut self) {
            let _ = std::fs::remove_dir_all(&self.0);
        }
    }
    let p =
        Temp(std::env::temp_dir().join(format!("aixr-transformer-offload-{}", std::process::id())));
    std::fs::create_dir(&p.0).unwrap();
    let gpu = backend();
    let mut checks = 0;
    let mut error = 0.0f64;
    for mixed in [false, true] {
        let mut f = fixture(false, 1);
        if mixed {
            f.mixed_precision();
        }
        let bytes = f.encode();
        let mdl = load_llama(&bytes, &Limits::default()).unwrap();
        let full = VulkanModel::upload(&mdl, gpu.clone(), DeviceLimits::default()).unwrap();
        let limits = DeviceLimits {
            max_resident_bytes: full.report().resident_logical_bytes - 1,
            ..Default::default()
        };
        assert!(VulkanModel::upload(&mdl, gpu.clone(), limits).is_err());
        let model = VulkanModel::upload_with_layer_offload(
            &mdl,
            gpu.clone(),
            limits,
            CacheFormat::F32,
            ModelOffloadLimits {
                tier: TierLimits {
                    resident_bytes: 512,
                    disk_encoded_bytes: 1 << 20,
                    ..Default::default()
                },
                max_projection_device_bytes: 4096,
            },
            &p.0,
        )
        .unwrap();
        let rep = model.report();
        assert!(rep.offloaded_matrix_word_bytes > rep.offload_peak_projection_bytes);
        assert!(rep.resident_logical_bytes < full.report().resident_logical_bytes);
        assert!(rep.actual_device_live_delta_bytes < full.report().actual_device_live_delta_bytes);
        let initial = model.layer_offload_stats().unwrap().unwrap();
        assert_eq!(initial.staged_projections, 0);
        assert!(initial.tier.disk_writes > 0);
        assert!(initial.tier.evictions > 0);
        let mut s = model.session().unwrap();
        let first = s.append(&TOKENS).unwrap();
        let expected = f.oracle(&TOKENS, true);
        checks += near(&first, &expected, &mut error);
        let baseline = full.session().unwrap().append(&TOKENS).unwrap();
        assert_eq!(first, baseline);
        let stats = model.layer_offload_stats().unwrap().unwrap();
        assert_eq!(stats.staged_projections, (TOKENS.len() * L * 7) as u64);
        assert_eq!(
            stats.total_staged_payload_bytes,
            (TOKENS.len() * rep.offloaded_matrix_word_bytes) as u64
        );
        assert!(stats.tier.disk_reads > initial.tier.disk_reads);
        assert!(stats.tier.resident_capacity_bytes <= 512);
        assert!(stats.peak_projection_allocation_bytes <= 4096);
        let mut ses = vec![model.session().unwrap(), model.session().unwrap()];
        let (group, _) = append_grouped_requests(
            &mut ses,
            &[&TOKENS[..3], &TOKENS[2..]],
            GroupedBatchLimits::default(),
            || false,
        )
        .unwrap();
        checks += near(&group[0], &expected[..3], &mut error);
        checks += near(&group[1], &f.oracle(&TOKENS[2..], true), &mut error);
        let after = model.layer_offload_stats().unwrap().unwrap();
        assert!(after.staged_projections > stats.staged_projections);
        eprintln!("Offload mixed={mixed} persistent allocated {} / {} bytes, staged {} bytes, disk reads {}, peak projection {} bytes",rep.actual_device_live_delta_bytes,full.report().actual_device_live_delta_bytes,after.total_staged_payload_bytes,after.tier.disk_reads,after.peak_projection_allocation_bytes);
    }
    println!("True transformer projection offload: {checks} independent F64 values, maximum error {error:e}; native single/grouped requests and forced real disk spills.");
}
