#![cfg(feature = "vulkan-model")]
use aixr_compact_decoder::layer_offload::{LayerActivation, LayerOffloadLimits, OffloadedLayers};
use aixr_memory::tier::TierLimits;
use aixr_vulkan::{enumerate_devices, AdapterKind, AdapterPolicy, VulkanBackend};
use std::{fs, path::PathBuf};
struct Temp(PathBuf);
impl Drop for Temp {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.0);
    }
}
#[test]
#[ignore = "actual Vulkan and RAM/disk tier required"]
fn offloaded_layers_execute_native_and_spill_automatically() {
    let dev = enumerate_devices()
        .unwrap()
        .into_iter()
        .find(|d| d.kind == AdapterKind::SoftwareCpu)
        .unwrap();
    let gpu =
        VulkanBackend::new_expected_uuid(dev.index, dev.uuid, AdapterPolicy::AnyVulkan).unwrap();
    let tmp = Temp(std::env::temp_dir().join(format!("aixr-layer-offload-{}", std::process::id())));
    fs::create_dir(&tmp.0).unwrap();
    let mut model = OffloadedLayers::new(
        4,
        TierLimits {
            resident_bytes: 96,
            disk_encoded_bytes: 1 << 20,
            ..Default::default()
        },
        &tmp.0,
        LayerOffloadLimits {
            max_device_weight_bytes: 1024,
            ..Default::default()
        },
    )
    .unwrap();
    let shapes = [4usize, 3, 5, 2, 4, 3, 4];
    let rows = 3;
    let source = (0..rows * shapes[0])
        .map(|i| ((i * 3 % 13) as f32 - 6.) / 16.)
        .collect::<Vec<_>>();
    let mut expected: Vec<f64> = source.iter().map(|&v| f64::from(v)).collect();
    let mut uploads = 0u64;
    for (i, w) in shapes.windows(2).enumerate() {
        let (m, n) = (w[0], w[1]);
        let weight = (0..m * n)
            .map(|j| ((j * 7 + i * 3) % 17) as f32 / 16. - 0.5)
            .collect::<Vec<_>>();
        let bias = (0..n).map(|j| (j as f32 - 2.) / 32.).collect::<Vec<_>>();
        let act = match i % 4 {
            0 => LayerActivation::Tanh,
            1 => LayerActivation::Relu,
            2 => LayerActivation::Silu,
            _ => LayerActivation::Identity,
        };
        model.push(n, &weight, Some(&bias), act).unwrap();
        uploads += ((weight.len() + bias.len()) * 4) as u64;
        expected = expected
            .chunks_exact(m)
            .flat_map(|row| {
                (0..n)
                    .map(|c| {
                        let x = row
                            .iter()
                            .enumerate()
                            .map(|(k, &x)| x * f64::from(weight[k * n + c]))
                            .sum::<f64>()
                            + f64::from(bias[c]);
                        match act {
                            LayerActivation::Tanh => x.tanh(),
                            LayerActivation::Relu => x.max(0.),
                            LayerActivation::Silu => x / (1. + (-x).exp()),
                            LayerActivation::Identity => x,
                        }
                    })
                    .collect::<Vec<_>>()
            })
            .collect();
    }
    let stats = model.tier_stats().unwrap();
    assert!(stats.disk_writes > 0);
    assert!(stats.disk_payload_bytes > 0);
    let input = gpu.upload(&source).unwrap();
    for _ in 0..3 {
        let (out, report) = model.execute(&gpu, &input, rows).unwrap();
        assert_eq!(report.executed_layers, shapes.len() - 1);
        assert_eq!(report.weight_upload_bytes, uploads);
        assert_eq!(report.tensor_download_bytes, 0);
        assert!(report.disk_reads > 0);
        assert!(report.host_evictions > 0);
        for (a, b) in gpu.download(&out).unwrap().iter().zip(&expected) {
            assert!((f64::from(*a) - b).abs() < 3e-6);
        }
    }
    println!("Actual layered disk/RAM/GPU pipeline, 36 independent F64 outputs, each layer uploaded/released");
}
