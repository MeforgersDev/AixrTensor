use aixr_vulkan::{AdapterKind, AdapterPolicy, TransferBudget, VulkanBackend};

#[test]
#[ignore = "requires actual Vulkan device"]
fn native_stack_split_preserves_raw_words_and_one_transfer_fence() {
    let index = std::env::var("AIXR_VULKAN_TEST_DEVICE").map_or(0, |s| s.parse().unwrap());
    let gpu = VulkanBackend::new(index, AdapterPolicy::AnyVulkan).unwrap();
    if std::env::var_os("AIXR_TEST_REQUIRE_SOFTWARE").is_some() {
        assert_eq!(gpu.info().kind, AdapterKind::SoftwareCpu);
    }
    let mut total = 0;
    for width in [0, 1, 3, 7, 19, 65] {
        let rows = 11;
        let words = (0..rows * width)
            .map(|i| {
                if i % 7 == 0 {
                    0x7fc00000 | (i as u32)
                } else if i % 11 == 0 {
                    0x80000000
                } else {
                    (i as u32).wrapping_mul(0x9e3779b9)
                }
            })
            .collect::<Vec<_>>();
        let buffers = (0..rows)
            .map(|i| {
                gpu.upload(
                    &words[i * width..(i + 1) * width]
                        .iter()
                        .map(|&b| f32::from_bits(b))
                        .collect::<Vec<_>>(),
                )
                .unwrap()
            })
            .collect::<Vec<_>>();
        let before = gpu.stats();
        let budget = TransferBudget {
            max_payload_bytes: (words.len() * 4) as u64,
        };
        let stack = gpu
            .stack_device_buffers(&buffers.iter().collect::<Vec<_>>(), budget)
            .unwrap();
        let split = gpu.split_device_rows(&stack, rows, width, budget).unwrap();
        let after = gpu.stats();
        assert_eq!(
            after.submissions - before.submissions,
            if width == 0 { 0 } else { 2 }
        );
        assert_eq!(after.dispatches, before.dispatches);
        assert_eq!(after.tensor_upload_bytes, before.tensor_upload_bytes);
        assert_eq!(after.download_bytes, before.download_bytes);
        assert_eq!(
            after.device_copy_bytes - before.device_copy_bytes,
            (words.len() * 8) as u64
        );
        for (i, buf) in split.iter().enumerate() {
            assert_eq!(
                gpu.download(buf)
                    .unwrap()
                    .iter()
                    .map(|x| x.to_bits())
                    .collect::<Vec<_>>(),
                words[i * width..(i + 1) * width]
            );
        }
        total += words.len();
        if width > 0 {
            let bad = TransferBudget {
                max_payload_bytes: budget.max_payload_bytes - 1,
            };
            let before = gpu.stats();
            assert!(gpu
                .stack_device_buffers(&buffers.iter().collect::<Vec<_>>(), bad)
                .is_err());
            assert!(gpu.split_device_rows(&stack, rows, width, bad).is_err());
            assert!(gpu
                .split_device_rows(&stack, rows + 1, width, budget)
                .is_err());
            assert_eq!(before, gpu.stats());
        }
    }
    let other = VulkanBackend::new(index, AdapterPolicy::AnyVulkan).unwrap();
    let foreign = other.upload(&[1.]).unwrap();
    assert!(gpu
        .stack_device_buffers(&[&foreign], TransferBudget::UNLIMITED)
        .is_err());
    eprintln!(
        "native stacked/split exact raw words={total}; two transfer fences per nonempty round"
    );
}
