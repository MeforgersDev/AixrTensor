//! Cross-feature qualification: typed words must use the real native shared
//! memory allocation path, not merely coexist with it in separate fixtures.
use aixr_vulkan::{
    enumerate_devices, AdapterKind, AdapterPolicy, AdapterSelector, MemoryBudget,
    StagingPoolConfig, SuballocationConfig, TypedArithmetic, TypedCompare, TypedHostData,
    TypedOverflow, TypedReduction, TypedReductionLimits, TypedValues, VulkanBackend,
};

#[test]
#[ignore = "requires a real Vulkan ICD"]
fn exact_typed_dispatch_reuses_shared_device_blocks_and_retired_leases() {
    let device = enumerate_devices().unwrap().remove(0);
    let policy = if std::env::var_os("AIXR_REQUIRE_PHYSICAL_GPU").is_some() {
        AdapterPolicy::PhysicalGpuOnly
    } else {
        AdapterPolicy::AnyVulkan
    };
    if std::env::var_os("AIXR_TEST_REQUIRE_SOFTWARE").is_some() {
        assert_eq!(device.kind, AdapterKind::SoftwareCpu);
    }
    let gpu = VulkanBackend::open_with_suballocation(
        AdapterSelector::ExpectedUuid {
            index: 0,
            uuid: device.uuid,
        },
        policy,
        MemoryBudget::UNLIMITED,
        StagingPoolConfig::DISABLED,
        SuballocationConfig {
            block_bytes: 4096,
            max_blocks: 8,
            max_idle_blocks: 2,
            max_live_slices: 32,
        },
    )
    .unwrap();
    let a = [16_777_217, i32::MIN + 3, 5, -21, 48, 4_294_967];
    let b = [1, -2, 3];
    let x = gpu.upload_typed(TypedHostData::I32(&a), &[2, 3]).unwrap();
    let y = gpu.upload_typed(TypedHostData::I32(&b), &[3]).unwrap();
    let expected: Vec<i32> = a
        .iter()
        .enumerate()
        .map(|(i, &v)| i32::try_from(i64::from(v) + i64::from(b[i % 3])).unwrap())
        .collect();
    let expected_mask: Vec<bool> = expected
        .iter()
        .enumerate()
        .map(|(i, &v)| v > b[i % 3])
        .collect();
    let alias = gpu.typed_reshape(&x, &[6]).unwrap();
    let first = gpu
        .typed_arithmetic(TypedArithmetic::Add, TypedOverflow::Checked, &x, &y)
        .unwrap();
    let mask = gpu.typed_compare(TypedCompare::Gt, &first, &y).unwrap();
    assert_eq!(
        gpu.download_typed(&first).unwrap(),
        TypedValues::I32(expected.clone())
    );
    assert_eq!(
        gpu.download_typed(&mask).unwrap(),
        TypedValues::Bool(expected_mask.clone())
    );
    let warm = gpu.suballocation_usage().unwrap();
    assert_eq!(warm.backing_bytes, warm.blocks * 4096);
    assert!(warm.blocks < warm.slices_allocated && warm.slices_from_existing_blocks > 0);
    for _ in 0..10 {
        let z = gpu
            .typed_arithmetic(TypedArithmetic::Add, TypedOverflow::Checked, &x, &y)
            .unwrap();
        let m = gpu.typed_compare(TypedCompare::Gt, &z, &y).unwrap();
        assert_eq!(
            gpu.download_typed(&z).unwrap(),
            TypedValues::I32(expected.clone())
        );
        assert_eq!(
            gpu.download_typed(&m).unwrap(),
            TypedValues::Bool(expected_mask.clone())
        );
    }
    let after = gpu.suballocation_usage().unwrap();
    assert_eq!(after.native_blocks_allocated, warm.native_blocks_allocated);
    assert!(after.slices_from_existing_blocks >= warm.slices_from_existing_blocks + 20);
    let sums: Vec<i32> = expected
        .as_chunks::<3>()
        .0
        .iter()
        .map(|row| i32::try_from(row.iter().map(|&v| i64::from(v)).sum::<i64>()).unwrap())
        .collect();
    let all: Vec<bool> = expected_mask
        .as_chunks::<3>()
        .0
        .iter()
        .map(|row| row.iter().all(|&v| v))
        .collect();
    let reduced = gpu
        .typed_reduce(
            &first,
            Some(1),
            TypedReduction::Sum,
            TypedOverflow::Checked,
            TypedReductionLimits::default(),
        )
        .unwrap();
    let reduced_mask = gpu
        .typed_reduce(
            &mask,
            Some(1),
            TypedReduction::All,
            TypedOverflow::Wrapping,
            TypedReductionLimits::default(),
        )
        .unwrap();
    assert_eq!(
        gpu.download_typed(&reduced).unwrap(),
        TypedValues::I32(sums.clone())
    );
    assert_eq!(
        gpu.download_typed(&reduced_mask).unwrap(),
        TypedValues::Bool(all)
    );
    let max = gpu
        .upload_typed(TypedHostData::I32(&[i32::MAX]), &[])
        .unwrap();
    let one = gpu.upload_typed(TypedHostData::I32(&[1]), &[]).unwrap();
    assert!(gpu
        .typed_arithmetic(TypedArithmetic::Add, TypedOverflow::Checked, &max, &one)
        .is_err());
    let wrap = gpu
        .typed_arithmetic(TypedArithmetic::Add, TypedOverflow::Wrapping, &max, &one)
        .unwrap();
    assert_eq!(
        gpu.download_typed(&wrap).unwrap(),
        TypedValues::I32(vec![i32::MIN])
    );
    let retired = gpu.purge_suballocation().unwrap();
    assert!(retired.retired_blocks > 0);
    assert_eq!(
        gpu.download_typed(&alias).unwrap(),
        TypedValues::I32(a.to_vec())
    );
    assert_eq!(
        gpu.download_typed(&mask).unwrap(),
        TypedValues::Bool(expected_mask)
    );
    assert_eq!(
        gpu.download_typed(&reduced).unwrap(),
        TypedValues::I32(sums)
    );
    drop((
        x,
        y,
        alias,
        first,
        mask,
        max,
        one,
        wrap,
        reduced,
        reduced_mask,
    ));
    gpu.purge_suballocation().unwrap();
    let end = gpu.suballocation_usage().unwrap();
    assert_eq!((end.blocks, end.backing_bytes, end.live_slices), (0, 0, 0));
    eprintln!(
        "typed + suballocation: repeated exact I32/Bool, {}",
        after.slices_from_existing_blocks
    );
}
