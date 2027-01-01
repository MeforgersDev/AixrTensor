use aixr_vulkan::{AdapterKind, AdapterPolicy, Error, VulkanBackend};
#[test]
#[ignore = "actual native memory type qualification"]
fn actual_forced_mapped_type_and_isolated_range_copy() {
    let gpu = VulkanBackend::new(0, AdapterPolicy::AnyVulkan).unwrap();
    if std::env::var_os("AIXR_TEST_REQUIRE_SOFTWARE").is_some() {
        assert_eq!(gpu.info().kind, AdapterKind::SoftwareCpu);
    }
    let mut bytes = 0;
    let mut cases = 0;
    let mut noncoherent = 0;
    let mut dedicated = 0;
    for size in [4u64, 68, 260, 1028, 4096, 65540] {
        let before = gpu.memory_usage();
        let req = gpu.mapped_qualification_requirements(size).unwrap();
        assert!(req.atom_size.is_power_of_two());
        assert_eq!(gpu.memory_usage(), before);
        if req.driver_requires_dedicated || req.driver_prefers_dedicated {
            dedicated += 1;
            continue;
        }
        for t in &req.memory_types {
            if t.compatible && t.host_visible {
                let r = gpu
                    .qualify_mapped_memory_type(size, t.memory_type_index, !t.host_coherent, 17)
                    .unwrap();
                assert_eq!(r.memory_type_index, t.memory_type_index);
                assert_eq!(r.host_coherent, t.host_coherent);
                assert_eq!(r.compared_bytes, size);
                assert!(r.destination_offset.is_multiple_of(req.atom_size));
                assert!(r.destination_offset >= req.requirement_bytes);
                assert_eq!(r.native_maps, 1);
                assert_eq!(r.native_copy_submissions, 1);
                if t.host_coherent {
                    assert_eq!(r.flush_calls, 0);
                    assert_eq!(r.invalidate_calls, 0);
                    assert!(matches!(
                        gpu.qualify_mapped_memory_type(size, t.memory_type_index, true, 0),
                        Err(Error::Unsupported(_))
                    ));
                } else {
                    assert_eq!(r.flush_calls, 1);
                    assert_eq!(r.invalidate_calls, 1);
                    noncoherent += 1;
                }
                bytes += size;
                cases += 1;
            } else {
                assert!(matches!(
                    gpu.qualify_mapped_memory_type(size, t.memory_type_index, false, 0),
                    Err(Error::Unsupported(_))
                ));
            }
        }
        assert_eq!(gpu.memory_usage().total.live_bytes, before.total.live_bytes);
        assert_eq!(
            gpu.memory_usage().total.pending_bytes,
            before.total.pending_bytes
        );
    }
    println!("W21 actual mapped qualification: {cases} cases, {bytes} exact payload bytes, {noncoherent} actual noncoherent driver cases, {dedicated} dedicated-required/preferred sizes");
    if noncoherent == 0 {
        println!("NOT_RUN_UNSUPPORTED_NONCOHERENT: driver exposed no compatible noncoherent type");
    }
    if dedicated == 0 {
        println!(
            "NOT_RUN_UNOBSERVED_DEDICATED: driver requested no dedicated allocation in these sizes"
        );
    }
    assert!(cases > 0 || dedicated == 6);
}
