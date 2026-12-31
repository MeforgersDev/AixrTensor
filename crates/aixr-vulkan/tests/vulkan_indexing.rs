//! Actual software/native Vulkan indexing and memory-copy verification.
use aixr_core::{ops, Tensor};
use aixr_vulkan::{enumerate_devices, AdapterKind, AdapterPolicy, AxisShape, Error, VulkanBackend};
fn backend() -> VulkanBackend {
    let index = std::env::var("AIXR_VULKAN_DEVICE")
        .ok()
        .map(|s| s.parse::<usize>().unwrap())
        .unwrap_or(0);
    let devices = enumerate_devices().unwrap();
    let dev = &devices[index];
    let policy = if std::env::var_os("AIXR_REQUIRE_PHYSICAL_GPU").is_some() {
        AdapterPolicy::PhysicalGpuOnly
    } else {
        AdapterPolicy::AnyVulkan
    };
    let gpu = VulkanBackend::new_expected_uuid(index, dev.uuid, policy).unwrap();
    if std::env::var_os("AIXR_TEST_REQUIRE_SOFTWARE").is_some() {
        assert_eq!(gpu.info().kind, AdapterKind::SoftwareCpu);
    }
    eprintln!(
        "native adapter {} {:?} uuid={:02x?}",
        gpu.info().name,
        gpu.info().kind,
        gpu.info().uuid
    );
    gpu
}
fn axis(outer: usize, width: usize, inner: usize) -> AxisShape {
    AxisShape {
        outer,
        axis: width,
        inner,
    }
}
fn data(n: usize, seed: usize) -> Vec<f32> {
    (0..n)
        .map(|i| (((i * 17 + seed * 29) % 127) as f32 - 63.) / 16.)
        .collect()
}
fn bits(values: &[f32]) -> Vec<u32> {
    values.iter().map(|v| v.to_bits()).collect()
}

/// Independent nested coordinate oracle; no library operations.
fn gather_ref(
    a: &[f32],
    indices: &[usize],
    outer: usize,
    width: usize,
    idx_width: usize,
    inner: usize,
) -> Vec<f32> {
    let mut out = vec![];
    let mut idx_it = indices.iter();
    for group in a.chunks(width * inner).take(outer) {
        for _ in 0..idx_width {
            for col in 0..inner {
                let index = *idx_it.next().unwrap();
                out.push(group[index * inner + col]);
            }
        }
    }
    out
}
fn scatter_ref(
    base: &[f32],
    index: &[usize],
    update: &[f32],
    o: usize,
    w: usize,
    u: usize,
    s: usize,
) -> Vec<f32> {
    let mut out = base.to_vec();
    for outer in 0..o {
        for j in 0..u {
            for col in 0..s {
                let src = (outer * u + j) * s + col;
                let dest = (outer * w + index[src]) * s + col;
                out[dest] += update[src];
            }
        }
    }
    out
}
#[test]
#[ignore = "requires a Vulkan ICD"]
fn gather_and_scatter_match_core_and_independent_references() {
    let gpu = backend();
    for (outer, width, idx_width, inner) in [
        (1, 1, 1, 1),
        (2, 5, 7, 3),
        (3, 17, 9, 5),
        (1, 65, 33, 1),
        (5, 3, 2, 17),
        (2, 9, 3, 65),
    ] {
        let base = data(outer * width * inner, 1);
        let idx: Vec<_> = (0..outer * idx_width * inner)
            .map(|i| (i * 37 + 3) % width)
            .collect();
        let updates = data(idx.len(), 2);
        let input = gpu.upload(&base).unwrap();
        let indices = gpu.upload_indices(&idx).unwrap();
        let update = gpu.upload(&updates).unwrap();
        let shape = axis(outer, width, inner);
        let gathered = gpu
            .download(
                &gpu.gather_buffers(&input, &indices, shape, idx_width)
                    .unwrap(),
            )
            .unwrap();
        let scattered = gpu
            .download(
                &gpu.scatter_add_buffers(&input, &indices, &update, shape, idx_width)
                    .unwrap(),
            )
            .unwrap();
        assert_eq!(
            bits(&gathered),
            bits(&gather_ref(&base, &idx, outer, width, idx_width, inner))
        );
        assert_eq!(
            bits(&scattered),
            bits(&scatter_ref(
                &base, &idx, &updates, outer, width, idx_width, inner
            ))
        );
        let cpu_base = Tensor::from_f32(base, &[outer, width, inner]).unwrap();
        let cpu_upd = Tensor::from_f32(updates, &[outer, idx_width, inner]).unwrap();
        assert_eq!(
            gathered,
            ops::gather(&cpu_base, 1, &idx, &[outer, idx_width, inner])
                .unwrap()
                .to_vec_f32()
                .unwrap()
        );
        assert_eq!(
            scattered,
            ops::scatter_add(&cpu_base, 1, &idx, &cpu_upd)
                .unwrap()
                .to_vec_f32()
                .unwrap()
        );
    }
}

#[test]
#[ignore = "requires a Vulkan ICD"]
fn deterministic_duplicate_order_and_untouched_raw_bits() {
    let gpu = backend();
    // Sequential additions must produce 3 rather than a parallel reassociation.
    // Untouched signed zero and NaN payload are bit-preserved.
    let base = gpu.upload(&[0., -0., f32::from_bits(0x7fc12345)]).unwrap();
    let indices = gpu.upload_indices(&[0, 0, 0]).unwrap();
    let updates = gpu.upload(&[1e20, -1e20, 3.]).unwrap();
    for _ in 0..4 {
        let out = gpu
            .scatter_add_buffers(&base, &indices, &updates, axis(1, 3, 1), 3)
            .unwrap();
        assert_eq!(
            bits(&gpu.download(&out).unwrap()),
            [3f32.to_bits(), 0x80000000, 0x7fc12345]
        );
    }
    assert_eq!(
        bits(&gpu.download(&base).unwrap()),
        [0, 0x80000000, 0x7fc12345]
    );
}

#[test]
#[ignore = "requires a Vulkan ICD"]
fn index_select_concat_slice_transpose_bitwise_copy() {
    let gpu = backend();
    let base: Vec<f32> = [
        0x80000000, 0x7fc00022, 0x7f800000, 0x3f800000, 0xff800000, 0x7fa00001, 0x40000000,
        0x00000001, 0x40400000, 0x40800000, 0x40a00000, 0x40c00000,
    ]
    .into_iter()
    .map(f32::from_bits)
    .collect();
    let input = gpu.upload(&base).unwrap();
    let idx = gpu.upload_indices(&[2, 0, 2]).unwrap();
    let selected = gpu
        .index_select_buffers(&input, &idx, axis(2, 3, 2))
        .unwrap();
    let expect = [4, 5, 0, 1, 4, 5, 10, 11, 6, 7, 10, 11].map(|i| base[i].to_bits());
    assert_eq!(bits(&gpu.download(&selected).unwrap()), expect);
    let sliced = gpu
        .slice_axis_buffer(&input, axis(2, 3, 2), 0, 3, 2)
        .unwrap();
    assert_eq!(
        bits(&gpu.download(&sliced).unwrap()),
        [0, 1, 4, 5, 6, 7, 10, 11].map(|i| base[i].to_bits())
    );
    let right = gpu.upload(&[7., 8., 9., 10.]).unwrap();
    let joined = gpu
        .concat_axis_buffers(&sliced, &right, axis(2, 2, 2), 1)
        .unwrap();
    let expect = [
        base[0], base[1], base[4], base[5], 7., 8., base[6], base[7], base[10], base[11], 9., 10.,
    ];
    assert_eq!(bits(&gpu.download(&joined).unwrap()), bits(&expect));
    let transposed = gpu.transpose_matrix_buffer(&input, 3, 4).unwrap();
    assert_eq!(
        bits(&gpu.download(&transposed).unwrap()),
        [0, 4, 8, 1, 5, 9, 2, 6, 10, 3, 7, 11].map(|i| base[i].to_bits())
    );
    // Independent core view materialization on a varied odd rectangle.
    let vals = data(7 * 11, 4);
    let matrix = gpu.upload(&vals).unwrap();
    let gpu_t = gpu
        .download(&gpu.transpose_matrix_buffer(&matrix, 7, 11).unwrap())
        .unwrap();
    let cpu = Tensor::from_f32(vals, &[7, 11])
        .unwrap()
        .transpose(0, 1)
        .unwrap()
        .to_vec_f32()
        .unwrap();
    assert_eq!(gpu_t, cpu);
}

#[test]
#[ignore = "requires a Vulkan ICD"]
fn resident_pipeline_transfers_and_reuse() {
    let gpu = backend();
    let base = gpu.upload(&[1., 2., 3., 4., 5., 6.]).unwrap();
    let indices = gpu.upload_indices(&[2, 0, 2, 1]).unwrap();
    let before = gpu.stats();
    let first = gpu
        .gather_buffers(&base, &indices, axis(1, 3, 2), 2)
        .unwrap();
    let second = gpu
        .scatter_add_buffers(&base, &indices, &first, axis(1, 3, 2), 2)
        .unwrap();
    let final_gpu = gpu.transpose_matrix_buffer(&second, 3, 2).unwrap();
    let after = gpu.stats();
    assert_eq!(before.tensor_upload_bytes, 40);
    assert_eq!(after.tensor_upload_bytes, before.tensor_upload_bytes);
    assert_eq!(after.dispatches - before.dispatches, 5);
    assert_eq!(
        after.parameter_upload_bytes - before.parameter_upload_bytes,
        112
    );
    assert_eq!(after.download_bytes - before.download_bytes, 8);
    assert_eq!(
        after.validation_download_bytes - before.validation_download_bytes,
        8
    );
    // gather [5,2,5,4], scatter -> [1,4,3,8,15,6], transpose.
    assert_eq!(gpu.download(&final_gpu).unwrap(), [1., 3., 15., 4., 8., 6.]);
    assert_eq!(gpu.stats().download_bytes - after.download_bytes, 24);
    assert_eq!(indices.logical_bytes(), 16);
    eprintln!("resident before={before:?} after={after:?}");
}
#[test]
#[ignore = "requires a Vulkan ICD"]
fn invalid_indices_shapes_contexts_and_empty_axes() {
    let gpu = backend();
    let other = backend();
    let base = gpu.upload(&[1., 2.]).unwrap();
    let bad = gpu.upload_indices(&[2]).unwrap();
    let upd = gpu.upload(&[1.]).unwrap();
    assert!(matches!(
        gpu.gather_buffers(&base, &bad, axis(1, 2, 1), 1),
        Err(Error::IndexOutOfBounds { extent: 2 })
    ));
    assert!(matches!(
        gpu.scatter_add_buffers(&base, &bad, &upd, axis(1, 2, 1), 1),
        Err(Error::IndexOutOfBounds { extent: 2 })
    ));
    let empty = gpu.upload(&[]).unwrap();
    let noidx = gpu.upload_indices(&[]).unwrap();
    assert!(gpu
        .gather_buffers(&base, &noidx, axis(1, 2, 1), 0)
        .unwrap()
        .is_empty());
    assert_eq!(
        gpu.download(
            &gpu.scatter_add_buffers(&base, &noidx, &empty, axis(1, 2, 1), 0)
                .unwrap()
        )
        .unwrap(),
        [1., 2.]
    );
    assert!(matches!(
        gpu.index_select_buffers(&empty, &bad, axis(0, 2, 1)),
        Err(Error::IndexOutOfBounds { extent: 2 })
    ));
    assert!(matches!(
        gpu.gather_buffers(&empty, &bad, axis(1, 0, 1), 1),
        Err(Error::IndexOutOfBounds { extent: 0 })
    ));
    assert!(matches!(
        gpu.scatter_add_buffers(&empty, &bad, &upd, axis(1, 0, 1), 1),
        Err(Error::IndexOutOfBounds { extent: 0 })
    ));
    let okidx = gpu.upload_indices(&[0]).unwrap();
    assert!(matches!(
        gpu.gather_buffers(&base, &okidx, axis(1, 2, 1), 2),
        Err(Error::InvalidShape(_))
    ));
    assert!(matches!(
        other.gather_buffers(&other.upload(&[1., 2.]).unwrap(), &okidx, axis(1, 2, 1), 1),
        Err(Error::ForeignBuffer)
    ));
    assert!(matches!(
        gpu.slice_axis_buffer(&base, axis(1, 2, 1), 0, 2, 0),
        Err(Error::InvalidShape(_))
    ));
    assert!(matches!(
        gpu.transpose_matrix_buffer(&base, 2, 2),
        Err(Error::InvalidShape(_))
    ));
    assert!(gpu
        .slice_axis_buffer(&base, axis(1, 2, 1), 2, 2, 1)
        .unwrap()
        .is_empty());
    assert_eq!(
        gpu.download(
            &gpu.concat_axis_buffers(&empty, &base, axis(1, 0, 1), 2)
                .unwrap()
        )
        .unwrap(),
        [1., 2.]
    );
    assert!(gpu
        .transpose_matrix_buffer(&empty, 0, 3)
        .unwrap()
        .is_empty());
    if usize::BITS > 32 {
        assert!(matches!(
            gpu.upload_indices(&[usize::MAX]),
            Err(Error::Overflow)
        ));
    }
}
