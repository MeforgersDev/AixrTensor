#![cfg(feature = "math")]
use aixr_tensor::eager::{Binary, EagerDevice, EagerTensor, ElementType, OverflowPolicy};
use aixr_tensor::{
    math::{
        integer::{BoolOp, TypedTensor},
        precision::{CompactTensor, FloatFormat},
    },
    Tensor,
};

#[test]
fn storage_and_native_float_promotion() {
    let a: EagerTensor = Tensor::from_f32(vec![1., 2., 3., 4.], &[2, 2])
        .unwrap()
        .into();
    let b: EagerTensor = Tensor::from_f64(vec![5., 6., 7., 8.], &[2, 2])
        .unwrap()
        .into();
    assert!(a.device().same_context(&EagerDevice::Cpu));
    let v = a.reshape(&[4]).unwrap();
    assert!(v.shares_storage(&a));
    assert_eq!(v.logical_bytes().unwrap(), 16);
    let c = a.matmul(&b, OverflowPolicy::Checked).unwrap();
    assert_eq!(c.dtype(), ElementType::F64);
    assert_eq!(
        c.as_dense().unwrap().to_vec_f64().unwrap(),
        vec![19., 22., 43., 50.]
    );
    assert!(!c.shares_storage(&a));
    assert!(a.to_device(&EagerDevice::Cpu).unwrap().shares_storage(&a));
}

#[test]
fn integer_widths_boolean_and_explicit_casts() {
    macro_rules! check {
        ($t:ty) => {{
            let a: EagerTensor = TypedTensor::<$t>::from_vec(vec![1, 2, 3, 4], &[2, 2])
                .unwrap()
                .into();
            let b = a.binary(&a, Binary::Add, OverflowPolicy::Checked).unwrap();
            let x = b
                .to_dtype(ElementType::F64, OverflowPolicy::Checked)
                .unwrap();
            assert_eq!(
                x.as_dense().unwrap().to_vec_f64().unwrap(),
                vec![2., 4., 6., 8.]
            );
            let m = a
                .matmul(&a, OverflowPolicy::Checked)
                .unwrap()
                .to_dtype(ElementType::F64, OverflowPolicy::Checked)
                .unwrap();
            assert_eq!(
                m.as_dense().unwrap().to_vec_f64().unwrap(),
                vec![7., 10., 15., 22.]
            );
            let v = a.slice(0, 0, 1, 1).unwrap();
            assert!(a.shares_storage(&v));
        }};
    }
    check!(i8);
    check!(i16);
    check!(i32);
    check!(i64);
    check!(u8);
    check!(u16);
    check!(u32);
    check!(u64);
    let a: EagerTensor = TypedTensor::from_vec(vec![true, false, true], &[3])
        .unwrap()
        .into();
    let b: EagerTensor = TypedTensor::from_vec(vec![true, true, false], &[3])
        .unwrap()
        .into();
    assert_eq!(
        a.logical(&b, BoolOp::Xor)
            .unwrap()
            .as_bool()
            .unwrap()
            .to_vec()
            .unwrap(),
        vec![false, true, true]
    );
    let a: EagerTensor = TypedTensor::from_vec(vec![u64::MAX], &[1]).unwrap().into();
    assert!(a
        .to_dtype(ElementType::F64, OverflowPolicy::Checked)
        .is_err());
    assert!(a
        .to_dtype(ElementType::I32, OverflowPolicy::Checked)
        .is_err());
    assert_eq!(
        a.to_dtype(ElementType::I32, OverflowPolicy::Wrapping)
            .unwrap()
            .as_i32()
            .unwrap()
            .to_vec()
            .unwrap(),
        vec![-1]
    );
    let a: EagerTensor = TypedTensor::from_vec(vec![255u8], &[1]).unwrap().into();
    assert!(a.binary(&a, Binary::Add, OverflowPolicy::Checked).is_err());
    assert_eq!(
        a.binary(&a, Binary::Add, OverflowPolicy::Saturating)
            .unwrap()
            .as_u8()
            .unwrap()
            .to_vec()
            .unwrap(),
        vec![255]
    );
}

#[test]
fn compact_native_matmul_and_storage() {
    for (format, dtype) in [
        (FloatFormat::F16, ElementType::F16),
        (FloatFormat::Bf16, ElementType::BF16),
    ] {
        let a: EagerTensor = CompactTensor::from_f32(format, &[2, 2], &[1., 2., 3., 4.])
            .unwrap()
            .into();
        assert_eq!(a.dtype(), dtype);
        assert_eq!(a.logical_bytes().unwrap(), 8);
        assert!(a
            .to_dtype(dtype, OverflowPolicy::Checked)
            .unwrap()
            .shares_storage(&a));
        assert_eq!(a.reshape(&[4]).unwrap().shape(), &[4]);
        let b: EagerTensor = Tensor::from_f32(vec![5., 6., 7., 8.], &[2, 2])
            .unwrap()
            .into();
        let y = a.matmul(&b, OverflowPolicy::Checked).unwrap();
        assert_eq!(y.dtype(), ElementType::F32);
        assert_eq!(
            y.as_dense().unwrap().to_vec_f32().unwrap(),
            vec![19., 22., 43., 50.]
        );
        assert!(a.binary(&b, Binary::Add, OverflowPolicy::Checked).is_err());
        assert_eq!(
            a.to_dtype(ElementType::F32, OverflowPolicy::Checked)
                .unwrap()
                .as_dense()
                .unwrap()
                .to_vec_f32()
                .unwrap(),
            vec![1., 2., 3., 4.]
        );
    }
}

#[cfg(feature = "vulkan")]
#[test]
#[ignore = "requires an actual Vulkan driver"]
fn resident_vulkan_typed_roundtrip() {
    use aixr_tensor::vulkan::{AdapterPolicy, VulkanBackend};
    let device = EagerDevice::Vulkan(std::sync::Arc::new(
        VulkanBackend::new(0, AdapterPolicy::AnyVulkan).unwrap(),
    ));
    let cpu: EagerTensor = TypedTensor::from_vec(vec![1i32, 2, 3, 4], &[2, 2])
        .unwrap()
        .into();
    let x = cpu.to_device(&device).unwrap();
    assert!(x.device().same_context(&device));
    assert!(x.as_i32().is_none());
    assert!(x
        .binary(&cpu, Binary::Add, OverflowPolicy::Checked)
        .is_err());
    let y = x.matmul(&x, OverflowPolicy::Checked).unwrap();
    assert!(y.device().same_context(&device));
    assert_eq!(
        y.to_device(&EagerDevice::Cpu)
            .unwrap()
            .as_i32()
            .unwrap()
            .to_vec()
            .unwrap(),
        vec![7, 10, 15, 22]
    );
    let f: EagerTensor = Tensor::from_f32(vec![1., 2., 3., 4.], &[2, 2])
        .unwrap()
        .into();
    let f = f.to_device(&device).unwrap();
    let answer = f
        .matmul(&f, OverflowPolicy::Checked)
        .unwrap()
        .to_device(&EagerDevice::Cpu)
        .unwrap();
    assert_eq!(
        answer.as_dense().unwrap().to_vec_f32().unwrap(),
        vec![7., 10., 15., 22.]
    );
}

#[test]
fn eager_view_and_conversion_boundaries() {
    let x: EagerTensor = Tensor::from_f64(vec![1., 2., 3., 4., 5., 6.], &[2, 3])
        .unwrap()
        .into();
    let p = x.permute(&[1, 0]).unwrap();
    assert!(p.shares_storage(&x));
    assert_eq!(
        p.as_dense().unwrap().to_vec_f64().unwrap(),
        vec![1., 4., 2., 5., 3., 6.]
    );
    let y = p.slice(0, 1, 2, 1).unwrap().broadcast_to(&[3, 2]).unwrap();
    assert!(y.shares_storage(&x));
    assert_eq!(
        y.to_dtype(ElementType::I16, OverflowPolicy::Checked)
            .unwrap()
            .as_i16()
            .unwrap()
            .to_vec()
            .unwrap(),
        vec![2, 5, 2, 5, 2, 5]
    );
    let fractional: EagerTensor = Tensor::from_f64(vec![1.25], &[1]).unwrap().into();
    assert!(fractional
        .to_dtype(ElementType::I64, OverflowPolicy::Wrapping)
        .is_err());
    let f: EagerTensor =
        CompactTensor::from_bits(FloatFormat::F16, &[3], vec![0x8000, 0x3c00, 0x0001])
            .unwrap()
            .into();
    let d = f
        .to_dtype(ElementType::F32, OverflowPolicy::Checked)
        .unwrap();
    assert_eq!(
        d.as_dense()
            .unwrap()
            .to_vec_f32()
            .unwrap()
            .into_iter()
            .map(f32::to_bits)
            .collect::<Vec<_>>(),
        vec![0x80000000, 0x3f800000, 0x33800000]
    );
}

#[test]
fn compact_elementwise_sum_views_and_attention() {
    use aixr_tensor::eager::EagerAttentionOptions;
    let a: EagerTensor = CompactTensor::from_f32(FloatFormat::F16, &[2, 2], &[1., 2., 3., 4.])
        .unwrap()
        .into();
    let b: EagerTensor = CompactTensor::from_f32(FloatFormat::F16, &[1, 2], &[10., 20.])
        .unwrap()
        .into();
    let y = a.binary(&b, Binary::Add, OverflowPolicy::Checked).unwrap();
    assert_eq!(y.dtype(), ElementType::F16);
    assert_eq!(
        y.to_dtype(ElementType::F32, OverflowPolicy::Checked)
            .unwrap()
            .as_dense()
            .unwrap()
            .to_vec_f32()
            .unwrap(),
        vec![11., 22., 13., 24.]
    );
    assert_eq!(
        a.sum(&[0], false, OverflowPolicy::Checked)
            .unwrap()
            .as_dense()
            .unwrap()
            .to_vec_f32()
            .unwrap(),
        vec![4., 6.]
    );
    let transpose = a.permute(&[1, 0]).unwrap();
    assert_eq!(
        transpose.as_compact().unwrap().bits(),
        &[0x3c00, 0x4200, 0x4000, 0x4400]
    );
    let query: EagerTensor = Tensor::from_f32(vec![1., 0., 0., 1.], &[1, 2, 1, 2])
        .unwrap()
        .into();
    let key: EagerTensor = Tensor::from_f32(vec![1., 0., 0., 1.], &[1, 1, 2, 2])
        .unwrap()
        .into();
    let value: EagerTensor = Tensor::from_f32(vec![10., 20.], &[1, 1, 2, 1])
        .unwrap()
        .into();
    let o = EagerAttentionOptions {
        scale: Some(1.),
        ..Default::default()
    };
    let expected = query.attention(&key, &value, o).unwrap();
    let packed = key
        .to_dtype(ElementType::BF16, OverflowPolicy::Checked)
        .unwrap();
    let got = query.attention(&packed, &value, o).unwrap();
    assert_eq!(got.shape(), &[1, 2, 1, 1]);
    let want = [
        (10. * 1f32.exp() + 20.) / (1f32.exp() + 1.),
        (10. + 20. * 1f32.exp()) / (1f32.exp() + 1.),
    ];
    for ((x, y), z) in got
        .as_dense()
        .unwrap()
        .to_vec_f32()
        .unwrap()
        .iter()
        .zip(expected.as_dense().unwrap().to_vec_f32().unwrap())
        .zip(want)
    {
        assert!((*x - z).abs() < 1e-4);
        assert!((y - z).abs() < 1e-4)
    }
    let o = EagerAttentionOptions {
        mask: Some(&[false, false]),
        ..o
    };
    assert_eq!(
        query
            .attention(&packed, &value, o)
            .unwrap()
            .as_dense()
            .unwrap()
            .to_vec_f32()
            .unwrap(),
        vec![0., 0.]
    );
}

#[test]
fn eager_ragged_cpu_facade() {
    use aixr_tensor::ops::RaggedAttentionOptions;
    let q: EagerTensor = Tensor::from_f32(vec![0., 0.], &[2, 1, 1]).unwrap().into();
    let k: EagerTensor = Tensor::from_f32(vec![0., 0., 0.], &[3, 1, 1])
        .unwrap()
        .into();
    let v: EagerTensor = Tensor::from_f32(vec![2., 4., 9.], &[3, 1, 1])
        .unwrap()
        .into();
    let r = q
        .ragged_attention(
            &k,
            &v,
            &[0, 1, 2],
            &[0, 2, 3],
            RaggedAttentionOptions::default(),
        )
        .unwrap();
    assert_eq!(
        r.output.as_dense().unwrap().to_vec_f32().unwrap(),
        vec![3., 9.]
    );
    assert_eq!(r.admitted_score_pairs, 3);
    assert_eq!(r.evaluated_score_pairs, 3);
}

#[cfg(feature = "vulkan")]
#[test]
#[ignore = "requires actual Vulkan driver"]
fn resident_compact_transfer_matmul_and_attention_gate() {
    use aixr_tensor::eager::EagerAttentionOptions;
    use aixr_tensor::vulkan::{AdapterPolicy, VulkanBackend};
    let backend = std::sync::Arc::new(VulkanBackend::new(0, AdapterPolicy::AnyVulkan).unwrap());
    let device = EagerDevice::Vulkan(backend.clone());
    let x: EagerTensor = CompactTensor::from_bits(
        FloatFormat::F16,
        &[2, 2],
        vec![0x3c00, 0x4000, 0x4200, 0x4400],
    )
    .unwrap()
    .into();
    let y = x.to_device(&device).unwrap();
    assert_eq!(y.dtype(), ElementType::F16);
    let copied = y.copy_compact().unwrap();
    assert!(!copied.shares_storage(&y));
    let alias = y.reshape(&[1, 2, 2]).unwrap();
    assert!(alias.shares_storage(&y));
    assert_eq!(
        alias
            .to_device(&EagerDevice::Cpu)
            .unwrap()
            .as_compact()
            .unwrap()
            .bits(),
        x.as_compact().unwrap().bits()
    );
    let f = y
        .to_dtype(ElementType::F32, OverflowPolicy::Checked)
        .unwrap();
    let before = backend.stats();
    let product = f.matmul(&y, OverflowPolicy::Checked).unwrap();
    let after = backend.stats();
    assert_eq!(after.tensor_upload_bytes, before.tensor_upload_bytes);
    assert_eq!(
        after.download_bytes - before.download_bytes,
        after.validation_download_bytes - before.validation_download_bytes
    );
    assert_eq!(
        product
            .to_device(&EagerDevice::Cpu)
            .unwrap()
            .as_dense()
            .unwrap()
            .to_vec_f32()
            .unwrap(),
        vec![7., 10., 15., 22.]
    );
    let q: EagerTensor = Tensor::from_f32(vec![1., 0., 0., 1.], &[1, 2, 1, 2])
        .unwrap()
        .into();
    let k: EagerTensor = Tensor::from_f32(vec![1., 0., 0., 1.], &[1, 1, 2, 2])
        .unwrap()
        .into();
    let v: EagerTensor = Tensor::from_f32(vec![10., 20.], &[1, 1, 2, 1])
        .unwrap()
        .into();
    let k = k
        .to_dtype(ElementType::BF16, OverflowPolicy::Checked)
        .unwrap();
    let o = EagerAttentionOptions {
        scale: Some(1.),
        ..Default::default()
    };
    let cpu = q
        .attention(&k, &v, o)
        .unwrap()
        .as_dense()
        .unwrap()
        .to_vec_f32()
        .unwrap();
    let q = q.to_device(&device).unwrap();
    let k = k.to_device(&device).unwrap();
    let v = v.to_device(&device).unwrap();
    let before = backend.stats();
    let gpu = q.attention(&k, &v, o).unwrap();
    let after = backend.stats();
    assert_eq!(before.tensor_upload_bytes, after.tensor_upload_bytes);
    assert_eq!(before.download_bytes, after.download_bytes);
    assert_eq!(gpu.shape(), &[1, 2, 1, 1]);
    for (x, y) in gpu
        .to_device(&EagerDevice::Cpu)
        .unwrap()
        .as_dense()
        .unwrap()
        .to_vec_f32()
        .unwrap()
        .iter()
        .zip(cpu)
    {
        assert!((*x - y).abs() < 1e-3);
    }
}

#[test]
fn eager_attention_vjp_jvp_and_ragged_gradients() {
    use aixr_tensor::eager::{EagerAttentionDiffOptions, EagerAttentionTangents};
    use aixr_tensor::ops::RaggedAttentionOptions;
    let q: EagerTensor = Tensor::from_f64(vec![0., 0.], &[1, 2, 1, 1])
        .unwrap()
        .into();
    let k: EagerTensor = Tensor::from_f64(vec![0., 1.], &[1, 1, 2, 1])
        .unwrap()
        .into();
    let v: EagerTensor = Tensor::from_f64(vec![10., 20.], &[1, 1, 2, 1])
        .unwrap()
        .into();
    let u: EagerTensor = Tensor::from_f64(vec![1., 1.], &[1, 2, 1, 1])
        .unwrap()
        .into();
    let tk: EagerTensor = Tensor::from_f64(vec![0., 0.], k.shape()).unwrap().into();
    let tv: EagerTensor = Tensor::from_f64(vec![0., 0.], v.shape()).unwrap().into();
    let o = EagerAttentionDiffOptions::default();
    let g = q.attention_backward(&k, &v, &u, o).unwrap();
    let vals = |x: &EagerTensor| x.as_dense().unwrap().to_vec_f64().unwrap();
    assert_eq!(vals(&g.query), vec![2.5, 2.5]);
    assert_eq!(vals(&g.key), vec![0., 0.]);
    assert_eq!(vals(&g.value), vec![1., 1.]);
    let t = EagerAttentionTangents {
        query: &u,
        key: &tk,
        value: &tv,
    };
    assert_eq!(
        vals(&q.attention_jvp(&k, &v, t, o).unwrap()),
        vec![2.5, 2.5]
    );
    let h = q.attention_vjp_jvp(&k, &v, &u, t, None, o).unwrap();
    assert_eq!(vals(&h.query), vec![0., 0.]);
    assert_eq!(vals(&h.key), vec![-5., 5.]);
    assert_eq!(vals(&h.value), vec![-0.5, 0.5]);
    assert!(q.attention_backward(&k, &v, &tk, o).is_err());
    let q: EagerTensor = Tensor::from_f32(vec![0., 0.], &[2, 1, 1]).unwrap().into();
    let k: EagerTensor = Tensor::from_f32(vec![0., 0., 0.], &[3, 1, 1])
        .unwrap()
        .into();
    let v: EagerTensor = Tensor::from_f32(vec![2., 4., 9.], &[3, 1, 1])
        .unwrap()
        .into();
    let u: EagerTensor = Tensor::from_f32(vec![1., 1.], &[2, 1, 1]).unwrap().into();
    let g = q
        .ragged_attention_backward(
            &k,
            &v,
            &u,
            &[0, 1, 2],
            &[0, 2, 3],
            RaggedAttentionOptions::default(),
        )
        .unwrap();
    assert_eq!(vals(&g.gradients.value), vec![0.5, 0.5, 1.]);
    assert_eq!(g.admitted_score_pairs, 3);
    assert_eq!(g.evaluated_score_pairs, 6);
}

#[test]
fn eager_public_ops_and_prepared_matmul() {
    use aixr_tensor::eager::{EagerPreparedMatmul, MatmulExecution, Unary};
    let x: EagerTensor = Tensor::from_f32(vec![3., 1., 2., 4.], &[2, 2])
        .unwrap()
        .into();
    let y = x.sort(1, false, 0).unwrap();
    assert_eq!(
        y.values.as_dense().unwrap().to_vec_f32().unwrap(),
        vec![1., 3., 2., 4.]
    );
    assert_eq!(
        y.indices.as_i64().unwrap().to_vec().unwrap(),
        vec![1, 0, 0, 1]
    );
    assert_eq!(
        x.argmax(1, false)
            .unwrap()
            .as_i64()
            .unwrap()
            .to_vec()
            .unwrap(),
        vec![0, 1]
    );
    let plan = EagerPreparedMatmul::new(&x, 4096).unwrap();
    assert!(plan.shares_panels(&plan.clone()));
    let a = plan.execute(&x, MatmulExecution::Threads(2)).unwrap();
    let b = x
        .matmul_with_execution(&x, MatmulExecution::Threads(2))
        .unwrap();
    assert_eq!(
        a.tensor.as_dense().unwrap().to_vec_f32().unwrap(),
        vec![11., 7., 14., 18.]
    );
    assert_eq!(
        a.tensor.as_dense().unwrap().to_vec_f32().unwrap(),
        b.tensor.as_dense().unwrap().to_vec_f32().unwrap()
    );
    let m: EagerTensor = TypedTensor::from_vec(vec![true, false], &[1, 2])
        .unwrap()
        .into();
    let y = EagerTensor::where_select(
        &m,
        &x,
        &x.unary(Unary::Neg, OverflowPolicy::Checked).unwrap(),
    )
    .unwrap();
    assert_eq!(
        y.as_dense().unwrap().to_vec_f32().unwrap(),
        vec![3., -1., 2., -4.]
    );
    let c = x
        .to_dtype(ElementType::F16, OverflowPolicy::Checked)
        .unwrap();
    let n = c.normalize_trailing(1, 1e-5, false).unwrap();
    assert_eq!(n.dtype(), ElementType::F32);
    let v = n.as_dense().unwrap().to_vec_f32().unwrap();
    assert!((v[0] - 1.).abs() < 1e-4 && (v[1] + 1.).abs() < 1e-4);
    assert_eq!(
        c.unary(Unary::Neg, OverflowPolicy::Checked)
            .unwrap()
            .as_compact()
            .unwrap()
            .bits(),
        &[0xc200, 0xbc00, 0xc000, 0xc400]
    );
}

#[cfg(feature = "vulkan")]
#[test]
#[ignore = "requires actual Vulkan driver"]
fn eager_resident_backward_and_packed_ops_gate() {
    use aixr_tensor::eager::{EagerAttentionDiffOptions, Unary};
    use aixr_tensor::vulkan::{AdapterPolicy, VulkanBackend};
    let backend = std::sync::Arc::new(VulkanBackend::new(0, AdapterPolicy::AnyVulkan).unwrap());
    let device = EagerDevice::Vulkan(backend.clone());
    let make = |v, shape: &[usize]| -> EagerTensor { Tensor::from_f32(v, shape).unwrap().into() };
    let q = make(vec![0., 0.], &[1, 2, 1, 1])
        .to_dtype(ElementType::F16, OverflowPolicy::Checked)
        .unwrap()
        .to_device(&device)
        .unwrap();
    let k = make(vec![0., 1.], &[1, 1, 2, 1])
        .to_dtype(ElementType::BF16, OverflowPolicy::Checked)
        .unwrap()
        .to_device(&device)
        .unwrap();
    let v = make(vec![10., 20.], &[1, 1, 2, 1])
        .to_device(&device)
        .unwrap();
    let u = make(vec![1., 1.], &[1, 2, 1, 1])
        .to_device(&device)
        .unwrap();
    let before = backend.stats();
    let g = q
        .attention_backward(&k, &v, &u, EagerAttentionDiffOptions::default())
        .unwrap();
    let after = backend.stats();
    assert_eq!(before.tensor_upload_bytes, after.tensor_upload_bytes);
    assert_eq!(
        after.download_bytes - before.download_bytes,
        after.validation_download_bytes - before.validation_download_bytes
    );
    let download = |x: &EagerTensor| {
        x.to_device(&EagerDevice::Cpu)
            .unwrap()
            .as_dense()
            .unwrap()
            .to_vec_f32()
            .unwrap()
    };
    assert_eq!(download(&g.query), vec![2.5, 2.5]);
    assert_eq!(download(&g.key), vec![0., 0.]);
    assert_eq!(download(&g.value), vec![1., 1.]);
    let x = make(vec![1., 2., 3., 4.], &[2, 2])
        .to_dtype(ElementType::F16, OverflowPolicy::Checked)
        .unwrap()
        .to_device(&device)
        .unwrap();
    let y = x
        .binary(&x, Binary::Add, OverflowPolicy::Checked)
        .unwrap()
        .unary(Unary::Neg, OverflowPolicy::Checked)
        .unwrap();
    assert_eq!(y.dtype(), ElementType::F16);
    assert_eq!(
        download(&y.sum(&[1], false, OverflowPolicy::Checked).unwrap()),
        vec![-6., -14.]
    );
    let normalized = x.normalize_trailing(1, 1e-5, false).unwrap();
    let n = download(&normalized);
    assert!((n[0] + 1.).abs() < 1e-3 && (n[1] - 1.).abs() < 1e-3);
    assert!(x.sum(&[0], false, OverflowPolicy::Checked).is_err());
}

#[cfg(feature = "cuda")]
#[test]
#[ignore = "requires an actual CUDA device and driver"]
fn cuda_eager_resident_gate() {
    use aixr_tensor::cuda::{Limits, Session};
    let session = std::rc::Rc::new(Session::new(0, Limits::default()).unwrap());
    let device = EagerDevice::Cuda(session.clone());
    let x: EagerTensor = Tensor::from_f32(vec![1., 2., 3., 4.], &[2, 2])
        .unwrap()
        .into();
    let y = x.to_device(&device).unwrap();
    assert!(y.device().same_context(&device));
    assert!(y.as_dense().is_none());
    assert!(y.reshape(&[4]).unwrap().shares_storage(&y));
    let copy = y.copy_cuda().unwrap();
    assert!(!y.shares_storage(&copy));
    assert_eq!(
        copy.to_device(&EagerDevice::Cpu)
            .unwrap()
            .as_dense()
            .unwrap()
            .to_vec_f32()
            .unwrap(),
        vec![1., 2., 3., 4.]
    );
    let before = session.dispatches();
    let out = y.matmul(&copy, OverflowPolicy::Checked).unwrap();
    let add = y
        .binary(&copy, Binary::Add, OverflowPolicy::Checked)
        .unwrap();
    assert_eq!(session.dispatches() - before, 2);
    assert_eq!(
        out.to_device(&EagerDevice::Cpu)
            .unwrap()
            .as_dense()
            .unwrap()
            .to_vec_f32()
            .unwrap(),
        vec![7., 10., 15., 22.]
    );
    assert_eq!(
        add.to_device(&EagerDevice::Cpu)
            .unwrap()
            .as_dense()
            .unwrap()
            .to_vec_f32()
            .unwrap(),
        vec![2., 4., 6., 8.]
    );
    assert!(y.binary(&x, Binary::Add, OverflowPolicy::Checked).is_err());
    assert!(y
        .binary(&copy, Binary::Div, OverflowPolicy::Checked)
        .is_err());
    assert!(y
        .to_dtype(ElementType::F16, OverflowPolicy::Checked)
        .is_err());
    let wide = x
        .to_dtype(ElementType::F64, OverflowPolicy::Checked)
        .unwrap();
    assert!(wide.to_device(&device).is_err());
}

#[cfg(feature = "vulkan")]
#[test]
#[ignore = "requires actual Vulkan driver"]
fn eager_resident_ragged_gate() {
    use aixr_tensor::vulkan::{
        AdapterPolicy, RaggedAttentionLayout, RaggedAttentionLimits, RaggedAttentionOptions,
        VulkanBackend,
    };
    let b = std::sync::Arc::new(VulkanBackend::new(0, AdapterPolicy::AnyVulkan).unwrap());
    let device = EagerDevice::Vulkan(b.clone());
    let upload = |values, shape: &[usize]| {
        let e: EagerTensor = Tensor::from_f32(values, shape).unwrap().into();
        e.to_device(&device).unwrap()
    };
    let q = upload(vec![0., 0.], &[2, 1, 1]);
    let k = upload(vec![0., 0., 0.], &[3, 1, 1]);
    let v = upload(vec![2., 4., 9.], &[3, 1, 1]);
    let layout = RaggedAttentionLayout {
        query_offsets: &[0, 1, 2],
        key_offsets: &[0, 2, 3],
        query_starts: &[0, 0],
        key_starts: &[0, 0],
    };
    let before = b.stats();
    let r = q
        .ragged_attention_vulkan(
            &k,
            &v,
            layout,
            RaggedAttentionOptions::default(),
            RaggedAttentionLimits {
                max_metadata_bytes: 4096,
                max_work_terms: 100_000,
            },
        )
        .unwrap();
    let after = b.stats();
    assert_eq!(
        after.download_bytes - before.download_bytes,
        after.validation_download_bytes - before.validation_download_bytes
    );
    assert_eq!(r.score_pairs_upper, 3);
    assert_eq!(
        r.output
            .to_device(&EagerDevice::Cpu)
            .unwrap()
            .as_dense()
            .unwrap()
            .to_vec_f32()
            .unwrap(),
        vec![3., 9.]
    );
}

#[test]
fn eager_cpu_compact_forward_backward_matches_dense() {
    use aixr_tensor::eager::EagerAttentionDiffOptions;
    let make =
        |data, shape: &[usize]| -> EagerTensor { Tensor::from_f32(data, shape).unwrap().into() };
    let q = make(vec![0., 0.], &[1, 2, 1, 1]);
    let k = make(vec![0., 1.], &[1, 1, 2, 1]);
    let v = make(vec![10., 20.], &[1, 1, 2, 1]);
    let u = make(vec![1., 1.], &[1, 2, 1, 1]);
    let o = EagerAttentionDiffOptions::default();
    let dense = q.attention_backward(&k, &v, &u, o).unwrap();
    let q = q
        .to_dtype(ElementType::F16, OverflowPolicy::Checked)
        .unwrap();
    let k = k
        .to_dtype(ElementType::BF16, OverflowPolicy::Checked)
        .unwrap();
    let y = q.attention_training_forward(&k, &v, o).unwrap();
    let g = q.attention_backward(&k, &v, &u, o).unwrap();
    assert_eq!(y.as_dense().unwrap().to_vec_f32().unwrap(), vec![15., 15.]);
    for (a, b) in [
        (&g.query, &dense.query),
        (&g.key, &dense.key),
        (&g.value, &dense.value),
    ] {
        assert_eq!(a.dtype(), ElementType::F32);
        assert_eq!(a.shape(), b.shape());
        assert_eq!(
            a.as_dense().unwrap().to_vec_f32().unwrap(),
            b.as_dense().unwrap().to_vec_f32().unwrap()
        );
    }
}
#[cfg(feature = "vulkan")]
#[test]
#[ignore = "requires actual Vulkan driver"]
fn mapped_ragged_absolute_bias_sink_backward_gate() {
    use aixr_tensor::eager::{EagerRaggedExecution, EagerRaggedGradientExecution};
    use aixr_tensor::ops::{RaggedAttentionOptions, RaggedPositions, RaggedScorePolicy};
    use aixr_tensor::vulkan::{AdapterPolicy, VulkanBackend};
    let backend = std::sync::Arc::new(VulkanBackend::new(0, AdapterPolicy::AnyVulkan).unwrap());
    let device = EagerDevice::Vulkan(backend);
    let make = |v, shape: &[usize]| -> EagerTensor { Tensor::from_f32(v, shape).unwrap().into() };
    let q = make(vec![0.], &[1, 1, 1]);
    let k = make(vec![0., 0.], &[2, 1, 1]);
    let v = make(vec![2., 4.], &[2, 1, 1]);
    let u = make(vec![1.], &[1, 1, 1]);
    let o = RaggedAttentionOptions {
        positions: Some(&[RaggedPositions {
            query_start: 1,
            key_start: 0,
        }]),
        scores: RaggedScorePolicy {
            key_bias: Some(&[0.2, -0.3]),
            alibi_slopes: Some(&[1.]),
            softcap: Some(2.),
            sinks: Some(&[0.4]),
        },
        ..Default::default()
    };
    let cpu = q.ragged_attention(&k, &v, &[0, 1], &[0, 2], o).unwrap();
    let grad = q
        .ragged_attention_backward(&k, &v, &u, &[0, 1], &[0, 2], o)
        .unwrap()
        .gradients;
    let q = q.to_device(&device).unwrap();
    let k = k.to_device(&device).unwrap();
    let v = v.to_device(&device).unwrap();
    let u = u.to_device(&device).unwrap();
    let EagerRaggedExecution::Vulkan(y) = q
        .ragged_attention_profile(&k, &v, &[0, 1], &[0, 2], o)
        .unwrap()
    else {
        panic!("wrong backend")
    };
    let EagerRaggedGradientExecution::Vulkan(g) = q
        .ragged_attention_backward_profile(&k, &v, &u, &[0, 1], &[0, 2], o, 4096)
        .unwrap()
    else {
        panic!("wrong backend")
    };
    let check = |a: &EagerTensor, b: &EagerTensor| {
        let x = a
            .to_device(&EagerDevice::Cpu)
            .unwrap()
            .as_dense()
            .unwrap()
            .to_vec_f32()
            .unwrap();
        let y = b.as_dense().unwrap().to_vec_f32().unwrap();
        for (a, b) in x.iter().zip(y) {
            assert!((*a - b).abs() < 2e-4)
        }
    };
    check(&y.output, &cpu.output);
    check(&g.gradients.query, &grad.query);
    check(&g.gradients.key, &grad.key);
    check(&g.gradients.value, &grad.value);
    assert!(y.score_pairs_upper >= 2);
    let excluded = RaggedAttentionOptions {
        scores: RaggedScorePolicy {
            key_bias: Some(&[f64::NEG_INFINITY, 0.]),
            ..o.scores
        },
        ..o
    };
    assert!(q
        .ragged_attention_profile(&k, &v, &[0, 1], &[0, 2], excluded)
        .is_err());
}
#[cfg(feature = "cuda")]
#[test]
#[ignore = "requires actual CUDA driver"]
fn eager_cuda_backward_gate() {
    use aixr_tensor::cuda::{Limits, Session};
    use aixr_tensor::eager::EagerAttentionDiffOptions;
    let b = std::rc::Rc::new(Session::new(0, Limits::default()).unwrap());
    let device = EagerDevice::Cuda(b);
    let upload = |v, shape: &[usize]| {
        let t: EagerTensor = Tensor::from_f32(v, shape).unwrap().into();
        t.to_device(&device).unwrap()
    };
    let q = upload(vec![0., 0.], &[1, 2, 1, 1]);
    let k = upload(vec![0., 1.], &[1, 1, 2, 1]);
    let v = upload(vec![10., 20.], &[1, 1, 2, 1]);
    let u = upload(vec![1., 1.], &[1, 2, 1, 1]);
    let g = q
        .attention_backward(&k, &v, &u, EagerAttentionDiffOptions::default())
        .unwrap();
    let dl = |x: &EagerTensor| {
        x.to_device(&EagerDevice::Cpu)
            .unwrap()
            .as_dense()
            .unwrap()
            .to_vec_f32()
            .unwrap()
    };
    assert_eq!(dl(&g.query), vec![2.5, 2.5]);
    assert_eq!(dl(&g.key), vec![0., 0.]);
    assert_eq!(dl(&g.value), vec![1., 1.]);
}
