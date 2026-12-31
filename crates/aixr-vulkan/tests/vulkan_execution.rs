//! These tests require an actual Vulkan ICD and are intentionally not counted as
//! passing in a CPU-only cargo test run. Run explicitly with --ignored.
//! A CPU-class Vulkan ICD verifies compute submission/readback, not physical GPU.
use aixr_vulkan::{
    enumerate_devices, AdapterKind, AdapterPolicy, BinaryOp, Error, UnaryOp, VulkanBackend,
};

fn backend() -> VulkanBackend {
    let index = std::env::var("AIXR_VULKAN_DEVICE")
        .ok()
        .map(|s| s.parse::<usize>().expect("invalid AIXR_VULKAN_DEVICE"))
        .unwrap_or(0);
    let devices = enumerate_devices().expect("Vulkan loader and ICD required");
    eprintln!("Vulkan adapters: {devices:#?}");
    let physical = std::env::var_os("AIXR_REQUIRE_PHYSICAL_GPU").is_some();
    let policy = if physical {
        AdapterPolicy::PhysicalGpuOnly
    } else {
        AdapterPolicy::AnyVulkan
    };
    let backend = VulkanBackend::new(index, policy).expect("create selected Vulkan adapter");
    if std::env::var_os("AIXR_TEST_REQUIRE_SOFTWARE").is_some() {
        assert_eq!(
            backend.info().kind,
            AdapterKind::SoftwareCpu,
            "software test must use a software adapter"
        );
    }
    eprintln!(
        "executing real Vulkan commands on {} ({:?}), vendor={:#x}, device={:#x}, uuid={:02x?}",
        backend.info().name,
        backend.info().kind,
        backend.info().vendor_id,
        backend.info().device_id,
        backend.info().uuid
    );
    backend
}

fn matmul_oracle(a: &[f32], b: &[f32], m: usize, k: usize, n: usize) -> Vec<f64> {
    let mut answer = vec![0.0; m * n];
    for row in 0..m {
        for col in 0..n {
            let mut value = 0.0;
            for j in 0..k {
                value += f64::from(a[row * k + j]) * f64::from(b[j * n + col]);
            }
            answer[row * n + col] = value;
        }
    }
    answer
}
fn assert_near(actual: &[f32], expected: &[f64], atol: f64, rtol: f64) {
    assert_eq!(actual.len(), expected.len());
    for (i, (&a, &e)) in actual.iter().zip(expected).enumerate() {
        let error = (f64::from(a) - e).abs();
        assert!(
            error <= atol + rtol * e.abs(),
            "element {i}: got {a}, expected {e}, error {error}"
        );
    }
}

#[test]
#[ignore = "requires real Vulkan ICD; software Vulkan and physical GPUs are reported separately"]
fn fixture_device_resident_matmul_bias_relu() {
    let gpu = backend();
    let a = [1.0, 2.0, 3.0, -1.0, 0.0, 2.0];
    let b = [2.0, -1.0, 0.0, 3.0, -2.0, 1.0];
    let bias = [5.0, -4.0];
    let a_gpu = gpu.upload(&a).unwrap();
    let b_gpu = gpu.upload(&b).unwrap();
    let bias_gpu = gpu.upload(&bias).unwrap();
    let product = gpu.matmul_buffers(&a_gpu, &b_gpu, 2, 3, 2).unwrap();
    let output = gpu
        .add_bias_relu_buffers(&product, &bias_gpu, 2, 2)
        .unwrap();
    let actual = gpu.download(&output).unwrap();
    assert_eq!(actual, [1.0, 4.0, 0.0, 0.0]);
    let oracle: Vec<f64> = matmul_oracle(&a, &b, 2, 3, 2)
        .into_iter()
        .enumerate()
        .map(|(index, value)| (value + f64::from(bias[index % 2])).max(0.0))
        .collect();
    assert_near(&actual, &oracle, 0.0, 0.0);
    let stats = gpu.stats();
    assert_eq!(stats.dispatches, 2);
    assert_eq!(stats.tensor_upload_bytes, 56);
    assert_eq!(stats.parameter_upload_bytes, 32);
    assert_eq!(stats.download_bytes, 16);
    assert_eq!(stats.submissions, 8);
    eprintln!("fixture output={actual:?}; statistics={stats:#?}");
}

#[test]
#[ignore = "requires real Vulkan ICD"]
fn matmul_partial_tiles_and_zero_inner_match_independent_f64() {
    let gpu = backend();
    for &(m, k, n) in &[
        (1, 1, 1),
        (3, 4, 2),
        (9, 11, 17),
        (17, 7, 9),
        (1, 37, 33),
        (16, 16, 16),
        (3, 0, 5),
        (0, 5, 3),
        (2, 5, 0),
    ] {
        let a: Vec<f32> = (0..m * k)
            .map(|i| ((i * 17 % 31) as f32 - 15.0) / 7.0)
            .collect();
        let b: Vec<f32> = (0..k * n)
            .map(|i| ((i * 11 % 23) as f32 - 11.0) / 3.0)
            .collect();
        let expected = matmul_oracle(&a, &b, m, k, n);
        let actual = gpu.matmul(&a, &b, m, k, n).unwrap();
        assert_near(&actual, &expected, 1.0e-5, 3.0e-6);
    }
    assert!(gpu.stats().dispatches >= 7);
}

#[test]
#[ignore = "requires real Vulkan ICD"]
fn elementwise_chain_and_transcendentals() {
    let gpu = backend();
    let a: Vec<f32> = (0..131).map(|i| (i as f32 + 1.0) / 16.0).collect();
    let b: Vec<f32> = (0..131).map(|i| (i % 13 + 1) as f32 / 4.0).collect();
    let a_buf = gpu.upload(&a).unwrap();
    let b_buf = gpu.upload(&b).unwrap();
    for op in [
        BinaryOp::Add,
        BinaryOp::Sub,
        BinaryOp::Mul,
        BinaryOp::Div,
        BinaryOp::Maximum,
        BinaryOp::Minimum,
        BinaryOp::Equal,
        BinaryOp::Greater,
    ] {
        let output = gpu.binary_buffers(op, &a_buf, &b_buf).unwrap();
        let expected: Vec<f64> = a
            .iter()
            .zip(&b)
            .map(|(&x, &y)| {
                let (x, y) = (f64::from(x), f64::from(y));
                match op {
                    BinaryOp::Add => x + y,
                    BinaryOp::Sub => x - y,
                    BinaryOp::Mul => x * y,
                    BinaryOp::Div => x / y,
                    BinaryOp::Maximum => x.max(y),
                    BinaryOp::Minimum => x.min(y),
                    BinaryOp::Equal => {
                        if x == y {
                            1.0
                        } else {
                            0.0
                        }
                    }
                    BinaryOp::Greater => {
                        if x > y {
                            1.0
                        } else {
                            0.0
                        }
                    }
                }
            })
            .collect();
        assert_near(&gpu.download(&output).unwrap(), &expected, 1e-6, 2e-6);
    }
    for op in [
        UnaryOp::Neg,
        UnaryOp::Abs,
        UnaryOp::Relu,
        UnaryOp::Exp,
        UnaryOp::Log,
        UnaryOp::Sqrt,
        UnaryOp::Tanh,
        UnaryOp::Sigmoid,
        UnaryOp::Silu,
    ] {
        let output = gpu.unary_buffer(op, &a_buf).unwrap();
        let expected: Vec<f64> = a
            .iter()
            .map(|&x| {
                let x = f64::from(x);
                match op {
                    UnaryOp::Neg => -x,
                    UnaryOp::Abs => x.abs(),
                    UnaryOp::Relu => x.max(0.0),
                    UnaryOp::Exp => x.exp(),
                    UnaryOp::Log => x.ln(),
                    UnaryOp::Sqrt => x.sqrt(),
                    UnaryOp::Tanh => x.tanh(),
                    UnaryOp::Sigmoid => 1.0 / (1.0 + (-x).exp()),
                    UnaryOp::Silu => x / (1.0 + (-x).exp()),
                }
            })
            .collect();
        assert_near(&gpu.download(&output).unwrap(), &expected, 2e-5, 3e-6);
    }
    let negative = gpu.unary_buffer(UnaryOp::Neg, &a_buf).unwrap();
    let relu = gpu.unary_buffer(UnaryOp::Relu, &negative).unwrap();
    assert_eq!(gpu.download(&relu).unwrap(), vec![0.0; 131]);
    let empty = gpu.upload(&[]).unwrap();
    let before = gpu.stats();
    let result = gpu.binary_buffers(BinaryOp::Add, &empty, &empty).unwrap();
    assert!(gpu.download(&result).unwrap().is_empty());
    assert_eq!(
        gpu.stats().dispatches,
        before.dispatches,
        "empty operations must not launch a shader"
    );
}
#[test]
#[ignore = "requires real Vulkan ICD"]
fn invalid_shape_and_foreign_context_rejected() {
    let gpu = backend();
    let other = VulkanBackend::new(gpu.info().index, AdapterPolicy::AnyVulkan).unwrap();
    let a = gpu.upload(&[1.0, 2.0]).unwrap();
    let b = gpu.upload(&[1.0]).unwrap();
    assert!(matches!(
        gpu.binary_buffers(BinaryOp::Add, &a, &b),
        Err(Error::InvalidShape(_))
    ));
    assert!(matches!(
        gpu.matmul_buffers(&a, &b, 2, 2, 1),
        Err(Error::InvalidShape(_))
    ));
    let foreign = other.upload(&[3.0, 4.0]).unwrap();
    assert!(matches!(
        gpu.binary_buffers(BinaryOp::Add, &a, &foreign),
        Err(Error::ForeignBuffer)
    ));
    assert!(matches!(gpu.download(&foreign), Err(Error::ForeignBuffer)));
    if gpu.info().kind == AdapterKind::SoftwareCpu {
        assert!(matches!(
            VulkanBackend::new(gpu.info().index, AdapterPolicy::PhysicalGpuOnly),
            Err(Error::DeviceKindMismatch(_))
        ));
    }
    assert_eq!(gpu.stats().dispatches, 0);
    assert_eq!(gpu.download(&a).unwrap(), [1.0, 2.0]);
}
#[test]
#[ignore = "requires real Vulkan ICD"]
fn repeated_submissions_and_thread_safe_queue() {
    let gpu = std::sync::Arc::new(backend());
    let mut workers = Vec::new();
    for thread in 0..4 {
        let gpu = gpu.clone();
        workers.push(std::thread::spawn(move || {
            for iteration in 0..8 {
                let source: Vec<f32> = (0..127)
                    .map(|i| (thread * 100 + iteration * 10 + i) as f32)
                    .collect();
                let buffer = gpu.upload(&source).unwrap();
                let sum = gpu.binary_buffers(BinaryOp::Add, &buffer, &buffer).unwrap();
                let actual = gpu.download(&sum).unwrap();
                let expected: Vec<f32> = source.iter().map(|x| x * 2.0).collect();
                assert_eq!(actual, expected);
            }
        }));
    }
    for thread in workers {
        thread.join().unwrap();
    }
    assert_eq!(gpu.stats().dispatches, 32);
}

#[test]
#[ignore = "requires real Vulkan ICD"]
fn bias_operation_and_activation_are_independently_device_resident() {
    let gpu = backend();
    let matrix = gpu.upload(&[-4.0, 8.0, -6.0, 3.0]).unwrap();
    let bias = gpu.upload(&[5.0, -4.0]).unwrap();
    let added = gpu.add_bias_buffers(&matrix, &bias, 2, 2).unwrap();
    let result = gpu.unary_buffer(UnaryOp::Relu, &added).unwrap();
    assert_eq!(gpu.stats().download_bytes, 0);
    assert_eq!(gpu.download(&added).unwrap(), [1.0, 4.0, -1.0, -1.0]);
    assert_eq!(gpu.download(&result).unwrap(), [1.0, 4.0, 0.0, 0.0]);
    assert_eq!(gpu.stats().dispatches, 2);
}
