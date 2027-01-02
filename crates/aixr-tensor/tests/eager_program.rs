#![cfg(feature = "math")]
#[cfg(any(feature = "cuda", feature = "vulkan"))]
use aixr_tensor::eager::EagerDevice;
use aixr_tensor::eager::{
    Binary, EagerProgram, EagerProgramLimits, EagerProgramNode, EagerProgramOp, EagerValueSpec,
    OverflowPolicy, ValueId,
};
use aixr_tensor::{EagerTensor, ElementType, Tensor};

fn make(values: Vec<f32>, shape: &[usize], dtype: ElementType) -> EagerTensor {
    let t: EagerTensor = Tensor::from_f32(values, shape).unwrap().into();
    t.to_dtype(dtype, OverflowPolicy::Checked).unwrap()
}
fn compile(
    input_specs: Vec<EagerValueSpec>,
    ops: Vec<EagerProgramOp>,
    outputs: Vec<ValueId>,
) -> EagerProgram {
    let mut specs = input_specs.clone();
    let mut nodes = Vec::new();
    for op in ops {
        let expect = op.infer(&specs).unwrap();
        specs.push(expect.clone());
        nodes.push(EagerProgramNode { op, expect });
    }
    EagerProgram::new(input_specs, nodes, outputs, EagerProgramLimits::default()).unwrap()
}
fn half_graph(x: &EagerTensor) -> EagerProgram {
    compile(
        vec![EagerValueSpec::of(x)],
        vec![
            EagerProgramOp::Binary {
                left: ValueId(0),
                right: ValueId(0),
                op: Binary::Add,
                overflow: OverflowPolicy::Checked,
            },
            EagerProgramOp::Matmul {
                left: ValueId(1),
                right: ValueId(0),
                overflow: OverflowPolicy::Checked,
            },
            EagerProgramOp::Sum {
                input: ValueId(2),
                axes: vec![1],
                keepdim: false,
                overflow: OverflowPolicy::Checked,
            },
            EagerProgramOp::Reshape {
                input: ValueId(3),
                shape: vec![2, 1],
            },
        ],
        vec![ValueId(1), ValueId(4)],
    )
}
#[test]
fn cpu_half_dag_executes_real_native_kernels() {
    for dtype in [ElementType::F16, ElementType::BF16] {
        let x = make(vec![1., 2., 3., 4.], &[2, 2], dtype);
        let graph = half_graph(&x);
        let out = graph.execute(std::slice::from_ref(&x)).unwrap();
        assert_eq!(out[0].dtype(), dtype);
        assert_eq!(out[1].dtype(), ElementType::F32);
        assert_eq!(out[1].shape(), &[2, 1]);
        assert_eq!(
            out[1].as_dense().unwrap().to_vec_f32().unwrap(),
            vec![34., 74.]
        );
        let mismatch = x
            .to_dtype(ElementType::F32, OverflowPolicy::Checked)
            .unwrap();
        assert!(graph.execute(&[mismatch]).is_err());
    }
}
#[test]
fn graph_admission_guards_wrong_contract_cycles_bounds() {
    let x = make(vec![1., 2.], &[2], ElementType::F32);
    let spec = EagerValueSpec::of(&x);
    let plus = EagerProgramOp::Binary {
        left: ValueId(0),
        right: ValueId(0),
        op: Binary::Add,
        overflow: OverflowPolicy::Checked,
    };
    let wrong = EagerValueSpec {
        shape: vec![1],
        dtype: spec.dtype,
        device: spec.device.clone(),
    };
    assert!(EagerProgram::new(
        vec![spec.clone()],
        vec![EagerProgramNode {
            op: plus.clone(),
            expect: wrong
        }],
        vec![ValueId(1)],
        Default::default()
    )
    .is_err());
    let forward = EagerProgramOp::Cast {
        input: ValueId(1),
        to: ElementType::F32,
        overflow: OverflowPolicy::Checked,
    };
    assert!(EagerProgram::new(
        vec![spec.clone()],
        vec![EagerProgramNode {
            op: forward,
            expect: spec.clone()
        }],
        vec![ValueId(1)],
        Default::default()
    )
    .is_err());
    let limits = EagerProgramLimits {
        max_total_elements: 3,
        ..Default::default()
    };
    assert!(EagerProgram::new(
        vec![spec.clone()],
        vec![EagerProgramNode {
            op: plus.clone(),
            expect: spec.clone()
        }],
        vec![ValueId(1)],
        limits
    )
    .is_err());
    assert!(EagerProgram::new(
        vec![spec.clone()],
        vec![EagerProgramNode {
            op: plus,
            expect: spec.clone()
        }],
        vec![ValueId(2)],
        Default::default()
    )
    .is_err());
    let integer: EagerTensor = aixr_tensor::math::integer::TypedTensor::from_vec(vec![127i8], &[1])
        .unwrap()
        .into();
    let g = compile(
        vec![EagerValueSpec::of(&integer)],
        vec![EagerProgramOp::Binary {
            left: ValueId(0),
            right: ValueId(0),
            op: Binary::Add,
            overflow: OverflowPolicy::Checked,
        }],
        vec![ValueId(0), ValueId(1)],
    );
    assert!(g.execute(std::slice::from_ref(&integer)).is_err());
    assert_eq!(integer.as_i8().unwrap().to_vec().unwrap(), vec![127]);
}
#[test]
fn mixed_cpu_gqa_graph_matches_manual_attention() {
    use aixr_tensor::eager::ProgramAttentionOptions;
    let q = make(vec![0., 0.], &[1, 2, 1, 1], ElementType::F32);
    let k = make(vec![0., 1.], &[1, 1, 2, 1], ElementType::F16);
    let v = make(vec![10., 20.], &[1, 1, 2, 1], ElementType::BF16);
    let g = compile(
        vec![
            EagerValueSpec::of(&q),
            EagerValueSpec::of(&k),
            EagerValueSpec::of(&v),
        ],
        vec![EagerProgramOp::Attention {
            query: ValueId(0),
            key: ValueId(1),
            value: ValueId(2),
            options: ProgramAttentionOptions::default(),
        }],
        vec![ValueId(3)],
    );
    assert_eq!(
        g.execute(&[q, k, v]).unwrap()[0]
            .as_dense()
            .unwrap()
            .to_vec_f32()
            .unwrap(),
        vec![15., 15.]
    );
}
#[cfg(feature = "vulkan")]
#[test]
#[ignore = "requires actual Vulkan driver"]
fn resident_half_dag_gate() {
    use aixr_tensor::vulkan::{AdapterPolicy, VulkanBackend};
    let backend = std::sync::Arc::new(VulkanBackend::new(0, AdapterPolicy::AnyVulkan).unwrap());
    let device = EagerDevice::Vulkan(backend.clone());
    let x = make(vec![1., 2., 3., 4.], &[2, 2], ElementType::F16)
        .to_device(&device)
        .unwrap();
    let g = half_graph(&x);
    let before = backend.stats();
    let result = g.execute(&[x]).unwrap();
    let after = backend.stats();
    assert!(result[0].device().same_context(&device));
    assert!(result[1].device().same_context(&device));
    assert_eq!(before.tensor_upload_bytes, after.tensor_upload_bytes);
    assert_eq!(
        after.download_bytes - before.download_bytes,
        after.validation_download_bytes - before.validation_download_bytes
    );
    assert_eq!(
        result[1]
            .to_device(&EagerDevice::Cpu)
            .unwrap()
            .as_dense()
            .unwrap()
            .to_vec_f32()
            .unwrap(),
        vec![34., 74.]
    );
}
#[cfg(feature = "cuda")]
#[test]
#[ignore = "requires actual CUDA driver"]
fn cuda_dag_gate() {
    use aixr_tensor::cuda::{Limits, Session};
    let session = std::rc::Rc::new(Session::new(0, Limits::default()).unwrap());
    let device = EagerDevice::Cuda(session.clone());
    let x = make(vec![1., 2., 3., 4.], &[2, 2], ElementType::F32);
    let g = compile(
        vec![EagerValueSpec::of(&x)],
        vec![
            EagerProgramOp::Transfer {
                input: ValueId(0),
                to: device.clone(),
            },
            EagerProgramOp::Binary {
                left: ValueId(1),
                right: ValueId(1),
                op: Binary::Add,
                overflow: OverflowPolicy::Checked,
            },
            EagerProgramOp::Matmul {
                left: ValueId(2),
                right: ValueId(1),
                overflow: OverflowPolicy::Checked,
            },
            EagerProgramOp::Transfer {
                input: ValueId(3),
                to: EagerDevice::Cpu,
            },
        ],
        vec![ValueId(3), ValueId(4)],
    );
    let before = session.dispatches();
    let result = g.execute(&[x]).unwrap();
    assert_eq!(session.dispatches() - before, 2);
    assert!(result[0].device().same_context(&device));
    assert_eq!(
        result[1].as_dense().unwrap().to_vec_f32().unwrap(),
        vec![14., 20., 30., 44.]
    );
}

#[cfg(feature = "cuda")]
#[test]
#[ignore = "requires actual CUDA driver"]
fn cuda_gqa_program_and_explicit_positions_gate() {
    use aixr_tensor::cuda::{Limits, Session};
    use aixr_tensor::eager::{EagerAttentionOptions, ProgramAttentionOptions};
    let b = std::rc::Rc::new(Session::new(0, Limits::default()).unwrap());
    let device = EagerDevice::Cuda(b.clone());
    let q = make(vec![0., 0.], &[1, 2, 1, 1], ElementType::F32)
        .to_device(&device)
        .unwrap();
    let k = make(vec![0., 1.], &[1, 1, 2, 1], ElementType::F32)
        .to_device(&device)
        .unwrap();
    let v = make(vec![10., 20.], &[1, 1, 2, 1], ElementType::F32)
        .to_device(&device)
        .unwrap();
    let g = compile(
        vec![
            EagerValueSpec::of(&q),
            EagerValueSpec::of(&k),
            EagerValueSpec::of(&v),
        ],
        vec![EagerProgramOp::Attention {
            query: ValueId(0),
            key: ValueId(1),
            value: ValueId(2),
            options: ProgramAttentionOptions::default(),
        }],
        vec![ValueId(3)],
    );
    let y = g
        .execute(&[q.clone(), k.clone(), v.clone()])
        .unwrap()
        .remove(0);
    assert!(y.device().same_context(&device));
    assert_eq!(
        y.to_device(&EagerDevice::Cpu)
            .unwrap()
            .as_dense()
            .unwrap()
            .to_vec_f32()
            .unwrap(),
        vec![15., 15.]
    );
    let causal = EagerAttentionOptions {
        causal: true,
        ..Default::default()
    };
    let y = q
        .attention_cuda_positions(&k, &v, causal, 0, 1, 1000)
        .unwrap();
    assert_eq!(
        y.to_device(&EagerDevice::Cpu)
            .unwrap()
            .as_dense()
            .unwrap()
            .to_vec_f32()
            .unwrap(),
        vec![0., 0.]
    );
    assert!(q
        .attention(
            &k,
            &v,
            EagerAttentionOptions {
                mask: Some(&[true, false]),
                ..Default::default()
            }
        )
        .is_err());
}
