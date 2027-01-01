#![cfg(feature = "vulkan")]
use aixr_typed_graph::*;
use aixr_vulkan::{enumerate_devices, AdapterPolicy, VulkanBackend};
fn backend() -> VulkanBackend {
    let d = enumerate_devices().unwrap().remove(0);
    VulkanBackend::new_expected_uuid(d.index, d.uuid, AdapterPolicy::AnyVulkan).unwrap()
}
fn data(v: &[f32]) -> Data {
    Data::F32(
        v.iter()
            .map(|x| FloatScalar::from_value(f64::from(*x)))
            .collect(),
    )
}
fn input(id: &str, s: &[usize]) -> Input {
    Input {
        id: id.into(),
        shape: s.to_vec(),
        dtype: DType::F32,
        constant: None,
    }
}
fn node(id: &str, op: Op, args: &[&str]) -> Node {
    Node {
        id: id.into(),
        op,
        inputs: args.iter().map(|a| (*a).into()).collect(),
    }
}
fn bin(op: Binary) -> Op {
    Op::FloatBinary { op }
}
fn uni(op: FloatUnary) -> Op {
    Op::FloatUnary { op }
}
fn vals(r: &TypedVulkanReport, id: &str) -> Vec<f64> {
    match &r.outputs[id].data {
        Data::F32(x) => x.iter().map(|v| v.value()).collect(),
        _ => panic!(),
    }
}
#[test]
#[ignore = "actual Vulkan ICD"]
fn compile_fused_broadcast_dag_and_preserve_observed_branches() {
    let gpu = backend();
    let mut checked = 0;
    let mut saved = 0;
    for (m, n) in [(1usize, 1usize), (2, 7), (3, 65), (5, 129), (7, 31)] {
        let x = (0..m * n)
            .map(|i| ((i * 37 % 47) as f32 - 23.) / 9.)
            .collect::<Vec<_>>();
        let y = (0..n)
            .map(|i| ((i * 7 % 19) as f32 - 9.) / 11.)
            .collect::<Vec<_>>();
        let z = (0..m).map(|i| 0.25 + i as f32 / 7.).collect::<Vec<_>>();
        let mut g = Graph {
            version: 1,
            inputs: vec![
                input("X", &[m, n]),
                input("Y", &[1, n]),
                input("Z", &[m, 1]),
            ],
            nodes: vec![
                node("A", bin(Binary::Add), &["X", "Y"]),
                node("B", uni(FloatUnary::Tanh), &["A"]),
                node("C", bin(Binary::Mul), &["B", "Z"]),
                node("D", bin(Binary::Sub), &["C", "A"]), // internal fanout
                node("E", uni(FloatUnary::Abs), &["D"]),
                node("F", uni(FloatUnary::Sigmoid), &["E"]),
            ],
            outputs: vec!["F".into()],
        };
        let feeds = TensorSet::from([
            (
                "X".into(),
                Literal {
                    shape: vec![m, n],
                    data: data(&x),
                },
            ),
            (
                "Y".into(),
                Literal {
                    shape: vec![1, n],
                    data: data(&y),
                },
            ),
            (
                "Z".into(),
                Literal {
                    shape: vec![m, 1],
                    data: data(&z),
                },
            ),
        ]);
        let l = Limits::default();
        for observed in [false, true] {
            if observed {
                g.outputs.push("A".into());
            }
            let v = validate(&g, &l).unwrap();
            let plain = execute_vulkan_validated(&v, &feeds, &gpu, 1 << 24).unwrap();
            let (fused, report) = execute_vulkan_fused_validated(
                &v,
                &feeds,
                &gpu,
                1 << 24,
                &CancellationToken::new(),
            )
            .unwrap();
            assert!(!fused.fallback_used);
            assert!(report.fused_groups > 0);
            assert_eq!(report.fused_nodes + report.ordinary_nodes, g.nodes.len());
            if !observed {
                assert_eq!(report.fused_groups, 1);
                assert_eq!(report.fused_nodes, 6);
                assert_eq!(fused.stats.dispatches, 1);
            }
            assert!(fused.stats.dispatches < plain.stats.dispatches);
            saved += plain.stats.dispatches - fused.stats.dispatches;
            for id in &g.outputs {
                let a = vals(&plain, id);
                let b = vals(&fused, id);
                assert_eq!(a, b, "strict separate-kernel parity {id}");
            }
            for (i, v) in vals(&fused, "F").into_iter().enumerate() {
                let a = x[i] + y[i % n];
                let c = a.tanh() * z[i / n];
                let want = 1. / (1. + (-(c - a).abs()).exp());
                assert!((v - f64::from(want)).abs() < 2e-6);
                checked += 1;
            }
        }
        let v = validate(&g, &l).unwrap();
        let cancel = CancellationToken::new();
        cancel.cancel();
        let before = gpu.stats();
        assert!(execute_vulkan_fused_validated(&v, &feeds, &gpu, 1 << 24, &cancel).is_err());
        assert_eq!(gpu.stats(), before);
    }
    println!("Compiled fusion {checked} independent scalar results, {saved} avoided actual dispatches, exact native unfused parity.");
}
