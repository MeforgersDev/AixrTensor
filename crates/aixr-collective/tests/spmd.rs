use aixr_collective::{spmd::*, Limits};
use aixr_core::{DType, Tensor};
use std::time::Duration;

fn spec(shape: &[usize], p: Vec<Option<usize>>) -> Spec {
    Spec {
        global_shape: shape.to_vec(),
        dtype: DType::F64,
        placement: Placement(p),
    }
}
fn matrix(m: usize, n: usize, seed: usize) -> Tensor {
    Tensor::from_f64(
        (0..m * n)
            .map(|i| ((i * 17 + seed) % 31) as f64 - 15.)
            .collect(),
        &[m, n],
    )
    .unwrap()
}
fn matmul_oracle(a: &Tensor, b: &Tensor) -> Tensor {
    let (m, k, n) = (a.shape()[0], a.shape()[1], b.shape()[1]);
    let aa = a.to_vec_f64().unwrap();
    let bb = b.to_vec_f64().unwrap();
    let mut out = vec![0.; m * n];
    for i in 0..m {
        for j in 0..n {
            for c in 0..k {
                out[i * n + j] += aa[i * k + c] * bb[c * n + j];
            }
        }
    }
    Tensor::from_f64(out, &[m, n]).unwrap()
}
fn check(program: &Program, globals: &[Tensor], expected: &[Tensor]) -> Vec<RankOutput> {
    let local = program.shard_inputs(globals).unwrap();
    let results = program
        .execute(local, Limits::default(), Duration::from_secs(5))
        .unwrap();
    assert_eq!(results.len(), program.mesh().world_size());
    for (r, rank) in results.iter().enumerate() {
        for ((actual, &v), global) in rank.tensors.iter().zip(program.outputs()).zip(expected) {
            let want = program.specs()[v.index()]
                .shard(program.mesh(), global, r)
                .unwrap();
            assert_eq!(actual.shape(), want.shape());
            assert_eq!(actual.to_vec_f64().unwrap(), want.to_vec_f64().unwrap());
        }
    }
    results
}

#[test]
fn native_2x2_contract_m_and_k_then_reshard() {
    let mesh = Mesh::new(&[2, 2]).unwrap();
    let a = matrix(6, 8, 1);
    let b = matrix(8, 10, 2);
    let full = matmul_oracle(&a, &b);
    let mut c = Compiler::new(
        mesh,
        vec![
            spec(&[6, 8], vec![Some(0), Some(1)]),
            spec(&[8, 10], vec![None, Some(0)]),
        ],
        CompileLimits::default(),
    )
    .unwrap();
    let z = c
        .matmul(
            c.input(0).unwrap(),
            c.input(1).unwrap(),
            Placement(vec![Some(0), None]),
        )
        .unwrap();
    let trans = c.reshard(z, Placement(vec![Some(1), Some(0)])).unwrap();
    let replicated = c.reshard(trans, Placement(vec![None, None])).unwrap();
    let p = c.finish(vec![z, trans, replicated]).unwrap();
    assert!(matches!(p.instructions()[0], Instruction::Matmul { .. }));
    assert!(matches!(
        p.instructions()[1],
        Instruction::SumReduce { mesh_axis: 1, .. }
    ));
    let results = check(&p, &[a, b], &[full.clone(), full.clone(), full]);
    for r in results {
        // Partial product [3,10]: reduce 240/240 bytes.
        // Swap M→N: gather [6,10] (240/480), slice N and M.
        // final replication: gather [3,10] (120/240), then [6,10] (240/480).
        assert_eq!(
            r.metrics,
            RankMetrics {
                collectives: 4,
                gathers: 3,
                reductions: 1,
                submitted_bytes: 840,
                received_bytes: 1440
            }
        );
    }
}
#[test]
fn native_mesh_all_layout_combinations() {
    let mut cases = 0;
    let mut checked = 0;
    for shape in [[2, 2], [2, 3], [3, 2]] {
        let mesh = Mesh::new(&shape).unwrap();
        let (m, k, n) = (12, 12, 12);
        let a = matrix(m, k, 3);
        let b = matrix(k, n, 5);
        let expect = matmul_oracle(&a, &b);
        let layouts = [
            vec![None, None],
            vec![Some(0), None],
            vec![None, Some(1)],
            vec![Some(1), Some(0)],
            vec![Some(0), Some(1)],
        ];
        for (i, la) in layouts.iter().enumerate() {
            for (j, lb) in layouts.iter().enumerate() {
                let target = Placement(layouts[(i + j) % layouts.len()].clone());
                let mut c = Compiler::new(
                    mesh.clone(),
                    vec![spec(&[m, k], la.clone()), spec(&[k, n], lb.clone())],
                    CompileLimits::default(),
                )
                .unwrap();
                let v = c
                    .matmul(c.input(0).unwrap(), c.input(1).unwrap(), target)
                    .unwrap();
                let r = c.reshard(v, Placement::replicated(&mesh)).unwrap();
                let p = c.finish(vec![r]).unwrap();
                let got = check(&p, &[a.clone(), b.clone()], std::slice::from_ref(&expect));
                checked += got.len() * m * n;
                cases += 1;
            }
        }
    }
    assert_eq!(cases, 75);
    println!("native mesh contractions: {cases} plans / {checked} exact F64 values");
}
#[test]
fn elementwise_mixed_layout_reshard_budget_and_bad_rank() {
    let mesh = Mesh::new(&[2, 2]).unwrap();
    let a = matrix(4, 6, 11);
    let b = matrix(4, 6, 15);
    let want = Tensor::from_f64(
        a.to_vec_f64()
            .unwrap()
            .iter()
            .zip(b.to_vec_f64().unwrap())
            .map(|(x, y)| x * y)
            .collect(),
        &[4, 6],
    )
    .unwrap();
    let s1 = spec(&[4, 6], vec![Some(0), Some(1)]);
    let s2 = spec(&[4, 6], vec![Some(1), None]);
    let mut c = Compiler::new(
        mesh.clone(),
        vec![s1.clone(), s2.clone()],
        CompileLimits::default(),
    )
    .unwrap();
    assert!(c
        .reshard(c.input(0).unwrap(), Placement(vec![Some(0), Some(0)]))
        .is_err());
    assert!(c.input(2).is_err());
    let foreign = Compiler::new(mesh.clone(), vec![s1.clone()], CompileLimits::default()).unwrap();
    assert!(c
        .reshard(foreign.input(0).unwrap(), Placement(vec![None, None]))
        .is_err());
    let v = c
        .binary(
            Binary::Mul,
            c.input(0).unwrap(),
            c.input(1).unwrap(),
            Placement(vec![None, Some(0)]),
        )
        .unwrap();
    let p = c.finish(vec![v]).unwrap();
    let got = check(&p, &[a.clone(), b.clone()], std::slice::from_ref(&want));
    assert!(got.iter().all(|r| r.metrics.gathers > 0));
    let mut local = p.shard_inputs(&[a, b]).unwrap();
    local[0][0] = Tensor::from_f64(vec![0.], &[1]).unwrap();
    assert!(p
        .execute(local, Limits::default(), Duration::from_secs(1))
        .is_err());
    let mut small = Compiler::new(
        mesh,
        vec![s1, s2],
        CompileLimits {
            max_values: 3,
            ..Default::default()
        },
    )
    .unwrap();
    assert!(small
        .binary(
            Binary::Add,
            small.input(0).unwrap(),
            small.input(1).unwrap(),
            Placement(vec![None, None])
        )
        .is_err());
    assert!(small.input(2).is_err());
    let input = small.input(0).unwrap();
    assert!(small.finish(vec![input]).unwrap().instructions().is_empty());
}
