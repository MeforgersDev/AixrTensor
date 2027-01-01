use aixr_opt::block_search::*;
use aixr_typed_graph as t;
use std::collections::BTreeSet;
fn s(x: &str) -> String {
    x.into()
}
fn unary(id: &str, source: &str, op: t::FloatUnary) -> t::Node {
    t::Node {
        id: s(id),
        inputs: vec![s(source)],
        op: t::Op::FloatUnary { op },
    }
}
fn bin(id: &str, a: &str, b: &str, op: t::Binary) -> t::Node {
    t::Node {
        id: s(id),
        inputs: vec![s(a), s(b)],
        op: t::Op::FloatBinary { op },
    }
}
fn graph(n: usize) -> t::Graph {
    t::Graph {
        version: 1,
        inputs: vec![t::Input {
            id: s("x"),
            shape: vec![n],
            dtype: t::DType::F64,
            constant: None,
        }],
        nodes: vec![
            unary("a", "x", t::FloatUnary::Neg),
            unary("b", "a", t::FloatUnary::Abs),
            unary("c", "b", t::FloatUnary::Neg),
            bin("d", "a", "c", t::Binary::Add),
            unary("e", "d", t::FloatUnary::Abs),
            t::Node {
                id: s("guard"),
                inputs: vec![s("e")],
                op: t::Op::FloatAssertFinite,
            },
            unary("g", "guard", t::FloatUnary::Neg),
            unary("h", "g", t::FloatUnary::Neg),
            unary("i", "h", t::FloatUnary::Abs),
            unary("j", "i", t::FloatUnary::Neg),
        ],
        outputs: vec![s("j")],
    }
}
fn val(r: &t::TensorSet) -> Vec<u64> {
    let t::Data::F64(v) = &r["j"].data else {
        panic!()
    };
    v.iter().map(|v| v.value().to_bits()).collect()
}
#[test]
fn alternate_candidates_cycles_holes_and_resumable_tail() {
    let mut exact = 0;
    let mut cycle = 0;
    let mut reductions = 0;
    for size in [1, 3, 7, 16, 31, 64] {
        let source = graph(size);
        let input: Vec<_> = (0..size).map(|x| (x as f64 - 3.) / 2.).collect();
        let feeds = [(
            s("x"),
            t::Literal {
                shape: vec![size],
                data: t::Data::F64(
                    input
                        .iter()
                        .map(|&x| t::FloatScalar::from_value(x))
                        .collect(),
                ),
            },
        )]
        .into_iter()
        .collect();
        let native = t::execute(&source, &feeds, &Default::default()).unwrap();
        let expected = input
            .iter()
            .map(|x| -(-x - x.abs()).abs())
            .map(f64::to_bits)
            .collect::<Vec<_>>();
        assert_eq!(val(&native.outputs), expected);
        for strategy in [Strategy::Forward, Strategy::Reverse, Strategy::Beam] {
            let plan = search(
                &source,
                8,
                strategy,
                SearchLimits {
                    max_candidates: 128,
                    ..Default::default()
                },
            )
            .unwrap();
            let initial = plan.blocks().cloned().collect::<Vec<_>>();
            assert!(
                initial
                    .iter()
                    .any(|b| b.coverage == Coverage::InteriorUnresolved
                        && b.nodes == vec![s("guard")])
            );
            assert_eq!(
                initial
                    .iter()
                    .filter(|b| b.coverage == Coverage::Tail)
                    .count(),
                2
            );
            assert!(plan.execute(&feeds, true).is_err());
            let resumed = plan.resume(10, strategy).unwrap();
            for b in initial.iter().filter(|b| b.coverage != Coverage::Tail) {
                assert!(resumed.blocks().any(|x| x == b));
            }
            assert!(resumed.execute(&feeds, false).is_err());
            let actual = resumed.execute(&feeds, true).unwrap();
            assert_eq!(val(&actual.outputs), expected);
            assert_eq!(actual.native_dispatches, resumed.evidence.chosen.dispatches);
            assert!(actual.native_dispatches < source.nodes.len());
            exact += size;
            reductions += source.nodes.len() - actual.native_dispatches;
            cycle += plan.evidence.rejected_cycle + resumed.evidence.rejected_cycle;
            // Check producer/read/free ordering of actual boundary values.
            let mut live = BTreeSet::from([s("x")]);
            for e in actual.events {
                match e {
                    ExecutionEvent::Read { value, .. } => assert!(live.contains(&value)),
                    ExecutionEvent::Produce { value, .. } => assert!(live.insert(value)),
                    ExecutionEvent::Release { value, .. } => assert!(live.remove(&value)),
                    ExecutionEvent::Complete { .. } => {}
                }
            }
            assert_eq!(live, BTreeSet::from([s("j")]));
        }
    }
    assert!(cycle > 0);
    println!("alternative fusion exact {exact} outputs, rejected {cycle} cyclic merges, saved {reductions} native dispatches");
}
#[test]
fn explicit_strategy_boundary_metrics_and_guard_failure() {
    let source = graph(64);
    let input = [(
        s("x"),
        t::Literal {
            shape: vec![64],
            data: t::Data::F64(vec![t::FloatScalar::from_value(2.); 64]),
        },
    )]
    .into_iter()
    .collect();
    let mut metrics = vec![];
    for strategy in [Strategy::Forward, Strategy::Reverse, Strategy::Beam] {
        let p = search(
            &source,
            10,
            strategy,
            SearchLimits {
                max_candidates: 128,
                ..Default::default()
            },
        )
        .unwrap();
        let run = p.execute(&input, true).unwrap();
        metrics.push((
            strategy,
            run.native_dispatches,
            run.native_new_backing_bytes,
            run.peak_boundary_live_bytes,
            p.evidence.rejected_cycle,
        ));
    }
    println!("actual same-input strategies {metrics:?}");
    let bad = [(
        s("x"),
        t::Literal {
            shape: vec![64],
            data: t::Data::F64(vec![t::FloatScalar::from_value(f64::NAN); 64]),
        },
    )]
    .into_iter()
    .collect();
    assert!(search(&source, 10, Strategy::Beam, Default::default())
        .unwrap()
        .execute(&bad, true)
        .is_err());
    assert!(search(&source, 11, Strategy::Beam, Default::default()).is_err());
    assert!(search(
        &source,
        10,
        Strategy::Beam,
        SearchLimits {
            max_boundary_bytes: 1,
            ..Default::default()
        }
    )
    .is_err());
}

#[test]
fn manual_quotient_cycle_and_actual_strategy_calibration() {
    let source = graph(128);
    let mut candidate = source
        .nodes
        .iter()
        .map(|n| vec![n.id.clone()])
        .collect::<Vec<_>>();
    candidate.remove(3);
    candidate[0].push(s("d")); // a -> b -> c -> d and a -> d
    assert!(
        verify_partition(&source, 10, &candidate, &Default::default())
            .unwrap_err()
            .to_string()
            .contains("cyclic")
    );
    let good = source
        .nodes
        .iter()
        .map(|n| vec![n.id.clone()])
        .collect::<Vec<_>>();
    assert_eq!(
        verify_partition(&source, 10, &good, &Default::default())
            .unwrap()
            .len(),
        10
    );
    let inputs = [(
        s("x"),
        t::Literal {
            shape: vec![128],
            data: t::Data::F64(
                (0..128)
                    .map(|x| t::FloatScalar::from_value(x as f64 - 64.))
                    .collect(),
            ),
        },
    )]
    .into_iter()
    .collect();
    let native = t::execute(&source, &inputs, &Default::default()).unwrap();
    let mut samples = vec![];
    for strategy in [Strategy::Forward, Strategy::Reverse, Strategy::Beam] {
        let p = search(
            &source,
            10,
            strategy,
            SearchLimits {
                max_nodes_per_block: 3,
                max_candidates: 256,
                ..Default::default()
            },
        )
        .unwrap();
        let candidate_costs = p
            .evidence
            .candidate_costs
            .iter()
            .map(|c| (c.dispatches, c.boundary_bytes, c.blocks))
            .collect::<BTreeSet<_>>();
        assert!(candidate_costs.len() > 1);
        let _ = p.execute(&inputs, true).unwrap();
        let mut ns = vec![];
        for _ in 0..7 {
            let start = std::time::Instant::now();
            let report = p.execute(&inputs, true).unwrap();
            ns.push(start.elapsed().as_nanos());
            assert_eq!(val(&report.outputs), val(&native.outputs));
        }
        let mut sorted = ns.clone();
        sorted.sort_unstable();
        samples.push((
            strategy,
            p.evidence.chosen.clone(),
            candidate_costs.len(),
            ns,
            sorted[3],
        ));
    }
    println!("same-input actual native candidate calibration (raw ns, host scheduling variable): {samples:?}");
}
