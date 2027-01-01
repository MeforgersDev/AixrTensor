use aixr_opt::region_memory::*;
use std::collections::BTreeMap;
fn s(v: &str) -> String {
    v.into()
}
fn ids(v: &[&str]) -> Vec<String> {
    v.iter().map(|x| s(x)).collect()
}
fn view(offset: usize, stride: i64, count: usize) -> View {
    View {
        shape: vec![count],
        strides: vec![stride],
        offset,
    }
}
fn write(id: &str, base: &str, v: View, delta: i64) -> Op {
    let n = v.shape[0];
    Op::Write {
        id: s(id),
        base: s(base),
        view: v,
        update: Update::CheckedAdd(vec![delta; n]),
    }
}
fn read(id: &str, version: &str, view: View) -> Op {
    Op::Read {
        id: s(id),
        version: s(version),
        view,
    }
}
fn module(ops: Vec<Op>, yields: &[&str], n: usize) -> Module {
    Module {
        entry: s("main"),
        regions: [(
            s("main"),
            Region {
                args: ids(&["x"]),
                ops,
                yields: ids(yields),
            },
        )]
        .into_iter()
        .collect(),
        inputs: [(s("x"), n)].into_iter().collect(),
        conditions: vec![],
    }
}
fn run(m: &Module, x: &[i64]) -> (RunReport, RunReport) {
    let p = compile(m, Default::default()).unwrap();
    let i = [(s("x"), x.to_vec())].into_iter().collect();
    let a = p.run(&i, &BTreeMap::new(), false).unwrap();
    let b = p.run(&i, &BTreeMap::new(), true).unwrap();
    (a, b)
}
#[test]
fn exact_global_alias_hazards_and_proven_disjoint() {
    let mut compared = 0;
    let mut copy = 0;
    let mut reuse = 0;
    for len in 1usize..=20 {
        for seed in 0..80 {
            let start = seed % len;
            let end = (3 * seed + 1) % len;
            let count = (len - start).div_ceil(2);
            let count2 = end / 2 + 1;
            let av = view(start, 2, count);
            let bv = view(end, -2, count2);
            let mut initial = vec![];
            for j in 0..len {
                initial.push(j as i64 - 10);
            }
            let mut oracle = initial.clone();
            for j in 0..count {
                oracle[start + 2 * j] += 7;
            }
            let expect_read = (0..count2)
                .map(|j| initial[end - 2 * j])
                .collect::<Vec<_>>();
            let expected_copy =
                (0..count).any(|i| (0..count2).any(|j| start + 2 * i == end - 2 * j));
            let m = module(
                vec![write("y", "x", av, 7), read("old", "x", bv)],
                &["y"],
                len,
            );
            let (a, b) = run(&m, &initial);
            assert_eq!(a.outputs, b.outputs);
            assert_eq!(a.outputs[0], oracle);
            assert_eq!(a.reads[0].values, expect_read);
            assert_eq!(a.reads[0].values, b.reads[0].values);
            assert_eq!(a.decisions[0].new_backing, expected_copy);
            assert_eq!(
                a.decisions[0].copied_bytes,
                if expected_copy { (len - count) * 8 } else { 0 }
            );
            assert_eq!(a.actual_backing_allocations, 1 + usize::from(expected_copy));
            assert_eq!(a.destructive_reuses, usize::from(!expected_copy));
            assert_eq!(a.pointer_identity_checks, 1);
            assert_eq!(
                a.decisions[0].backing == a.decisions[0].base_backing,
                !expected_copy
            );
            compared += len + count2;
            copy += usize::from(expected_copy);
            reuse += usize::from(!expected_copy);
        }
    }
    println!("global byte occupancy oracle: {compared} exact values, {copy} required copies / {reuse} destructive safe reuses");
}
#[test]
fn descendant_demand_and_parallel_independence() {
    // y is disjoint from x's direct read, but z later inherits the old x cell.
    let m = module(
        vec![
            write("y", "x", view(0, 1, 1), 7),
            write("z", "x", view(2, 1, 1), 9),
            read("yread", "y", view(0, 1, 1)),
        ],
        &["y", "z"],
        4,
    );
    let (a, b) = run(&m, &[1, 2, 3, 4]);
    assert_eq!(a.outputs, b.outputs);
    assert_eq!(a.outputs, vec![vec![8, 2, 3, 4], vec![1, 2, 12, 4]]);
    assert_eq!(a.copied_bytes, 24);
    let mut m = module(
        vec![
            Op::Parallel {
                id: s("fork"),
                left: s("left"),
                right: s("right"),
                args: ids(&["x"]),
                left_results: ids(&["l"]),
                right_results: ids(&["r"]),
            },
            read("lread", "l", View::contiguous(4)),
            read("rread", "r", View::contiguous(4)),
        ],
        &["l", "r"],
        4,
    );
    m.regions.insert(
        s("left"),
        Region {
            args: ids(&["arg"]),
            ops: vec![write("a", "arg", view(1, 1, 2), 10)],
            yields: ids(&["a"]),
        },
    );
    m.regions.insert(
        s("right"),
        Region {
            args: ids(&["arg"]),
            ops: vec![write("b", "arg", view(2, 1, 2), 20)],
            yields: ids(&["b"]),
        },
    );
    let (a, b) = run(&m, &[1, 2, 3, 4]);
    assert_eq!(a.outputs, b.outputs);
    assert_eq!(a.outputs, vec![vec![1, 12, 13, 4], vec![1, 2, 23, 24]]);
    assert_ne!(a.output_backings[0], a.output_backings[1]);
    assert_eq!(a.reads[0].reaching[1].context, "entry/fork/left");
    assert_eq!(a.reads[1].reaching[2].context, "entry/fork/right");
}
#[test]
fn interprocedural_dynamic_phi_and_exact_reaching_defs() {
    let mut m = module(
        vec![
            Op::Call {
                id: s("first"),
                callee: s("bump"),
                args: ids(&["x"]),
                results: ids(&["y"]),
            },
            Op::If {
                id: s("choose"),
                condition: s("flag"),
                yes: s("yes"),
                no: s("no"),
                args: ids(&["y"]),
                results: ids(&["z"]),
            },
            read("snapshot", "z", View::contiguous(4)),
            Op::CheckedWrite {
                id: s("final"),
                base: s("z"),
                expected: s("x"),
                view: view(3, 1, 1),
                update: Update::Set(vec![99]),
            },
            Op::Call {
                id: s("second"),
                callee: s("bump"),
                args: ids(&["final"]),
                results: ids(&["result"]),
            },
        ],
        &["y", "z", "result"],
        4,
    );
    m.conditions = ids(&["flag"]);
    m.regions.insert(
        s("bump"),
        Region {
            args: ids(&["arg"]),
            ops: vec![write("inc", "arg", view(0, 1, 1), 1)],
            yields: ids(&["inc"]),
        },
    );
    m.regions.insert(
        s("yes"),
        Region {
            args: ids(&["arg"]),
            ops: vec![write("yesinc", "arg", view(1, 1, 1), 5)],
            yields: ids(&["yesinc"]),
        },
    );
    m.regions.insert(
        s("no"),
        Region {
            args: ids(&["arg"]),
            ops: vec![write("noinc", "arg", view(2, 1, 1), 9)],
            yields: ids(&["noinc"]),
        },
    );
    let p = compile(&m, Default::default()).unwrap();
    assert_eq!(p.path_count(), 2);
    let summaries = p.path_summaries().collect::<Vec<_>>();
    assert_eq!(summaries.len(), 2);
    for (flags, calls, phis) in summaries {
        let first = calls.iter().find(|c| c.context == "entry/first").unwrap();
        let second = calls.iter().find(|c| c.context == "entry/second").unwrap();
        assert_eq!(first.callee, second.callee);
        assert_eq!(first.ordered_accesses[0].reaching[0].operation, "x");
        assert_eq!(
            second.ordered_accesses[0].reaching[0].context,
            "entry/first"
        );
        let outer = calls.iter().find(|c| c.context == "entry").unwrap();
        assert_eq!(outer.ordered_accesses.len(), 5);
        assert_eq!(phis[0].selected_arm, flags[0]);
    }
    for flag in [false, true] {
        let data = [(s("x"), vec![1, 2, 3, 4])].into_iter().collect();
        let flags = [(s("flag"), flag)].into_iter().collect();
        let a = p.run(&data, &flags, false).unwrap();
        let b = p.run(&data, &flags, true).unwrap();
        assert_eq!(a.outputs, b.outputs);
        assert_eq!(a.native_add_invocations, 3);
        let z = if flag {
            vec![2, 7, 3, 4]
        } else {
            vec![2, 2, 12, 4]
        };
        assert_eq!(a.outputs[1], z);
        let mut expected = z.clone();
        expected[0] += 1;
        expected[3] = 99;
        assert_eq!(a.outputs[2], expected);
        let r = &a.reads[0];
        assert_eq!(r.reaching[0].context, "entry/first");
        assert_eq!(
            r.reaching[if flag { 1 } else { 2 }].context,
            if flag {
                "entry/choose/yes"
            } else {
                "entry/choose/no"
            }
        );
        assert_eq!(a.phis[0].selected_arm, flag);
        assert_eq!(a.phis[0].selected_definitions[0], r.reaching);
        assert_eq!(a.decisions.last().unwrap().context, "entry/second");
    }
    // Reject a stale overlapping version, even if only one of two possible
    // arms conflicts. This is a static module compile gate.
    let Op::CheckedWrite { view: v, .. } = &mut m.regions.get_mut("main").unwrap().ops[3] else {
        panic!()
    };
    *v = view(1, 1, 1);
    assert!(compile(&m, Default::default()).is_err());
}
#[test]
fn checked_native_failure_is_atomic_and_admission_limits() {
    let m = module(vec![write("y", "x", view(0, 1, 1), 1)], &["y"], 2);
    let p = compile(&m, Default::default()).unwrap();
    let bad = [(s("x"), vec![i64::MAX, 0])].into_iter().collect();
    assert!(p.run(&bad, &BTreeMap::new(), false).is_err());
    let good = [(s("x"), vec![9, 8])].into_iter().collect();
    assert_eq!(
        p.run(&good, &BTreeMap::new(), false).unwrap().outputs,
        vec![vec![10, 8]]
    );
    assert!(compile(
        &m,
        Limits {
            max_proof_entries: 1,
            ..Default::default()
        }
    )
    .is_err());
    assert!(compile(
        &m,
        Limits {
            max_owned_bytes: 1,
            ..Default::default()
        }
    )
    .is_err());
    let recursive = module(
        vec![Op::Call {
            id: s("self"),
            callee: s("main"),
            args: ids(&["x"]),
            results: ids(&["r"]),
        }],
        &["r"],
        2,
    );
    assert!(compile(&recursive, Default::default()).is_err());
    let bad_view = module(vec![write("y", "x", view(0, 0, 2), 1)], &["y"], 2);
    assert!(compile(&bad_view, Default::default()).is_err());
}

#[test]
fn randomized_mutable_ssa_against_full_copy_independent_oracle() {
    let mut state = 0x91de_46ba_c890_a24du64;
    let mut random = || {
        state = state
            .wrapping_mul(6364136223846793005)
            .wrapping_add(1442695040888963407);
        (state >> 32) as usize
    };
    let mut scalar_checks = 0;
    let mut native_invocations = 0;
    let mut actual_copy = 0;
    let mut full_copy = 0;
    for case in 0..400 {
        let extent = 2 + random() % 31;
        let initial = (0..extent).map(|i| i as i64 - 13).collect::<Vec<_>>();
        let mut oracle = vec![initial.clone()];
        let mut expected_reads = vec![];
        let mut ops = vec![];
        let mut names = vec![s("x")];
        for step in 0..24 {
            let base = random() % names.len();
            let stride = 1 + random() % 3;
            let start = random() % extent;
            let reverse = random() % 2 == 0;
            let max = if reverse {
                start / stride + 1
            } else {
                (extent - start).div_ceil(stride)
            };
            let count = 1 + random() % max;
            let addresses = (0..count)
                .map(|i| {
                    if reverse {
                        start - i * stride
                    } else {
                        start + i * stride
                    }
                })
                .collect::<Vec<_>>();
            let region = view(
                start,
                if reverse {
                    -(stride as i64)
                } else {
                    stride as i64
                },
                count,
            );
            if step % 4 == 0 {
                let id = format!("r{step}");
                ops.push(read(&id, &names[base], region));
                expected_reads.push(
                    addresses
                        .iter()
                        .map(|i| oracle[base][*i])
                        .collect::<Vec<_>>(),
                );
            } else {
                let id = format!("v{step}");
                let delta = (random() % 41) as i64 - 20;
                let mut expected = oracle[base].clone();
                for &i in &addresses {
                    expected[i] += delta;
                }
                ops.push(write(&id, &names[base], region, delta));
                oracle.push(expected);
                names.push(id);
            }
        }
        let selected = (0..1 + case % 5)
            .map(|_| random() % names.len())
            .collect::<Vec<_>>();
        let yields = selected
            .iter()
            .map(|i| names[*i].as_str())
            .collect::<Vec<_>>();
        let m = module(ops, &yields, extent);
        let (actual, copy) = run(&m, &initial);
        assert_eq!(actual.outputs, copy.outputs);
        for (i, &v) in selected.iter().enumerate() {
            assert_eq!(actual.outputs[i], oracle[v]);
            scalar_checks += extent;
        }
        for (r, expected) in actual.reads.iter().zip(expected_reads) {
            scalar_checks += expected.len();
            assert_eq!(r.values, expected);
        }
        assert_eq!(actual.native_add_invocations, 18);
        assert_eq!(actual.pointer_identity_checks, 18);
        assert_eq!(
            actual.actual_backing_allocations + actual.destructive_reuses,
            19
        );
        native_invocations += actual.native_add_invocations;
        actual_copy += actual.copied_bytes;
        full_copy += copy.copied_bytes;
    }
    assert!(actual_copy < full_copy);
    println!("multi-version independent oracle {scalar_checks} exact values, {native_invocations} native adds, copied {actual_copy} vs full-copy {full_copy} bytes");
}

#[test]
fn multidimensional_affine_sparse_copy_and_budget_caps() {
    let mut exact = 0;
    let mut copied = 0;
    let mut allocations = 0;
    for rows in 2..9usize {
        for cols in 2..11usize {
            for reverse in [false, true] {
                let extent = rows * cols;
                let init = (0..extent).map(|i| i as i64).collect::<Vec<_>>();
                let rs = rows.div_ceil(2);
                let cs = cols.div_ceil(2);
                let offset = if reverse {
                    (rs - 1) * cols * 2 + (cs - 1) * 2
                } else {
                    0
                };
                let w = View {
                    shape: vec![rs, cs],
                    strides: vec![
                        if reverse {
                            -(cols as i64) * 2
                        } else {
                            cols as i64 * 2
                        },
                        if reverse { -2 } else { 2 },
                    ],
                    offset,
                };
                let read = View {
                    shape: vec![rows, cols],
                    strides: vec![cols as i64, 1],
                    offset: 0,
                };
                let m = module(
                    vec![
                        Op::Write {
                            id: s("y"),
                            base: s("x"),
                            view: w,
                            update: Update::Set(vec![-9; rs * cs]),
                        },
                        Op::Read {
                            id: s("old"),
                            version: s("x"),
                            view: read,
                        },
                        Op::Read {
                            id: s("repeat"),
                            version: s("y"),
                            view: View {
                                shape: vec![3, 2],
                                strides: vec![0, 0],
                                offset,
                            },
                        },
                    ],
                    &["y"],
                    extent,
                );
                let (a, b) = run(&m, &init);
                let mut expected = init.clone();
                for row in (0..rows).step_by(2) {
                    for col in (0..cols).step_by(2) {
                        expected[row * cols + col] = -9;
                    }
                }
                assert_eq!(a.outputs, b.outputs);
                assert_eq!(a.outputs[0], expected);
                assert_eq!(a.reads[0].values, init);
                assert_eq!(a.reads[1].values, vec![-9; 6]);
                assert_eq!(a.copied_bytes, (extent - rs * cs) * 8);
                assert_eq!(a.actual_backing_allocations, 2);
                exact += extent * 2 + 6;
                copied += a.copied_bytes;
                allocations += a.actual_backing_allocations;
                assert!(compile(
                    &m,
                    Limits {
                        max_result_bytes: 7,
                        ..Default::default()
                    }
                )
                .is_err());
            }
        }
    }
    let m = module(
        vec![
            write("a", "x", View::contiguous(4), 1),
            write("b", "a", View::contiguous(4), 1),
        ],
        &["b"],
        4,
    );
    assert!(compile(
        &m,
        Limits {
            max_total_native_work: 1,
            ..Default::default()
        }
    )
    .is_err());
    assert!(compile(
        &m,
        Limits {
            max_proof_work: 1,
            ..Default::default()
        }
    )
    .is_err());
    assert!(compile(
        &m,
        Limits {
            max_invocations: 0,
            ..Default::default()
        }
    )
    .is_err());
    println!("multidimensional independent affine oracle {exact} exact scalar values, {copied} inherited payload copy bytes, {allocations} actual backing allocations");
}
