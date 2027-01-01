use aixr_vulkan::*;
use std::path::PathBuf;
fn c(v: u32) -> SimtExpr {
    SimtExpr::Constant(v)
}
fn add(a: SimtExpr, b: SimtExpr) -> SimtExpr {
    SimtExpr::Add(Box::new(a), Box::new(b))
}
fn xor(a: SimtExpr, b: SimtExpr) -> SimtExpr {
    SimtExpr::Xor(Box::new(a), Box::new(b))
}
fn modulo(a: SimtExpr, b: u32) -> SimtExpr {
    SimtExpr::Modulo(Box::new(a), b)
}
fn eq(a: SimtExpr, b: SimtExpr) -> SimtPredicate {
    SimtPredicate::Equal(a, b)
}
fn assign(local: usize, value: SimtExpr) -> SimtStatement {
    SimtStatement::Assign { local, value }
}
fn branch(
    condition: SimtPredicate,
    yes: Vec<SimtStatement>,
    no: Vec<SimtStatement>,
) -> SimtStatement {
    SimtStatement::If { condition, yes, no }
}
fn barrier(scope: BarrierScope) -> SimtStatement {
    SimtStatement::Barrier(scope)
}
fn program(subgroup: bool) -> SimtProgram {
    let mut body = vec![
        assign(0, SimtExpr::And(Box::new(SimtExpr::InputBits), 255)),
        branch(
            eq(modulo(SimtExpr::Lane, 2), c(0)),
            vec![assign(1, add(SimtExpr::Local(0), c(7)))],
            vec![assign(1, xor(SimtExpr::Local(0), c(3)))],
        ),
        // This reconverged scratch write applies to every lane, including tails.
        SimtStatement::WriteScratch(SimtExpr::Local(1)),
        branch(
            eq(modulo(SimtExpr::Workgroup, 2), c(0)),
            vec![barrier(BarrierScope::Workgroup)],
            vec![barrier(BarrierScope::Workgroup)],
        ),
        assign(2, SimtExpr::Neighbor(1)),
    ];
    if subgroup {
        body.push(branch(
            eq(modulo(SimtExpr::Subgroup, 2), c(0)),
            vec![barrier(BarrierScope::Subgroup)],
            vec![barrier(BarrierScope::Subgroup)],
        ));
    }
    SimtProgram {
        locals: 3,
        body,
        output: add(SimtExpr::Local(1), SimtExpr::Local(2)),
    }
}
#[test]
fn barrier_legality_matrix_and_tainted_phi() {
    let mut checked = 0;
    for (e, u) in [
        (SimtExpr::Count, Uniformity::Dispatch),
        (SimtExpr::Workgroup, Uniformity::Workgroup),
        (SimtExpr::Subgroup, Uniformity::Subgroup),
        (SimtExpr::Lane, Uniformity::Lane),
        (SimtExpr::InputBits, Uniformity::Lane),
    ] {
        for (scope, max) in [
            (BarrierScope::Workgroup, Uniformity::Workgroup),
            (BarrierScope::Subgroup, Uniformity::Subgroup),
        ] {
            for nested in [false, true] {
                let mut body = vec![branch(eq(e.clone(), c(0)), vec![barrier(scope)], vec![])];
                if nested {
                    body = vec![branch(eq(SimtExpr::Count, c(0)), body, vec![])];
                }
                let p = SimtProgram {
                    locals: 0,
                    body,
                    output: c(0),
                };
                assert_eq!(p.lower().is_ok(), u <= max);
                checked += 1;
            }
        }
    }
    let tainted = SimtProgram {
        locals: 1,
        body: vec![
            branch(
                eq(SimtExpr::Lane, c(0)),
                vec![assign(0, c(1))],
                vec![assign(0, c(2))],
            ),
            branch(
                eq(SimtExpr::Local(0), c(1)),
                vec![barrier(BarrierScope::Workgroup)],
                vec![],
            ),
        ],
        output: SimtExpr::Local(0),
    };
    assert!(tainted.lower().is_err());
    let same_prior = SimtProgram {
        locals: 1,
        body: vec![
            assign(0, c(7)),
            branch(eq(SimtExpr::Lane, c(0)), vec![], vec![]),
            branch(
                eq(SimtExpr::Local(0), c(7)),
                vec![barrier(BarrierScope::Workgroup)],
                vec![],
            ),
        ],
        output: SimtExpr::Local(0),
    };
    assert_eq!(
        same_prior.lower().unwrap().report.local_uniformities,
        [Some(Uniformity::Dispatch)]
    );
    let p = program(true).lower().unwrap();
    assert_eq!(p.report.barriers.len(), 4);
    assert_eq!(p.report.local_uniformities, vec![Some(Uniformity::Lane); 3]);
    // Missing publication, partial paths, writes after publication,
    // subgroup-only visibility and post-join unassigned local all rejected.
    for body in [
        vec![SimtStatement::WriteScratch(c(1))],
        vec![
            SimtStatement::WriteScratch(c(1)),
            barrier(BarrierScope::Subgroup),
        ],
        vec![
            branch(
                eq(SimtExpr::Workgroup, c(0)),
                vec![SimtStatement::WriteScratch(c(1))],
                vec![],
            ),
            barrier(BarrierScope::Workgroup),
        ],
        vec![
            SimtStatement::WriteScratch(c(1)),
            barrier(BarrierScope::Workgroup),
            SimtStatement::WriteScratch(c(2)),
        ],
    ] {
        assert!(SimtProgram {
            locals: 0,
            body,
            output: SimtExpr::Neighbor(1)
        }
        .lower()
        .is_err());
    }
    assert!(SimtProgram {
        locals: 0,
        body: vec![branch(
            eq(SimtExpr::Lane, c(0)),
            vec![SimtStatement::WriteScratch(c(1))],
            vec![]
        )],
        output: c(0)
    }
    .lower()
    .is_err());
    println!("{checked} static control scope combinations and 7 additional legality checks");
}
#[test]
#[ignore = "actual Vulkan compute, glslang and spirv-val required"]
fn native_reconverged_barriers_and_subgroup_controls() {
    let infos = enumerate_devices().unwrap();
    let b = VulkanBackend::new_expected_uuid(0, infos[0].uuid, AdapterPolicy::AnyVulkan).unwrap();
    if std::env::var_os("AIXR_TEST_REQUIRE_SOFTWARE").is_some() {
        assert_eq!(b.info().kind, AdapterKind::SoftwareCpu);
    }
    let compiler = PathBuf::from(std::env::var_os("AIXR_GLSLANG").unwrap());
    let validator = PathBuf::from(std::env::var_os("AIXR_SPIRV_VAL").unwrap());
    let parent = std::env::temp_dir().join(format!("aixr-uniformity-{}", std::process::id()));
    std::fs::create_dir(&parent).unwrap();
    let subgroup = b.basic_compute_subgroup_size().unwrap();
    let mut checked = 0;
    let mut dispatches = 0;
    for subgroup_mode in [false, true] {
        if subgroup_mode && subgroup.is_none() {
            assert!(b
                .execute_uniform_program(
                    &program(true),
                    &b.upload(&[1.]).unwrap(),
                    &compiler,
                    &validator,
                    &parent
                )
                .is_err());
            println!("subgroup native route NOT_RUN: unsupported");
            continue;
        }
        for n in [1, 31, 63, 64, 65, 129, 1025] {
            let x = (0..n)
                .map(|i| f32::from_bits(0x3f800000 + ((i * 37) % 256) as u32))
                .collect::<Vec<_>>();
            let input = b.upload(&x).unwrap();
            // An invalid branch with a workgroup barrier under a lane
            // predicate must stop prior to even invoking the compiler.
            let bad = SimtProgram {
                locals: 0,
                body: vec![branch(
                    eq(SimtExpr::Lane, c(0)),
                    vec![barrier(BarrierScope::Workgroup)],
                    vec![],
                )],
                output: c(0),
            };
            let before = b.stats().dispatches;
            assert!(b
                .execute_uniform_program(
                    &bad,
                    &input,
                    &parent.join("nonexistent"),
                    &validator,
                    &parent
                )
                .is_err());
            assert_eq!(before, b.stats().dispatches);
            let result = b
                .execute_uniform_program(
                    &program(subgroup_mode),
                    &input,
                    &compiler,
                    &validator,
                    &parent,
                )
                .unwrap();
            assert_eq!(
                result.report.shader_control_barriers,
                if subgroup_mode { 4 } else { 2 }
            );
            if subgroup_mode {
                assert_eq!(result.report.native_subgroup_size, subgroup);
            }
            let expected = (0..n)
                .map(|i| {
                    let base = i / 64 * 64;
                    let neighbor = base + (i % 64 + 1) % 64;
                    let calc = |k: usize| {
                        let v = x.get(k).map(|v| v.to_bits() & 255).unwrap_or(0);
                        if k % 2 == 0 {
                            v + 7
                        } else {
                            v ^ 3
                        }
                    };
                    (calc(i) + calc(neighbor)) as f32
                })
                .collect::<Vec<_>>();
            assert_eq!(b.download(&result.output).unwrap(), expected);
            checked += n;
            dispatches += 1;
        }
    }
    assert_eq!(std::fs::read_dir(&parent).unwrap().count(), 0);
    std::fs::remove_dir(parent).unwrap();
    println!("actual subgroup size {subgroup:?}, {dispatches} native dispatches, {checked} exact independent shared neighbor outputs");
}
