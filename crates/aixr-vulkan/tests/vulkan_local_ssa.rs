use aixr_vulkan::*;
use std::path::PathBuf;
fn load(slot: usize) -> LocalExpr {
    LocalExpr::Load { slot }
}
fn lit(x: f32) -> LocalExpr {
    LocalExpr::Literal(x)
}
fn add(a: LocalExpr, b: LocalExpr) -> LocalExpr {
    LocalExpr::Add(Box::new(a), Box::new(b))
}
fn mul(a: LocalExpr, b: LocalExpr) -> LocalExpr {
    LocalExpr::Mul(Box::new(a), Box::new(b))
}
fn sub(a: LocalExpr, b: LocalExpr) -> LocalExpr {
    LocalExpr::Sub(Box::new(a), Box::new(b))
}
fn store(slot: usize, value: LocalExpr) -> LocalStatement {
    LocalStatement::Store { slot, value }
}
fn program() -> LocalProgram {
    LocalProgram {
        slots: 4,
        body: vec![
            store(0, LocalExpr::Input),
            store(1, lit(2.)),
            LocalStatement::IfGreater {
                left: load(0),
                right: lit(0.),
                yes: vec![
                    store(1, add(load(0), lit(1.))),
                    LocalStatement::IfGreater {
                        left: load(0),
                        right: lit(3.),
                        yes: vec![store(2, mul(load(1), lit(2.)))],
                        no: vec![store(2, sub(load(1), lit(2.)))],
                    },
                ],
                no: vec![
                    store(2, mul(load(0), lit(-2.))),
                    store(1, sub(load(2), lit(1.))),
                ],
            },
            store(3, add(load(2), load(1))),
            store(0, mul(load(3), load(3))),
        ],
        output: add(load(0), load(2)),
    }
}
#[test]
fn local_validation_definite_assignment_and_escape() {
    let p = program();
    let a = p.lower(LocalMode::Memory).unwrap();
    let b = p.lower(LocalMode::Promoted).unwrap();
    assert_eq!(a.stats.phi_nodes, 3);
    assert_eq!(b.stats.phi_nodes, 3);
    assert!(a.source.contains("locals["));
    assert!(!b.source.contains("locals["));
    for mode in [LocalMode::Memory, LocalMode::Promoted] {
        let bad = LocalProgram {
            slots: 4,
            body: vec![LocalStatement::IfGreater {
                left: LocalExpr::Input,
                right: lit(0.),
                yes: vec![store(1, lit(1.))],
                no: vec![],
            }],
            output: load(1),
        };
        assert!(bad.lower(mode).is_err());
        let bad = LocalProgram {
            slots: 4,
            body: vec![LocalStatement::Escape { slot: 0 }],
            output: lit(0.),
        };
        assert!(bad.lower(mode).is_err());
        let bad = LocalProgram {
            slots: 4,
            body: vec![store(4, lit(2.))],
            output: lit(0.),
        };
        assert!(bad.lower(mode).is_err());
    }
}
#[test]
#[ignore = "requires actual Vulkan native dispatch, glslangValidator and spirv-val"]
fn actual_promoted_and_memory_shader_parity() {
    let infos = enumerate_devices().unwrap();
    let b = VulkanBackend::new_expected_uuid(0, infos[0].uuid, AdapterPolicy::AnyVulkan).unwrap();
    if std::env::var_os("AIXR_TEST_REQUIRE_SOFTWARE").is_some() {
        assert_eq!(b.info().kind, AdapterKind::SoftwareCpu);
    }
    let compiler = PathBuf::from(std::env::var_os("AIXR_GLSLANG").unwrap());
    let validator = PathBuf::from(std::env::var_os("AIXR_SPIRV_VAL").unwrap());
    let parent = std::env::temp_dir().join(format!("aixr-local-ssa-test-{}", std::process::id()));
    std::fs::create_dir(&parent).unwrap();
    let p = program();
    let mut checks = 0;
    for n in [1, 17, 63, 64, 65, 129, 1025] {
        let x = (0..n)
            .map(|i| ((i * 7 % 81) as f32 - 40.) / 4.)
            .collect::<Vec<_>>();
        let input = b.upload(&x).unwrap();
        let a = b
            .execute_local_program(
                &p,
                LocalMode::Memory,
                &input,
                &compiler,
                &validator,
                &parent,
            )
            .unwrap();
        let z = b
            .execute_local_program(
                &p,
                LocalMode::Promoted,
                &input,
                &compiler,
                &validator,
                &parent,
            )
            .unwrap();
        let expected = x
            .iter()
            .map(|x| {
                let (s, t) = if *x > 0. {
                    let q = *x + 1.;
                    (q, if *x > 3. { q * 2. } else { q - 2. })
                } else {
                    let t = *x * -2.;
                    (t - 1., t)
                };
                let r = s + t;
                r * r + t
            })
            .collect::<Vec<_>>();
        assert_eq!(b.download(&a.output).unwrap(), expected);
        assert_eq!(b.download(&z.output).unwrap(), expected);
        checks += expected.len() * 2;
        assert!(z.stats.spirv_function_variables < a.stats.spirv_function_variables);
        assert!(z.stats.spirv_loads < a.stats.spirv_loads);
        assert!(z.stats.spirv_stores < a.stats.spirv_stores);
        if n == 1 {
            println!("memory {:?}, promoted {:?}", a.stats, z.stats);
        }
    }
    assert_eq!(std::fs::read_dir(&parent).unwrap().count(), 0);
    std::fs::remove_dir(parent).unwrap();
    println!("{checks} exact independent native outputs, 14 native dispatches");
}
