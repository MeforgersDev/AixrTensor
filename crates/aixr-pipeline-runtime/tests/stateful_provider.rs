use aixr_pipeline_runtime::{
    owned_layout::{DeviceIdentity, LayoutLimits, LayoutSpec, OwnedTensor, Scalar},
    typed_provider::{
        stateful::{
            ModelLimits, ModelProperties, PropertyKey, PropertyValue, StateError, StatefulModel,
            VariableBinding,
        },
        Feeds, Policy, Provider, ProviderLimits, Session,
    },
};
use aixr_typed_graph as tg;
use std::sync::Barrier;

fn id(value: &str) -> String {
    value.to_owned()
}
fn input(name: &str, shape: &[usize], dtype: tg::DType) -> tg::Input {
    tg::Input {
        id: id(name),
        shape: shape.to_vec(),
        dtype,
        constant: None,
    }
}
fn node(name: &str, inputs: &[&str], op: tg::Op) -> tg::Node {
    tg::Node {
        id: id(name),
        inputs: inputs.iter().map(|x| id(x)).collect(),
        op,
    }
}
fn i64s(shape: &[usize], values: &[i64]) -> tg::BinaryLiteral {
    tg::BinaryLiteral {
        shape: shape.to_vec(),
        dtype: tg::DType::I64,
        bytes: values.iter().flat_map(|v| v.to_le_bytes()).collect(),
    }
}
#[cfg(feature = "vulkan")]
fn i32s(shape: &[usize], values: &[i32]) -> tg::BinaryLiteral {
    tg::BinaryLiteral {
        shape: shape.to_vec(),
        dtype: tg::DType::I32,
        bytes: values.iter().flat_map(|v| v.to_le_bytes()).collect(),
    }
}
fn f32s(shape: &[usize], values: &[f32]) -> tg::BinaryLiteral {
    tg::BinaryLiteral {
        shape: shape.to_vec(),
        dtype: tg::DType::F32,
        bytes: values.iter().flat_map(|v| v.to_le_bytes()).collect(),
    }
}
fn bools(shape: &[usize], values: &[u8]) -> tg::BinaryLiteral {
    tg::BinaryLiteral {
        shape: shape.to_vec(),
        dtype: tg::DType::Bool,
        bytes: values.to_vec(),
    }
}
fn host(value: tg::BinaryLiteral) -> OwnedTensor {
    OwnedTensor::host_binary(value, &LayoutLimits::default()).unwrap()
}
fn bind(
    name: &str,
    read: &str,
    write: &str,
    initial: tg::BinaryLiteral,
    placement: Provider,
) -> VariableBinding {
    VariableBinding {
        name: id(name),
        read_input: id(read),
        write_output: id(write),
        initial,
        placement,
    }
}
fn graph_and_variables() -> (tg::Graph, Vec<VariableBinding>, Vec<String>) {
    use tg::{Binary, DType, IntegerBinary, Logical, Op, Overflow};
    (
        tg::Graph {
            version: 1,
            inputs: vec![
                input("acc", &[2, 3], DType::I64),
                input("delta", &[2, 3], DType::I64),
                input("denom", &[2, 3], DType::I64),
                input("float", &[3], DType::F32),
                input("step", &[3], DType::F32),
                input("flags", &[2, 2], DType::Bool),
                input("toggle", &[2, 2], DType::Bool),
            ],
            nodes: vec![
                node(
                    "next_acc",
                    &["acc", "delta"],
                    Op::IntegerBinary {
                        op: IntegerBinary::Add,
                        overflow: Overflow::Checked,
                    },
                ),
                node(
                    "next_f",
                    &["float", "step"],
                    Op::FloatBinary { op: Binary::Add },
                ),
                node(
                    "next_b",
                    &["flags", "toggle"],
                    Op::Logical { op: Logical::Xor },
                ),
                node(
                    "quotient",
                    &["next_acc", "denom"],
                    Op::IntegerBinary {
                        op: IntegerBinary::Div,
                        overflow: Overflow::Checked,
                    },
                ),
            ],
            outputs: ["next_acc", "next_f", "next_b", "quotient"]
                .into_iter()
                .map(id)
                .collect(),
        },
        vec![
            bind(
                "counter",
                "acc",
                "next_acc",
                i64s(&[2, 3], &[0, 1, 2, 3, 4, 5]),
                Provider::Cpu,
            ),
            bind(
                "float_state",
                "float",
                "next_f",
                f32s(&[3], &[2., -3., 4.]),
                Provider::Cpu,
            ),
            bind(
                "flags_state",
                "flags",
                "next_b",
                bools(&[2, 2], &[0, 1, 1, 0]),
                Provider::Cpu,
            ),
        ],
        vec![id("quotient"), id("next_f")],
    )
}
fn cpu_model(caps: ModelLimits, props: ModelProperties) -> StatefulModel {
    let (graph, variables, outputs) = graph_and_variables();
    StatefulModel::new(
        Session::cpu(ProviderLimits::default()),
        graph,
        variables,
        outputs,
        caps,
        props,
    )
    .unwrap()
}
fn default_model() -> StatefulModel {
    let caps = ModelLimits::default();
    cpu_model(
        caps,
        ModelProperties::bounded(caps, Policy::CpuOnly, 512 * 1024 * 1024),
    )
}
fn cpu_feeds(delta: &[i64; 6], divisor: &[i64; 6], step: &[f32; 3], toggle: &[u8; 4]) -> Feeds {
    [
        (id("delta"), host(i64s(&[2, 3], delta))),
        (id("denom"), host(i64s(&[2, 3], divisor))),
        (id("step"), host(f32s(&[3], step))),
        (id("toggle"), host(bools(&[2, 2], toggle))),
    ]
    .into_iter()
    .collect()
}
fn constant_feeds() -> Feeds {
    cpu_feeds(
        &[2, 1, 0, -1, -2, 3],
        &[1, 2, 3, 4, 5, 6],
        &[1., -1., 2.],
        &[1, 0, 1, 1],
    )
}
#[test]
fn native_cpu_concurrent_request_histories_three_layouts_oracle() {
    let caps = ModelLimits {
        max_requests: 16,
        max_inflight: 16,
        max_charged_bytes: 16 * 1024 * 1024,
    };
    let model = cpu_model(
        caps,
        ModelProperties::bounded(caps, Policy::CpuOnly, 512 * 1024 * 1024),
    );
    let barrier = Barrier::new(12);
    let mut histories = 0;
    let mut scalars = 0;
    std::thread::scope(|scope| {
        let mut handles = vec![];
        for worker in 0..12 {
            let (model, barrier) = (&model, &barrier);
            handles.push(scope.spawn(move || {
                barrier.wait();
                let mut histories = 0;
                let mut scalars = 0;
                for history in 0..10 {
                    let request = model.open_request().unwrap();
                    let mut counter = [0i64, 1, 2, 3, 4, 5];
                    let mut floating = [2f32, -3., 4.];
                    let mut flags = [0u8, 1, 1, 0];
                    for step_index in 0..5 {
                        let seed = worker * 500 + history * 31 + step_index * 17;
                        let delta = std::array::from_fn(|i| ((seed + i * 11) % 19) as i64 - 9);
                        let divisor = std::array::from_fn(|i| ((seed + i * 3) % 8 + 1) as i64);
                        let step = std::array::from_fn(|i| ((seed + i * 7) % 13) as f32 - 6.);
                        let toggles = std::array::from_fn(|i| ((seed + i * 7) % 3 == 0) as u8);
                        for i in 0..6 {
                            counter[i] += delta[i];
                        }
                        for i in 0..3 {
                            floating[i] += step[i];
                        }
                        for i in 0..4 {
                            flags[i] ^= toggles[i];
                        }
                        let quotient: [i64; 6] = std::array::from_fn(|i| counter[i] / divisor[i]);
                        let result = request
                            .infer(
                                step_index as u64,
                                &cpu_feeds(&delta, &divisor, &step, &toggles),
                                &tg::CancellationToken::new(),
                            )
                            .unwrap();
                        assert_eq!(result.request, request.id());
                        assert_eq!(result.version_after, step_index as u64 + 1);
                        assert_eq!(result.property_generation, 0);
                        assert_eq!(result.outputs["quotient"], i64s(&[2, 3], &quotient));
                        assert_eq!(result.outputs["next_f"], f32s(&[3], &floating));
                        assert_eq!(result.outputs.len(), 2);
                        assert!(!result.trace.regions.is_empty());
                        assert!(result
                            .trace
                            .regions
                            .iter()
                            .all(|r| r.provider == Provider::Cpu));
                        let state = request.query_state().unwrap();
                        assert_eq!(state.request, result.request);
                        assert_eq!(state.version, result.version_after);
                        assert_eq!(state.values["counter"], i64s(&[2, 3], &counter));
                        assert_eq!(state.values["float_state"], f32s(&[3], &floating));
                        assert_eq!(state.values["flags_state"], bools(&[2, 2], &flags));
                        assert!(state
                            .descriptors
                            .values()
                            .all(|d| d.device == DeviceIdentity::Cpu));
                        scalars += 6 + 3 + 6 + 3 + 4;
                    }
                    histories += 1;
                }
                (histories, scalars)
            }));
        }
        for handle in handles {
            let (h, s) = handle.join().unwrap();
            histories += h;
            scalars += s;
        }
    });
    assert_eq!(histories, 120);
    assert_eq!(scalars, 13200);
    let stats = model.stats().unwrap();
    assert_eq!(stats.open_requests, 0);
    assert_eq!(stats.request_state_bytes, 0);
    assert_eq!(stats.inflight, 0);
    assert_eq!(stats.inflight_bytes, 0);
    assert_eq!(stats.successful_commits, 600);
    assert_eq!(stats.aborted_inferences, 0);
    assert_eq!(model.cache_stats().unwrap().compilations, 1);
    eprintln!("native CPU state: {histories} independent request histories, 600 graph commits, {scalars} exact scalar checks");
}

#[test]
fn checked_failure_late_cancel_drop_no_partial_publication() {
    let model = default_model();
    let request = model.open_request().unwrap();
    let other = model.open_request().unwrap();
    assert_ne!(request.id(), other.id());
    let original = request.query_state().unwrap().values;
    let mut zero_denom = constant_feeds();
    zero_denom.insert(id("denom"), host(i64s(&[2, 3], &[1, 2, 0, 4, 5, 6])));
    assert!(matches!(
        request.infer(0, &zero_denom, &tg::CancellationToken::new()),
        Err(StateError::Execution(_))
    ));
    assert_eq!(request.query_state().unwrap().values, original);
    assert_eq!(request.version().unwrap(), 0);
    let token = tg::CancellationToken::new();
    let prepared = request.prepare(0, &constant_feeds(), &token).unwrap();
    assert!(
        !prepared.trace().regions.is_empty(),
        "actual arithmetic ran"
    );
    assert!(matches!(request.query_state(), Err(StateError::Busy)));
    assert!(matches!(
        request.reset_state(0, None),
        Err(StateError::Busy)
    ));
    assert!(matches!(
        request.infer(0, &constant_feeds(), &tg::CancellationToken::new()),
        Err(StateError::Busy)
    ));
    assert_eq!(other.query_state().unwrap().values, original);
    token.cancel();
    assert!(matches!(
        prepared.commit(),
        Err(StateError::Cancelled(Some(_)))
    ));
    assert_eq!(request.query_state().unwrap().values, original);
    let token = tg::CancellationToken::new();
    let prepared = request.prepare(0, &constant_feeds(), &token).unwrap();
    assert!(!prepared.trace().regions.is_empty());
    drop(prepared);
    assert_eq!(request.query_state().unwrap().values, original);
    token.cancel();
    assert!(matches!(
        request.infer(0, &constant_feeds(), &token),
        Err(StateError::Cancelled(None))
    ));
    assert_eq!(model.stats().unwrap().inflight, 0);
    assert_eq!(model.stats().unwrap().aborted_inferences, 3);
    let result = request
        .infer(0, &constant_feeds(), &tg::CancellationToken::new())
        .unwrap();
    assert_eq!(result.version_after, 1);
    assert_eq!(other.version().unwrap(), 0);
    assert_eq!(other.query_state().unwrap().values, original);
    assert_ne!(request.query_state().unwrap().values, original);
    assert!(matches!(
        request.infer(0, &constant_feeds(), &tg::CancellationToken::new()),
        Err(StateError::StaleVersion {
            expected: 0,
            actual: 1
        })
    ));
}

#[test]
fn atomic_state_set_reset_and_foreign_mutable_input_rejection() {
    let model = default_model();
    let request = model.open_request().unwrap();
    let original = request.query_state().unwrap();
    let good = i64s(&[2, 3], &[9, -8, 7, 6, 5, 4]);
    let invalid_updates = [
        (id("counter"), good.clone()),
        (id("flags_state"), bools(&[2, 2], &[0, 1, 2, 1])),
    ]
    .into_iter()
    .collect();
    assert!(request
        .assign_from_host(0, invalid_updates, &tg::CancellationToken::new())
        .is_err());
    assert_eq!(request.query_state().unwrap().values, original.values);
    let mut malformed = constant_feeds();
    malformed.remove("delta");
    malformed.insert(id("acc"), host(good.clone()));
    assert!(request
        .infer(0, &malformed, &tg::CancellationToken::new())
        .is_err());
    let view = OwnedTensor::host(
        vec![0; 64],
        Scalar::I64,
        LayoutSpec::affine(vec![2, 3], vec![4, 1], 0),
        &LayoutLimits::default(),
    )
    .unwrap();
    assert!(request
        .assign_owned(0, &[(id("counter"), view)].into_iter().collect())
        .is_err());
    let valid = [
        (id("counter"), good.clone()),
        (id("float_state"), f32s(&[3], &[11., 22., 33.])),
    ]
    .into_iter()
    .collect::<tg::BinaryTensorSet>();
    let token = tg::CancellationToken::new();
    token.cancel();
    assert!(matches!(
        request.assign_from_host(0, valid.clone(), &token),
        Err(StateError::Cancelled(None))
    ));
    let receipt = request
        .assign_from_host(0, valid.clone(), &tg::CancellationToken::new())
        .unwrap();
    assert_eq!(receipt.version, 1);
    let mut queried = request.query_state().unwrap();
    assert_eq!(queried.values["counter"], good);
    assert_eq!(queried.values["float_state"], valid["float_state"]);
    assert_eq!(
        queried.values["flags_state"],
        original.values["flags_state"]
    );
    queried.values.get_mut("counter").unwrap().bytes.fill(0);
    assert_eq!(request.query_state().unwrap().values["counter"], good);
    assert!(request
        .reset_state(1, Some(&[id("counter"), id("unknown")]))
        .is_err());
    assert!(request
        .reset_state(1, Some(&[id("counter"), id("counter")]))
        .is_err());
    assert_eq!(request.version().unwrap(), 1);
    assert_eq!(request.reset_state(1, Some(&[id("counter")])).unwrap(), 2);
    let after = request.query_state().unwrap();
    assert_eq!(after.values["counter"], original.values["counter"]);
    assert_eq!(after.values["float_state"], valid["float_state"]);
    assert_eq!(request.reset_state(2, None).unwrap(), 3);
    assert_eq!(request.query_state().unwrap().values, original.values);
}

#[test]
fn property_generation_atomic_patch_live_leases_and_actual_layout_policy() {
    use PropertyKey as K;
    use PropertyValue as V;
    let caps = ModelLimits {
        max_requests: 4,
        max_inflight: 4,
        max_charged_bytes: 1024 * 1024,
    };
    let model = cpu_model(
        caps,
        ModelProperties::bounded(caps, Policy::CpuOnly, 512 * 1024 * 1024),
    );
    let initial = model.properties().unwrap();
    assert_eq!(initial.descriptors.len(), 9);
    assert_eq!(initial.generation, 0);
    assert!(initial
        .descriptors
        .iter()
        .find(|d| d.key == K::Generation)
        .is_some_and(|d| !d.mutable));
    let a = model.open_request().unwrap();
    let b = model.open_request().unwrap();
    let token = tg::CancellationToken::new();
    let prepared = a.prepare(0, &constant_feeds(), &token).unwrap();
    assert_eq!(prepared.generation(), 0);
    assert_eq!(model.cache_stats().unwrap().compilations, 1);
    let reject = [
        vec![(K::MaxRequests, V::Count(1))],
        vec![(K::MaxChargedBytes, V::Count(1))],
        vec![(K::MaxRequests, V::Count(3)), (K::Generation, V::Count(0))],
        vec![(K::MaxRequests, V::Count(3)), (K::MaxRequests, V::Count(4))],
        vec![(K::Policy, V::Policy(Policy::StrictVulkan))],
        vec![(K::RequireDenseExternal, V::Count(1))],
        vec![(K::MaxRegionDeviceBytes, V::Count(513 * 1024 * 1024))],
    ];
    for patch in reject {
        assert!(model.update_properties(0, &patch).is_err());
        assert_eq!(model.properties().unwrap().values, initial.values);
        assert_eq!(model.properties().unwrap().generation, 0);
        assert_eq!(model.cache_stats().unwrap().compilations, 1);
    }
    let gen = model
        .update_properties(
            0,
            &[
                (K::MaxInflight, V::Count(1)),
                (K::MaxRequests, V::Count(2)),
                (K::RequireDenseExternal, V::Flag(true)),
                (K::MaxChargedBytes, V::Count(64 * 1024)),
            ],
        )
        .unwrap();
    assert_eq!(gen.generation, 1);
    assert_eq!(
        model.cache_stats().unwrap().compilations,
        0,
        "fresh generation must have new plan cache"
    );
    assert!(matches!(model.open_request(), Err(StateError::Capacity(_))));
    assert!(matches!(
        b.infer(0, &constant_feeds(), &token),
        Err(StateError::Capacity(_))
    ));
    let result = prepared.commit().unwrap();
    assert_eq!(
        result.property_generation, 0,
        "in-flight work retains original admission"
    );
    let mut reversed = constant_feeds();
    let raw = (0..10i64).flat_map(|v| v.to_le_bytes()).collect::<Vec<_>>();
    reversed.insert(
        id("delta"),
        OwnedTensor::host(
            raw,
            Scalar::I64,
            LayoutSpec::affine(vec![2, 3], vec![4, -1], 2),
            &LayoutLimits::default(),
        )
        .unwrap(),
    );
    assert!(b.infer(0, &reversed, &token).is_err());
    assert_eq!(b.version().unwrap(), 0);
    let result = b.infer(0, &constant_feeds(), &token).unwrap();
    assert_eq!(result.property_generation, 1);
    assert_eq!(model.cache_stats().unwrap().compilations, 1);
    assert_eq!(
        result.outputs["quotient"],
        i64s(&[2, 3], &[2, 1, 0, 0, 0, 1])
    );
    assert!(matches!(
        model.update_properties(0, &[(K::RequireDenseExternal, V::Flag(false))]),
        Err(StateError::StaleGeneration {
            expected: 0,
            actual: 1
        })
    ));
    let next = model
        .update_properties(1, &[(K::RequireDenseExternal, V::Flag(false))])
        .unwrap();
    assert_eq!(next.generation, 2);
    assert!(
        b.infer(1, &reversed, &token).is_ok(),
        "generation's relaxed layout policy really executes non-dense feed"
    );
    assert_eq!(model.cache_stats().unwrap().compilations, 1);
    drop(a);
    let c = model.open_request().unwrap();
    assert_ne!(b.id(), c.id());
    assert_eq!(model.stats().unwrap().open_requests, 2);
}
#[test]
fn competing_property_cas_exactly_one_commits() {
    let model = default_model();
    let barrier = Barrier::new(2);
    let mut successes = 0;
    std::thread::scope(|scope| {
        let handles = [2, 3].map(|n| {
            let (model, barrier) = (&model, &barrier);
            scope.spawn(move || {
                barrier.wait();
                model.update_properties(0, &[(PropertyKey::MaxInflight, PropertyValue::Count(n))])
            })
        });
        for handle in handles {
            match handle.join().unwrap() {
                Ok(s) => {
                    assert_eq!(s.generation, 1);
                    successes += 1;
                }
                Err(StateError::StaleGeneration {
                    expected: 0,
                    actual: 1,
                }) => (),
                Err(error) => panic!("{error}"),
            }
        }
    });
    assert_eq!(successes, 1);
}
#[test]
fn all_bindings_checked_before_any_model_admission() {
    let (graph, variables, outputs) = graph_and_variables();
    let cap = ModelLimits::default();
    let props = ModelProperties::bounded(cap, Policy::CpuOnly, 512 * 1024 * 1024);
    for kind in 0..7 {
        let mut b = variables.clone();
        let mut out = outputs.clone();
        match kind {
            0 => b[1].name = b[0].name.clone(),
            1 => b[1].read_input = b[0].read_input.clone(),
            2 => b[1].write_output = b[0].write_output.clone(),
            3 => b[2].initial.bytes[0] = 3,
            4 => b[1].write_output = id("quotient"),
            5 => out.clear(),
            6 => b[0].placement = Provider::Vulkan,
            _ => unreachable!(),
        }
        assert!(
            StatefulModel::new(
                Session::cpu(ProviderLimits::default()),
                graph.clone(),
                b,
                out,
                cap,
                props
            )
            .is_err(),
            "{kind}"
        );
    }
    let tiny = ModelProperties {
        max_charged_bytes: 1,
        ..props
    };
    assert!(StatefulModel::new(
        Session::cpu(ProviderLimits::default()),
        graph,
        variables,
        outputs,
        cap,
        tiny
    )
    .is_err());
}

#[cfg(feature = "vulkan")]
#[test]
#[ignore = "requires actual Vulkan adapter"]
fn strict_native_vulkan_state_residency_request_isolation_and_property_change() {
    use tg::{Binary, DType, FloatReduce, IntegerBinary, Logical, Op, Overflow};
    let gpu = aixr_vulkan::VulkanBackend::new(0, aixr_vulkan::AdapterPolicy::AnyVulkan).unwrap();
    if std::env::var_os("AIXR_TEST_REQUIRE_SOFTWARE").is_some() {
        assert_eq!(gpu.info().kind, aixr_vulkan::AdapterKind::SoftwareCpu);
    }
    let graph = tg::Graph {
        version: 1,
        inputs: vec![
            input("acc", &[2, 3], DType::I32),
            input("delta", &[2, 3], DType::I32),
            input("float", &[3], DType::F32),
            input("step", &[3], DType::F32),
            input("flags", &[2, 2], DType::Bool),
            input("toggle", &[2, 2], DType::Bool),
        ],
        nodes: vec![
            node(
                "next_acc",
                &["acc", "delta"],
                Op::IntegerBinary {
                    op: IntegerBinary::Add,
                    overflow: Overflow::Checked,
                },
            ),
            node(
                "next_f",
                &["float", "step"],
                Op::FloatBinary { op: Binary::Add },
            ),
            node(
                "next_b",
                &["flags", "toggle"],
                Op::Logical { op: Logical::Xor },
            ),
            node(
                "public",
                &["next_f"],
                Op::FloatReduce {
                    op: FloatReduce::Sum,
                    axis: None,
                },
            ),
        ],
        outputs: ["next_acc", "next_f", "next_b", "public"]
            .into_iter()
            .map(id)
            .collect(),
    };
    let bindings = vec![
        bind(
            "counter",
            "acc",
            "next_acc",
            i32s(&[2, 3], &[0, 1, 2, 3, 4, 5]),
            Provider::Vulkan,
        ),
        bind(
            "float_state",
            "float",
            "next_f",
            f32s(&[3], &[2., -3., 4.]),
            Provider::Vulkan,
        ),
        bind(
            "flags_state",
            "flags",
            "next_b",
            bools(&[2, 2], &[0, 1, 1, 0]),
            Provider::Vulkan,
        ),
    ];
    let cap = ModelLimits::default();
    let model = StatefulModel::new(
        Session::with_vulkan(ProviderLimits::default(), gpu.clone()),
        graph,
        bindings,
        vec![id("public")],
        cap,
        ModelProperties::bounded(cap, Policy::StrictVulkan, 512 * 1024 * 1024),
    )
    .unwrap();
    assert_eq!(model.initialization_trace().transfers.len(), 3);
    let original_bytes = model
        .initialization_trace()
        .transfers
        .iter()
        .map(|t| t.actual_upload_bytes)
        .sum::<u64>();
    assert!(original_bytes > 0);
    let requests = (0..7)
        .map(|_| model.open_request().unwrap())
        .collect::<Vec<_>>();
    let mut dispatches = 0;
    let mut upload_bytes = 0;
    let mut download_bytes = 0;
    let mut exact = 0;
    let mut max_public_error = 0f64;
    for (r, req) in requests.iter().enumerate() {
        let mut acc = [0i32, 1, 2, 3, 4, 5];
        let mut floats = [2., -3., 4.];
        let mut bits = [0u8, 1, 1, 0];
        for step in 0..5 {
            let delta: [i32; 6] = std::array::from_fn(|i| ((r + step + i * 2) % 13) as i32 - 6);
            let f: [f32; 3] = std::array::from_fn(|i| ((r * 3 + step * 2 + i) % 11) as f32 - 5.);
            let toggle: [u8; 4] = std::array::from_fn(|i| ((r + step + i) % 3 == 0) as u8);
            for i in 0..6 {
                acc[i] = acc[i].wrapping_add(delta[i]);
            }
            for i in 0..3 {
                floats[i] += f[i];
            }
            for i in 0..4 {
                bits[i] ^= toggle[i];
            }
            let feeds: Feeds = [
                (id("delta"), host(i32s(&[2, 3], &delta))),
                (id("step"), host(f32s(&[3], &f))),
                (id("toggle"), host(bools(&[2, 2], &toggle))),
            ]
            .into_iter()
            .collect();
            let result = req
                .infer(step as u64, &feeds, &tg::CancellationToken::new())
                .unwrap();
            let public = &result.outputs["public"];
            assert_eq!(public.shape, Vec::<usize>::new());
            assert_eq!(public.dtype, DType::F32);
            let observed = f32::from_le_bytes(public.bytes.as_slice().try_into().unwrap()) as f64;
            let oracle = floats.iter().map(|v| f64::from(*v)).sum::<f64>();
            let error = (observed - oracle).abs();
            assert!(error <= 3e-5 + 1e-6 * oracle.abs());
            max_public_error = max_public_error.max(error);
            assert!(result
                .trace
                .regions
                .iter()
                .all(|t| t.provider == Provider::Vulkan));
            dispatches += result
                .trace
                .regions
                .iter()
                .map(|t| t.native_dispatches)
                .sum::<u64>();
            for transfer in &result.trace.transfers {
                assert!(
                    !["acc", "float", "flags", "next_acc", "next_f", "next_b"]
                        .contains(&transfer.value.as_str()),
                    "state must stay resident: {transfer:?}"
                );
                upload_bytes += transfer.actual_upload_bytes;
                download_bytes += transfer.actual_download_bytes;
            }
            let snapshot = req.query_state().unwrap();
            assert!(snapshot
                .descriptors
                .values()
                .all(|d| matches!(d.device, DeviceIdentity::Vulkan { .. })));
            assert!(snapshot
                .trace
                .transfers
                .iter()
                .all(|t| t.source == Provider::Vulkan && t.destination == Provider::Cpu));
            assert_eq!(snapshot.values["counter"], i32s(&[2, 3], &acc));
            assert_eq!(snapshot.values["float_state"], f32s(&[3], &floats));
            assert_eq!(snapshot.values["flags_state"], bools(&[2, 2], &bits));
            exact += 13;
        }
    }
    assert!(dispatches >= 35 * 4);
    assert!(upload_bytes > 0 && download_bytes > 0);
    let first = &requests[0];
    let original = first.query_state().unwrap();
    let foreign =
        aixr_vulkan::VulkanBackend::new(0, aixr_vulkan::AdapterPolicy::AnyVulkan).unwrap();
    let foreign_state = host(i32s(&[2, 3], &[1, 2, 3, 4, 5, 6]))
        .upload_backing(&foreign, &LayoutLimits::default())
        .unwrap();
    assert!(first
        .assign_owned(5, &[(id("counter"), foreign_state)].into_iter().collect())
        .is_err());
    assert_eq!(first.query_state().unwrap().values, original.values);
    let receipt = first
        .assign_from_host(
            5,
            [(id("counter"), i32s(&[2, 3], &[1, 2, 3, 4, 5, 6]))]
                .into_iter()
                .collect(),
            &tg::CancellationToken::new(),
        )
        .unwrap();
    assert_eq!(receipt.version, 6);
    assert!(receipt
        .trace
        .transfers
        .iter()
        .any(|t| t.actual_upload_bytes > 0));
    let before = first.query_state().unwrap();
    let token = tg::CancellationToken::new();
    let feeds: Feeds = [
        (id("delta"), host(i32s(&[2, 3], &[1; 6]))),
        (id("step"), host(f32s(&[3], &[1.; 3]))),
        (id("toggle"), host(bools(&[2, 2], &[1; 4]))),
    ]
    .into_iter()
    .collect();
    model
        .update_properties(
            0,
            &[(PropertyKey::MaxRegionDeviceBytes, PropertyValue::Count(1))],
        )
        .unwrap();
    assert!(
        first.infer(6, &feeds, &token).is_err(),
        "native region cap must actually gate compilation"
    );
    assert_eq!(first.query_state().unwrap().values, before.values);
    assert_eq!(first.version().unwrap(), 6);
    model
        .update_properties(
            1,
            &[(
                PropertyKey::MaxRegionDeviceBytes,
                PropertyValue::Count(512 * 1024 * 1024),
            )],
        )
        .unwrap();
    // Force actual GPU checked integer overflow after other state exists.
    first
        .assign_from_host(
            6,
            [(id("counter"), i32s(&[2, 3], &[i32::MAX; 6]))]
                .into_iter()
                .collect(),
            &token,
        )
        .unwrap();
    let maximal = first.query_state().unwrap();
    assert!(matches!(
        first.infer(7, &feeds, &token),
        Err(StateError::Execution(_))
    ));
    assert_eq!(first.query_state().unwrap().values, maximal.values);
    first
        .assign_from_host(
            7,
            [(id("counter"), before.values["counter"].clone())]
                .into_iter()
                .collect(),
            &token,
        )
        .unwrap();
    let before = first.query_state().unwrap();
    let prepared = first.prepare(8, &feeds, &token).unwrap();
    assert!(prepared
        .trace()
        .regions
        .iter()
        .any(|r| r.native_dispatches > 0));
    model
        .update_properties(
            2,
            &[(PropertyKey::Policy, PropertyValue::Policy(Policy::CpuOnly))],
        )
        .unwrap();
    token.cancel();
    assert!(matches!(
        prepared.commit(),
        Err(StateError::Cancelled(Some(_)))
    ));
    assert_eq!(first.query_state().unwrap().values, before.values);
    let result = first
        .infer(8, &feeds, &tg::CancellationToken::new())
        .unwrap();
    assert_eq!(result.property_generation, 3);
    assert!(result
        .trace
        .regions
        .iter()
        .all(|r| r.provider == Provider::Cpu));
    assert!(result
        .trace
        .transfers
        .iter()
        .any(|t| t.actual_download_bytes > 0));
    assert!(result
        .trace
        .transfers
        .iter()
        .any(|t| t.actual_upload_bytes > 0));
    assert!(first
        .query_state()
        .unwrap()
        .descriptors
        .values()
        .all(|d| matches!(d.device, DeviceIdentity::Vulkan { .. })));
    assert_eq!(first.reset_state(9, None).unwrap(), 10);
    assert_eq!(
        first.query_state().unwrap().values["counter"],
        i32s(&[2, 3], &[0, 1, 2, 3, 4, 5])
    );
    eprintln!("native Vulkan state: 35 steps, {exact} exact state scalars +35 F64-referenced public reductions (max error {max_public_error:e}); {dispatches} dispatches, {original_bytes} initial upload, {upload_bytes} inference uploads, {download_bytes} inference downloads; no resident state transfers during inference");
}
