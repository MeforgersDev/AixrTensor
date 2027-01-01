use aixr_opt::effect_ir::*;
use aixr_typed_graph as t;
use std::collections::BTreeMap;

fn view(shape: &[usize], strides: &[i64], offset: usize) -> AffineView {
    AffineView {
        shape: shape.to_vec(),
        strides: strides.to_vec(),
        offset,
    }
}
fn read(id: &str, buffer: &str, v: &AffineView, version: u64) -> EffectOp {
    EffectOp::Read {
        id: id.into(),
        buffer: buffer.into(),
        view: v.clone(),
        observed_version: version,
    }
}
fn write(buffer: &str, v: &AffineView, id: &str, version: u64) -> EffectOp {
    EffectOp::Write {
        buffer: buffer.into(),
        view: v.clone(),
        value: id.into(),
        observed_version: version,
    }
}
fn computation(dtype: t::DType, shape: &[usize]) -> t::Graph {
    use t::{Binary, IntegerBinary, Logical, Op, Overflow};
    let op = match dtype {
        t::DType::F32 | t::DType::F64 => Op::FloatBinary { op: Binary::Add },
        t::DType::I32 | t::DType::I64 | t::DType::U8 => Op::IntegerBinary {
            op: IntegerBinary::Add,
            overflow: Overflow::Wrapping,
        },
        t::DType::Bool => Op::Logical { op: Logical::Xor },
    };
    t::Graph {
        version: 1,
        inputs: ["x", "d"]
            .iter()
            .map(|id| t::Input {
                id: (*id).into(),
                shape: shape.to_vec(),
                dtype,
                constant: None,
            })
            .collect(),
        nodes: vec![t::Node {
            id: "r".into(),
            inputs: vec!["x".into(), "d".into()],
            op,
        }],
        outputs: vec!["r".into()],
    }
}
fn program(dtype: t::DType) -> EffectProgram {
    let even = view(&[3, 4], &[8, 2], 0);
    let odd = view(&[3, 4], &[8, 2], 1);
    let reverse = view(&[3, 4], &[-8, -2], 22);
    EffectProgram {
        version: 1,
        buffers: vec![
            BufferSpec {
                id: "A".into(),
                dtype,
                storage_elements: 24,
            },
            BufferSpec {
                id: "B".into(),
                dtype,
                storage_elements: 12,
            },
        ],
        inputs: vec![SnapshotSpec {
            id: "delta".into(),
            dtype,
            shape: vec![3, 4],
        }],
        ops: vec![
            read("old", "A", &even, 0),
            read("b_old", "B", &view(&[3, 4], &[4, 1], 0), 0),
            write("A", &odd, "delta", 0),
            read("same", "A", &even, 0), // exact intersecting-span disjoint region
            read("b_same", "B", &view(&[3, 4], &[4, 1], 0), 0),
            EffectOp::Compute {
                id: "new".into(),
                graph: computation(dtype, &[3, 4]),
                bindings: BTreeMap::from([
                    ("x".into(), "same".into()),
                    ("d".into(), "delta".into()),
                ]),
            },
            write("A", &even, "new", 0), // disjoint odd write permits observed v0
            read("later", "A", &even, 2),
            read("reverse", "A", &reverse, 2),
            write("B", &view(&[3, 4], &[4, 1], 0), "reverse", 0),
            read("b_new", "B", &view(&[3, 4], &[4, 1], 0), 1),
        ],
        outputs: [
            "old", "same", "new", "later", "reverse", "b_old", "b_same", "b_new",
        ]
        .iter()
        .map(|x| (*x).into())
        .collect(),
    }
}
fn encode_scalar(dtype: t::DType, x: i64) -> Vec<u8> {
    match dtype {
        t::DType::F32 => (x as f32 / 4.).to_le_bytes().to_vec(),
        t::DType::F64 => (x as f64 / 4.).to_le_bytes().to_vec(),
        t::DType::I32 => (x as i32).to_le_bytes().to_vec(),
        t::DType::I64 => x.to_le_bytes().to_vec(),
        t::DType::U8 => vec![x as u8],
        t::DType::Bool => vec![(x & 1) as u8],
    }
}
fn bytes(dtype: t::DType, v: &[i64]) -> Vec<u8> {
    v.iter().flat_map(|&x| encode_scalar(dtype, x)).collect()
}
fn sum(dtype: t::DType, a: i64, b: i64) -> i64 {
    match dtype {
        t::DType::I32 => i64::from((a as i32).wrapping_add(b as i32)),
        t::DType::I64 => a.wrapping_add(b),
        t::DType::U8 => i64::from((a as u8).wrapping_add(b as u8)),
        t::DType::Bool => (a & 1) ^ (b & 1),
        _ => a + b,
    }
}
#[test]
fn randomized_disjoint_interleaved_writes_and_fresh_read_versions_native_parity() {
    let l = EffectLimits::default();
    let mut rng = 0x0007_1acc_01b2_333d_u64;
    let mut next = || {
        rng ^= rng << 13;
        rng ^= rng >> 7;
        rng ^= rng << 17;
        rng as i64
    };
    let mut exact = 0;
    for dtype in [
        t::DType::F32,
        t::DType::F64,
        t::DType::I32,
        t::DType::I64,
        t::DType::U8,
        t::DType::Bool,
    ] {
        let program = program(dtype);
        let original = compile_effects(&program, &l, EffectOptions { cse_reads: false }).unwrap();
        let optimized = compile_effects(&program, &l, EffectOptions { cse_reads: true }).unwrap();
        assert_eq!(original.report().executable_ops, 11);
        assert_eq!(optimized.report().executable_ops, 9);
        assert_eq!(optimized.report().alias_reads["same"], "old");
        assert_eq!(optimized.report().alias_reads["b_same"], "b_old");
        assert!(
            !optimized.report().alias_reads.contains_key("later"),
            "stale read across overlapping write"
        );
        let v = optimized
            .report()
            .versions
            .iter()
            .find(|v| v.instruction == 3)
            .unwrap();
        assert_eq!(v.disjoint_intervening_writes, 1);
        assert_eq!(v.current_version, 1);
        assert_eq!(v.reaching_write_version, 0);
        let v = optimized
            .report()
            .versions
            .iter()
            .find(|v| v.instruction == 7)
            .unwrap();
        assert_eq!(v.reaching_write_version, 2);
        for _ in 0..32 {
            let mut rand = || {
                let x = next();
                if dtype.is_float() {
                    x % 4096
                } else {
                    x
                }
            };
            let initial: Vec<_> = (0..24).map(|_| rand()).collect();
            let b: Vec<_> = (0..12).map(|_| rand()).collect();
            let delta: Vec<_> = (0..12).map(|_| rand()).collect();
            let physical = BufferSet::from([
                ("A".into(), bytes(dtype, &initial)),
                ("B".into(), bytes(dtype, &b)),
            ]);
            let feeds = t::BinaryTensorSet::from([(
                "delta".into(),
                t::BinaryLiteral {
                    shape: vec![3, 4],
                    dtype,
                    bytes: bytes(dtype, &delta),
                },
            )]);
            let before = physical.clone();
            let a = original.execute(&physical, &feeds).unwrap();
            let opt = optimized.execute(&physical, &feeds).unwrap();
            assert_eq!(a.outputs, opt.outputs);
            assert_eq!(a.final_buffers, opt.final_buffers);
            assert_eq!(a.final_versions, opt.final_versions);
            assert_eq!(physical, before);
            let old: Vec<_> = (0..12).map(|i| initial[i * 2]).collect();
            let new: Vec<_> = old
                .iter()
                .zip(&delta)
                .map(|(&a, &b)| sum(dtype, a, b))
                .collect();
            let reversed: Vec<_> = new.iter().rev().copied().collect();
            let mut final_a = initial.clone();
            for i in 0..12 {
                final_a[i * 2] = new[i];
                final_a[i * 2 + 1] = delta[i];
            }
            for (id, expected) in [
                ("old", &old),
                ("same", &old),
                ("new", &new),
                ("later", &new),
                ("reverse", &reversed),
                ("b_old", &b),
                ("b_same", &b),
                ("b_new", &reversed),
            ] {
                assert_eq!(opt.outputs[id].shape, [3, 4]);
                assert_eq!(opt.outputs[id].dtype, dtype);
                assert_eq!(opt.outputs[id].bytes, bytes(dtype, expected));
                exact += expected.len();
            }
            assert_eq!(opt.final_buffers["A"], bytes(dtype, &final_a));
            assert_eq!(opt.final_buffers["B"], bytes(dtype, &reversed));
            assert_eq!(
                opt.final_versions,
                BTreeMap::from([("A".into(), 2), ("B".into(), 1)])
            );
            assert_eq!(opt.events.len(), 9);
            assert!(opt.events.iter().any(|e| matches!(
                e,
                EffectEvent::Compute {
                    native_nodes: 1,
                    device: "cpu:typed_native",
                    ..
                }
            )));
        }
    }
    println!("native six dtype effect programs: {exact} exact returned snapshot values, 192 paired source/optimized runs, actual interleaved signed-view writes and typed graph compute");
}
#[test]
fn stale_overlapping_writes_reads_future_versions_and_malformed_operations_reject_before_execution()
{
    let l = EffectLimits::default();
    let o = EffectOptions { cse_reads: true };
    let p = program(t::DType::I64);
    let mut stale = p.clone();
    stale.ops[3] = read("same", "A", &view(&[3, 4], &[8, 2], 1), 0);
    assert!(compile_effects(&stale, &l, o)
        .unwrap_err()
        .to_string()
        .contains("stale overlapping version"));
    let mut stale = p.clone();
    stale.ops[6] = write("A", &view(&[3, 4], &[8, 2], 1), "new", 0);
    assert!(compile_effects(&stale, &l, o)
        .unwrap_err()
        .to_string()
        .contains("stale overlapping version"));
    let mut future = p.clone();
    future.ops[0] = read("old", "A", &view(&[3, 4], &[8, 2], 0), 1);
    assert!(compile_effects(&future, &l, o)
        .unwrap_err()
        .to_string()
        .contains("future version"));
    let mut alias = p.clone();
    alias.ops[2] = write("A", &view(&[3, 4], &[0, 1], 0), "delta", 0);
    assert!(compile_effects(&alias, &l, o)
        .unwrap_err()
        .to_string()
        .contains("noninjective"));
    let mut negative = p.clone();
    negative.ops[0] = read("old", "A", &view(&[3, 4], &[-8, 2], 0), 0);
    assert!(compile_effects(&negative, &l, o).is_err());
    let mut missing = p.clone();
    missing.ops[2] = write("UNKNOWN", &view(&[3, 4], &[8, 2], 1), "delta", 0);
    assert!(compile_effects(&missing, &l, o).is_err());
    let mut malformed = p.clone();
    if let EffectOp::Compute { bindings, .. } = &mut malformed.ops[5] {
        bindings.insert("x".into(), "future_value".into());
    }
    assert!(compile_effects(&malformed, &l, o).is_err());
    let mut duplicate = p.clone();
    duplicate.ops[1] = read("old", "B", &view(&[3, 4], &[4, 1], 0), 0);
    assert!(compile_effects(&duplicate, &l, o).is_err());
    let l = EffectLimits {
        max_proof_work: 2,
        ..Default::default()
    };
    assert!(compile_effects(&p, &l, o).is_err());
    let l = EffectLimits {
        max_proof_entries: 10,
        ..Default::default()
    };
    assert!(compile_effects(&p, &l, o).is_err());
    let l = EffectLimits {
        max_snapshot_bytes: 100,
        ..Default::default()
    };
    assert!(compile_effects(&p, &l, o).is_err());
    let l = EffectLimits {
        max_native_work: 1,
        ..Default::default()
    };
    assert!(compile_effects(&p, &l, o).is_err());
}
#[test]
fn raw_nan_bits_zero_stride_reads_empty_views_and_checked_compute_atomic_failure() {
    let l = EffectLimits::default();
    let dtype = t::DType::F64;
    let pat = [
        0x8000_0000_0000_0000u64,
        0x7ff8_0000_1234_5678,
        0xfff0_0000_0000_0007,
    ];
    let raw: Vec<_> = pat.iter().flat_map(|x| x.to_le_bytes()).collect();
    let p = EffectProgram {
        version: 1,
        buffers: vec![BufferSpec {
            id: "buf".into(),
            dtype,
            storage_elements: 3,
        }],
        inputs: vec![],
        ops: vec![
            read("repeat", "buf", &view(&[3, 3], &[0, 1], 0), 0),
            read("empty", "buf", &view(&[3, 0], &[i64::MAX, i64::MIN], 3), 0),
            read("again", "buf", &view(&[3, 3], &[0, 1], 0), 0),
        ],
        outputs: vec!["repeat".into(), "empty".into(), "again".into()],
    };
    let optimized = compile_effects(&p, &l, EffectOptions { cse_reads: true }).unwrap();
    assert_eq!(optimized.report().alias_reads["again"], "repeat");
    let result = optimized
        .execute(
            &BufferSet::from([("buf".into(), raw.clone())]),
            &Default::default(),
        )
        .unwrap();
    assert_eq!(result.outputs["repeat"].bytes, raw.repeat(3));
    assert_eq!(result.outputs["empty"].bytes.len(), 0);
    assert_eq!(result.outputs["again"], result.outputs["repeat"]);
    // Checked compute fails after an actual internal write. The caller's
    // borrowed buffer bytes remain unchanged and no partial report escapes.
    let mut p = program(t::DType::F64);
    let check = t::Graph {
        version: 1,
        inputs: vec![t::Input {
            id: "x".into(),
            shape: vec![3, 4],
            dtype,
            constant: None,
        }],
        nodes: vec![
            t::Node {
                id: "bad".into(),
                inputs: vec!["x".into()],
                op: t::Op::FloatUnary {
                    op: t::FloatUnary::Log,
                },
            },
            t::Node {
                id: "out".into(),
                inputs: vec!["bad".into()],
                op: t::Op::FloatAssertFinite,
            },
        ],
        outputs: vec!["out".into()],
    };
    p.ops[5] = EffectOp::Compute {
        id: "new".into(),
        graph: check,
        bindings: BTreeMap::from([("x".into(), "same".into())]),
    };
    let plan = compile_effects(&p, &l, EffectOptions { cse_reads: true }).unwrap();
    let buffers = BufferSet::from([
        ("A".into(), bytes(dtype, &[-4; 24])),
        ("B".into(), bytes(dtype, &[8; 12])),
    ]);
    let feeds = t::BinaryTensorSet::from([(
        "delta".into(),
        t::BinaryLiteral {
            dtype,
            shape: vec![3, 4],
            bytes: bytes(dtype, &[4; 12]),
        },
    )]);
    let original = buffers.clone();
    assert!(plan
        .execute(&buffers, &feeds)
        .unwrap_err()
        .to_string()
        .contains("finite guard"));
    assert_eq!(buffers, original);
    let invalid = BufferSet::from([("A".into(), vec![0]), ("B".into(), bytes(dtype, &[8; 12]))]);
    assert!(plan.execute(&invalid, &feeds).is_err());
    let mut invalid = feeds.clone();
    invalid.get_mut("delta").unwrap().shape = vec![12];
    assert!(plan.execute(&buffers, &invalid).is_err());
}

#[test]
fn exact_signed_region_proofs_match_independent_address_occupancy() {
    let l = EffectLimits::default();
    let mut seed = 0xa5ab_1132_aaa0_b071u64;
    let mut random = || {
        seed ^= seed << 13;
        seed ^= seed >> 7;
        seed ^= seed << 17;
        seed
    };
    let mut disjoint = 0;
    let mut conflicts = 0;
    let mut exact = 0;
    for _ in 0..768 {
        let rn = (random() % 7) as usize;
        let wn = (random() % 7) as usize;
        let rs = (random() % 7) as i64 - 3;
        let ws = (random() % 6) as i64 - 3;
        let ws = if ws >= 0 { ws + 1 } else { ws };
        let low_r = (random() % 32) as usize;
        let low_w = (random() % 32) as usize;
        let ro = if rs < 0 {
            low_r + rn.saturating_sub(1) * rs.unsigned_abs() as usize
        } else {
            low_r
        };
        let wo = if ws < 0 {
            low_w + wn.saturating_sub(1) * ws.unsigned_abs() as usize
        } else {
            low_w
        };
        let read_view = view(&[rn], &[rs], ro);
        let write_view = view(&[wn], &[ws], wo);
        let raddr = (0..rn)
            .map(|i| (ro as i64 + i as i64 * rs) as usize)
            .collect::<Vec<_>>();
        let waddr = (0..wn)
            .map(|i| (wo as i64 + i as i64 * ws) as usize)
            .collect::<Vec<_>>();
        let overlap = raddr.iter().any(|i| waddr.contains(i));
        let dtype = t::DType::U8;
        let mut p = EffectProgram {
            version: 1,
            buffers: vec![BufferSpec {
                id: "buf".into(),
                dtype,
                storage_elements: 64,
            }],
            inputs: vec![SnapshotSpec {
                id: "new".into(),
                dtype,
                shape: vec![wn],
            }],
            ops: vec![
                read("first", "buf", &read_view, 0),
                write("buf", &write_view, "new", 0),
                read("after", "buf", &read_view, 0),
            ],
            outputs: vec!["first".into(), "after".into()],
        };
        let stale = compile_effects(&p, &l, EffectOptions { cse_reads: true });
        if overlap {
            assert!(stale
                .unwrap_err()
                .to_string()
                .contains("stale overlapping version"));
            p.ops[2] = read("after", "buf", &read_view, 1);
            conflicts += 1;
        } else {
            assert_eq!(stale.unwrap().report().alias_reads["after"], "first");
            disjoint += 1;
        }
        let optimized = compile_effects(&p, &l, EffectOptions { cse_reads: true }).unwrap();
        let baseline = compile_effects(&p, &l, EffectOptions { cse_reads: false }).unwrap();
        let storage: Vec<_> = (0..64u8).collect();
        let updates: Vec<_> = (0..wn).map(|i| 200 + i as u8).collect();
        let input = BufferSet::from([("buf".into(), storage.clone())]);
        let feeds = t::BinaryTensorSet::from([(
            "new".into(),
            t::BinaryLiteral {
                shape: vec![wn],
                dtype,
                bytes: updates.clone(),
            },
        )]);
        let actual = optimized.execute(&input, &feeds).unwrap();
        let original = baseline.execute(&input, &feeds).unwrap();
        assert_eq!(actual.outputs, original.outputs);
        let expected_before = raddr.iter().map(|&i| storage[i]).collect::<Vec<_>>();
        let mut expected = storage.clone();
        for (&index, &byte) in waddr.iter().zip(&updates) {
            expected[index] = byte;
        }
        let expected_after = raddr.iter().map(|&i| expected[i]).collect::<Vec<_>>();
        assert_eq!(actual.outputs["first"].bytes, expected_before);
        assert_eq!(actual.outputs["after"].bytes, expected_after);
        assert_eq!(actual.final_buffers["buf"], expected);
        assert_eq!(
            optimized.report().alias_reads.contains_key("after"),
            !overlap
        );
        exact += rn * 2;
    }
    assert!(disjoint > 100 && conflicts > 20);
    println!("exact alias proof independent randomized address occupancy: {disjoint} disjoint, {conflicts} stale-conflict rejects followed by fresh version, {exact} exact native result lanes");
}

#[test]
fn wire_program_entrypoint_enforces_budget_and_same_native_contract() {
    let p = program(t::DType::I64);
    let bytes = serde_json::to_vec(&p).unwrap();
    let o = EffectOptions { cse_reads: true };
    let l = EffectLimits::default();
    let plan = compile_effect_program_bytes(&bytes, &l, o).unwrap();
    assert_eq!(plan.report().executable_ops, 9);
    let small = EffectLimits {
        max_program_bytes: bytes.len() - 1,
        ..Default::default()
    };
    assert!(compile_effect_program_bytes(&bytes, &small, o).is_err());
    let mut malformed = serde_json::to_value(&p).unwrap();
    malformed["ops"][0]["kind"] = serde_json::Value::String("unverified_foreign_write".into());
    assert!(compile_effect_program_bytes(&serde_json::to_vec(&malformed).unwrap(), &l, o).is_err());
    let truncated = &bytes[..bytes.len() - 1];
    assert!(compile_effect_program_bytes(truncated, &l, o).is_err());
    assert_eq!(plan.report().alias_reads["same"], "old");
}
