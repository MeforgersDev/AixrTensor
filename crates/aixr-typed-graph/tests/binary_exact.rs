use aixr_typed_graph::*;
fn literal(dtype: DType, shape: &[usize], bytes: Vec<u8>) -> BinaryLiteral {
    BinaryLiteral {
        dtype,
        shape: shape.to_vec(),
        bytes,
    }
}
fn bytes32(v: &[u32]) -> Vec<u8> {
    v.iter().flat_map(|x| x.to_le_bytes()).collect()
}
fn bytes64(v: &[u64]) -> Vec<u8> {
    v.iter().flat_map(|x| x.to_le_bytes()).collect()
}

#[test]
fn native_binary_views_preserve_ieee_and_integer_bits() {
    let limits = Limits::default();
    let f32_bits = [
        0x7f80_0123,
        0x8000_0000,
        0xffc0_4321,
        0x7f80_0000,
        0xff80_0000,
        0x0000_0000,
    ];
    let f64_bits = [
        0x7ff0_0000_0000_0234,
        0x8000_0000_0000_0000,
        0xfff8_0000_0000_0034,
        0x7ff0_0000_0000_0000,
        0xfff0_0000_0000_0000,
        0,
    ];
    let i64_bits = [
        u64::MAX,
        1u64 << 63,
        9_007_199_254_740_993,
        0,
        42,
        i64::MAX as u64,
    ];
    let inputs: BinaryTensorSet = [
        ("a", literal(DType::F32, &[2, 3], bytes32(&f32_bits))),
        ("b", literal(DType::F64, &[2, 3], bytes64(&f64_bits))),
        ("c", literal(DType::I64, &[2, 3], bytes64(&i64_bits))),
        (
            "d",
            literal(
                DType::I32,
                &[2, 3],
                bytes32(&[0, 1, 0x8000_0000, u32::MAX, 42, 0x7fff_ffff]),
            ),
        ),
        ("e", literal(DType::U8, &[2, 3], vec![1, 255, 128, 3, 4, 5])),
        ("f", literal(DType::Bool, &[2, 3], vec![0, 1, 1, 0, 0, 1])),
        (
            "scalar",
            literal(DType::F64, &[], bytes64(&[0x7ff8_0000_0000_0005])),
        ),
        ("empty", literal(DType::I64, &[0, 3], vec![])),
    ]
    .into_iter()
    .map(|(k, v)| (k.to_owned(), v))
    .collect();
    let graph = Graph {
        version: 1,
        inputs: inputs
            .iter()
            .map(|(id, v)| Input {
                id: id.clone(),
                shape: v.shape.clone(),
                dtype: v.dtype,
                constant: None,
            })
            .collect(),
        nodes: inputs
            .iter()
            .filter(|(id, _)| id.len() == 1)
            .map(|(id, _)| Node {
                id: format!("p{id}"),
                inputs: vec![id.clone()],
                op: Op::Permute { axes: vec![1, 0] },
            })
            .collect(),
        outputs: vec!["pa", "pb", "pc", "pd", "pe", "pf", "scalar", "empty"]
            .into_iter()
            .map(str::to_owned)
            .collect(),
    };
    let encoded = encode_binary(&inputs, &limits).unwrap();
    assert_eq!(decode_binary(&encoded, &limits).unwrap(), inputs);
    let output = execute_binary(&graph, &inputs, &limits).unwrap();
    let out_encoded = encode_binary(&output, &limits).unwrap();
    assert_eq!(decode_binary(&out_encoded, &limits).unwrap(), output);
    for id in ["a", "b", "c", "d", "e", "f"] {
        let src = &inputs[id];
        let dst = &output[&format!("p{id}")];
        let width = src.dtype.bytes();
        let oracle = [0, 3, 1, 4, 2, 5]
            .into_iter()
            .flat_map(|i| src.bytes[i * width..(i + 1) * width].to_vec())
            .collect::<Vec<_>>();
        assert_eq!(dst.shape, [3, 2]);
        assert_eq!(dst.bytes, oracle);
    }
    assert_eq!(inputs["scalar"], output["scalar"]);
    assert_eq!(inputs["empty"], output["empty"]);
    eprintln!("native six-dtype binary exact 37 stored scalars, NaN payload/infinity/signed zero, independent permute order");
}
#[test]
fn parser_and_admission_reject_corruption_before_execution() {
    let limit = Limits::default();
    let inputs = [("a".to_owned(), literal(DType::Bool, &[2], vec![0, 1]))]
        .into_iter()
        .collect();
    let bytes = encode_binary(&inputs, &limit).unwrap();
    for n in 0..bytes.len() {
        assert!(decode_binary(&bytes[..n], &limit).is_err(), "{n}");
    }
    for index in [0, 8, 12, 16, 17, 18, 19, 20, 29] {
        let mut corrupt = bytes.clone();
        corrupt[index] = 255;
        assert!(decode_binary(&corrupt, &limit).is_err(), "index={index}");
    }
    let mut bad_bool = bytes.clone();
    *bad_bool.last_mut().unwrap() = 2;
    assert!(decode_binary(&bad_bool, &limit).is_err());
    let mut trailing = bytes;
    trailing.push(0);
    assert!(decode_binary(&trailing, &limit).is_err());
    let g = Graph {
        version: 1,
        inputs: vec![Input {
            id: "a".into(),
            shape: vec![2],
            dtype: DType::I64,
            constant: None,
        }],
        nodes: vec![],
        outputs: vec!["a".into()],
    };
    assert!(execute_binary(&g, &inputs, &limit).is_err());
    let small = Limits {
        max_logical_bytes: 1,
        ..Default::default()
    };
    assert!(encode_binary(&inputs, &small).is_err());
    let mut bad = inputs.clone();
    bad.get_mut("a").unwrap().shape = vec![usize::MAX, 0];
    assert!(encode_binary(&bad, &limit).is_err());
}
#[test]
fn binary_native_math_uses_same_dispatch_and_exact_high_integer_bits() {
    let l = Limits::default();
    let a = literal(
        DType::I64,
        &[2, 2],
        bytes64(&[9007199254740993, 9007199254740999, 7, 13]),
    );
    let b = literal(DType::I64, &[2], bytes64(&[5, 9]));
    let set = [("a".into(), a), ("b".into(), b)].into_iter().collect();
    let graph = Graph {
        version: 1,
        inputs: vec![
            Input {
                id: "a".into(),
                dtype: DType::I64,
                shape: vec![2, 2],
                constant: None,
            },
            Input {
                id: "b".into(),
                dtype: DType::I64,
                shape: vec![2],
                constant: None,
            },
        ],
        nodes: vec![Node {
            id: "z".into(),
            inputs: vec!["a".into(), "b".into()],
            op: Op::IntegerBinary {
                op: IntegerBinary::Add,
                overflow: Overflow::Checked,
            },
        }],
        outputs: vec!["z".into()],
    };
    assert_eq!(
        execute_binary(&graph, &set, &l).unwrap()["z"].bytes,
        bytes64(&[9007199254740998, 9007199254741008, 12, 22])
    );
}
