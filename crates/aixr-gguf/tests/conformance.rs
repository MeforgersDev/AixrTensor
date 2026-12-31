use aixr_gguf::*;
fn u32v(v: &mut Vec<u8>, n: u32) {
    v.extend(n.to_le_bytes());
}
fn u64v(v: &mut Vec<u8>, n: u64) {
    v.extend(n.to_le_bytes());
}
fn string(v: &mut Vec<u8>, s: &str) {
    u64v(v, s.len() as u64);
    v.extend(s.as_bytes());
}
fn pad(v: &mut Vec<u8>) {
    v.resize(v.len().div_ceil(32) * 32, 0);
}
fn fixture() -> Vec<u8> {
    let mut v = b"GGUF".to_vec();
    u32v(&mut v, 3);
    u64v(&mut v, 5);
    u64v(&mut v, 3);
    string(&mut v, "general.alignment");
    u32v(&mut v, 4);
    u32v(&mut v, 32);
    string(&mut v, "title");
    u32v(&mut v, 8);
    string(&mut v, "native fixture");
    string(&mut v, "tokens");
    u32v(&mut v, 9);
    u32v(&mut v, 8);
    u64v(&mut v, 2);
    string(&mut v, "a");
    string(&mut v, "β");
    for (name, kind, dim, offset) in [
        ("f32", 0, 2, 0),
        ("f16", 1, 2, 32),
        ("bf16", 30, 2, 64),
        ("q4", 2, 32, 96),
        ("q8", 8, 32, 128),
    ] {
        string(&mut v, name);
        u32v(&mut v, 1);
        u64v(&mut v, dim);
        u32v(&mut v, kind);
        u64v(&mut v, offset);
    }
    pad(&mut v);
    for x in [1.5f32, -2.0] {
        v.extend(x.to_le_bytes());
    }
    pad(&mut v);
    for x in [0x3e00u16, 0xc000] {
        v.extend(x.to_le_bytes());
    }
    pad(&mut v);
    for x in [0x3fc0u16, 0xc000] {
        v.extend(x.to_le_bytes());
    }
    pad(&mut v);
    v.extend(0x3800u16.to_le_bytes());
    for i in 0..16u8 {
        v.push(i | ((15 - i) << 4));
    }
    pad(&mut v);
    v.extend(0xbc00u16.to_le_bytes());
    for x in -16i8..16 {
        v.push(x as u8);
    }
    pad(&mut v);
    v
}
#[test]
fn exact_vectors() {
    let raw = fixture();
    let g = parse(&raw, &Limits::default()).unwrap();
    assert_eq!(g.descriptors().len(), 5);
    assert_eq!(g.metadata["title"], Value::String("native fixture"));
    assert_eq!(
        g.metadata["tokens"],
        Value::Array {
            kind: 8,
            items: vec![Value::String("a"), Value::String("β")]
        }
    );
    for name in ["f32", "f16", "bf16"] {
        assert_eq!(g.tensor(name).unwrap().decode().unwrap(), vec![1.5, -2.0]);
    }
    let q4: Vec<_> = (-8..8)
        .chain((-8..8).rev())
        .map(|x| x as f32 / 2.0)
        .collect();
    assert_eq!(g.tensor("q4").unwrap().decode().unwrap(), q4);
    assert_eq!(
        g.tensor("q8").unwrap().decode().unwrap(),
        (-16..16).map(|x| -x as f32).collect::<Vec<_>>()
    );
    assert_eq!(g.data_offset() % 32, 0);
    assert_eq!(g.tensor("q4").unwrap().bytes().len(), 18);
}
#[test]
fn reject_every_truncation() {
    let raw = fixture();
    for n in 0..raw.len() {
        assert!(
            parse(&raw[..n], &Limits::default()).is_err(),
            "accepted truncated {n}"
        );
    }
}
#[test]
fn reject_bad_headers() {
    let raw = fixture();
    for (at, byte) in [(0, 0), (4, 1), (8, 255), (16, 255)] {
        let mut v = raw.clone();
        v[at] = byte;
        assert!(parse(&v, &Limits::default()).is_err());
    }
    let mut v = raw.clone();
    let idx = v
        .windows(17)
        .position(|x| x == b"general.alignment")
        .unwrap()
        + 17
        + 4;
    v[idx] = 3;
    assert_eq!(
        parse(&v, &Limits::default()).unwrap_err(),
        Error::Invalid("alignment")
    );
}
#[test]
fn limits_and_offset_checks() {
    let raw = fixture();
    for lim in [
        Limits {
            max_tensors: 4,
            ..Limits::default()
        },
        Limits {
            max_metadata: 2,
            ..Limits::default()
        },
        Limits {
            max_header_bytes: 32,
            ..Limits::default()
        },
        Limits {
            max_values: 3,
            ..Limits::default()
        },
        Limits {
            max_string: 2,
            ..Limits::default()
        },
    ] {
        assert!(parse(&raw, &lim).is_err());
    }
    let lim = Limits {
        max_elements: 31,
        ..Limits::default()
    };
    let g = parse(&raw, &lim).unwrap();
    assert_eq!(
        g.tensor("q8").unwrap().decode(),
        Err(Error::Limit("decoded elements"))
    );
    let pos = raw.windows(3).position(|x| x == b"q4\x01").unwrap() + 2 + 4 + 8 + 4;
    let mut broken = raw.clone();
    broken[pos] = 97;
    assert_eq!(
        parse(&broken, &Limits::default()).unwrap_err(),
        Error::Invalid("tensor offset")
    );
}
#[test]
fn randomized_mutations_never_panic() {
    let raw = fixture();
    let mut seed = 49u64;
    for _ in 0..3000 {
        seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1);
        let mut v = raw.clone();
        let p = (seed as usize) % v.len();
        v[p] ^= (seed >> 32) as u8;
        let limits = Limits {
            max_values: 1000,
            max_metadata: 100,
            max_tensors: 100,
            max_string: 1000,
            ..Limits::default()
        };
        if let Ok(g) = parse(&v, &limits) {
            for d in g.descriptors() {
                let _ = g.tensor(d.name).unwrap().decode();
            }
        }
    }
}
#[test]
fn metadata_only_and_shape() {
    let mut v = b"GGUF".to_vec();
    u32v(&mut v, 2);
    u64v(&mut v, 0);
    u64v(&mut v, 0);
    assert_eq!(parse(&v, &Limits::default()).unwrap().data_offset(), 24);
    let mut v = b"GGUF".to_vec();
    u32v(&mut v, 3);
    u64v(&mut v, 1);
    u64v(&mut v, 0);
    string(&mut v, "matrix");
    u32v(&mut v, 2);
    u64v(&mut v, 2);
    u64v(&mut v, 3);
    u32v(&mut v, 0);
    u64v(&mut v, 0);
    pad(&mut v);
    v.extend([0; 32]);
    let g = parse(&v, &Limits::default()).unwrap();
    assert_eq!(g.descriptors()[0].row_major_shape(), vec![3, 2]);
}

#[test]
fn upstream_quantization_bit_patterns() {
    let raw = fixture();
    let g = parse(&raw, &Limits::default()).unwrap();
    let lines = include_str!("upstream-quant-bits.txt");
    for (name, line) in ["q4", "q8"].into_iter().zip(lines.lines()) {
        let expected: Vec<_> = line
            .split_whitespace()
            .map(|s| u32::from_str_radix(s, 16).unwrap())
            .collect();
        let actual: Vec<_> = g
            .tensor(name)
            .unwrap()
            .decode()
            .unwrap()
            .into_iter()
            .map(f32::to_bits)
            .collect();
        assert_eq!(actual, expected);
    }
}
