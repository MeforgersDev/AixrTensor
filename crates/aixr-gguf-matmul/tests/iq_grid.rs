use aixr_gguf::{IqGridBlock, Type};
use aixr_gguf_matmul::Matrix;

const FORMATS: [(Type, usize); 7] = [
    (Type::Iq2Xxs, 66),
    (Type::Iq2Xs, 74),
    (Type::Iq2S, 82),
    (Type::Iq3Xxs, 98),
    (Type::Iq3S, 110),
    (Type::Iq1S, 50),
    (Type::Iq1M, 56),
];

#[test]
fn wire_width_and_signed_zero_and_nonfinite_guards() {
    for (ty, b) in FORMATS {
        assert_eq!(ty.block(), (256, b));
        let z = vec![0; b];
        let r = IqGridBlock::new(ty, &z).unwrap();
        assert!(r.has_finite_scale());
        assert!(r.values().all(|v| v == 0.));
        assert_eq!(r.value(256), None);
        assert!(IqGridBlock::new(ty, &z[..b - 1]).is_err());
        let mut actual = z.clone();
        if ty == Type::Iq1M {
            actual[51] = 0;
            actual[53] = 0xc0;
            actual[55] = 0x70;
        } else {
            actual[..2].copy_from_slice(&0x7c00u16.to_le_bytes());
        }
        assert!(!IqGridBlock::new(ty, &actual).unwrap().has_finite_scale());
        assert!(Matrix::new(ty, 1, 256, &actual, Default::default()).is_err());
    }
}

#[test]
fn zero_grid_independent_closed_form_and_direct_products() {
    for (ty, b) in FORMATS {
        let mut raw = vec![0; b];
        if ty == Type::Iq1M {
            raw[53] = 0xc0;
            raw[55] = 0x30;
        } else {
            raw[..2].copy_from_slice(&0x3c00u16.to_le_bytes());
        }
        // Grid index 0 values from public wire specification; independently
        // check the all-zero control word formula (scale=1 and sign positive).
        let expected = match ty {
            Type::Iq2Xxs | Type::Iq2Xs | Type::Iq2S => 1.,
            Type::Iq3Xxs => 1.,
            Type::Iq3S => 1.,
            Type::Iq1S | Type::Iq1M => -0.875,
            _ => unreachable!(),
        };
        let v = IqGridBlock::new(ty, &raw).unwrap();
        for x in v.values() {
            assert_eq!(x, expected, "{ty:?}")
        }
        let m = Matrix::new(ty, 1, 256, &raw, Default::default()).unwrap();
        let input = vec![0.25; 256];
        let result = m.matmul(&input, 1, Default::default()).unwrap();
        assert_eq!(result.values, [64. * expected]);
        assert_eq!(result.stats.weight_payload_bytes, b);
    }
}

#[test]
fn deterministic_native_encoder_and_exact_wire_roundtrip() {
    use aixr_gguf::encoder::{decode_block, encode_block, EncodeType};
    let formats = [
        EncodeType::Iq2Xxs,
        EncodeType::Iq2Xs,
        EncodeType::Iq2S,
        EncodeType::Iq3Xxs,
        EncodeType::Iq3S,
        EncodeType::Iq1S,
        EncodeType::Iq1M,
    ];
    let x = (0..256)
        .map(|i| ((i * 73 + 31) % 257) as f32 / 128. - 1.)
        .collect::<Vec<_>>();
    let w = (0..256)
        .map(|i| if i % 7 == 0 { 0.125 } else { 1. })
        .collect::<Vec<_>>();
    let zero_energy = x
        .iter()
        .zip(&w)
        .map(|(&x, &w)| w * f64::from(x).powi(2))
        .sum::<f64>();
    for fmt in formats {
        let ty = fmt.dtype();
        let mut raw = vec![0; ty.block().1];
        let mut other = raw.clone();
        encode_block(fmt, &x, &w, &mut raw).unwrap();
        encode_block(fmt, &x, &w, &mut other).unwrap();
        assert_eq!(raw, other, "{ty:?}");
        let v = IqGridBlock::new(ty, &raw).unwrap();
        assert!(v.has_finite_scale());
        let mut decoded = vec![0.; 256];
        decode_block(ty, &raw, &mut decoded).unwrap();
        assert_eq!(decoded, v.values().collect::<Vec<_>>());
        let loss = x
            .iter()
            .zip(&decoded)
            .zip(&w)
            .map(|((&x, &q), &w)| w * (f64::from(x) - f64::from(q)).powi(2))
            .sum::<f64>();
        assert!(
            loss < zero_energy * 0.8,
            "{ty:?} loss {loss} energy {zero_energy}"
        );
        let mut bad = x.clone();
        bad[10] = f32::NAN;
        assert!(encode_block(fmt, &bad, &w, &mut other).is_err());
        assert!(encode_block(fmt, &x[..255], &w, &mut other).is_err());
        let mut neg = w.clone();
        neg[100] = -1.;
        assert!(encode_block(fmt, &x, &neg, &mut other).is_err());
    }
}
