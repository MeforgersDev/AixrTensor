use aixr_compact_decoder::{
    fixed_fma32_dot, fixed_fma32_softmax, fixed_fma32_swiglu, rotary_recurrent_f32,
};
use std::io::{Cursor, Read};
fn word(c: &mut Cursor<Vec<u8>>) -> u32 {
    let mut b = [0; 4];
    c.read_exact(&mut b).unwrap();
    u32::from_le_bytes(b)
}
fn f(c: &mut Cursor<Vec<u8>>) -> f32 {
    f32::from_bits(word(c))
}
fn vector(c: &mut Cursor<Vec<u8>>, n: usize) -> Vec<f32> {
    (0..n).map(|_| f(c)).collect()
}
#[test]
fn fixed_math_checks_shape_mask_and_simple_exact_values() {
    assert_eq!(fixed_fma32_dot(&[2.; 32], &[3.; 32]).unwrap(), 192.);
    assert!(fixed_fma32_dot(&[1.; 31], &[1.; 31]).is_err());
    assert!(fixed_fma32_dot(&[f32::INFINITY; 32], &[1.; 32]).is_err());
    let s = fixed_fma32_softmax(&[
        0.,
        f32::NEG_INFINITY,
        0.,
        f32::NEG_INFINITY,
        0.,
        f32::NEG_INFINITY,
        0.,
        f32::NEG_INFINITY,
    ])
    .unwrap();
    assert_eq!(s, vec![0.25, 0., 0.25, 0., 0.25, 0., 0.25, 0.]);
    assert!(fixed_fma32_softmax(&[f32::NEG_INFINITY; 8]).is_err());
    assert!(fixed_fma32_softmax(&[f32::INFINITY; 8]).is_err());
    let mut a = [0.; 8];
    fixed_fma32_swiglu(&mut a, &[1.; 8]).unwrap();
    assert_eq!(a, [0.; 8]);
    assert!(fixed_fma32_swiglu(&mut [1.; 7], &[1.; 7]).is_err());
    let mut q = [1., 2., 3., 4.];
    rotary_recurrent_f32(&mut q, 4, 10000., [0; 3], false).unwrap();
    assert_eq!(q, [1., 2., 3., 4.]);
    assert!(rotary_recurrent_f32(&mut q, 3, 10000., [0; 3], false).is_err());
}
#[test]
#[ignore = "requires independently generated pinned GGML numerical fixture"]
fn fixed_fma32_matches_actual_reference_primitives() {
    let mut c = Cursor::new(std::fs::read(std::env::var("AIXR_FMA32_REFERENCE").unwrap()).unwrap());
    let cases = word(&mut c);
    assert_eq!(cases, 84);
    let mut checked = [0usize; 3];
    for _ in 0..cases {
        let op = word(&mut c) as usize;
        let n = word(&mut c) as usize;
        assert!(op < 3 && n <= 1536);
        let mut a = vector(&mut c, n);
        let actual = match op {
            0 => vec![fixed_fma32_dot(&a, &vector(&mut c, n)).unwrap()],
            1 => fixed_fma32_softmax(&a).unwrap(),
            2 => {
                fixed_fma32_swiglu(&mut a, &vector(&mut c, n)).unwrap();
                a
            }
            _ => unreachable!(),
        };
        let expected = vector(&mut c, actual.len());
        for (got, want) in actual.iter().zip(&expected) {
            assert_eq!(got.to_bits(), want.to_bits(), "operation {op}, width {n}");
        }
        checked[op] += actual.len();
    }
    assert_eq!(c.position(), c.get_ref().len() as u64);
    println!(
        "Actual GGML F32 primitives: {cases} cases, exact dot/softmax/SwiGLU scalars {checked:?}"
    );
}
#[test]
#[ignore = "requires independent actual model RoPE trace fixture"]
fn recurrent_rope_matches_actual_pretrained_reference() {
    let mut c = Cursor::new(std::fs::read(std::env::var("AIXR_ROPE_REFERENCE").unwrap()).unwrap());
    let cases = word(&mut c);
    assert_eq!(cases, 12);
    let mut checked = 0;
    for _ in 0..cases {
        let start = word(&mut c) as usize;
        let width = word(&mut c) as usize;
        let heads = word(&mut c) as usize;
        let tokens = word(&mut c) as usize;
        assert_eq!(width, 64);
        assert!((1..=9).contains(&heads) && (1..=64).contains(&tokens));
        let mut values = vector(&mut c, width * heads * tokens);
        let expected = vector(&mut c, values.len());
        for (i, row) in values.chunks_exact_mut(width * heads).enumerate() {
            rotary_recurrent_f32(row, width, 100000., [start + i; 3], false).unwrap();
        }
        for (got, want) in values.iter().zip(expected) {
            assert_eq!(got.to_bits(), want.to_bits());
            checked += 1;
        }
    }
    assert_eq!(c.position(), c.get_ref().len() as u64);
    assert_eq!(checked, 105984);
    println!("Actual pretrained RoPE: {cases} tensors, {checked} exact F32 values");
}
