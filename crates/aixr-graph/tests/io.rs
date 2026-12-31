use aixr_graph::{
    io::{encode_safetensors, parse_json_inputs, parse_safetensors},
    schema::{FloatType, Scalar, TensorSet},
    Limits, TensorData,
};

fn container(header: &str, payload: &[u8]) -> Vec<u8> {
    let mut data = (header.len() as u64).to_le_bytes().to_vec();
    data.extend_from_slice(header.as_bytes());
    data.extend_from_slice(payload);
    data
}
#[test]
fn generated_safetensors_roundtrip_mixed_empty_and_nonfinite() {
    let limits = Limits::default();
    let original = TensorSet::from([
        (
            "a".into(),
            TensorData {
                shape: vec![2],
                dtype: FloatType::F32,
                data: vec![Scalar::Number(1.25), Scalar::from_value(f64::NEG_INFINITY)],
            },
        ),
        (
            "b".into(),
            TensorData {
                shape: vec![],
                dtype: FloatType::F64,
                data: vec![Scalar::from_value(f64::NAN)],
            },
        ),
        (
            "empty".into(),
            TensorData {
                shape: vec![2, 0],
                dtype: FloatType::F32,
                data: vec![],
            },
        ),
    ]);
    let bytes = encode_safetensors(&original, &limits).unwrap();
    let loaded = parse_safetensors(&bytes, &limits).unwrap();
    assert_eq!(loaded["a"].data[0].value(), 1.25);
    assert_eq!(loaded["a"].data[1].value(), f64::NEG_INFINITY);
    assert!(loaded["b"].data[0].value().is_nan());
    assert_eq!(loaded["empty"].shape, [2, 0]);
}
#[test]
fn independently_constructed_safetensors() {
    let mut payload = 1.25f32.to_le_bytes().to_vec();
    payload.extend_from_slice(&(-3f32).to_le_bytes());
    let data = container(
        r#"{"__metadata__":{"name":"test"},"a":{"dtype":"F32","shape":[2],"data_offsets":[0,8]}}"#,
        &payload,
    );
    let out = parse_safetensors(&data, &Limits::default()).unwrap();
    assert_eq!(out["a"].data[0].value(), 1.25);
    assert_eq!(out["a"].data[1].value(), -3.);
}
#[test]
fn malformed_safetensors_rejected() {
    let limits = Limits::default();
    assert!(parse_safetensors(&[0; 7], &limits).is_err());
    assert!(parse_safetensors(&u64::MAX.to_le_bytes(), &limits).is_err());
    let cases = [
        (
            r#"{"a":{"dtype":"F32","shape":[1],"data_offsets":[0,5]}}"#,
            vec![0; 5],
        ),
        (
            r#"{"a":{"dtype":"F32","shape":[1],"data_offsets":[2,6]}}"#,
            vec![0; 6],
        ),
        (
            r#"{"a":{"dtype":"F32","shape":[1],"data_offsets":[0,4]},"b":{"dtype":"F32","shape":[1],"data_offsets":[0,4]}}"#,
            vec![0; 4],
        ),
        (
            r#"{"a":{"dtype":"F32","shape":[1],"data_offsets":[0,4]},"a":{"dtype":"F32","shape":[1],"data_offsets":[0,4]}}"#,
            vec![0; 4],
        ),
        (
            r#"{"a":{"dtype":"F16","shape":[1],"data_offsets":[0,2]}}"#,
            vec![0; 2],
        ),
        (
            r#"{"a":{"dtype":"F32","shape":[1],"data_offsets":[0,4]}}"#,
            vec![0; 8],
        ),
        (r#"{"__metadata__":{"a":1}}"#, vec![]),
        (
            r#"{"a":{"dtype":"F32","shape":[1],"data_offsets":[4,0]}}"#,
            vec![0; 4],
        ),
        (
            r#"{"a":{"dtype":"F32","shape":[10000000000],"data_offsets":[0,4]}}"#,
            vec![0; 4],
        ),
    ];
    for (header, payload) in cases {
        assert!(
            parse_safetensors(&container(header, &payload), &limits).is_err(),
            "{header}"
        );
    }
}
#[test]
fn json_inputs_duplicate_keys_and_nonfinite_rejected_or_explicit() {
    let limits = Limits::default();
    assert!(parse_json_inputs(br#"{"x":{"shape":[1],"dtype":"f32","data":[0]},"x":{"shape":[1],"dtype":"f32","data":[0]}}"#,&limits).is_err());
    assert!(parse_json_inputs(
        br#"{"x":{"shape":[1],"dtype":"f32","data":[null]}}"#,
        &limits
    )
    .is_err());
    assert!(parse_json_inputs(
        br#"{"x":{"shape":[1],"dtype":"f32","data":[1e300]}}"#,
        &limits
    )
    .is_err());
    let result = parse_json_inputs(
        br#"{"x":{"shape":[3],"dtype":"f64","data":["nan","+inf","-inf"]}}"#,
        &limits,
    )
    .unwrap();
    assert!(result["x"].data[0].value().is_nan());
    assert_eq!(result["x"].data[1].value(), f64::INFINITY);
}
