// SPDX-License-Identifier: AGPL-3.0-only
use aixr_autograd::{GraphAdLimits, Tape};
use aixr_core::{
    ops::{self, AttentionMask, StreamingAttentionDropout, StreamingAttentionOptions},
    DType, Tensor,
};

#[test]
fn native_streaming_tape_recomputes_and_owns_mask() {
    let mut t = Tape::new();
    let q0 = Tensor::from_f64(vec![0.2, -0.4, 0.6, 0.3], &[1, 2, 1, 2]).unwrap();
    let k0 = Tensor::from_f64(vec![0.9, -0.2, 0.3, 0.7], &[1, 1, 2, 2]).unwrap();
    let v0 = Tensor::from_f64(vec![1.0, 3.0], &[1, 1, 2, 1]).unwrap();
    let q = t.variable(q0.clone()).unwrap();
    let k = t.variable(k0.clone()).unwrap();
    let v = t.variable(v0.clone()).unwrap();
    let mut mask = vec![true, true];
    let shape = [1, 1, 1, 2];
    let cfg = StreamingAttentionOptions {
        causal: true,
        causal_offset: 1,
        mask: Some(AttentionMask {
            values: &mask,
            shape: &shape,
        }),
        grouped_query_heads: true,
        dropout: Some(StreamingAttentionDropout {
            probability: 0.2,
            seed: 73,
        }),
        ..Default::default()
    };
    let out = t.streaming_attention(&q, &k, &v, cfg).unwrap();
    let seed = Tensor::from_f64(vec![0.4, 0.9], &[1, 2, 1, 1]).unwrap();
    let expected = ops::streaming_attention_backward(&q0, &k0, &v0, &seed, cfg).unwrap();
    // Mutating the caller's mask is not allowed to change backward.
    mask.fill(false);
    let got = t.backward_with_seed(&out, &seed).unwrap();
    for (actual, reference) in [
        (got.get(&q).unwrap().unwrap(), expected.query),
        (got.get(&k).unwrap().unwrap(), expected.key),
        (got.get(&v).unwrap().unwrap(), expected.value),
    ] {
        assert_eq!(
            actual.to_vec_f64().unwrap(),
            reference.to_vec_f64().unwrap()
        );
    }
    let again = t.backward_with_seed(&out, &seed).unwrap();
    assert_eq!(
        again.get(&q).unwrap().unwrap().to_vec_f64().unwrap(),
        got.get(&q).unwrap().unwrap().to_vec_f64().unwrap()
    );
    // Recorded VJP retains both primal values and the actual seed handle.
    let seedvar = t.variable(seed).unwrap();
    let recorded = t
        .vjp_graph(&out, &seedvar, GraphAdLimits::default())
        .unwrap();
    let dq = recorded.get(&q).unwrap().unwrap();
    assert!(t.requires_grad(&dq).unwrap());
    assert_eq!(
        t.value(&dq).unwrap().to_vec_f64().unwrap(),
        got.get(&q).unwrap().unwrap().to_vec_f64().unwrap()
    );
    let d = Tensor::ones(q0.shape(), DType::F64).unwrap();
    let zero_k = Tensor::zeros(k0.shape(), DType::F64).unwrap();
    let zero_v = Tensor::zeros(v0.shape(), DType::F64).unwrap();
    let dir = t.constant(d.clone()).unwrap();
    let mask = [true, true];
    let cfg = StreamingAttentionOptions {
        causal: true,
        causal_offset: 1,
        grouped_query_heads: true,
        mask: Some(AttentionMask {
            values: &mask,
            shape: &shape,
        }),
        dropout: Some(StreamingAttentionDropout {
            probability: 0.2,
            seed: 73,
        }),
        ..Default::default()
    };
    let tangent = ops::StreamingAttentionTangents {
        query: &d,
        key: &zero_k,
        value: &zero_v,
    };
    let expected_h = ops::streaming_attention_vjp_jvp(
        &q0,
        &k0,
        &v0,
        t.value(&seedvar).unwrap(),
        tangent,
        None,
        cfg,
    )
    .unwrap();
    let got_h = t
        .jvp_graph(&dq, &[(q.clone(), dir.clone())], GraphAdLimits::default())
        .unwrap();
    assert_eq!(
        t.value(&got_h).unwrap().to_vec_f64().unwrap(),
        expected_h.query.to_vec_f64().unwrap()
    );
    let expected_j = ops::streaming_attention_jvp(&q0, &k0, &v0, tangent, cfg).unwrap();
    let j = t
        .jvp_graph(&out, &[(q.clone(), dir)], GraphAdLimits::default())
        .unwrap();
    assert_eq!(
        t.value(&j).unwrap().to_vec_f64().unwrap(),
        expected_j.to_vec_f64().unwrap()
    );
    let rev = t.backward_with_seed(&dq, &d).unwrap();
    assert_eq!(
        rev.get(&seedvar).unwrap().unwrap().to_vec_f64().unwrap(),
        expected_j.to_vec_f64().unwrap()
    );
    assert_eq!(
        rev.get(&q).unwrap().unwrap().to_vec_f64().unwrap(),
        expected_h.query.to_vec_f64().unwrap()
    );
    // Third order rejects, rather than returning a detached leaf.
    let len = t.len();
    assert!(t.backward_with_seed(&got_h, &d).is_err());
    assert_eq!(t.len(), len);
}

#[test]
fn shared_qk_leaf_accumulates_both_adjoint_edges() {
    let mut t = Tape::new();
    let x = Tensor::from_f32(vec![0.2, 0.1, 0.4, 0.8], &[2, 2]).unwrap();
    let v0 = Tensor::from_f32(vec![1., 2.], &[2, 1]).unwrap();
    let q = t.variable(x.clone()).unwrap();
    let v = t.constant(v0.clone()).unwrap();
    let cfg = StreamingAttentionOptions::default();
    let out = t.streaming_attention(&q, &q, &v, cfg).unwrap();
    let seed = Tensor::ones(&[2, 1], DType::F32).unwrap();
    let refg = ops::streaming_attention_backward(&x, &x, &v0, &seed, cfg).unwrap();
    let expected = ops::add(&refg.query, &refg.key).unwrap();
    let g = t.backward_with_seed(&out, &seed).unwrap();
    assert_eq!(
        g.get(&q).unwrap().unwrap().to_vec_f32().unwrap(),
        expected.to_vec_f32().unwrap()
    );
    assert!(g.get(&v).unwrap().is_none());
    let other = Tape::new();
    assert!(other.value(&q).is_err());
}

#[test]
fn mixed_dtype_and_shared_input_recorded_hvp() {
    let mut t = Tape::new();
    let x = Tensor::from_f32(vec![0.2, 0.7, -0.4, 0.1], &[2, 2]).unwrap();
    let v0 = Tensor::from_f64(vec![0.3, 1.4], &[2, 1]).unwrap();
    let q = t.variable(x.clone()).unwrap();
    let v = t.variable(v0.clone()).unwrap();
    let out = t
        .streaming_attention(&q, &q, &v, StreamingAttentionOptions::default())
        .unwrap();
    let u = Tensor::from_f64(vec![0.5, -0.7], &[2, 1]).unwrap();
    let seedu = t.variable(u.clone()).unwrap();
    let recorded = t.vjp_graph(&out, &seedu, GraphAdLimits::default()).unwrap();
    let dx = Tensor::from_f32(vec![-0.2, 0.3, 0.4, -0.6], x.shape()).unwrap();
    let dxv = t.variable(dx.clone()).unwrap();
    let dd = dx.cast(DType::F64).unwrap();
    let zv = Tensor::zeros(v0.shape(), DType::F64).unwrap();
    let d = ops::StreamingAttentionTangents {
        query: &dd,
        key: &dd,
        value: &zv,
    };
    let expected = ops::streaming_attention_vjp_jvp(
        &x,
        &x,
        &v0,
        &u,
        d,
        None,
        StreamingAttentionOptions::default(),
    )
    .unwrap();
    let hvp = t
        .jvp_graph(
            &recorded.get(&q).unwrap().unwrap(),
            &[(q.clone(), dxv.clone())],
            GraphAdLimits::default(),
        )
        .unwrap();
    // Each original contribution is cast to F32 before summing in tape.
    let want = ops::add(
        &expected.query.cast(DType::F32).unwrap(),
        &expected.key.cast(DType::F32).unwrap(),
    )
    .unwrap();
    assert_eq!(
        t.value(&hvp).unwrap().to_vec_f32().unwrap(),
        want.to_vec_f32().unwrap()
    );
    let j = t
        .jvp_graph(&out, &[(q.clone(), dxv.clone())], GraphAdLimits::default())
        .unwrap();
    let rev = t.backward_with_seed(&j, &u).unwrap();
    assert_eq!(
        rev.get(&q).unwrap().unwrap().to_vec_f32().unwrap(),
        want.to_vec_f32().unwrap()
    );
    let g =
        ops::streaming_attention_backward(&x, &x, &v0, &u, StreamingAttentionOptions::default())
            .unwrap();
    let want_d = ops::add(&g.query, &g.key)
        .unwrap()
        .cast(DType::F32)
        .unwrap();
    assert_eq!(
        rev.get(&dxv).unwrap().unwrap().to_vec_f32().unwrap(),
        want_d.to_vec_f32().unwrap()
    );
}
