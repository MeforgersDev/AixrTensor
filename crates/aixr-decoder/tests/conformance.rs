use aixr_decoder::*;
fn config(q: usize, k: usize) -> Config {
    Config {
        vocab: 7,
        width: 8,
        layers: 2,
        query_heads: q,
        kv_heads: k,
        hidden: 11,
        max_sequence: 12,
        rope_base: 10000.,
        epsilon: 1e-5,
        max_elements: 100_000,
    }
}
struct Seed(u64);
impl Seed {
    fn value(&mut self) -> f64 {
        self.0 = self
            .0
            .wrapping_mul(6364136223846793005)
            .wrapping_add(1442695040888963407);
        ((self.0 >> 11) as f64 / (1u64 << 53) as f64 - 0.5) * 0.6
    }
    fn vec<T: Real>(&mut self, n: usize) -> Vec<T> {
        (0..n).map(|_| T::from_f64(self.value())).collect()
    }
}
fn weights<T: Real>(c: &Config, seed: u64) -> Weights<T> {
    let mut rng = Seed(seed);
    let d = c.width;
    let k = c.kv_width().unwrap();
    let h = c.hidden;
    Weights {
        embedding: rng.vec(c.vocab * d),
        layers: (0..c.layers)
            .map(|_| LayerWeights {
                attention_norm: rng.vec::<T>(d).into_iter().map(|v| v + T::one()).collect(),
                query: rng.vec(d * d),
                key: rng.vec(k * d),
                value: rng.vec(k * d),
                attention_out: rng.vec(d * d),
                ffn_norm: rng.vec::<T>(d).into_iter().map(|v| v + T::one()).collect(),
                gate: rng.vec(h * d),
                up: rng.vec(h * d),
                down: rng.vec(d * h),
            })
            .collect(),
        final_norm: rng.vec::<T>(d).into_iter().map(|v| v + T::one()).collect(),
        output: rng.vec(c.vocab * d),
    }
}
fn close(a: f64, b: f64, tol: f64) {
    assert!((a - b).abs() < tol * (1. + b.abs()), "{a} != {b}");
}
fn oracle(c: &Config, w: &Weights<f64>, tokens: &[usize]) -> Vec<Vec<f64>> {
    let d = c.width;
    let hd = d / c.query_heads;
    let kw = c.kv_heads * hd;
    let n = tokens.len();
    fn mv(m: &[f64], v: &[f64]) -> Vec<f64> {
        let mut y = vec![0.; m.len() / v.len()];
        // Column-major traversal of the row-major matrix, independently.
        for (j, x) in v.iter().enumerate() {
            for i in 0..y.len() {
                y[i] += x * m[i * v.len() + j];
            }
        }
        y
    }
    fn norm(x: &[f64], w: &[f64], eps: f64) -> Vec<f64> {
        let denom = (x.iter().map(|v| v.powi(2)).sum::<f64>() / x.len() as f64 + eps).sqrt();
        (0..x.len()).map(|i| w[i] * x[i] / denom).collect()
    }
    let mut states: Vec<Vec<f64>> = tokens
        .iter()
        .map(|&t| w.embedding[t * d..(t + 1) * d].to_vec())
        .collect();
    for l in &w.layers {
        let mut queries = vec![vec![0.; d]; n];
        let mut keys = vec![vec![0.; kw]; n];
        let mut values = vec![vec![0.; kw]; n];
        for i in 0..n {
            let z = norm(&states[i], &l.attention_norm, c.epsilon);
            queries[i] = mv(&l.query, &z);
            keys[i] = mv(&l.key, &z);
            values[i] = mv(&l.value, &z);
            for target in [&mut queries[i], &mut keys[i]] {
                for j in (0..target.len()).step_by(2) {
                    let angle = i as f64 / c.rope_base.powf((j % hd) as f64 / hd as f64);
                    let a = target[j];
                    let b = target[j + 1];
                    target[j] = angle.cos() * a - angle.sin() * b;
                    target[j + 1] = angle.sin() * a + angle.cos() * b;
                }
            }
        }
        for i in 0..n {
            let mut joined = vec![0.; d];
            for h in 0..c.query_heads {
                let kh = h * c.kv_heads / c.query_heads;
                // Moderate fixture weights allow direct exp without max shift.
                let probabilities: Vec<f64> = (0..=i)
                    .map(|t| {
                        let score = (0..hd)
                            .map(|j| queries[i][h * hd + j] * keys[t][kh * hd + j])
                            .sum::<f64>();
                        (score / (hd as f64).sqrt()).exp()
                    })
                    .collect();
                let sum: f64 = probabilities.iter().sum();
                for j in 0..hd {
                    joined[h * hd + j] = (0..=i)
                        .map(|t| probabilities[t] * values[t][kh * hd + j])
                        .sum::<f64>()
                        / sum;
                }
            }
            let a = mv(&l.attention_out, &joined);
            for (x, a) in states[i].iter_mut().zip(a) {
                *x += a;
            }
            let x = norm(&states[i], &l.ffn_norm, c.epsilon);
            let a = mv(&l.gate, &x);
            let b = mv(&l.up, &x);
            let y: Vec<_> = a
                .iter()
                .zip(b)
                .map(|(&a, b)| a * b / (1. + (-a).exp()))
                .collect();
            let down = mv(&l.down, &y);
            for (x, a) in states[i].iter_mut().zip(down) {
                *x += a;
            }
        }
    }
    states
        .iter()
        .map(|x| mv(&w.output, &norm(x, &w.final_norm, c.epsilon)))
        .collect()
}
#[test]
fn scalar_oracle_and_incremental_exact() {
    for (q, k) in [(1, 1), (2, 1), (2, 2), (4, 1), (4, 2), (4, 4)] {
        let c = config(q, k);
        for seed in 1..=12 {
            let w = weights(&c, seed);
            let expected = oracle(&c, &w, &[3, 1, 6, 0, 2, 2]);
            let m = Model::new(c.clone(), w).unwrap();
            let full = m.prefill(&[3, 1, 6, 0, 2, 2]).unwrap();
            let mut cache = m.session().unwrap();
            let mut inc = cache.append(&[3, 1]).unwrap();
            inc.push(cache.decode(6).unwrap());
            inc.extend(cache.append(&[0, 2, 2]).unwrap());
            assert_eq!(full, inc);
            for (row, expected) in full.iter().zip(expected) {
                for (&a, b) in row.iter().zip(expected) {
                    close(a, b, 2e-12);
                }
            }
            assert_eq!(
                cache.cache_bytes().unwrap(),
                6 * c.layers * c.kv_width().unwrap() * 2 * 8
            );
        }
    }
}
#[test]
fn native_f32_against_f64_and_cache() {
    let c = config(4, 2);
    for seed in 0..20 {
        let tokens = [5, 3, 5, 0, 1, 6, 3];
        let m = Model::new(c.clone(), weights::<f32>(&c, seed)).unwrap();
        let full = m.prefill(&tokens).unwrap();
        let mut cache = m.session().unwrap();
        assert_eq!(full, cache.append(&tokens).unwrap());
        let expected = oracle(&c, &weights(&c, seed), &tokens);
        for (row, e) in full.iter().zip(expected) {
            for (&a, b) in row.iter().zip(e) {
                close(f64::from(a), b, 3e-5);
            }
        }
        assert_eq!(
            cache.cache_bytes().unwrap(),
            tokens.len() * c.layers * c.kv_width().unwrap() * 2 * 4
        );
    }
}
#[test]
fn no_future_information_and_context_dependence() {
    let c = config(4, 2);
    let m = Model::new(c.clone(), weights::<f64>(&c, 123)).unwrap();
    let a = m.prefill(&[1, 2, 3, 4]).unwrap();
    let b = m.prefill(&[1, 2, 6, 0]).unwrap();
    assert_eq!(a[..2], b[..2]);
    let c = m.prefill(&[5, 2, 3, 4]).unwrap();
    assert_ne!(a[3], c[3]);
}
#[test]
fn rewind_reset_and_invalid_append_atomic() {
    let c = config(2, 1);
    let m = Model::new(c.clone(), weights::<f64>(&c, 42)).unwrap();
    let mut s = m.session().unwrap();
    s.append(&[1, 2, 3]).unwrap();
    let bytes = s.cache_bytes().unwrap();
    assert_eq!(s.append(&[4, 99]), Err(Error::Token(99)));
    assert_eq!(s.position(), 3);
    assert_eq!(s.cache_bytes().unwrap(), bytes);
    assert_eq!(s.append(&[0; 10]), Err(Error::Limit));
    assert_eq!(s.position(), 3);
    assert_eq!(s.rewind(4), Err(Error::Invalid("rewind past cache")));
    s.rewind(1).unwrap();
    let suffix = s.append(&[5, 0]).unwrap();
    assert_eq!(suffix, m.prefill(&[1, 5, 0]).unwrap()[1..]);
    s.reset();
    assert_eq!(s.cache_bytes().unwrap(), 0);
    assert_eq!(s.position(), 0);
    assert_eq!(s.decode(1).unwrap(), m.prefill(&[1]).unwrap()[0]);
    assert!(s.append(&[]).unwrap().is_empty());
    assert_eq!(s.position(), 1);
}
#[test]
fn numeric_failure_rolls_back_partial_append() {
    let c = config(4, 2);
    let mut w = weights::<f64>(&c, 19);
    w.embedding[2 * c.width..3 * c.width].fill(f64::MAX);
    let m = Model::new(c, w).unwrap();
    let mut s = m.session().unwrap();
    s.decode(1).unwrap();
    assert_eq!(s.append(&[3, 2]), Err(Error::Nonfinite));
    assert_eq!(s.position(), 1);
    assert_eq!(s.decode(4).unwrap(), m.prefill(&[1, 4]).unwrap()[1]);
}
#[test]
fn checked_config_and_weights() {
    let c = config(2, 1);
    for bad in [
        Config {
            query_heads: 3,
            ..c.clone()
        },
        Config {
            kv_heads: 3,
            ..c.clone()
        },
        Config {
            width: 7,
            ..c.clone()
        },
        Config {
            max_elements: 3,
            ..c.clone()
        },
        Config {
            epsilon: 0.,
            ..c.clone()
        },
        Config {
            rope_base: f64::NAN,
            ..c.clone()
        },
        Config {
            vocab: usize::MAX,
            ..c.clone()
        },
    ] {
        assert!(bad.validate().is_err());
    }
    let mut w = weights::<f32>(&c, 0);
    w.layers[0].key.pop();
    assert_eq!(Model::new(c.clone(), w).unwrap_err(), Error::Shape("key"));
    let mut w = weights::<f32>(&c, 0);
    w.output[0] = f32::INFINITY;
    assert_eq!(Model::new(c.clone(), w).unwrap_err(), Error::Nonfinite);
    let mut tiny = c.clone();
    tiny.epsilon = 1e-100;
    assert_eq!(
        Model::new(tiny, weights::<f32>(&c, 0)).unwrap_err(),
        Error::Invalid("epsilon in dtype")
    );
}
#[test]
fn zero_projections_leave_embedding_residual() {
    let c = config(2, 1);
    let mut w = weights::<f64>(&c, 5);
    for l in &mut w.layers {
        l.attention_out.fill(0.);
        l.down.fill(0.);
    }
    w.final_norm.fill(1.);
    let x = w.embedding[..c.width].to_vec();
    let denominator = (x.iter().map(|x| x * x).sum::<f64>() / c.width as f64 + c.epsilon).sqrt();
    let expected: Vec<_> = w
        .output
        .chunks_exact(c.width)
        .map(|row| {
            row.iter()
                .zip(&x)
                .map(|(a, b)| a * b / denominator)
                .sum::<f64>()
        })
        .collect();
    let m = Model::new(c, w).unwrap();
    let logits = m.prefill(&[0, 0]).unwrap();
    for row in logits {
        for (a, b) in row.into_iter().zip(&expected) {
            close(a, *b, 1e-13);
        }
    }
}
