use aixr_compact_decoder::t5::{relative_bucket, T5Config, T5Limits, T5Model};
use aixr_model_loader::safetensors::{parse_file, SafeFile};
use std::collections::BTreeMap;

fn config() -> T5Config {
    T5Config {
        vocab: 11,
        width: 5,
        heads: 2,
        head_width: 3,
        intermediate: 9,
        encoder_layers: 2,
        decoder_layers: 2,
        buckets: 8,
        max_distance: 16,
        epsilon: 1e-6,
    }
}
fn fixture(c: T5Config) -> Vec<u8> {
    let mut map = BTreeMap::new();
    let mut serial = 0;
    let mut insert = |name: String, shape: Vec<usize>, norm: bool| {
        let a = (0..shape.iter().product::<usize>())
            .map(|i| {
                let v = ((i * 19 + serial * 7) % 31) as f32 / 31. - 0.5;
                if norm {
                    1. + v * 0.3
                } else {
                    v * 0.8
                }
            })
            .collect::<Vec<_>>();
        serial += 1;
        map.insert(name, (shape, a));
    };
    insert("shared.weight".into(), vec![c.vocab, c.width], false);
    for (stack, layers) in [("encoder", c.encoder_layers), ("decoder", c.decoder_layers)] {
        for i in 0..layers {
            let p = format!("{stack}.block.{i}");
            let n = if stack == "decoder" { 2 } else { 1 };
            for (l, a) in [(0, "SelfAttention"), (1, "EncDecAttention")]
                .into_iter()
                .take(n)
            {
                let pre = format!("{p}.layer.{l}");
                let h = c.heads * c.head_width;
                for (name, r, col) in [
                    ("q", h, c.width),
                    ("k", h, c.width),
                    ("v", h, c.width),
                    ("o", c.width, h),
                ] {
                    insert(format!("{pre}.{a}.{name}.weight"), vec![r, col], false);
                }
                insert(format!("{pre}.layer_norm.weight"), vec![c.width], true);
            }
            let f = format!("{p}.layer.{n}");
            insert(
                format!("{f}.DenseReluDense.wi.weight"),
                vec![c.intermediate, c.width],
                false,
            );
            insert(
                format!("{f}.DenseReluDense.wo.weight"),
                vec![c.width, c.intermediate],
                false,
            );
            insert(format!("{f}.layer_norm.weight"), vec![c.width], true);
        }
        insert(
            format!("{stack}.block.0.layer.0.SelfAttention.relative_attention_bias.weight"),
            vec![c.buckets, c.heads],
            false,
        );
        insert(
            format!("{stack}.final_layer_norm.weight"),
            vec![c.width],
            true,
        );
    }
    let mut header = vec![];
    let mut data = vec![];
    for (name, (shape, values)) in map {
        let start = data.len();
        for x in values {
            data.extend(x.to_le_bytes());
        }
        header.push(format!(
            r#""{name}":{{"dtype":"F32","shape":{shape:?},"data_offsets":[{start},{}]}}"#,
            data.len()
        ));
    }
    let h = format!("{{{}}}", header.join(","));
    let mut file = (h.len() as u64).to_le_bytes().to_vec();
    file.extend(h.bytes());
    file.extend(data);
    file
}
// Separate full-sequence dense F64 algebra from the same serialized file.
// No native projection, normalization, bucket helper, cache or step calls.
struct Reference<'a> {
    file: SafeFile<'a>,
    c: T5Config,
}
type Rows = Vec<Vec<f64>>;
impl Reference<'_> {
    fn row(&self, name: &str, index: usize) -> Vec<f64> {
        let t = &self.file.tensors[name];
        let n = *t.shape.last().unwrap();
        t.bytes[index * n * 4..(index + 1) * n * 4]
            .as_chunks::<4>()
            .0
            .iter()
            .map(|b| f64::from(f32::from_le_bytes(*b)))
            .collect()
    }
    fn linear(&self, n: &str, rows: &Rows) -> Rows {
        let t = &self.file.tensors[n];
        let k = t.shape[1];
        let r = t.shape[0];
        let mut y = vec![vec![0.; r]; rows.len()];
        for (i, w) in t.bytes.chunks_exact(k * 4).enumerate() {
            for (j, b) in w.as_chunks::<4>().0.iter().enumerate() {
                let scalar = f64::from(f32::from_le_bytes(*b));
                for (x, out) in rows.iter().zip(&mut y) {
                    out[i] += x[j] * scalar;
                }
            }
        }
        y
    }
    fn norms(&self, n: &str, x: &Rows) -> Rows {
        let w = self.row(n, 0);
        x.iter()
            .map(|row| {
                let d = (row.iter().map(|x| x * x).sum::<f64>() / self.c.width as f64
                    + self.c.epsilon)
                    .sqrt();
                row.iter().zip(&w).map(|(x, w)| x * w / d).collect()
            })
            .collect()
    }
    fn sum(x: &mut Rows, y: &Rows) {
        for (x, y) in x.iter_mut().zip(y) {
            for (x, y) in x.iter_mut().zip(y) {
                *x += y;
            }
        }
    }
    fn bucket(&self, q: usize, k: usize, bi: bool) -> usize {
        let total = if bi {
            self.c.buckets / 2
        } else {
            self.c.buckets
        };
        let positive = bi && k > q;
        let d = if bi {
            q.abs_diff(k)
        } else {
            q.saturating_sub(k)
        };
        let exact = total / 2;
        let idx = if d < exact {
            d
        } else {
            let mut b = exact;
            for i in exact + 1..total {
                if d as f64
                    >= exact as f64
                        * (self.c.max_distance as f64 / exact as f64)
                            .powf((i - exact) as f64 / (total - exact) as f64)
                {
                    b = i;
                }
            }
            b
        };
        idx + if positive { total } else { 0 }
    }
    fn attention(
        &self,
        p: &str,
        x: &Rows,
        source: &Rows,
        mask: &[bool],
        causal: bool,
        relative: Option<&str>,
    ) -> Rows {
        let q = self.linear(&format!("{p}.q.weight"), x);
        let k = self.linear(&format!("{p}.k.weight"), source);
        let v = self.linear(&format!("{p}.v.weight"), source);
        let mut out = vec![vec![0.; self.c.heads * self.c.head_width]; x.len()];
        for i in 0..q.len() {
            for h in 0..self.c.heads {
                let span = h * self.c.head_width..(h + 1) * self.c.head_width;
                let scores = k
                    .iter()
                    .enumerate()
                    .map(|(j, key)| {
                        if !mask[j] || (causal && j > i) {
                            return f64::NEG_INFINITY;
                        }
                        let mut t = span.clone().map(|k| q[i][k] * key[k]).sum::<f64>();
                        if let Some(rel) = relative {
                            t += self.row(rel, self.bucket(i, j, !causal))[h];
                        }
                        t
                    })
                    .collect::<Vec<_>>();
                let offset = scores.iter().copied().fold(f64::NEG_INFINITY, f64::max);
                let probs = scores
                    .iter()
                    .map(|s| (s - offset).exp())
                    .collect::<Vec<_>>();
                let z = probs.iter().sum::<f64>();
                for k in span {
                    out[i][k] = v.iter().zip(&probs).map(|(r, p)| r[k] * p / z).sum();
                }
            }
        }
        self.linear(&format!("{p}.o.weight"), &out)
    }
    fn stack(
        &self,
        stack: &str,
        ids: &[usize],
        mask: &[bool],
        source: Option<(&Rows, &[bool])>,
    ) -> Rows {
        let mut x = ids
            .iter()
            .map(|&id| self.row("shared.weight", id))
            .collect::<Rows>();
        let decoder = source.is_some();
        let rel = format!("{stack}.block.0.layer.0.SelfAttention.relative_attention_bias.weight");
        for i in 0..if decoder {
            self.c.decoder_layers
        } else {
            self.c.encoder_layers
        } {
            let p = format!("{stack}.block.{i}");
            let z = self.norms(&format!("{p}.layer.0.layer_norm.weight"), &x);
            let y = self.attention(
                &format!("{p}.layer.0.SelfAttention"),
                &z,
                &z,
                mask,
                decoder,
                Some(&rel),
            );
            Self::sum(&mut x, &y);
            if let Some((src, m)) = source {
                let z = self.norms(&format!("{p}.layer.1.layer_norm.weight"), &x);
                let y = self.attention(
                    &format!("{p}.layer.1.EncDecAttention"),
                    &z,
                    src,
                    m,
                    false,
                    None,
                );
                Self::sum(&mut x, &y);
            }
            let ff = format!("{p}.layer.{}", if decoder { 2 } else { 1 });
            let z = self.norms(&format!("{ff}.layer_norm.weight"), &x);
            let mut y = self.linear(&format!("{ff}.DenseReluDense.wi.weight"), &z);
            for r in &mut y {
                for v in r {
                    *v = v.max(0.);
                }
            }
            Self::sum(
                &mut x,
                &self.linear(&format!("{ff}.DenseReluDense.wo.weight"), &y),
            );
        }
        self.norms(&format!("{stack}.final_layer_norm.weight"), &x)
    }
    fn logits(&self, src: &Rows, mask: &[bool], ids: &[usize]) -> Rows {
        let mut x = self.stack("decoder", ids, &vec![true; ids.len()], Some((src, mask)));
        for row in &mut x {
            for v in row {
                *v /= (self.c.width as f64).sqrt();
            }
        }
        self.linear("shared.weight", &x)
    }
}
fn compare(actual: &[f32], reference: impl Iterator<Item = f64>, tol: f64) -> f64 {
    let mut max: f64 = 0.;
    let mut n = 0;
    for (a, b) in actual.iter().zip(reference) {
        let err = (f64::from(*a) - b).abs();
        max = max.max(err);
        assert!(err <= tol * (1. + b.abs()), "{n}: {a} vs {b}, err={err}");
        n += 1;
    }
    assert_eq!(n, actual.len());
    max
}
#[test]
fn full_sequence_cache_forks_masks_and_buckets() {
    let c = config();
    let bytes = fixture(c);
    let m = T5Model::load(
        &bytes,
        c,
        T5Limits {
            max_source: 24,
            max_target: 24,
            ..Default::default()
        },
    )
    .unwrap();
    let r = Reference {
        file: parse_file(&bytes, &Default::default()).unwrap(),
        c,
    };
    for bi in [false, true] {
        for q in 0..80 {
            for k in 0..80 {
                assert_eq!(
                    relative_bucket(q, k, bi, c.buckets, c.max_distance).unwrap(),
                    r.bucket(q, k, bi)
                );
            }
        }
    }
    let mut checked = 0;
    let mut max: f64 = 0.;
    for n in [1, 2, 5, 11, 19] {
        let ids = (0..n).map(|i| (i * 3 + 1) % c.vocab).collect::<Vec<_>>();
        let mask = (0..n).map(|i| i % 3 != 1).collect::<Vec<_>>();
        let src = r.stack("encoder", &ids, &mask, None);
        let mut s = m.session(&ids, &mask).unwrap();
        max = max.max(compare(
            s.source_hidden(),
            src.iter().flatten().copied(),
            2e-5,
        ));
        checked += n * c.width;
        let prefix = (0..8).map(|i| i % c.vocab).collect::<Vec<_>>();
        let logits = r.logits(&src, &mask, &prefix);
        for (i, &id) in prefix.iter().enumerate() {
            max = max.max(compare(
                &s.step(id).unwrap(),
                logits[i].iter().copied(),
                2e-5,
            ));
            checked += c.vocab;
        }
        let mut branch = s.fork();
        assert!(s.report().source_shared && s.report().self_shared);
        let mut a = prefix.clone();
        a.push(10);
        let mut b = prefix.clone();
        b.push(2);
        let la = s.step(10).unwrap();
        let lb = branch.step(2).unwrap();
        max = max.max(compare(
            &la,
            r.logits(&src, &mask, &a)[8].iter().copied(),
            2e-5,
        ));
        max = max.max(compare(
            &lb,
            r.logits(&src, &mask, &b)[8].iter().copied(),
            2e-5,
        ));
        checked += 2 * c.vocab;
        assert!(!s.report().self_shared && s.report().source_shared);
        assert_eq!(
            s.report().cross_kv_bytes,
            n * c.decoder_layers * c.heads * c.head_width * 2 * 4
        );
        let before = s.report();
        assert!(s.step(c.vocab).is_err());
        assert_eq!(s.report(), before);
        assert_eq!(
            before.self_kv_bytes,
            9 * c.decoder_layers * c.heads * c.head_width * 2 * 4
        );
    }
    let mut s = m.session(&[1, 3, 4], &[true, false, true]).unwrap();
    let mut oracle = s.fork();
    let first = s.prefill(&[0, 1, 2]).unwrap();
    oracle.step(0).unwrap();
    oracle.step(1).unwrap();
    assert_eq!(first, oracle.step(2).unwrap());
    let before = s.report();
    assert!(s.prefill(&[1, c.vocab]).is_err());
    assert_eq!(s.report(), before);
    assert!(s.rewind(4).is_err());
    s.rewind(1).unwrap();
    assert_eq!(s.prefill(&[1, 2]).unwrap(), first);
    assert_eq!(s.step(3).unwrap(), oracle.step(3).unwrap());
    assert!(m.session(&[1], &[false]).is_err());
    println!("synthetic F64 {checked} scalars, max_abs={max:e}; 12800 buckets");
}
#[test]
#[ignore = "requires pinned official t5-small SafeTensors fixture"]
fn official_t5_small_same_file() {
    let bytes = std::fs::read(std::env::var("AIXR_T5_SMALL").unwrap()).unwrap();
    let c = T5Config {
        vocab: 32128,
        width: 512,
        heads: 8,
        head_width: 64,
        intermediate: 2048,
        encoder_layers: 6,
        decoder_layers: 6,
        buckets: 32,
        max_distance: 128,
        epsilon: 1e-6,
    };
    let m = T5Model::load(
        &bytes,
        c,
        T5Limits {
            max_source: 32,
            max_target: 16,
            ..Default::default()
        },
    )
    .unwrap();
    let r = Reference {
        file: parse_file(&bytes, &Default::default()).unwrap(),
        c,
    };
    let ids = [13959, 1566, 12, 2968, 10, 3, 1];
    let mask = [true, true, true, true, true, false, true];
    let src = r.stack("encoder", &ids, &mask, None);
    let mut s = m.session(&ids, &mask).unwrap();
    let max_h = compare(s.source_hidden(), src.iter().flatten().copied(), 0.001);
    let target = [0, 8774, 1];
    let logits = r.logits(&src, &mask, &target);
    let mut max: f64 = 0.;
    for (i, &id) in target.iter().enumerate() {
        let a = s.step(id).unwrap();
        max = max.max(compare(&a, logits[i].iter().copied(), 0.001));
        let index = a
            .iter()
            .enumerate()
            .max_by(|(_, a), (_, b)| a.total_cmp(b))
            .unwrap()
            .0;
        let oracle = logits[i]
            .iter()
            .enumerate()
            .max_by(|(_, a), (_, b)| a.total_cmp(b))
            .unwrap()
            .0;
        assert_eq!(index, oracle);
        println!("position {i} argmax {index}");
    }
    let mut fork = s.fork();
    let a = s.step(0).unwrap();
    let b = fork.step(0).unwrap();
    assert_eq!(a, b);
    println!(
        "t5-small {} encoder scalars max_abs={max_h:e}, {} logits max_abs={max:e}; report {:?}",
        ids.len() * c.width,
        target.len() * c.vocab,
        s.report()
    );
}
