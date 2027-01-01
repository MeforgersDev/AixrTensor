#[path = "../../aixr-model-loader/tests/support/llama.rs"]
mod fixture;
use aixr_compact_decoder::{load_llama, load_qwen3, Limits};
use fixture::*;
use sha2::{Digest, Sha256};
fn floats(bytes: &[u8]) -> Vec<f32> {
    bytes
        .as_chunks::<4>()
        .0
        .iter()
        .map(|x| f32::from_le_bytes(*x))
        .collect()
}
#[test]
fn native_context_shift_cache_math_cow_and_continuation() {
    let mut cases = 0;
    let mut compared = 0;
    let mut worst = 0f64;
    for qwen in [false, true] {
        let mut f = if qwen {
            new_family_fixture("qwen3", true, 1, 6, false)
        } else {
            fixture(false, K)
        };
        f.set(
            if qwen {
                "qwen3.context_length"
            } else {
                "llama.context_length"
            },
            Meta::U(96),
        );
        let bytes = f.encode();
        let model = if qwen {
            load_qwen3(&bytes, &Limits::default())
        } else {
            load_llama(&bytes, &Limits::default())
        }
        .unwrap();
        let width = model.kv_width().unwrap();
        let head = if qwen { 6 } else { 4 };
        let mut original = model.session().unwrap();
        original
            .append(&(0..35).map(|i| (i * 5 + 1) % V).collect::<Vec<_>>())
            .unwrap();
        let before = original.snapshot(100000).unwrap();
        for (keep, discard) in [
            (0, 1),
            (1, 3),
            (7, 9),
            (16, 7),
            (17, 2),
            (31, 2),
            (32, 1),
            (34, 1),
            (0, 35),
            (35, 0),
        ] {
            let mut fork = original.fork().unwrap();
            let report = fork.shift_context(keep, discard, 100000).unwrap();
            let position = 35 - discard;
            assert_eq!(report.position, position);
            assert_eq!(fork.position(), position);
            assert_eq!(report.logical_payload_bytes, position * width * L * 8);
            assert_eq!(
                report.rephased_tokens,
                if discard == 0 { 0 } else { 35 - keep - discard }
            );
            assert_eq!(original.snapshot(100000).unwrap(), before);
            if discard != 0 && keep + discard < 35 {
                assert_eq!(fork.page_report().unwrap().shared_pages, keep / 16 * L);
            }
            let after = fork.snapshot(100000).unwrap();
            let old = floats(&before[64..before.len() - 32]);
            let got = floats(&after[64..after.len() - 32]);
            let mut expected = Vec::new();
            for layer in 0..L {
                for plane in 0..2 {
                    let start = (layer * 2 + plane) * 35 * width;
                    for src in (0..35).filter(|&i| i < keep || i >= keep + discard) {
                        let row = &old[start + src * width..start + (src + 1) * width];
                        let mut transformed = row.to_vec();
                        if plane == 0 && src >= keep + discard && discard > 0 {
                            for chunk in transformed.chunks_exact_mut(head) {
                                // Independent absolute analytic angle difference,
                                // reference uses f64 base and does not call runtime rotary.
                                for j in 0..head / 2 {
                                    let angle =
                                        -(discard as f64) * BASE.powf(-2. * j as f64 / head as f64);
                                    let (sin, cos) = angle.sin_cos();
                                    let (a, b) = if qwen {
                                        (j, j + head / 2)
                                    } else {
                                        (2 * j, 2 * j + 1)
                                    };
                                    let (x, y) = (chunk[a] as f64, chunk[b] as f64);
                                    chunk[a] = (cos * x - sin * y) as f32;
                                    chunk[b] = (sin * x + cos * y) as f32;
                                }
                            }
                        }
                        expected.extend_from_slice(&transformed);
                    }
                }
            }
            assert_eq!(got.len(), expected.len());
            for (a, b) in got.iter().zip(&expected) {
                let err = (*a as f64 - *b as f64).abs();
                worst = worst.max(err);
                assert!(err < 1e-5, "{a} {b}");
                compared += 1;
            }
            // Independent reference snapshot with analytical keys; resume
            // actual native decoder from it, rather than replaying context.
            let mut reference = after[..64].to_vec();
            for v in expected {
                reference.extend(v.to_le_bytes());
            }
            let digest = Sha256::digest(&reference);
            reference.extend(digest);
            let mut restored = model.restore_snapshot(&reference, 100000).unwrap();
            let a = fork.decode(2).unwrap();
            let b = restored.decode(2).unwrap();
            for (x, y) in a.iter().zip(&b) {
                let error = (*x as f64 - *y as f64).abs();
                assert!(error < 2e-5, "{x} {y}");
                compared += 1;
            }
            cases += 1;
        }
        let mut fork = original.fork().unwrap();
        assert!(fork.shift_context(16, 1, 0).is_err());
        assert!(fork.shift_context(36, 1, 100000).is_err());
        assert_eq!(fork.snapshot(100000).unwrap(), before);
    }
    println!("native context shift {cases} scenarios {compared} independent scalar checks max cache error {worst:e}");
}
