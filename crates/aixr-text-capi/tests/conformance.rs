use aixr_text_capi::*;
const MODEL: &[u8] = include_bytes!("tiny-text.gguf");
fn greedy() -> TextSampling {
    TextSampling {
        mode: 0,
        temperature: 0.,
        top_k: 0,
        top_p: 0.,
        seed: 0,
    }
}
#[test]
fn handles_and_copy_contract() {
    unsafe {
        let limits = TextLimits {
            max_sessions: 1,
            ..Default::default()
        };
        let mut bytes = MODEL.to_vec();
        let mut model = 0;
        assert_eq!(
            aixr_text_model_open(bytes.as_ptr(), bytes.len(), &limits, &mut model),
            Code::Ok
        );
        bytes.fill(0);
        drop(bytes);
        let mut s = 0;
        assert_eq!(
            aixr_text_session_start_tokens(model, [256].as_ptr(), 1, 2, 8, &greedy(), &mut s),
            Code::Ok
        );
        assert_eq!(aixr_text_model_release(model), Code::Busy);
        assert_eq!(aixr_text_model_release(s), Code::WrongKind);
        let mut unchanged = 77;
        assert_eq!(
            aixr_text_session_start_tokens(
                model,
                [256].as_ptr(),
                1,
                2,
                8,
                &greedy(),
                &mut unchanged
            ),
            Code::Limit
        );
        assert_eq!(unchanged, 77);
        let mut has = 0;
        let mut token = 0;
        assert_eq!(aixr_text_session_step(s, &mut has, &mut token), Code::Ok);
        assert_eq!((has, token), (1, 120));
        let mut needed = 0;
        let mut small = [77u32; 1];
        assert_eq!(
            aixr_text_session_logits(s, std::ptr::null_mut(), 0, &mut needed),
            Code::BufferTooSmall
        );
        assert_eq!(needed, 259);
        let mut logits = vec![0f32; needed];
        assert_eq!(
            aixr_text_session_logits(s, logits.as_mut_ptr(), logits.len(), &mut needed),
            Code::Ok
        );
        assert_eq!(aixr_text_session_step(s, &mut has, &mut token), Code::Ok);
        assert_eq!(
            aixr_text_session_tokens(s, small.as_mut_ptr(), 1, &mut needed),
            Code::BufferTooSmall
        );
        assert_eq!(small, [77]);
        assert_eq!(needed, 2);
        assert_eq!(aixr_text_session_release(s), Code::Ok);
        assert_eq!(aixr_text_session_release(s), Code::NotFound);
        assert_eq!(aixr_text_model_release(model), Code::Ok);
    }
}
#[test]
fn invalid_and_limit_inputs() {
    unsafe {
        let l = TextLimits {
            max_model_bytes: 1,
            ..Default::default()
        };
        let mut model = 99;
        assert_eq!(
            aixr_text_model_open(MODEL.as_ptr(), MODEL.len(), &l, &mut model),
            Code::Limit
        );
        assert_eq!(model, 99);
        let l = TextLimits::default();
        assert_eq!(
            aixr_text_model_open(std::ptr::null(), 1, &l, &mut model),
            Code::Invalid
        );
        assert_eq!(
            aixr_text_model_open(MODEL.as_ptr(), MODEL.len(), &l, &mut model),
            Code::Ok
        );
        let mut s = 0;
        assert_eq!(
            aixr_text_session_start_text(model, [255].as_ptr(), 1, 1, 2, 8, &greedy(), &mut s),
            Code::Invalid
        );
        assert_eq!(
            aixr_text_session_start_text(model, b"ab".as_ptr(), 2, 1, 99_999, 8, &greedy(), &mut s),
            Code::Limit
        );
        let p = TextSampling {
            mode: 1,
            temperature: 0.,
            top_k: 0,
            top_p: 1.,
            seed: 1,
        };
        assert_eq!(
            aixr_text_session_start_tokens(model, [256].as_ptr(), 1, 1, 8, &p, &mut s),
            Code::Invalid
        );
        assert_eq!(
            aixr_text_session_restore(model, b"bad".as_ptr(), 3, &mut s),
            Code::Invalid
        );
        assert_eq!(
            aixr_text_session_start_text(model, b"ab".as_ptr(), 2, 1, 1, 8, &greedy(), &mut s),
            Code::Ok
        );
        assert_eq!(
            aixr_text_session_step(s, std::ptr::null_mut(), &mut 0),
            Code::Invalid
        );
        assert_eq!(aixr_text_session_cancel(s), Code::Ok);
        let mut status = 99;
        assert_eq!(aixr_text_session_status(s, &mut status), Code::Ok);
        assert_eq!(status, 4);
        assert_eq!(aixr_text_session_release(model), Code::WrongKind);
        assert_eq!(aixr_text_session_release(s), Code::Ok);
        assert_eq!(aixr_text_model_release(model), Code::Ok);
    }
}
#[test]
fn sample_checkpoint_exact() {
    unsafe {
        let mut model = 0;
        let l = TextLimits::default();
        assert_eq!(
            aixr_text_model_open(MODEL.as_ptr(), MODEL.len(), &l, &mut model),
            Code::Ok
        );
        let p = TextSampling {
            mode: 1,
            temperature: 100.,
            top_k: 8,
            top_p: 0.9,
            seed: 42,
        };
        let mut a = 0;
        let mut b = 0;
        assert_eq!(
            aixr_text_session_start_text(model, b"ab".as_ptr(), 2, 1, 5, 64, &p, &mut a),
            Code::Ok
        );
        let mut has = 0;
        let mut token = 0;
        for expected in [4, 0] {
            assert_eq!(aixr_text_session_step(a, &mut has, &mut token), Code::Ok);
            assert_eq!(token, expected);
        }
        let mut n = 0;
        assert_eq!(
            aixr_text_session_checkpoint(a, std::ptr::null_mut(), 0, &mut n),
            Code::BufferTooSmall
        );
        let mut cp = vec![0; n];
        assert_eq!(
            aixr_text_session_checkpoint(a, cp.as_mut_ptr(), n, &mut n),
            Code::Ok
        );
        assert_eq!(
            aixr_text_session_restore(model, cp.as_ptr(), n, &mut b),
            Code::Ok
        );
        for expected in [1, 1, 120] {
            for id in [a, b] {
                assert_eq!(aixr_text_session_step(id, &mut has, &mut token), Code::Ok);
                assert_eq!(token, expected);
            }
        }
        let mut out = [0; 5];
        assert_eq!(
            aixr_text_session_tokens(b, out.as_mut_ptr(), 5, &mut n),
            Code::Ok
        );
        assert_eq!(out, [4, 0, 1, 1, 120]);
        assert_eq!(aixr_text_session_release(a), Code::Ok);
        assert_eq!(aixr_text_session_release(b), Code::Ok);
        assert_eq!(aixr_text_model_release(model), Code::Ok);
    }
}

#[test]
fn checkpoint_wrong_model_and_monotonic_handles() {
    unsafe {
        let limits = TextLimits::default();
        let mut a = 0;
        let mut b = 0;
        assert_eq!(
            aixr_text_model_open(MODEL.as_ptr(), MODEL.len(), &limits, &mut a),
            Code::Ok
        );
        let mut different = MODEL.to_vec();
        different.push(0); // trailing data changes fingerprint
        assert_eq!(
            aixr_text_model_open(different.as_ptr(), different.len(), &limits, &mut b),
            Code::Ok
        );
        let mut s = 0;
        assert_eq!(
            aixr_text_session_start_tokens(a, [256].as_ptr(), 1, 1, 8, &greedy(), &mut s),
            Code::Ok
        );
        let mut n = 0;
        assert_eq!(
            aixr_text_session_checkpoint(s, std::ptr::null_mut(), 0, &mut n),
            Code::BufferTooSmall
        );
        let mut cp = vec![0; n];
        assert_eq!(
            aixr_text_session_checkpoint(s, cp.as_mut_ptr(), n, &mut n),
            Code::Ok
        );
        let mut unchanged = 123;
        assert_eq!(
            aixr_text_session_restore(b, cp.as_ptr(), n, &mut unchanged),
            Code::Invalid
        );
        assert_eq!(unchanged, 123);
        assert_eq!(aixr_text_session_release(s), Code::Ok);
        let mut t = 0;
        assert_eq!(
            aixr_text_session_restore(a, cp.as_ptr(), n, &mut t),
            Code::Ok
        );
        assert!(t > s);
        assert_eq!(aixr_text_session_release(t), Code::Ok);
        assert_eq!(aixr_text_model_release(a), Code::Ok);
        assert_eq!(aixr_text_model_release(b), Code::Ok);
    }
}

#[test]
fn scheduled_worker_admission_replay_and_native_tick() {
    unsafe {
        let limits = TextLimits {
            max_sessions: 3,
            ..Default::default()
        };
        let queue = TextQueueLimits {
            max_reserved_cache_bytes: 3072,
            max_reserved_dot_terms: 188_160,
        };
        let mut model = 0;
        assert_eq!(
            aixr_text_model_open_scheduled(
                MODEL.as_ptr(),
                MODEL.len(),
                &limits,
                &queue,
                &mut model
            ),
            Code::Ok
        );
        let p = TextSampling {
            mode: 1,
            temperature: 100.,
            top_k: 8,
            top_p: 0.9,
            seed: 42,
        };
        let mut a = 0;
        let mut b = 0;
        for id in [&mut a, &mut b] {
            assert_eq!(
                aixr_text_session_start_tokens(model, [256].as_ptr(), 1, 5, 64, &p, id),
                Code::Ok
            );
        }
        let mut usage = TextUsage::default();
        assert_eq!(aixr_text_model_usage(model, &mut usage), Code::Ok);
        assert_eq!(
            usage,
            TextUsage {
                live_sequences: 2,
                running_sequences: 2,
                reserved_cache_bytes: 3072,
                reserved_dot_terms: 188_160,
                live_cache_bytes: 512
            }
        );
        let mut tick = TextTick::default();
        assert_eq!(aixr_text_model_tick(a, &mut tick), Code::WrongKind);
        assert_eq!(
            aixr_text_model_tick(model, std::ptr::null_mut()),
            Code::Invalid
        );
        assert_eq!(aixr_text_model_tick(model, &mut tick), Code::Ok);
        assert_eq!(
            tick,
            TextTick {
                session: a,
                has_sequence: 1,
                has_token: 1,
                token: 4,
                status: 0,
                result: Code::Ok
            }
        );
        let mut n = 0;
        assert_eq!(
            aixr_text_session_checkpoint(a, std::ptr::null_mut(), 0, &mut n),
            Code::BufferTooSmall
        );
        let mut cp = vec![0; n];
        assert_eq!(
            aixr_text_session_checkpoint(a, cp.as_mut_ptr(), n, &mut n),
            Code::Ok
        );
        let mut c = 123;
        assert_eq!(
            aixr_text_session_restore(model, cp.as_ptr(), cp.len(), &mut c),
            Code::Limit
        );
        assert_eq!(c, 123);
        assert_eq!(aixr_text_session_cancel(b), Code::Ok);
        assert_eq!(aixr_text_session_release(b), Code::Ok);
        assert_eq!(
            aixr_text_session_restore(model, cp.as_ptr(), cp.len(), &mut c),
            Code::Ok
        );
        assert!(c > b);
        for expected in [0, 1, 1, 120] {
            for id in [a, c] {
                assert_eq!(aixr_text_model_tick(model, &mut tick), Code::Ok);
                assert_eq!(
                    (tick.session, tick.token, tick.has_token, tick.result),
                    (id, expected, 1, Code::Ok)
                );
            }
        }
        assert_eq!(aixr_text_model_tick(model, &mut tick), Code::Ok);
        assert_eq!(tick, TextTick::default());
        for id in [a, c] {
            let mut history = [0; 5];
            assert_eq!(
                aixr_text_session_tokens(id, history.as_mut_ptr(), 5, &mut n),
                Code::Ok
            );
            assert_eq!(history, [4, 0, 1, 1, 120]);
            assert_eq!(aixr_text_session_release(id), Code::Ok);
        }
        assert_eq!(aixr_text_model_usage(model, &mut usage), Code::Ok);
        assert_eq!(usage, TextUsage::default());
        assert_eq!(aixr_text_model_release(model), Code::Ok);
    }
}
