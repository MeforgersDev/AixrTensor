mod support;
use aixr_text_session::*;
use aixr_tokenizer::EncodeSpecial;
use support::*;

fn budget(n: usize) -> Budget {
    Budget {
        max_new_tokens: n,
        max_new_bytes: 64,
    }
}
fn sample(seed: u64) -> Sampling {
    Sampling::Sample {
        temperature: 100.,
        top_k: Some(8),
        top_p: 0.9,
        seed,
    }
}
fn assert_exact(a: &Session<'_, '_>, b: &Session<'_, '_>) {
    assert_eq!(a.generated(), b.generated());
    assert_eq!(a.generated_bytes(), b.generated_bytes());
    assert_eq!(a.status(), b.status());
    assert_eq!(a.rng_state(), b.rng_state());
    assert_eq!(a.cache_bytes().unwrap(), b.cache_bytes().unwrap());
    assert_eq!(
        a.logits().iter().map(|x| x.to_bits()).collect::<Vec<_>>(),
        b.logits().iter().map(|x| x.to_bits()).collect::<Vec<_>>()
    );
    assert_eq!(a.checkpoint().unwrap(), b.checkpoint().unwrap());
}
#[test]
fn real_nonzero_model_interleaved_matches_independent_solo_execution() {
    let data = varied_fixture();
    let engine = Engine::load(&data, Limits::default()).unwrap();
    let requests = [
        (vec![256], budget(5), sample(42)),
        (vec![33, 97], budget(4), sample(13)),
        (vec![2, 3, 4], budget(3), Sampling::Greedy),
        (vec![12], budget(6), sample(42)),
    ];
    let mut scheduler = Scheduler::new(&engine);
    let mut direct = requests
        .iter()
        .map(|(p, b, s)| engine.start_tokens_with_sampling(p, *b, *s).unwrap())
        .collect::<Vec<_>>();
    assert_ne!(direct[0].logits(), direct[1].logits());
    let ids = requests
        .iter()
        .map(|(p, b, s)| scheduler.start_tokens(p, *b, *s).unwrap())
        .collect::<Vec<_>>();
    let mut expected_queue = std::collections::VecDeque::from(ids.clone());
    let mut events = 0;
    let mut values_compared = 0;
    while let Some(tick) = scheduler.tick() {
        assert_eq!(Some(tick.sequence), expected_queue.pop_front());
        let i = ids.iter().position(|&id| id == tick.sequence).unwrap();
        assert_eq!(tick.result.unwrap(), direct[i].step().unwrap());
        assert_eq!(tick.status, direct[i].status());
        for (idx, id) in ids.iter().enumerate() {
            assert_exact(scheduler.session(*id).unwrap(), &direct[idx]);
            values_compared += direct[idx].logits().len();
        }
        if tick.status == Status::Running {
            expected_queue.push_back(tick.sequence);
        }
        events += 1;
    }
    assert!(expected_queue.is_empty());
    assert!(events >= 4);
    let usage = scheduler.usage().unwrap();
    assert_eq!(usage.running_sequences, 0);
    let expected_cache: usize = direct.iter().map(|s| s.cache_bytes().unwrap()).sum();
    assert_eq!(usage.live_cache_bytes, expected_cache);
    assert_eq!(usage.reserved_cache_bytes, (6 + 6 + 6 + 7) * 256);
    assert_eq!(usage.reserved_dot_terms, 3 * 94_080 + 109_984);
    println!("native nonzero model: {events} interleaved ticks, {values_compared} bit-exact logits comparisons; cache={}", usage.live_cache_bytes);
}
#[test]
fn bounded_admission_restore_cancellation_and_reuse() {
    let data = fixture(120, EOS, 259);
    let limits = Limits {
        max_sequences: 3,
        max_batch_cache_bytes: 2 * 1536,
        max_batch_dot_terms: 2 * 94_080,
        ..Limits::default()
    };
    let engine = Engine::load(&data, limits).unwrap();
    let mut scheduler = Scheduler::new(&engine);
    let a = scheduler
        .start_text("ab", EncodeSpecial::Reject, budget(5), sample(42))
        .unwrap();
    let b = scheduler
        .start_tokens(&[256], budget(5), sample(9))
        .unwrap();
    assert_eq!(
        scheduler.usage().unwrap(),
        Usage {
            live_sequences: 2,
            running_sequences: 2,
            reserved_cache_bytes: 3072,
            reserved_dot_terms: 188_160,
            live_cache_bytes: 512
        }
    );
    let a1 = scheduler.tick().unwrap();
    assert_eq!(a1.sequence, a);
    assert_eq!(a1.result.unwrap(), Some(4));
    let cp = scheduler.session(a).unwrap().checkpoint().unwrap();
    let before = scheduler.usage().unwrap();
    assert!(matches!(
        scheduler.restore(&cp),
        Err(Error::Limit("scheduler cache"))
    ));
    assert_eq!(scheduler.usage().unwrap(), before);
    scheduler.cancel(b).unwrap();
    assert_eq!(scheduler.session(b).unwrap().status(), Status::Cancelled);
    assert!(matches!(
        scheduler.start_tokens(&[256], budget(0), Sampling::Greedy),
        Err(Error::Limit("scheduler cache"))
    ));
    scheduler.release(b).unwrap();
    assert!(scheduler.session(b).is_err());
    let mut bad = cp.clone();
    bad[109] ^= 1;
    let before = scheduler.usage().unwrap();
    assert!(matches!(
        scheduler.restore(&bad),
        Err(Error::HistoryMismatch)
    ));
    assert_eq!(scheduler.usage().unwrap(), before);
    let c = scheduler.restore(&cp).unwrap();
    assert!(c > b);
    let mut solo = engine.restore(&cp).unwrap();
    // New admissions must queue after the already-running sequence.
    while let Some(tick) = scheduler.tick() {
        assert_eq!(tick.sequence, a);
        let result = tick.result.unwrap();
        let next = scheduler.tick().unwrap();
        assert_eq!(next.sequence, c);
        assert_eq!(result, solo.step().unwrap());
        assert_eq!(next.result.unwrap(), result);
        assert_exact(scheduler.session(a).unwrap(), &solo);
        assert_exact(scheduler.session(c).unwrap(), &solo);
    }
    assert_eq!(scheduler.usage().unwrap().running_sequences, 0);
    scheduler.release(a).unwrap();
    scheduler.release(c).unwrap();
    assert_eq!(scheduler.usage().unwrap(), Usage::default());
    assert!(scheduler.tick().is_none());
    assert!(scheduler.cancel(c).is_err());
}
#[test]
fn adversarial_churn_and_manual_step_keep_fifo_fair() {
    let data = fixture(120, EOS, 259);
    let engine = Engine::load(
        &data,
        Limits {
            max_sequences: 2,
            ..Limits::default()
        },
    )
    .unwrap();
    let mut q = Scheduler::new(&engine);
    let a = q.start_tokens(&[256], budget(6), Sampling::Greedy).unwrap();
    let mut last = q.start_tokens(&[256], budget(1), Sampling::Greedy).unwrap();
    for _ in 0..6 {
        let tick = q.tick().unwrap();
        assert_eq!(tick.sequence, a);
        assert_eq!(tick.result.unwrap(), Some(120));
        let tick2 = q.tick().unwrap();
        assert_eq!(tick2.sequence, last);
        assert_eq!(tick2.status, Status::TokenLimit);
        q.release(last).unwrap();
        let next = q.start_tokens(&[256], budget(1), Sampling::Greedy).unwrap();
        assert!(next > last);
        last = next;
    }
    assert_eq!(q.step(last).unwrap(), Some(120));
    assert!(q.tick().is_none());
    q.release(a).unwrap();
    q.release(last).unwrap();
    let z = q.start_tokens(&[256], budget(0), Sampling::Greedy).unwrap();
    assert!(q.tick().is_none());
    assert_eq!(q.session(z).unwrap().status(), Status::TokenLimit);
}
#[test]
fn independent_dot_bound_and_noncommitted_byte_limit() {
    let data = fixture(120, EOS, 259);
    let engine = Engine::load(
        &data,
        Limits {
            max_batch_dot_terms: 94_080,
            ..Limits::default()
        },
    )
    .unwrap();
    let mut q = Scheduler::new(&engine);
    let a = q
        .start_tokens(
            &[256],
            Budget {
                max_new_tokens: 5,
                max_new_bytes: 0,
            },
            sample(42),
        )
        .unwrap();
    let state = q.session(a).unwrap().rng_state();
    let before = q.usage().unwrap();
    assert!(matches!(
        q.start_tokens(&[256], budget(0), Sampling::Greedy),
        Err(Error::Limit("scheduler dot terms"))
    ));
    assert_eq!(q.usage().unwrap(), before);
    let evt = q.tick().unwrap();
    assert_eq!(evt.status, Status::ByteLimit);
    assert_eq!(evt.result.unwrap(), None);
    assert_eq!(q.session(a).unwrap().rng_state(), state);
    assert_eq!(q.usage().unwrap().live_cache_bytes, 256);
    let cp = q.session(a).unwrap().checkpoint().unwrap();
    q.release(a).unwrap();
    let b = q.restore(&cp).unwrap();
    assert_eq!(q.session(b).unwrap().checkpoint().unwrap(), cp);
    assert!(q.tick().is_none());
}

#[test]
fn randomized_dynamic_admission_oracle() {
    use std::collections::{BTreeMap, VecDeque};
    let data = varied_fixture();
    let engine = Engine::load(
        &data,
        Limits {
            max_sequences: 4,
            ..Limits::default()
        },
    )
    .unwrap();
    let mut comparisons = 0;
    let mut operations = 0;
    for mut rng in [11u64, 27, 49, 101] {
        let mut q = Scheduler::new(&engine);
        let mut reference = BTreeMap::new();
        let mut order = VecDeque::new();
        let mut draw = || {
            rng ^= rng << 13;
            rng ^= rng >> 7;
            rng ^= rng << 17;
            rng
        };
        for _ in 0..80 {
            let index = draw() as usize;
            let selected = reference
                .keys()
                .nth(index % reference.len().max(1))
                .copied();
            match (draw() % 6, selected) {
                (0, _) | (_, None) => {
                    let ids = [(draw() % 255) as u32];
                    let b = Budget {
                        max_new_tokens: (draw() % 6) as usize,
                        max_new_bytes: (draw() % 9) as usize,
                    };
                    let s = sample(draw());
                    let actual = q.start_tokens(&ids, b, s);
                    if reference.len() >= 4 {
                        assert!(matches!(actual, Err(Error::Limit("scheduler sequences"))));
                    } else {
                        let id = actual.unwrap();
                        let solo = engine.start_tokens_with_sampling(&ids, b, s).unwrap();
                        if solo.status() == Status::Running {
                            order.push_back(id);
                        }
                        assert!(reference.insert(id, solo).is_none());
                    }
                }
                (1, Some(id)) => {
                    q.cancel(id).unwrap();
                    reference.get_mut(&id).unwrap().cancel();
                    order.retain(|&x| x != id);
                }
                (2, Some(id)) => {
                    q.release(id).unwrap();
                    reference.remove(&id).unwrap();
                    order.retain(|&x| x != id);
                }
                (3, Some(id)) => {
                    let solo = reference.get_mut(&id).unwrap();
                    assert_eq!(q.step(id).unwrap(), solo.step().unwrap());
                    if solo.status() != Status::Running {
                        order.retain(|&x| x != id);
                    }
                }
                (4, Some(id)) => {
                    let cp = reference.get(&id).unwrap().checkpoint().unwrap();
                    assert_eq!(q.session(id).unwrap().checkpoint().unwrap(), cp);
                    let actual = q.restore(&cp);
                    if reference.len() >= 4 {
                        assert!(matches!(actual, Err(Error::Limit("scheduler sequences"))));
                    } else {
                        let new_id = actual.unwrap();
                        let solo = engine.restore(&cp).unwrap();
                        if solo.status() == Status::Running {
                            order.push_back(new_id);
                        }
                        assert!(reference.insert(new_id, solo).is_none());
                    }
                }
                (_, Some(_)) => {
                    let next = order.pop_front();
                    assert_eq!(
                        q.tick().map(|event| {
                            let id = next.unwrap();
                            let solo = reference.get_mut(&id).unwrap();
                            assert_eq!(event.sequence, id);
                            assert_eq!(event.result.unwrap(), solo.step().unwrap());
                            assert_eq!(event.status, solo.status());
                            if solo.status() == Status::Running {
                                order.push_back(id);
                            }
                            event.sequence
                        }),
                        next
                    );
                }
            }
            let u = q.usage().unwrap();
            assert_eq!(u.live_sequences, reference.len());
            assert_eq!(u.running_sequences, order.len());
            assert_eq!(
                u.live_cache_bytes,
                reference
                    .values()
                    .map(|s| s.cache_bytes().unwrap())
                    .sum::<usize>()
            );
            let mut reserve_cache = 0;
            let mut reserve_dot = 0;
            for (id, solo) in &reference {
                let steps = solo.prompt().len() + solo.budget().max_new_tokens;
                reserve_cache += steps * 256;
                // Independent per-step accumulation, rather than triangular
                // formula used by admission; exact integer dot terms.
                reserve_dot += (1..=steps).map(|i| 15456 + 64 * i).sum::<usize>();
                assert_exact(q.session(*id).unwrap(), solo);
                comparisons += solo.logits().len();
            }
            assert_eq!(
                (u.reserved_cache_bytes, u.reserved_dot_terms),
                (reserve_cache, reserve_dot)
            );
            operations += 1;
        }
    }
    assert_eq!(operations, 320);
    assert!(comparisons > 50_000);
    println!(
        "dynamic scheduler oracle: {operations} operations, {comparisons} bitwise logit values"
    );
}
