mod support;
use aixr_text_session::*;
use support::*;

fn budget(n: usize) -> Budget {
    Budget {
        max_new_tokens: n,
        max_new_bytes: 64,
    }
}
fn sampling(seed: u64) -> Sampling {
    Sampling::Sample {
        temperature: 100.,
        top_k: Some(8),
        top_p: 0.9,
        seed,
    }
}
fn as_finish(a: Status) -> Finish {
    match a {
        Status::Eos => Finish::Eos,
        Status::TokenLimit => Finish::TokenLimit,
        Status::ByteLimit => Finish::ByteLimit,
        Status::Cancelled => Finish::Cancelled,
        Status::Running => panic!(),
    }
}
#[test]
fn continuous_mixed_prefills_decodes_late_arrivals_exact_solo() {
    let data = varied_fixture();
    let engine = Engine::load(&data, Limits::default()).unwrap();
    let mut q = ContinuousScheduler::new(
        &engine,
        ContinuousConfig {
            prefill_chunk: 2,
            ..Default::default()
        },
    )
    .unwrap();
    let requests = [
        (vec![256], budget(5), sampling(42)),
        (vec![33, 97, 1, 2, 3], budget(3), sampling(13)),
        (vec![2, 3, 4], budget(4), Sampling::Greedy),
        (vec![12], budget(6), sampling(42)),
    ];
    let mut ids = Vec::new();
    let mut solo = Vec::new();
    for (p, b, s) in &requests {
        let mut direct = engine.start_tokens_with_sampling(p, *b, *s).unwrap();
        direct.run().unwrap();
        solo.push(direct);
    }
    for (p, b, s) in &requests[..2] {
        ids.push(q.admit_tokens(p, *b, *s, None).unwrap());
    }
    let mut ticks = 0;
    let mut mixed = 0;
    let mut decoded = 0;
    let mut dispatches = 0;
    let mut weights = 0;
    let mut resident_peak = 0;
    let mut elapsed = std::time::Duration::ZERO;
    while let Some(t) = q.tick().unwrap() {
        ticks += 1;
        if ticks == 2 {
            for (p, b, s) in &requests[2..] {
                ids.push(q.admit_tokens(p, *b, *s, None).unwrap());
            }
        }
        if t.events
            .iter()
            .any(|e| matches!(e, ContinuousEvent::Token { .. }))
            && t.events
                .iter()
                .any(|e| matches!(e, ContinuousEvent::Prefill { .. }))
        {
            mixed += 1;
        }
        decoded += t.stats.decoded_tokens;
        dispatches += t.stats.actual_projection_dispatches;
        weights += t.stats.actual_weight_scalar_decodes;
        resident_peak = resident_peak.max(t.peak_planned_backing_bytes);
        elapsed += t.elapsed;
        assert!(ticks < 20);
    }
    for (id, direct) in ids.iter().zip(&solo) {
        let r = q.request(*id).unwrap();
        assert_eq!(r.generated(), direct.generated());
        assert_eq!(r.generated_bytes(), direct.generated_bytes());
        assert_eq!(r.rng_state(), direct.rng_state());
        assert_eq!(r.finish(), Some(as_finish(direct.status())));
        assert_eq!(
            r.logits().iter().map(|x| x.to_bits()).collect::<Vec<_>>(),
            direct
                .logits()
                .iter()
                .map(|x| x.to_bits())
                .collect::<Vec<_>>()
        );
    }
    assert!(mixed > 0);
    assert!(dispatches < decoded * 8);
    assert_eq!(q.resident_backing_bytes().unwrap(), 0);
    println!("continuous: {ticks} ticks {mixed} mixed {decoded} actual rows {dispatches} projection dispatches {weights} weight decodes peak planned {resident_peak}B elapsed {elapsed:?}");
}
#[test]
fn pressure_replay_preserves_rng_and_logits_with_timeout_cancel_and_releases() {
    let data = varied_fixture();
    let engine = Engine::load(&data, Limits::default()).unwrap();
    // Fixture has 8-token context; one full physical page costs 2048 B.
    let mut q = ContinuousScheduler::new(
        &engine,
        ContinuousConfig {
            prefill_chunk: 1,
            max_kv_bytes: 2048,
            ..Default::default()
        },
    )
    .unwrap();
    let ps = [vec![256], vec![12, 13], vec![2, 3, 4]];
    let mut ids = Vec::new();
    let mut direct = Vec::new();
    for (i, p) in ps.iter().enumerate() {
        let s = sampling(i as u64 + 9);
        ids.push(q.admit_tokens(p, budget(4), s, None).unwrap());
        let mut d = engine.start_tokens_with_sampling(p, budget(4), s).unwrap();
        d.run().unwrap();
        direct.push(d);
    }
    let timeout = q
        .admit_tokens(&[2], budget(1), Sampling::Greedy, Some(0))
        .unwrap();
    let cancelled = q
        .admit_tokens(&[3], budget(1), Sampling::Greedy, None)
        .unwrap();
    q.cancel(cancelled).unwrap();
    let mut evictions = 0;
    let mut released = 0;
    let mut replayed = 0;
    let mut ticks = 0;
    while let Some(t) = q.tick().unwrap() {
        ticks += 1;
        assert!(ticks < 150);
        assert!(t.resident_backing_bytes <= 2048);
        assert!(t.peak_planned_backing_bytes <= 2048);
        for e in t.events {
            match e {
                ContinuousEvent::Preempt { released_bytes, .. } => {
                    evictions += 1;
                    released += released_bytes;
                }
                ContinuousEvent::Prefill { replayed: n, .. } => replayed += n,
                _ => {}
            }
        }
    }
    assert!(evictions > 0 && replayed > 0);
    assert_eq!(q.request(timeout).unwrap().finish(), Some(Finish::Timeout));
    assert_eq!(
        q.request(cancelled).unwrap().finish(),
        Some(Finish::Cancelled)
    );
    for (id, d) in ids.iter().zip(&direct) {
        let r = q.request(*id).unwrap();
        assert_eq!(r.generated(), d.generated());
        assert_eq!(r.rng_state(), d.rng_state());
        assert_eq!(r.logits(), d.logits());
        assert_eq!(r.generated_bytes(), d.generated_bytes());
        assert_eq!(r.finish(), Some(as_finish(d.status())));
        q.release(*id).unwrap();
    }
    assert_eq!(q.resident_backing_bytes().unwrap(), 0);
    println!("pressure: {ticks} ticks, {evictions} page evictions, {released} actual released bytes, {replayed} replayed tokens");
}
#[test]
fn partial_prefix_cow_identity_branch_invalidation_pressure_and_exact_outputs() {
    let data = varied_fixture();
    let engine = Engine::load(&data, Limits::default()).unwrap();
    let mut q = ContinuousScheduler::new(
        &engine,
        ContinuousConfig {
            prefill_chunk: 2,
            max_kv_bytes: 16000,
            ..Default::default()
        },
    )
    .unwrap();
    q.enable_prefix_cache(ContinuousPrefixConfig {
        max_entries: 2,
        max_bytes: 6500,
        low_watermark_bytes: 3000,
    })
    .unwrap();
    let p = [1, 2, 3, 4];
    let a = q.admit_tokens(&p, budget(3), sampling(1), None).unwrap();
    q.tick().unwrap().unwrap();
    assert_eq!(q.request(a).unwrap().resident_tokens(), 2);
    assert_eq!(q.prefix_stats().partial_inserted, 1);
    let b = q
        .admit_tokens(&[1, 2, 9], budget(3), sampling(2), None)
        .unwrap();
    let c = q
        .admit_tokens(&[1, 2, 8, 7], budget(3), sampling(3), None)
        .unwrap();
    assert_eq!(q.request(b).unwrap().resident_tokens(), 2);
    assert_eq!(q.request(c).unwrap().resident_tokens(), 2);
    assert_eq!(q.prefix_stats().hits, 2);
    for id in [a, b, c] {
        assert_eq!(
            q.request(id)
                .unwrap()
                .resident_page_report()
                .unwrap()
                .unwrap()
                .shared_pages,
            1
        );
    }
    assert_eq!(q.request(b).unwrap().reused_prefix_tokens(), 2);
    assert_eq!(q.request(c).unwrap().reused_prefix_tokens(), 2);
    let cached_logits = q.request(b).unwrap().logits().to_vec();
    let exact = engine.start_tokens(&[1, 2], budget(0)).unwrap();
    assert_eq!(cached_logits, exact.logits());
    let mut ticks = 0;
    while let Some(t) = q.tick().unwrap() {
        ticks += 1;
        assert!(ticks < 40);
        assert!(t.total_cache_charge <= 16000);
    }
    for (id, p, seed) in [
        (a, p.as_slice(), 1),
        (b, &[1, 2, 9], 2),
        (c, &[1, 2, 8, 7], 3),
    ] {
        let mut direct = engine
            .start_tokens_with_sampling(p, budget(3), sampling(seed))
            .unwrap();
        direct.run().unwrap();
        let r = q.request(id).unwrap();
        assert_eq!(r.generated(), direct.generated());
        assert_eq!(r.generated_bytes(), direct.generated_bytes());
        assert_eq!(r.logits(), direct.logits());
        assert_eq!(r.rng_state(), direct.rng_state());
    }
    let s = q.prefix_stats();
    assert!(s.evicted > 0 && s.evicted_bytes > 0);
    assert_eq!(s.reused_tokens, 4);
    q.invalidate_prefixes().unwrap();
    assert_eq!(q.prefix_stats().entries, 0);
    let d = q
        .admit_tokens(&[1, 2, 9], budget(1), Sampling::Greedy, None)
        .unwrap();
    assert_eq!(q.request(d).unwrap().resident_tokens(), 0);
    println!("partial cache: {s:?}; branches retain bit-exact outputs; explicit invalidation removes all cached keys");
}
#[test]
fn multiblock_page_pressure_and_bounded_replay_work() {
    let mut data = varied_fixture();
    let key = b"aixr.context_length";
    let i = data.windows(key.len()).position(|v| v == key).unwrap() + key.len();
    assert_eq!(&data[i..i + 8], &[4, 0, 0, 0, 8, 0, 0, 0]);
    data[i + 4..i + 8].copy_from_slice(&40u32.to_le_bytes());
    let engine = Engine::load(&data, Limits::default()).unwrap();
    let mut q = ContinuousScheduler::new(
        &engine,
        ContinuousConfig {
            prefill_chunk: 5,
            max_kv_bytes: 8192,
            ..Default::default()
        },
    )
    .unwrap();
    let p: Vec<_> = (0..20).collect();
    let a = q.admit_tokens(&p, budget(4), sampling(3), None).unwrap();
    let b = q
        .admit_tokens(&[9, 8, 7, 6], budget(6), sampling(4), None)
        .unwrap();
    let mut max = 0;
    let mut preempt = 0;
    let mut ticks = 0;
    while let Some(t) = q.tick().unwrap() {
        ticks += 1;
        assert!(ticks < 100);
        max = max.max(t.peak_planned_backing_bytes);
        for e in t.events {
            if let ContinuousEvent::Preempt { released_bytes, .. } = e {
                preempt += released_bytes;
            }
        }
        assert!(t.total_cache_charge <= 8192);
    }
    for (id, p, budget, s) in [
        (a, p.as_slice(), budget(4), sampling(3)),
        (b, &[9, 8, 7, 6], budget(6), sampling(4)),
    ] {
        let mut d = engine.start_tokens_with_sampling(p, budget, s).unwrap();
        d.run().unwrap();
        let r = q.request(id).unwrap();
        assert_eq!(r.generated(), d.generated());
        assert_eq!(r.logits(), d.logits());
        assert_eq!(r.rng_state(), d.rng_state());
    }
    assert_eq!(max, 8192);
    assert!(preempt > 0);
    println!("multi-block pressure peak {max}B released {preempt}B in {ticks} ticks");
    // Exact deterministic refusal of insufficient remaining replay work.
    let mut low = ContinuousScheduler::new(
        &engine,
        ContinuousConfig {
            prefill_chunk: 1,
            max_kv_bytes: 4096,
            max_request_dot_terms: 100_000,
            ..Default::default()
        },
    )
    .unwrap();
    let first = low
        .admit_tokens(&[4, 5, 6, 7], budget(2), Sampling::Greedy, None)
        .unwrap();
    let second = low
        .admit_tokens(&[3, 4, 5, 6], budget(2), Sampling::Greedy, None)
        .unwrap();
    let mut steps = 0;
    while low.tick().unwrap().is_some() {
        steps += 1;
        assert!(steps < 50);
    }
    assert!([first, second]
        .iter()
        .any(|&id| low.request(id).unwrap().finish() == Some(Finish::WorkLimit)));
    for id in [first, second] {
        assert!(low.request(id).unwrap().dot_terms() <= 100_000);
    }
}
#[test]
fn zero_budget_and_terminal_stream_semantics() {
    let data = fixture(120, EOS, 259);
    let engine = Engine::load(&data, Limits::default()).unwrap();
    let mut q = ContinuousScheduler::new(&engine, ContinuousConfig::default()).unwrap();
    let no = q
        .admit_tokens(&[256], budget(0), Sampling::Greedy, None)
        .unwrap();
    let bytes = q
        .admit_tokens(
            &[256],
            Budget {
                max_new_tokens: 4,
                max_new_bytes: 0,
            },
            Sampling::Greedy,
            None,
        )
        .unwrap();
    let mut emitted = 0;
    while let Some(t) = q.tick().unwrap() {
        emitted += t
            .events
            .iter()
            .filter(|e| matches!(e, ContinuousEvent::Token { .. }))
            .count();
    }
    assert_eq!(emitted, 0);
    assert_eq!(q.request(no).unwrap().finish(), Some(Finish::TokenLimit));
    assert_eq!(q.request(bytes).unwrap().finish(), Some(Finish::ByteLimit));
    assert!(q.request(bytes).unwrap().generated().is_empty());
}
#[test]
fn actual_cli_stream_and_tick_limit() {
    let path =
        std::env::temp_dir().join(format!("aixr-continuous-cli-{}.gguf", std::process::id()));
    let mut file = std::fs::OpenOptions::new()
        .write(true)
        .create_new(true)
        .open(&path)
        .unwrap();
    use std::io::Write;
    file.write_all(&fixture(120, EOS, 259)).unwrap();
    drop(file);
    let run = std::process::Command::new(env!("CARGO_BIN_EXE_aixr-text-session"))
        .arg("continuous")
        .arg(&path)
        .args(["2", "1", "16384", "20", "ab", "xyz"])
        .output()
        .unwrap();
    let limited = std::process::Command::new(env!("CARGO_BIN_EXE_aixr-text-session"))
        .arg("continuous")
        .arg(&path)
        .args(["2", "1", "16384", "1", "ab", "xyz"])
        .output()
        .unwrap();
    std::fs::remove_file(path).unwrap();
    assert!(
        run.status.success(),
        "{}",
        String::from_utf8_lossy(&run.stderr)
    );
    let stdout = String::from_utf8(run.stdout).unwrap();
    assert_eq!(stdout.matches("finish=Some(TokenLimit)").count(), 2);
    assert!(stdout.contains("resident_backing_bytes=0"));
    assert!(stdout.contains("native_rows=8 projection_dispatches="));
    assert!(!limited.status.success());
}
#[test]
fn independent_same_input_projection_measurement() {
    let data = varied_fixture();
    let engine = Engine::load(&data, Limits::default()).unwrap();
    let jobs: Vec<_> = (0..8)
        .map(|i| (vec![i as u32, (i + 1) as u32], sampling(i)))
        .collect();
    let run = |max_sequences| {
        let mut q = ContinuousScheduler::new(
            &engine,
            ContinuousConfig {
                prefill_chunk: 2,
                batch: aixr_compact_decoder::BatchLimits {
                    max_sequences,
                    ..Default::default()
                },
                ..Default::default()
            },
        )
        .unwrap();
        let ids: Vec<_> = jobs
            .iter()
            .map(|(p, s)| q.admit_tokens(p, budget(4), *s, None).unwrap())
            .collect();
        let mut dispatch = 0;
        let mut rows = 0;
        let mut decodes = 0;
        let mut elapsed = std::time::Duration::ZERO;
        while let Some(t) = q.tick().unwrap() {
            dispatch += t.stats.actual_projection_dispatches;
            rows += t.stats.decoded_tokens;
            decodes += t.stats.actual_weight_scalar_decodes;
            elapsed += t.elapsed;
        }
        let result: Vec<_> = ids
            .iter()
            .map(|&id| {
                let r = q.request(id).unwrap();
                (
                    r.generated().to_vec(),
                    r.logits().iter().map(|x| x.to_bits()).collect::<Vec<_>>(),
                    r.rng_state(),
                )
            })
            .collect();
        (result, dispatch, rows, decodes, elapsed)
    };
    let a = run(1);
    let b = run(8);
    assert_eq!(a.0, b.0);
    assert_eq!(a.2, b.2);
    assert!(b.1 < a.1 && b.3 < a.3);
    println!("actual native same-input: {} rows, {} -> {} projections; {} -> {} weight scalar decodes, {:?} -> {:?} elapsed (single observation, no general throughput claim)",a.2,a.1,b.1,a.3,b.3,a.4,b.4);
}

#[test]
fn deterministic_randomized_stream_parity_under_arrival_pressure() {
    let data = varied_fixture();
    let engine = Engine::load(&data, Limits::default()).unwrap();
    let mut rng = 0x712ab934u64;
    let mut rand = || {
        rng = rng.wrapping_mul(6364136223846793005).wrapping_add(1);
        (rng >> 32) as usize
    };
    let mut cases = 0;
    let mut streamed = 0;
    let mut compared = 0;
    let mut preemptions = 0;
    let mut replayed = 0;
    for _ in 0..24 {
        let mut q = ContinuousScheduler::new(
            &engine,
            ContinuousConfig {
                prefill_chunk: 1 + rand() % 4,
                max_kv_bytes: 2048 * (1 + rand() % 3),
                batch: aixr_compact_decoder::BatchLimits {
                    max_tokens: 1 + rand() % 8,
                    max_sequences: 1 + rand() % 4,
                    ..Default::default()
                },
                ..Default::default()
            },
        )
        .unwrap();
        let jobs: Vec<_> = (0..3)
            .map(|_| {
                let prompt: Vec<_> = (0..1 + rand() % 4).map(|_| (rand() % 256) as u32).collect();
                let b = Budget {
                    max_new_tokens: 1 + rand() % 4,
                    max_new_bytes: rand() % 8,
                };
                (prompt, b, sampling(rand() as u64))
            })
            .collect();
        let mut ids = Vec::new();
        let mut direct = Vec::new();
        for (p, b, s) in &jobs[..2] {
            ids.push(q.admit_tokens(p, *b, *s, None).unwrap());
            direct.push(engine.start_tokens_with_sampling(p, *b, *s).unwrap());
        }
        let mut ticks = 0;
        while let Some(t) = q.tick().unwrap() {
            ticks += 1;
            assert!(ticks < 200);
            if ticks == 1 {
                let (p, b, s) = &jobs[2];
                ids.push(q.admit_tokens(p, *b, *s, None).unwrap());
                direct.push(engine.start_tokens_with_sampling(p, *b, *s).unwrap());
            }
            for e in t.events {
                match e {
                    ContinuousEvent::Token { id, token } => {
                        let i = ids.iter().position(|x| *x == id).unwrap();
                        let d = &mut direct[i];
                        assert_eq!(Some(token), d.step().unwrap());
                        let r = q.request(id).unwrap();
                        assert_eq!(r.rng_state(), d.rng_state());
                        assert_eq!(r.logits(), d.logits());
                        streamed += 1;
                        compared += r.logits().len();
                    }
                    ContinuousEvent::Finished { id, reason } => {
                        let i = ids.iter().position(|x| *x == id).unwrap();
                        let d = &mut direct[i];
                        if d.status() == Status::Running {
                            assert_eq!(d.step().unwrap(), None);
                        }
                        assert_eq!(reason, as_finish(d.status()));
                    }
                    ContinuousEvent::Prefill { replayed: n, .. } => replayed += n,
                    ContinuousEvent::Preempt { .. } => preemptions += 1,
                    _ => {}
                }
            }
        }
        for (id, d) in ids.iter().zip(&direct) {
            let r = q.request(*id).unwrap();
            assert_eq!(r.generated(), d.generated());
            assert_eq!(r.generated_bytes(), d.generated_bytes());
            assert_eq!(r.logits(), d.logits());
            compared += r.logits().len();
            cases += 1;
        }
    }
    assert!(preemptions > 0 && replayed > 0);
    println!("randomized actual scheduler: {cases} request histories, {streamed} exact streamed tokens, {compared} exact logits, {preemptions} evictions, {replayed} replayed tokens");
}
#[test]
fn prefix_pressure_eviction_precedes_live_request_preemption() {
    let data = varied_fixture();
    let engine = Engine::load(&data, Limits::default()).unwrap();
    let mut q = ContinuousScheduler::new(
        &engine,
        ContinuousConfig {
            prefill_chunk: 1,
            max_kv_bytes: 8500,
            ..Default::default()
        },
    )
    .unwrap();
    q.enable_prefix_cache(ContinuousPrefixConfig {
        max_entries: 8,
        max_bytes: 6500,
        low_watermark_bytes: 1000,
    })
    .unwrap();
    let a = q
        .admit_tokens(&[1, 2, 3], budget(2), sampling(1), None)
        .unwrap();
    let first = q.tick().unwrap().unwrap();
    assert!(first
        .events
        .iter()
        .any(|e| matches!(e,ContinuousEvent::PrefixStored{id,prefix_tokens:1,..} if *id==a)));
    let b = q
        .admit_tokens(&[1, 2, 9], budget(2), sampling(2), None)
        .unwrap();
    let c = q
        .admit_tokens(&[8, 9, 10], budget(2), sampling(3), None)
        .unwrap();
    assert_eq!(q.request(b).unwrap().reused_prefix_tokens(), 1);
    let second = q.tick().unwrap().unwrap();
    assert!(second.prefix_evicted_entries > 0 && second.prefix_evicted_charge > 0);
    assert!(!second
        .events
        .iter()
        .any(|e| matches!(e, ContinuousEvent::Preempt { .. })));
    assert!(second.total_cache_charge <= 8500);
    assert!(q.request(c).unwrap().resident_tokens() > 0);
    let prior = q.prefix_stats();
    assert!(q
        .admit_tokens(&[1, u32::MAX], budget(1), Sampling::Greedy, None)
        .is_err());
    assert_eq!(q.prefix_stats(), prior);
    while q.tick().unwrap().is_some() {}
    for (id, p, seed) in [(a, [1, 2, 3], 1), (b, [1, 2, 9], 2), (c, [8, 9, 10], 3)] {
        let mut d = engine
            .start_tokens_with_sampling(&p, budget(2), sampling(seed))
            .unwrap();
        d.run().unwrap();
        let r = q.request(id).unwrap();
        assert_eq!(r.logits(), d.logits());
        assert_eq!(r.generated(), d.generated());
        assert_eq!(r.rng_state(), d.rng_state());
    }
    println!(
        "prefix pressure: evicted {} entries, {} charged bytes BEFORE live request preemption",
        second.prefix_evicted_entries, second.prefix_evicted_charge
    );
}
#[test]
fn eos_is_streamed_once_without_decoder_work_and_impossible_workspace_stops() {
    let data = fixture(EOS, EOS, 259);
    let engine = Engine::load(&data, Limits::default()).unwrap();
    let mut q = ContinuousScheduler::new(&engine, ContinuousConfig::default()).unwrap();
    let id = q
        .admit_tokens(&[256], budget(3), Sampling::Greedy, None)
        .unwrap();
    let first = q.tick().unwrap().unwrap();
    assert_eq!(first.stats.decoded_tokens, 1);
    assert_eq!(q.request(id).unwrap().resident_tokens(), 1);
    let second = q.tick().unwrap().unwrap();
    assert_eq!(second.stats.decoded_tokens, 0);
    assert_eq!(
        second.events,
        vec![
            ContinuousEvent::Token { id, token: EOS },
            ContinuousEvent::Finished {
                id,
                reason: Finish::Eos
            }
        ]
    );
    assert_eq!(q.request(id).unwrap().generated(), &[EOS]);
    assert!(q.request(id).unwrap().generated_bytes().is_empty());
    assert_eq!(q.resident_backing_bytes().unwrap(), 0);
    assert!(q.tick().unwrap().is_none());
    let mut low = ContinuousScheduler::new(
        &engine,
        ContinuousConfig {
            batch: aixr_compact_decoder::BatchLimits {
                max_workspace_elements: 1,
                ..Default::default()
            },
            ..Default::default()
        },
    )
    .unwrap();
    let bad = low
        .admit_tokens(&[256], budget(1), Sampling::Greedy, None)
        .unwrap();
    let tick = low.tick().unwrap().unwrap();
    assert_eq!(tick.stats.decoded_tokens, 0);
    assert_eq!(
        tick.events,
        vec![ContinuousEvent::Finished {
            id: bad,
            reason: Finish::WorkLimit
        }]
    );
    assert_eq!(low.resident_backing_bytes().unwrap(), 0);
}
