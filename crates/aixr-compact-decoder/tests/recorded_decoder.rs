#![cfg(feature = "vulkan-model")]
#[path = "../../aixr-model-loader/tests/support/llama.rs"]
mod support;
use aixr_compact_decoder::recorded_decoder::{Error, Limits as CaptureLimits, RecordedDecoder};
use aixr_compact_decoder::{load_llama, Limits};
use aixr_vulkan::{AdapterKind, AdapterPolicy, GeneratedCompiler, GeneratedLimits, VulkanBackend};
use std::{
    fs,
    path::PathBuf,
    sync::atomic::{AtomicU64, Ordering},
};
use support::*;
static ID: AtomicU64 = AtomicU64::new(0);
struct Temp(PathBuf);
impl Temp {
    fn new() -> Self {
        let p = std::env::temp_dir().join(format!(
            "aixr-capture-model-{}-{}",
            std::process::id(),
            ID.fetch_add(1, Ordering::Relaxed)
        ));
        fs::create_dir(&p).unwrap();
        Self(p)
    }
}
impl Drop for Temp {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.0);
    }
}
fn compiler() -> PathBuf {
    std::env::var_os("AIXR_GLSLANG")
        .map(PathBuf::from)
        .unwrap_or_else(|| {
            std::env::split_paths(&std::env::var_os("PATH").unwrap())
                .find_map(|p| {
                    let p = p.join(if cfg!(windows) {
                        "glslangValidator.exe"
                    } else {
                        "glslangValidator"
                    });
                    p.is_file().then_some(p)
                })
                .unwrap()
        })
}
fn compare(actual: &[Vec<f32>], oracle: &[Vec<f64>], max: &mut f64) -> usize {
    assert_eq!(actual.len(), oracle.len());
    let mut n = 0;
    for (a, e) in actual.iter().zip(oracle) {
        assert_eq!(a.len(), e.len());
        for (&v, &r) in a.iter().zip(e) {
            let d = (f64::from(v) - r).abs();
            assert!(d <= 3e-6 + 3e-6 * r.abs(), "{v} vs {r}, abs {d}");
            *max = max.max(d);
            n += 1;
        }
    }
    n
}
#[test]
#[ignore = "actual native Vulkan and glslangValidator"]
fn captured_whole_llama_decoder_late_token_position_and_immutable_kv_forks() {
    let temp = Temp::new();
    let gpu = VulkanBackend::new(0, AdapterPolicy::AnyVulkan).unwrap();
    if std::env::var_os("AIXR_TEST_REQUIRE_SOFTWARE").is_some() {
        assert_eq!(gpu.info().kind, AdapterKind::SoftwareCpu);
    }
    let mut compiler =
        GeneratedCompiler::new(&gpu, &compiler(), &temp.0, GeneratedLimits::default()).unwrap();
    let mut count = 0;
    let mut max = 0f64;
    for (tied, heads) in [(true, 1), (false, 2)] {
        let f = fixture(tied, heads);
        let bytes = f.encode();
        let model = load_llama(&bytes, &Limits::default()).unwrap();
        let capture = RecordedDecoder::prepare(
            &model,
            &mut compiler,
            CaptureLimits {
                capacity: 8,
                ..Default::default()
            },
        )
        .unwrap();
        assert_eq!(capture.identity(), model.identity());
        assert_eq!(
            capture.report().resident_parameter_bytes as u64,
            capture.report().parameter_upload_bytes
        );
        assert_eq!(
            capture.report().cache_payload_bytes_per_session,
            2 * L * 8 * model.kv_width().unwrap() * 4
        );
        let baseline = model.session().unwrap().append(&TOKENS).unwrap();
        let ordinary = aixr_compact_decoder::vulkan_model::VulkanModel::upload(
            &model,
            gpu.clone(),
            Default::default(),
        )
        .unwrap();
        let mut ordinary_session = ordinary.session().unwrap();
        let ordinary_values = ordinary_session.append(&TOKENS).unwrap();
        let ordinary_report = ordinary_session.report();
        let ordinary_cpu = ordinary_values
            .iter()
            .map(|r| r.iter().map(|&v| f64::from(v)).collect())
            .collect::<Vec<Vec<f64>>>();

        let mut session = capture.session().unwrap();
        let first = session.append(&TOKENS[..2]).unwrap();
        let mut fork = session.fork();
        let tail = session.append(&TOKENS[2..]).unwrap();
        let all = first.iter().chain(tail.iter()).cloned().collect::<Vec<_>>();
        count += compare(&all, &f.oracle(&TOKENS, true), &mut max);
        let cpu = baseline
            .iter()
            .map(|r| r.iter().map(|&v| f64::from(v)).collect())
            .collect::<Vec<Vec<f64>>>();
        count += compare(&all, &cpu, &mut max);
        count += compare(&all, &ordinary_cpu, &mut max);
        println!("ordinary native {} submissions/{} dispatches for six tokens, captured {} submissions/step",ordinary_report.native_submissions,ordinary_report.native_dispatches,session.report().native_submissions);
        let step = session.report();
        assert_eq!(step.token_and_position_upload_bytes, 8);
        assert_eq!(
            step.graph_address_table_bytes,
            ((capture.report().native_graph_values + 1) * 8) as u64
        );
        assert_eq!(
            step.cache_update_bytes,
            capture.report().cache_payload_bytes_per_session as u64
        );
        assert_eq!(step.explicit_logits_readback_bytes, (V * 4) as u64);
        assert_eq!(
            step.native_dispatches,
            capture.report().native_graph_nodes as u64
        );
        assert_eq!(step.native_submissions, 6);
        assert_eq!(step.native_validation_readback_bytes, 4);
        let alt = [2, 1, 0, 8];
        let actual = fork.append(&alt).unwrap();
        let mut tokens = TOKENS[..2].to_vec();
        tokens.extend(alt);
        count += compare(&actual, &f.oracle(&tokens, true)[2..], &mut max);
        fork.rewind(2).unwrap();
        assert_eq!(fork.append(&TOKENS[2..]).unwrap(), tail);
        assert_eq!(session.position(), TOKENS.len());
        assert_eq!(fork.position(), TOKENS.len());
        let stats = capture.recording_stats().unwrap();
        assert_eq!(stats.recordings, 1);
        assert_eq!(stats.replays, 14);
        assert!(matches!(
            session.append(&[0, V]),
            Err(Error::InvalidToken(_))
        ));
        assert!(matches!(
            session.append(&[0, 1, 2]),
            Err(Error::InvalidPosition)
        ));
        assert_eq!(session.position(), 6);
        assert_eq!(capture.recording_stats().unwrap(), stats);
        let mut checks = 0;
        let cancelled = session.append_cancellable(&[0, 1], || {
            checks += 1;
            checks == 2
        });
        assert!(matches!(cancelled, Err(Error::Cancelled)));
        assert_eq!(session.position(), 6);
        assert_eq!(
            capture.recording_stats().unwrap().replays,
            stats.replays + 1
        );
        assert_eq!(session.append(&[0, 1]).unwrap().len(), 2);
        assert_eq!(session.position(), 8);
        assert!(session.step(1).is_err());
        assert_eq!(session.position(), 8);
        let mut contenders = Vec::new();
        for _ in 0..12 {
            contenders.push(capture.session().unwrap());
        }
        let barrier = std::sync::Barrier::new(contenders.len());
        let outcomes = std::thread::scope(|scope| {
            let mut joins = Vec::new();
            for mut c in contenders {
                let b = &barrier;
                joins.push(scope.spawn(move || {
                    b.wait();
                    match c.try_step(1) {
                        Ok(v) => {
                            assert_eq!(c.position(), 1);
                            Some(v)
                        }
                        Err(Error::Busy) => {
                            assert_eq!(c.position(), 0);
                            None
                        }
                        Err(e) => panic!("{e}"),
                    }
                }));
            }
            joins
                .into_iter()
                .map(|j| j.join().unwrap())
                .collect::<Vec<_>>()
        });
        let successes = outcomes.iter().flatten().count();
        assert!(successes >= 1 && successes < outcomes.len());
        for actual in outcomes.iter().flatten() {
            count += compare(
                std::slice::from_ref(actual),
                &f.oracle(&[1], true),
                &mut max,
            );
        }
        if tied {
            let old_recording = capture.recording_stats().unwrap();
            let smaller = RecordedDecoder::prepare(
                &model,
                &mut compiler,
                CaptureLimits {
                    capacity: 4,
                    ..Default::default()
                },
            )
            .unwrap();
            let mut recaptured = smaller.session().unwrap();
            let v = recaptured.append(&TOKENS[..4]).unwrap();
            count += compare(&v, &f.oracle(&TOKENS[..4], true), &mut max);
            assert_eq!(smaller.recording_stats().unwrap().recordings, 1);
            assert_eq!(smaller.recording_stats().unwrap().replays, 4);
            assert_eq!(capture.recording_stats().unwrap(), old_recording);
            assert!(recaptured.step(1).is_err());
            println!("explicit capacity recapture 8→4, 36 independent logits, original recording unchanged");
        }
        println!(
            "native capture contention: {successes} completed, {} busy rejected without mutation",
            outcomes.len() - successes
        );
        println!("capture tied={tied} kv={heads}, nodes={}, graph_values={}, resident={} B, cache={} B, replay submissions={} and metadata={} B/step",capture.report().native_graph_nodes,capture.report().native_graph_values,capture.report().resident_parameter_bytes,capture.report().cache_payload_bytes_per_session,step.native_submissions,step.graph_address_table_bytes);
    }
    println!("native whole decoder captured output: {count} independent values max_abs={max:.12e}, compiler {:?}",compiler.stats());
}
