#[allow(dead_code)]
mod support;
use aixr_text_session::{Budget, Engine, Limits, Sampling};
use aixr_tokenizer::EncodeSpecial;
use serde_json::Value;
use sha2::{Digest, Sha256};
use std::{
    io::{BufRead, BufReader},
    process::{Command, Stdio},
};

#[test]
fn distinct_os_processes_continue_native_kv_without_replay() {
    let file = std::env::temp_dir().join(format!("aixr-lease-{}.gguf", std::process::id()));
    let data = support::varied_fixture();
    std::fs::write(&file, &data).unwrap();
    let engine = Engine::load(&data, Limits::default()).unwrap();
    let mut scalars = 0;
    let mut transferred = 0;
    for (i, (prompt, seed, steps)) in [
        ("a", 19, 0),
        ("ab", 71, 1),
        ("abc", 99, 2),
        ("abab", 420, 3),
    ]
    .into_iter()
    .enumerate()
    {
        let mut expected = engine
            .start_text_with_sampling(
                prompt,
                EncodeSpecial::Literal,
                Budget {
                    max_new_tokens: 4,
                    max_new_bytes: 65536,
                },
                Sampling::Sample {
                    temperature: 0.75,
                    top_k: Some(5),
                    top_p: 0.8,
                    seed,
                },
            )
            .unwrap();
        for _ in 0..steps {
            expected.step().unwrap();
        }
        let initial_logits = expected
            .logits()
            .iter()
            .map(|x| x.to_bits())
            .collect::<Vec<_>>();
        let initial_rng = expected.rng_state();
        let n = expected.checkpoint_native().unwrap().len();
        let lease = format!("{:064x}", i + 1);
        let secret = "b1".repeat(32);
        let mut child = Command::new(env!("CARGO_BIN_EXE_aixr-kv-lease"))
            .args(["decode", file.to_str().unwrap(), "custom", "127.0.0.1:0"])
            .env("AIXR_KV_SECRET", &secret)
            .env("AIXR_KV_LEASE", &lease)
            .stdout(Stdio::piped())
            .spawn()
            .unwrap();
        let mut reader = BufReader::new(child.stdout.take().unwrap());
        let mut addr = String::new();
        reader.read_line(&mut addr).unwrap();
        let send = Command::new(env!("CARGO_BIN_EXE_aixr-kv-lease"))
            .args([
                "prefill",
                file.to_str().unwrap(),
                "custom",
                addr.trim(),
                prompt,
                &seed.to_string(),
                "4",
                &steps.to_string(),
            ])
            .env("AIXR_KV_SECRET", &secret)
            .env("AIXR_KV_LEASE", &lease)
            .output()
            .unwrap();
        assert!(send.status.success(), "{:?}", send);
        let mut result = String::new();
        reader.read_line(&mut result).unwrap();
        assert!(child.wait().unwrap().success());
        let a: Value = serde_json::from_slice(&send.stdout).unwrap();
        let b: Value = serde_json::from_str(&result).unwrap();
        assert_ne!(a["pid"], b["pid"]);
        assert_eq!(b["pid"], child.id());
        assert_eq!(a["bytes"], n);
        assert_eq!(b["bytes"], n);
        assert_eq!(b["committed_tokens"], steps);
        assert_eq!(b["prompt_tokens"], expected.prompt().len());
        assert_eq!(b["initial_logits"], serde_json::json!(initial_logits));
        assert_eq!(b["initial_rng"], initial_rng);
        expected.run().unwrap();
        assert_eq!(b["tokens"], serde_json::json!(expected.generated()));
        assert_eq!(
            b["final_logits"],
            serde_json::json!(expected
                .logits()
                .iter()
                .map(|x| x.to_bits())
                .collect::<Vec<_>>())
        );
        assert_eq!(
            b["final_digest"],
            format!(
                "{:x}",
                Sha256::digest(expected.checkpoint_native().unwrap())
            )
        );
        scalars += 2 * initial_logits.len();
        transferred += n;
    }
    std::fs::remove_file(file).unwrap();
    eprintln!("8 independent worker processes, {scalars} bit-exact logit comparisons, {transferred} native snapshot bytes");
}

#[test]
fn lease_credit_mismatch_and_cancel_drop_both_owners() {
    use aixr_text_session::disaggregate::{accept_lease, transfer_and_release, LeaseConfig};
    use std::{
        net::{TcpListener, TcpStream},
        time::Duration,
    };
    let data = support::varied_fixture();
    let other = support::fixture(120, support::EOS, 259);
    let engine = Engine::load(&data, Limits::default()).unwrap();
    let mismatch = Engine::load(&other, Limits::default()).unwrap();
    for variant in 0..4 {
        let base = LeaseConfig {
            secret: [9; 32],
            lease: [4; 32],
            max_snapshot_bytes: 1 << 20,
            timeout: Duration::from_secs(3),
        };
        let mut remote = base.clone();
        if variant == 0 {
            remote.max_snapshot_bytes = 128;
        }
        if variant == 2 {
            remote.secret[0] ^= 1;
        }
        let target = if variant == 1 { &mismatch } else { &engine };
        let listener = TcpListener::bind("127.0.0.1:0").unwrap();
        let addr = listener.local_addr().unwrap();
        let mut s = engine
            .start_text(
                "abc",
                EncodeSpecial::Literal,
                Budget {
                    max_new_tokens: 3,
                    max_new_bytes: 64,
                },
            )
            .unwrap();
        if variant == 3 {
            s.cancel();
        }
        std::thread::scope(|scope| {
            let server = scope.spawn(move || {
                let (socket, _) = listener.accept().unwrap();
                assert!(accept_lease(target, socket, &remote).is_err());
            });
            let socket = TcpStream::connect(addr).unwrap();
            assert!(transfer_and_release(s, socket, &base).is_err());
            server.join().unwrap();
        });
    }
}
