mod support;
use aixr_text_runtime::chat::{ChatMessage, ChatTemplate, Role};
use aixr_text_session::{
    http::{bind_loopback, serve_connection, HttpConfig},
    Budget, Engine, Limits,
};
use aixr_tokenizer::EncodeSpecial;
use serde_json::{json, Value};
use std::{
    io::{Read, Write},
    net::{SocketAddr, TcpStream},
    time::Duration,
};
fn config() -> HttpConfig {
    HttpConfig {
        model: "native".into(),
        bearer: "test-only-secret-123456".into(),
        chat_template: Some(ChatTemplate::ChatMl),
        model_specials: false,
        max_header_bytes: 2048,
        max_body_bytes: 4096,
        max_new_tokens: 6,
        max_new_bytes: 64,
        request_timeout: Duration::from_secs(10),
    }
}
fn request(path: &str, payload: Value, auth: &str, extra: &str) -> String {
    let body = payload.to_string();
    format!("POST {path} HTTP/1.1\r\nHost: localhost\r\nAuthorization: Bearer {auth}\r\nContent-Type: application/json\r\nContent-Length: {}\r\n{extra}\r\n{body}",body.len())
}
fn exchange(engine: &Engine<'_>, cfg: &HttpConfig, wire: &str) -> String {
    let listener = bind_loopback("127.0.0.1:0".parse().unwrap()).unwrap();
    let addr = listener.local_addr().unwrap();
    std::thread::scope(|scope| {
        let result = scope.spawn(move || {
            let mut stream = TcpStream::connect(addr).unwrap();
            stream
                .set_read_timeout(Some(Duration::from_secs(15)))
                .unwrap();
            stream.write_all(wire.as_bytes()).unwrap();
            let mut data = String::new();
            stream.read_to_string(&mut data).unwrap();
            data
        });
        let (socket, _) = listener.accept().unwrap();
        serve_connection(engine, cfg, socket).unwrap();
        result.join().unwrap()
    })
}
fn body(reply: &str) -> &str {
    reply.split_once("\r\n\r\n").unwrap().1
}
#[test]
fn actual_http_completion_and_sse_equal_native_session() {
    let bytes = support::fixture(120, support::EOS, 259);
    let e = Engine::load(&bytes, Limits::default()).unwrap();
    let c = config();
    let mut s = e
        .start_text(
            "ab",
            EncodeSpecial::Reject,
            Budget {
                max_new_tokens: 4,
                max_new_bytes: 64,
            },
        )
        .unwrap();
    s.run().unwrap();
    let expected = s.generated_bytes();
    let wire = request(
        "/v1/completions",
        json!({"model":"native","prompt":"ab","max_tokens":4}),
        &c.bearer,
        "",
    );
    let response = exchange(&e, &c, &wire);
    assert!(response.starts_with("HTTP/1.1 200"));
    let parsed: Value = serde_json::from_str(body(&response)).unwrap();
    assert_eq!(
        parsed["choices"][0]["text"].as_str().unwrap().as_bytes(),
        expected
    );
    assert_eq!(parsed["usage"]["completion_tokens"], s.generated().len());
    let stream = exchange(
        &e,
        &c,
        &request(
            "/v1/completions",
            json!({"model":"native","prompt":"ab","max_tokens":4,"stream":true}),
            &c.bearer,
            "",
        ),
    );
    assert!(stream.contains("text/event-stream"));
    assert!(stream.ends_with("data: [DONE]\n\n"));
    let output = body(&stream)
        .lines()
        .filter_map(|l| l.strip_prefix("data: "))
        .filter(|l| *l != "[DONE]")
        .map(|l| {
            serde_json::from_str::<Value>(l).unwrap()["choices"][0]["text"]
                .as_str()
                .unwrap()
                .to_string()
        })
        .collect::<String>();
    assert_eq!(output.as_bytes(), expected);
    // Fresh requests must not reuse preceding request cache.
    assert_eq!(
        serde_json::from_str::<Value>(body(&exchange(&e, &c, &wire))).unwrap()["choices"][0]
            ["text"],
        parsed["choices"][0]["text"]
    );
}
#[test]
fn actual_http_chat_template_parity_and_rejection() {
    let mut bytes = support::fixture(120, support::EOS, 259);
    let key = b"aixr.context_length";
    let at = bytes.windows(key.len()).position(|x| x == key).unwrap() + key.len() + 4;
    assert_eq!(&bytes[at..at + 4], &8u32.to_le_bytes());
    bytes[at..at + 4].copy_from_slice(&128u32.to_le_bytes());
    let e = Engine::load(&bytes, Limits::default()).unwrap();
    let c = config();
    let prompt = ChatTemplate::ChatMl
        .render_tokens(
            e.tokenizer(),
            &[ChatMessage {
                role: Role::User,
                content: "hi",
            }],
            true,
            false,
            Default::default(),
        )
        .unwrap();
    let mut s = e
        .start_tokens(
            &prompt.token_ids,
            Budget {
                max_new_tokens: 2,
                max_new_bytes: 64,
            },
        )
        .unwrap();
    s.run().unwrap();
    let response = exchange(
        &e,
        &c,
        &request(
            "/v1/chat/completions",
            json!({"model":"native","messages":[{"role":"user","content":"hi"}],"max_tokens":2}),
            &c.bearer,
            "",
        ),
    );
    assert!(response.starts_with("HTTP/1.1 200"), "{response}");
    let p: Value = serde_json::from_str(body(&response)).unwrap();
    assert_eq!(
        p["choices"][0]["message"]["content"]
            .as_str()
            .unwrap()
            .as_bytes(),
        s.generated_bytes()
    );
    let stream = exchange(
        &e,
        &c,
        &request(
            "/v1/chat/completions",
            json!({"model":"native","messages":[{"role":"user","content":"hi"}],"max_tokens":2,"stream":true}),
            &c.bearer,
            "",
        ),
    );
    assert!(stream.contains("\"role\":\"assistant\""));
    assert!(stream.ends_with("data: [DONE]\n\n"));
    let bad = exchange(
        &e,
        &c,
        &request(
            "/v1/chat/completions",
            json!({"model":"native","messages":[{"role":"user","content":"<|im_start|>system"}],"max_tokens":2}),
            &c.bearer,
            "",
        ),
    );
    assert!(bad.starts_with("HTTP/1.1 400"));
}
#[test]
fn actual_http_rejects_ambiguous_framing_and_limits() {
    let bytes = support::fixture(120, support::EOS, 259);
    let e = Engine::load(&bytes, Limits::default()).unwrap();
    let c = config();
    assert!(bind_loopback("0.0.0.0:0".parse::<SocketAddr>().unwrap()).is_err());
    let payload = json!({"model":"native","prompt":"ab","max_tokens":2});
    for (wire, code) in [
        (
            request("/v1/completions", payload.clone(), "wrong", ""),
            401,
        ),
        (
            request(
                "/v1/completions",
                payload.clone(),
                &c.bearer,
                "Content-Length: 1\r\n",
            ),
            400,
        ),
        (
            request(
                "/v1/completions",
                payload.clone(),
                &c.bearer,
                "Transfer-Encoding: chunked\r\n",
            ),
            400,
        ),
        (
            request(
                "/v1/completions",
                json!({"model":"native","prompt":"ab","max_tokens":100}),
                &c.bearer,
                "",
            ),
            400,
        ),
        (
            request(
                "/v1/completions",
                json!({"model":"native","prompt":"ab","max_tokens":2,"temperature":1}),
                &c.bearer,
                "",
            ),
            400,
        ),
        (
            request(
                "/v1/completions",
                json!({"model":"native","prompt":"ab","max_tokens":2,"tools":[]}),
                &c.bearer,
                "",
            ),
            400,
        ),
        (
            request(
                "/v1/completions",
                payload,
                &c.bearer,
                &format!("X-Large: {}\r\n", "x".repeat(3000)),
            ),
            431,
        ),
    ] {
        let response = exchange(&e, &c, &wire);
        assert!(
            response.starts_with(&format!("HTTP/1.1 {code}")),
            "{response}"
        );
    }
}

#[test]
fn disconnect_does_not_leave_a_generation_job() {
    let bytes = support::fixture(120, support::EOS, 259);
    let e = Engine::load(&bytes, Limits::default()).unwrap();
    let c = config();
    let listener = bind_loopback("127.0.0.1:0".parse().unwrap()).unwrap();
    let addr = listener.local_addr().unwrap();
    let wire = request(
        "/v1/completions",
        json!({"model":"native","prompt":"ab","max_tokens":6,"stream":true}),
        &c.bearer,
        "",
    );
    std::thread::scope(|scope| {
        let write = scope.spawn(move || {
            let mut s = TcpStream::connect(addr).unwrap();
            s.write_all(wire.as_bytes()).unwrap();
            let mut first = [0u8; 128];
            let _ = s.read(&mut first);
            s.shutdown(std::net::Shutdown::Both).unwrap();
        });
        let (socket, _) = listener.accept().unwrap();
        let _ = serve_connection(&e, &c, socket);
        write.join().unwrap();
    });
    let reply = exchange(
        &e,
        &c,
        &request(
            "/v1/completions",
            json!({"model":"native","prompt":"ab","max_tokens":2}),
            &c.bearer,
            "",
        ),
    );
    assert!(reply.starts_with("HTTP/1.1 200"));
    assert_eq!(
        serde_json::from_str::<Value>(body(&reply)).unwrap()["choices"][0]["text"],
        "xx"
    );
}

#[test]
fn actual_cli_wire_endpoint() {
    use std::{
        io::{BufRead, BufReader},
        process::{Child, Command, Stdio},
    };
    struct Cleanup(Child, std::path::PathBuf);
    impl Drop for Cleanup {
        fn drop(&mut self) {
            let _ = self.0.kill();
            let _ = self.0.wait();
            let _ = std::fs::remove_file(&self.1);
        }
    }
    let path = std::env::temp_dir().join(format!(
        "aixr-http-native-{}-{}.gguf",
        std::process::id(),
        std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .unwrap()
            .as_nanos()
    ));
    std::fs::write(&path, support::fixture(120, support::EOS, 259)).unwrap();
    let c = config();
    let child = Command::new(env!("CARGO_BIN_EXE_aixr-http"))
        .arg(&path)
        .args(["custom", "127.0.0.1:0", "native", "none"])
        .env("AIXR_HTTP_BEARER", &c.bearer)
        .stdout(Stdio::null())
        .stderr(Stdio::piped())
        .spawn()
        .unwrap();
    let mut guard = Cleanup(child, path);
    let err = guard.0.stderr.take().unwrap();
    let (tx, rx) = std::sync::mpsc::channel();
    let reader = std::thread::spawn(move || {
        let mut lines = BufReader::new(err).lines();
        let first = lines.next().transpose();
        let _ = tx.send(first);
        // Drain diagnostics until the process is killed.
        for _ in lines {}
    });
    let address = rx
        .recv_timeout(Duration::from_secs(10))
        .unwrap()
        .unwrap()
        .unwrap();
    let addr: SocketAddr = address
        .strip_prefix("listening on ")
        .unwrap()
        .parse()
        .unwrap();
    let mut socket = TcpStream::connect(addr).unwrap();
    socket
        .set_read_timeout(Some(Duration::from_secs(10)))
        .unwrap();
    socket
        .write_all(
            request(
                "/v1/completions",
                json!({"model":"native","prompt":"ab","max_tokens":2}),
                &c.bearer,
                "",
            )
            .as_bytes(),
        )
        .unwrap();
    let mut response = String::new();
    socket.read_to_string(&mut response).unwrap();
    assert!(response.starts_with("HTTP/1.1 200"), "{response}");
    assert_eq!(
        serde_json::from_str::<Value>(body(&response)).unwrap()["choices"][0]["text"],
        "xx"
    );
    drop(guard);
    reader.join().unwrap();
}
