//! Restricted one-request loopback HTTP/1.1 native text generation server.
//! No arbitrary model loading, proxy, tool execution or metadata templating.
use crate::{Budget, Engine, Status};
use aixr_text_runtime::chat::{ChatLimits, ChatMessage, ChatTemplate, Role};
use aixr_tokenizer::EncodeSpecial;
use serde::Deserialize;
use serde_json::{json, Value};
use std::{
    io::{self, BufRead, BufReader, Read, Write},
    net::{SocketAddr, TcpListener, TcpStream},
    time::{Duration, Instant},
};

#[derive(Clone)]
pub struct HttpConfig {
    pub model: String,
    pub bearer: String,
    pub chat_template: Option<ChatTemplate>,
    pub model_specials: bool,
    pub max_header_bytes: usize,
    pub max_body_bytes: usize,
    pub max_new_tokens: usize,
    pub max_new_bytes: usize,
    pub request_timeout: Duration,
}
impl HttpConfig {
    pub fn validate(&self) -> io::Result<()> {
        if self.model.is_empty()
            || self.model.len() > 256
            || self.bearer.len() < 16
            || self.bearer.len() > 256
            || !self.bearer.bytes().all(|b| b.is_ascii_graphic())
            || !(256..=65536).contains(&self.max_header_bytes)
            || !(1..=1024 * 1024).contains(&self.max_body_bytes)
            || !(1..=4096).contains(&self.max_new_tokens)
            || !(1..=1024 * 1024).contains(&self.max_new_bytes)
            || self.request_timeout.is_zero()
            || self.request_timeout > Duration::from_secs(600)
        {
            return Err(invalid("invalid server limits or bearer"));
        }
        Ok(())
    }
}
pub fn bind_loopback(addr: SocketAddr) -> io::Result<TcpListener> {
    if !addr.ip().is_loopback() {
        return Err(invalid("only explicit loopback addresses are accepted"));
    }
    TcpListener::bind(addr)
}
fn invalid(msg: &'static str) -> io::Error {
    io::Error::new(io::ErrorKind::InvalidInput, msg)
}
fn remaining(deadline: Instant) -> io::Result<Duration> {
    let d = deadline.saturating_duration_since(Instant::now());
    if d.is_zero() {
        Err(io::Error::new(io::ErrorKind::TimedOut, "request deadline"))
    } else {
        Ok(d)
    }
}
fn equal_secret(a: &str, b: &str) -> bool {
    let mut diff = a.len() ^ b.len();
    for i in 0..b.len() {
        diff |= usize::from(a.as_bytes().get(i).copied().unwrap_or(0) ^ b.as_bytes()[i]);
    }
    diff == 0
}
#[derive(Debug)]
struct Failure {
    status: u16,
    message: &'static str,
}
fn fail(status: u16, message: &'static str) -> Failure {
    Failure { status, message }
}
fn reason(status: u16) -> &'static str {
    match status {
        200 => "OK",
        400 => "Bad Request",
        401 => "Unauthorized",
        404 => "Not Found",
        405 => "Method Not Allowed",
        408 => "Request Timeout",
        413 => "Content Too Large",
        415 => "Unsupported Media Type",
        431 => "Request Header Fields Too Large",
        _ => "Internal Server Error",
    }
}
fn io_failure(e: io::Error) -> Failure {
    if matches!(
        e.kind(),
        io::ErrorKind::TimedOut | io::ErrorKind::WouldBlock
    ) {
        fail(408, "request timeout")
    } else {
        fail(400, "invalid request")
    }
}
fn read_line(
    reader: &mut BufReader<TcpStream>,
    consumed: &mut usize,
    cap: usize,
    deadline: Instant,
) -> Result<String, Failure> {
    let mut line = Vec::new();
    loop {
        reader
            .get_ref()
            .set_read_timeout(Some(remaining(deadline).map_err(io_failure)?))
            .map_err(io_failure)?;
        let buf = reader.fill_buf().map_err(io_failure)?;
        if buf.is_empty() {
            return Err(fail(400, "truncated headers"));
        }
        let n = buf
            .iter()
            .position(|&b| b == b'\n')
            .map_or(buf.len(), |i| i + 1);
        *consumed = consumed.checked_add(n).ok_or(fail(431, "header limit"))?;
        if *consumed > cap {
            return Err(fail(431, "header limit"));
        }
        line.extend_from_slice(&buf[..n]);
        reader.consume(n);
        if line.ends_with(b"\n") {
            break;
        }
    }
    if !line.ends_with(b"\r\n") {
        return Err(fail(400, "CRLF required"));
    }
    line.truncate(line.len() - 2);
    if !line.iter().all(|x| (32..=126).contains(x) || *x == b'\t') {
        return Err(fail(400, "invalid header bytes"));
    }
    String::from_utf8(line).map_err(|_| fail(400, "invalid header encoding"))
}
#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Completion {
    model: String,
    prompt: String,
    max_tokens: usize,
    #[serde(default)]
    stream: bool,
    #[serde(default)]
    temperature: Option<f64>,
    #[serde(default)]
    n: Option<usize>,
}
#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Message {
    role: String,
    content: String,
}
#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Chat {
    model: String,
    messages: Vec<Message>,
    max_tokens: usize,
    #[serde(default)]
    stream: bool,
    #[serde(default)]
    temperature: Option<f64>,
    #[serde(default)]
    n: Option<usize>,
}
struct Request {
    chat: bool,
    body: Vec<u8>,
}
fn read_request(stream: &TcpStream, c: &HttpConfig, deadline: Instant) -> Result<Request, Failure> {
    let mut r = BufReader::with_capacity(8192, stream.try_clone().map_err(io_failure)?);
    let mut used = 0;
    let line = read_line(&mut r, &mut used, c.max_header_bytes, deadline)?;
    let parts: Vec<_> = line.split(' ').collect();
    if parts.len() != 3 || parts[2] != "HTTP/1.1" {
        return Err(fail(400, "HTTP/1.1 required"));
    }
    if parts[0] != "POST" {
        return Err(fail(405, "POST required"));
    }
    let chat = match parts[1] {
        "/v1/completions" => false,
        "/v1/chat/completions" => true,
        _ => return Err(fail(404, "route not found")),
    };
    let mut length = None;
    let mut auth = None;
    let mut media = None;
    let mut host = false;
    loop {
        let l = read_line(&mut r, &mut used, c.max_header_bytes, deadline)?;
        if l.is_empty() {
            break;
        }
        let (key, val) = l.split_once(':').ok_or(fail(400, "malformed header"))?;
        if key.is_empty() || !key.bytes().all(|b| b.is_ascii_alphanumeric() || b == b'-') {
            return Err(fail(400, "invalid header name"));
        }
        let val = val.trim_matches([' ', '\t']);
        match key.to_ascii_lowercase().as_str() {
            "content-length" => {
                if length.is_some() || val.is_empty() || !val.bytes().all(|b| b.is_ascii_digit()) {
                    return Err(fail(400, "invalid content length"));
                }
                length = Some(val.parse::<usize>().map_err(|_| fail(413, "body limit"))?);
            }
            "authorization" => {
                if auth.replace(val.to_owned()).is_some() {
                    return Err(fail(400, "duplicate authorization"));
                }
            }
            "content-type" => {
                if media.replace(val.to_owned()).is_some() {
                    return Err(fail(400, "duplicate content type"));
                }
            }
            "host" => {
                if host || val.is_empty() {
                    return Err(fail(400, "invalid host header"));
                }
                host = true;
            }
            "transfer-encoding" | "expect" | "upgrade" => {
                return Err(fail(400, "unsupported request framing"))
            }
            _ => {}
        }
    }
    if !host {
        return Err(fail(400, "missing host"));
    }
    if !auth
        .as_deref()
        .and_then(|x| x.strip_prefix("Bearer "))
        .is_some_and(|x| equal_secret(x, &c.bearer))
    {
        return Err(fail(401, "unauthorized"));
    }
    if !media.as_deref().is_some_and(|m| {
        m.split(';')
            .next()
            .is_some_and(|x| x.trim().eq_ignore_ascii_case("application/json"))
    }) {
        return Err(fail(415, "JSON required"));
    }
    let len = length.ok_or(fail(400, "content length required"))?;
    if len == 0 || len > c.max_body_bytes {
        return Err(fail(413, "body limit"));
    }
    let mut body = vec![0; len];
    let mut pos = 0;
    while pos < len {
        r.get_ref()
            .set_read_timeout(Some(remaining(deadline).map_err(io_failure)?))
            .map_err(io_failure)?;
        let n = r.read(&mut body[pos..]).map_err(io_failure)?;
        if n == 0 {
            return Err(fail(400, "truncated body"));
        }
        pos += n;
    }
    Ok(Request { chat, body })
}
fn write_bytes(s: &mut TcpStream, mut data: &[u8], deadline: Instant) -> io::Result<()> {
    while !data.is_empty() {
        s.set_write_timeout(Some(remaining(deadline)?))?;
        let n = s.write(data)?;
        if n == 0 {
            return Err(io::ErrorKind::WriteZero.into());
        }
        data = &data[n..];
    }
    Ok(())
}
fn respond(s: &mut TcpStream, status: u16, value: Value, deadline: Instant) -> io::Result<()> {
    let body = serde_json::to_vec(&value).map_err(io::Error::other)?;
    let head=format!("HTTP/1.1 {status} {}\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\nCache-Control: no-store\r\nX-Content-Type-Options: nosniff\r\n\r\n",reason(status),body.len());
    write_bytes(s, head.as_bytes(), deadline)?;
    write_bytes(s, &body, deadline)
}
fn event(s: &mut TcpStream, v: &Value, deadline: Instant) -> io::Result<()> {
    let bytes = serde_json::to_vec(v).map_err(io::Error::other)?;
    write_bytes(s, b"data: ", deadline)?;
    write_bytes(s, &bytes, deadline)?;
    write_bytes(s, b"\n\n", deadline)
}
fn finish(status: Status) -> &'static str {
    match status {
        Status::Eos => "stop",
        Status::TokenLimit | Status::ByteLimit => "length",
        _ => "cancelled",
    }
}
fn utf8_delta(pending: &mut Vec<u8>, last: bool) -> String {
    if last {
        return String::from_utf8_lossy(&std::mem::take(pending)).into_owned();
    }
    let mut out = String::new();
    loop {
        match std::str::from_utf8(pending) {
            Ok(txt) => {
                out.push_str(txt);
                pending.clear();
                break;
            }
            Err(e) => {
                let valid = e.valid_up_to();
                out.push_str(std::str::from_utf8(&pending[..valid]).expect("validated prefix"));
                if let Some(n) = e.error_len() {
                    out.push('\u{fffd}');
                    pending.drain(..valid + n);
                } else {
                    pending.drain(..valid);
                    break;
                }
            }
        }
    }
    out
}
struct Prepared {
    ids: Vec<u32>,
    max: usize,
    stream: bool,
    chat: bool,
}
fn prepare(engine: &Engine<'_>, c: &HttpConfig, r: Request) -> Result<Prepared, Failure> {
    let (ids, max, stream, model, temp, n) = if r.chat {
        let x: Chat =
            serde_json::from_slice(&r.body).map_err(|_| fail(400, "invalid chat JSON"))?;
        let template = c
            .chat_template
            .ok_or(fail(400, "chat template not configured"))?;
        let messages = x
            .messages
            .iter()
            .map(|m| {
                Ok(ChatMessage {
                    role: Role::parse(&m.role).map_err(|_| fail(400, "invalid message role"))?,
                    content: &m.content,
                })
            })
            .collect::<Result<Vec<_>, Failure>>()?;
        let ids = template
            .render_tokens(
                engine.tokenizer(),
                &messages,
                true,
                c.model_specials,
                ChatLimits::default(),
            )
            .map_err(|_| fail(400, "invalid chat framing or tokenizer"))?
            .token_ids;
        (ids, x.max_tokens, x.stream, x.model, x.temperature, x.n)
    } else {
        let x: Completion =
            serde_json::from_slice(&r.body).map_err(|_| fail(400, "invalid completion JSON"))?;
        let ids = engine
            .encode_text(&x.prompt, EncodeSpecial::Reject)
            .map_err(|_| fail(400, "invalid prompt"))?;
        (ids, x.max_tokens, x.stream, x.model, x.temperature, x.n)
    };
    if model != c.model {
        return Err(fail(404, "unknown model"));
    }
    if max == 0
        || max > c.max_new_tokens
        || temp.is_some_and(|x| x != 0.)
        || n.is_some_and(|x| x != 1)
    {
        return Err(fail(400, "unsupported generation options"));
    }
    Ok(Prepared {
        ids,
        max,
        stream,
        chat: r.chat,
    })
}
/// Handle exactly one local connection. Streaming writes each committed UTF-8
/// delta as a real SSE event; a failed write immediately cancels/drops the
/// session. Non-streaming generation has a bounded budget and checks deadline
/// between tokens; no background job survives the connection.
pub fn serve_connection(
    engine: &Engine<'_>,
    c: &HttpConfig,
    mut socket: TcpStream,
) -> io::Result<()> {
    c.validate()?;
    if !socket.peer_addr()?.ip().is_loopback() || !socket.local_addr()?.ip().is_loopback() {
        return Err(invalid("non-loopback peer"));
    }
    let deadline = Instant::now() + c.request_timeout;
    let req = match read_request(&socket, c, deadline).and_then(|r| prepare(engine, c, r)) {
        Ok(p) => p,
        Err(e) => {
            return respond(
                &mut socket,
                e.status,
                json!({"error":{"message":e.message}}),
                deadline,
            )
        }
    };
    let mut session = match engine.start_tokens(
        &req.ids,
        Budget {
            max_new_tokens: req.max,
            max_new_bytes: c.max_new_bytes,
        },
    ) {
        Ok(s) => s,
        Err(_) => {
            return respond(
                &mut socket,
                400,
                json!({"error":{"message":"prompt or generation budget rejected"}}),
                deadline,
            )
        }
    };
    let id = format!(
        "aixr-{}",
        REQUEST_ID.fetch_add(1, std::sync::atomic::Ordering::Relaxed)
    );
    let object = if req.chat {
        "chat.completion"
    } else {
        "text_completion"
    };
    let chunk_object = if req.chat {
        "chat.completion.chunk"
    } else {
        "text_completion"
    };
    if req.stream {
        write_bytes(&mut socket,b"HTTP/1.1 200 OK\r\nContent-Type: text/event-stream\r\nConnection: close\r\nCache-Control: no-store\r\nX-Content-Type-Options: nosniff\r\n\r\n",deadline)?;
        let chunk = |choice: Value| json!({"id":id,"object":chunk_object,"model":c.model,"choices":[choice]});
        if req.chat {
            event(
                &mut socket,
                &chunk(json!({"index":0,"delta":{"role":"assistant"},"finish_reason":null})),
                deadline,
            )?;
        }
        let mut pending = Vec::new();
        let mut sent = 0;
        while session.status() == Status::Running {
            remaining(deadline)?;
            if session.step().is_err() {
                session.cancel();
                event(
                    &mut socket,
                    &json!({"error":{"message":"generation failed"}}),
                    deadline,
                )?;
                return Ok(());
            }
            pending.extend_from_slice(&session.generated_bytes()[sent..]);
            sent = session.generated_bytes().len();
            let txt = utf8_delta(&mut pending, false);
            if !txt.is_empty() {
                let choice = if req.chat {
                    json!({"index":0,"delta":{"content":txt},"finish_reason":null})
                } else {
                    json!({"index":0,"text":txt,"finish_reason":null})
                };
                if let Err(e) = event(&mut socket, &chunk(choice), deadline) {
                    session.cancel();
                    return Err(e);
                }
            }
        }
        let txt = utf8_delta(&mut pending, true);
        let choice = if req.chat {
            json!({"index":0,"delta":{"content":txt},"finish_reason":finish(session.status())})
        } else {
            json!({"index":0,"text":txt,"finish_reason":finish(session.status())})
        };
        event(&mut socket, &chunk(choice), deadline)?;
        write_bytes(&mut socket, b"data: [DONE]\n\n", deadline)
    } else {
        while session.status() == Status::Running {
            remaining(deadline)?;
            if session.step().is_err() {
                return respond(
                    &mut socket,
                    500,
                    json!({"error":{"message":"generation failed"}}),
                    deadline,
                );
            }
        }
        let txt = String::from_utf8_lossy(session.generated_bytes());
        let choice = if req.chat {
            json!({"index":0,"message":{"role":"assistant","content":txt},"finish_reason":finish(session.status())})
        } else {
            json!({"index":0,"text":txt,"finish_reason":finish(session.status())})
        };
        respond(
            &mut socket,
            200,
            json!({"id":id,"object":object,"model":c.model,"choices":[choice],"usage":{"prompt_tokens":session.prompt().len(),"completion_tokens":session.generated().len(),"total_tokens":session.prompt().len()+session.generated().len()}}),
            deadline,
        )
    }
}
static REQUEST_ID: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(1);

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn utf8_stream_preserves_fragmented_scalars_and_lossy_policy() {
        let mut p = vec![];
        let bytes = "Ağ😀☃Z".as_bytes();
        let mut out = String::new();
        for b in bytes {
            p.push(*b);
            out.push_str(&utf8_delta(&mut p, false));
        }
        out.push_str(&utf8_delta(&mut p, true));
        assert_eq!(out, "Ağ😀☃Z");
        for bytes in [
            vec![0xff, 0xe2, 0x82],
            vec![0xf0, 0x9f, 0xff, b'x'],
            vec![0xe2, 0x82, 0xac, 0x80],
        ] {
            let mut p = Vec::new();
            let mut out = String::new();
            for b in &bytes {
                p.push(*b);
                out.push_str(&utf8_delta(&mut p, false));
            }
            out.push_str(&utf8_delta(&mut p, true));
            assert_eq!(out, String::from_utf8_lossy(&bytes));
        }
    }
}
