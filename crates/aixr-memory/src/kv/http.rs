//! Strict minimal HTTP/1.1 object adapter. Only explicit numeric loopback
//! endpoint is admitted; no DNS, redirects, proxies, TLS or credentials.
//! Uses one connection per request, bounded header/body and deadline.
use super::*;
use std::{
    collections::BTreeMap,
    io::{Read, Write},
    net::{SocketAddr, TcpStream},
};

#[derive(Debug)]
pub struct HttpStore {
    endpoint: SocketAddr,
    limits: KvLimits,
}
struct Response {
    status: u16,
    headers: BTreeMap<String, String>,
    body: Vec<u8>,
}
impl HttpStore {
    pub fn new(endpoint: SocketAddr, limits: KvLimits) -> Result<Self> {
        if !endpoint.ip().is_loopback() || endpoint.port() == 0 {
            return Err(KvError::Invalid("loopback endpoint required"));
        }
        Ok(Self {
            endpoint,
            limits: limits.validate()?,
        })
    }
    fn call(
        &self,
        method: &str,
        path: &str,
        headers: &str,
        data: &[u8],
        max_body: usize,
        ctx: &RequestContext,
    ) -> Result<Response> {
        ctx.check()?;
        let mut stream = TcpStream::connect_timeout(&self.endpoint, ctx.remaining()?)?;
        stream.set_read_timeout(Some(Duration::from_millis(50).min(ctx.remaining()?)))?;
        stream.set_write_timeout(Some(Duration::from_millis(50).min(ctx.remaining()?)))?;
        let request=format!("{method} {path} HTTP/1.1\r\nHost: {}\r\nConnection: close\r\nContent-Length: {}\r\n{headers}\r\n",self.endpoint,data.len());
        if request.len() > self.limits.max_header_bytes {
            return Err(KvError::Limit("request headers"));
        }
        let mutation = matches!(method, "PUT" | "DELETE");
        // The TCP stream may be partially written even if write fails.
        // Mutating requests are not safe to automatically retry after send.
        let result = (|| {
            write_checked(&mut stream, request.as_bytes(), ctx)?;
            write_checked(&mut stream, data, ctx)?;
            let mut raw = Vec::new();
            let mut buf = [0u8; 4096];
            let split = loop {
                if let Some(p) = raw.windows(4).position(|w| w == b"\r\n\r\n") {
                    break p + 4;
                }
                if raw.len() >= self.limits.max_header_bytes {
                    return Err(KvError::Limit("response headers"));
                }
                let n = read_checked(&mut stream, &mut buf, ctx)?;
                if n == 0 {
                    return Err(KvError::Corrupt("truncated header"));
                }
                raw.extend_from_slice(&buf[..n]);
            };
            if split > self.limits.max_header_bytes {
                return Err(KvError::Limit("response headers"));
            }
            let head = std::str::from_utf8(&raw[..split - 4])
                .map_err(|_| KvError::Corrupt("response encoding"))?;
            let mut lines = head.split("\r\n");
            let statusline = lines.next().ok_or(KvError::Corrupt("status"))?;
            let mut words = statusline.splitn(3, ' ');
            if words.next() != Some("HTTP/1.1") {
                return Err(KvError::Corrupt("protocol"));
            }
            let status = words
                .next()
                .ok_or(KvError::Corrupt("status"))?
                .parse::<u16>()
                .map_err(|_| KvError::Corrupt("status"))?;
            let mut response_headers = BTreeMap::new();
            for line in lines {
                let (k, v) = line.split_once(':').ok_or(KvError::Corrupt("header"))?;
                if k.is_empty()
                    || !k.bytes().all(|c| c.is_ascii_alphanumeric() || c == b'-')
                    || v.bytes().any(|c| c < 32 && c != b'\t' || c == 127)
                    || response_headers
                        .insert(k.to_ascii_lowercase(), v.trim().to_owned())
                        .is_some()
                {
                    return Err(KvError::Corrupt("invalid or duplicate header"));
                }
            }
            if response_headers.contains_key("transfer-encoding") {
                return Err(KvError::Corrupt("transfer encoding unsupported"));
            }
            let declared = parse_u64(&response_headers, "content-length")?;
            let body_len = if method == "HEAD" {
                0
            } else {
                usize::try_from(declared).map_err(|_| KvError::Limit("response body"))?
            };
            if body_len > max_body {
                return Err(KvError::Limit("response body"));
            }
            let mut body = raw.split_off(split);
            if body.len() > body_len {
                return Err(KvError::Corrupt("unexpected extra payload"));
            }
            while body.len() < body_len {
                let count = buf.len().min(body_len - body.len());
                let n = read_checked(&mut stream, &mut buf[..count], ctx)?;
                if n == 0 {
                    return Err(KvError::Corrupt("truncated body"));
                }
                body.extend_from_slice(&buf[..n]);
            }
            ctx.check()?;
            Ok(Response {
                status,
                headers: response_headers,
                body,
            })
        })();
        if mutation {
            result.map_err(|_| KvError::OutcomeUnknown)
        } else {
            result
        }
    }
}
fn parse_u64(headers: &BTreeMap<String, String>, key: &str) -> Result<u64> {
    let s = headers
        .get(key)
        .ok_or(KvError::Corrupt("missing numeric header"))?;
    if s.is_empty() || !s.bytes().all(|c| c.is_ascii_digit()) {
        return Err(KvError::Corrupt("numeric header"));
    }
    s.parse().map_err(|_| KvError::Corrupt("numeric header"))
}
fn generation(headers: &BTreeMap<String, String>) -> Result<Generation> {
    let etag = headers
        .get("etag")
        .ok_or(KvError::Corrupt("missing etag"))?;
    let s = etag
        .strip_prefix('"')
        .and_then(|s| s.strip_suffix('"'))
        .ok_or(KvError::Corrupt("etag"))?;
    if s.is_empty() || !s.bytes().all(|c| c.is_ascii_digit()) {
        return Err(KvError::Corrupt("etag"));
    }
    let n = s.parse::<u64>().map_err(|_| KvError::Corrupt("etag"))?;
    if n == 0 {
        return Err(KvError::Corrupt("etag zero"));
    }
    Ok(Generation(n))
}
fn condition_headers(condition: Condition) -> String {
    match condition {
        Condition::Any => String::new(),
        Condition::Missing => "If-None-Match: *\r\n".into(),
        Condition::Match(g) => format!("If-Match: \"{}\"\r\n", g.0),
    }
}
fn status_error(response: &Response) -> KvError {
    match response.status {
        404 => KvError::Missing,
        412 => KvError::Conflict {
            actual: generation(&response.headers).ok(),
        },
        416 => KvError::Range,
        413 => KvError::Limit("remote limit"),
        _ => KvError::Corrupt("unexpected HTTP response"),
    }
}
fn meta(response: &Response, limits: KvLimits) -> Result<ObjectMeta> {
    let m = ObjectMeta {
        generation: generation(&response.headers)?,
        size: parse_u64(&response.headers, "x-object-size")?,
    };
    if m.size > limits.max_object_bytes as u64 {
        return Err(KvError::Limit("object size"));
    }
    Ok(m)
}
fn read_checked(stream: &mut TcpStream, buf: &mut [u8], ctx: &RequestContext) -> Result<usize> {
    loop {
        ctx.check()?;
        stream.set_read_timeout(Some(Duration::from_millis(50).min(ctx.remaining()?)))?;
        match stream.read(buf) {
            Ok(n) => return Ok(n),
            Err(e)
                if matches!(
                    e.kind(),
                    io::ErrorKind::WouldBlock
                        | io::ErrorKind::TimedOut
                        | io::ErrorKind::Interrupted
                ) =>
            {
                continue
            }
            Err(e) => return Err(e.into()),
        }
    }
}
fn write_checked(stream: &mut TcpStream, mut data: &[u8], ctx: &RequestContext) -> Result<()> {
    while !data.is_empty() {
        ctx.check()?;
        stream.set_write_timeout(Some(Duration::from_millis(50).min(ctx.remaining()?)))?;
        match stream.write(&data[..data.len().min(65536)]) {
            Ok(0) => return Err(KvError::Corrupt("zero write")),
            Ok(n) => data = &data[n..],
            Err(e)
                if matches!(
                    e.kind(),
                    io::ErrorKind::WouldBlock
                        | io::ErrorKind::TimedOut
                        | io::ErrorKind::Interrupted
                ) =>
            {
                continue
            }
            Err(e) => return Err(e.into()),
        }
    }
    Ok(())
}
impl KvStore for HttpStore {
    fn limits(&self) -> KvLimits {
        self.limits
    }
    fn stat(&self, key: &str, ctx: &RequestContext) -> Result<ObjectMeta> {
        key_valid(key, false)?;
        let r = self.call("HEAD", &format!("/v1/objects/{key}"), "", &[], 0, ctx)?;
        if r.status != 200 {
            return Err(status_error(&r));
        }
        let m = meta(&r, self.limits)?;
        if parse_u64(&r.headers, "content-length")? != m.size {
            return Err(KvError::Corrupt("HEAD length"));
        }
        Ok(m)
    }
    fn read(
        &self,
        key: &str,
        range: ByteRange,
        condition: Condition,
        ctx: &RequestContext,
    ) -> Result<ObjectRead> {
        key_valid(key, false)?;
        let mut headers = condition_headers(condition);
        if let ByteRange::Exact { offset, len } = range {
            if len > self.limits.max_read_bytes {
                return Err(KvError::Limit("read size"));
            }
            if len == 0 {
                let m = self.stat(key, ctx)?;
                condition_check(condition, Some(m.generation))?;
                range_checked(range, m.size, self.limits.max_read_bytes)?;
                return Ok(ObjectRead {
                    meta: m,
                    bytes: vec![],
                });
            }
            let end = offset.checked_add(len as u64 - 1).ok_or(KvError::Range)?;
            headers.push_str(&format!("Range: bytes={offset}-{end}\r\n"));
        }
        let expected_status = if matches!(range, ByteRange::All) {
            200
        } else {
            206
        };
        let r = self.call(
            "GET",
            &format!("/v1/objects/{key}"),
            &headers,
            &[],
            self.limits.max_read_bytes,
            ctx,
        )?;
        if r.status != expected_status {
            return Err(status_error(&r));
        }
        let m = meta(&r, self.limits)?;
        condition_check(condition, Some(m.generation))?;
        let (offset, len) = range_checked(range, m.size, self.limits.max_read_bytes)?;
        if r.body.len() != len {
            return Err(KvError::Corrupt("range length"));
        }
        if expected_status == 206 {
            let expected = format!("bytes {}-{}/{}", offset, offset + len as u64 - 1, m.size);
            if r.headers.get("content-range") != Some(&expected) {
                return Err(KvError::Corrupt("content range"));
            }
        }
        Ok(ObjectRead {
            meta: m,
            bytes: r.body,
        })
    }
    fn put(
        &self,
        key: &str,
        data: &[u8],
        condition: Condition,
        ctx: &RequestContext,
    ) -> Result<ObjectMeta> {
        key_valid(key, false)?;
        if data.len() > self.limits.max_object_bytes {
            return Err(KvError::Limit("object size"));
        }
        let r = self.call(
            "PUT",
            &format!("/v1/objects/{key}"),
            &condition_headers(condition),
            data,
            0,
            ctx,
        )?;
        if r.status != 201 && r.status != 200 {
            return Err(status_error(&r));
        }
        let m = meta(&r, self.limits).map_err(|_| KvError::OutcomeUnknown)?;
        if m.size != data.len() as u64 {
            return Err(KvError::OutcomeUnknown);
        }
        Ok(m)
    }
    fn delete(&self, key: &str, condition: Condition, ctx: &RequestContext) -> Result<Generation> {
        key_valid(key, false)?;
        let r = self.call(
            "DELETE",
            &format!("/v1/objects/{key}"),
            &condition_headers(condition),
            &[],
            0,
            ctx,
        )?;
        if r.status != 204 {
            return Err(status_error(&r));
        }
        generation(&r.headers).map_err(|_| KvError::OutcomeUnknown)
    }
    fn list(&self, prefix: &str, ctx: &RequestContext) -> Result<Vec<ListedObject>> {
        key_valid(prefix, true)?;
        let r = self.call(
            "GET",
            &format!("/v1/objects?prefix={prefix}"),
            "",
            &[],
            self.limits.max_list_bytes,
            ctx,
        )?;
        if r.status != 200 {
            return Err(status_error(&r));
        }
        let s = std::str::from_utf8(&r.body).map_err(|_| KvError::Corrupt("list encoding"))?;
        let mut out = Vec::new();
        for line in s.lines() {
            ctx.check()?;
            if out.len() >= self.limits.max_keys {
                return Err(KvError::Limit("key count"));
            }
            let mut parts = line.split('\t');
            let key = parts.next().unwrap_or("");
            key_valid(key, false)?;
            let g = parts
                .next()
                .and_then(|x| x.parse::<u64>().ok())
                .ok_or(KvError::Corrupt("list generation"))?;
            let size = parts
                .next()
                .and_then(|x| x.parse::<u64>().ok())
                .ok_or(KvError::Corrupt("list size"))?;
            if g == 0
                || size > self.limits.max_object_bytes as u64
                || parts.next().is_some()
                || !key.starts_with(prefix)
                || out
                    .last()
                    .is_some_and(|p: &ListedObject| p.key.as_str() >= key)
            {
                return Err(KvError::Corrupt("list record"));
            }
            out.push(ListedObject {
                key: key.to_owned(),
                meta: ObjectMeta {
                    generation: Generation(g),
                    size,
                },
            });
        }
        Ok(out)
    }
}
