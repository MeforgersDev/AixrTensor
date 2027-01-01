use aixr_memory::kv::*;
use std::{
    collections::BTreeMap,
    fs,
    io::{BufRead, BufReader, Read, Write},
    net::{SocketAddr, TcpListener, TcpStream},
    path::PathBuf,
    sync::{
        atomic::{AtomicBool, AtomicU64, Ordering},
        Arc, Barrier, Mutex,
    },
    thread::{self, JoinHandle},
    time::Duration,
};
static NEXT: AtomicU64 = AtomicU64::new(0);
struct Temp(PathBuf);
impl Temp {
    fn new() -> Self {
        let p = std::env::temp_dir().join(format!(
            "aixr-kv-{}-{}",
            std::process::id(),
            NEXT.fetch_add(1, Ordering::Relaxed)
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
fn ctx() -> RequestContext {
    RequestContext::new(Duration::from_secs(20)).unwrap()
}
fn limits() -> KvLimits {
    KvLimits {
        max_object_bytes: 16384,
        max_read_bytes: 16384,
        max_keys: 512,
        max_generations_per_key: 1024,
        ..KvLimits::default()
    }
}

#[derive(Default)]
struct Record {
    generation: u64,
    bytes: Option<Vec<u8>>,
}
#[derive(Default)]
struct Stats {
    read_bytes: u64,
    write_bytes: u64,
    requests: u64,
    range_requests: u64,
}
type Shared = Arc<Mutex<(BTreeMap<String, Record>, Stats)>>;
struct Fixture {
    addr: SocketAddr,
    done: Arc<AtomicBool>,
    state: Shared,
    worker: Option<JoinHandle<()>>,
}
impl Fixture {
    fn new() -> Self {
        let listener = TcpListener::bind("127.0.0.1:0").unwrap();
        let addr = listener.local_addr().unwrap();
        listener.set_nonblocking(true).unwrap();
        let done = Arc::new(AtomicBool::new(false));
        let state = Shared::default();
        let (d, s) = (done.clone(), state.clone());
        let worker = thread::spawn(move || {
            while !d.load(Ordering::Acquire) {
                match listener.accept() {
                    Ok((stream, _)) => {
                        let _ = serve(stream, &s);
                    }
                    Err(e) if e.kind() == std::io::ErrorKind::WouldBlock => {
                        thread::sleep(Duration::from_millis(1))
                    }
                    Err(e) => panic!("{e}"),
                }
            }
        });
        Self {
            addr,
            done,
            state,
            worker: Some(worker),
        }
    }
    fn store(&self) -> HttpStore {
        HttpStore::new(self.addr, limits()).unwrap()
    }
    fn counts(&self) -> (u64, u64, u64, u64) {
        let s = &self.state.lock().unwrap().1;
        (s.read_bytes, s.write_bytes, s.requests, s.range_requests)
    }
}
impl Drop for Fixture {
    fn drop(&mut self) {
        self.done.store(true, Ordering::Release);
        self.worker.take().unwrap().join().unwrap();
    }
}
fn respond(
    stream: &mut TcpStream,
    status: u16,
    etag: Option<u64>,
    size: Option<usize>,
    range: Option<&str>,
    body: &[u8],
    head: bool,
) -> std::io::Result<()> {
    let length = if head && status == 200 {
        size.unwrap()
    } else {
        body.len()
    };
    write!(
        stream,
        "HTTP/1.1 {status} Test\r\nContent-Length: {length}\r\nConnection: close\r\n"
    )?;
    if let Some(g) = etag {
        write!(stream, "ETag: \"{g}\"\r\n")?;
    }
    if let Some(n) = size {
        write!(stream, "X-Object-Size: {n}\r\n")?;
    }
    if let Some(r) = range {
        write!(stream, "Content-Range: {r}\r\n")?;
    }
    write!(stream, "\r\n")?;
    if !head {
        stream.write_all(body)?;
    }
    Ok(())
}
fn serve(mut stream: TcpStream, shared: &Shared) -> std::io::Result<()> {
    // Accepted sockets can inherit the listener's nonblocking mode on
    // Windows. This fixture deliberately uses timeout-bounded blocking I/O.
    stream.set_nonblocking(false)?;
    stream.set_read_timeout(Some(Duration::from_secs(2)))?;
    stream.set_write_timeout(Some(Duration::from_secs(2)))?;
    let mut reader = BufReader::new(&mut stream);
    let mut line = String::new();
    reader.read_line(&mut line)?;
    let mut words = line.split_whitespace();
    let method = words.next().unwrap_or("").to_owned();
    let path = words.next().unwrap_or("").to_owned();
    let mut headers = BTreeMap::new();
    let mut header_len = line.len();
    loop {
        line.clear();
        reader.read_line(&mut line)?;
        header_len += line.len();
        if line == "\r\n" {
            break;
        }
        if line.is_empty() || header_len > 8192 {
            return Ok(());
        }
        if let Some((k, v)) = line.trim_end().split_once(':') {
            headers.insert(k.to_ascii_lowercase(), v.trim().to_owned());
        }
    }
    let len = headers
        .get("content-length")
        .and_then(|v| v.parse::<usize>().ok())
        .unwrap_or(0);
    if len > 16384 {
        return Ok(());
    }
    let mut body = vec![0; len];
    reader.read_exact(&mut body)?;
    drop(reader);
    let mut state = shared.lock().unwrap();
    let (objects, stats) = &mut *state;
    stats.requests += 1;
    stats.write_bytes += len as u64;
    if let Some(prefix) = path.strip_prefix("/v1/objects?prefix=") {
        let mut output = String::new();
        for (k, v) in objects.iter() {
            if let Some(bytes) = &v.bytes {
                if k.starts_with(prefix) {
                    output.push_str(&format!("{k}\t{}\t{}\n", v.generation, bytes.len()));
                }
            }
        }
        stats.read_bytes += output.len() as u64;
        return respond(&mut stream, 200, None, None, None, output.as_bytes(), false);
    }
    let Some(key) = path.strip_prefix("/v1/objects/") else {
        return respond(&mut stream, 404, None, None, None, &[], false);
    };
    let record = objects.entry(key.to_owned()).or_default();
    let actual = record.bytes.as_ref().map(|_| record.generation);
    if headers.get("if-none-match").is_some_and(|v| v == "*") && actual.is_some()
        || headers
            .get("if-match")
            .is_some_and(|v| Some(v.as_str()) != actual.map(|g| format!("\"{g}\"")).as_deref())
    {
        return respond(&mut stream, 412, actual, None, None, &[], method == "HEAD");
    }
    match method.as_str() {
        "PUT" => {
            record.generation += 1;
            let size = body.len();
            record.bytes = Some(body);
            respond(
                &mut stream,
                201,
                Some(record.generation),
                Some(size),
                None,
                &[],
                false,
            )
        }
        "DELETE" => {
            if actual.is_none() {
                return respond(&mut stream, 404, None, None, None, &[], false);
            }
            record.generation += 1;
            record.bytes = None;
            respond(
                &mut stream,
                204,
                Some(record.generation),
                None,
                None,
                &[],
                false,
            )
        }
        "HEAD" | "GET" => {
            let Some(data) = &record.bytes else {
                return respond(&mut stream, 404, None, None, None, &[], method == "HEAD");
            };
            if method == "HEAD" {
                return respond(&mut stream, 200, actual, Some(data.len()), None, &[], true);
            }
            if let Some(spec) = headers.get("range") {
                let range = spec
                    .strip_prefix("bytes=")
                    .and_then(|s| s.split_once('-'))
                    .and_then(|(s, e)| Some((s.parse::<usize>().ok()?, e.parse::<usize>().ok()?)));
                let Some((start, end)) = range else {
                    return respond(&mut stream, 416, None, None, None, &[], false);
                };
                if end < start || end >= data.len() {
                    return respond(&mut stream, 416, None, None, None, &[], false);
                }
                let output = &data[start..=end];
                stats.range_requests += 1;
                stats.read_bytes += output.len() as u64;
                return respond(
                    &mut stream,
                    206,
                    actual,
                    Some(data.len()),
                    Some(&format!("bytes {start}-{end}/{}", data.len())),
                    output,
                    false,
                );
            }
            stats.read_bytes += data.len() as u64;
            respond(
                &mut stream,
                200,
                actual,
                Some(data.len()),
                None,
                data,
                false,
            )
        }
        _ => respond(&mut stream, 405, None, None, None, &[], false),
    }
}

fn common(store: &dyn KvStore) {
    let c = ctx();
    let mut oracle: BTreeMap<String, (u64, Option<Vec<u8>>)> = BTreeMap::new();
    let mut rand = 0x8241u64;
    for i in 0..180 {
        rand = rand.wrapping_mul(6364136223846793005).wrapping_add(1);
        let key = format!("obj_{}", rand % 9);
        let (generation, current) = oracle.entry(key.clone()).or_default();
        let actual = current.as_ref().map(|_| Generation(*generation));
        match i % 6 {
            0..=2 => {
                let data = (0..(rand as usize % 151))
                    .map(|n| (rand.wrapping_add(n as u64 * 31) >> 8) as u8)
                    .collect::<Vec<_>>();
                let condition = match i % 3 {
                    0 => Condition::Any,
                    1 => Condition::Missing,
                    _ => Condition::Match(Generation((*generation).max(1))),
                };
                let valid = match condition {
                    Condition::Any => true,
                    Condition::Missing => actual.is_none(),
                    Condition::Match(g) => actual == Some(g),
                };
                match store.put(&key, &data, condition, &c) {
                    Ok(m) => {
                        assert!(valid);
                        *generation += 1;
                        assert_eq!(
                            m,
                            ObjectMeta {
                                generation: Generation(*generation),
                                size: data.len() as u64
                            }
                        );
                        *current = Some(data);
                    }
                    Err(KvError::Conflict { actual: a }) => {
                        assert!(!valid);
                        assert_eq!(a, actual);
                    }
                    Err(e) => panic!("{e:?}"),
                }
            }
            3 => {
                if let Some(data) = current {
                    let offset = rand as usize % (data.len() + 1);
                    let len = (data.len() - offset).min((rand >> 16) as usize % 31);
                    let got = store
                        .read(
                            &key,
                            ByteRange::Exact {
                                offset: offset as u64,
                                len,
                            },
                            Condition::Match(actual.unwrap()),
                            &c,
                        )
                        .unwrap();
                    assert_eq!(got.bytes, data[offset..offset + len]);
                    assert_eq!(got.meta.size, data.len() as u64);
                    assert!(matches!(
                        store.read(
                            &key,
                            ByteRange::Exact {
                                offset: data.len() as u64 + 1,
                                len: 1
                            },
                            Condition::Any,
                            &c
                        ),
                        Err(KvError::Range)
                    ));
                } else {
                    assert!(matches!(store.stat(&key, &c), Err(KvError::Missing)));
                }
            }
            4 => {
                if let Some(g) = actual {
                    assert_eq!(
                        store.delete(&key, Condition::Match(g), &c).unwrap(),
                        Generation(*generation + 1)
                    );
                    *generation += 1;
                    *current = None;
                } else {
                    assert!(matches!(
                        store.delete(&key, Condition::Any, &c),
                        Err(KvError::Missing)
                    ));
                }
            }
            _ => {
                if let Some(data) = current {
                    let got = store
                        .read(&key, ByteRange::All, Condition::Any, &c)
                        .unwrap();
                    assert_eq!(&got.bytes, data);
                    assert_eq!(got.meta.generation, actual.unwrap());
                } else {
                    assert!(matches!(
                        store.read(&key, ByteRange::All, Condition::Any, &c),
                        Err(KvError::Missing)
                    ));
                }
            }
        }
    }
    let expected = oracle
        .iter()
        .filter_map(|(key, (g, data))| {
            data.as_ref().map(|d| ListedObject {
                key: key.clone(),
                meta: ObjectMeta {
                    generation: Generation(*g),
                    size: d.len() as u64,
                },
            })
        })
        .collect::<Vec<_>>();
    assert_eq!(store.list("obj_", &c).unwrap(), expected);
    assert!(matches!(
        store.put("../escape", b"bad", Condition::Any, &c),
        Err(KvError::Invalid(_))
    ));
    assert!(matches!(
        store.put("big", &vec![0; 16385], Condition::Any, &c),
        Err(KvError::Limit(_))
    ));
    let a = store.put("aba", b"first", Condition::Missing, &c).unwrap();
    store
        .delete("aba", Condition::Match(a.generation), &c)
        .unwrap();
    let b = store.put("aba", b"second", Condition::Missing, &c).unwrap();
    assert_eq!(b.generation.0, a.generation.0 + 2);
    assert!(matches!(
        store.put("aba", b"bad", Condition::Match(a.generation), &c),
        Err(KvError::Conflict { .. })
    ));
}
#[test]
fn local_and_http_match_independent_generation_oracle() {
    let tmp = Temp::new();
    let local = LocalStore::open(&tmp.0, limits()).unwrap();
    common(&local);
    let reopened = LocalStore::open(&tmp.0, limits()).unwrap();
    assert_eq!(
        reopened
            .read("aba", ByteRange::All, Condition::Any, &ctx())
            .unwrap()
            .bytes,
        b"second"
    );
    let fixture = Fixture::new();
    let http = fixture.store();
    common(&http);
    let before = fixture.counts();
    let bytes = (0..8192).map(|i| (i % 251) as u8).collect::<Vec<_>>();
    let g = http
        .put("range", &bytes, Condition::Missing, &ctx())
        .unwrap();
    let r = http
        .read(
            "range",
            ByteRange::Exact {
                offset: 777,
                len: 33,
            },
            Condition::Match(g.generation),
            &ctx(),
        )
        .unwrap();
    assert_eq!(r.bytes, bytes[777..810]);
    let after = fixture.counts();
    assert_eq!(after.0 - before.0, 33);
    assert_eq!(after.1 - before.1, 8192);
    assert_eq!(after.3 - before.3, 1);
    println!(
        "360 oracle operations; HTTP range physical body 33 bytes of 8192; requests {}",
        after.2
    );
}
fn race(store_a: Arc<dyn KvStore>, store_b: Arc<dyn KvStore>) {
    let c = ctx();
    let m = store_a
        .put("race", b"base", Condition::Missing, &c)
        .unwrap();
    let barrier = Arc::new(Barrier::new(8));
    let workers = (0..8)
        .map(|i| {
            let store = if i % 2 == 0 {
                store_a.clone()
            } else {
                store_b.clone()
            };
            let barrier = barrier.clone();
            thread::spawn(move || {
                barrier.wait();
                let bytes = vec![i as u8; 33];
                (
                    i,
                    store.put("race", &bytes, Condition::Match(m.generation), &ctx()),
                )
            })
        })
        .collect::<Vec<_>>();
    let mut winner = None;
    for w in workers {
        let (i, r) = w.join().unwrap();
        match r {
            Ok(next) => {
                assert!(winner.replace(i).is_none());
                assert_eq!(next.generation.0, m.generation.0 + 1);
            }
            Err(KvError::Conflict { .. }) => {}
            Err(e) => panic!("{e:?}"),
        }
    }
    assert_eq!(
        store_a
            .read("race", ByteRange::All, Condition::Any, &c)
            .unwrap()
            .bytes,
        vec![winner.unwrap() as u8; 33]
    );
}
#[test]
fn cas_race_across_independently_opened_backends() {
    let tmp = Temp::new();
    race(
        Arc::new(LocalStore::open(&tmp.0, limits()).unwrap()),
        Arc::new(LocalStore::open(&tmp.0, limits()).unwrap()),
    );
    let fixture = Fixture::new();
    race(Arc::new(fixture.store()), Arc::new(fixture.store()));
}
fn array_oracle(store: Arc<dyn KvStore>) {
    let c = ctx();
    let a = KvArray::new(store.clone(), "array", 32).unwrap();
    let data = (0..1023).map(|i| (i % 199) as u8).collect::<Vec<_>>();
    let s0 = a.create(&data, 127, &c).unwrap();
    let mut oracle = data.clone();
    let mut snapshot = s0.clone();
    for i in 0..32 {
        let offset = i * 29;
        let patch = vec![i as u8; 23];
        snapshot = a.write(&snapshot, offset, &patch, &c).unwrap();
        oracle[offset..offset + patch.len()].copy_from_slice(&patch);
        let s = a.open(&c).unwrap();
        assert_eq!(s.manifest_generation, snapshot.manifest_generation);
        assert_eq!(
            a.read(
                &s,
                ByteRange::Exact {
                    offset: (i * 13) as u64,
                    len: 201
                },
                &c
            )
            .unwrap(),
            oracle[i * 13..i * 13 + 201]
        );
        assert_eq!(
            a.read(
                &s0,
                ByteRange::Exact {
                    offset: (i * 11) as u64,
                    len: 183
                },
                &c
            )
            .unwrap(),
            data[i * 11..i * 11 + 183]
        );
    }
    assert_eq!(a.read(&snapshot, ByteRange::All, &c).unwrap(), oracle);
    assert!(matches!(
        a.write(&s0, 0, b"stale", &c),
        Err(KvError::Conflict { .. })
    ));
    let foreign = KvArray::new(store, "array", 32).unwrap();
    assert!(matches!(
        foreign.read(&snapshot, ByteRange::All, &c),
        Err(KvError::Invalid(_))
    ));
    assert_eq!(
        foreign
            .read(&foreign.open(&c).unwrap(), ByteRange::All, &c)
            .unwrap(),
        oracle
    );
}
#[test]
fn identical_chunk_array_on_local_files_and_http() {
    let tmp = Temp::new();
    array_oracle(Arc::new(LocalStore::open(&tmp.0, limits()).unwrap()));
    let fixture = Fixture::new();
    array_oracle(Arc::new(fixture.store()));
    println!("64 snapshot writes; 128 independent partial range/snapshot comparisons");
}
#[test]
fn bounded_async_actual_io_and_cancellation() {
    let fixture = Fixture::new();
    let store: Arc<dyn KvStore> = Arc::new(fixture.store());
    let executor = AsyncStore::new(store, 2, 8).unwrap();
    let jobs = (0..8)
        .map(|i| {
            executor
                .submit(
                    Operation::Put {
                        key: format!("async_{i}"),
                        data: vec![i as u8; 64],
                        condition: Condition::Missing,
                    },
                    Duration::from_secs(5),
                )
                .unwrap()
        })
        .collect::<Vec<_>>();
    for job in jobs {
        assert!(matches!(
            job.wait().unwrap(),
            Output::Meta(ObjectMeta { size: 64, .. })
        ));
    }
    let jobs = (0..8)
        .map(|i| {
            executor
                .submit(
                    Operation::Read {
                        key: format!("async_{i}"),
                        range: ByteRange::Exact { offset: 3, len: 17 },
                        condition: Condition::Any,
                    },
                    Duration::from_secs(5),
                )
                .unwrap()
        })
        .collect::<Vec<_>>();
    for (i, job) in jobs.into_iter().enumerate() {
        match job.wait().unwrap() {
            Output::Read(r) => assert_eq!(r.bytes, vec![i as u8; 17]),
            _ => panic!(),
        }
    }
    // Slow real socket response: cancellation interrupts polling, not merely a scheduler flag.
    let listener = TcpListener::bind("127.0.0.1:0").unwrap();
    let addr = listener.local_addr().unwrap();
    let entered = Arc::new(Barrier::new(2));
    let gate = entered.clone();
    let worker = thread::spawn(move || {
        let (_stream, _) = listener.accept().unwrap();
        gate.wait();
        thread::sleep(Duration::from_millis(400));
    });
    let executor =
        AsyncStore::new(Arc::new(HttpStore::new(addr, limits()).unwrap()), 1, 1).unwrap();
    let job = executor
        .submit(
            Operation::Stat { key: "slow".into() },
            Duration::from_secs(2),
        )
        .unwrap();
    entered.wait();
    let queued = executor
        .submit(
            Operation::Stat {
                key: "queued".into(),
            },
            Duration::from_secs(2),
        )
        .unwrap();
    assert!(matches!(
        executor.submit(
            Operation::Stat {
                key: "overflow".into()
            },
            Duration::from_secs(2)
        ),
        Err(KvError::Busy)
    ));
    job.cancel();
    queued.cancel();
    assert!(matches!(job.wait(), Err(KvError::Cancelled)));
    assert!(matches!(queued.wait(), Err(KvError::Cancelled)));
    worker.join().unwrap();
}
#[test]
fn malformed_and_timeout_responses_are_errors() {
    let cases=[
        ("HTTP/1.1 206 Test\r\nContent-Length: 3\r\nContent-Length: 3\r\n\r\nabc",false),
        ("HTTP/1.1 206 Test\r\nContent-Length: 99999999\r\n\r\n",false),
        ("HTTP/1.1 206 Test\r\nContent-Length: 3\r\nETag: \"1\"\r\nX-Object-Size: 8\r\nContent-Range: bytes 3-5/8\r\n\r\nabc",false),
        ("HTTP/1.1 206 Test\r\nContent-Length: 3\r\nETag: \"1\"\r\nX-Object-Size: 8\r\nContent-Range: bytes 0-2/8\r\n\r\nab",false),
        ("HTTP/1.1 201 Test\r\nContent-Length: 0\r\nX-Object-Size: 1\r\n\r\n",true),
    ];
    for (response, mutation) in cases {
        let listener = TcpListener::bind("127.0.0.1:0").unwrap();
        let addr = listener.local_addr().unwrap();
        let w = thread::spawn(move || {
            let (mut stream, _) = listener.accept().unwrap();
            let mut reader = BufReader::new(&mut stream);
            let mut line = String::new();
            loop {
                line.clear();
                reader.read_line(&mut line).unwrap();
                if line == "\r\n" || line.is_empty() {
                    break;
                }
            }
            if mutation {
                let mut input = [0];
                reader.read_exact(&mut input).unwrap();
            }
            drop(reader);
            stream.write_all(response.as_bytes()).unwrap();
        });
        let store = HttpStore::new(addr, limits()).unwrap();
        if mutation {
            assert!(matches!(
                store.put("x", b"x", Condition::Any, &ctx()),
                Err(KvError::OutcomeUnknown)
            ));
        } else {
            assert!(store
                .read(
                    "x",
                    ByteRange::Exact { offset: 0, len: 3 },
                    Condition::Any,
                    &ctx()
                )
                .is_err());
        }
        w.join().unwrap();
    }
    assert!(matches!(
        HttpStore::new("192.0.2.1:80".parse().unwrap(), limits()),
        Err(KvError::Invalid(_))
    ));
}

#[test]
fn http_fixture_accepts_inherited_nonblocking_socket_and_waits_for_headers() {
    let listener = TcpListener::bind("127.0.0.1:0").unwrap();
    let addr = listener.local_addr().unwrap();
    let shared = Shared::default();
    let (accepted, ready) = std::sync::mpsc::sync_channel(1);
    let worker = thread::spawn(move || {
        let (stream, _) = listener.accept().unwrap();
        // Reproduce the inherited socket mode even on platforms where accept
        // normally returns a blocking stream.
        stream.set_nonblocking(true).unwrap();
        accepted.send(()).unwrap();
        serve(stream, &shared).unwrap();
    });
    let mut client = TcpStream::connect(addr).unwrap();
    client
        .set_read_timeout(Some(Duration::from_secs(2)))
        .unwrap();
    ready.recv_timeout(Duration::from_secs(2)).unwrap();
    // The accepted socket must wait for a header rather than fail WouldBlock.
    thread::sleep(Duration::from_millis(25));
    client
        .write_all(b"HEAD /v1/objects/missing HTTP/1.1\r\nHost: 127.0.0.1\r\nConnection: close\r\nContent-Length: 0\r\n\r\n")
        .unwrap();
    let mut reply = String::new();
    client.read_to_string(&mut reply).unwrap();
    assert!(reply.starts_with("HTTP/1.1 404"));
    worker.join().unwrap();
}

struct DelayedRead {
    inner: HttpStore,
    gate: Arc<AtomicBool>,
    entered: Arc<AtomicU64>,
}
impl KvStore for DelayedRead {
    fn limits(&self) -> KvLimits {
        self.inner.limits()
    }
    fn stat(&self, key: &str, ctx: &RequestContext) -> Result<ObjectMeta> {
        self.inner.stat(key, ctx)
    }
    fn read(
        &self,
        key: &str,
        range: ByteRange,
        condition: Condition,
        ctx: &RequestContext,
    ) -> Result<ObjectRead> {
        self.entered.fetch_add(1, Ordering::Release);
        while !self.gate.load(Ordering::Acquire) {
            ctx.check()?;
            thread::sleep(Duration::from_millis(1));
        }
        self.inner.read(key, range, condition, ctx)
    }
    fn put(
        &self,
        key: &str,
        data: &[u8],
        condition: Condition,
        ctx: &RequestContext,
    ) -> Result<ObjectMeta> {
        self.inner.put(key, data, condition, ctx)
    }
    fn delete(&self, key: &str, condition: Condition, ctx: &RequestContext) -> Result<Generation> {
        self.inner.delete(key, condition, ctx)
    }
    fn list(&self, prefix: &str, ctx: &RequestContext) -> Result<Vec<ListedObject>> {
        self.inner.list(prefix, ctx)
    }
}
#[test]
fn cache_coalesces_actual_http_reads_with_independent_cancellation_and_eviction() {
    let f = Fixture::new();
    let gate = Arc::new(AtomicBool::new(false));
    let entered = Arc::new(AtomicU64::new(0));
    let inner = f.store();
    let data = (0..500).map(|i| (i % 251) as u8).collect::<Vec<_>>();
    let first = inner
        .put("cache", &data, Condition::Missing, &ctx())
        .unwrap();
    let cache = CachedStore::new(
        Arc::new(DelayedRead {
            inner,
            gate: gate.clone(),
            entered: entered.clone(),
        }),
        CacheLimits {
            max_bytes: 90,
            max_entries: 3,
            max_inflight: 2,
            backend_timeout: Duration::from_secs(10),
        },
    )
    .unwrap();
    let range = ByteRange::Exact {
        offset: 13,
        len: 41,
    };
    let request = ctx();
    let cancellation = request.cancellation.clone();
    let a = cache.clone();
    let cancelled = thread::spawn(move || a.read("cache", range, Condition::Any, &request));
    let wait_until = std::time::Instant::now() + Duration::from_secs(5);
    while entered.load(Ordering::Acquire) == 0 {
        assert!(std::time::Instant::now() < wait_until);
        thread::sleep(Duration::from_millis(1));
    }
    let jobs = (0..7)
        .map(|_| {
            let a = cache.clone();
            thread::spawn(move || a.read("cache", range, Condition::Any, &ctx()))
        })
        .collect::<Vec<_>>();
    while cache.stats().unwrap().coalesced < 7 {
        assert!(std::time::Instant::now() < wait_until);
        thread::sleep(Duration::from_millis(1));
    }
    cancellation.cancel();
    assert!(matches!(cancelled.join().unwrap(), Err(KvError::Cancelled)));
    let before = f.counts();
    gate.store(true, Ordering::Release);
    for j in jobs {
        assert_eq!(j.join().unwrap().unwrap().bytes, data[13..54]);
    }
    let after = f.counts();
    assert_eq!(after.0 - before.0, 41);
    let stats = cache.stats().unwrap();
    assert_eq!(stats.backend_reads, 1);
    assert_eq!(stats.coalesced, 7);
    assert_eq!(stats.backend_read_bytes, 41);
    assert_eq!(
        cache
            .read("cache", range, Condition::Any, &ctx())
            .unwrap()
            .bytes,
        data[13..54]
    );
    assert_eq!(cache.stats().unwrap().hits, 1);
    // New generation through another handle must never read stale cached range.
    let other = f.store();
    let updated = vec![222; 500];
    let next = other
        .put(
            "cache",
            &updated,
            Condition::Match(first.generation),
            &ctx(),
        )
        .unwrap();
    assert!(
        matches!(cache.read("cache",range,Condition::Match(first.generation),&ctx()),Err(KvError::Conflict{actual:Some(g)})if g==next.generation)
    );
    assert_eq!(
        cache
            .read("cache", range, Condition::Any, &ctx())
            .unwrap()
            .bytes,
        vec![222; 41]
    );
    // 120 mixed freshness, range and pressure checks with independently built oracle.
    let mut oracle = updated;
    let mut generation = next.generation;
    for i in 0..120 {
        if i % 11 == 0 {
            oracle.iter_mut().take(i + 1).for_each(|b| *b = i as u8);
            generation = cache
                .put("cache", &oracle, Condition::Match(generation), &ctx())
                .unwrap()
                .generation;
        }
        let offset = (i * 43) % 440;
        let len = 1 + i % 43;
        let got = cache
            .read(
                "cache",
                ByteRange::Exact {
                    offset: offset as u64,
                    len,
                },
                Condition::Match(generation),
                &ctx(),
            )
            .unwrap();
        assert_eq!(got.bytes, oracle[offset..offset + len]);
        let stats = cache.stats().unwrap();
        assert!(stats.bytes <= 90 && stats.entries <= 3 && stats.inflight <= 2);
    }
    assert!(cache.stats().unwrap().evictions > 100);
    assert!(cache.evict_ready().unwrap() > 0);
    assert_eq!(cache.stats().unwrap().bytes, 0);
    println!("generation-aware cache: eight concurrent waiters, one cancelled, seven exact; actual range body 41 bytes (1 backend read); 120 pressure/freshness cases");
}
#[test]
fn actual_socket_timeout_and_uncertain_mutation() {
    for mutation in [false, true] {
        let listener = TcpListener::bind("127.0.0.1:0").unwrap();
        let addr = listener.local_addr().unwrap();
        let worker = thread::spawn(move || {
            let (mut stream, _) = listener.accept().unwrap();
            let mut read = BufReader::new(&mut stream);
            let mut line = String::new();
            loop {
                line.clear();
                read.read_line(&mut line).unwrap();
                if line == "\r\n" || line.is_empty() {
                    break;
                }
            }
            if mutation {
                let mut bytes = [0; 3];
                read.read_exact(&mut bytes).unwrap();
                assert_eq!(&bytes, b"abc");
            }
            thread::sleep(Duration::from_millis(250));
        });
        let s = HttpStore::new(addr, limits()).unwrap();
        let request = RequestContext::new(Duration::from_millis(80)).unwrap();
        if mutation {
            assert!(matches!(
                s.put("key", b"abc", Condition::Any, &request),
                Err(KvError::OutcomeUnknown)
            ));
        } else {
            assert!(matches!(s.stat("key", &request), Err(KvError::Timeout)));
        }
        worker.join().unwrap();
    }
}

#[test]
fn virtual_stack_routes_real_http_and_local_snapshots_without_dense_reads() {
    let f = Fixture::new();
    let tmp = Temp::new();
    let local = Arc::new(
        KvArray::new(
            Arc::new(LocalStore::open(&tmp.0, limits()).unwrap()),
            "local",
            32,
        )
        .unwrap(),
    );
    let remote = Arc::new(KvArray::new(Arc::new(f.store()), "remote", 32).unwrap());
    let left = (0..512).map(|i| (i % 191) as u8).collect::<Vec<_>>();
    let right = (0..512)
        .map(|i| ((i * 11 + 17) % 241) as u8)
        .collect::<Vec<_>>();
    let ls = local.create(&left, 64, &ctx()).unwrap();
    let rs = remote.create(&right, 64, &ctx()).unwrap();
    let layers = vec![
        Layer {
            source: remote.clone(),
            snapshot: rs.clone(),
            source_start: 64,
            destination_start: 100,
            len: 160,
        },
        Layer {
            source: local.clone(),
            snapshot: ls.clone(),
            source_start: 3,
            destination_start: 0,
            len: 190,
        },
        Layer {
            source: remote.clone(),
            snapshot: rs.clone(),
            source_start: 201,
            destination_start: 430,
            len: 41,
        },
    ];
    let stack = VirtualArray::new(
        512,
        255,
        layers,
        VirtualLimits {
            max_layers: 8,
            max_len: 4096,
            max_read_bytes: 1024,
        },
    )
    .unwrap();
    let mut oracle = vec![255; 512];
    oracle[100..260].copy_from_slice(&right[64..224]);
    oracle[..190].copy_from_slice(&left[3..193]);
    oracle[430..471].copy_from_slice(&right[201..242]);
    // Fully occluded remote selection must not transfer any remote payload.
    let before = f.counts();
    assert_eq!(
        stack.read_strided(110, 20, 1, &ctx()).unwrap(),
        oracle[110..130]
    );
    assert_eq!(before, f.counts());
    // Narrow remote selection touches exactly one physical 64-byte chunk.
    let before = f.counts();
    assert_eq!(
        stack.read_strided(195, 10, 1, &ctx()).unwrap(),
        oracle[195..205]
    );
    let after = f.counts();
    assert_eq!(after.0 - before.0, 64);
    // New source generation doesn't change retained snapshot.
    remote.write(&rs, 0, &vec![0; 512], &ctx()).unwrap();
    let mut rand = 0x91f2u64;
    for i in 0..120 {
        rand = rand.wrapping_mul(6364136223846793005).wrapping_add(1);
        let count = 1 + (rand as usize % 53);
        let step = (i % 9) as i64 - 4;
        let span = (count - 1) * step.unsigned_abs() as usize;
        let leftmost = (rand >> 17) as usize % (512 - span);
        let start = if step < 0 { leftmost + span } else { leftmost };
        let expected = (0..count)
            .map(|j| oracle[(start as i64 + j as i64 * step) as usize])
            .collect::<Vec<_>>();
        assert_eq!(
            stack.read_strided(start, count, step, &ctx()).unwrap(),
            expected
        );
    }
    assert!(matches!(
        stack.read_strided(0, 2, -1, &ctx()),
        Err(KvError::Range)
    ));
    assert!(matches!(
        stack.read_strided(0, usize::MAX, 0, &ctx()),
        Err(KvError::Limit(_))
    ));
    assert!(stack.write(0, b"x").is_err());
    let cancelled = ctx();
    cancelled.cancellation.cancel();
    assert!(matches!(
        stack.read_strided(0, 2, 1, &cancelled),
        Err(KvError::Cancelled)
    ));
    println!("120 independent strided virtual selections; occluded remote range zero I/O; 10 selected bytes fetched one 64-byte chunk vs 512 dense");
}

#[test]
fn zarr_sharded_partial_decode_actual_loopback_http_generation_ranges() {
    use aixr_memory::zarr3::{ArrayMetadata, Limits};
    use serde_json::json;
    let metadata = json!({"zarr_format":3,"node_type":"array","shape":[64,64],"data_type":"uint16","fill_value":7,
        "chunk_grid":{"name":"regular","configuration":{"chunk_shape":[64,64]}},
        "chunk_key_encoding":{"name":"default","configuration":{"separator":"/"}},
        "codecs":[{"name":"sharding_indexed","configuration":{"chunk_shape":[16,16],
            "codecs":[{"name":"bytes","configuration":{"endian":"little"}},{"name":"gzip","configuration":{"level":5}},{"name":"crc32c"}],
            "index_codecs":[{"name":"bytes","configuration":{"endian":"little"}},{"name":"crc32c"}],
            "index_location":"end"}}]});
    let m = ArrayMetadata::from_json(&serde_json::to_vec(&metadata).unwrap(), Limits::default())
        .unwrap();
    let codec = m.shard_codec().unwrap();
    let data = (0..codec.count())
        .map(|i| {
            (0..256)
                .map(|j| ((i * 971 + j * 13) % 65535) as u16)
                .collect::<Vec<_>>()
        })
        .collect::<Vec<_>>();
    let bytes = data
        .iter()
        .map(|v| v.iter().flat_map(|n| n.to_le_bytes()).collect::<Vec<_>>())
        .collect::<Vec<_>>();
    let chunks = bytes
        .iter()
        .enumerate()
        .map(|(i, v)| if i == 5 { None } else { Some(v.as_slice()) })
        .collect::<Vec<_>>();
    let encoded = codec.encode(&chunks).unwrap();
    let fixture = Fixture::new();
    let store = fixture.store();
    let g = store
        .put("shard", &encoded, Condition::Missing, &ctx())
        .unwrap()
        .generation;
    let before = fixture.counts();
    let selected = codec.read_inner_kv(&store, "shard", 13, &ctx()).unwrap();
    let after = fixture.counts();
    assert_eq!(selected.bytes, bytes[13]);
    assert_eq!(selected.generation, Some(g));
    assert_eq!(
        after.0 - before.0,
        (selected.index_bytes + selected.payload_bytes) as u64
    );
    assert_eq!(after.3 - before.3, 2);
    assert!(after.0 - before.0 < encoded.len() as u64 / 2);
    let before = fixture.counts();
    let absent = codec.read_inner_kv(&store, "shard", 5, &ctx()).unwrap();
    let after = fixture.counts();
    assert_eq!(absent.bytes, 7u16.to_le_bytes().repeat(256));
    assert!(!absent.present);
    assert_eq!(after.0 - before.0, codec.index_size() as u64);
    assert_eq!(after.3 - before.3, 1);
    println!("actual Zarr3 loopback shard {} bytes, present subchunk index {}+payload {} bytes; absent requires index only",encoded.len(),selected.index_bytes,selected.payload_bytes);
}

#[test]
fn atomic_bundle_cross_store_visibility_and_durable_recovery() {
    let remote = Fixture::new();
    let coordinator = Temp::new();
    let local = Temp::new();
    let cs: Arc<dyn KvStore> = Arc::new(LocalStore::open(&coordinator.0, limits()).unwrap());
    let ls: Arc<dyn KvStore> = Arc::new(LocalStore::open(&local.0, limits()).unwrap());
    let rs: Arc<dyn KvStore> = Arc::new(remote.store());
    let open = || {
        AtomicBundle::new(
            cs.clone(),
            vec![ls.clone(), rs.clone()],
            "bundle",
            BundleLimits::default(),
        )
        .unwrap()
    };
    let a = open();
    let writes = |x: u8| {
        vec![
            BundleWrite {
                slot: 0,
                bytes: vec![x; 31],
            },
            BundleWrite {
                slot: 1,
                bytes: vec![x; 17],
            },
        ]
    };
    let p = a.prepare(None, &writes(1), &ctx()).unwrap();
    assert!(matches!(a.snapshot(&ctx()), Err(KvError::Missing)));
    let old = a.publish(&p, &ctx()).unwrap();
    let read = |a: &AtomicBundle, s: &BundleSnapshot, v: u8| {
        assert_eq!(a.read_slot(s, 0, &ctx()).unwrap(), vec![v; 31]);
        assert_eq!(a.read_slot(s, 1, &ctx()).unwrap(), vec![v; 17]);
    };
    read(&a, &old, 1);
    let next = a.prepare(Some(&old), &writes(2), &ctx()).unwrap();
    let conflict = a.prepare(Some(&old), &writes(3), &ctx()).unwrap();
    assert!(matches!(
        a.reconcile(&next, &ctx()).unwrap(),
        BundleReconciliation::BaseStillCurrent
    ));
    read(&a, &a.snapshot(&ctx()).unwrap(), 1);
    let reopened = open();
    let recovered = reopened.recover_prepared(next.token(), &ctx()).unwrap();
    let new = reopened.publish(&recovered, &ctx()).unwrap();
    read(&reopened, &new, 2);
    read(&a, &old, 1);
    assert!(matches!(
        a.publish(&conflict, &ctx()),
        Err(KvError::Conflict { .. })
    ));
    assert!(matches!(
        a.reconcile(&conflict, &ctx()).unwrap(),
        BundleReconciliation::SupersededUnknown
    ));
    assert!(matches!(
        reopened.reconcile(&recovered, &ctx()).unwrap(),
        BundleReconciliation::Published(_)
    ));
    let noop = reopened.prepare(Some(&new), &writes(2), &ctx()).unwrap();
    assert!(matches!(
        reopened.reconcile(&noop, &ctx()).unwrap(),
        BundleReconciliation::BaseStillCurrent
    ));
    let published = reopened.publish(&noop, &ctx()).unwrap();
    assert_ne!(published.generation, new.generation);
    assert!(matches!(
        reopened.reconcile(&noop, &ctx()).unwrap(),
        BundleReconciliation::Published(_)
    ));
    assert!(matches!(
        reopened.reconcile(&recovered, &ctx()).unwrap(),
        BundleReconciliation::SupersededUnknown
    ));
    let mut current = published;
    for v in 4..20 {
        let p = reopened
            .prepare(Some(&current), &writes(v), &ctx())
            .unwrap();
        read(
            &reopened,
            &reopened.snapshot(&ctx()).unwrap(),
            if v == 4 { 2 } else { v - 1 },
        );
        let old = current;
        current = reopened.publish(&p, &ctx()).unwrap();
        read(&reopened, &current, v);
        read(&reopened, &old, if v == 4 { 2 } else { v - 1 });
    }
    let before = remote.counts();
    assert!(reopened
        .prepare(
            Some(&current),
            &[BundleWrite {
                slot: 1,
                bytes: vec![1; 16385]
            }],
            &ctx()
        )
        .is_err());
    assert_eq!(before, remote.counts());
    println!("Atomic coordinator CAS with independent local/HTTP participant stores, 16 successive generations, immutable old reads and durable prepared recovery.");
}
