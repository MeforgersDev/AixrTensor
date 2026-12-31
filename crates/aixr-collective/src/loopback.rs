//! Bounded TCP loopback transport for actual independent CPU rank processes.
//! Only IPv4 loopback is admitted, with a caller-supplied session identity.
//! This is an exclusively local trusted-process protocol, not TLS or remote
//! authentication. The coordinator uses the native CPU collective kernels;
//! every rank exchanges actual binary F64 vectors through a TCP connection.
//! Rank mismatch, partial frame, timeout, disconnect or protocol error closes
//! the entire group. No physical GPU/inter-machine speed claim is made.
use super::*;
use std::{
    io::{self, Read, Write},
    net::{IpAddr, Ipv4Addr, Shutdown, SocketAddr, TcpListener, TcpStream},
    thread,
};

const HELLO: &[u8; 8] = b"AXTCP001";
const READY: &[u8; 8] = b"AXREADY1";
const REQUEST: &[u8; 8] = b"AXREQ001";
const RESPONSE: &[u8; 8] = b"AXRESP01";
const HEADER: usize = 32;
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct LoopbackConfig {
    pub limits: Limits,
    pub startup_timeout: Duration,
    pub generation_timeout: Duration,
    pub max_generations: u64,
}
impl Default for LoopbackConfig {
    fn default() -> Self {
        Self {
            limits: Limits::default(),
            startup_timeout: Duration::from_secs(30),
            generation_timeout: Duration::from_secs(30),
            max_generations: 100_000,
        }
    }
}
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct LoopbackStatistics {
    pub world_size: usize,
    pub generations: u64,
    /// Actual F64 payload bytes received/sent (not TCP wire headers).
    pub received_payload_bytes: u64,
    pub sent_payload_bytes: u64,
}
#[derive(Debug)]
pub struct LoopbackCoordinator {
    listener: TcpListener,
    world: usize,
    token: [u8; 16],
    config: LoopbackConfig,
}
#[derive(Debug)]
pub struct LoopbackRank {
    stream: TcpStream,
    rank: usize,
    world: usize,
    sequence: u64,
    limits: Limits,
    closed: bool,
}
fn socket_error(e: io::Error) -> Error {
    match e.kind() {
        io::ErrorKind::WouldBlock | io::ErrorKind::TimedOut => Error::Timeout,
        _ => Error::Transport(e.to_string()),
    }
}
fn deadline(timeout: Duration) -> Result<Instant> {
    Instant::now()
        .checked_add(timeout)
        .ok_or(Error::Invalid("loopback timeout range"))
}
fn remaining(deadline: Instant) -> Result<Duration> {
    let left = deadline.saturating_duration_since(Instant::now());
    if left.is_zero() {
        Err(Error::Timeout)
    } else {
        Ok(left)
    }
}
fn read_exact(stream: &mut TcpStream, mut buffer: &mut [u8], end: Instant) -> Result<()> {
    while !buffer.is_empty() {
        stream
            .set_read_timeout(Some(remaining(end)?))
            .map_err(socket_error)?;
        match stream.read(buffer) {
            Ok(0) => return Err(Error::Transport("loopback peer disconnected".into())),
            Ok(n) => {
                buffer = &mut buffer[n..];
            }
            Err(e) if e.kind() == io::ErrorKind::Interrupted => {}
            Err(e) => return Err(socket_error(e)),
        }
    }
    Ok(())
}
fn write_exact(stream: &mut TcpStream, mut buffer: &[u8], end: Instant) -> Result<()> {
    while !buffer.is_empty() {
        stream
            .set_write_timeout(Some(remaining(end)?))
            .map_err(socket_error)?;
        match stream.write(buffer) {
            Ok(0) => return Err(Error::Transport("loopback peer write closed".into())),
            Ok(n) => buffer = &buffer[n..],
            Err(e) if e.kind() == io::ErrorKind::Interrupted => {}
            Err(e) => return Err(socket_error(e)),
        }
    }
    Ok(())
}
fn frame(magic: &[u8; 8], sequence: u64, operation: u8, count: usize) -> Result<[u8; HEADER]> {
    let mut h = [0; HEADER];
    h[..8].copy_from_slice(magic);
    h[8..16].copy_from_slice(&sequence.to_le_bytes());
    h[16] = operation;
    h[24..].copy_from_slice(
        &u64::try_from(count)
            .map_err(|_| Error::Overflow)?
            .to_le_bytes(),
    );
    Ok(h)
}
fn parse(header: &[u8; HEADER], magic: &[u8; 8], sequence: u64) -> Result<(u8, usize)> {
    if &header[..8] != magic
        || u64::from_le_bytes(header[8..16].try_into().expect("sequence")) != sequence
        || header[17..24].iter().any(|v| *v != 0)
    {
        return Err(Error::Mismatch);
    }
    Ok((
        header[16],
        usize::try_from(u64::from_le_bytes(header[24..].try_into().expect("count")))
            .map_err(|_| Error::Overflow)?,
    ))
}
fn write_vector(stream: &mut TcpStream, values: &[f64], end: Instant) -> Result<()> {
    // Bound temporary network serialization scratch to 8 KiB.
    let mut buffer = [0u8; 8192];
    for chunk in values.chunks(buffer.len() / 8) {
        for (i, value) in chunk.iter().enumerate() {
            if !value.is_finite() {
                return Err(Error::NonFinite);
            }
            buffer[i * 8..i * 8 + 8].copy_from_slice(&value.to_le_bytes());
        }
        write_exact(stream, &buffer[..chunk.len() * 8], end)?;
    }
    Ok(())
}
fn read_vector(stream: &mut TcpStream, count: usize, end: Instant) -> Result<Vec<f64>> {
    let mut values = Vec::new();
    values
        .try_reserve_exact(count)
        .map_err(|_| Error::Limit("loopback frame allocation"))?;
    let mut buffer = [0u8; 8192];
    while values.len() < count {
        let n = (count - values.len()).min(buffer.len() / 8);
        read_exact(stream, &mut buffer[..n * 8], end)?;
        for bytes in buffer[..n * 8].as_chunks::<8>().0 {
            let v = f64::from_le_bytes(*bytes);
            if !v.is_finite() {
                return Err(Error::NonFinite);
            }
            values.push(v);
        }
    }
    Ok(values)
}
fn operation(tag: u8, world: usize) -> Result<Operation> {
    match tag {
        1 => Ok(Operation::AllReduce(Reduction::Sum)),
        2 => Ok(Operation::AllReduce(Reduction::Maximum)),
        3 => Ok(Operation::AllReduce(Reduction::Minimum)),
        4 => Ok(Operation::AllGather { axis: 0 }),
        5 => Ok(Operation::ReduceScatter {
            axis: 0,
            reduction: Reduction::Sum,
        }),
        6 => Ok(Operation::ReduceScatter {
            axis: 0,
            reduction: Reduction::Maximum,
        }),
        7 => Ok(Operation::ReduceScatter {
            axis: 0,
            reduction: Reduction::Minimum,
        }),
        8 => Ok(Operation::ReduceScatter {
            axis: 0,
            reduction: Reduction::Product,
        }),
        9 => Ok(Operation::AllReduce(Reduction::Product)),
        32..=159 if usize::from(tag - 32) < world => Ok(Operation::Broadcast {
            root: usize::from(tag - 32),
        }),
        _ => Err(Error::Invalid("loopback operation tag")),
    }
}
fn check_frame(count: usize, world: usize, tag: u8, limits: Limits) -> Result<()> {
    let one = mul(count, 8)?;
    if tag == 0 {
        return if count == 0 {
            Ok(())
        } else {
            Err(Error::Mismatch)
        };
    }
    let op = operation(tag, world)?;
    let incoming = if matches!(op, Operation::Broadcast { .. }) {
        one
    } else {
        mul(one, world)?
    };
    let outgoing = match op {
        Operation::AllGather { .. } => mul(incoming, world)?,
        Operation::ReduceScatter { .. } => {
            if !count.is_multiple_of(world) {
                return Err(Error::Invalid("loopback scatter axis size"));
            }
            one
        }
        Operation::Broadcast { .. } => mul(one, world)?,
        Operation::AllReduce(_) => incoming,
    };
    if incoming > limits.max_input_bytes
        || incoming > limits.max_retained_input_bytes
        || outgoing > limits.max_output_bytes
    {
        return Err(Error::Limit("loopback frame bytes"));
    }
    // Match the native CPU collective admission definition.
    let work = match op {
        Operation::AllGather { .. } => mul(mul(count, world)?, 3)?,
        Operation::Broadcast { .. } => mul(count, 3)?,
        Operation::ReduceScatter { .. } => mul(count, add(mul(world, 3)?, 2)?)?,
        Operation::AllReduce(_) => mul(count, add(mul(world, 3)?, 1)?)?,
    };
    if work > limits.max_work {
        return Err(Error::Limit("loopback frame work"));
    }
    Ok(())
}
fn add_bytes(a: u64, b: usize) -> Result<u64> {
    a.checked_add(u64::try_from(b).map_err(|_| Error::Overflow)?)
        .ok_or(Error::Overflow)
}
fn validate_world(world: usize, limits: Limits) -> Result<()> {
    if world == 0 || world > limits.max_world_size || world > 128 {
        return Err(Error::Limit("loopback world size"));
    }
    Ok(())
}
impl LoopbackCoordinator {
    /// Bind an ephemeral IPv4 loopback TCP port. No external interface can
    /// be selected by this API.
    pub fn bind(world: usize, token: [u8; 16], config: LoopbackConfig) -> Result<Self> {
        validate_world(world, config.limits)?;
        if config.max_generations == 0
            || config.startup_timeout.is_zero()
            || config.generation_timeout.is_zero()
        {
            return Err(Error::Invalid("loopback limits"));
        }
        let listener = TcpListener::bind((Ipv4Addr::LOCALHOST, 0)).map_err(socket_error)?;
        listener.set_nonblocking(true).map_err(socket_error)?;
        Ok(Self {
            listener,
            world,
            token,
            config,
        })
    }
    pub fn address(&self) -> Result<SocketAddr> {
        self.listener.local_addr().map_err(socket_error)
    }
    /// Run until all ranks issue a matching finish frame. An error drops
    /// every accepted stream, unblocking all peers with a transport failure.
    pub fn run(self) -> Result<LoopbackStatistics> {
        let end = deadline(self.config.startup_timeout)?;
        let mut connections = (0..self.world).map(|_| None).collect::<Vec<_>>();
        let mut count = 0;
        while count < self.world {
            remaining(end)?;
            match self.listener.accept() {
                Ok((mut stream, address)) => {
                    if address.ip() != IpAddr::V4(Ipv4Addr::LOCALHOST) {
                        return Err(Error::Invalid("non-loopback rank peer"));
                    }
                    stream.set_nonblocking(false).map_err(socket_error)?;
                    stream.set_nodelay(true).map_err(socket_error)?;
                    let mut hello = [0u8; 32];
                    read_exact(&mut stream, &mut hello, end)?;
                    if &hello[..8] != HELLO || hello[8..24] != self.token {
                        return Err(Error::Mismatch);
                    }
                    let rank = u32::from_le_bytes(hello[24..28].try_into().expect("rank")) as usize;
                    let world =
                        u32::from_le_bytes(hello[28..32].try_into().expect("world")) as usize;
                    if world != self.world || rank >= self.world || connections[rank].is_some() {
                        return Err(Error::Mismatch);
                    }
                    connections[rank] = Some(stream);
                    count += 1;
                }
                Err(e) if e.kind() == io::ErrorKind::WouldBlock => {
                    thread::sleep(remaining(end)?.min(Duration::from_millis(1)));
                }
                Err(e) if e.kind() == io::ErrorKind::Interrupted => {}
                Err(e) => return Err(socket_error(e)),
            }
        }
        let mut streams = connections
            .into_iter()
            .map(|s| s.expect("all ranks accepted"))
            .collect::<Vec<_>>();
        for stream in &mut streams {
            write_exact(stream, READY, end)?;
        }
        let mut stats = LoopbackStatistics {
            world_size: self.world,
            ..Default::default()
        };
        loop {
            let end = deadline(self.config.generation_timeout)?;
            let seq = stats.generations;
            let mut records = Vec::new();
            let mut expected = None;
            for (rank, stream) in streams.iter_mut().enumerate() {
                let mut header = [0u8; HEADER];
                read_exact(stream, &mut header, end)?;
                let (tag, count) = parse(&header, REQUEST, seq)?;
                if expected.is_some_and(|previous| previous != (tag, count)) {
                    return Err(Error::Mismatch);
                }
                expected = Some((tag, count));
                if tag == 0 {
                    if count != 0 {
                        return Err(Error::Mismatch);
                    }
                    continue;
                }
                if seq >= self.config.max_generations {
                    return Err(Error::Limit("loopback generation count"));
                }
                let op = operation(tag, self.world)?;
                check_frame(count, self.world, tag, self.config.limits)?;
                let input = if matches!(op,Operation::Broadcast{root} if root!=rank) {
                    None
                } else {
                    let values = read_vector(stream, count, end)?;
                    stats.received_payload_bytes =
                        add_bytes(stats.received_payload_bytes, mul(count, 8)?)?;
                    Some(Tensor::from_f64(values, &[count])?)
                };
                records.push(Some(Submission {
                    operation: op,
                    input,
                }));
            }
            let (tag, count) = expected.expect("positive world");
            if tag == 0 {
                let response = frame(RESPONSE, seq, 0, 0)?;
                for stream in &mut streams {
                    write_exact(stream, &response, end)?;
                }
                return Ok(stats);
            }
            let incoming = if matches!(operation(tag, self.world)?, Operation::Broadcast { .. }) {
                mul(count, 8)?
            } else {
                mul(mul(count, 8)?, self.world)?
            };
            let (outputs, _) = compute::execute(
                records,
                seq,
                self.world,
                self.config.limits,
                incoming,
                incoming,
            )?;
            remaining(end)?;
            for (stream, out) in streams.iter_mut().zip(outputs) {
                let n = out.numel();
                write_exact(stream, &frame(RESPONSE, seq, tag, n)?, end)?;
                write_vector(stream, out.as_f64_slice()?.ok_or(Error::Mismatch)?, end)?;
                stats.sent_payload_bytes = add_bytes(stats.sent_payload_bytes, mul(n, 8)?)?;
            }
            stats.generations = stats.generations.checked_add(1).ok_or(Error::Overflow)?;
        }
    }
}
impl LoopbackRank {
    pub fn connect(
        address: SocketAddr,
        rank: usize,
        world: usize,
        token: [u8; 16],
        limits: Limits,
        timeout: Duration,
    ) -> Result<Self> {
        validate_world(world, limits)?;
        if address.ip() != IpAddr::V4(Ipv4Addr::LOCALHOST) || rank >= world {
            return Err(Error::Invalid("invalid loopback rank address/identity"));
        }
        let end = deadline(timeout)?;
        let mut stream =
            TcpStream::connect_timeout(&address, remaining(end)?).map_err(socket_error)?;
        stream.set_nodelay(true).map_err(socket_error)?;
        let mut hello = [0u8; 32];
        hello[..8].copy_from_slice(HELLO);
        hello[8..24].copy_from_slice(&token);
        hello[24..28].copy_from_slice(&(rank as u32).to_le_bytes());
        hello[28..32].copy_from_slice(&(world as u32).to_le_bytes());
        write_exact(&mut stream, &hello, end)?;
        let mut ready = [0u8; 8];
        read_exact(&mut stream, &mut ready, end)?;
        if &ready != READY {
            return Err(Error::Mismatch);
        }
        Ok(Self {
            stream,
            rank,
            world,
            sequence: 0,
            limits,
            closed: false,
        })
    }
    pub fn id(&self) -> usize {
        self.rank
    }
    pub fn world_size(&self) -> usize {
        self.world
    }
    pub fn sequence(&self) -> u64 {
        self.sequence
    }
    pub fn cancel_group(&mut self) -> Result<()> {
        self.closed = true;
        // EOF invalidates the entire coordinator generation, including
        // peers waiting for a result.
        let _ = self.stream.shutdown(Shutdown::Both);
        Ok(())
    }
    fn exchange(&mut self, tag: u8, values: &[f64], timeout: Duration) -> Result<Vec<f64>> {
        self.exchange_count(tag, values.len(), values, timeout)
    }
    fn exchange_count(
        &mut self,
        tag: u8,
        count: usize,
        values: &[f64],
        timeout: Duration,
    ) -> Result<Vec<f64>> {
        if self.closed {
            return Err(Error::Cancelled);
        }
        let result = self.exchange_impl(tag, count, values, timeout);
        if result.is_err() {
            let _ = self.cancel_group();
        }
        result
    }
    fn exchange_impl(
        &mut self,
        tag: u8,
        count: usize,
        values: &[f64],
        timeout: Duration,
    ) -> Result<Vec<f64>> {
        let end = deadline(timeout)?;
        check_frame(count, self.world, tag, self.limits)?;
        let op = if tag == 0 {
            None
        } else {
            Some(operation(tag, self.world)?)
        };
        let sends = !matches!(op,Some(Operation::Broadcast{root}) if root!=self.rank);
        if (sends && values.len() != count) || (!sends && !values.is_empty()) {
            return Err(Error::Mismatch);
        }
        if values.iter().any(|x| !x.is_finite()) {
            return Err(Error::NonFinite);
        }
        let n = match op {
            Some(Operation::AllGather { .. }) => mul(count, self.world)?,
            Some(Operation::ReduceScatter { .. }) => count / self.world,
            _ => count,
        };
        let seq = self.sequence;
        let next = seq.checked_add(1).ok_or(Error::Overflow)?;
        write_exact(&mut self.stream, &frame(REQUEST, seq, tag, count)?, end)?;
        write_vector(&mut self.stream, values, end)?;
        let mut header = [0u8; HEADER];
        read_exact(&mut self.stream, &mut header, end)?;
        if parse(&header, RESPONSE, seq)? != (tag, n) {
            return Err(Error::Mismatch);
        }
        let values = read_vector(&mut self.stream, n, end)?;
        self.sequence = next;
        Ok(values)
    }
    pub fn all_gather(&mut self, values: &[f64], timeout: Duration) -> Result<Vec<f64>> {
        self.exchange(4, values, timeout)
    }
    pub fn all_reduce(
        &mut self,
        reduction: Reduction,
        values: &[f64],
        timeout: Duration,
    ) -> Result<Vec<f64>> {
        let tag = match reduction {
            Reduction::Sum => 1,
            Reduction::Maximum => 2,
            Reduction::Minimum => 3,
            Reduction::Product => 9,
        };
        self.exchange(tag, values, timeout)
    }
    /// Reduce a contiguous rank-1 vector and receive this rank's exact
    /// contiguous partition. The input length must divide world size.
    pub fn reduce_scatter(
        &mut self,
        reduction: Reduction,
        values: &[f64],
        timeout: Duration,
    ) -> Result<Vec<f64>> {
        let tag = match reduction {
            Reduction::Sum => 5,
            Reduction::Maximum => 6,
            Reduction::Minimum => 7,
            Reduction::Product => 8,
        };
        self.exchange(tag, values, timeout)
    }
    /// All ranks declare the same count; only the root supplies payload.
    pub fn broadcast(
        &mut self,
        root: usize,
        count: usize,
        values: Option<&[f64]>,
        timeout: Duration,
    ) -> Result<Vec<f64>> {
        if root >= self.world || values.is_some() != (root == self.rank) {
            let _ = self.cancel_group();
            return Err(Error::Mismatch);
        }
        self.exchange_count(
            32 + u8::try_from(root).map_err(|_| Error::Overflow)?,
            count,
            values.unwrap_or(&[]),
            timeout,
        )
    }
    pub fn finish(&mut self, timeout: Duration) -> Result<()> {
        self.exchange(0, &[], timeout)?;
        self.cancel_group()
    }
}
