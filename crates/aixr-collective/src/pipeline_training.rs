//! Native CPU process pipeline with explicitly bounded warmup/steady/drain.
//! Each stage stores only its own square affine weights. Adjacent stages
//! exchange activations and adjoints over separate real TCP connections.
use crate::{Error, LoopbackRank, Reduction, Result};
use std::{
    collections::VecDeque,
    io::{Read, Write},
    net::{Ipv4Addr, Shutdown, SocketAddrV4, TcpListener, TcpStream},
    time::{Duration, Instant},
};
fn io(e: std::io::Error) -> Error {
    Error::Transport(e.to_string())
}
fn mul(a: usize, b: usize) -> Result<usize> {
    a.checked_mul(b).ok_or(Error::Overflow)
}
fn valid(v: &[f64]) -> bool {
    v.iter().all(|x| x.is_finite())
}
#[derive(Clone, Copy, Debug)]
pub struct PipelineLimits {
    pub max_width: usize,
    pub max_microbatches: usize,
    pub max_microbatch_rows: usize,
    pub max_activation_elements: usize,
    pub max_work: usize,
}
impl Default for PipelineLimits {
    fn default() -> Self {
        Self {
            max_width: 2048,
            max_microbatches: 128,
            max_microbatch_rows: 128,
            max_activation_elements: 4_000_000,
            max_work: 128_000_000,
        }
    }
}
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum PipelineEvent {
    Forward(usize),
    Backward(usize),
}
#[derive(Clone, Debug, PartialEq)]
pub struct PipelineReport {
    pub events: Vec<PipelineEvent>,
    pub peak_activation_slots: usize,
    pub sent_payload_elements: usize,
    pub received_payload_elements: usize,
    pub loss: f64,
    pub applied_step: u64,
    pub local_input_gradients: Vec<Vec<f64>>,
    pub local_predictions: Vec<Vec<f64>>,
}
#[derive(Debug)]
pub struct PipelineStage {
    weights: Vec<f64>,
    width: usize,
    step: u64,
    limits: PipelineLimits,
}
/// Connections are formed through a trusted loopback rank group. No public
/// listener is opened. The group must be a fresh instance for each pipeline.
struct Links {
    prev: Option<TcpStream>,
    next: Option<TcpStream>,
}
impl Drop for Links {
    fn drop(&mut self) {
        for s in [&self.prev, &self.next].into_iter().flatten() {
            let _ = s.shutdown(Shutdown::Both);
        }
    }
}
impl Links {
    fn open(rank: &mut LoopbackRank, timeout: Duration) -> Result<Self> {
        let listener = TcpListener::bind((Ipv4Addr::LOCALHOST, 0)).map_err(io)?;
        listener.set_nonblocking(true).map_err(io)?;
        let ports = rank.all_gather(
            &[f64::from(listener.local_addr().map_err(io)?.port())],
            timeout,
        )?;
        if ports.len() != rank.world_size()
            || ports
                .iter()
                .any(|p| *p < 1. || *p > 65535. || p.fract() != 0.)
        {
            return Err(Error::Mismatch);
        }
        let next = if rank.id() + 1 < rank.world_size() {
            let addr = SocketAddrV4::new(Ipv4Addr::LOCALHOST, ports[rank.id() + 1] as u16);
            Some(TcpStream::connect_timeout(&addr.into(), timeout).map_err(io)?)
        } else {
            None
        };
        let prev = if rank.id() != 0 {
            let start = Instant::now();
            loop {
                match listener.accept() {
                    Ok((s, _)) => break Some(s),
                    Err(e) if e.kind() == std::io::ErrorKind::WouldBlock => {
                        if start.elapsed() >= timeout {
                            return Err(Error::Timeout);
                        }
                        std::thread::sleep(Duration::from_millis(1));
                    }
                    Err(e) if e.kind() == std::io::ErrorKind::Interrupted => continue,
                    Err(e) => return Err(io(e)),
                }
            }
        } else {
            None
        };
        for s in [&prev, &next].into_iter().flatten() {
            // Accepted sockets may inherit the nonblocking listener state
            // (notably Winsock). All framed reads/writes below expect blocking
            // semantics with explicit deadlines; set mode on both endpoints.
            s.set_nonblocking(false).map_err(io)?;
            s.set_read_timeout(Some(timeout)).map_err(io)?;
            s.set_write_timeout(Some(timeout)).map_err(io)?;
            s.set_nodelay(true).map_err(io)?;
        }
        Ok(Self { prev, next })
    }
}
// Header and scalar bytes are little-endian, exact sequence/size/type checks
// precede allocation. A failed transfer invalidates the complete stage step.
fn send(mut s: &TcpStream, kind: u8, id: usize, v: &[f64]) -> Result<()> {
    if !valid(v) {
        return Err(Error::NonFinite);
    }
    s.write_all(&[kind]).map_err(io)?;
    s.write_all(&(id as u64).to_le_bytes()).map_err(io)?;
    s.write_all(&(v.len() as u64).to_le_bytes()).map_err(io)?;
    let mut buf = Vec::with_capacity(v.len() * 8);
    for x in v {
        buf.extend_from_slice(&x.to_le_bytes());
    }
    s.write_all(&buf).map_err(io)?;
    Ok(())
}
fn recv(mut s: &TcpStream, kind: u8, id: usize, count: usize) -> Result<Vec<f64>> {
    let mut h = [0; 17];
    s.read_exact(&mut h).map_err(io)?;
    if h[0] != kind
        || u64::from_le_bytes(h[1..9].try_into().unwrap()) != id as u64
        || u64::from_le_bytes(h[9..17].try_into().unwrap()) != count as u64
    {
        return Err(Error::Mismatch);
    }
    let mut bytes = vec![0; mul(count, 8)?];
    s.read_exact(&mut bytes).map_err(io)?;
    let values: Vec<_> = bytes
        .as_chunks::<8>()
        .0
        .iter()
        .map(|b| f64::from_le_bytes(*b))
        .collect();
    if !valid(&values) {
        return Err(Error::NonFinite);
    }
    Ok(values)
}
fn exchange(
    s: &TcpStream,
    send_id: usize,
    v: &[f64],
    recv_id: usize,
    count: usize,
) -> Result<Vec<f64>> {
    std::thread::scope(|scope| {
        let task = scope.spawn(|| send(s, 1, send_id, v));
        let backward = recv(s, 2, recv_id, count);
        if backward.is_err() {
            let _ = s.shutdown(Shutdown::Both);
        }
        task.join().map_err(|_| Error::Poisoned)??;
        backward
    })
}
struct Activation {
    id: usize,
    input: Vec<f64>,
    output: Vec<f64>,
}
impl PipelineStage {
    pub fn new(width: usize, weights: Vec<f64>, limits: PipelineLimits) -> Result<Self> {
        if width == 0
            || width > limits.max_width
            || weights.len() != mul(width, width)?
            || !valid(&weights)
        {
            return Err(Error::Invalid("pipeline weights"));
        }
        Ok(Self {
            weights,
            width,
            step: 0,
            limits,
        })
    }
    pub fn weights(&self) -> &[f64] {
        &self.weights
    }
    pub fn step_count(&self) -> u64 {
        self.step
    }
    /// First stage supplies input microbatches; last supplies targets. Other
    /// ranks cannot supply either. Fixed width, ragged nonempty row counts.
    pub fn train_step(
        &mut self,
        rank: &mut LoopbackRank,
        rows: &[usize],
        inputs: Option<&[Vec<f64>]>,
        targets: Option<&[Vec<f64>]>,
        lr: f64,
        timeout: Duration,
    ) -> Result<PipelineReport> {
        let result = self.inner(rank, rows, inputs, targets, lr, timeout);
        if result.is_err() {
            let _ = rank.cancel_group();
        }
        result
    }
    fn inner(
        &mut self,
        rank: &mut LoopbackRank,
        rows: &[usize],
        inputs: Option<&[Vec<f64>]>,
        targets: Option<&[Vec<f64>]>,
        lr: f64,
        timeout: Duration,
    ) -> Result<PipelineReport> {
        let world = rank.world_size();
        let id = rank.id();
        let n = rows.len();
        let w = self.width;
        if !(2..=4).contains(&world)
            || n == 0
            || n > self.limits.max_microbatches
            || rows
                .iter()
                .any(|&x| x == 0 || x > self.limits.max_microbatch_rows)
            || !lr.is_finite()
            || lr <= 0.
            || inputs.is_some() != (id == 0)
            || targets.is_some() != (id + 1 == world)
            || timeout.is_zero()
        {
            return Err(Error::Invalid("pipeline metadata"));
        }
        let counts: Vec<_> = rows.iter().map(|&r| mul(r, w)).collect::<Result<_>>()?;
        let total = counts
            .iter()
            .try_fold(0usize, |a, &b| a.checked_add(b).ok_or(Error::Overflow))?;
        let warm = (world - id - 1).min(n);
        let live = warm.saturating_add(1).min(n);
        if mul(mul(live, *counts.iter().max().unwrap())?, 2)? > self.limits.max_activation_elements
            || mul(mul(total, w)?, 6)? > self.limits.max_work
        {
            return Err(Error::Limit("pipeline activation/work"));
        }
        for v in [inputs, targets].into_iter().flatten() {
            if v.len() != n
                || v.iter()
                    .zip(&counts)
                    .any(|(a, &b)| a.len() != b || !valid(a))
            {
                return Err(Error::Invalid("pipeline values"));
            }
        }
        let step = self.step.checked_add(1).ok_or(Error::Overflow)?;
        let mut meta = vec![
            w as f64,
            n as f64,
            f64::from(step as u32),
            f64::from((step >> 32) as u32),
            f64::from(lr.to_bits() as u32),
            f64::from((lr.to_bits() >> 32) as u32),
        ];
        meta.extend(rows.iter().map(|&n| n as f64));
        let all = rank.all_gather(&meta, timeout)?;
        if !all.chunks_exact(meta.len()).all(|v| v == meta) {
            return Err(Error::Mismatch);
        }
        let links = Links::open(rank, timeout)?;
        let mut active: VecDeque<Activation> = VecDeque::with_capacity(live);
        let mut gradient = vec![0.; self.weights.len()];
        let mut report = PipelineReport {
            events: vec![],
            peak_activation_slots: 0,
            sent_payload_elements: 0,
            received_payload_elements: 0,
            loss: 0.,
            applied_step: 0,
            local_input_gradients: vec![],
            local_predictions: vec![],
        };
        let forward = |mb: usize, report: &mut PipelineReport| -> Result<Activation> {
            let x = if let Some(prev) = &links.prev {
                report.received_payload_elements += counts[mb];
                recv(prev, 1, mb, counts[mb])?
            } else {
                inputs.unwrap()[mb].clone()
            };
            let mut y = vec![0.; x.len()];
            for (xr, yr) in x.chunks_exact(w).zip(y.chunks_exact_mut(w)) {
                for (o, dst) in yr.iter_mut().enumerate() {
                    *dst = xr
                        .iter()
                        .enumerate()
                        .map(|(k, &v)| v * self.weights[k * w + o])
                        .sum::<f64>()
                        .tanh();
                }
            }
            if !valid(&y) {
                return Err(Error::NonFinite);
            }
            report.events.push(PipelineEvent::Forward(mb));
            if id + 1 == world {
                report.local_predictions.push(y.clone());
            }
            Ok(Activation {
                id: mb,
                input: x,
                output: y,
            })
        };
        let mut backward =
            |a: Activation, dy: Vec<f64>, report: &mut PipelineReport| -> Result<()> {
                let mut dx = vec![0.; a.input.len()];
                for (r, ((xr, yr), dr)) in a
                    .input
                    .chunks_exact(w)
                    .zip(a.output.chunks_exact(w))
                    .zip(dy.chunks_exact(w))
                    .enumerate()
                {
                    for o in 0..w {
                        let dz = dr[o] * (1. - yr[o] * yr[o]);
                        for k in 0..w {
                            gradient[k * w + o] += xr[k] * dz;
                            dx[r * w + k] += self.weights[k * w + o] * dz;
                        }
                    }
                }
                if !valid(&dx) {
                    return Err(Error::NonFinite);
                }
                if let Some(prev) = &links.prev {
                    send(prev, 2, a.id, &dx)?;
                    report.sent_payload_elements += dx.len();
                } else {
                    report.local_input_gradients.push(dx);
                }
                report.events.push(PipelineEvent::Backward(a.id));
                Ok(())
            };
        // Warmup stores only the forward slots awaiting downstream adjoints.
        for mb in 0..warm {
            let a = forward(mb, &mut report)?;
            if let Some(next) = &links.next {
                send(next, 1, mb, &a.output)?;
                report.sent_payload_elements += a.output.len();
            }
            active.push_back(a);
            report.peak_activation_slots = report.peak_activation_slots.max(active.len());
        }
        // Steady state: send current forward and concurrently receive oldest
        // adjoint. Concurrent duplex transfer avoids large-payload deadlock.
        for mb in warm..n {
            let a = forward(mb, &mut report)?;
            active.push_back(a);
            report.peak_activation_slots = report.peak_activation_slots.max(active.len());
            let oldest = active.front().unwrap().id;
            let dy = if let Some(next) = &links.next {
                report.sent_payload_elements += counts[mb];
                report.received_payload_elements += counts[oldest];
                exchange(
                    next,
                    mb,
                    &active.back().unwrap().output,
                    oldest,
                    counts[oldest],
                )?
            } else {
                let y = &active.front().unwrap().output;
                let t = &targets.unwrap()[oldest];
                y.iter()
                    .zip(t)
                    .map(|(&y, &t)| {
                        let e = y - t;
                        report.loss += e * e / total as f64;
                        2. * e / total as f64
                    })
                    .collect()
            };
            backward(active.pop_front().unwrap(), dy, &mut report)?;
        }
        while let Some(a) = active.pop_front() {
            report.received_payload_elements += counts[a.id];
            let dy = recv(
                links.next.as_ref().ok_or(Error::Mismatch)?,
                2,
                a.id,
                counts[a.id],
            )?;
            backward(a, dy, &mut report)?;
        }
        drop(links);
        let candidate: Vec<_> = self
            .weights
            .iter()
            .zip(gradient)
            .map(|(&a, b)| a - lr * b)
            .collect();
        let ok = valid(&candidate) && report.loss.is_finite();
        if rank.all_reduce(Reduction::Minimum, &[if ok { 1. } else { 0. }], timeout)? != [1.] {
            return Err(Error::NonFinite);
        }
        report.loss = rank.all_reduce(Reduction::Sum, &[report.loss], timeout)?[0];
        self.weights = candidate;
        self.step = step;
        report.applied_step = step;
        Ok(report)
    }
}
