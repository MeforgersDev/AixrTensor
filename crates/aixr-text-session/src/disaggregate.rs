//! One-shot authenticated loopback KV lease handoff. No prompt replay on decode.
use crate::{Engine, Session, Status};
use sha2::{Digest, Sha256};
use std::{
    io::{self, Read, Write},
    net::TcpStream,
    time::{Duration, Instant},
};

const DOMAIN: &[u8] = b"AIXR-KV-LEASE-1";
const CREDIT: u8 = 1;
const SNAPSHOT: u8 = 2;
const PREPARED: u8 = 3;
const COMMIT: u8 = 4;
const HEADER: usize = 9;

/// Each request needs a fresh, externally provisioned lease ID and a secret
/// shared only by the trusted workers. Never reuse a lease ID with a secret.
#[derive(Clone)]
pub struct LeaseConfig {
    pub secret: [u8; 32],
    pub lease: [u8; 32],
    pub max_snapshot_bytes: usize,
    pub timeout: Duration,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Transfer {
    pub snapshot_bytes: usize,
    pub digest: [u8; 32],
    pub prompt_tokens: usize,
    pub committed_tokens: usize,
}

fn invalid(why: &'static str) -> io::Error {
    io::Error::new(io::ErrorKind::InvalidData, why)
}
fn model_error(e: crate::Error) -> io::Error {
    io::Error::new(io::ErrorKind::InvalidData, e)
}

/// RFC 2104 HMAC-SHA256, specialized to a 32-byte secret. Authenticate role,
/// lease, message length, and payload; a checksum alone is not authentication.
fn tag(config: &LeaseConfig, header: &[u8; HEADER], payload: &[u8]) -> [u8; 32] {
    let mut ipad = [0x36; 64];
    let mut opad = [0x5c; 64];
    for (index, byte) in config.secret.iter().enumerate() {
        ipad[index] ^= byte;
        opad[index] ^= byte;
    }
    let mut inner = Sha256::new();
    inner.update(ipad);
    inner.update(DOMAIN);
    inner.update(config.lease);
    inner.update(header);
    inner.update(payload);
    let mut outer = Sha256::new();
    outer.update(opad);
    outer.update(inner.finalize());
    outer.finalize().into()
}
fn equal(a: &[u8; 32], b: &[u8; 32]) -> bool {
    a.iter().zip(b).fold(0u8, |acc, (a, b)| acc | (a ^ b)) == 0
}
struct Channel<'a> {
    socket: TcpStream,
    config: &'a LeaseConfig,
    deadline: Instant,
}
impl<'a> Channel<'a> {
    fn new(socket: TcpStream, config: &'a LeaseConfig) -> io::Result<Self> {
        if !socket.peer_addr()?.ip().is_loopback()
            || !socket.local_addr()?.ip().is_loopback()
            || config.timeout.is_zero()
            || config.timeout > Duration::from_secs(3600)
            || config.max_snapshot_bytes == 0
            || config.secret == [0; 32]
            || config.lease == [0; 32]
        {
            return Err(invalid("invalid loopback lease settings"));
        }
        socket.set_nonblocking(false)?;
        let deadline = Instant::now()
            .checked_add(config.timeout)
            .ok_or_else(|| invalid("deadline"))?;
        Ok(Self {
            socket,
            config,
            deadline,
        })
    }
    fn remaining(&self) -> io::Result<Duration> {
        self.deadline
            .checked_duration_since(Instant::now())
            .filter(|t| !t.is_zero())
            .ok_or_else(|| io::Error::new(io::ErrorKind::TimedOut, "KV lease deadline"))
    }
    fn write_all(&mut self, mut data: &[u8]) -> io::Result<()> {
        while !data.is_empty() {
            self.socket.set_write_timeout(Some(self.remaining()?))?;
            match self.socket.write(data) {
                Ok(0) => return Err(io::ErrorKind::WriteZero.into()),
                Ok(n) => data = &data[n..],
                Err(e) if e.kind() == io::ErrorKind::Interrupted => continue,
                Err(e) => return Err(e),
            }
        }
        Ok(())
    }
    fn read_exact(&mut self, mut data: &mut [u8]) -> io::Result<()> {
        while !data.is_empty() {
            self.socket.set_read_timeout(Some(self.remaining()?))?;
            match self.socket.read(data) {
                Ok(0) => return Err(io::ErrorKind::UnexpectedEof.into()),
                Ok(n) => data = &mut data[n..],
                Err(e) if e.kind() == io::ErrorKind::Interrupted => continue,
                Err(e) => return Err(e),
            }
        }
        Ok(())
    }
    fn send(&mut self, kind: u8, payload: &[u8]) -> io::Result<()> {
        let mut header = [0; HEADER];
        header[0] = kind;
        header[1..].copy_from_slice(
            &u64::try_from(payload.len())
                .map_err(|_| invalid("frame size"))?
                .to_le_bytes(),
        );
        let mac = tag(self.config, &header, payload);
        self.write_all(&header)?;
        self.write_all(payload)?;
        self.write_all(&mac)
    }
    fn recv(&mut self, kind: u8, min: usize, max: usize) -> io::Result<Vec<u8>> {
        let mut header = [0; HEADER];
        self.read_exact(&mut header)?;
        let len = usize::try_from(u64::from_le_bytes(header[1..].try_into().unwrap()))
            .map_err(|_| invalid("frame length"))?;
        if header[0] != kind || len < min || len > max {
            return Err(invalid("invalid lease frame"));
        }
        let mut data = Vec::new();
        data.try_reserve_exact(len)
            .map_err(|_| invalid("lease allocation"))?;
        data.resize(len, 0);
        self.read_exact(&mut data)?;
        let mut mac = [0; 32];
        self.read_exact(&mut mac)?;
        if !equal(&tag(self.config, &header, &data), &mac) {
            return Err(invalid("lease authentication"));
        }
        Ok(data)
    }
}
fn stats(session: &Session<'_, '_>, bytes: &[u8]) -> Transfer {
    Transfer {
        snapshot_bytes: bytes.len(),
        digest: Sha256::digest(bytes).into(),
        prompt_tokens: session.prompt().len(),
        committed_tokens: session.generated().len(),
    }
}

/// Consume the only session owner. Receiver opens credit before allocation
/// and must verify native restore before acknowledging PREPARED. The sender
/// permanently drops its session before COMMIT, even on an ambiguous write.
/// There is deliberately no retry or fallback replay on any failure.
pub fn transfer_and_release(
    session: Session<'_, '_>,
    socket: TcpStream,
    config: &LeaseConfig,
) -> io::Result<Transfer> {
    if session.status() != Status::Running {
        return Err(invalid("lease requires a running session"));
    }
    let mut wire = Channel::new(socket, config)?;
    let credit = wire.recv(CREDIT, 40, 40)?;
    if credit[..32] != session.engine.fingerprint() {
        return Err(invalid("lease model mismatch"));
    }
    let capacity = usize::try_from(u64::from_le_bytes(credit[32..].try_into().unwrap()))
        .map_err(|_| invalid("credit overflow"))?;
    // The session's checkpoint admission cap also bounds allocation inside
    // checkpoint_native. Never transmit larger than the remote advertised cap.
    let bytes = session
        .checkpoint_native_with_cap(capacity.min(config.max_snapshot_bytes))
        .map_err(model_error)?;
    if bytes.len() > capacity.min(config.max_snapshot_bytes) {
        return Err(invalid("insufficient lease credit"));
    }
    let report = stats(&session, &bytes);
    wire.send(SNAPSHOT, &bytes)?;
    let prepared = wire.recv(PREPARED, 32, 32)?;
    if prepared != report.digest {
        return Err(invalid("lease prepare digest mismatch"));
    }
    drop(session);
    drop(bytes);
    wire.send(COMMIT, &report.digest)?;
    Ok(report)
}

/// Accept a leased session exactly once on the supplied connection. Until
/// COMMIT is authenticated, the restored shadow session remains inaccessible.
/// Disconnect, deadline, malformed message or cancellation drop that shadow.
pub fn accept_lease<'e, 'data>(
    engine: &'e Engine<'data>,
    socket: TcpStream,
    config: &LeaseConfig,
) -> io::Result<(Session<'e, 'data>, Transfer)> {
    let mut wire = Channel::new(socket, config)?;
    let max = config
        .max_snapshot_bytes
        .min(engine.limits.max_checkpoint_bytes);
    let mut credit = [0; 40];
    credit[..32].copy_from_slice(&engine.fingerprint());
    credit[32..].copy_from_slice(
        &u64::try_from(max)
            .map_err(|_| invalid("credit overflow"))?
            .to_le_bytes(),
    );
    wire.send(CREDIT, &credit)?;
    let bytes = wire.recv(SNAPSHOT, 1, max)?;
    // restore_native, not restore: actual KV and logits, zero prefix execution.
    let session = engine.restore_native(&bytes).map_err(model_error)?;
    if session.status() != Status::Running {
        return Err(invalid("received terminal lease"));
    }
    let report = stats(&session, &bytes);
    drop(bytes);
    wire.send(PREPARED, &report.digest)?;
    if wire.recv(COMMIT, 32, 32)? != report.digest {
        return Err(invalid("lease commit digest mismatch"));
    }
    Ok((session, report))
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::net::TcpListener;
    fn config() -> LeaseConfig {
        LeaseConfig {
            secret: [11; 32],
            lease: [3; 32],
            max_snapshot_bytes: 1024,
            timeout: Duration::from_secs(2),
        }
    }
    fn pair() -> (TcpStream, TcpStream) {
        let l = TcpListener::bind("127.0.0.1:0").unwrap();
        let a = TcpStream::connect(l.local_addr().unwrap()).unwrap();
        (a, l.accept().unwrap().0)
    }
    #[test]
    fn hmac_matches_independent_standard_library_vector() {
        // Node crypto.createHmac("sha256", Buffer.alloc(32,11)).
        let mut header = [0; HEADER];
        header[0] = COMMIT;
        header[1..].copy_from_slice(&32u64.to_le_bytes());
        let digest = tag(&config(), &header, &[7; 32]);
        let got = digest
            .iter()
            .map(|b| format!("{b:02x}"))
            .collect::<String>();
        assert_eq!(
            got,
            "cb425f201bc9543be8c74411ba9c94e25926c6852e21f2b993f5b46c3b956a4b"
        );
    }
    #[test]
    fn authenticated_frames_and_role_separation() {
        let (a, b) = pair();
        let cfg = config();
        let mut x = Channel::new(a, &cfg).unwrap();
        let mut y = Channel::new(b, &cfg).unwrap();
        x.send(PREPARED, &[7; 32]).unwrap();
        assert_eq!(y.recv(PREPARED, 32, 32).unwrap(), [7; 32]);
        x.send(COMMIT, &[7; 32]).unwrap();
        assert!(y.recv(PREPARED, 32, 32).is_err());
    }
    #[test]
    fn wrong_secret_lease_and_tamper_rejected() {
        for variant in 0..3 {
            let (a, b) = pair();
            let cfg = config();
            let mut other = config();
            if variant == 0 {
                other.secret[0] ^= 1;
            }
            if variant == 1 {
                other.lease[0] ^= 1;
            }
            let mut x = Channel::new(a, &cfg).unwrap();
            let mut y = Channel::new(b, &other).unwrap();
            if variant < 2 {
                x.send(COMMIT, &[7; 32]).unwrap();
            } else {
                let mut h = [0; HEADER];
                h[0] = COMMIT;
                h[1..].copy_from_slice(&32u64.to_le_bytes());
                x.write_all(&h).unwrap();
                x.write_all(&[8; 32]).unwrap();
                x.write_all(&tag(&cfg, &h, &[7; 32])).unwrap();
            }
            assert!(y.recv(COMMIT, 32, 32).is_err());
        }
    }
    #[test]
    fn excessive_credit_frame_and_disconnect_rejected() {
        let (mut a, b) = pair();
        let cfg = config();
        let mut y = Channel::new(b, &cfg).unwrap();
        let mut h = [0; HEADER];
        h[0] = SNAPSHOT;
        h[1..].copy_from_slice(&u64::MAX.to_le_bytes());
        a.write_all(&h).unwrap();
        assert!(y.recv(SNAPSHOT, 1, 1024).is_err());
        let (a, b) = pair();
        let mut y = Channel::new(b, &cfg).unwrap();
        drop(a);
        assert!(y.recv(COMMIT, 32, 32).is_err());
    }
}
