//! Saved-activation leases for native per-node reverse mode. Disk payloads
//! contain exact IEEE bits; metadata is trusted in-memory state. A private
//! newly-created session directory is removed on normal error/cancel/drop.
//! No paging of allocator scratch, GPU transfer claims or crash recovery.
use super::*;
use aixr_core::Layout;
use std::{
    fs::{self, File, OpenOptions},
    io::{Read, Write},
    path::{Path, PathBuf},
    sync::atomic::{AtomicU64, Ordering},
};
static SERIAL: AtomicU64 = AtomicU64::new(0);

#[derive(Debug, Clone)]
pub struct OffloadConfig {
    /// Caller-owned existing trusted directory. Each invocation creates a
    /// unique subdirectory; existing sessions are never overwritten.
    pub directory: PathBuf,
    pub max_ram_bytes: usize,
    pub max_disk_bytes: usize,
    pub max_transfer_bytes: usize,
    pub max_working_bytes: usize,
    pub max_saved_values: usize,
}
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct OffloadStatistics {
    pub ram_saved: usize,
    pub disk_saved: usize,
    pub ram_backing_bytes: usize,
    pub disk_payload_bytes: usize,
    pub written_bytes: usize,
    pub read_bytes: usize,
    pub unpack_count: usize,
    pub reverse_node_tapes: usize,
    pub peak_working_backing_bytes: usize,
}
#[derive(Debug)]
pub struct OffloadedGradients {
    pub outputs: TensorSet,
    pub gradients: GradientReport,
    pub statistics: OffloadStatistics,
}
struct Directory(PathBuf);
impl Directory {
    fn create(parent: &Path) -> Result<Self> {
        for _ in 0..32 {
            let serial = SERIAL.fetch_add(1, Ordering::Relaxed);
            let path = parent.join(format!("aixr-activation-{}-{serial}", std::process::id()));
            #[cfg(unix)]
            let created = {
                use std::os::unix::fs::DirBuilderExt;
                fs::DirBuilder::new().mode(0o700).create(&path)
            };
            #[cfg(not(unix))]
            let created = fs::create_dir(&path);
            match created {
                Ok(()) => return Ok(Self(path)),
                Err(e) if e.kind() == std::io::ErrorKind::AlreadyExists => continue,
                Err(e) => return Err(Error::Io(e)),
            }
        }
        Err(invalid("activation lease directory collision"))
    }
}
impl Drop for Directory {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.0);
    }
}
fn checksum(bytes: &[u8]) -> u64 {
    bytes.iter().fold(0xcbf29ce484222325, |h, b| {
        (h ^ u64::from(*b)).wrapping_mul(0x100000001b3)
    })
}
enum Saved {
    Ram(Tensor),
    Disk {
        path: PathBuf,
        dtype: DType,
        layout: Layout,
        storage_len: usize,
        bytes: usize,
        checksum: u64,
    },
}
struct Store<'a> {
    entries: BTreeMap<String, Saved>,
    dir: Directory,
    config: &'a OffloadConfig,
    cancel: &'a TrainingCancellation,
    stats: OffloadStatistics,
}
impl Store<'_> {
    fn check(&self) -> Result<()> {
        if self.cancel.is_cancelled() {
            return Err(Error::Cancelled);
        }
        Ok(())
    }
    fn transfer(&self, extra: usize) -> Result<()> {
        if add(add(self.stats.read_bytes, self.stats.written_bytes)?, extra)?
            > self.config.max_transfer_bytes
        {
            return Err(Error::Limit("activation transfer bytes"));
        }
        Ok(())
    }
    fn pack(&mut self, id: String, t: Tensor) -> Result<()> {
        self.check()?;
        if self.entries.contains_key(&id) {
            return Err(invalid("duplicate activation lease"));
        }
        if self.entries.len() >= self.config.max_saved_values {
            return Err(Error::Limit("activation lease count"));
        }
        let backing = t.storage_bytes();
        let saved = if add(self.stats.ram_backing_bytes, backing)? <= self.config.max_ram_bytes {
            self.stats.ram_saved += 1;
            self.stats.ram_backing_bytes += backing;
            Saved::Ram(t)
        } else {
            let bytes = t.logical_bytes()?;
            if add(self.stats.disk_payload_bytes, bytes)? > self.config.max_disk_bytes
                || backing > self.config.max_working_bytes
            {
                return Err(Error::Limit("activation disk/backing bytes"));
            }
            self.transfer(bytes)?;
            let mut payload = Vec::new();
            payload
                .try_reserve_exact(bytes)
                .map_err(|_| Error::Allocation)?;
            match t.dtype() {
                DType::F32 => {
                    for x in t.to_vec_f32()? {
                        payload.extend(x.to_bits().to_le_bytes());
                    }
                }
                DType::F64 => {
                    for x in t.to_vec_f64()? {
                        payload.extend(x.to_bits().to_le_bytes());
                    }
                }
            }
            let path = self.dir.0.join(format!("{}.bin", self.entries.len()));
            let mut f = OpenOptions::new()
                .write(true)
                .create_new(true)
                .open(&path)
                .map_err(Error::Io)?;
            for chunk in payload.chunks(64 * 1024) {
                self.check()?;
                f.write_all(chunk).map_err(Error::Io)?;
            }
            f.flush().map_err(Error::Io)?;
            self.stats.disk_saved += 1;
            self.stats.disk_payload_bytes += bytes;
            self.stats.written_bytes += bytes;
            Saved::Disk {
                path,
                dtype: t.dtype(),
                layout: t.layout().clone(),
                storage_len: t.storage_len(),
                bytes,
                checksum: checksum(&payload),
            }
        };
        self.entries.insert(id, saved);
        Ok(())
    }
    fn unpack(&mut self, id: &str) -> Result<Tensor> {
        self.check()?;
        let entry = self
            .entries
            .get(id)
            .ok_or_else(|| invalid("missing activation lease"))?;
        let value = match entry {
            Saved::Ram(t) => t.clone(),
            Saved::Disk {
                path,
                dtype,
                layout,
                storage_len,
                bytes,
                checksum: expected,
            } => {
                self.transfer(*bytes)?;
                let mut f = File::open(path).map_err(Error::Io)?;
                if f.metadata().map_err(Error::Io)?.len() != *bytes as u64 {
                    return Err(Error::Corrupt("activation length"));
                }
                let mut payload = Vec::new();
                payload
                    .try_reserve_exact(*bytes)
                    .map_err(|_| Error::Allocation)?;
                payload.resize(*bytes, 0);
                for chunk in payload.chunks_mut(64 * 1024) {
                    self.check()?;
                    f.read_exact(chunk).map_err(Error::Io)?;
                }
                let mut extra = [0u8; 1];
                if f.read(&mut extra).map_err(Error::Io)? != 0 || checksum(&payload) != *expected {
                    return Err(Error::Corrupt("activation payload"));
                }
                let t = match dtype {
                    DType::F32 => Tensor::from_f32(
                        payload
                            .as_chunks::<4>()
                            .0
                            .iter()
                            .map(|v| f32::from_le_bytes(*v))
                            .collect(),
                        layout.shape(),
                    )?,
                    DType::F64 => Tensor::from_f64(
                        payload
                            .as_chunks::<8>()
                            .0
                            .iter()
                            .map(|v| f64::from_le_bytes(*v))
                            .collect(),
                        layout.shape(),
                    )?,
                };
                self.stats.read_bytes += *bytes;
                Tensor::restore_saved_layout(&t, layout, *storage_len)?
            }
        };
        self.stats.unpack_count = add(self.stats.unpack_count, 1)?;
        Ok(value)
    }
    fn operands(&mut self, ids: &[String]) -> Result<Values> {
        let mut out = Values::new();
        let mut backing = 0;
        for id in ids {
            if out.contains_key(id) {
                continue;
            }
            let bytes = match self
                .entries
                .get(id)
                .ok_or_else(|| invalid("missing activation"))?
            {
                Saved::Ram(t) => t.storage_bytes(),
                Saved::Disk {
                    storage_len, dtype, ..
                } => storage_len
                    .checked_mul(dtype.size_bytes())
                    .ok_or(Error::Overflow)?,
            };
            backing = add(backing, bytes)?;
            if backing > self.config.max_working_bytes {
                return Err(Error::Limit("activation working backing"));
            }
            out.insert(id.clone(), self.unpack(id)?);
        }
        Ok(out)
    }
}
impl GraphGrad {
    /// Run a primal graph while saving each value in bounded RAM or disk
    /// leases, then perform genuine native reverse-mode node VJPs. Only
    /// the current operands are unpacked (no ancestor replay). Node-local
    /// primal operations are reconstructed for their VJP.
    pub fn backward_offloaded(
        &self,
        external: &TensorSet,
        seeds: &[OutputSeed<'_>],
        config: &OffloadConfig,
        cancellation: &TrainingCancellation,
    ) -> Result<OffloadedGradients> {
        if cancellation.is_cancelled() {
            return Err(Error::Cancelled);
        }
        if seeds.is_empty() {
            return Err(invalid("no output seeds"));
        }
        self.check_work(seeds.len())?;
        self.validate_feed(external)?;
        let mut seen = BTreeSet::new();
        for seed in seeds {
            if !self.graph.outputs.iter().any(|v| v == seed.id) || !seen.insert(seed.id) {
                return Err(invalid("invalid output seed"));
            }
            let info = &self.validated.values[seed.id];
            if let Some(t) = seed.seed {
                if t.shape() != info.shape
                    || t.dtype() != info.dtype.core()
                    || t.storage_len() > self.limits.graph.max_elements
                {
                    return Err(invalid("seed metadata"));
                }
                finite(t, "seed")?;
            } else if !info.shape.is_empty() {
                return Err(invalid("implicit non-scalar seed"));
            }
        }
        let mut store = Store {
            entries: BTreeMap::new(),
            dir: Directory::create(&config.directory)?,
            config,
            cancel: cancellation,
            stats: Default::default(),
        };
        let mut connected = self.trainable.clone();
        for &idx in &self.validated.node_order {
            let node = &self.graph.nodes[idx];
            if node.inputs.iter().any(|id| connected.contains(id)) {
                connected.insert(node.id.clone());
            }
        }
        let limits = RecomputeConfig {
            max_retained_activation_bytes: config.max_working_bytes,
            ..Default::default()
        };
        let mut runner = Runner {
            plan: self,
            config: &limits,
            cancellation,
            nodes: BTreeMap::new(),
            connected,
            stats: Default::default(),
            work_per_sweep: 0,
        };
        for (id, value) in resolve_inputs(&self.graph, external, &self.limits.graph)? {
            let t = from_data(&value)?;
            finite(&t, &id)?;
            store.pack(id, t)?;
        }
        for &idx in &self.validated.node_order {
            let node = &self.graph.nodes[idx];
            let values = store.operands(&node.inputs)?;
            let (tape, v, _) = runner.lower(idx, &values, false)?;
            store.pack(node.id.clone(), tape.value(&v)?.clone())?;
        }
        let mut outputs = TensorSet::new();
        for id in &self.graph.outputs {
            outputs.insert(id.clone(), to_data(&store.unpack(id)?)?);
        }
        let mut trainable: BTreeMap<String, Option<Tensor>> =
            self.trainable.iter().map(|id| (id.clone(), None)).collect();
        let mut reverse_passes = 0;
        for seed in seeds {
            if !runner.connected.contains(seed.id) {
                continue;
            }
            reverse_passes += 1;
            let dtype = self.validated.values[seed.id].dtype.core();
            let mut adjoints = Values::new();
            adjoints.insert(
                seed.id.to_owned(),
                match seed.seed {
                    Some(t) => t.clone(),
                    None => Tensor::ones(&[], dtype)?,
                },
            );
            for &idx in self.validated.node_order.iter().rev() {
                store.check()?;
                let node = &self.graph.nodes[idx];
                let Some(seed) = adjoints.remove(&node.id) else {
                    continue;
                };
                let values = store.operands(&node.inputs)?;
                let (tape, v, leaves) = runner.lower(idx, &values, true)?;
                let gradients = tape.backward_with_seed(&v, &seed)?;
                store.stats.reverse_node_tapes += 1;
                for (id, var) in leaves {
                    if let Some(g) = gradients.get(&var)? {
                        let t = match adjoints.remove(&id) {
                            Some(prev) => ops::add(&prev, g)?,
                            None => g.clone(),
                        };
                        finite(&t, &id)?;
                        adjoints.insert(id, t);
                    }
                }
            }
            for (id, target) in &mut trainable {
                if let Some(g) = adjoints.remove(id) {
                    let t = match target.take() {
                        Some(prev) => ops::add(&prev, &g)?,
                        None => g,
                    };
                    finite(&t, id)?;
                    *target = Some(t);
                }
            }
        }
        store.check()?;
        store.stats.peak_working_backing_bytes = runner.stats.peak_activation_backing_bytes;
        Ok(OffloadedGradients {
            outputs,
            gradients: GradientReport {
                trainable,
                reverse_passes,
                tape_nodes: runner.stats.peak_node_tape_nodes,
            },
            statistics: store.stats,
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn transposed_sliced_leases_preserve_layout_and_token_corruption_is_rejected() {
        let cancel = TrainingCancellation::default();
        let config = OffloadConfig {
            directory: std::env::temp_dir(),
            max_ram_bytes: 0,
            max_disk_bytes: 4096,
            max_transfer_bytes: 8192,
            max_working_bytes: 4096,
            max_saved_values: 4,
        };
        let dir = Directory::create(&config.directory).unwrap();
        let path = dir.0.clone();
        let mut store = Store {
            entries: BTreeMap::new(),
            dir,
            config: &config,
            cancel: &cancel,
            stats: Default::default(),
        };
        let t = Tensor::from_f32((0..24).map(|i| i as f32).collect(), &[4, 6])
            .unwrap()
            .transpose(0, 1)
            .unwrap()
            .slice(0, 1, 6, 2)
            .unwrap();
        store.pack("v".into(), t.clone()).unwrap();
        let x = store.unpack("v").unwrap();
        assert_eq!(x.layout(), t.layout());
        assert_eq!(x.storage_len(), t.storage_len());
        assert_eq!(x.to_vec_f32().unwrap(), t.to_vec_f32().unwrap());
        let broadcast = Tensor::from_f64(vec![-0.], &[])
            .unwrap()
            .broadcast_to(&[5, 2])
            .unwrap();
        store.pack("broadcast".into(), broadcast.clone()).unwrap();
        let x = store.unpack("broadcast").unwrap();
        assert_eq!(x.layout(), broadcast.layout());
        assert!(
            x.to_vec_f64()
                .unwrap()
                .iter()
                .all(|v| v.to_bits() == (-0.0f64).to_bits())
        );
        let p = path.join("0.bin");
        let mut bytes = fs::read(&p).unwrap();
        bytes[0] ^= 1;
        fs::write(p, bytes).unwrap();
        assert!(matches!(store.unpack("v"), Err(Error::Corrupt(_))));
        cancel.cancel();
        assert!(matches!(store.unpack("broadcast"), Err(Error::Cancelled)));
        drop(store);
        assert!(!path.exists());
    }
}
