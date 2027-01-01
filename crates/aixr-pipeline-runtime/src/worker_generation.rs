//! Bounded CPU graph worker generations. Configuration is one compare-and-swap
//! transaction; admitted old-generation jobs drain with their original limits.
use crate::{
    bad, ext,
    owned_layout::OwnedTensor,
    typed_provider::{Feeds, Policy, ProviderLimits, RunOutput, Session},
    Result,
};
use aixr_typed_graph as tg;
use std::{
    collections::VecDeque,
    sync::{
        atomic::{AtomicU64, Ordering},
        mpsc, Arc, Condvar, Mutex,
    },
    thread::{self, JoinHandle},
    time::Duration,
};
static NEXT_ID: AtomicU64 = AtomicU64::new(1);
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Schedule {
    Fifo,
    SmallestFirst,
}
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct WorkerProperties {
    pub workers: usize,
    pub max_jobs: usize,
    pub max_logical_bytes: usize,
    pub cache_bytes_per_worker: usize,
    pub schedule: Schedule,
}
impl WorkerProperties {
    pub fn validate(self) -> Result<()> {
        if !(1..=32).contains(&self.workers)
            || self.max_jobs < self.workers
            || self.max_jobs > 4096
            || self.max_logical_bytes == 0
            || self.max_logical_bytes > 1024 * 1024 * 1024
            || self.cache_bytes_per_worker == 0
            || self
                .cache_bytes_per_worker
                .checked_mul(self.workers)
                .is_none_or(|n| n > self.max_logical_bytes)
        {
            return Err(bad("worker property range or aggregate cache limit"));
        }
        Ok(())
    }
}
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct WorkerSnapshot {
    pub generation: u64,
    pub properties: WorkerProperties,
    pub admitted: u64,
    pub completed: u64,
    pub queued: usize,
    pub running: usize,
    pub logical_bytes: usize,
    pub peak_running: usize,
}
#[derive(Clone)]
pub struct WorkerPlan {
    owner: u64,
    generation: u64,
    graph: Arc<tg::Graph>,
    charge: usize,
}
struct Job {
    plan: WorkerPlan,
    feeds: tg::BinaryTensorSet,
    cancel: tg::CancellationToken,
    tx: mpsc::SyncSender<Result<WorkerOutput>>,
    sequence: u64,
    age: u64,
}
pub struct WorkerOutput {
    pub generation: u64,
    pub worker: usize,
    pub output: RunOutput,
}
pub struct WorkerTicket(mpsc::Receiver<Result<WorkerOutput>>);
impl WorkerTicket {
    pub fn wait(self) -> Result<WorkerOutput> {
        self.0.recv().map_err(ext)?
    }
    pub fn wait_timeout(&self, timeout: Duration) -> Result<WorkerOutput> {
        self.0.recv_timeout(timeout).map_err(ext)?
    }
}
struct State {
    queue: VecDeque<Job>,
    stop: bool,
    admitted: u64,
    completed: u64,
    running: usize,
    peak_running: usize,
    charged: usize,
}
struct Shared {
    state: Mutex<State>,
    wake: Condvar,
}
struct Pool {
    revision: u64,
    config: WorkerProperties,
    limits: ProviderLimits,
    shared: Arc<Shared>,
    workers: Vec<JoinHandle<()>>,
}
impl Pool {
    fn create(revision: u64, config: WorkerProperties, mut limits: ProviderLimits) -> Result<Self> {
        config.validate()?;
        // Logical in-flight and per-worker compilation cache are separate bounded charges.
        limits.max_cache_bytes = config.cache_bytes_per_worker;
        limits.graph.max_logical_bytes =
            limits.graph.max_logical_bytes.min(config.max_logical_bytes);
        let shared = Arc::new(Shared {
            state: Mutex::new(State {
                queue: VecDeque::new(),
                stop: false,
                admitted: 0,
                completed: 0,
                running: 0,
                peak_running: 0,
                charged: 0,
            }),
            wake: Condvar::new(),
        });
        let mut pool = Self {
            revision,
            config,
            limits,
            shared,
            workers: vec![],
        };
        for index in 0..config.workers {
            let s = pool.shared.clone();
            let l = pool.limits.clone();
            let handle = thread::Builder::new()
                .name(format!("aixr-worker-{revision}-{index}"))
                .spawn(move || worker(index, revision, config, s, l))
                .map_err(ext)?;
            pool.workers.push(handle);
        }
        Ok(pool)
    }
    fn snapshot(&self) -> Result<WorkerSnapshot> {
        let s = self.shared.state.lock().map_err(ext)?;
        Ok(WorkerSnapshot {
            generation: self.revision,
            properties: self.config,
            admitted: s.admitted,
            completed: s.completed,
            queued: s.queue.len(),
            running: s.running,
            logical_bytes: s.charged,
            peak_running: s.peak_running,
        })
    }
}
impl Drop for Pool {
    fn drop(&mut self) {
        if let Ok(mut state) = self.shared.state.lock() {
            state.stop = true;
            self.shared.wake.notify_all();
        }
        // All accepted tickets are completed before their worker disappears.
        for worker in self.workers.drain(..) {
            let _ = worker.join();
        }
    }
}
fn worker(
    index: usize,
    revision: u64,
    config: WorkerProperties,
    shared: Arc<Shared>,
    limits: ProviderLimits,
) {
    let session = Session::cpu(limits.clone());
    loop {
        let job = {
            let Ok(mut s) = shared.state.lock() else {
                return;
            };
            while s.queue.is_empty() && !s.stop {
                let Ok(next) = shared.wake.wait(s) else {
                    return;
                };
                s = next;
            }
            if s.queue.is_empty() {
                return;
            }
            // Shortest first only until an entry has aged 8 scheduling decisions.
            // FIFO among aged entries guarantees bounded bypass.
            let chosen = if config.schedule == Schedule::SmallestFirst {
                s.queue.iter().position(|j| j.age >= 8).unwrap_or_else(|| {
                    s.queue
                        .iter()
                        .enumerate()
                        .min_by_key(|(_, j)| (j.plan.charge, j.sequence))
                        .unwrap()
                        .0
                })
            } else {
                0
            };
            for j in &mut s.queue {
                j.age = j.age.saturating_add(1);
            }
            let job = s.queue.remove(chosen).unwrap();
            s.running += 1;
            s.peak_running = s.peak_running.max(s.running);
            job
        };
        let result = (|| {
            if job.cancel.is_cancelled() {
                return Err(bad("worker request cancelled"));
            }
            let feeds: Feeds = job
                .feeds
                .into_iter()
                .map(|(k, v)| Ok((k, OwnedTensor::host_binary(v, &limits.layout)?)))
                .collect::<Result<_>>()?;
            let plan = session.compile(&job.plan.graph, Policy::CpuOnly, &feeds)?;
            let output = session.execute(&plan, &feeds, &job.cancel).map_err(ext)?;
            Ok(WorkerOutput {
                generation: revision,
                worker: index,
                output,
            })
        })();
        if let Ok(mut s) = shared.state.lock() {
            s.running -= 1;
            s.charged -= job.plan.charge;
            s.completed += 1;
        }
        let _ = job.tx.send(result);
    }
}
pub struct WorkerProvider {
    id: u64,
    base: ProviderLimits,
    active: Mutex<Pool>,
    transition: Mutex<()>,
}
impl WorkerProvider {
    pub fn new(limits: ProviderLimits, config: WorkerProperties) -> Result<Self> {
        let id = NEXT_ID
            .try_update(Ordering::Relaxed, Ordering::Relaxed, |v| v.checked_add(1))
            .map_err(|_| bad("worker owner exhausted"))?;
        let pool = Pool::create(1, config, limits.clone())?;
        Ok(Self {
            id,
            base: limits,
            active: Mutex::new(pool),
            transition: Mutex::new(()),
        })
    }
    pub fn properties(&self) -> Result<WorkerSnapshot> {
        self.active.lock().map_err(ext)?.snapshot()
    }
    /// Builds all replacement OS workers before publication. Competing CAS
    /// failure cannot alter the active pool. Old queued jobs drain under
    /// their own scheduler, but old plans immediately become stale.
    pub fn reconfigure(&self, expected: u64, next: WorkerProperties) -> Result<u64> {
        let _guard = self.transition.lock().map_err(ext)?;
        if self.active.lock().map_err(ext)?.revision != expected {
            return Err(bad("stale worker property revision"));
        }
        let revision = expected
            .checked_add(1)
            .ok_or_else(|| bad("worker revision exhausted"))?;
        let candidate = Pool::create(revision, next, self.base.clone())?;
        let old = {
            let mut active = self.active.lock().map_err(ext)?;
            if active.revision != expected {
                return Err(bad("stale worker property revision"));
            }
            std::mem::replace(&mut *active, candidate)
        };
        drop(old);
        Ok(revision)
    }
    pub fn compile(&self, graph: tg::Graph) -> Result<WorkerPlan> {
        let active = self.active.lock().map_err(ext)?;
        let validated = tg::validate(&graph, &active.limits.graph).map_err(ext)?;
        let charge = validated.total_logical_bytes();
        if charge > active.config.max_logical_bytes {
            return Err(bad("worker graph exceeds logical cap"));
        }
        Ok(WorkerPlan {
            owner: self.id,
            generation: active.revision,
            graph: Arc::new(graph),
            charge,
        })
    }
    pub fn submit(
        &self,
        plan: &WorkerPlan,
        feeds: tg::BinaryTensorSet,
        cancel: tg::CancellationToken,
    ) -> Result<WorkerTicket> {
        let active = self.active.lock().map_err(ext)?;
        if plan.owner != self.id || plan.generation != active.revision {
            return Err(bad("foreign or stale worker plan"));
        }
        if cancel.is_cancelled() {
            return Err(bad("worker request cancelled"));
        }
        let expected = plan
            .graph
            .inputs
            .iter()
            .filter(|i| i.constant.is_none())
            .count();
        if feeds.len() != expected {
            return Err(bad("worker feed count"));
        }
        for input in plan.graph.inputs.iter().filter(|i| i.constant.is_none()) {
            let v = feeds
                .get(&input.id)
                .ok_or_else(|| bad("worker missing input"))?;
            if v.shape != input.shape || v.dtype != input.dtype {
                return Err(bad("worker feed signature"));
            }
            let info = tg::native_value_info(v.shape.clone(), v.dtype, &active.limits.graph)
                .map_err(ext)?;
            if v.bytes.len() != info.logical_bytes
                || (v.dtype == tg::DType::Bool && v.bytes.iter().any(|b| *b > 1))
            {
                return Err(bad("worker feed payload"));
            }
        }
        let mut s = active.shared.state.lock().map_err(ext)?;
        if s.queue.len() + s.running >= active.config.max_jobs {
            return Err(bad("worker job cap"));
        }
        let charged = s
            .charged
            .checked_add(plan.charge)
            .ok_or_else(|| bad("worker byte overflow"))?;
        if charged > active.config.max_logical_bytes {
            return Err(bad("worker byte cap"));
        }
        let sequence = s
            .admitted
            .checked_add(1)
            .ok_or_else(|| bad("worker sequence exhausted"))?;
        let (tx, rx) = mpsc::sync_channel(1);
        s.admitted = sequence;
        s.charged = charged;
        s.queue.push_back(Job {
            plan: plan.clone(),
            feeds,
            cancel,
            tx,
            sequence,
            age: 0,
        });
        active.shared.wake.notify_one();
        Ok(WorkerTicket(rx))
    }
}

/// Discoverable factory-scoped property descriptors. All are mutable only
/// as a complete generation transaction; never halfway through a job.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum PropertyDomain {
    Count { min: usize, max: usize },
    Schedule { values: [Schedule; 2] },
}
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct PropertyDescriptor {
    pub name: &'static str,
    pub domain: PropertyDomain,
    pub factory_scoped: bool,
    pub generation_mutable: bool,
}
pub const WORKER_PROPERTIES: [PropertyDescriptor; 5] = [
    PropertyDescriptor {
        name: "workers",
        domain: PropertyDomain::Count { min: 1, max: 32 },
        factory_scoped: true,
        generation_mutable: true,
    },
    PropertyDescriptor {
        name: "max_jobs",
        domain: PropertyDomain::Count { min: 1, max: 4096 },
        factory_scoped: true,
        generation_mutable: true,
    },
    PropertyDescriptor {
        name: "max_logical_bytes",
        domain: PropertyDomain::Count {
            min: 1,
            max: 1024 * 1024 * 1024,
        },
        factory_scoped: true,
        generation_mutable: true,
    },
    PropertyDescriptor {
        name: "cache_bytes_per_worker",
        domain: PropertyDomain::Count {
            min: 1,
            max: 1024 * 1024 * 1024,
        },
        factory_scoped: true,
        generation_mutable: true,
    },
    PropertyDescriptor {
        name: "schedule",
        domain: PropertyDomain::Schedule {
            values: [Schedule::Fifo, Schedule::SmallestFirst],
        },
        factory_scoped: true,
        generation_mutable: true,
    },
];
