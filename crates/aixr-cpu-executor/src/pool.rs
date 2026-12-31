use crate::{reserved, ExecutorError, Result};
use std::{
    cell::Cell,
    collections::VecDeque,
    panic::{catch_unwind, AssertUnwindSafe},
    sync::{
        atomic::{AtomicBool, AtomicUsize, Ordering},
        mpsc::{self, SyncSender},
        Arc, Condvar, Mutex, MutexGuard,
    },
    thread::{self, JoinHandle},
    time::Duration,
};
thread_local! {static IN_WORKER:Cell<bool>=const{Cell::new(false)};}
type Job = Box<dyn FnOnce() + Send + 'static>;
const CANCEL_POLL: Duration = Duration::from_millis(10);

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct PoolConfig {
    pub workers: usize,
    pub queue_capacity: usize,
}
impl Default for PoolConfig {
    fn default() -> Self {
        let workers = thread::available_parallelism()
            .map(|n| n.get())
            .unwrap_or(1)
            .clamp(1, 256);
        Self {
            workers,
            queue_capacity: workers * 2,
        }
    }
}
#[derive(Debug, Clone, Default)]
pub struct CancellationToken(Arc<AtomicBool>);
impl CancellationToken {
    pub fn new() -> Self {
        Self::default()
    }
    pub fn cancel(&self) {
        self.0.store(true, Ordering::Release);
    }
    pub fn is_cancelled(&self) -> bool {
        self.0.load(Ordering::Acquire)
    }
    pub fn check(&self) -> Result<()> {
        if self.is_cancelled() {
            Err(ExecutorError::Cancelled)
        } else {
            Ok(())
        }
    }
}
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Tile {
    pub index: usize,
    pub start: usize,
    pub end: usize,
}
impl Tile {
    pub fn range(self) -> std::ops::Range<usize> {
        self.start..self.end
    }
}
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct PoolStats {
    pub queued: usize,
    pub peak_queued: usize,
    pub waiting_submitters: usize,
    /// Saturating lifetime count.
    pub submitted: usize,
    /// Saturating lifetime count including cancelled and panicked jobs.
    pub completed: usize,
    pub panicked: usize,
}
struct QueueState {
    jobs: VecDeque<Job>,
    closed: bool,
    peak: usize,
    waiting: usize,
}
struct Queue {
    state: Mutex<QueueState>,
    available: Condvar,
    space: Condvar,
    capacity: usize,
    submitted: AtomicUsize,
    completed: AtomicUsize,
    panicked: AtomicUsize,
}
fn increment(a: &AtomicUsize) {
    let mut old = a.load(Ordering::Relaxed);
    loop {
        match a.compare_exchange_weak(
            old,
            old.saturating_add(1),
            Ordering::Relaxed,
            Ordering::Relaxed,
        ) {
            Ok(_) => break,
            Err(actual) => old = actual,
        }
    }
}
impl Queue {
    fn lock(&self) -> MutexGuard<'_, QueueState> {
        self.state.lock().unwrap_or_else(|e| e.into_inner())
    }
    fn push(&self, job: Job, cancel: &CancellationToken) -> Result<()> {
        let mut state = self.lock();
        while state.jobs.len() == self.capacity && !state.closed {
            cancel.check()?;
            state.waiting += 1;
            state = self
                .space
                .wait_timeout(state, CANCEL_POLL)
                .unwrap_or_else(|e| e.into_inner())
                .0;
            state.waiting -= 1;
        }
        cancel.check()?;
        if state.closed {
            return Err(ExecutorError::Closed);
        }
        state.jobs.push_back(job);
        state.peak = state.peak.max(state.jobs.len());
        increment(&self.submitted);
        self.available.notify_one();
        Ok(())
    }
    fn pop(&self) -> Option<Job> {
        let mut state = self.lock();
        loop {
            if let Some(job) = state.jobs.pop_front() {
                self.space.notify_one();
                return Some(job);
            }
            if state.closed {
                return None;
            }
            state = self
                .available
                .wait(state)
                .unwrap_or_else(|e| e.into_inner());
        }
    }
    fn close(&self) {
        let mut state = self.lock();
        state.closed = true;
        self.available.notify_all();
        self.space.notify_all();
    }
    fn stats(&self) -> PoolStats {
        let state = self.lock();
        PoolStats {
            queued: state.jobs.len(),
            peak_queued: state.peak,
            waiting_submitters: state.waiting,
            submitted: self.submitted.load(Ordering::Relaxed),
            completed: self.completed.load(Ordering::Relaxed),
            panicked: self.panicked.load(Ordering::Relaxed),
        }
    }
}
/// Completion is delivered at most once. A job that unwinds before delivering
/// its result sends a typed panic on drop. The per-call result channel capacity
/// is at least its maximum admitted in-flight count, so try_send cannot block.
struct Completion<T> {
    tx: SyncSender<(usize, Result<T>)>,
    tile: usize,
    delivered: bool,
}
impl<T> Completion<T> {
    fn deliver(mut self, value: Result<T>) {
        self.delivered = true;
        let _ = self.tx.send((self.tile, value));
    }
}
impl<T> Drop for Completion<T> {
    fn drop(&mut self) {
        if !self.delivered {
            let _ = self.tx.try_send((
                self.tile,
                Err(ExecutorError::TaskPanicked { tile: self.tile }),
            ));
        }
    }
}
/// Persistent worker pool. Submission is synchronous; all admitted jobs are
/// drained before the call returns, even after failure or cancellation.
pub struct CpuPool {
    config: PoolConfig,
    queue: Arc<Queue>,
    workers: Vec<JoinHandle<()>>,
}
impl CpuPool {
    pub fn new(config: PoolConfig) -> Result<Self> {
        if !(1..=256).contains(&config.workers)
            || config.queue_capacity == 0
            || config.queue_capacity > 1_048_576
        {
            return Err(ExecutorError::InvalidConfig(
                "workers 1..=256 and queue capacity 1..=1048576 required".into(),
            ));
        }
        let mut jobs = VecDeque::new();
        jobs.try_reserve_exact(config.queue_capacity)
            .map_err(|_| ExecutorError::Allocation {
                elements: config.queue_capacity,
            })?;
        let queue = Arc::new(Queue {
            state: Mutex::new(QueueState {
                jobs,
                closed: false,
                peak: 0,
                waiting: 0,
            }),
            available: Condvar::new(),
            space: Condvar::new(),
            capacity: config.queue_capacity,
            submitted: AtomicUsize::new(0),
            completed: AtomicUsize::new(0),
            panicked: AtomicUsize::new(0),
        });
        let mut pool = Self {
            config,
            queue,
            workers: reserved(config.workers)?,
        };
        for worker in 0..config.workers {
            let queue = pool.queue.clone();
            match thread::Builder::new()
                .name(format!("aixr-cpu-{worker}"))
                .spawn(move || {
                    IN_WORKER.with(|w| w.set(true));
                    while let Some(job) = queue.pop() {
                        if catch_unwind(AssertUnwindSafe(job)).is_err() {
                            increment(&queue.panicked);
                        }
                        increment(&queue.completed);
                    }
                }) {
                Ok(h) => pool.workers.push(h),
                Err(e) => {
                    let _ = pool.stop();
                    return Err(ExecutorError::WorkerSpawn(e.to_string()));
                }
            }
        }
        Ok(pool)
    }
    pub fn config(&self) -> PoolConfig {
        self.config
    }
    pub fn stats(&self) -> PoolStats {
        self.queue.stats()
    }
    fn stop(&mut self) -> Result<()> {
        self.queue.close();
        let mut failed = false;
        for worker in self.workers.drain(..) {
            if worker.join().is_err() {
                failed = true;
            }
        }
        if failed {
            Err(ExecutorError::WorkerPanic)
        } else {
            Ok(())
        }
    }
    /// Closes the queue and joins workers. Since submission borrows the pool,
    /// ordinary safe callers must finish concurrent calls before consuming it.
    pub fn shutdown(mut self) -> Result<()> {
        self.stop()
    }
    /// Deterministic contiguous tile partition; execution order arbitrary,
    /// returned values ordered by tile index. At most queue+workers jobs from
    /// this call are outstanding at a time. Nested synchronous submission
    /// from any pool worker is rejected (not silently executed inline).
    pub fn map_tiles<T, F>(
        &self,
        items: usize,
        tile_size: usize,
        cancel: &CancellationToken,
        f: F,
    ) -> Result<Vec<T>>
    where
        T: Send + 'static,
        F: Fn(Tile, &CancellationToken) -> Result<T> + Send + Sync + 'static,
    {
        if IN_WORKER.with(Cell::get) {
            return Err(ExecutorError::NestedSubmission);
        }
        if tile_size == 0 {
            return Err(ExecutorError::InvalidConfig(
                "tile size must be positive".into(),
            ));
        }
        cancel.check()?;
        let tiles = items.div_ceil(tile_size);
        if tiles == 0 {
            return Ok(Vec::new());
        }
        let window = tiles.min(
            self.config
                .queue_capacity
                .checked_add(self.config.workers)
                .ok_or(ExecutorError::Overflow)?,
        );
        let mut results = reserved(tiles)?;
        results.resize_with(tiles, || None);
        let (tx, rx) = mpsc::sync_channel(window);
        let f = Arc::new(f);
        let mut next = 0usize;
        let mut in_flight = 0usize;
        let mut failure: Option<(usize, ExecutorError)> = None;
        while next < tiles || in_flight > 0 {
            while next < tiles && in_flight < window && failure.is_none() && !cancel.is_cancelled()
            {
                let start = next.checked_mul(tile_size).ok_or(ExecutorError::Overflow)?;
                let tile = Tile {
                    index: next,
                    start,
                    end: start.saturating_add(tile_size).min(items),
                };
                let result_tx = tx.clone();
                let callback = f.clone();
                let token = cancel.clone();
                let queue = self.queue.clone();
                let job = Box::new(move || {
                    let complete = Completion {
                        tx: result_tx,
                        tile: tile.index,
                        delivered: false,
                    };
                    let value = if token.is_cancelled() {
                        Err(ExecutorError::Cancelled)
                    } else {
                        match catch_unwind(AssertUnwindSafe(|| callback(tile, &token))) {
                            Ok(v) => v,
                            Err(_) => {
                                increment(&queue.panicked);
                                Err(ExecutorError::TaskPanicked { tile: tile.index })
                            }
                        }
                    };
                    complete.deliver(value);
                });
                match self.queue.push(job, cancel) {
                    Ok(()) => {
                        next += 1;
                        in_flight += 1;
                    }
                    Err(e) => {
                        failure = Some((next, e));
                        break;
                    }
                }
            }
            if in_flight == 0 {
                break;
            }
            let (index, value) = rx.recv().map_err(|_| ExecutorError::WorkerPanic)?;
            in_flight -= 1;
            match value {
                Ok(v) => results[index] = Some(v),
                Err(e) => {
                    if failure.as_ref().is_none_or(|(id, _)| index < *id) {
                        failure = Some((index, e));
                    }
                }
            }
        }
        if cancel.is_cancelled() {
            return Err(ExecutorError::Cancelled);
        }
        if let Some((_, e)) = failure {
            return Err(e);
        }
        results
            .into_iter()
            .map(|v| v.ok_or(ExecutorError::WorkerPanic))
            .collect()
    }
}
impl Drop for CpuPool {
    fn drop(&mut self) {
        let _ = self.stop();
    }
}
