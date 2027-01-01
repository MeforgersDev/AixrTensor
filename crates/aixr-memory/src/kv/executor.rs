//! Bounded asynchronous submission with fixed worker count and no spawning
//! per operation. Jobs own their operation and cancellation token.
use super::*;
use std::{
    sync::{mpsc, Mutex},
    thread::{self, JoinHandle},
};

#[derive(Debug)]
pub enum Operation {
    Stat {
        key: String,
    },
    Read {
        key: String,
        range: ByteRange,
        condition: Condition,
    },
    Put {
        key: String,
        data: Vec<u8>,
        condition: Condition,
    },
    Delete {
        key: String,
        condition: Condition,
    },
    List {
        prefix: String,
    },
}
#[derive(Debug)]
pub enum Output {
    Meta(ObjectMeta),
    Read(ObjectRead),
    Deleted(Generation),
    List(Vec<ListedObject>),
}
impl Operation {
    fn execute(self, store: &dyn KvStore, ctx: &RequestContext) -> Result<Output> {
        ctx.check()?;
        match self {
            Self::Stat { key } => store.stat(&key, ctx).map(Output::Meta),
            Self::Read {
                key,
                range,
                condition,
            } => store.read(&key, range, condition, ctx).map(Output::Read),
            Self::Put {
                key,
                data,
                condition,
            } => store.put(&key, &data, condition, ctx).map(Output::Meta),
            Self::Delete { key, condition } => {
                store.delete(&key, condition, ctx).map(Output::Deleted)
            }
            Self::List { prefix } => store.list(&prefix, ctx).map(Output::List),
        }
    }
    fn validate(&self, limits: KvLimits) -> Result<()> {
        match self {
            Self::Stat { key } | Self::Delete { key, .. } => key_valid(key, false),
            Self::Read { key, range, .. } => {
                key_valid(key, false)?;
                if let ByteRange::Exact { offset, len } = range {
                    if *len > limits.max_read_bytes {
                        return Err(KvError::Limit("read size"));
                    }
                    offset.checked_add(*len as u64).ok_or(KvError::Range)?;
                }
                Ok(())
            }
            Self::Put { key, data, .. } => {
                key_valid(key, false)?;
                if data.len() > limits.max_object_bytes {
                    return Err(KvError::Limit("object size"));
                }
                Ok(())
            }
            Self::List { prefix } => key_valid(prefix, true),
        }
    }
}
struct Task {
    op: Operation,
    ctx: RequestContext,
    sender: mpsc::SyncSender<Result<Output>>,
}
pub struct Job {
    receiver: mpsc::Receiver<Result<Output>>,
    cancellation: Cancellation,
}
impl Job {
    pub fn cancel(&self) {
        self.cancellation.cancel();
    }
    /// A timeout waiting here does not imply the mutation has not committed.
    /// The same Job may be waited again; use cancel explicitly to request stop.
    pub fn wait_timeout(&self, timeout: Duration) -> Result<Option<Output>> {
        match self.receiver.recv_timeout(timeout) {
            Ok(result) => result.map(Some),
            Err(mpsc::RecvTimeoutError::Timeout) => Ok(None),
            Err(mpsc::RecvTimeoutError::Disconnected) => Err(KvError::Closed),
        }
    }
    pub fn wait(self) -> Result<Output> {
        self.receiver.recv().map_err(|_| KvError::Closed)?
    }
}
impl Drop for Job {
    fn drop(&mut self) {
        self.cancellation.cancel();
    }
}

pub struct AsyncStore {
    sender: Option<mpsc::SyncSender<Task>>,
    workers: Vec<JoinHandle<()>>,
    limits: KvLimits,
    shutdown: Cancellation,
}
impl AsyncStore {
    pub fn new(store: Arc<dyn KvStore>, workers: usize, queue_capacity: usize) -> Result<Self> {
        let limits = store.limits().validate()?;
        if !(1..=64).contains(&workers)
            || !(1..=1024).contains(&queue_capacity)
            || workers
                .checked_add(queue_capacity)
                .and_then(|n| n.checked_mul(limits.max_object_bytes.max(limits.max_list_bytes)))
                .is_none()
        {
            return Err(KvError::Limit("worker or queue cap"));
        }
        let (sender, receiver) = mpsc::sync_channel::<Task>(queue_capacity);
        let receiver = Arc::new(Mutex::new(receiver));
        let mut handles = Vec::new();
        for _ in 0..workers {
            let receiver = receiver.clone();
            let store = store.clone();
            let handle = thread::Builder::new()
                .name("aixr-kv".into())
                .spawn(move || {
                    loop {
                        // Release the receiver mutex before actual backend execution.
                        let task = match receiver.lock() {
                            Ok(rx) => rx.recv(),
                            Err(_) => return,
                        };
                        let Ok(task) = task else { return };
                        let result = task.op.execute(store.as_ref(), &task.ctx);
                        let _ = task.sender.send(result);
                    }
                })?;
            handles.push(handle);
        }
        Ok(Self {
            sender: Some(sender),
            workers: handles,
            limits,
            shutdown: Cancellation::default(),
        })
    }
    pub fn submit(&self, operation: Operation, timeout: Duration) -> Result<Job> {
        operation.validate(self.limits)?;
        let mut ctx = RequestContext::new(timeout)?;
        ctx.shutdown = Some(self.shutdown.clone());
        let cancellation = ctx.cancellation.clone();
        let (sender, receiver) = mpsc::sync_channel(1);
        let task = Task {
            op: operation,
            ctx,
            sender,
        };
        match self.sender.as_ref().ok_or(KvError::Closed)?.try_send(task) {
            Ok(()) => Ok(Job {
                receiver,
                cancellation,
            }),
            Err(mpsc::TrySendError::Full(_)) => Err(KvError::Busy),
            Err(mpsc::TrySendError::Disconnected(_)) => Err(KvError::Closed),
        }
    }
}
impl Drop for AsyncStore {
    fn drop(&mut self) {
        self.shutdown.cancel();
        drop(self.sender.take());
        for worker in self.workers.drain(..) {
            let _ = worker.join();
        }
    }
}
