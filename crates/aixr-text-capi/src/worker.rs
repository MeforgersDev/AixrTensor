use crate::{Code, TextLimits};
use aixr_text_session::{Budget, Engine, Limits, Sampling, Session, Status};
use aixr_tokenizer::{EncodeSpecial, TokenId};
use std::{collections::BTreeMap, sync::mpsc, thread};

pub enum Command {
    Start {
        key: u64,
        text: String,
        policy: EncodeSpecial,
        budget: Budget,
        sampling: Sampling,
    },
    StartTokens {
        key: u64,
        tokens: Vec<TokenId>,
        budget: Budget,
        sampling: Sampling,
    },
    Restore {
        key: u64,
        checkpoint: Vec<u8>,
    },
    Step(u64),
    Cancel(u64),
    Release(u64),
    Status(u64),
    Tokens(u64),
    Logits(u64),
    Bytes(u64),
    Checkpoint(u64),
    Shutdown,
}
pub enum Reply {
    Unit,
    Step(Option<TokenId>),
    Status(Status),
    Tokens(Vec<TokenId>),
    Logits(Vec<f32>),
    Bytes(Vec<u8>),
}
type Request = (Command, mpsc::Sender<Result<Reply, Code>>);
pub struct Worker {
    sender: mpsc::Sender<Request>,
    join: Option<thread::JoinHandle<()>>,
    pub limits: TextLimits,
}
fn code(e: aixr_text_session::Error) -> Code {
    match e {
        aixr_text_session::Error::Limit(_)
        | aixr_text_session::Error::Overflow
        | aixr_text_session::Error::Allocation => Code::Limit,
        aixr_text_session::Error::Invalid(_)
        | aixr_text_session::Error::Fingerprint
        | aixr_text_session::Error::HistoryMismatch => Code::Invalid,
        aixr_text_session::Error::Tokenizer(aixr_tokenizer::Error::Limit(_)) => Code::Limit,
        _ => Code::Native,
    }
}
impl Worker {
    pub fn spawn(bytes: Vec<u8>, limits: TextLimits, native: Limits) -> Result<Self, Code> {
        let (tx, rx) = mpsc::channel::<Request>();
        let (ready, wait) = mpsc::sync_channel(0);
        let join = thread::Builder::new()
            .name("aixr-text-model".into())
            .spawn(move || {
                let engine = match Engine::load(&bytes, native) {
                    Ok(e) => e,
                    Err(e) => {
                        let _ = ready.send(Err(code(e)));
                        return;
                    }
                };
                if ready.send(Ok(())).is_err() {
                    return;
                }
                let mut sessions = BTreeMap::new();
                while let Ok((cmd, answer)) = rx.recv() {
                    if matches!(cmd, Command::Shutdown) {
                        let _ = answer.send(Ok(Reply::Unit));
                        break;
                    }
                    let result = dispatch(&engine, &mut sessions, cmd);
                    let _ = answer.send(result);
                }
            })
            .map_err(|_| Code::Limit)?;
        match wait.recv() {
            Ok(Ok(())) => Ok(Self {
                sender: tx,
                join: Some(join),
                limits,
            }),
            Ok(Err(e)) => {
                let _ = join.join();
                Err(e)
            }
            Err(_) => {
                let _ = join.join();
                Err(Code::Internal)
            }
        }
    }
    pub fn call(&self, cmd: Command) -> Result<Reply, Code> {
        let (tx, rx) = mpsc::channel();
        self.sender.send((cmd, tx)).map_err(|_| Code::Internal)?;
        rx.recv().map_err(|_| Code::Internal)?
    }
    pub fn shutdown(mut self) -> Result<(), Code> {
        let result = self.call(Command::Shutdown);
        let join = self.join.take().ok_or(Code::Internal)?;
        join.join().map_err(|_| Code::Internal)?;
        result.map(|_| ())
    }
}
fn find<'a, 'e, 'd>(
    sessions: &'a BTreeMap<u64, Session<'e, 'd>>,
    key: u64,
) -> Result<&'a Session<'e, 'd>, Code> {
    sessions.get(&key).ok_or(Code::NotFound)
}
fn dispatch<'e, 'd>(
    engine: &'e Engine<'d>,
    sessions: &mut BTreeMap<u64, Session<'e, 'd>>,
    cmd: Command,
) -> Result<Reply, Code> {
    match cmd {
        Command::Start {
            key,
            text,
            policy,
            budget,
            sampling,
        } => {
            let s = engine
                .start_text_with_sampling(&text, policy, budget, sampling)
                .map_err(code)?;
            sessions.insert(key, s);
            Ok(Reply::Unit)
        }
        Command::StartTokens {
            key,
            tokens,
            budget,
            sampling,
        } => {
            let s = engine
                .start_tokens_with_sampling(&tokens, budget, sampling)
                .map_err(code)?;
            sessions.insert(key, s);
            Ok(Reply::Unit)
        }
        Command::Restore { key, checkpoint } => {
            let s = engine.restore(&checkpoint).map_err(code)?;
            sessions.insert(key, s);
            Ok(Reply::Unit)
        }
        Command::Step(key) => Ok(Reply::Step(
            sessions
                .get_mut(&key)
                .ok_or(Code::NotFound)?
                .step()
                .map_err(code)?,
        )),
        Command::Cancel(key) => {
            sessions.get_mut(&key).ok_or(Code::NotFound)?.cancel();
            Ok(Reply::Unit)
        }
        Command::Release(key) => {
            sessions.remove(&key).ok_or(Code::NotFound)?;
            Ok(Reply::Unit)
        }
        Command::Status(key) => Ok(Reply::Status(find(sessions, key)?.status())),
        Command::Tokens(key) => Ok(Reply::Tokens(find(sessions, key)?.generated().to_vec())),
        Command::Logits(key) => Ok(Reply::Logits(find(sessions, key)?.logits().to_vec())),
        Command::Bytes(key) => Ok(Reply::Bytes(
            find(sessions, key)?.generated_bytes().to_vec(),
        )),
        Command::Checkpoint(key) => Ok(Reply::Bytes(
            find(sessions, key)?.checkpoint().map_err(code)?,
        )),
        Command::Shutdown => Err(Code::Internal),
    }
}
