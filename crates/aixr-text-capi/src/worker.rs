use crate::{Code, TextLimits, TextTick};
use aixr_text_session::{Budget, Engine, Limits, Sampling, Scheduler, SequenceId, Status, Usage};
use aixr_tokenizer::{DecodeSpecial, EncodeSpecial, TokenId};
use std::{collections::BTreeMap, sync::mpsc, thread};

pub enum Command {
    Encode {
        text: String,
        policy: EncodeSpecial,
        model_specials: bool,
    },
    Decode {
        tokens: Vec<TokenId>,
        policy: DecodeSpecial,
        strip_prefix: bool,
    },
    RestoreNative {
        key: u64,
        checkpoint: Vec<u8>,
    },
    NativeCheckpoint(u64),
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
    Tick,
    Usage,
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
    Tick(TextTick),
    Usage(Usage),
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
    pub fn spawn(
        bytes: Vec<u8>,
        limits: TextLimits,
        native: Limits,
        family: u32,
    ) -> Result<Self, Code> {
        let (tx, rx) = mpsc::channel::<Request>();
        let (ready, wait) = mpsc::sync_channel(0);
        let join = thread::Builder::new()
            .name("aixr-text-model".into())
            .spawn(move || {
                let engine = match match family {
                    0 => Engine::load(&bytes, native),
                    1 => Engine::load_llama(&bytes, native),
                    2 => Engine::load_llama_bpe(&bytes, native),
                    3 => Engine::load_qwen2(&bytes, native),
                    4 => Engine::load_qwen3(&bytes, native),
                    5 => Engine::load_gemma(&bytes, native),
                    6 => Engine::load_gemma_fp16_gelu(&bytes, native),
                    _ => Err(aixr_text_session::Error::Invalid("family")),
                } {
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
                let mut scheduler = Scheduler::new(&engine);
                while let Ok((cmd, answer)) = rx.recv() {
                    if matches!(cmd, Command::Shutdown) {
                        let _ = answer.send(Ok(Reply::Unit));
                        break;
                    }
                    let result = dispatch(&engine, &mut scheduler, &mut sessions, cmd);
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
fn find(sessions: &BTreeMap<u64, SequenceId>, key: u64) -> Result<SequenceId, Code> {
    sessions.get(&key).copied().ok_or(Code::NotFound)
}
fn dispatch(
    engine: &Engine<'_>,
    scheduler: &mut Scheduler<'_, '_>,
    sessions: &mut BTreeMap<u64, SequenceId>,
    cmd: Command,
) -> Result<Reply, Code> {
    match cmd {
        Command::Encode {
            text,
            policy,
            model_specials,
        } => {
            let tokenizer = engine.tokenizer();
            let ids = if model_specials {
                tokenizer.encode_with_model_specials(&text, policy)
            } else {
                tokenizer.encode(&text, policy)
            };
            Ok(Reply::Tokens(ids.map_err(|e| code(e.into()))?))
        }
        Command::Decode {
            tokens,
            policy,
            strip_prefix,
        } => Ok(Reply::Bytes(
            engine
                .tokenizer()
                .detokenize(&tokens, policy, strip_prefix)
                .map_err(|e| code(e.into()))?,
        )),
        Command::RestoreNative { key, checkpoint } => {
            let id = scheduler.restore_native(&checkpoint).map_err(code)?;
            sessions.insert(key, id);
            Ok(Reply::Unit)
        }
        Command::NativeCheckpoint(key) => Ok(Reply::Bytes(
            scheduler
                .session(find(sessions, key)?)
                .map_err(code)?
                .checkpoint_native()
                .map_err(code)?,
        )),
        Command::Start {
            key,
            text,
            policy,
            budget,
            sampling,
        } => {
            let id = scheduler
                .start_text(&text, policy, budget, sampling)
                .map_err(code)?;
            sessions.insert(key, id);
            Ok(Reply::Unit)
        }
        Command::StartTokens {
            key,
            tokens,
            budget,
            sampling,
        } => {
            let id = scheduler
                .start_tokens(&tokens, budget, sampling)
                .map_err(code)?;
            sessions.insert(key, id);
            Ok(Reply::Unit)
        }
        Command::Restore { key, checkpoint } => {
            let id = scheduler.restore(&checkpoint).map_err(code)?;
            sessions.insert(key, id);
            Ok(Reply::Unit)
        }
        Command::Step(key) => Ok(Reply::Step(
            scheduler.step(find(sessions, key)?).map_err(code)?,
        )),
        Command::Tick => {
            let Some(tick) = scheduler.tick() else {
                return Ok(Reply::Tick(TextTick::default()));
            };
            let key = sessions
                .iter()
                .find(|(_, id)| **id == tick.sequence)
                .map(|(&key, _)| key)
                .ok_or(Code::Internal)?;
            let (result, token) = match tick.result {
                Ok(token) => (Code::Ok, token),
                Err(e) => (code(e), None),
            };
            Ok(Reply::Tick(TextTick {
                session: key,
                has_sequence: 1,
                has_token: u32::from(token.is_some()),
                token: token.unwrap_or(0),
                status: crate::status(tick.status),
                result,
            }))
        }
        Command::Usage => Ok(Reply::Usage(scheduler.usage().map_err(code)?)),
        Command::Cancel(key) => {
            scheduler.cancel(find(sessions, key)?).map_err(code)?;
            Ok(Reply::Unit)
        }
        Command::Release(key) => {
            scheduler.release(find(sessions, key)?).map_err(code)?;
            sessions.remove(&key);
            Ok(Reply::Unit)
        }
        Command::Status(key) => Ok(Reply::Status(
            scheduler
                .session(find(sessions, key)?)
                .map_err(code)?
                .status(),
        )),
        Command::Tokens(key) => Ok(Reply::Tokens(
            scheduler
                .session(find(sessions, key)?)
                .map_err(code)?
                .generated()
                .to_vec(),
        )),
        Command::Logits(key) => Ok(Reply::Logits(
            scheduler
                .session(find(sessions, key)?)
                .map_err(code)?
                .logits()
                .to_vec(),
        )),
        Command::Bytes(key) => Ok(Reply::Bytes(
            scheduler
                .session(find(sessions, key)?)
                .map_err(code)?
                .generated_bytes()
                .to_vec(),
        )),
        Command::Checkpoint(key) => Ok(Reply::Bytes(
            scheduler
                .session(find(sessions, key)?)
                .map_err(code)?
                .checkpoint()
                .map_err(code)?,
        )),
        Command::Shutdown => Err(Code::Internal),
    }
}
