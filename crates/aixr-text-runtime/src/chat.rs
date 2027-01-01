//! Deterministic native chat framing. This is a closed grammar of named
//! templates, not a Jinja interpreter. Never execute strings in model metadata.
use aixr_tokenizer::{EncodeSpecial, TokenId, Tokenizer};

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ChatTemplate {
    ChatMl,
    Phi3,
    Phi4,
    Zephyr,
    Llama3,
    Gemma,
}
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Role {
    System,
    User,
    Assistant,
    Tool,
}
impl Role {
    fn label(self) -> &'static str {
        match self {
            Self::System => "system",
            Self::User => "user",
            Self::Assistant => "assistant",
            Self::Tool => "tool",
        }
    }
    pub fn parse(value: &str) -> Result<Self, ChatError> {
        match value {
            "system" => Ok(Self::System),
            "user" => Ok(Self::User),
            "assistant" => Ok(Self::Assistant),
            "tool" => Ok(Self::Tool),
            _ => Err(ChatError::UnknownRole),
        }
    }
}
#[derive(Debug, Clone, Copy)]
pub struct ChatMessage<'a> {
    pub role: Role,
    pub content: &'a str,
}
#[derive(Debug, Clone, Copy)]
pub struct ChatLimits {
    pub max_messages: usize,
    pub max_content_bytes: usize,
    pub max_prompt_bytes: usize,
    pub max_prompt_tokens: usize,
}
impl Default for ChatLimits {
    fn default() -> Self {
        Self {
            max_messages: 512,
            max_content_bytes: 256 * 1024,
            max_prompt_bytes: 1024 * 1024,
            max_prompt_tokens: 128 * 1024,
        }
    }
}
#[derive(Debug)]
pub enum ChatError {
    UnknownTemplate,
    UnknownRole,
    Order,
    UnsupportedRole,
    Delimiter,
    Limit,
    Allocation,
    Tokenizer(aixr_tokenizer::Error),
}
impl std::fmt::Display for ChatError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "chat framing: {self:?}")
    }
}
impl std::error::Error for ChatError {}
impl From<aixr_tokenizer::Error> for ChatError {
    fn from(value: aixr_tokenizer::Error) -> Self {
        Self::Tokenizer(value)
    }
}

impl ChatTemplate {
    /// Resolve only an explicit, canonical name; arbitrary strings,
    /// including snippets containing recognized delimiters, fail closed.
    pub fn resolve(name: &str) -> Result<Self, ChatError> {
        match name {
            "chatml" => Ok(Self::ChatMl),
            "phi3" => Ok(Self::Phi3),
            "phi4" => Ok(Self::Phi4),
            "zephyr" => Ok(Self::Zephyr),
            "llama3" => Ok(Self::Llama3),
            "gemma" => Ok(Self::Gemma),
            _ => Err(ChatError::UnknownTemplate),
        }
    }
    pub const fn name(self) -> &'static str {
        match self {
            Self::ChatMl => "chatml",
            Self::Phi3 => "phi3",
            Self::Phi4 => "phi4",
            Self::Zephyr => "zephyr",
            Self::Llama3 => "llama3",
            Self::Gemma => "gemma",
        }
    }
    fn markers(self) -> &'static [&'static str] {
        match self {
            Self::ChatMl => &["<|im_start|>", "<|im_end|>"],
            Self::Phi3 => &[
                "<|system|>",
                "<|user|>",
                "<|assistant|>",
                "<|tool|>",
                "<|end|>",
            ],
            Self::Phi4 => &["<|im_start|>", "<|im_sep|>", "<|im_end|>"],
            Self::Zephyr => &[
                "<|system|>",
                "<|user|>",
                "<|assistant|>",
                "<|tool|>",
                "<|endoftext|>",
            ],
            Self::Llama3 => &[
                "<|start_header_id|>",
                "<|end_header_id|>",
                "<|eot_id|>",
                "<|begin_of_text|>",
                "<|end_of_text|>",
            ],
            Self::Gemma => &["<start_of_turn>", "<end_of_turn>"],
        }
    }
    fn trim(self, content: &str) -> &str {
        if matches!(self, Self::Llama3 | Self::Gemma) {
            content.trim_matches(|c: char| matches!(c, ' ' | '\t' | '\n' | '\r' | '\x0b' | '\x0c'))
        } else {
            content
        }
    }
    fn start(self, out: &mut Bounded, role: Role) -> Result<(), ChatError> {
        let label = role.label();
        match self {
            Self::ChatMl => out.push(&["<|im_start|>", label, "\n"]),
            Self::Phi4 => out.push(&["<|im_start|>", label, "<|im_sep|>"]),
            Self::Phi3 | Self::Zephyr => out.push(&["<|", label, "|>\n"]),
            Self::Llama3 => out.push(&["<|start_header_id|>", label, "<|end_header_id|>\n\n"]),
            Self::Gemma => out.push(&[
                "<start_of_turn>",
                if role == Role::Assistant {
                    "model"
                } else {
                    label
                },
                "\n",
            ]),
        }
    }
    fn end(self, out: &mut Bounded) -> Result<(), ChatError> {
        out.push(&[match self {
            Self::ChatMl => "<|im_end|>\n",
            Self::Phi4 => "<|im_end|>",
            Self::Phi3 => "<|end|>\n",
            Self::Zephyr => "<|endoftext|>\n",
            Self::Llama3 => "<|eot_id|>",
            Self::Gemma => "<end_of_turn>\n",
        }])
    }
    pub fn render(
        self,
        messages: &[ChatMessage<'_>],
        add_assistant: bool,
        limits: ChatLimits,
    ) -> Result<String, ChatError> {
        if messages.len() > limits.max_messages
            || messages.is_empty()
            || limits.max_prompt_bytes == 0
        {
            return Err(ChatError::Limit);
        }
        let mut content_bytes = 0usize;
        let mut last = None;
        for message in messages {
            content_bytes = content_bytes
                .checked_add(message.content.len())
                .ok_or(ChatError::Limit)?;
            if content_bytes > limits.max_content_bytes {
                return Err(ChatError::Limit);
            }
            if message.content.contains('\0')
                || self.markers().iter().any(|m| message.content.contains(m))
            {
                return Err(ChatError::Delimiter);
            }
            if self == Self::Gemma && message.role == Role::Tool {
                return Err(ChatError::UnsupportedRole);
            }
            let valid = match message.role {
                Role::System => last.is_none(),
                Role::User => matches!(
                    last,
                    None | Some(Role::System | Role::Assistant | Role::Tool)
                ),
                Role::Assistant => matches!(last, Some(Role::User | Role::Tool)),
                Role::Tool => matches!(last, Some(Role::Assistant | Role::Tool)),
            };
            if !valid {
                return Err(ChatError::Order);
            }
            last = Some(message.role);
        }
        if last == Some(Role::System)
            || (add_assistant && !matches!(last, Some(Role::User | Role::Tool)))
        {
            return Err(ChatError::Order);
        }
        let mut output = Bounded {
            value: String::new(),
            limit: limits.max_prompt_bytes,
        };
        let mut gemma_system = None;
        for message in messages {
            let content = self.trim(message.content);
            if self == Self::Gemma && message.role == Role::System {
                gemma_system = Some(content);
                continue;
            }
            self.start(&mut output, message.role)?;
            if let Some(system) = gemma_system.take() {
                if !system.is_empty() {
                    output.push(&[system, "\n\n"])?;
                }
            }
            output.push(&[content])?;
            self.end(&mut output)?;
        }
        if add_assistant {
            self.start(&mut output, Role::Assistant)?;
        }
        Ok(output.value)
    }
    /// Content is independently checked against the actual tokenizer special
    /// vocabulary. Templates cannot grant untrusted content role delimiters
    /// or extra BOS/EOS/control tokens. BOS insertion is caller explicit.
    pub fn render_tokens(
        self,
        tokenizer: &Tokenizer,
        messages: &[ChatMessage<'_>],
        add_assistant: bool,
        model_specials: bool,
        limits: ChatLimits,
    ) -> Result<ChatPrompt, ChatError> {
        let formatted = self.render(messages, add_assistant, limits)?;
        for message in messages {
            tokenizer.encode(message.content, EncodeSpecial::Reject)?;
        }
        let token_ids = if model_specials {
            tokenizer.encode_with_model_specials(&formatted, EncodeSpecial::Recognize)?
        } else {
            tokenizer.encode(&formatted, EncodeSpecial::Recognize)?
        };
        if token_ids.len() > limits.max_prompt_tokens {
            return Err(ChatError::Limit);
        }
        Ok(ChatPrompt {
            formatted,
            token_ids,
        })
    }
}
#[derive(Debug)]
pub struct ChatPrompt {
    pub formatted: String,
    pub token_ids: Vec<TokenId>,
}
struct Bounded {
    value: String,
    limit: usize,
}
impl Bounded {
    fn push(&mut self, parts: &[&str]) -> Result<(), ChatError> {
        let size = parts.iter().try_fold(0usize, |n, p| {
            n.checked_add(p.len()).ok_or(ChatError::Limit)
        })?;
        if self.value.len().checked_add(size).ok_or(ChatError::Limit)? > self.limit {
            return Err(ChatError::Limit);
        }
        self.value
            .try_reserve(size)
            .map_err(|_| ChatError::Allocation)?;
        for part in parts {
            self.value.push_str(part);
        }
        Ok(())
    }
}
