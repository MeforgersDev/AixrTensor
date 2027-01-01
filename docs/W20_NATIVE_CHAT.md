# Native canonical chat framing (MX05)

Pinned llama.cpp MIT `7b4e98e2c4df963fdcaed2dacd6cbd200a3d1ed1`:
`src/llama-chat.cpp` SHA-256
`0029616465e6d641c1e75a0e0e6e132f3ea6177593735d7f16c89e7edfbbe9a8`,
`llm_chat_detect_template` (89), `llm_chat_apply_template` (244), and
public native C `llama_chat_apply_template`. MIT LICENSE SHA-256
`94f29bbed6a22c35b992c5c6ebf0e7c92f13b836b90f36f461c9cf2f0f1d010d`.

Aixr implements an independent finite grammar in
`aixr-text-runtime::chat::ChatTemplate`. Six explicit canonical names:
chatml, phi3, phi4, zephyr, llama3, gemma. Typed system/user/assistant/tool
roles and assistant prefix, ASCII boundary trim where specified,
Gemma system merged into user and assistant->model. Tool content is
literal text (no tool invocation or arbitrary JSON/Jinja interpretation);
Gemma rejects tool role. Unknown template/role names, role order,
embedded NUL or framing delimiters and over-budget content/prompt/token
counts reject. The actual tokenizer additionally rejects any known
special token in user/tool/history content before combined recognition;
the code does not execute embedded templates from model metadata.
BOS/EOS insertion is an explicit caller choice. Named framing and
tokenization are separate from model-specific generation policies.

## Actual native same-input reference

```sh
LLAMA_SOURCE=<pinned-native-source> LLAMA_LIB_DIR=<native-bin-dir> \
bash crates/aixr-text-runtime/tests/reference/run_chat_reference.sh \
  <pinned-native-source>/models/ggml-vocab-llama-bpe.gguf \
  <pinned-native-source>/models/ggml-vocab-qwen2.gguf
```

Independent native C invokes actual upstream chat framing and tokenizer.
Same 120 structured corpus cases per vocabulary, six templates, 20
histories each, with/without system and tool, completed or generation
prefix, punctuation, whitespace, Unicode Turkish/Chinese/emoji,
combining marks and literal braces. Actual byte-exact formatted prompts
and ordered token IDs:

| Vocabulary | Prompt bytes (120 prompts) | Exact IDs (240 sequences) |
|---|---:|---:|
| Native generated SPM fixture | 13,310 | 26,212 |
| Native generated Llama3 BPE fixture | 13,310 | 25,540 |
| Actual pinned Llama BPE vocabulary | 13,310 | 9,444 |
| Actual pinned Qwen2 vocabulary | 13,310 | 8,836 |
| Total | 53,240 (480 prompts) | 70,032 (960 sequences) |

Three native Rust conformance tests independently verify exact canonical
prompt strings, all supported role delimiters, unknown template detection,
invalid role sequences, strict byte/token caps, and a constructed byte
vocabulary in which native frame IDs remain distinct and untrusted
special content is rejected. Strict Clippy passed. This is bounded
template parity, not general Jinja execution or all model-family
generation/tool support.
