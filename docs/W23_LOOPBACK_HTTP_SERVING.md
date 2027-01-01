# W23 native loopback serving (MODEL-X09)

This implements a deliberately bounded subset of an OpenAI-compatible HTTP
service over the existing native text-session Engine. One preloaded model,
one fresh session per connection, no external model service or Python.
Run:

    AIXR_HTTP_BEARER='a-local-secret-at-least-16-characters' \
      cargo run -p aixr-text-session --bin aixr-http -- \
      /path/to/model.gguf custom 127.0.0.1:8080 local-model none

Choose a supported explicit GGUF family and closed chat template for chat
requests. The service refuses non-loopback addresses and requires a bearer
secret. It uses HTTP/1.1 POST, JSON and exact Content-Length; rejects duplicate
framing, transfer encoding, oversized headers/body, unknown fields, unknown
model and unsupported generation settings. Only greedy n=1 is supported.
It performs genuine token-by-token generation for SSE, handles UTF-8 fragments
across tokens, and emits a terminal finish reason and [DONE]. Full text endpoint
returns usage counts. Chat uses the existing validated named template/role
grammar and rejects user injection of control markers.

There is no TLS, public interface, browser CORS, arbitrary tool support, model
router, batching, or OpenAI API blanket compatibility. Clients must not expose
this service through a reverse proxy without independent perimeter protection.
Serial connection handling caps concurrent generation to one. Each connection
has a total deadline, header/body/output budgets, and existing native model
work/cache limits. The timeout is checked between decode steps (not a preemptive
interrupt inside a single model kernel or prefill). SSE write failure drops
the session; disconnected non-stream requests are bounded but are not
preemptively cancelled while decoding. All state is dropped after the request,
not queued in a background worker.
