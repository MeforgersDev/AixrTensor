# W23 ONNX secure external tensors and local function specialization

## A21-ONX10: bounded secure Linux external tensors

`aixr_onnx::load_typed_external(root, relative_model, limits, external_limits)`
is opt-in and resolves model-relative locations beneath a caller-trusted root
descriptor. The ordinary byte-only API stays closed to filesystem reads.
The Linux implementation opens each path component with `openat`,
`O_NOFOLLOW`, and `O_DIRECTORY` on intermediate components; final regular
files must have one link, and nonblocking open prevents FIFO hangs.
Absolute paths, empty/dot/dot-dot components, Windows-style drive paths,
symlinks, hardlink aliases, duplicate or unknown metadata, mixed inline
storage, unsupported checksums, invalid decimal offsets/lengths, and out
of bounds ranges are rejected. Declared tensor shape and dtype determine
the exact admitted byte length. The loader checks aggregate external
bytes/tensor count before reading, file identity and metadata before and
after reads, repeated file identity across references, and serialized
model size. External bytes then pass through the existing strict typed
importer and execution pipeline. No plugin is loaded. Linux only; other
platforms reject explicitly. Root paths are trusted caller inputs, and
concurrent malicious modifications after completed reads do not alter
the private copied tensor snapshot. Checksum validation and native
same-file ONNX Runtime comparison remain separate gates.

## A-C10: bounded model-local FunctionProto inliner

`aixr_onnx::import_typed_functions(bytes, limits)` resolves only explicitly
declared model-local function keys (domain/name/overload), with exact model
and function opset versions; no custom executable or plugin interface.
Primitive function bodies and nested function invocations are specialized
into native validated graph nodes. Function intermediates are renamed
hygienically against graph identifiers; function SSA definitions and
output bindings are checked independently. Required and default primitive
attributes are mapped at callsite, reference attributes type-checked,
recursion/depth and expanded node/edge/file limits enforced. The normal typed
importer subsequently validates shape, dtype and supported primitive semantics.

Reference: pinned ONNX v1.17.0 FunctionProto schema
(https://github.com/onnx/onnx/blob/v1.17.0/onnx/onnx.proto).
Graph-valued function attributes, arbitrary function-local value_info,
metadata fields and optional formal ports are explicitly outside the
implemented profile; exact ONNX Runtime comparison is deferred. This is
not unrestricted ONNX function compatibility.
