# W23 R22-DEP02 bounded trusted ONNX custom-domain registry

`CustomRegistry` accepts caller-owned native `aixr_typed_graph::Graph` rules
and validates their shape, dtype and pure floating primitive body before
allocating a generation. Keys include domain, operator, overload and
exact custom-domain opset version. Registration replacement revokes
the older generation; foreign and stale handles cannot authorize new
imports. Failed replacement leaves the prior rule intact. Imported models
are immutable snapshots of their admitted native rule; explicit revoke
prevents subsequent import, not execution of an already imported graph.

`registry.import(model_bytes, explicit_handles)` rejects arbitrary
custom operators, ambiguous/duplicate schema grants, undeclared domains,
unknown attributes, dynamic or missing concrete declaration signatures,
and any model-supplied local FunctionProto definitions. It checks every
custom call's declared input/output dtype and shape against the admitted
native rule. Native graph primitive operations are translated to bounded
local FunctionProto bodies and hygienically specialized using the existing
strict importer; output declarations remain validated by the native
typed graph. No external code or plugin file is loaded. The graph is
validated through native typed execution both independently and as an
ONNX custom invocation.

Current supported body is deliberately narrow: floating Add, Sub,
Mul, Div, Min, Max, native unary operations, and MatMul, without constant
inputs, checked effects or custom attributes. Default-domain opsets
13–17. Static tensor declarations; no custom plugin ABI, no arbitrary
native C registration, no dynamic shape rules or physical GPU acceptance.
Actual C custom operator same-model ORT parity remains a distinct
outstanding acceptance gate. This is a bounded partial implementation
of R22-DEP02 rather than a claim of full ORT custom-op support.
