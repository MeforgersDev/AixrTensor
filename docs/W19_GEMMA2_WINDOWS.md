# Native Gemma2 sliding windows and per-layer geometry qualification

This follow-up extends the W19 advanced profile; the prior checkpoint
`W19_ADVANCED_MODELS.md` remains a historical record of its 12 fixtures.
Source pin MIT llama.cpp
`7b4e98e2c4df963fdcaed2dacd6cbd200a3d1ed1`, actual read of
`src/models/gemma2.cpp:3–29,35–58,68–178` architecture hyperparameters,
tensor declarations, embedding scale, pre/post RMS, softcaps and GEGLU;
`src/llama-model.cpp:3947–3953` `load_swa_pattern`;
`src/llama-hparams.cpp:8–20` pattern and `src/llama-hparams.h:587–592`
standard SWA mask; `src/llama-graph.cpp:3591–3598` softcap before masked
softmax; `src/llama-kv-cache.cpp:1512–1524` row interval. No implementation
copied.

The same native model descriptor now represents a per-layer optional
attention window loaded via explicit layer-array pattern or the reference
scalar repeating pattern. Gemma2 accepts separate normal/SWA RoPE frequency
bases, tied output, explicit attention and final softcap, embedding width
scaling, attention pre/post RMS, FFN pre/post RMS and native GEGLU. Standard
unsupported metadata rejects; non-Gemma2 models cannot silently activate
Gemma2 window or softcap semantics. The 46-layer reference's attention
scale convention (embedding width divided by query heads) is distinguished
from head-width scaling, but no actual 27B model is claimed.

The native attention range is `max(0, position + 1 - window)..=position`,
so masked terms are not computed. Work admission and actual dispatch
statistics account for exactly that range. Full K/V pages are still
retained to support rewind/fork/prefix with exact old positions; this is
a real arithmetic/work saving, **not** a claim of lower retained cache
bytes or physical GPU sliding-window dispatch. Native F32 approximate
GELU is default; an explicit `with_gemma_fp16_gelu` /
`--gemma-fp16-gelu` policy reproduces pinned GGML CPU's half-rounded GELU
evaluation and changes model identity. It is not silently used in the
default accurate F32 model.

Actual reference evidence:

- Two independently generated Gemma2 three-layer fixtures with context
  32, width 16, vocab 11, window 4 and different SWA/global bases.
  One alternating scalar pattern and one explicit [global, SWA, SWA]
  array. Native full/step and independent F64 full causal oracle at every
  context position; explicit native half-GELU compatibility uses a
  separately calculated half-rounding oracle.
- **704 actual same-file Gemma2 logits** against pinned llama.cpp full
  and step, maximum native-reference absolute error
  **4.284083843231e-8** (predeclared 4e-6).
  Default F32 native oracle max 5.075708031654e-8; explicit half
  compatibility independently checked max 3.725290298462e-8.
  All 14 combined actual advanced fixtures **4,928 logits**, max
  4.470348358154e-8.
- 12-token default native unit profile total 1,848 scalar logits across
  14 fixtures. Exact native incremental/full/rewind retained.
- Explicit window vs same-weight all-global native comparison:
  55,680 vs 57,984 actual dot terms, expected saved 2,304 from the
  mathematical interval lengths. The two models differ after the
  four-token boundary; exact restricted budget admits windowed execution
  and refuses full-global without changing state. Both use full typed KV
  storage for exact rewind.

**M06** now has bounded real heterogeneous Deci query/KV widths, head and
FFN arrays, native cache byte checks, plus actual Gemma2 per-layer window
pattern overrides and separate RoPE base/softcap. **M07** now adds actual
full context parity for native Gemma2 alternating/window semantics to
already qualified Qwen2/Qwen3/Gemma1 and the new Qwen2MoE/Deci/Phi3
profiles. The two frozen acceptance gates are satisfied for these bounded
supported profiles; no arbitrary other architecture, zero-attention Deci,
varying residual widths for models without a schema, other window modes,
general recurrent/vision, 27B actual checkpoint, physical GPU or full
framework parity is inferred. These unresolved broader structures are
enumerated separately in remaining model and MX gap rows.

Reproduce with the same independent native tests and
`bash crates/aixr-compact-decoder/tests/reference/run_advanced_reference.sh`
using the exact separately built pinned CPU reference.
