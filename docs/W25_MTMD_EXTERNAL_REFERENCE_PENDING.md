# External full original image gate — adapter prepared, execution pending

The independent C++ adapter `tests/reference/mtmd_reference.cpp` is
written against MIT llama.cpp
[7b4e98e2c4df963fdcaed2dacd6cbd200a3d1ed1](https://github.com/ggml-org/llama.cpp/tree/7b4e98e2c4df963fdcaed2dacd6cbd200a3d1ed1).
Sources reviewed: `tools/mtmd/mtmd.cpp` Idefics3 delimiter/template and
chunk ordering; `mtmd-image.cpp` `mtmd_image_preprocessor_idefics3::preprocess`
maps original RGB into actual reference crops, resize and overview. Their
exact hashes and used C API headers are checked by the reproduction script.
No upstream source is copied into production.

Adapter generates one deterministic **original 512x512 RGB P6** image file
(not a synthetic embedding); uses upstream image decoder/preprocessor,
model-specific prompt tokenization and actual mmproj encoder, writes
bounded chunk type/count, real text IDs and actual encoded F32 vision
vectors, and decodes through independent actual llama.cpp text context.
Last-chunk full-vocab logits are emitted in `AXMTMD01`. Native example
`mtmd_reference` consumes same external prepared input (actual external
vision vectors and exact text IDs) and compares actual native decoder
logits. Optional `--full-vision` also computes independently native
image/vision projection from identical original file; this bounded square
fixture requires explicit identity resizing and exactly two identical
native tile/overview images, then compares each actual external image
chunk and full native vision-to-text output. Unexpected geometry, position
or token contract is a fail-fast error, not an implicit crop/substitution.
The initial tolerance is explicit (native F32 activation vs ggml Q8
activation quantization): actual external-embedding decoder rel-L2 <=
0.04/max-abs <=0.75 and matching top token, full independent vision rel-L2
<=0.06/max-abs <=1.25, full text rel-L2 <=0.06/max-abs <=1.0 and matching
top token. These proposed thresholds are not observed results and must
not be weakened to hide a real difference.

**Status at W25 checkpoint:** adapter C++17 `-Wall -Wextra -Werror
-fsyntax-only` against pinned headers passed, Rust example
`cargo check --locked -p aixr-compact-decoder --example mtmd_reference`
passed. Source build for pinned actual libmtmd/libllama in progress and
external executable run, independent projected embeddings/logits, and
full-size native image path are **NOT_RUN**. X07 remains PARTIAL.
The verified smaller actual checkpoint gate in
W25_VISION_MARKER_SPLICE.md is separate and is not this reference.

Reproduction:
```sh
# Pinned source checkout (or extract exact tarball from GitHub).
cmake -S "$LLAMA_CPP_HOME" -B "$LLAMA_CPP_HOME/build" \
  -DCMAKE_BUILD_TYPE=Release -DLLAMA_BUILD_MTMD=ON \
  -DLLAMA_BUILD_COMMON=OFF -DLLAMA_BUILD_TOOLS=OFF \
  -DLLAMA_BUILD_TESTS=OFF -DLLAMA_BUILD_EXAMPLES=OFF \
  -DLLAMA_BUILD_SERVER=OFF -DMTMD_VIDEO=OFF -DGGML_NATIVE=OFF
cmake --build "$LLAMA_CPP_HOME/build" --target mtmd -j2
export LLAMA_CPP_LIB="$LLAMA_CPP_HOME/build/bin"
# Set AIXR_SMOL_TEXT and AIXR_SMOL_VISION to the exact checkpoint paths
# described in W25_VISION_MARKER_SPLICE.md; hashes checked by runner.
crates/aixr-compact-decoder/tests/reference/run_mtmd_reference.sh
# Separate expensive complete native image-to-text reference:
crates/aixr-compact-decoder/tests/reference/run_mtmd_reference.sh --full-vision
```

## W26 actual external execution (partial; gate rejected)

Pinned llama.cpp MTMD and GGML were compiled from source, the exact source
hashes and both same-file checkpoint hashes verified, and the adapter
executed the original 512 × 512 RGB image on CPU. The external path
produced 128 actual 576-wide projected image vectors (two chunks), 138
total sequence positions and 49,280 finite logits. The C++ cursor must
initialize its in/out position to the current cursor; linker flag -lllama
correctly resolves libllama.so. Neither fix changes the model weights.

The native F32 activation decoder consumed the **actual** external text
IDs and vectors. All 49,280 logits were finite, but max-absolute error
1.3831574618816376 and relative L2 0.0895560259519061 exceeded the
predeclared 0.75 / 0.04 gate. This is a failed comparison, not parity.
A separate experimental Q8 activation projection policy (explicit
ties-to-even signed 32-element block quantization, independent exact-grid
and tie checks) was tested diagnostically and gave 1.3971276879310608 /
0.10111383291860325, also failing. It was not integrated. Do not infer the
root cause from the quantization experiment. The full independent native
original-image comparison did not run because the first decoder gate
failed. MODEL-X07 remains partial, notwithstanding the verified bounded
native crop gate and actual external original-image preparation.

Independent full native 512-pixel projection was subsequently executed.
The first 64 × 576 same-original values gave relative L2
0.02788082071529291 (within 0.06), but max absolute 1.5211639404296875
exceeded 1.25. This projection gate therefore also rejected, independently
of the decoder. No tolerance was changed. The upstream default and
controlled F32-KV/no-flash reference produced bit-identical five prepared
chunks; nevertheless their final logits differ by max 1.175706923007965,
relative L2 0.10330528859989009, with top token 1046 vs 198. Report these
as distinct numerical profiles, not proof that quantization alone caused
the native discrepancy. The adapter now explicitly selects F32 KV and
activation and disables text flash attention for the controlled comparison.

Controlled F32-KV/no-flash native text comparison completed on the same
actual prepared 128 vectors/138 positions: 49,280 finite logits, max
absolute 0.992332935333252 and relative L2 0.0652019218792971. Both remain
above 0.75/0.04; the matched cache policy improves the discrepancy but
does not close it. MODEL-X07 therefore remains explicitly PARTIAL.
