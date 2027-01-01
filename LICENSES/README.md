# Licensing

The AixrTensor project as distributed in this version, including its native
Rust crates, owned shader sources, build scripts, tests, and documentation,
is licensed under **AGPL-3.0-only**. See the root LICENSE.

The previous MIT notice is retained verbatim in MIT-legacy.txt, including
the original Meforgers copyright notice and permission grant. Earlier
publicly distributed MIT copies retain those permissions; no prior license
grant is revoked by the change to the combined project.

Third-party components are not relicensed by this notice. Preserve the
licenses and attribution supplied with each component, including:
- DLPack ABI material: crates/aixr-dlpack/LICENSE-DLPACK and NOTICE-DLPACK.
- Fixed compact decoder numerical compatibility coefficients: crates/aixr-compact-decoder/LICENSE-GGML-REFERENCE (pinned GGML, Arm optimized routine attribution in source).
- GGUF wire format numerical constants: crates/aixr-gguf/src/wire/LICENSE
  and NOTICE.
- Apache Sedona Zarr fixture: crates/aixr-memory/tests/fixtures/zarr3-sedona/LICENSE.
- Cargo dependencies: the license for each separately distributed dependency
  remains its upstream license; see Cargo.lock and upstream package notices.
- Independently downloaded reference executables, source, and checkpoints
  retain their own respective licenses and are not bundled in the library.

The public source repository is https://github.com/MeforgersDev/AixrTensor.
Distributors of binary releases and operators of modified, network-interactive
versions should make the corresponding source for the precise version
available as required by the applicable AGPL terms. A link to an unrelated
release or an unmodified upstream version is not a substitute for the actual
corresponding source.

Package SPDX expressions for the DLPack, GGUF and memory crates also
identify the licenses of bundled declarations, numeric constants or test
fixtures. The owned implementations in those crates are AGPL-3.0-only.
Any separately published crate or binary must include the relevant license
texts and notices and provide its actual corresponding source.

The Zarr zstd implementation depends on ruzstd 0.9.1 and its twox-hash
2.1.5 checksum dependency, both MIT licensed. Their upstream license
notices must accompany redistributed dependency source or binaries.
