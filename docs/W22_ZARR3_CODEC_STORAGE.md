# Native Zarr3 metadata, codec and indexed shard paths

The `aixr_memory::zarr3` implementation reads and writes supported standard
numeric Zarr v3 metadata and regular chunk layout (`zarr.json`, default
`c/...` or dot separator paths). Fixed-size numeric and boolean logical bytes
are little-endian and row-major; dtype/fill, rank, shape, chunk geometry,
metadata lengths and explicit codec order are checked. Unknown operators,
metadata/codec fields, data types and storage transformers are rejected rather
than silently converted.

- Ordered optional transpose, mandatory bytes/endian, optional gzip,
  optional CRC32C. Permutations, endian and checksum have independent bitwise
  fixtures. Native RFC1951/1952 gzip encoder uses bounded LZ77 search and fixed
  Huffman or stored blocks; decoder supports stored, fixed and dynamic
  Huffman blocks with output bounds, RFC checksum/size, reserved block,
  malformed length/backreference validation. Gzip level controls bounded
  match-chain search; no external compressor runs at runtime.
- Sharding-indexed supports start/end index, endian, optional CRC32C, full
  multidimensional index order, individually compressed/transposed inner
  chunks, standard all-ones missing-chunk sentinel and fill. Index bounds,
  overlap, half-sentinel, malformed checksum, truncated payload and hard
  encoded/decoded budgets are validated before exposing data.
- `FilesystemArray` publishes individual standard chunk/shard files
  create-if-absent and reads a missing chunk as fill. Native file seeks read
  only a shard index and selected encoded chunk. The KV backend variant uses
  actual byte-range requests with one strong generation across index and
  payload (replacement mid-read fails, never mixes generations).

## Evidence

Run `cargo test --locked -p aixr-memory --test zarr3_native --test kv_native`.
Actual independent gzip tool gate:
`cargo test --locked -p aixr-memory --test zarr3_native actual_external_gzip_bidirectional -- --ignored --nocapture`.

- 35 native gzip roundtrips, stored/fixed, multiple sizes through 70001 and
  five levels; checksum/truncation and decompression-limit rejection;
  repetitive 65536 bytes compressed to 435 bytes.
- 36 bidirectional comparisons with actual system gzip, 18 independent
  dynamic-Huffman inputs, 3,638,034 decoded bytes exact. External executable
  is reference-only; it is not a runtime/build dependency.
- Independent transpose/endian/CRC32C byte stream; every single-byte flip
  rejected. Independent shard bytes in different physical chunk order, holes,
  unused gaps, big/little index endian and both index locations; invalid
  overlapping/range entries rejected even with recomputed valid checksum.
- Actual public Apache Sedona Testing v3 precipitation array (pinned
  e507cd5b594e2f2b8b4fda568b5ece478490c3dd), original zarr.json and eight
  stored files; 48 int16 scalars exact against generator shape/index formula.
  Original fixture source, license and checksums are included in
  `tests/fixtures/zarr3-sedona`. No generator Python code is run or copied.
- Actual filesystem plain and compressed shard layouts reopen and decode
  exact, missing chunks fill, duplicate publication rejected.
- Actual loopback HTTP shard object 8,345 encoded bytes: selected compressed
  subchunk transfers 260 index + 539 payload bytes (2 range requests), absent
  chunk reads only 260 index bytes (1 range request). No unrelated payload
  chunks are decompressed. Counts are HTTP body bytes, not socket overhead.
- Malformed and unsupported metadata, rank, fill and codec parameters fail
  before unbounded allocation.

This meets the bounded R22-ST02 requirements for this supported subset, not
all Zarr extensions or every data type. No general Blosc/Zstd, variable-length
strings, recursive sharding, floating complex, arbitrary storage transformer,
full Zarr group discovery, multi-member gzip or mutable whole-array
transaction is claimed. Standard metadata support uses pre-existing
workspace-pinned serde/serde_json; all compression, CRC, shard routing and
tensor-byte transformations are implemented directly in Rust. The cloud
host's older GDAL 3.10.3 Zarr reader rejected even the public fixture's
standard `bytes` codec; no GDAL parity claim.

Primary specifications: [Zarr core v3](https://zarr-specs.readthedocs.io/en/latest/v3/core/),
[bytes](https://zarr-specs.readthedocs.io/en/latest/v3/codecs/bytes/),
[transpose](https://zarr-specs.readthedocs.io/en/latest/v3/codecs/transpose/),
[gzip](https://zarr-specs.readthedocs.io/en/latest/v3/codecs/gzip/),
[CRC32C](https://zarr-specs.readthedocs.io/en/latest/v3/codecs/crc32c/),
[sharding-indexed](https://zarr-specs.readthedocs.io/en/latest/v3/codecs/sharding-indexed/),
[RFC1951](https://www.rfc-editor.org/rfc/rfc1951),
[RFC1952](https://www.rfc-editor.org/rfc/rfc1952).
