use aixr_memory::zarr3::*;
use serde_json::{json, Value};
use std::{
    fs,
    io::Cursor,
    path::PathBuf,
    sync::atomic::{AtomicU64, Ordering},
};
static NEXT: AtomicU64 = AtomicU64::new(0);
struct Temp(PathBuf);
impl Temp {
    fn new() -> Self {
        let p = std::env::temp_dir().join(format!(
            "aixr-zarr-{}-{}",
            std::process::id(),
            NEXT.fetch_add(1, Ordering::Relaxed)
        ));
        fs::create_dir(&p).unwrap();
        Self(p)
    }
}
impl Drop for Temp {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.0);
    }
}
fn raw(shape: &[usize], chunk: &[usize], dtype: &str, fill: Value, codecs: Value) -> Value {
    json!({"zarr_format":3,"node_type":"array","shape":shape,"data_type":dtype,
        "chunk_grid":{"name":"regular","configuration":{"chunk_shape":chunk}},
        "chunk_key_encoding":{"name":"default","configuration":{"separator":"/"}},
        "fill_value":fill,"codecs":codecs,"attributes":{"fixture":"independent"}})
}
fn parse(v: &Value) -> ArrayMetadata {
    ArrayMetadata::from_json(&serde_json::to_vec(v).unwrap(), Limits::default()).unwrap()
}
fn bytes(endian: &str) -> Value {
    json!({"name":"bytes","configuration":{"endian":endian}})
}
fn crc() -> Value {
    json!({"name":"crc32c"})
}
fn gzip(level: u8) -> Value {
    json!({"name":"gzip","configuration":{"level":level}})
}
fn gzip_meta(n: usize, level: u8) -> ArrayMetadata {
    parse(&raw(
        &[n],
        &[n],
        "uint8",
        json!(0),
        json!([bytes("little"), gzip(level)]),
    ))
}
fn sharded(location: &str, index_endian: &str, compressed: bool) -> ArrayMetadata {
    let inner = if compressed {
        json!([{"name":"transpose","configuration":{"order":[1,0]}},bytes("big"),gzip(4),crc()])
    } else {
        json!([bytes("little")])
    };
    parse(&raw(
        &[64, 64],
        &[8, 8],
        "uint16",
        json!(0x1234),
        json!([{"name":"sharding_indexed","configuration":{
            "chunk_shape":[4,4],"codecs":inner,"index_codecs":[bytes(index_endian),crc()],"index_location":location}}]),
    ))
}
fn reverse_crc32c(data: &[u8]) -> u32 {
    // Independent normal-order implementation; known standard check below.
    let mut crc = u32::MAX;
    for &b in data {
        crc ^= (b.reverse_bits() as u32) << 24;
        for _ in 0..8 {
            crc = if crc & 0x80000000 != 0 {
                crc << 1 ^ 0x1edc6f41
            } else {
                crc << 1
            };
        }
    }
    !crc.reverse_bits()
}
#[test]
fn independent_transpose_endian_and_crc_exact() {
    let meta = parse(&raw(
        &[2, 3, 4],
        &[2, 3, 4],
        "int16",
        json!(-7),
        json!([{"name":"transpose","configuration":{"order":[2,0,1]}},bytes("big"),crc()]),
    ));
    let original = (0..24).map(|i| i as i16 * 19 - 222).collect::<Vec<_>>();
    let logical = original
        .iter()
        .flat_map(|v| v.to_le_bytes())
        .collect::<Vec<_>>();
    let mut expected = Vec::new();
    for c in 0..4 {
        for a in 0..2 {
            for b in 0..3 {
                expected.extend_from_slice(&original[(a * 3 + b) * 4 + c].to_be_bytes());
            }
        }
    }
    assert_eq!(reverse_crc32c(b"123456789"), 0xe3069283);
    expected.extend_from_slice(&reverse_crc32c(&expected).to_le_bytes());
    assert_eq!(meta.encode_chunk(&logical).unwrap(), expected);
    assert_eq!(meta.decode_chunk(&expected).unwrap(), logical);
    let metadata = meta.to_json().unwrap();
    assert_eq!(
        ArrayMetadata::from_json(&metadata, Limits::default())
            .unwrap()
            .decode_chunk(&expected)
            .unwrap(),
        logical
    );
    for i in 0..expected.len() {
        let mut corrupt = expected.clone();
        corrupt[i] ^= 1;
        assert!(meta.decode_chunk(&corrupt).is_err());
    }
}
#[test]
fn gzip_roundtrip_levels_and_malformed_limits() {
    let mut rand = 0x729b3a63u64;
    for length in [1, 3, 258, 4096, 32769, 65536, 70001] {
        for level in [0, 1, 3, 6, 9] {
            let data = (0..length)
                .map(|i| {
                    rand = rand.wrapping_mul(6364136223846793005).wrapping_add(1);
                    if i % 71 < 57 {
                        (i % 9) as u8
                    } else {
                        (rand >> 32) as u8
                    }
                })
                .collect::<Vec<_>>();
            let meta = gzip_meta(length, level);
            let packed = meta.encode_chunk(&data).unwrap();
            assert_eq!(meta.decode_chunk(&packed).unwrap(), data);
            if level == 0 {
                assert_eq!((packed[10] >> 1) & 3, 0);
            }
            let mut damaged = packed.clone();
            *damaged.last_mut().unwrap() ^= 1;
            assert!(meta.decode_chunk(&damaged).is_err());
            assert!(meta.decode_chunk(&packed[..packed.len() - 1]).is_err());
        }
    }
    let large = gzip_meta(65536, 9).encode_chunk(&vec![42; 65536]).unwrap();
    assert!(large.len() < 2000);
    assert!(matches!(
        gzip_meta(4, 9).decode_chunk(&large),
        Err(Error::Limit("gzip decoded bytes"))
    ));
    println!("35 native gzip roundtrips, stored/fixed, truncated/checksum rejection; repetitive 65536 encoded {}",large.len());
}
#[test]
#[ignore = "actual independent gzip CLI; set AIXR_GZIP or use gzip on PATH"]
fn actual_external_gzip_bidirectional() {
    let tmp = Temp::new();
    let gzip_bin = std::env::var_os("AIXR_GZIP").unwrap_or_else(|| "gzip".into());
    let mut dynamic = 0;
    let mut scalars = 0;
    for n in [17usize, 1024, 70001, 131071] {
        for pattern in 0..3 {
            let data = (0..n)
                .map(|i| match pattern {
                    0 => (i % 3) as u8,
                    1 => (i.wrapping_mul(i * 7 + 1) % 251) as u8,
                    _ => ((i as u64).wrapping_mul(0x9e3779b97f4a7c15) >> 32) as u8,
                })
                .collect::<Vec<_>>();
            fs::write(tmp.0.join("input"), &data).unwrap();
            for level in [1, 6, 9] {
                let external = std::process::Command::new(&gzip_bin)
                    .args(["-n", "-c", &format!("-{level}")])
                    .arg(tmp.0.join("input"))
                    .output()
                    .unwrap();
                assert!(external.status.success());
                if (external.stdout[10] >> 1) & 3 == 2 {
                    dynamic += 1;
                }
                let meta = gzip_meta(n, level);
                assert_eq!(meta.decode_chunk(&external.stdout).unwrap(), data);
                let ours = meta.encode_chunk(&data).unwrap();
                fs::write(tmp.0.join("ours.gz"), &ours).unwrap();
                let decoded = std::process::Command::new(&gzip_bin)
                    .arg("-dc")
                    .arg(tmp.0.join("ours.gz"))
                    .output()
                    .unwrap();
                assert!(decoded.status.success());
                assert_eq!(decoded.stdout, data);
                scalars += n * 2;
            }
        }
    }
    assert!(dynamic > 0);
    println!("36 bidirectional actual system gzip cases, {dynamic} independent dynamic Huffman inputs, {scalars} exact decoded bytes");
}
#[test]
fn independent_shard_index_start_end_big_little_and_sparse() {
    let chunks = (0..4)
        .map(|i| {
            (0..16u16)
                .flat_map(|j| (j + i * 200).to_le_bytes())
                .collect::<Vec<_>>()
        })
        .collect::<Vec<_>>();
    for location in ["start", "end"] {
        for endian in ["little", "big"] {
            let meta = sharded(location, endian, false);
            let codec = meta.shard_codec().unwrap();
            assert_eq!(codec.grid_shape(), &[2, 2]);
            assert_eq!(codec.inner_index(&[1, 0]).unwrap(), 2);
            let index_size = 68;
            let mut payload = Vec::new();
            // Deliberately different physical order and unused bytes.
            payload.extend_from_slice(&chunks[3]);
            payload.extend_from_slice(&[0x55; 7]);
            payload.extend_from_slice(&chunks[0]);
            payload.extend_from_slice(&chunks[2]);
            let base = if location == "start" { index_size } else { 0 };
            let spans = [
                (base + 39, 32),
                (u64::MAX, u64::MAX),
                (base + 71, 32),
                (base, 32),
            ];
            let mut index = Vec::new();
            for (offset, len) in spans {
                for n in [offset, len] {
                    if endian == "little" {
                        index.extend_from_slice(&n.to_le_bytes());
                    } else {
                        index.extend_from_slice(&n.to_be_bytes());
                    }
                }
            }
            index.extend_from_slice(&reverse_crc32c(&index).to_le_bytes());
            let mut independent = Vec::new();
            if location == "start" {
                independent.extend_from_slice(&index);
                independent.extend_from_slice(&payload);
            } else {
                independent.extend_from_slice(&payload);
                independent.extend_from_slice(&index);
            }
            for i in [0, 2, 3] {
                let result = codec.decode_inner(&independent, i).unwrap();
                assert_eq!(result.bytes, chunks[i]);
                assert_eq!(result.payload_bytes, 32);
                assert_eq!(result.index_bytes, 68);
            }
            let absent = codec.decode_inner(&independent, 1).unwrap();
            assert!(!absent.present);
            assert_eq!(absent.payload_bytes, 0);
            assert_eq!(absent.bytes, 0x1234u16.to_le_bytes().repeat(16));
            let encoded = codec
                .encode(&[Some(&chunks[0]), None, Some(&chunks[2]), Some(&chunks[3])])
                .unwrap();
            for i in 0..4 {
                assert_eq!(
                    codec
                        .read_inner_file(&mut Cursor::new(&encoded), i)
                        .unwrap(),
                    codec.decode_inner(&independent, i).unwrap()
                );
            }
            let index_start = if location == "start" {
                0
            } else {
                independent.len() - index_size as usize
            };
            let mut bad = independent.clone();
            bad[index_start] ^= 1;
            assert!(codec.decode_inner(&bad, 0).is_err());
            // Recompute checksum after introducing overlap; structural validation
            // must reject even a well-checksummed malicious range.
            let mut bad = independent.clone();
            let original = bad[index_start..index_start + 16].to_vec();
            bad[index_start + 32..index_start + 48].copy_from_slice(&original);
            let crc = reverse_crc32c(&bad[index_start..index_start + 64]);
            bad[index_start + 64..index_start + 68].copy_from_slice(&crc.to_le_bytes());
            assert!(codec.decode_inner(&bad, 3).is_err());
            // Index offset points into the index itself.
            let mut bad = independent.clone();
            let n = index_start as u64;
            let b = if endian == "little" {
                n.to_le_bytes()
            } else {
                n.to_be_bytes()
            };
            bad[index_start..index_start + 8].copy_from_slice(&b);
            let crc = reverse_crc32c(&bad[index_start..index_start + 64]);
            bad[index_start + 64..index_start + 68].copy_from_slice(&crc.to_le_bytes());
            assert!(codec.decode_inner(&bad, 0).is_err());
        }
    }
}
#[test]
fn actual_filesystem_standard_layout_and_sparse_compressed_shards() {
    let tmp = Temp::new();
    let plain = parse(&raw(
        &[6, 9],
        &[2, 3],
        "float64",
        json!(-1.5),
        json!([{"name":"transpose","configuration":{"order":[1,0]}},bytes("big"),gzip(3),crc()]),
    ));
    let logical = (0..6)
        .flat_map(|i| (i as f64 / 3. - 2.).to_le_bytes())
        .collect::<Vec<_>>();
    let store = FilesystemArray::create_new(tmp.0.join("plain.zarr"), plain).unwrap();
    store.write_chunk_new(&[2, 1], &logical).unwrap();
    assert!(tmp.0.join("plain.zarr/zarr.json").is_file());
    assert!(tmp.0.join("plain.zarr/c/2/1").is_file());
    assert!(store.write_chunk_new(&[2, 1], &logical).is_err());
    let reopened = FilesystemArray::open(tmp.0.join("plain.zarr"), Limits::default()).unwrap();
    assert_eq!(reopened.read_chunk(&[2, 1]).unwrap(), logical);
    assert_eq!(
        reopened.read_chunk(&[0, 0]).unwrap(),
        (-1.5f64).to_le_bytes().repeat(6)
    );
    let store =
        FilesystemArray::create_new(tmp.0.join("sharded.zarr"), sharded("start", "little", true))
            .unwrap();
    let chunks = (0..4u16)
        .map(|i| {
            (0..16u16)
                .flat_map(|j| (i * 44 + j).to_le_bytes())
                .collect::<Vec<_>>()
        })
        .collect::<Vec<_>>();
    store
        .write_shard_new(
            &[0, 3],
            &[Some(&chunks[0]), None, Some(&chunks[2]), Some(&chunks[3])],
        )
        .unwrap();
    let reopen = FilesystemArray::open(tmp.0.join("sharded.zarr"), Limits::default()).unwrap();
    for i in [0, 2, 3] {
        assert_eq!(
            reopen.read_shard_inner(&[0, 3], i).unwrap().bytes,
            chunks[i]
        );
    }
    assert_eq!(
        reopen.read_shard_inner(&[0, 3], 1).unwrap().bytes,
        0x1234u16.to_le_bytes().repeat(16)
    );
    assert_eq!(
        reopen.read_shard_inner(&[0, 0], 0).unwrap().bytes,
        0x1234u16.to_le_bytes().repeat(16)
    );
    assert!(reopen.read_shard_inner(&[0, 3], 4).is_err());
}
#[test]
fn unsupported_and_malformed_metadata_fail_closed() {
    let valid = raw(
        &[8, 8],
        &[4, 4],
        "uint8",
        json!(0),
        json!([bytes("little")]),
    );
    let edits = [
        ("zarr_format", json!(2)),
        ("data_type", json!("opaque")),
        ("shape", json!([8])),
        ("fill_value", json!(256)),
        (
            "chunk_grid",
            json!({"name":"regular","configuration":{"chunk_shape":[0,4]}}),
        ),
        ("codecs", json!([gzip(1), bytes("little")])),
        ("codecs", json!([bytes("little"),{"name":"zstd"}])),
        (
            "codecs",
            json!([{"name":"transpose","configuration":{"order":[1,1]}},bytes("little")]),
        ),
        ("codecs", json!([bytes("little"), gzip(10)])),
        ("codecs", json!([bytes("little"), crc(), gzip(3)])),
        (
            "codecs",
            json!([{"name":"sharding_indexed","configuration":{"chunk_shape":[3,2],"codecs":[bytes("little")],"index_codecs":[bytes("little")]}}]),
        ),
    ];
    for (key, value) in edits {
        let mut m = valid.clone();
        m[key] = value;
        assert!(
            ArrayMetadata::from_json(&serde_json::to_vec(&m).unwrap(), Limits::default()).is_err(),
            "{m}"
        );
    }
    let mut m = valid.clone();
    m["unknown_required"] = json!(1);
    assert!(ArrayMetadata::from_json(&serde_json::to_vec(&m).unwrap(), Limits::default()).is_err());
    assert!(ArrayMetadata::from_json(
        &serde_json::to_vec(&valid).unwrap(),
        Limits {
            max_metadata_bytes: 64,
            ..Limits::default()
        }
    )
    .is_err());
    assert!(ArrayMetadata::from_json(
        &serde_json::to_vec(&valid).unwrap(),
        Limits {
            max_decoded_bytes: 2,
            ..Limits::default()
        }
    )
    .is_err());
}

#[test]
fn actual_public_apache_sedona_zarr3_fixture() {
    let root = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("tests/fixtures/zarr3-sedona");
    let a = FilesystemArray::open(root, Limits::default()).unwrap();
    assert_eq!(a.metadata().shape(), &[2, 4, 6]);
    assert_eq!(a.metadata().chunk_shape(), &[1, 2, 3]);
    assert_eq!(a.metadata().dtype(), DataType::I16);
    let mut exact = 0;
    for t in 0..2 {
        for y in 0..2 {
            for x in 0..2 {
                let decoded = a.read_chunk(&[t, y, x]).unwrap();
                let expected = (0..2)
                    .flat_map(|iy| {
                        (0..3).map(move |ix| {
                            ((t * 24 + (2 * y + iy) * 6 + 3 * x + ix) as i16).to_le_bytes()
                        })
                    })
                    .flatten()
                    .collect::<Vec<_>>();
                assert_eq!(decoded, expected);
                exact += decoded.len() / 2;
            }
        }
    }
    println!("actual public Apache Sedona pinned Zarr v3 fixture: {exact} exact int16 scalars / eight stored chunks");
}

fn zstd_codec(level: i32, checksum: bool) -> Value {
    json!({"name":"zstd","configuration":{"level":level,"checksum":checksum}})
}
fn zstd_meta(n: usize, level: i32, checksum: bool) -> ArrayMetadata {
    parse(&raw(
        &[n],
        &[n],
        "uint8",
        json!(0),
        json!([bytes("little"), zstd_codec(level, checksum)]),
    ))
}
#[test]
fn zstd_bounded_roundtrip_and_corruption() {
    for n in [1, 13, 129, 4097, 131072, 131073, 262149] {
        let data: Vec<u8> = (0..n)
            .map(|i| {
                if i % 99 < 81 {
                    (i % 7) as u8
                } else {
                    ((i * 17 + i / 9) % 251) as u8
                }
            })
            .collect();
        for checksum in [false, true] {
            let meta = zstd_meta(n, 1, checksum);
            let encoded = meta.encode_chunk(&data).unwrap();
            assert_eq!(encoded[4] & 4 != 0, checksum);
            assert_eq!(meta.decode_chunk(&encoded).unwrap(), data);
            let mut trailing = encoded.clone();
            trailing.push(0);
            assert!(meta.decode_chunk(&trailing).is_err());
            for cut in [0, 3, encoded.len() - 1] {
                assert!(meta.decode_chunk(&encoded[..cut]).is_err());
            }
            if checksum {
                let mut bad = encoded.clone();
                *bad.last_mut().unwrap() ^= 128;
                assert!(meta.decode_chunk(&bad).is_err());
            }
            assert!(zstd_meta(n + 1, 1, checksum)
                .decode_chunk(&encoded)
                .is_err());
            let read_only = zstd_meta(n, 9, checksum);
            assert_eq!(read_only.decode_chunk(&encoded).unwrap(), data);
            assert!(read_only.encode_chunk(&data).is_err());
        }
    }
}
#[test]
#[ignore = "requires actual external zstd executable"]
fn actual_external_zstd_bidirectional() {
    let tmp = Temp::new();
    let bin = std::env::var("AIXR_ZSTD_REFERENCE").unwrap_or_else(|_| "zstd".into());
    let mut cases = 0;
    let mut exact = 0;
    for n in [1, 101, 4096, 131073, 262149] {
        let data: Vec<u8> = (0..n)
            .map(|i| {
                if i % 53 < 43 {
                    (i % 5) as u8
                } else {
                    ((i * 13 + i / 11) % 255) as u8
                }
            })
            .collect();
        let input = tmp.0.join("input.bin");
        fs::write(&input, &data).unwrap();
        for checksum in [false, true] {
            for level in [1, 3, 9] {
                let output = std::process::Command::new(&bin)
                    .args([
                        "-q",
                        "-c",
                        &format!("-{level}"),
                        if checksum { "--check" } else { "--no-check" },
                    ])
                    .arg(&input)
                    .output()
                    .unwrap();
                assert!(output.status.success(), "{:?}", output.stderr);
                assert_eq!(
                    zstd_meta(n, level, checksum)
                        .decode_chunk(&output.stdout)
                        .unwrap(),
                    data
                );
                cases += 1;
                exact += n;
            }
            let meta = zstd_meta(n, 1, checksum);
            let ours = meta.encode_chunk(&data).unwrap();
            let path = tmp.0.join("ours.zst");
            fs::write(&path, &ours).unwrap();
            let output = std::process::Command::new(&bin)
                .args(["-q", "-d", "-c"])
                .arg(path)
                .output()
                .unwrap();
            assert!(output.status.success(), "{:?}", output.stderr);
            assert_eq!(output.stdout, data);
            cases += 1;
            exact += n;
        }
    }
    println!("Native Rust and actual zstd: {cases} interoperable cases, {exact} exact bytes");
}

fn lz4_meta(n: usize, a: u32) -> ArrayMetadata {
    parse(&raw(
        &[n],
        &[n],
        "uint8",
        json!(0),
        json!([bytes("little"),{"name":"numcodecs.lz4","configuration":{"acceleration":a}}]),
    ))
}
fn lz4_input(n: usize, kind: usize) -> Vec<u8> {
    let mut state = 0x12345678u32;
    (0..n)
        .map(|i| match kind {
            0 => ((i / 3) % 11) as u8,
            1 => {
                if i % 701 < 639 {
                    (i % 13) as u8
                } else {
                    (i * 97 + i / 3) as u8
                }
            }
            _ => {
                state ^= state << 13;
                state ^= state >> 17;
                state ^= state << 5;
                state as u8
            }
        })
        .collect()
}
#[test]
fn lz4_native_roundtrip_bounds_and_corruption() {
    for n in [1, 4, 11, 12, 13, 19, 255, 4097, 65539, 131073] {
        for kind in 0..3 {
            let data = lz4_input(n, kind);
            for a in [1, 5, 33] {
                let m = lz4_meta(n, a);
                let encoded = m.encode_chunk(&data).unwrap();
                assert_eq!(m.decode_chunk(&encoded).unwrap(), data);
                assert!(lz4_meta(n + 1, a).decode_chunk(&encoded).is_err());
                assert!(m.decode_chunk(&encoded[..encoded.len() - 1]).is_err());
                if kind == 0 && n > 4096 && a == 1 {
                    assert!(encoded.len() < n / 10);
                }
            }
        }
    }
    let m = lz4_meta(100, 1);
    let mut bad = 100u32.to_le_bytes().to_vec();
    bad.extend([0, 0, 0]); // zero offset
    assert!(m.decode_chunk(&bad).is_err());
    let mut bad = 100u32.to_le_bytes().to_vec();
    bad.extend([0x0f, 1, 0, 255, 255, 255]); // missing length terminator
    assert!(m.decode_chunk(&bad).is_err());
    assert!(ArrayMetadata::from_json(
        &serde_json::to_vec(&raw(
            &[1],
            &[1],
            "uint8",
            json!(0),
            json!([bytes("little"),{"name":"numcodecs.lz4","configuration":{"acceleration":0}}])
        ))
        .unwrap(),
        Limits::default()
    )
    .is_err());
}
#[test]
#[ignore = "optional external liblz4 oracle"]
fn actual_external_lz4_bidirectional() {
    let bin = std::env::var("AIXR_LZ4_REFERENCE").expect("external LZ4 reference executable");
    let t = Temp::new();
    let plain = t.0.join("plain");
    let published = t.0.join("external");
    let encoded = t.0.join("native");
    let decoded = t.0.join("decoded");
    let mut cases = 0;
    let mut exact = 0;
    for n in [1, 13, 255, 4097, 65539, 131073] {
        for kind in 0..3 {
            let data = lz4_input(n, kind);
            fs::write(&plain, &data).unwrap();
            for a in [1u32, 7] {
                assert!(std::process::Command::new(&bin)
                    .arg("encode")
                    .arg(&plain)
                    .arg(&published)
                    .arg(a.to_string())
                    .status()
                    .unwrap()
                    .success());
                let m = lz4_meta(n, a);
                assert_eq!(
                    m.decode_chunk(&fs::read(&published).unwrap()).unwrap(),
                    data
                );
                fs::write(&encoded, m.encode_chunk(&data).unwrap()).unwrap();
                assert!(std::process::Command::new(&bin)
                    .arg("decode")
                    .arg(&encoded)
                    .arg(&decoded)
                    .arg(a.to_string())
                    .status()
                    .unwrap()
                    .success());
                assert_eq!(fs::read(&decoded).unwrap(), data);
                cases += 1;
                exact += 2 * n;
            }
        }
    }
    println!(
        "Native Zarr LZ4 and actual liblz4: {cases} bidirectional cases, {exact} exact bytes."
    );
}

fn blosc_meta(
    n: usize,
    format: &str,
    level: u8,
    shuffle: &str,
    typesize: usize,
    blocksize: usize,
) -> ArrayMetadata {
    parse(&raw(
        &[n],
        &[n],
        "uint8",
        json!(0),
        json!([
            bytes("little"),{"name":"blosc","configuration":{"typesize":typesize,"cname":format,"clevel":level,"shuffle":shuffle,"blocksize":blocksize}}
        ]),
    ))
}
#[test]
fn native_blosc_lz4_zstd_and_shuffle_bounds() {
    for n in [1, 127, 4096, 4103, 65537] {
        for mode in ["noshuffle", "shuffle", "bitshuffle"] {
            for format in ["lz4", "zstd"] {
                for width in [1, 4, 8] {
                    let data = lz4_input(n, 1);
                    let m = blosc_meta(n, format, 1, mode, width, 1024);
                    let encoded = m.encode_chunk(&data).unwrap();
                    assert_eq!(m.decode_chunk(&encoded).unwrap(), data);
                    assert!(m.decode_chunk(&encoded[..encoded.len() - 1]).is_err());
                    assert!(blosc_meta(n + 1, format, 1, mode, width, 1024)
                        .decode_chunk(&encoded)
                        .is_err());
                    let mut bad = encoded.clone();
                    bad[0] = 3;
                    assert!(m.decode_chunk(&bad).is_err());
                    if encoded[2] & 2 == 0 {
                        let mut bad = encoded.clone();
                        bad[16..20].copy_from_slice(&1u32.to_le_bytes());
                        assert!(m.decode_chunk(&bad).is_err());
                    }
                }
            }
        }
    }
    assert!(blosc_meta(100, "lz4hc", 1, "shuffle", 4, 0)
        .encode_chunk(&[0; 100])
        .is_err());
    assert!(blosc_meta(100, "lz4", 5, "shuffle", 4, 0)
        .encode_chunk(&[0; 100])
        .is_err());
}
#[test]
#[ignore = "actual independent C-Blosc oracle"]
fn actual_external_blosc_bidirectional() {
    let bin = std::env::var("AIXR_BLOSC_REFERENCE").expect("C-Blosc reference executable");
    let t = Temp::new();
    let plain = t.0.join("plain");
    let published = t.0.join("external");
    let encoded = t.0.join("native");
    let decoded = t.0.join("decoded");
    let mut cases = 0;
    let mut bytes_checked = 0;
    let mut compressed_external = 0;
    for n in [127usize, 4096, 65539, 131073] {
        for format in ["lz4", "lz4hc", "zstd"] {
            for (shuffle, mode) in [("noshuffle", 0), ("shuffle", 1), ("bitshuffle", 2)] {
                for width in [1, 4, 8] {
                    let data = lz4_input(n, usize::from(n == 65539));
                    fs::write(&plain, &data).unwrap();
                    for level in [0u8, 5] {
                        let status = std::process::Command::new(&bin)
                            .arg("encode")
                            .arg(&plain)
                            .arg(&published)
                            .arg(format)
                            .arg(level.to_string())
                            .arg(mode.to_string())
                            .arg(width.to_string())
                            .arg("4096")
                            .status()
                            .unwrap();
                        assert!(status.success());
                        let ext = fs::read(&published).unwrap();
                        compressed_external += usize::from(ext[2] & 2 == 0);
                        let m = blosc_meta(n, format, level, shuffle, width, 4096);
                        assert_eq!(m.decode_chunk(&ext).unwrap_or_else(|e|panic!("external {n}/{format}/{shuffle}/{width}/{level} flags {} block {}: {e:?}",ext[2],u32::from_le_bytes(ext[8..12].try_into().unwrap()))),data);
                        cases += 1;
                        bytes_checked += n;
                    }
                    // Our writer supports level one LZ4/Zstd, and memcpy for all.
                    let level = if format == "lz4hc" { 0 } else { 1 };
                    let m = blosc_meta(n, format, level, shuffle, width, 4096);
                    fs::write(&encoded, m.encode_chunk(&data).unwrap()).unwrap();
                    assert!(std::process::Command::new(&bin)
                        .arg("decode")
                        .arg(&encoded)
                        .arg(&decoded)
                        .arg(format)
                        .arg(level.to_string())
                        .arg(mode.to_string())
                        .arg(width.to_string())
                        .arg("4096")
                        .status()
                        .unwrap()
                        .success());
                    assert_eq!(fs::read(&decoded).unwrap(), data);
                    cases += 1;
                    bytes_checked += n;
                }
            }
        }
    }
    println!("Native Zarr Blosc {cases} actual C-Blosc encode/decode directions, {bytes_checked} exact bytes, {compressed_external} genuinely compressed external chunks.");
}
