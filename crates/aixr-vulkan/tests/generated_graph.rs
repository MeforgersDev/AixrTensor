//! Actual dynamically compiled and recorded native graph conformance.
use aixr_vulkan::*;
use std::{
    fs,
    path::{Path, PathBuf},
    sync::atomic::{AtomicU64, Ordering},
};
static ID: AtomicU64 = AtomicU64::new(1);
struct Temp(PathBuf);
impl Temp {
    fn new() -> Self {
        let p = std::env::temp_dir().join(format!(
            "aixr-w21-generated-{}-{}",
            std::process::id(),
            ID.fetch_add(1, Ordering::Relaxed)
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
fn open() -> VulkanBackend {
    let b = VulkanBackend::new(0, AdapterPolicy::AnyVulkan).unwrap();
    if std::env::var_os("AIXR_TEST_REQUIRE_SOFTWARE").is_some() {
        assert_eq!(b.info().kind, AdapterKind::SoftwareCpu);
    }
    b
}
fn compiler() -> PathBuf {
    if let Some(p) = std::env::var_os("AIXR_GLSLANG") {
        return p.into();
    }
    std::env::split_paths(&std::env::var_os("PATH").unwrap())
        .find_map(|p| {
            let p = p.join(if cfg!(windows) {
                "glslangValidator.exe"
            } else {
                "glslangValidator"
            });
            p.is_file().then_some(p)
        })
        .expect("actual native shader compiler required")
}
fn s(rows: usize, columns: usize) -> GraphShape {
    GraphShape { rows, columns }
}
fn n(op: GeneratedOp) -> GeneratedNode {
    GeneratedNode { op }
}
fn ffn(m: usize, h: usize, ff: usize) -> GeneratedGraph {
    use GeneratedOp::*;
    // Genuine gated decoder FFN block with norm, up/gate/down matrices,
    // weighted activation, residual, and row softmax/reduction as outputs.
    GeneratedGraph {
        inputs: vec![s(m, h), s(1, h), s(h, ff), s(h, ff), s(ff, h), s(1, h)],
        nodes: vec![
            n(RmsNorm {
                input: 0,
                weight: 1,
                epsilon: 1e-5,
            }),
            n(Matmul { left: 6, right: 2 }),
            n(Matmul { left: 6, right: 3 }),
            n(Silu { input: 7 }),
            n(Mul { left: 8, right: 9 }),
            n(Matmul { left: 10, right: 4 }),
            n(BiasAdd { input: 11, bias: 5 }),
            n(Add { left: 0, right: 12 }),
            n(SoftmaxRows { input: 13 }),
            n(SumRows { input: 14 }),
        ],
        outputs: vec![13, 14, 15],
    }
}
fn oracle(m: usize, h: usize, ff: usize, a: &[Vec<f32>]) -> Vec<Vec<f32>> {
    let mut x = vec![0f64; m * h];
    for row in 0..m {
        let inv = 1.0
            / (a[0][row * h..(row + 1) * h]
                .iter()
                .map(|&v| f64::from(v).powi(2))
                .sum::<f64>()
                / h as f64
                + 1e-5)
                .sqrt();
        for j in 0..h {
            x[row * h + j] = f64::from(a[0][row * h + j]) * inv * f64::from(a[1][j]);
        }
    }
    let mut y = vec![0f64; m * ff];
    for row in 0..m {
        for f in 0..ff {
            let gate = (0..h)
                .map(|k| x[row * h + k] * f64::from(a[2][k * ff + f]))
                .sum::<f64>();
            let up = (0..h)
                .map(|k| x[row * h + k] * f64::from(a[3][k * ff + f]))
                .sum::<f64>();
            y[row * ff + f] = gate / (1.0 + (-gate).exp()) * up;
        }
    }
    let mut residual = Vec::new();
    let mut probs = Vec::new();
    let mut sums = Vec::new();
    for row in 0..m {
        let v = (0..h)
            .map(|j| {
                (0..ff)
                    .map(|f| y[row * ff + f] * f64::from(a[4][f * h + j]))
                    .sum::<f64>()
                    + f64::from(a[5][j])
                    + f64::from(a[0][row * h + j])
            })
            .collect::<Vec<_>>();
        let max = v.iter().copied().fold(f64::NEG_INFINITY, f64::max);
        let sum = v.iter().map(|&t| (t - max).exp()).sum::<f64>();
        residual.extend(v.iter().map(|&v| v as f32));
        let p = v.iter().map(|&v| (v - max).exp() / sum).collect::<Vec<_>>();
        probs.extend(p.iter().map(|&v| v as f32));
        sums.push(p.iter().sum::<f64>() as f32);
    }
    vec![residual, probs, sums]
}
fn values(graph: &GeneratedGraph, seed: usize) -> Vec<Vec<f32>> {
    graph
        .inputs
        .iter()
        .enumerate()
        .map(|(j, s)| {
            (0..s.rows * s.columns)
                .map(|i| ((i * 17 + j * 13 + seed * 7) % 31) as f32 / 32. - 0.5)
                .collect()
        })
        .collect()
}
fn compare(b: &VulkanBackend, out: &[AddressableBuffer], expected: &[Vec<f32>]) -> (usize, f64) {
    let mut count = 0;
    let mut max = 0f64;
    for (o, e) in out.iter().zip(expected) {
        let x = b.download_addressable(o).unwrap();
        assert_eq!(x.len(), e.len());
        for (&x, &e) in x.iter().zip(e) {
            let delta = f64::from(x - e).abs();
            max = max.max(delta);
            assert!(delta < 2e-5, "{x} vs {e} delta={delta}");
            count += 1;
        }
    }
    (count, max)
}
fn verify_files(dir: &Path) {
    // Verify actual generated SPIR-V with the external Khronos validator
    // when provided (separate from normal execution).
    let Some(validator) = std::env::var_os("AIXR_SPIRV_VAL") else {
        return;
    };
    for entry in fs::read_dir(dir).unwrap() {
        let p = entry.unwrap().path();
        if p.extension().is_some_and(|s| s == "cache") {
            let data = fs::read(&p).unwrap();
            let raw = dir.join("validation.spv");
            fs::write(&raw, &data[80..]).unwrap();
            assert!(std::process::Command::new(&validator)
                .args(["--target-env", "vulkan1.1"])
                .arg(&raw)
                .status()
                .unwrap()
                .success());
            fs::remove_file(raw).unwrap();
        }
    }
}
#[test]
#[ignore = "actual Vulkan and glslangValidator"]
fn actual_decoder_gated_block_records_once_and_rebinds_without_payload_copy() {
    let temp = Temp::new();
    let b = open();
    let graph = ffn(3, 7, 11);
    let mut compiler =
        GeneratedCompiler::new(&b, &compiler(), &temp.0, Default::default()).unwrap();
    let mut recorded = compiler.prepare(&graph).unwrap();
    assert_eq!(compiler.stats().compiler_processes, 10);
    let stats = compiler.stats();
    let mut second = compiler.prepare(&graph).unwrap();
    assert_eq!(compiler.stats().in_memory_hits, 10);
    assert_eq!(
        compiler.stats().compiler_processes,
        stats.compiler_processes
    );
    drop(compiler); // executable lease retained independently by recording
    let mut preserved = Vec::new();
    let mut total = 0;
    let mut max = 0f64;
    for seed in 0..12 {
        let v = values(&graph, seed);
        let inputs = v
            .iter()
            .map(|x| b.upload_addressable(x).unwrap())
            .collect::<Vec<_>>();
        let refs = inputs.iter().collect::<Vec<_>>();
        let before = b.stats();
        let out = recorded.execute(&refs).unwrap();
        let after = b.stats();
        assert_eq!(
            after.tensor_upload_bytes - before.tensor_upload_bytes,
            16 * 8
        );
        assert_eq!(after.download_bytes - before.download_bytes, 0);
        assert_eq!(after.dispatches - before.dispatches, 10);
        let e = oracle(3, 7, 11, &v);
        let (n, d) = compare(&b, &out, &e);
        total += n;
        max = max.max(d);
        if seed % 3 == 0 {
            preserved.push((out, e));
        }
    }
    for (old, e) in &preserved {
        let (n, d) = compare(&b, old, e);
        total += n;
        max = max.max(d);
    }
    let v = values(&graph, 91);
    let input = v
        .iter()
        .map(|x| b.upload_addressable(x).unwrap())
        .collect::<Vec<_>>();
    let refs = input.iter().collect::<Vec<_>>();
    let out = second.execute(&refs).unwrap();
    let (count, d) = compare(&b, &out, &oracle(3, 7, 11, &v));
    total += count;
    max = max.max(d);
    assert_eq!(recorded.stats().recordings, 1);
    assert_eq!(recorded.stats().replays, 12);
    assert_eq!(recorded.stats().address_table_bytes, 12 * 128);
    assert_eq!(recorded.stats().payload_copy_bytes, 0);
    let before = b.stats();
    assert!(recorded.execute(&refs[..5]).is_err());
    let mut wrong = refs.clone();
    wrong[0] = refs[1];
    assert!(recorded.execute(&wrong).is_err());
    assert_eq!(before, b.stats());
    let other = open();
    let foreign = other.upload_addressable(&v[0]).unwrap();
    let mut bad = refs;
    bad[0] = &foreign;
    assert!(recorded.execute(&bad).is_err());
    // New VkDevice + distinct compiler cache instance: actual compiled binary reload.
    let mut cold =
        GeneratedCompiler::new(&other, &super_compiler(), &temp.0, Default::default()).unwrap();
    let mut reopened = cold.prepare(&graph).unwrap();
    assert_eq!(cold.stats().disk_hits, 10);
    assert_eq!(cold.stats().compiler_processes, 0);
    let inputs = v
        .iter()
        .map(|a| other.upload_addressable(a).unwrap())
        .collect::<Vec<_>>();
    let refs = inputs.iter().collect::<Vec<_>>();
    let out = reopened.execute(&refs).unwrap();
    let (count, d) = compare(&other, &out, &oracle(3, 7, 11, &v));
    total += count;
    max = max.max(d);
    verify_files(&temp.0);
    println!("native generated decoder FFN recorded graph: {total} independent values, max_abs={max:.9e}, 10 real compiler invocations then 10 memory hits and 10 new-device disk hits, 12 replays 120 dispatches, metadata only {} bytes",recorded.stats().address_table_bytes);
}
fn super_compiler() -> PathBuf {
    compiler()
}
#[test]
#[ignore = "actual Vulkan and glslangValidator"]
fn actual_specialization_changes_and_eviction_checked_cache() {
    use GeneratedOp::*;
    let t = Temp::new();
    let b = open();
    let mut c = GeneratedCompiler::new(
        &b,
        &compiler(),
        &t.0,
        GeneratedLimits {
            max_cached_pipelines: 1,
            ..Default::default()
        },
    )
    .unwrap();
    for (k, factor) in [0.25f32, 0.5, 0.25].iter().enumerate() {
        let g = GeneratedGraph {
            inputs: vec![s(2, 9)],
            nodes: vec![
                n(Scale {
                    input: 0,
                    value: *factor,
                }),
                n(Neg { input: 1 }),
                n(Sub { left: 1, right: 2 }),
                n(Relu { input: 3 }),
            ],
            outputs: vec![1, 4],
        };
        let mut r = c.prepare(&g).unwrap();
        let values = (0..18).map(|i| i as f32 - 8.).collect::<Vec<_>>();
        let x = b.upload_addressable(&values).unwrap();
        let out = r.execute(&[&x]).unwrap();
        assert_eq!(
            b.download_addressable(&out[0]).unwrap(),
            values.iter().map(|v| v * factor).collect::<Vec<_>>()
        );
        assert_eq!(
            b.download_addressable(&out[1]).unwrap(),
            values
                .iter()
                .map(|v| (2. * v * factor).max(0.))
                .collect::<Vec<_>>()
        );
        if k == 0 {
            assert_eq!(c.stats().compiler_processes, 4);
        }
        if k == 1 {
            assert_eq!(c.stats().compiler_processes, 5);
        }
    }
    assert_eq!(c.stats().compiler_processes, 5);
    assert_eq!(c.stats().disk_hits, 7);
    assert!(c.stats().evictions >= 11);
    let invalid = GeneratedGraph {
        inputs: vec![s(2, 3)],
        nodes: vec![n(Add { left: 0, right: 2 })],
        outputs: vec![1],
    };
    let before = c.stats();
    assert!(c.prepare(&invalid).is_err());
    assert_eq!(before, c.stats());
    let mut invalid = ffn(3, 7, 11);
    invalid.outputs.push(13);
    assert!(c.prepare(&invalid).is_err());
    assert_eq!(before, c.stats());
    // Corruption rejects from a fresh context; no fallback or recompilation.
    for p in fs::read_dir(&t.0).unwrap() {
        let p = p.unwrap().path();
        let mut bytes = fs::read(&p).unwrap();
        bytes[48] ^= 1;
        fs::write(p, bytes).unwrap();
    }
    let mut c = GeneratedCompiler::new(&b, &compiler(), &t.0, Default::default()).unwrap();
    let g = GeneratedGraph {
        inputs: vec![s(2, 9)],
        nodes: vec![
            n(Scale {
                input: 0,
                value: 0.25,
            }),
            n(Neg { input: 1 }),
            n(Sub { left: 1, right: 2 }),
            n(Relu { input: 3 }),
        ],
        outputs: vec![1, 4],
    };
    assert!(c.prepare(&g).is_err());
    assert_eq!(c.stats().compiler_processes, 0);
    println!("generated specialized scalar constants exact, bounded resident LRU and corrupt cache rejection");
}

fn cross_process_graph() -> GeneratedGraph {
    GeneratedGraph {
        inputs: vec![s(1, 37), s(1, 37)],
        nodes: vec![
            n(GeneratedOp::Mul { left: 0, right: 1 }),
            n(GeneratedOp::Add { left: 2, right: 0 }),
        ],
        outputs: vec![3],
    }
}
fn cross_execute(b: &VulkanBackend, c: &mut GeneratedCompiler) -> usize {
    let mut r = c.prepare(&cross_process_graph()).unwrap();
    let x = (0..37).map(|i| i as f32 - 15.).collect::<Vec<_>>();
    let y = (0..37).map(|i| (i % 5) as f32 - 2.).collect::<Vec<_>>();
    let a = b.upload_addressable(&x).unwrap();
    let d = b.upload_addressable(&y).unwrap();
    let out = r.execute(&[&a, &d]).unwrap();
    let got = b.download_addressable(&out[0]).unwrap();
    assert_eq!(
        got,
        x.iter().zip(&y).map(|(x, y)| x * y + x).collect::<Vec<_>>()
    );
    got.len()
}
fn generated_native_cache_consumer_process() {
    let Some(path) = std::env::var_os("AIXR_GENERATED_CHILD_CACHE") else {
        return;
    };
    let b = open();
    let mut c =
        GeneratedCompiler::new(&b, &compiler(), Path::new(&path), Default::default()).unwrap();
    let count = cross_execute(&b, &mut c);
    let stats = c.stats();
    assert_eq!(stats.disk_hits, 2);
    assert_eq!(stats.compiler_processes, 0);
    assert!(stats.actual_disk_load_wall_ns > 0);
    println!("actual child disk hits=2, {count} exact, stats={stats:?}");
}
#[test]
#[ignore = "actual native Vulkan and glslangValidator"]
fn generated_cache_reopens_in_actual_new_process_and_rejects_stale_specialization() {
    if std::env::var_os("AIXR_GENERATED_CHILD_CACHE").is_some() {
        generated_native_cache_consumer_process();
        return;
    }
    let t = Temp::new();
    let b = open();
    let bin = compiler();
    let mut c = GeneratedCompiler::new(&b, &bin, &t.0, Default::default()).unwrap();
    assert_eq!(cross_execute(&b, &mut c), 37);
    let cold = c.stats();
    assert_eq!(cold.compiler_processes, 2);
    assert!(cold.actual_compiler_wall_ns > 0 && cold.actual_pipeline_create_wall_ns > 0);
    let child = std::process::Command::new(std::env::current_exe().unwrap())
        .args([
            "--exact",
            "generated_cache_reopens_in_actual_new_process_and_rejects_stale_specialization",
            "--ignored",
            "--nocapture",
        ])
        .env("AIXR_GENERATED_CHILD_CACHE", &t.0)
        .output()
        .unwrap();
    assert!(
        child.status.success(),
        "{}",
        String::from_utf8_lossy(&child.stdout)
    );
    let out = String::from_utf8_lossy(&child.stdout);
    assert!(out.contains("actual child disk hits=2, 37 exact"));
    print!("{out}");
    let old = fs::read_dir(&t.0)
        .unwrap()
        .map(|p| p.unwrap().path())
        .collect::<Vec<_>>();
    assert_eq!(old.len(), 2);
    let mut c = GeneratedCompiler::new(
        &b,
        &bin,
        &t.0,
        GeneratedLimits {
            local_size: 32,
            ..Default::default()
        },
    )
    .unwrap();
    assert_eq!(cross_execute(&b, &mut c), 37);
    assert_eq!(c.stats().compiler_processes, 2);
    let fresh = fs::read_dir(&t.0)
        .unwrap()
        .map(|p| p.unwrap().path())
        .filter(|p| !old.contains(p))
        .collect::<Vec<_>>();
    assert_eq!(fresh.len(), 2);
    for p in &fresh {
        fs::copy(&old[0], p).unwrap();
    }
    let mut c = GeneratedCompiler::new(
        &b,
        &bin,
        &t.0,
        GeneratedLimits {
            local_size: 32,
            ..Default::default()
        },
    )
    .unwrap();
    assert!(c.prepare(&cross_process_graph()).is_err());
    assert_eq!(c.stats().compiler_processes, 0);
    println!("actual parent cold={cold:?}, stale local-size cache rejected");
}

#[test]
#[ignore = "actual native Vulkan and glslangValidator"]
fn actual_native_range_coloring_retains_outputs_and_reduces_real_backing() {
    let t = Temp::new();
    let compiler_path = compiler();
    let len = 16384;
    let mut nodes = vec![n(GeneratedOp::Scale {
        input: 0,
        value: 0.5,
    })];
    for last in 1..21 {
        nodes.push(n(GeneratedOp::Add {
            left: last,
            right: 0,
        }));
    }
    nodes.push(n(GeneratedOp::Sub { left: 21, right: 1 }));
    let graph = GeneratedGraph {
        inputs: vec![s(1, len)],
        nodes,
        outputs: vec![1, 22],
    };
    let input = (0..len)
        .map(|i| ((i % 31) as f32 - 15.) * 0.25)
        .collect::<Vec<_>>();
    let expected = input.iter().map(|&x| 20. * x).collect::<Vec<_>>();
    let mut observed = Vec::new();
    for reuse in [false, true] {
        let b = open();
        let mut c = GeneratedCompiler::new(
            &b,
            &compiler_path,
            &t.0,
            GeneratedLimits {
                reuse_intermediates: reuse,
                ..Default::default()
            },
        )
        .unwrap();
        let mut r = c.prepare(&graph).unwrap();
        let x = b.upload_addressable(&input).unwrap();
        let output = r.execute(&[&x]).unwrap();
        assert_eq!(
            b.download_addressable(&output[0]).unwrap(),
            input.iter().map(|v| v * 0.5).collect::<Vec<_>>()
        );
        assert_eq!(b.download_addressable(&output[1]).unwrap(), expected);
        let previous = output;
        let alternate = input.iter().map(|v| -v).collect::<Vec<_>>();
        let a = b.upload_addressable(&alternate).unwrap();
        let out = r.execute(&[&a]).unwrap();
        assert_eq!(
            b.download_addressable(&out[1]).unwrap(),
            expected.iter().map(|v| -v).collect::<Vec<_>>()
        );
        assert_eq!(b.download_addressable(&previous[1]).unwrap(), expected);
        let usage = b.memory_usage().device;
        observed.push((
            r.stats(),
            usage.peak_live_bytes,
            usage.peak_live_allocations,
        ));
    }
    let (base, base_bytes, base_count) = observed[0];
    let (reused, small_bytes, small_count) = observed[1];
    assert_eq!(base.native_slot_count, 22);
    assert!(reused.native_slot_count <= 4);
    assert_eq!(
        reused.reused_intermediate_values,
        22 - reused.native_slot_count
    );
    assert_eq!(base.uncolored_payload_bytes, reused.uncolored_payload_bytes);
    assert!(reused.declared_live_payload_bytes < base.declared_live_payload_bytes);
    assert!(small_bytes < base_bytes && small_count < base_count);
    let b = open();
    let budget = reused.declared_live_payload_bytes;
    let mut c = GeneratedCompiler::new(
        &b,
        &compiler_path,
        &t.0,
        GeneratedLimits {
            reuse_intermediates: false,
            max_live_payload_bytes: budget,
            ..Default::default()
        },
    )
    .unwrap();
    assert!(c.prepare(&graph).is_err());
    assert_eq!(c.stats().generated_sources, 0);
    let mut c = GeneratedCompiler::new(
        &b,
        &compiler_path,
        &t.0,
        GeneratedLimits {
            reuse_intermediates: true,
            max_live_payload_bytes: budget,
            ..Default::default()
        },
    )
    .unwrap();
    assert!(c.prepare(&graph).is_ok());
    println!("native graph range coloring: 131072 exact scalars, slots {}→{}, actual peak live bytes {}→{}, allocations {}→{}, planned bytes {}→{}",base.native_slot_count,reused.native_slot_count,base_bytes,small_bytes,base_count,small_count,base.declared_live_payload_bytes,reused.declared_live_payload_bytes);
}

#[test]
#[ignore = "actual native Vulkan and glslangValidator"]
fn actual_artifact_publication_budget_one_winner_two_writers() {
    let t = Temp::new();
    let path = compiler();
    let barrier = std::sync::Barrier::new(2);
    let outcomes = std::thread::scope(|scope| {
        let mut joins = Vec::new();
        for factor in [0.5, 0.75] {
            let dir = &t.0;
            let path = &path;
            let gate = &barrier;
            joins.push(scope.spawn(move || {
                let b = open();
                let mut c = GeneratedCompiler::new(
                    &b,
                    path,
                    dir,
                    GeneratedLimits {
                        max_disk_artifacts: 1,
                        ..Default::default()
                    },
                )
                .unwrap();
                let graph = GeneratedGraph {
                    inputs: vec![s(1, 17)],
                    nodes: vec![n(GeneratedOp::Scale {
                        input: 0,
                        value: factor,
                    })],
                    outputs: vec![1],
                };
                gate.wait();
                match c.prepare(&graph) {
                    Ok(mut g) => {
                        let x = b.upload_addressable(&[2.; 17]).unwrap();
                        let out = g.execute(&[&x]).unwrap();
                        assert_eq!(
                            b.download_addressable(&out[0]).unwrap(),
                            vec![2. * factor; 17]
                        );
                        true
                    }
                    Err(e) => {
                        assert!(
                            e.to_string().contains("persistent cache budget exhausted"),
                            "{e}"
                        );
                        false
                    }
                }
            }));
        }
        joins
            .into_iter()
            .map(|j| j.join().unwrap())
            .collect::<Vec<_>>()
    });
    assert_eq!(outcomes.iter().filter(|&&x| x).count(), 1);
    let files = fs::read_dir(&t.0).unwrap().collect::<Vec<_>>();
    assert_eq!(files.len(), 1);
    println!("actual native generated publication: one admitted artifact, one real competing compiler budget rejection, no retained lock");
}

#[test]
#[ignore = "actual native Vulkan and glslangValidator"]
fn checked_generated_graph_native_scalar_flags_hidden_nonfinite_and_resets() {
    let b = open();
    let t = Temp::new();
    let mut c = GeneratedCompiler::new(&b, &compiler(), &t.0, Default::default()).unwrap();
    let graph = GeneratedGraph {
        inputs: vec![s(1, 17), s(1, 17)],
        nodes: vec![
            n(GeneratedOp::Scale {
                input: 0,
                value: 2.0,
            }), // hidden, dead output
            n(GeneratedOp::Scale {
                input: 1,
                value: 0.5,
            }), // finite published output overwrites slot
        ],
        outputs: vec![3],
    };
    let bad = b.upload_addressable(&[f32::MAX; 17]).unwrap();
    let safe = b.upload_addressable(&[2.; 17]).unwrap();
    let mut plain = c.prepare(&graph).unwrap();
    let out = plain.execute(&[&bad, &safe]).unwrap();
    assert_eq!(b.download_addressable(&out[0]).unwrap(), vec![1.; 17]);
    let mut checked = c.prepare_checked(&graph).unwrap();
    let before = b.stats();
    assert!(matches!(
        checked.execute(&[&bad, &safe]),
        Err(Error::NonFinite { .. })
    ));
    assert_eq!(checked.stats().rejected_nonfinite_replays, 1);
    assert_eq!(
        b.stats().validation_download_bytes - before.validation_download_bytes,
        4
    );
    // Native vkCmdFillBuffer at the start of replay clears the sticky
    // scalar, even after a prior failure in an independently reused slot.
    let out = checked.execute(&[&safe, &safe]).unwrap();
    assert_eq!(b.download_addressable(&out[0]).unwrap(), vec![1.; 17]);
    assert_eq!(checked.stats().validation_readback_bytes, 8);
    assert_eq!(checked.stats().replays, 2);
    assert_eq!(checked.stats().native_slot_count, 1);
    println!("actual checked recorded graph rejected hidden native overflow, reset sticky flag and published 17 exact values with 8 scalar validation bytes");
}
