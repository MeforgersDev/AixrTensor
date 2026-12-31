use aixr_core::{DType, Result, Tensor};
use aixr_nn::{Batch, CheckpointLimits, OptimizerConfig, Sequential, Targets, Trainer};
use std::fs;
use std::path::PathBuf;
use std::sync::atomic::{AtomicU64, Ordering};

fn fixture() -> Result<Trainer> {
    let mut model = Sequential::new(2, DType::F32, 123)?;
    model.add_linear(2, true)?;
    let id = model.parameters().find("layers.0.weight").unwrap();
    model.replace_parameter(&id, Tensor::from_f32(vec![-0.0, 0.1, -2.5, 1.25], &[2, 2])?)?;
    Trainer::new(
        model,
        OptimizerConfig::Sgd {
            learning_rate: 0.03,
            weight_decay: 0.0,
        },
        45,
    )
}
fn checksum(data: &[u8]) -> u64 {
    data.iter().fold(0xcbf29ce484222325u64, |h, &b| {
        (h ^ u64::from(b)).wrapping_mul(1099511628211)
    })
}
fn reseal(bytes: &mut [u8]) {
    let payload_length = (bytes.len() - 26) as u64;
    bytes[10..18].copy_from_slice(&payload_length.to_le_bytes());
    let hash = checksum(&bytes[26..]);
    bytes[18..26].copy_from_slice(&hash.to_le_bytes());
}

#[test]
fn f32_checkpoint_preserves_exact_tensor_bits_including_negative_zero() -> Result<()> {
    let a = fixture()?;
    let bytes = a.to_checkpoint_bytes(CheckpointLimits::default())?;
    let b = Trainer::from_checkpoint_bytes(&bytes, CheckpointLimits::default())?;
    assert_eq!(b.to_checkpoint_bytes(CheckpointLimits::default())?, bytes);
    let id = b.model().parameters().find("layers.0.weight").unwrap();
    let w = b.model().parameters().get(&id)?.value().to_vec_f32()?;
    assert_eq!(
        w.iter().map(|x| x.to_bits()).collect::<Vec<_>>(),
        [-0.0f32, 0.1, -2.5, 1.25]
            .iter()
            .map(|x| x.to_bits())
            .collect::<Vec<_>>()
    );
    Ok(())
}

#[test]
fn header_checksum_truncation_and_trailing_bytes_rejected() -> Result<()> {
    let bytes = fixture()?.to_checkpoint_bytes(Default::default())?;
    for end in [0, 1, 8, 25, 26, bytes.len() - 1] {
        assert!(
            Trainer::from_checkpoint_bytes(&bytes[..end], Default::default()).is_err(),
            "accepted length {end}"
        );
    }
    let mut invalid = bytes.clone();
    invalid[0] = 0;
    assert!(Trainer::from_checkpoint_bytes(&invalid, Default::default()).is_err());
    invalid = bytes.clone();
    invalid[8] = 2;
    assert!(Trainer::from_checkpoint_bytes(&invalid, Default::default()).is_err());
    invalid = bytes.clone();
    let last = invalid.len() - 1;
    invalid[last] ^= 1;
    assert!(Trainer::from_checkpoint_bytes(&invalid, Default::default()).is_err());
    invalid = bytes.clone();
    invalid.push(0);
    assert!(Trainer::from_checkpoint_bytes(&invalid, Default::default()).is_err());
    reseal(&mut invalid);
    assert!(Trainer::from_checkpoint_bytes(&invalid, Default::default()).is_err());
    Ok(())
}

#[test]
fn integrity_valid_but_malformed_metadata_is_rejected() -> Result<()> {
    let bytes = fixture()?.to_checkpoint_bytes(Default::default())?;
    // Header 26 bytes; payload begins with dtype, input size, RNG/progress
    // metadata, SGD tag + two scalars, then one linear layer.
    let mut bad = bytes.clone();
    bad[26] = 255;
    reseal(&mut bad);
    assert!(Trainer::from_checkpoint_bytes(&bad, Default::default()).is_err());
    bad = bytes.clone();
    bad[27..35].copy_from_slice(&u64::MAX.to_le_bytes());
    reseal(&mut bad);
    assert!(Trainer::from_checkpoint_bytes(&bad, Default::default()).is_err());
    // dtype(1)+input(8)+four u64(32)+SGD tag(1)+two f64(16)+layer count(8)=66.
    let first_layer = 26 + 66;
    bad = bytes.clone();
    bad[first_layer] = 255;
    reseal(&mut bad);
    assert!(Trainer::from_checkpoint_bytes(&bad, Default::default()).is_err());
    // Linear spec 10 bytes, parameter count 8, first name length 8.
    let name_start = first_layer + 10 + 8 + 8;
    bad = bytes.clone();
    bad[name_start] ^= 1;
    reseal(&mut bad);
    assert!(Trainer::from_checkpoint_bytes(&bad, Default::default()).is_err());
    // First name "layers.0.weight" has 15 bytes; bool + dtype tag precede rank.
    let rank = name_start + "layers.0.weight".len() + 2;
    bad = bytes.clone();
    bad[rank..rank + 8].copy_from_slice(&u64::MAX.to_le_bytes());
    reseal(&mut bad);
    assert!(Trainer::from_checkpoint_bytes(&bad, Default::default()).is_err());
    Ok(())
}

#[test]
fn every_resource_limit_blocks_decode_before_unbounded_allocations() -> Result<()> {
    let a = fixture()?;
    let bytes = a.to_checkpoint_bytes(Default::default())?;
    let d = CheckpointLimits::default();
    for limits in [
        CheckpointLimits {
            max_file_bytes: bytes.len() - 1,
            ..d
        },
        CheckpointLimits { max_layers: 0, ..d },
        CheckpointLimits {
            max_parameters: 1,
            ..d
        },
        CheckpointLimits {
            max_tensor_elements: 3,
            ..d
        },
        CheckpointLimits { max_axis: 1, ..d },
        CheckpointLimits { max_rank: 1, ..d },
        CheckpointLimits {
            max_name_bytes: 3,
            ..d
        },
    ] {
        assert!(
            Trainer::from_checkpoint_bytes(&bytes, limits).is_err(),
            "{limits:?}"
        );
        assert!(a.to_checkpoint_bytes(limits).is_err(), "{limits:?}");
    }
    Ok(())
}

static COUNTER: AtomicU64 = AtomicU64::new(0);
struct TempDir(PathBuf);
impl TempDir {
    fn new() -> Self {
        let path = std::env::temp_dir().join(format!(
            "aixr_nn_checkpoint_test_{}_{}",
            std::process::id(),
            COUNTER.fetch_add(1, Ordering::Relaxed)
        ));
        fs::create_dir(&path).unwrap();
        Self(path)
    }
}
impl Drop for TempDir {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.0);
    }
}

#[test]
fn atomic_save_replaces_existing_file_and_failure_does_not_leave_temp() -> Result<()> {
    let dir = TempDir::new();
    let path = dir.0.join("network.axnn");
    let mut net = fixture()?;
    net.save_checkpoint(&path)?;
    let before = fs::read(&path).unwrap();
    let batch = Batch::new(
        Tensor::from_f32(vec![1., 2.], &[1, 2])?,
        Targets::Classes(vec![0]),
    )?;
    net.train_batch(&batch)?;
    net.save_checkpoint(&path)?;
    assert_ne!(fs::read(&path).unwrap(), before);
    let loaded = Trainer::load_checkpoint(&path)?;
    assert_eq!(
        loaded.to_checkpoint_bytes(Default::default())?,
        net.to_checkpoint_bytes(Default::default())?
    );
    assert_eq!(loaded.step_count(), 1);
    let occupied = dir.0.join("occupied");
    fs::create_dir(&occupied).unwrap();
    assert!(net.save_checkpoint(&occupied).is_err());
    assert!(occupied.is_dir());
    let mut names: Vec<_> = fs::read_dir(&dir.0)
        .unwrap()
        .map(|e| e.unwrap().file_name().to_string_lossy().to_string())
        .collect();
    names.sort();
    assert_eq!(names, vec!["network.axnn", "occupied"]);
    let limits = CheckpointLimits {
        max_file_bytes: 10,
        ..Default::default()
    };
    assert!(Trainer::load_checkpoint_with_limits(&path, limits).is_err());
    Ok(())
}
