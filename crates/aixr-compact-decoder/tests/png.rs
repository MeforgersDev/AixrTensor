use aixr_compact_decoder::native_prompt::{image_tiles::tile, png::*};

fn crc(b: &[u8]) -> u32 {
    let mut state = !0u32;
    for &v in b {
        state ^= u32::from(v);
        for _ in 0..8 {
            state = if state & 1 == 1 {
                (state >> 1) ^ 0xedb88320
            } else {
                state >> 1
            };
        }
    }
    !state
}
fn chunk(out: &mut Vec<u8>, kind: &[u8; 4], data: &[u8]) {
    out.extend_from_slice(&(data.len() as u32).to_be_bytes());
    let start = out.len();
    out.extend_from_slice(kind);
    out.extend_from_slice(data);
    out.extend_from_slice(&crc(&out[start..]).to_be_bytes());
}
fn zlib(raw: &[u8]) -> Vec<u8> {
    let mut out = vec![0x78, 1];
    let n = raw.len() as u16;
    out.push(1);
    out.extend(n.to_le_bytes());
    out.extend((!n).to_le_bytes());
    out.extend(raw);
    let a = (1 + raw.iter().map(|&b| u32::from(b)).sum::<u32>()) % 65521;
    let b = (raw.len() as u64
        + raw
            .iter()
            .enumerate()
            .map(|(i, &x)| (raw.len() - i) as u64 * u64::from(x))
            .sum::<u64>())
        % 65521;
    out.extend(((b as u32) << 16 | a).to_be_bytes());
    out
}
#[allow(clippy::too_many_arguments)]
fn file(
    w: u32,
    h: u32,
    depth: u8,
    color: u8,
    interlace: bool,
    p: Option<&[u8]>,
    t: Option<&[u8]>,
    raw: &[u8],
) -> Vec<u8> {
    let mut data = b"\x89PNG\r\n\x1a\n".to_vec();
    let mut header = w.to_be_bytes().to_vec();
    header.extend(h.to_be_bytes());
    header.extend([depth, color, 0, 0, u8::from(interlace)]);
    chunk(&mut data, b"IHDR", &header);
    if let Some(p) = p {
        chunk(&mut data, b"PLTE", p);
    }
    if let Some(t) = t {
        chunk(&mut data, b"tRNS", t);
    }
    let z = zlib(raw);
    // Deliberately split the zlib header/trailer and the deflate block at
    // multiple arbitrary PNG IDAT boundaries.
    for part in z.chunks(7) {
        chunk(&mut data, b"IDAT", part);
    }
    chunk(&mut data, b"IEND", &[]);
    data
}
fn predictors(a: u8, b: u8, c: u8) -> [u8; 5] {
    let p = i16::from(a) + i16::from(b) - i16::from(c);
    let choice = [a, b, c]
        .into_iter()
        .min_by_key(|v| (p - i16::from(*v)).abs())
        .unwrap();
    [0, a, b, ((u16::from(a) + u16::from(b)) / 2) as u8, choice]
}
#[test]
fn rgb_all_filters_and_adam7() {
    let mut total = 0;
    for w in [1usize, 2, 5, 9, 17] {
        for h in [1usize, 3, 8, 13] {
            let rgb: Vec<u8> = (0..w * h * 3)
                .map(|i| ((i * 73 + i / 5 * 11 + 17) % 256) as u8)
                .collect();
            for interlace in [false, true] {
                let passes = if interlace {
                    vec![
                        (0, 0, 8, 8),
                        (4, 0, 8, 8),
                        (0, 4, 4, 8),
                        (2, 0, 4, 4),
                        (0, 2, 2, 4),
                        (1, 0, 2, 2),
                        (0, 1, 1, 2),
                    ]
                } else {
                    vec![(0, 0, 1, 1)]
                };
                for offset in 0..5 {
                    let mut raw = Vec::new();
                    for (sx, sy, dx, dy) in &passes {
                        let xs: Vec<_> = (*sx..w).step_by(*dx).collect();
                        let ys: Vec<_> = (*sy..h).step_by(*dy).collect();
                        if xs.is_empty() || ys.is_empty() {
                            continue;
                        }
                        let mut prev = vec![0u8; xs.len() * 3];
                        for (i, y) in ys.iter().enumerate() {
                            let row: Vec<_> = xs
                                .iter()
                                .flat_map(|x| {
                                    rgb[(y * w + x) * 3..(y * w + x) * 3 + 3].iter().copied()
                                })
                                .collect();
                            let f = (i + offset) % 5;
                            raw.push(f as u8);
                            for j in 0..row.len() {
                                let a = if j >= 3 { row[j - 3] } else { 0 };
                                let c = if j >= 3 { prev[j - 3] } else { 0 };
                                raw.push(row[j].wrapping_sub(predictors(a, prev[j], c)[f]));
                            }
                            prev = row;
                        }
                    }
                    let data = file(w as u32, h as u32, 8, 2, interlace, None, None, &raw);
                    let img = decode(&data, Default::default()).unwrap();
                    assert_eq!((img.width(), img.height()), (w, h));
                    assert_eq!(img.bytes(), rgb);
                    total += rgb.len();
                }
            }
        }
    }
    eprintln!("RGB flat/Adam7 all filters exact {total} scalars");
}
#[test]
fn packed_gray_palette_alpha_and_16bit() {
    let options = PngOptions {
        background: [10, 40, 70],
        ..Default::default()
    };
    let gray = file(4, 1, 2, 0, false, None, Some(&[0, 1]), &[0, 0b00011011]);
    assert_eq!(
        decode(&gray, options).unwrap().bytes(),
        [0, 0, 0, 10, 40, 70, 170, 170, 170, 255, 255, 255]
    );
    let mono = file(8, 1, 1, 0, false, None, None, &[0, 0b10100101]);
    let expected = [255, 0, 255, 0, 0, 255, 0, 255]
        .into_iter()
        .flat_map(|x| [x; 3])
        .collect::<Vec<_>>();
    assert_eq!(decode(&mono, options).unwrap().bytes(), expected);
    let gray4 = file(3, 1, 4, 0, false, None, None, &[0, 0x18, 0xf0]);
    assert_eq!(
        decode(&gray4, options).unwrap().bytes(),
        [17, 17, 17, 136, 136, 136, 255, 255, 255]
    );
    let p = [255, 0, 0, 0, 255, 0, 0, 0, 255, 255, 255, 255];
    let indexed = file(
        4,
        1,
        2,
        3,
        false,
        Some(&p),
        Some(&[255, 0, 128]),
        &[0, 0b00011011],
    );
    assert_eq!(
        decode(&indexed, options).unwrap().bytes(),
        [255, 0, 0, 10, 40, 70, 5, 20, 163, 255, 255, 255]
    );
    let alpha = file(2, 1, 8, 4, false, None, None, &[0, 0, 0, 200, 255]);
    assert_eq!(
        decode(&alpha, options).unwrap().bytes(),
        [10, 40, 70, 200, 200, 200]
    );
    let rgba16 = file(
        2,
        1,
        16,
        6,
        false,
        None,
        None,
        &[
            0, 255, 255, 0, 0, 128, 0, 128, 0, 255, 255, 255, 255, 255, 255, 0, 0,
        ],
    );
    assert_eq!(
        decode(&rgba16, options).unwrap().bytes(),
        [133, 20, 99, 10, 40, 70]
    );
    let rgb16 = file(
        2,
        1,
        16,
        2,
        false,
        None,
        Some(&[0, 0, 0, 1, 0, 2]),
        &[0, 0, 0, 0, 1, 0, 2, 255, 255, 128, 0, 0, 0],
    );
    assert_eq!(
        decode(&rgb16, options).unwrap().bytes(),
        [10, 40, 70, 255, 128, 0]
    );
    let gray16 = file(3, 1, 16, 0, false, None, None, &[0, 0, 0, 128, 0, 255, 255]);
    assert_eq!(
        decode(&gray16, options).unwrap().bytes(),
        [0, 0, 0, 128, 128, 128, 255, 255, 255]
    );
    let img = decode_image(&rgb16, options).unwrap();
    let tiles = tile(&img, 4, 2, options.image).unwrap();
    assert_eq!(tiles.tiles.len(), 3);
}
#[test]
fn malformed_and_caps() {
    let raw = [0, 1, 2, 3];
    let png = file(1, 1, 8, 2, false, None, None, &raw);
    let l = PngOptions::default();
    for n in 0..png.len() {
        assert!(decode(&png[..n], l).is_err(), "accepted truncation {n}");
    }
    let mut tail = png.clone();
    tail.push(0);
    assert!(decode(&tail, l).is_err());
    let mut bad = png.clone();
    bad[29] ^= 1;
    assert!(decode(&bad, l).is_err());
    let mut unknown = png[..33].to_vec();
    chunk(&mut unknown, b"ABCD", &[]);
    unknown.extend_from_slice(&png[33..]);
    assert!(decode(&unknown, l).is_err());
    let mut ancillary = png[..33].to_vec();
    chunk(&mut ancillary, b"abCd", &[1, 2, 3]);
    ancillary.extend_from_slice(&png[33..]);
    assert_eq!(decode(&ancillary, l).unwrap().bytes(), [1, 2, 3]);
    assert!(decode(&png, PngOptions { max_chunks: 1, ..l }).is_err());
    assert!(decode(
        &png,
        PngOptions {
            image: aixr_compact_decoder::native_prompt::image_tiles::ImageLimits {
                max_stage_bytes: 1,
                ..l.image
            },
            ..l
        }
    )
    .is_err());
    assert!(decode(&file(1, 1, 8, 2, false, None, None, &[5, 1, 2, 3]), l).is_err());
    assert!(decode(&file(1, 1, 8, 2, false, None, None, &[0, 1, 2, 3, 4]), l).is_err());
    assert!(decode(&file(1, 1, 8, 2, false, None, None, &[0, 1, 2]), l).is_err());
    assert!(decode(
        &file(1, 1, 2, 3, false, Some(&[0, 0, 0]), None, &[0, 0b11000000]),
        l
    )
    .is_err());
    assert!(decode(&file(1, 1, 2, 3, false, None, None, &[0, 0]), l).is_err());
    assert!(decode(
        &file(1, 1, 8, 6, false, None, Some(&[0]), &[0, 0, 0, 0, 0]),
        l
    )
    .is_err());
    assert!(decode_image(b"\xff\xd8", l).is_err());
    assert!(decode(&file(1, 1, 8, 0, false, Some(&[0, 0, 0]), None, &[0, 0]), l).is_err());
    let mut bad_z = png[..33].to_vec();
    let mut z = zlib(&raw);
    *z.last_mut().unwrap() ^= 1;
    chunk(&mut bad_z, b"IDAT", &z);
    chunk(&mut bad_z, b"IEND", &[]);
    assert!(decode(&bad_z, l).is_err());
    let mut separated = png[..33].to_vec();
    let z = zlib(&raw);
    chunk(&mut separated, b"IDAT", &z[..4]);
    chunk(&mut separated, b"abCd", &[]);
    chunk(&mut separated, b"IDAT", &z[4..]);
    chunk(&mut separated, b"IEND", &[]);
    assert!(decode(&separated, l).is_err());
}
#[test]
#[ignore = "external PNG fixture directory prepared by reference script"]
fn external_png_pixel_oracle() {
    let root = std::path::PathBuf::from(std::env::var_os("AIXR_PNG_FIXTURES").unwrap());
    let list = std::fs::read_to_string(root.join("manifest.tsv")).unwrap();
    let mut n = 0;
    let mut files = 0;
    for line in list.lines() {
        let fields: Vec<_> = line.split('\t').collect();
        assert_eq!(fields.len(), 4);
        let raw = std::fs::read(root.join(fields[0])).unwrap();
        let expected = std::fs::read(root.join(fields[1])).unwrap();
        let image =
            decode(&raw, Default::default()).unwrap_or_else(|e| panic!("{}: {e}", fields[0]));
        assert_eq!(
            (image.width(), image.height()),
            (fields[2].parse().unwrap(), fields[3].parse().unwrap())
        );
        assert_eq!(image.bytes(), expected, "{}", fields[0]);
        n += expected.len();
        files += 1;
    }
    assert!(files >= 8);
    eprintln!("external PNG actual {files} fixtures, {n} exact RGB scalars");
}

#[test]
#[ignore = "actual pinned pretrained SmolVLM vision checkpoint and PngSuite fixture"]
fn actual_png_to_pretrained_vision_crop() {
    use aixr_compact_decoder::native_prompt::{
        image_tiles::{decode_ppm, resize},
        siglip::VisionModel,
        Limits,
    };
    let root = std::path::PathBuf::from(std::env::var_os("AIXR_PNG_FIXTURES").unwrap());
    let model_path = std::env::var_os("AIXR_PNG_PRETRAINED").unwrap();
    let raw = std::fs::read(root.join("basn2c08.png")).unwrap();
    let expected = std::fs::read(root.join("basn2c08.png.rgb")).unwrap();
    let options = PngOptions::default();
    let image = decode(&raw, options).unwrap();
    let mut ppm = format!("P6\n{} {}\n255\n", image.width(), image.height()).into_bytes();
    ppm.extend(expected);
    let independent = decode_ppm(&ppm, options.image).unwrap();
    assert_eq!(image, independent);
    let t = tile(&image, 64, 64, options.image).unwrap();
    assert_eq!(t.tiles.len(), 2);
    let crop = &t.tiles[0].image;
    let oracle = resize(&independent, 64, 64, options.image).unwrap();
    assert_eq!(*crop, oracle);
    let weights = std::fs::read(model_path).unwrap();
    let m = VisionModel::load(
        &weights,
        Limits {
            max_weights: 120_000_000,
            max_work: 2_000_000_000,
            ..Default::default()
        },
    )
    .unwrap();
    assert_eq!(m.geometry().layers, 12);
    let vision = m.encode_crop(crop.view(), [0, 0], || false).unwrap();
    assert_eq!(vision.embeddings.len(), 1);
    assert_eq!(vision.embeddings[0].values.len(), 576);
    assert!(vision.features.iter().all(|v| v.is_finite()));
    assert!(vision.embeddings[0].values.iter().all(|v| v.is_finite()));
    assert!(vision.embeddings[0].values.iter().any(|v| v.abs() > 1e-4));
    eprintln!(
        "actual pretrained PNG crop {:?}: {} feature, {} projected scalars; stats {:?}",
        m.geometry(),
        vision.features.len(),
        vision.embeddings[0].values.len(),
        vision.stats
    );
}
