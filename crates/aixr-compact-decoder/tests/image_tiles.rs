use aixr_compact_decoder::native_prompt::{image_tiles::*, siglip::VisionModel};
#[path = "support/vision_fixture.rs"]
mod vision_fixture;
use vision_fixture::vision_weights;
fn fixture(w: usize, h: usize) -> Vec<u8> {
    let mut b = format!("P6\n# test raster\n{w} {h}\n255\n").into_bytes();
    b.extend((0..w * h * 3).map(|i| ((i * 31 + 10) % 256) as u8));
    b
}
/// Independent rational bilinear sampling (all coordinates, coefficients and
/// rounding evaluated as four products, not the native separable sums).
fn rational(src: &Image, w: usize, h: usize) -> Vec<u8> {
    let ax = |i: usize, target: usize, source: usize| {
        let d = 2 * target;
        let n = ((2 * i + 1) * source)
            .saturating_sub(target)
            .min((source - 1) * d);
        (n / d, (n / d + 1).min(source - 1), n % d, d)
    };
    let mut out = Vec::new();
    for y in 0..h {
        let (a, b, fy, dy) = ax(y, h, src.height());
        for x in 0..w {
            let (c, d, fx, dx) = ax(x, w, src.width());
            for k in 0..3 {
                let p = |x, y| usize::from(src.bytes()[(y * src.width() + x) * 3 + k]);
                let n = p(c, a) * (dx - fx) * (dy - fy)
                    + p(d, a) * fx * (dy - fy)
                    + p(c, b) * (dx - fx) * fy
                    + p(d, b) * fx * fy;
                out.push(((n + dx * dy / 2) / (dx * dy)) as u8);
            }
        }
    }
    out
}
#[test]
fn resize_rational_and_malformed_ppm() {
    let l = ImageLimits::default();
    let mut n = 0;
    let mut tie = 0;
    for a in 1..9 {
        for b in 1..8 {
            let src = decode_ppm(&fixture(a, b), l).unwrap();
            for w in [1, 2, 4, 7, 11] {
                for h in [1, 3, 5, 8] {
                    let y = resize(&src, w, h, l).unwrap();
                    for (&a, &b) in y.bytes().iter().zip(rational(&src, w, h).iter()) {
                        let d = a.abs_diff(b);
                        assert_eq!(d, 0);
                        tie += usize::from(d != 0);
                        n += 1;
                    }
                }
            }
        }
    }
    eprintln!("native bilinear pixels {n}, rounding ties differing by 1: {tie}");
    assert!(decode_ppm(b"P6 1 1 255\n\x01\x02", l).is_err());
    assert!(decode_ppm(b"P6 1 1 256\n\x01\x02\x03", l).is_err());
    assert!(decode_ppm(b"P6 1 1 255\n\x01\x02\x03\x04", l).is_err());
    assert_eq!(decode_ppm(b"P6 1 1 255\n\n# ", l).unwrap().bytes(), b"\n# ");
}
#[test]
fn tile_layout_matches_independent_geometry_and_raster() {
    let l = ImageLimits::default();
    let mut n = 0;
    for (w, h) in [(3, 7), (7, 3), (5, 5), (1, 9), (9, 1), (9, 8)] {
        let image = decode_ppm(&fixture(w, h), l).unwrap();
        let t = tile(&image, 12, 4, l).unwrap();
        assert_eq!(t.tiles.len(), 1 + t.rows * t.cols);
        assert_eq!(t.tiles[0].slot, Slot::Overview);
        assert_eq!(t.resized[if w >= h { 0 } else { 1 }], 12);
        let intermediate = resize(&image, t.resized[0], t.resized[1], l).unwrap();
        let expected = resize(&intermediate, 4 * t.cols, 4 * t.rows, l).unwrap();
        let mut reconstructed = vec![0; expected.bytes().len()];
        for (i, tile) in t.tiles.iter().skip(1).enumerate() {
            let (row, col) = (i / t.cols, i % t.cols);
            assert_eq!(tile.slot, Slot::Tile { row, col });
            for y in 0..4 {
                let start = ((row * 4 + y) * 4 * t.cols + col * 4) * 3;
                reconstructed[start..start + 12]
                    .copy_from_slice(&tile.image.bytes()[y * 12..(y + 1) * 12]);
            }
        }
        n += reconstructed.len();
        assert_eq!(reconstructed, expected.bytes());
        assert_eq!(t.tiles[0].image, resize(&expected, 4, 4, l).unwrap());
        assert!(tile(&image, 12, 4, ImageLimits { max_tiles: 1, ..l }).is_err());
        assert!(tile(
            &image,
            12,
            4,
            ImageLimits {
                max_stage_bytes: 1,
                ..l
            }
        )
        .is_err());
    }
    eprintln!("exact reconstructed tile payload {n} bytes");
}

#[test]
fn native_entire_image_tile_encoder_path() {
    let raw = vision_weights(3);
    let model = VisionModel::load(&raw, Default::default()).unwrap();
    let l = ImageLimits::default();
    let src = decode_ppm(&fixture(9, 5), l).unwrap();
    let tiles = tile(&src, 8, 4, l).unwrap();
    let output = encode(&model, &tiles, l, || false).unwrap();
    assert_eq!(output.len(), 3);
    let mut scalars = 0;
    for (t, y) in tiles.tiles.iter().zip(output) {
        assert_eq!(t.slot, y.slot);
        let direct = model.encode_crop(t.image.view(), [0, 0], || false).unwrap();
        assert_eq!(y.output.features, direct.features);
        assert_eq!(y.output.embeddings, direct.embeddings);
        assert_eq!(y.output.embeddings.len(), 1);
        assert_eq!(y.output.embeddings[0].values.len(), 3);
        scalars += y.output.features.len() + 3;
    }
    assert!(encode(
        &model,
        &tiles,
        ImageLimits {
            max_embedding_scalars: 1,
            ..l
        },
        || false
    )
    .is_err());
    assert!(encode(&model, &tiles, l, || true).is_err());
    eprintln!("tile vision native direct exact {scalars} scalars");
}
