use aixr_gguf::Type;

/// Produce a block from independently generated logical scales and quant
/// codes, and compute its mathematical value in F64 before any packing.
pub fn make(dtype: Type, seed: usize) -> (Vec<u8>, Vec<f64>) {
    let mut block = vec![0; dtype.block().1];
    let z = |i: usize| ((i * 13 + (i / 7) * 5 + seed * 11) % 251) as i32;
    let d = if seed.is_multiple_of(2) {
        0.125
    } else {
        -0.125
    };
    let min = 0.03125;
    let db = if d > 0. { 0x3000u16 } else { 0xb000 }.to_le_bytes();
    let mb = 0x2800u16.to_le_bytes();
    let mut values = Vec::new();
    match dtype {
        Type::Q2K => {
            block[80..82].copy_from_slice(&db);
            block[82..84].copy_from_slice(&mb);
            for g in 0..16 {
                let sc = (z(g) % 16) as u8;
                let m = (z(g + 23) % 16) as u8;
                block[g] = sc | (m << 4);
                for l in 0..16 {
                    let quant = (z(g * 16 + l + 39) % 4) as u8;
                    block[16 + (g / 8) * 32 + (g % 2) * 16 + l] |= quant << ((g % 8) / 2 * 2);
                    values.push(d * f64::from(sc) * f64::from(quant) - min * f64::from(m));
                }
            }
        }
        Type::Q3K => {
            block[108..].copy_from_slice(&db);
            for g in 0..16 {
                let sc = (z(g + 16) % 64) as u8;
                block[96 + g % 8] |= (sc & 15) << (g / 8 * 4);
                block[104 + g % 4] |= (sc >> 4) << (g / 4 * 2);
                for l in 0..16 {
                    let v = (z(g * 16 + l + 61) % 8) as u8;
                    let slot = (g % 2) * 16 + l;
                    block[32 + (g / 8) * 32 + slot] |= (v % 4) << ((g % 8) / 2 * 2);
                    if v >= 4 {
                        block[slot] |= 1 << (g / 2);
                    }
                    values.push(d * (f64::from(sc) - 32.) * (f64::from(v) - 4.));
                }
            }
        }
        Type::Q4K | Type::Q5K => {
            block[..2].copy_from_slice(&db);
            block[2..4].copy_from_slice(&mb);
            let bits = if dtype == Type::Q4K { 4 } else { 5 };
            let offset = if bits == 4 { 16 } else { 48 };
            for g in 0..8 {
                let sc = (z(g + 19) % 64) as u8;
                let m = (z(g + 31) % 64) as u8;
                if g < 4 {
                    block[4 + g] |= sc;
                    block[8 + g] |= m;
                } else {
                    block[4 + g - 4] |= (sc >> 4) << 6;
                    block[8 + g - 4] |= (m >> 4) << 6;
                    block[12 + g - 4] = (m & 15) << 4 | sc & 15;
                }
                for l in 0..32 {
                    let v = (z(g * 32 + l + 51) % (1 << bits)) as u8;
                    block[offset + g / 2 * 32 + l] |= (v & 15) << (g % 2 * 4);
                    if bits == 5 && v >= 16 {
                        block[16 + l] |= 1 << g;
                    }
                    values.push(d * f64::from(sc) * f64::from(v) - min * f64::from(m));
                }
            }
        }
        Type::Q6K => {
            block[208..].copy_from_slice(&db);
            for g in 0..16 {
                let scale = (z(g + 71) - 125) as i8;
                block[192 + g] = scale as u8;
                for l in 0..16 {
                    let logical = g * 16 + l;
                    let v = (z(logical + 19) % 64) as u8;
                    let page = logical / 128;
                    let quarter = (logical % 128) / 32;
                    let lane = logical % 32;
                    block[page * 64 + quarter % 2 * 32 + lane] |= (v & 15) << (quarter / 2 * 4);
                    block[128 + page * 32 + lane] |= (v >> 4) << (quarter * 2);
                    values.push(d * f64::from(scale) * (f64::from(v) - 32.));
                }
            }
        }
        Type::Q8K => {
            block[..4].copy_from_slice(&(d as f32).to_le_bytes());
            for g in 0..16 {
                let mut sum = 0i16;
                for l in 0..16 {
                    let val = (z(g * 16 + l + 97) - 125) as i8;
                    block[4 + g * 16 + l] = val as u8;
                    sum += i16::from(val);
                    values.push(d * f64::from(val));
                }
                block[260 + g * 2..262 + g * 2].copy_from_slice(&sum.to_le_bytes());
            }
        }
        _ => unreachable!(),
    }
    (block, values)
}
