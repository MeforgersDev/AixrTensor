//! Standalone optional comparison; not part of the Aixr runtime.
use aixr_integer::{Arithmetic, Compare, I32Tensor, I64Tensor, OverflowPolicy, U8Tensor};
use candle_core::{Device, Tensor};
type R = Result<(), Box<dyn std::error::Error>>;
fn main() -> R {
    let cpu = &Device::Cpu;
    let a: Vec<i64> = (0..35).map(|i| ((i * 13) % 29) as i64 - 14).collect();
    let b = vec![-3_i64, 4, 7, 1, -8, 5, 2];
    let x = I64Tensor::from_vec(a.clone(), &[5, 7])?;
    let y = I64Tensor::from_vec(b.clone(), &[7])?;
    let c = Tensor::from_vec(a, (5, 7), cpu)?;
    let d = Tensor::from_vec(b, 7, cpu)?;
    for (op, reference) in [
        (Arithmetic::Add, c.broadcast_add(&d)?),
        (Arithmetic::Sub, c.broadcast_sub(&d)?),
        (Arithmetic::Mul, c.broadcast_mul(&d)?),
        (Arithmetic::Div, c.broadcast_div(&d)?),
    ] {
        assert_eq!(
            x.arithmetic(&y, op, OverflowPolicy::Checked)?.to_vec()?,
            reference.flatten_all()?.to_vec1::<i64>()?
        );
    }
    assert_eq!(
        x.compare(&y, Compare::Gt)?.to_integer::<u8>()?.to_vec()?,
        c.broadcast_gt(&d)?.flatten_all()?.to_vec1::<u8>()?
    );
    let ids: Vec<i64> = (0..25).map(|i| ((i * 3) % 7) as i64).collect();
    let ai = I64Tensor::from_vec(ids.clone(), &[5, 5])?;
    let ci = Tensor::from_vec(ids, (5, 5), cpu)?;
    assert_eq!(
        x.gather(1, &ai)?.to_vec()?,
        c.gather(&ci, 1)?.flatten_all()?.to_vec1::<i64>()?
    );
    let src = vec![2_i64; 25];
    let ax = I64Tensor::from_vec(src.clone(), &[5, 5])?;
    let cx = Tensor::from_vec(src, (5, 5), cpu)?;
    assert_eq!(
        x.scatter_add(1, &ai, &ax, OverflowPolicy::Checked)?
            .to_vec()?,
        c.scatter_add(&ci, &cx, 1)?
            .flatten_all()?
            .to_vec1::<i64>()?
    );
    let a = vec![-4_i32, 7, 1, 3];
    let b = vec![2_i32, -5, 8, 1];
    let x = I32Tensor::from_vec(a.clone(), &[2, 2])?;
    let y = I32Tensor::from_vec(b.clone(), &[2, 2])?;
    let c = Tensor::from_vec(a, (2, 2), cpu)?;
    let d = Tensor::from_vec(b, (2, 2), cpu)?;
    assert_eq!(
        x.arithmetic(&y, Arithmetic::Mul, OverflowPolicy::Checked)?
            .to_vec()?,
        c.mul(&d)?.flatten_all()?.to_vec1::<i32>()?
    );
    let a = vec![4_u8, 7, 1, 3];
    let b = vec![2_u8, 5, 8, 1];
    let x = U8Tensor::from_vec(a.clone(), &[2, 2])?;
    let y = U8Tensor::from_vec(b.clone(), &[2, 2])?;
    let c = Tensor::from_vec(a, (2, 2), cpu)?;
    let d = Tensor::from_vec(b, (2, 2), cpu)?;
    assert_eq!(
        x.arithmetic(&y, Arithmetic::Mul, OverflowPolicy::Checked)?
            .to_vec()?,
        c.mul(&d)?.flatten_all()?.to_vec1::<u8>()?
    );
    println!("Candle exact parity: 9 operation cases, 243 integer/Boolean-result values (finite in-range inputs).");
    Ok(())
}
