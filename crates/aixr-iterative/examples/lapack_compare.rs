use aixr_iterative::*;
use std::{
    io::Write,
    process::{Command, Stdio},
};
fn main() -> std::result::Result<(), Box<dyn std::error::Error>> {
    let path = std::env::args()
        .nth(1)
        .ok_or("provide path to optional LAPACK oracle")?;
    let mut rng = 0x813a_u64;
    let mut next = || {
        rng = rng.wrapping_mul(6364136223846793005).wrapping_add(1);
        ((rng >> 32) % 2049) as f64 / 1024. - 1.
    };
    for n in [3, 11, 29, 63] {
        let u: Vec<_> = (0..n * n).map(|_| next()).collect();
        let a: Vec<f64> = (0..n * n)
            .map(|i| {
                let (r, c) = (i / n, i % n);
                (0..n).map(|k| u[k * n + r] * u[k * n + c]).sum::<f64>()
                    + if r == c { 0.5 } else { 0. }
            })
            .collect();
        let b: Vec<_> = (0..n).map(|_| next()).collect();
        let t = Tensor::from_f64(a.clone(), &[n, n])?;
        let rhs = Tensor::from_f64(b.clone(), &[n])?;
        let e = symmetric_eigen(&t, EigenConfig::default())?;
        let cg = conjugate_gradient(
            &t,
            &rhs,
            None,
            CgConfig {
                relative_tolerance: 1e-12,
                preconditioner: Preconditioner::Jacobi,
                ..Default::default()
            },
        )?;
        assert_eq!(cg.status, CgStatus::Converged);
        let mut child = Command::new(&path)
            .stdin(Stdio::piped())
            .stdout(Stdio::piped())
            .spawn()?;
        {
            let mut stdin = child.stdin.take().ok_or("missing stdin")?;
            writeln!(stdin, "{n}")?;
            for x in a.iter().chain(&b) {
                writeln!(stdin, "{x:.17e}")?;
            }
        }
        let output = child.wait_with_output()?;
        if !output.status.success() {
            return Err("LAPACK oracle failed".into());
        }
        let values: Vec<f64> = String::from_utf8(output.stdout)?
            .split_whitespace()
            .map(str::parse)
            .collect::<std::result::Result<_, _>>()?;
        assert_eq!(values.len(), 2 * n);
        let ev = e.eigenvalues.to_vec_f64()?;
        let x = cg.solution.to_vec_f64()?;
        let ev_err = ev
            .iter()
            .zip(&values[..n])
            .map(|(x, y)| (x - y).abs())
            .fold(0., f64::max);
        let x_err = x
            .iter()
            .zip(&values[n..])
            .map(|(x, y)| (x - y).abs())
            .fold(0., f64::max);
        assert!(ev_err < 1e-10 * n as f64);
        assert!(x_err < 1e-9);
        println!("n={n}: Jacobi sweeps={} eigenvalue max error={ev_err:.9e}; CG iterations={} solution max error={x_err:.9e}; true residual={:.9e}",e.sweeps,cg.iterations,cg.residual_norm);
    }
    Ok(())
}
