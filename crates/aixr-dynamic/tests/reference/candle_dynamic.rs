//! Optional external comparison harness, never linked into production.
use aixr_graph::{schema::{TensorData,TensorSet,FloatType,Scalar},Limits};
use candle_core::{Device,Tensor};
use std::error::Error;
fn input(shape:Vec<usize>,data:Vec<f32>)->TensorData{TensorData{shape,dtype:FloatType::F32,data:data.into_iter().map(|x|Scalar::Number(f64::from(x))).collect()}}
fn main()->Result<(),Box<dyn Error>>{
    let l=Limits::default();
    let bytes=std::fs::read(std::env::args().nth(1).ok_or("expected dynamic fixture path")?)?;
    let graph=aixr_dynamic::parse(&bytes,&l)?;
    let device=Device::Cpu;
    for (b,k,n) in [(1,3,2),(2,3,2),(5,7,4),(3,1,8)]{
        let x:Vec<f32>=(0..b*k).map(|i|(i as i32%7-3) as f32).collect();
        let w:Vec<f32>=(0..k*n).map(|i|(i as i32%5-2) as f32).collect();
        let bias:Vec<f32>=(0..n).map(|i|(i as i32-1) as f32).collect();
        let external:TensorSet=[("X".into(),input(vec![b,k],x.clone())),("W".into(),input(vec![k,n],w.clone())),("bias".into(),input(vec![n],bias.clone()))].into();
        let actual=aixr_dynamic::run(&graph,&external,&l)?;
        let x=Tensor::from_vec(x,(b,k),&device)?;
        let w=Tensor::from_vec(w,(k,n),&device)?;
        let bias=Tensor::from_vec(bias,n,&device)?;
        let result=x.matmul(&w)?.broadcast_add(&bias)?.relu()?;
        let flat=result.reshape(b*n)?.to_vec1::<f32>()?;
        let observed:Vec<_>=actual.outputs["flat"].data.iter().map(|x|x.value() as f32).collect();
        assert_eq!(result.dims(),&[b,n]);
        assert_eq!(flat,observed);
        println!("shape=({b},{k},{n}) exact_values={} PASS",flat.len());
    }
    Ok(())
}
