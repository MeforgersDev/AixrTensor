use aixr_graph::schema::{Attributes, FloatType, Graph, Input, Node, Operation, Scalar, TensorSet};
use aixr_runtime::{JobPhase, Runtime, RuntimeConfig};
use std::time::Duration;
fn main() -> aixr_runtime::Result<()> {
    let runtime = Runtime::new(RuntimeConfig::bounded(1 << 20, 2))?;
    let session = runtime.open_session()?;
    let input = |id: &str, shape: Vec<usize>, values: &[f64]| Input {
        id: id.into(),
        shape,
        dtype: FloatType::F32,
        data: Some(values.iter().copied().map(Scalar::from_value).collect()),
    };
    let graph = Graph {
        version: 1,
        inputs: vec![
            input("a", vec![2, 2], &[1., 2., 3., 4.]),
            input("b", vec![2, 2], &[5., 6., 7., 8.]),
        ],
        nodes: vec![Node {
            id: "matmul".into(),
            op: Operation::Matmul,
            inputs: vec!["a".into(), "b".into()],
            attrs: Attributes::default(),
        }],
        outputs: vec!["matmul".into()],
    };
    let event = runtime.submit_graph(session, runtime.cpu_device(), graph, TensorSet::new())?;
    let result = runtime.wait(session, event, Duration::from_secs(10))?;
    let JobPhase::Succeeded(outputs) = result.phase else {
        return Err(aixr_runtime::Error::GraphExecution(format!(
            "{:?}",
            result.phase
        )));
    };
    let tensor = runtime
        .borrow_output(session, outputs[0].id)?
        .to_core_tensor()?;
    let values = tensor
        .to_vec_f32()
        .map_err(|e| aixr_runtime::Error::GraphExecution(e.to_string()))?;
    assert_eq!(values, [19., 22., 43., 50.]);
    println!("actual native CPU output={values:?}");
    println!(
        "host wall ns={:?}, queue wait ns={:?}",
        result.trace.graph_wall_ns,
        result.trace.queue_wait_ns()
    );
    println!(
        "input capacity={}, output capacity={}, estimated admission charge={}",
        result.trace.input_capacity_bytes,
        result.trace.output_capacity_bytes,
        result.trace.admission_charge_bytes
    );
    runtime.release_output(session, outputs[0].id)?;
    runtime.forget_event(session, event)?;
    runtime.close_session(session)?;
    runtime.purge_idle_host_cache();
    runtime.validate_accounting()?;
    assert_eq!(runtime.stats().host_pool.charged_bytes(), 0);
    println!(
        "final host pool charge={}",
        runtime.stats().host_pool.charged_bytes()
    );
    Ok(())
}
