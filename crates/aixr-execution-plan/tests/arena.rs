use aixr_execution_plan::{plan, run};
use aixr_graph::{
    execute,
    oracle::{compare_outputs, reference_outputs},
    schema::{Graph, Limits, TensorSet},
};
fn graph() -> Graph {
    serde_json::from_slice(include_bytes!("../fixtures/reuse.axt.json")).unwrap()
}
#[test]
fn true_reuse_alias_retention_and_parity() {
    let g = graph();
    let l = Limits::default();
    let p = plan(&g, &l).unwrap();
    assert_eq!(p.order, vec![1, 2, 0, 3, 4, 5, 6]);
    assert!(p.arena_requested_bytes < p.no_reuse_bytes);
    assert_eq!(p.values["Y"].slot, p.values["V"].slot);
    assert_eq!(p.values["R"].slot, p.values["F"].slot);
    assert_ne!(p.values["V"].slot, p.values["F"].slot);
    for a in &p.intervals {
        for b in &p.intervals {
            if a.root != b.root && a.slot == b.slot {
                assert!(a.last < b.first || b.last < a.first);
            }
        }
    }
    let report = run(&g, &TensorSet::new(), &l, 4096).unwrap();
    assert!(!report.fallback_used);
    assert!(report.evidence.physical_slot_reassignments > 0);
    assert_eq!(
        report.evidence.new_allocations,
        report.plan.slots.len() as u64
    );
    assert!(report.evidence.physical_capacity_bytes >= report.plan.arena_requested_bytes);
    assert_eq!(
        report
            .trace
            .iter()
            .find(|t| t.id == "Y")
            .unwrap()
            .allocation_id,
        report
            .trace
            .iter()
            .find(|t| t.id == "V")
            .unwrap()
            .allocation_id
    );
    for id in ["V", "F"] {
        assert_eq!(
            report.outputs[id]
                .data
                .iter()
                .map(|s| s.value())
                .collect::<Vec<_>>(),
            vec![1., 4., 0., 0.]
        );
    }
    let baseline = aixr_execution_plan::run_distinct(&g, &TensorSet::new(), &l, 4096).unwrap();
    assert!(baseline.evidence.physical_capacity_bytes > report.evidence.physical_capacity_bytes);
    assert!(baseline.evidence.new_allocations > report.evidence.new_allocations);
    assert_eq!(baseline.evidence.physical_slot_reassignments, 0);
    assert!(
        compare_outputs(&report.outputs, &baseline.outputs, None)
            .unwrap()
            .passed
    );
    eprintln!(
        "measured baseline={} reused={} allocs={} vs {}",
        baseline.evidence.physical_capacity_bytes,
        report.evidence.physical_capacity_bytes,
        baseline.evidence.new_allocations,
        report.evidence.new_allocations
    );
    let native = execute(&g, &TensorSet::new(), &l).unwrap();
    assert!(
        compare_outputs(&report.outputs, &native.outputs, None)
            .unwrap()
            .passed
    );
    assert!(
        compare_outputs(
            &report.outputs,
            &reference_outputs(&g, &TensorSet::new(), &l).unwrap(),
            None
        )
        .unwrap()
        .passed
    );
    eprintln!(
        "logical without reuse={} arena={} actual capacity={} slot reassignments={}",
        report.plan.no_reuse_bytes,
        report.plan.arena_requested_bytes,
        report.evidence.physical_capacity_bytes,
        report.evidence.physical_slot_reassignments
    );
}
#[test]
fn reject_invalid_and_budget() {
    let l = Limits::default();
    let mut g = graph();
    g.nodes[1].inputs[0] = "F".into();
    assert!(plan(&g, &l).is_err());
    let mut g = graph();
    g.nodes[2].inputs[1] = "unknown".into();
    assert!(plan(&g, &l).is_err());
    let mut g = graph();
    g.nodes[2].id = "P".into();
    assert!(plan(&g, &l).is_err());
    let mut g = graph();
    g.nodes[4].op = aixr_graph::schema::Operation::Exp;
    assert!(plan(&g, &l).is_err());
    let g = graph();
    let p = plan(&g, &l).unwrap();
    assert!(run(&g, &TensorSet::new(), &l, p.arena_requested_bytes - 1).is_err());
    assert!(plan(
        &g,
        &Limits {
            max_scalar_work: 1,
            ..l.clone()
        }
    )
    .is_err());
    let mut g = graph();
    g.inputs[0].shape = vec![usize::MAX, 2];
    assert!(plan(
        &g,
        &Limits {
            max_dim: usize::MAX,
            max_elements: usize::MAX,
            ..l
        }
    )
    .is_err());
}
#[test]
fn broadcast_f64_cast_and_zero_dims() {
    let g: Graph = serde_json::from_str(
        r#"{
      "version":1,"inputs":[
        {"id":"A","shape":[2,1,2],"dtype":"f64","data":[1,2,-3,4]},
        {"id":"B","shape":[1,3,1],"dtype":"f64","data":[1,2,3]}],
      "nodes":[{"id":"M","op":"mul","inputs":["A","B"]},
        {"id":"D","op":"div","inputs":["M","B"]},
        {"id":"C","op":"cast","inputs":["D"],"attrs":{"dtype":"f32"}}],
      "outputs":["C"]}"#,
    )
    .unwrap();
    let l = Limits::default();
    let r = run(&g, &TensorSet::new(), &l, 4096).unwrap();
    assert_eq!(
        r.outputs["C"]
            .data
            .iter()
            .map(|x| x.value())
            .collect::<Vec<_>>(),
        vec![1., 2., 1., 2., 1., 2., -3., 4., -3., 4., -3., 4.]
    );
    assert!(
        compare_outputs(
            &r.outputs,
            &reference_outputs(&g, &TensorSet::new(), &l).unwrap(),
            None
        )
        .unwrap()
        .passed
    );
    let g:Graph=serde_json::from_str(r#"{"version":1,"inputs":[{"id":"A","shape":[2,0],"dtype":"f32","data":[]},{"id":"B","shape":[0,3],"dtype":"f32","data":[]}],"nodes":[{"id":"M","op":"matmul","inputs":["A","B"]}],"outputs":["M"]}"#).unwrap();
    let r = run(&g, &TensorSet::new(), &l, 1024).unwrap();
    assert_eq!(r.outputs["M"].shape, vec![2, 3]);
    assert!(r.outputs["M"].data.iter().all(|s| s.value().to_bits() == 0));
}
#[test]
fn actual_cli() {
    let exe = env!("CARGO_BIN_EXE_aixr-execution-plan");
    let graph = concat!(env!("CARGO_MANIFEST_DIR"), "/fixtures/reuse.axt.json");
    let r = std::process::Command::new(exe)
        .args(["verify", graph, "4096"])
        .output()
        .unwrap();
    assert!(r.status.success(), "{}", String::from_utf8_lossy(&r.stderr));
    assert_eq!(
        serde_json::from_slice::<serde_json::Value>(&r.stdout).unwrap()["passed"],
        true
    );
    let r = std::process::Command::new(exe)
        .args(["inspect", graph])
        .output()
        .unwrap();
    assert!(r.status.success());
}

#[test]
fn input_alias_output_and_duplicate_edges_survive_long_chain() {
    let g: Graph = serde_json::from_str(
        r#"{
      "version":1,"inputs":[{"id":"A","shape":[2,2],"dtype":"f32","data":[1,-2,3,-4]}],
      "nodes":[
        {"id":"view","op":"reshape","inputs":["A"],"attrs":{"shape":[4]}},
        {"id":"D","op":"add","inputs":["A","A"]},
        {"id":"N","op":"neg","inputs":["D"]},
        {"id":"R","op":"relu","inputs":["N"]},
        {"id":"C","op":"contiguous","inputs":["R"]}
      ],
      "outputs":["view","A","C"]}"#,
    )
    .unwrap();
    let l = Limits::default();
    let r = run(&g, &TensorSet::new(), &l, 4096).unwrap();
    assert_eq!(r.plan.values["A"].slot, r.plan.values["view"].slot);
    assert_ne!(r.plan.values["A"].slot, r.plan.values["C"].slot);
    assert_eq!(r.plan.values["R"].slot, r.plan.values["C"].slot);
    assert!(
        compare_outputs(
            &r.outputs,
            &reference_outputs(&g, &TensorSet::new(), &l).unwrap(),
            None
        )
        .unwrap()
        .passed
    );
    assert!(r.evidence.physical_slot_reassignments > 0);
}

#[test]
fn true_pool_budget_rejection_accounts_for_alignment() {
    let g = graph();
    let l = Limits::default();
    let p = plan(&g, &l).unwrap();
    // Requested bytes are not necessarily physical retained capacity.
    // This fixture needs alignment padding even when caching is disabled.
    assert!(run(&g, &TensorSet::new(), &l, p.arena_requested_bytes).is_err());
}
