//! Link registered native rule graphs into a single executable graph.
//! Calls are graph expansion, not callbacks or nested host evaluations.
use super::*;

#[derive(Debug, Clone)]
pub struct Call {
    pub handle: Handle,
    pub rule: Rule,
    /// Callee external input name -> previously declared program value.
    pub arguments: BTreeMap<String, String>,
    /// Callee output name -> new program SSA value.
    pub results: BTreeMap<String, String>,
}
#[derive(Debug)]
pub struct LinkedProgram {
    graph: tg::Graph,
    handles: Vec<Handle>,
}
impl LinkedProgram {
    pub fn graph(&self) -> &tg::Graph {
        &self.graph
    }
}
pub struct LinkedPlan {
    plan: Arc<CompiledPlan>,
    handles: Vec<Handle>,
}
struct Linker<'a> {
    limits: &'a tg::Limits,
    graph: tg::Graph,
    used: BTreeSet<String>,
    visible: BTreeSet<String>,
    reserved: BTreeSet<String>,
    edges: usize,
    next: usize,
}
impl Linker<'_> {
    fn name(&mut self) -> Result<String> {
        loop {
            let id = format!("__call{}", self.next);
            self.next = self
                .next
                .checked_add(1)
                .ok_or_else(|| bad("primitive linker id overflow"))?;
            if id.len() > self.limits.max_id_bytes {
                return Err(bad("primitive linker id cap"));
            }
            if !self.reserved.contains(&id) && self.used.insert(id.clone()) {
                return Ok(id);
            }
        }
    }
    fn node(&mut self, n: tg::Node) -> Result<()> {
        self.edges = self
            .edges
            .checked_add(n.inputs.len())
            .ok_or_else(|| bad("primitive linker edge overflow"))?;
        if self.edges > self.limits.max_edges || self.graph.nodes.len() >= self.limits.max_nodes {
            return Err(bad("primitive linker graph cap"));
        }
        self.graph.nodes.push(n);
        Ok(())
    }
    fn append(&mut self, callee: tg::Graph, call: &Call) -> Result<()> {
        let checked = tg::validate(&callee, self.limits).map_err(ext)?;
        let external = inputs(&callee);
        if call.arguments.len() != external.len() || call.results.len() != callee.outputs.len() {
            return Err(bad("primitive call mapping arity"));
        }
        let mut map = BTreeMap::new();
        for mut input in callee.inputs.iter().cloned() {
            if input.constant.is_some() {
                if self.graph.inputs.len() >= self.limits.max_inputs {
                    return Err(bad("primitive linker input cap"));
                }
                let id = self.name()?;
                map.insert(input.id.clone(), id.clone());
                input.id = id;
                self.graph.inputs.push(input);
            } else {
                let arg = call
                    .arguments
                    .get(&input.id)
                    .ok_or_else(|| bad("primitive missing argument"))?;
                if !self.visible.contains(arg) {
                    return Err(bad("primitive argument not yet defined"));
                }
                map.insert(input.id.clone(), arg.clone());
            }
        }
        for &index in checked.order() {
            let n = &callee.nodes[index];
            let id = self.name()?;
            self.node(tg::Node {
                id: id.clone(),
                inputs: n.inputs.iter().map(|i| map[i].clone()).collect(),
                op: n.op.clone(),
            })?;
            map.insert(n.id.clone(), id);
        }
        // Validate declared ABI before publishing result aliases. A caller
        // might pass a broadcast-compatible but semantically wrong shape;
        // matching final result shape alone would miss the incorrect argument.
        let saved_outputs = std::mem::take(&mut self.graph.outputs);
        self.graph.outputs = vec![map[&callee.outputs[0]].clone()];
        let boundary = tg::validate(&self.graph, self.limits).map_err(ext)?;
        self.graph.outputs = saved_outputs;
        for (name, (dt, shape)) in external {
            let argument = &boundary.values()[&map[&name]];
            if argument.dtype != dt || argument.shape != shape {
                return Err(bad("primitive call argument signature mismatch"));
            }
        }
        for output in &callee.outputs {
            let n = call
                .results
                .get(output)
                .ok_or_else(|| bad("primitive missing result binding"))?;
            if !self.used.insert(n.clone()) {
                return Err(bad("primitive result shadows SSA value"));
            }
            self.visible.insert(n.clone());
            let meta = &checked.values()[output];
            let actual = &boundary.values()[&map[output]];
            if meta.shape != actual.shape || meta.dtype != actual.dtype {
                return Err(bad("primitive call result signature mismatch"));
            }
            self.node(tg::Node {
                id: n.clone(),
                inputs: vec![map[output].clone()],
                op: tg::Op::Reshape {
                    shape: meta.shape.clone(),
                },
            })?;
        }
        Ok(())
    }
}
impl Registry {
    /// Compose a straight-line, typed native program from registered rule
    /// calls. All external inputs, result aliases and constants are validated;
    /// any failed link returns no executable plan or partial program.
    pub fn link(
        &self,
        inputs: Vec<tg::Input>,
        calls: &[Call],
        outputs: Vec<String>,
    ) -> Result<LinkedProgram> {
        if calls.is_empty()
            || calls.len() > self.limits.graph.max_nodes
            || inputs.len() > self.limits.graph.max_inputs
            || outputs.is_empty()
        {
            return Err(bad("primitive linker arity/limit"));
        }
        let used = inputs.iter().map(|i| i.id.clone()).collect::<BTreeSet<_>>();
        if used.len() != inputs.len() {
            return Err(bad("primitive linker duplicate input"));
        }
        let mut reserved = used.clone();
        for call in calls {
            for id in call.results.values() {
                if !reserved.insert(id.clone()) {
                    return Err(bad("primitive linker duplicate result"));
                }
            }
        }
        let mut linker = Linker {
            limits: &self.limits.graph,
            graph: tg::Graph {
                version: 1,
                inputs,
                nodes: vec![],
                outputs: vec![],
            },
            visible: used.clone(),
            used,
            reserved,
            next: 0,
            edges: 0,
        };
        let handles = calls.iter().map(|c| c.handle.clone()).collect::<Vec<_>>();
        for c in calls {
            linker.append(self.graph(&c.handle, c.rule)?, c)?;
        }
        linker.graph.outputs = outputs;
        tg::validate(&linker.graph, &self.limits.graph).map_err(ext)?;
        self.check_handles(&handles)?;
        Ok(LinkedProgram {
            graph: linker.graph,
            handles,
        })
    }
    fn check_handles(&self, handles: &[Handle]) -> Result<Vec<Arc<Entry>>> {
        let state = self.state.lock().map_err(ext)?;
        handles
            .iter()
            .map(|h| {
                let e = state
                    .entries
                    .get(&h.symbol)
                    .ok_or_else(|| bad("primitive link unknown symbol"))?;
                if e.handle != *h {
                    return Err(bad("primitive link stale symbol"));
                }
                Ok(e.clone())
            })
            .collect()
    }
    pub fn compile_linked(
        &self,
        p: &LinkedProgram,
        s: &Session,
        policy: Policy,
        feeds: &Feeds,
    ) -> Result<LinkedPlan> {
        self.check_handles(&p.handles)?;
        let plan = s.compile(&p.graph, policy, feeds)?;
        self.check_handles(&p.handles)?;
        Ok(LinkedPlan {
            plan,
            handles: p.handles.clone(),
        })
    }
    pub fn execute_linked(
        &self,
        p: &LinkedPlan,
        s: &Session,
        feeds: &Feeds,
        cancel: &tg::CancellationToken,
    ) -> Result<RunOutput> {
        let _leases = self.check_handles(&p.handles)?;
        s.execute(&p.plan, feeds, cancel).map_err(ext)
    }
}
