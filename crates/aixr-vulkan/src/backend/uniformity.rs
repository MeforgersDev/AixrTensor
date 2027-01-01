//! Conservative structured SIMT control-flow uniformity. Validation precedes
//! shader creation; rejected barrier placements can never reach Vulkan.
//! No early return, unbounded loops, arbitrary GLSL or arbitrary shared
//! pointers. All padded invocations participate in barrier control flow.
use super::*;
use std::path::Path;

const MAX_NODES: usize = 2048;
const MAX_DEPTH: usize = 20;
const MAX_LOCALS: usize = 128;
const MAX_SOURCE: usize = 512 * 1024;
const WIDTH: u32 = 64;

#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
pub enum Uniformity {
    Dispatch,
    Workgroup,
    Subgroup,
    Lane,
}
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum BarrierScope {
    Workgroup,
    Subgroup,
}
impl BarrierScope {
    fn required(self) -> Uniformity {
        match self {
            Self::Workgroup => Uniformity::Workgroup,
            Self::Subgroup => Uniformity::Subgroup,
        }
    }
}
#[derive(Clone, Debug)]
pub enum SimtExpr {
    Constant(u32),
    Count,
    Workgroup,
    Subgroup,
    Lane,
    InputBits,
    Local(usize),
    Add(Box<Self>, Box<Self>),
    Xor(Box<Self>, Box<Self>),
    And(Box<Self>, u32),
    Modulo(Box<Self>, u32),
    /// Read one neighboring shared word after a verified workgroup
    /// publication barrier. Scratch is private to the current workgroup.
    Neighbor(u32),
}
#[derive(Clone, Debug)]
pub enum SimtPredicate {
    Equal(SimtExpr, SimtExpr),
    Less(SimtExpr, SimtExpr),
}
#[derive(Clone, Debug)]
pub enum SimtStatement {
    Assign {
        local: usize,
        value: SimtExpr,
    },
    If {
        condition: SimtPredicate,
        yes: Vec<Self>,
        no: Vec<Self>,
    },
    /// Own-lane address only and one write epoch. Every invocation must
    /// have written before any Neighbor becomes legal.
    WriteScratch(SimtExpr),
    Barrier(BarrierScope),
}
#[derive(Clone, Debug)]
pub struct SimtProgram {
    pub locals: usize,
    pub body: Vec<SimtStatement>,
    pub output: SimtExpr,
}
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct BarrierProof {
    pub scope: BarrierScope,
    pub control: Uniformity,
    pub shared_published: bool,
}
#[derive(Debug, Clone, Default)]
pub struct UniformityReport {
    pub barriers: Vec<BarrierProof>,
    pub local_uniformities: Vec<Option<Uniformity>>,
    pub uses_subgroup: bool,
    pub uses_scratch: bool,
    pub shader_control_barriers: usize,
    pub native_subgroup_size: Option<u32>,
}
#[derive(Debug)]
pub struct UniformShader {
    pub source: String,
    pub report: UniformityReport,
}
#[derive(Debug)]
pub struct UniformResult {
    pub output: GpuBuffer,
    pub report: UniformityReport,
}
fn bad(s: &str) -> Error {
    Error::InvalidShader(format!("uniformity: {s}"))
}
#[derive(Clone)]
struct Local {
    uniformity: Uniformity,
    generation: usize,
}
#[derive(Clone)]
struct State {
    locals: Vec<Option<Local>>,
    wrote_scratch: bool,
    ready: bool,
    // Any barrier that published scratch in *some* predecessor closes
    // the write epoch on all successors, avoiding write/read races.
    write_closed: bool,
}
struct Compiler {
    budget: usize,
    next_generation: usize,
    report: UniformityReport,
}
impl Compiler {
    fn tick(&mut self, depth: usize) -> Result<()> {
        if self.budget == 0 || depth > MAX_DEPTH {
            return Err(bad("IR budget"));
        }
        self.budget -= 1;
        Ok(())
    }
    fn expression(
        &mut self,
        e: &SimtExpr,
        state: &State,
        depth: usize,
    ) -> Result<(String, Uniformity)> {
        self.tick(depth)?;
        use Uniformity::*;
        let result = match e {
            SimtExpr::Constant(v) => (format!("{v}u"), Dispatch),
            SimtExpr::Count => ("count".into(), Dispatch),
            SimtExpr::Workgroup => ("gl_WorkGroupID.x".into(), Workgroup),
            SimtExpr::Subgroup => {
                self.report.uses_subgroup = true;
                ("gl_SubgroupID".into(), Subgroup)
            }
            SimtExpr::Lane => ("gl_LocalInvocationID.x".into(), Lane),
            SimtExpr::InputBits => ("input_bits".into(), Lane),
            SimtExpr::Local(i) => {
                let l = state
                    .locals
                    .get(*i)
                    .and_then(Option::as_ref)
                    .ok_or_else(|| bad("uninitialized local"))?;
                (format!("v{i}"), l.uniformity)
            }
            SimtExpr::Add(a, b) | SimtExpr::Xor(a, b) => {
                let (a, ua) = self.expression(a, state, depth + 1)?;
                let (b, ub) = self.expression(b, state, depth + 1)?;
                (
                    format!(
                        "({a}{}{b})",
                        if matches!(e, SimtExpr::Add(..)) {
                            "+"
                        } else {
                            "^"
                        }
                    ),
                    ua.max(ub),
                )
            }
            SimtExpr::And(a, m) => {
                let (a, u) = self.expression(a, state, depth + 1)?;
                (format!("({a}&{m}u)"), u)
            }
            SimtExpr::Modulo(a, m) => {
                if *m == 0 {
                    return Err(bad("modulo zero"));
                }
                let (a, u) = self.expression(a, state, depth + 1)?;
                (format!("({a}%{m}u)"), u)
            }
            SimtExpr::Neighbor(offset) => {
                if *offset >= WIDTH || !state.ready {
                    return Err(bad("neighbor read before workgroup publication"));
                }
                self.report.uses_scratch = true;
                (
                    format!("scratch[(gl_LocalInvocationID.x+{offset}u)%{WIDTH}u]"),
                    Lane,
                )
            }
        };
        Ok(result)
    }
    fn predicate(
        &mut self,
        p: &SimtPredicate,
        state: &State,
        depth: usize,
    ) -> Result<(String, Uniformity)> {
        let (l, r, op) = match p {
            SimtPredicate::Equal(l, r) => (l, r, "=="),
            SimtPredicate::Less(l, r) => (l, r, "<"),
        };
        let (l, ul) = self.expression(l, state, depth)?;
        let (r, ur) = self.expression(r, state, depth)?;
        Ok((format!("({l}{op}{r})"), ul.max(ur)))
    }
    fn assign_generation(&mut self) -> Result<usize> {
        self.next_generation = self.next_generation.checked_add(1).ok_or(Error::Overflow)?;
        Ok(self.next_generation)
    }
    fn block(
        &mut self,
        body: &[SimtStatement],
        state: &mut State,
        control: Uniformity,
        depth: usize,
    ) -> Result<String> {
        let mut code = String::new();
        for stmt in body {
            self.tick(depth)?;
            match stmt {
                SimtStatement::Assign { local, value } => {
                    let (expr, u) = self.expression(value, state, depth + 1)?;
                    let at = state
                        .locals
                        .get_mut(*local)
                        .ok_or_else(|| bad("local assignment bounds"))?;
                    // Even a constant assignment in divergent control
                    // can select different values on different lanes.
                    *at = Some(Local {
                        uniformity: u.max(control),
                        generation: self.assign_generation()?,
                    });
                    code.push_str(&format!("v{local}={expr};\n"));
                }
                SimtStatement::If { condition, yes, no } => {
                    let (condition, u) = self.predicate(condition, state, depth + 1)?;
                    let branch = control.max(u);
                    let mut y = state.clone();
                    let mut n = state.clone();
                    let ycode = self.block(yes, &mut y, branch, depth + 1)?;
                    let ncode = self.block(no, &mut n, branch, depth + 1)?;
                    // The two lexical branches reconverge structurally.
                    // No returns or lane termination exist in this IR.
                    for i in 0..state.locals.len() {
                        state.locals[i] = match (&y.locals[i], &n.locals[i]) {
                            (Some(a), Some(b)) if a.generation == b.generation => Some(a.clone()),
                            (Some(a), Some(b)) => Some(Local {
                                uniformity: a.uniformity.max(b.uniformity).max(branch),
                                generation: self.assign_generation()?,
                            }),
                            _ => None,
                        };
                    }
                    state.wrote_scratch = y.wrote_scratch && n.wrote_scratch;
                    state.ready = y.ready && n.ready;
                    state.write_closed = y.write_closed || n.write_closed;
                    code.push_str(&format!("if {condition} {{\n{ycode}}}else{{\n{ncode}}}\n"));
                }
                SimtStatement::WriteScratch(value) => {
                    if control > Uniformity::Workgroup || state.write_closed {
                        return Err(bad(
                            "shared write needs group-uniform control and open write epoch",
                        ));
                    }
                    let (value, _) = self.expression(value, state, depth + 1)?;
                    state.wrote_scratch = true;
                    state.ready = false;
                    self.report.uses_scratch = true;
                    code.push_str(&format!("scratch[gl_LocalInvocationID.x]={value};\n"));
                }
                SimtStatement::Barrier(scope) => {
                    if control > scope.required() {
                        return Err(bad("barrier under divergent control"));
                    }
                    match scope {
                        BarrierScope::Workgroup => {
                            if state.wrote_scratch {
                                state.ready = true;
                                state.write_closed = true;
                            }
                            code.push_str("barrier();\n");
                        }
                        BarrierScope::Subgroup => {
                            self.report.uses_subgroup = true;
                            // Subgroup barrier does not publish arbitrary
                            // shared data across an entire workgroup.
                            code.push_str("subgroupBarrier();\n");
                        }
                    }
                    self.report.barriers.push(BarrierProof {
                        scope: *scope,
                        control,
                        shared_published: state.ready,
                    });
                }
            }
            if code.len() > MAX_SOURCE {
                return Err(bad("source size cap"));
            }
        }
        Ok(code)
    }
}
impl SimtProgram {
    /// Closed control-flow verification and native GLSL lowering. All lanes
    /// execute the structured body, including padded tail lanes. Only final
    /// output stores are predicated.
    pub fn lower(&self) -> Result<UniformShader> {
        if self.locals > MAX_LOCALS {
            return Err(bad("local count"));
        }
        let mut compiler = Compiler {
            budget: MAX_NODES,
            next_generation: 0,
            report: Default::default(),
        };
        let mut state = State {
            locals: vec![None; self.locals],
            wrote_scratch: false,
            ready: false,
            write_closed: false,
        };
        let body = compiler.block(&self.body, &mut state, Uniformity::Dispatch, 0)?;
        let (output, _) = compiler.expression(&self.output, &state, 0)?;
        compiler.report.local_uniformities = state
            .locals
            .iter()
            .map(|l| l.as_ref().map(|l| l.uniformity))
            .collect();
        let mut source = String::from("#version 450\n");
        if compiler.report.uses_subgroup {
            source.push_str("#extension GL_KHR_shader_subgroup_basic : require\n");
        }
        source.push_str("layout(local_size_x=64) in;\nlayout(set=0,binding=0,std430) readonly buffer In { float x[]; };\nlayout(set=0,binding=1,std430) writeonly buffer Out { float y[]; };\nlayout(set=0,binding=2,std430) readonly buffer Params { uint count; };\n");
        if compiler.report.uses_scratch {
            source.push_str("shared uint scratch[64];\n");
        }
        source.push_str("void main(){\nuint i=gl_GlobalInvocationID.x; uint input_bits=0u; if(i<count)input_bits=floatBitsToUint(x[i]);\n");
        for i in 0..self.locals {
            source.push_str(&format!("uint v{i};\n"));
        }
        source.push_str(&body);
        // Preserve exact integer outputs (all 24-bit values have exact F32
        // representation), including arbitrary bit patterns in input words.
        source.push_str(&format!(
            "uint result={output}; if(i<count)y[i]=float(result&0x00ffffffu);\n}}\n"
        ));
        if source.len() > MAX_SOURCE {
            return Err(bad("source size cap"));
        }
        Ok(UniformShader {
            source,
            report: compiler.report,
        })
    }
}
fn count_control_barriers(code: &[u8]) -> Result<usize> {
    if code.len() < 20 || code.len() % 4 != 0 {
        return Err(bad("SPIR-V length"));
    }
    let words = code
        .as_chunks::<4>()
        .0
        .iter()
        .map(|v| u32::from_le_bytes(*v))
        .collect::<Vec<_>>();
    if words[0] != 0x07230203 {
        return Err(bad("SPIR-V magic"));
    }
    let mut i = 5;
    let mut barriers = 0;
    while i < words.len() {
        let n = (words[i] >> 16) as usize;
        if n == 0 || n > words.len() - i {
            return Err(bad("SPIR-V instruction length"));
        }
        if words[i] & 0xffff == 224 {
            barriers += 1;
        }
        i += n;
    }
    Ok(barriers)
}
impl VulkanBackend {
    /// Query actual Vulkan 1.1 subgroup compute/basic operation capability.
    /// No inference based on vendor names.
    pub fn basic_compute_subgroup_size(&self) -> Result<Option<u32>> {
        self.check_health()?;
        let mut subgroup = vk::PhysicalDeviceSubgroupProperties::default();
        let mut properties = vk::PhysicalDeviceProperties2::default().push_next(&mut subgroup);
        let instance = self
            .ctx
            .instance
            .as_ref()
            .ok_or_else(|| bad("missing Vulkan instance"))?;
        unsafe {
            instance
                .instance
                .get_physical_device_properties2(self.ctx.physical, &mut properties)
        };
        Ok((subgroup.subgroup_size > 0
            && subgroup
                .supported_stages
                .contains(vk::ShaderStageFlags::COMPUTE)
            && subgroup
                .supported_operations
                .contains(vk::SubgroupFeatureFlags::BASIC))
        .then_some(subgroup.subgroup_size))
    }
    pub fn execute_uniform_program(
        &self,
        program: &SimtProgram,
        input: &GpuBuffer,
        compiler: &Path,
        validator: &Path,
        temp_parent: &Path,
    ) -> Result<UniformResult> {
        // Admission before any shader source is created on disk or GPU
        // submission. No invalid barrier is tested on actual hardware.
        let mut shader = program.lower()?;
        if self.info().max_compute_work_group_size[0] < WIDTH
            || self.info().max_compute_work_group_invocations < WIDTH
        {
            return Err(bad("workgroup width capability"));
        }
        if shader.report.uses_scratch && self.info().max_compute_shared_memory_size < WIDTH * 4 {
            return Err(bad("shared scratch capability"));
        }
        if shader.report.uses_subgroup {
            let size = self
                .basic_compute_subgroup_size()?
                .ok_or_else(|| bad("device lacks compute BASIC subgroup support"))?;
            shader.report.native_subgroup_size = Some(size);
        }
        let (output, bytes) = self.run_closed_pointwise(
            &shader.source,
            false,
            input,
            compiler,
            validator,
            temp_parent,
            "Uniformity",
        )?;
        if !bytes.is_empty() {
            shader.report.shader_control_barriers = count_control_barriers(&bytes)?;
        }
        Ok(UniformResult {
            output,
            report: shader.report,
        })
    }
}
