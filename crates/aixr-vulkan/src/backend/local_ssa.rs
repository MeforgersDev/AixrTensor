//! Bounded kernel-local array promotion. The closed pointwise IR contains
//! static offsets and structured branches; no arbitrary pointer escapes or
//! source strings reach the compiler. Both unpromoted and promoted variants
//! execute through the same native Vulkan submission interface.
use super::*;
use std::{
    fmt::Write as _,
    fs,
    path::{Path, PathBuf},
    process::Command,
};
const MAX_REGIONS: usize = 1024;
const MAX_SLOTS: usize = 128;
const MAX_DEPTH: usize = 16;
const MAX_SHADER: usize = 512 * 1024;
static SEQUENCE: AtomicU64 = AtomicU64::new(0);

#[derive(Debug, Clone)]
pub enum LocalExpr {
    Input,
    Literal(f32),
    Load { slot: usize },
    Add(Box<Self>, Box<Self>),
    Sub(Box<Self>, Box<Self>),
    Mul(Box<Self>, Box<Self>),
}
#[derive(Debug, Clone)]
pub enum LocalStatement {
    Store {
        slot: usize,
        value: LocalExpr,
    },
    IfGreater {
        left: LocalExpr,
        right: LocalExpr,
        yes: Vec<Self>,
        no: Vec<Self>,
    },
    /// An escaping address is deliberately not promotable or executable in
    /// this closed dialect. Callers must keep it in an explicitly separate IR.
    Escape {
        slot: usize,
    },
}
#[derive(Debug, Clone)]
pub struct LocalProgram {
    pub slots: usize,
    pub body: Vec<LocalStatement>,
    pub output: LocalExpr,
}
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum LocalMode {
    Memory,
    Promoted,
}
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct LocalSsaStats {
    pub local_loads: usize,
    pub local_stores: usize,
    pub phi_nodes: usize,
    pub statements: usize,
    pub spirv_loads: usize,
    pub spirv_stores: usize,
    pub spirv_function_variables: usize,
    pub spirv_phi: usize,
}
#[derive(Debug)]
pub struct LocalShader {
    pub source: String,
    pub stats: LocalSsaStats,
}
#[derive(Debug)]
pub struct LocalResult {
    pub output: GpuBuffer,
    pub stats: LocalSsaStats,
}
fn bad(s: &str) -> Error {
    Error::InvalidShape(format!("local SSA: {s}"))
}
fn io(e: std::io::Error) -> Error {
    Error::Internal(format!("local SSA I/O: {e}"))
}
struct Lower {
    mode: LocalMode,
    stats: LocalSsaStats,
    serial: usize,
    budget: usize,
    source: String,
}
type Env = Vec<Option<String>>;
impl Lower {
    fn tick(&mut self, depth: usize) -> Result<()> {
        if depth > MAX_DEPTH || self.budget == 0 {
            return Err(bad("IR node/depth budget"));
        }
        self.budget -= 1;
        Ok(())
    }
    fn push(&mut self, code: &str) -> Result<()> {
        if self
            .source
            .len()
            .checked_add(code.len())
            .ok_or(Error::Overflow)?
            > MAX_SHADER
        {
            return Err(bad("shader source budget"));
        }
        self.source.push_str(code);
        Ok(())
    }
    fn fresh(&mut self) -> String {
        let id = format!("ssa{}", self.serial);
        self.serial += 1;
        id
    }
    fn expression(&mut self, e: &LocalExpr, env: &Env, depth: usize) -> Result<String> {
        self.tick(depth)?;
        let value = match e {
            LocalExpr::Input => "input_value".into(),
            LocalExpr::Literal(v) => {
                if !v.is_finite() {
                    return Err(bad("nonfinite literal"));
                }
                format!("uintBitsToFloat({}u)", v.to_bits())
            }
            LocalExpr::Load { slot } => {
                self.stats.local_loads += 1;
                let id = env
                    .get(*slot)
                    .and_then(Option::as_ref)
                    .ok_or_else(|| bad("uninitialized or out-of-range local"))?;
                if self.mode == LocalMode::Promoted {
                    id.clone()
                } else {
                    format!("locals[{slot}]")
                }
            }
            LocalExpr::Add(a, b) | LocalExpr::Sub(a, b) | LocalExpr::Mul(a, b) => {
                let op = match e {
                    LocalExpr::Add(..) => "+",
                    LocalExpr::Sub(..) => "-",
                    _ => "*",
                };
                let a = self.expression(a, env, depth + 1)?;
                let b = self.expression(b, env, depth + 1)?;
                format!("({a}{op}{b})")
            }
        };
        Ok(value)
    }
    fn block(&mut self, body: &[LocalStatement], env: &mut Env, depth: usize) -> Result<()> {
        for statement in body {
            self.tick(depth)?;
            self.stats.statements += 1;
            match statement {
                LocalStatement::Escape { .. } => {
                    return Err(bad("local allocation address escape"))
                }
                LocalStatement::Store { slot, value } => {
                    if *slot >= env.len() {
                        return Err(bad("store offset"));
                    }
                    let value = self.expression(value, env, depth + 1)?;
                    self.stats.local_stores += 1;
                    // A fresh SSA value is declared in the enclosing lexical
                    // scope; the local memory variant writes the typed array.
                    let id = self.fresh();
                    let code = if self.mode == LocalMode::Promoted {
                        format!("precise float {id}={value};\n")
                    } else {
                        format!("locals[{slot}]={value};\n")
                    };
                    self.push(&code)?;
                    env[*slot] = Some(id);
                }
                LocalStatement::IfGreater {
                    left,
                    right,
                    yes,
                    no,
                } => {
                    let a = self.expression(left, env, depth + 1)?;
                    let b = self.expression(right, env, depth + 1)?;
                    let condition = format!("({a}>{b})");
                    // Emit branches in temporary strings. Their SSA names are
                    // lexical, so a join assigns explicit phi output slots
                    // from each predecessor *inside* the branch.
                    let prefix = std::mem::take(&mut self.source);
                    let mut y = env.clone();
                    self.block(yes, &mut y, depth + 1)?;
                    let mut ysrc = std::mem::take(&mut self.source);
                    let mut n = env.clone();
                    self.block(no, &mut n, depth + 1)?;
                    let mut nsrc = std::mem::take(&mut self.source);
                    self.source = prefix;
                    for i in 0..env.len() {
                        match (&y[i], &n[i]) {
                            (Some(a), Some(b)) if a == b => env[i] = Some(a.clone()),
                            (Some(a), Some(b)) => {
                                let phi = self.fresh();
                                self.stats.phi_nodes += 1;
                                if self.mode == LocalMode::Promoted {
                                    self.push(&format!("precise float {phi};\n"))?;
                                    writeln!(ysrc, "{phi}={a};").unwrap();
                                    writeln!(nsrc, "{phi}={b};").unwrap();
                                }
                                env[i] = Some(phi);
                            }
                            _ => env[i] = None,
                        }
                    }
                    self.push(&format!("if {condition} {{\n{ysrc}}} else {{\n{nsrc}}}\n"))?;
                }
            }
        }
        Ok(())
    }
}
impl LocalProgram {
    /// Validates definite assignment on every branch, constant array
    /// offsets and absence of escaping pointers before producing source.
    pub fn lower(&self, mode: LocalMode) -> Result<LocalShader> {
        if self.slots == 0 || self.slots > MAX_SLOTS {
            return Err(bad("local slot count"));
        }
        let mut lower = Lower {
            mode,
            stats: Default::default(),
            serial: 0,
            budget: MAX_REGIONS,
            source: String::new(),
        };
        lower.push("#version 450\nlayout(local_size_x=64) in;\nlayout(set=0,binding=0,std430) readonly buffer In { float x[]; };\nlayout(set=0,binding=1,std430) writeonly buffer Out { float y[]; };\nlayout(set=0,binding=2,std430) readonly buffer Params { uint count; };\nvoid main(){\nuint i=gl_GlobalInvocationID.x; if(i>=count)return; precise float input_value=x[i];\n")?;
        if mode == LocalMode::Memory {
            lower.push(&format!("precise float locals[{}];\n", self.slots))?;
        }
        let mut env = vec![None; self.slots];
        lower.block(&self.body, &mut env, 0)?;
        let out = lower.expression(&self.output, &env, 0)?;
        lower.push(&format!("precise float result={out}; y[i]=result;\n}}\n"))?;
        Ok(LocalShader {
            source: lower.source,
            stats: lower.stats,
        })
    }
}
struct Temp(PathBuf);
impl Temp {
    fn new(parent: &Path) -> Result<Self> {
        for _ in 0..32 {
            let path = parent.join(format!(
                "local-ssa-{}-{}",
                std::process::id(),
                SEQUENCE.fetch_add(1, Ordering::Relaxed)
            ));
            match fs::create_dir(&path) {
                Ok(()) => return Ok(Self(path)),
                Err(e) if e.kind() == std::io::ErrorKind::AlreadyExists => continue,
                Err(e) => return Err(io(e)),
            }
        }
        Err(bad("temporary directory collision"))
    }
}
impl Drop for Temp {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.0);
    }
}
fn inspect(code: &[u8], stats: &mut LocalSsaStats) -> Result<()> {
    if code.len() < 20 || code.len() % 4 != 0 || code.len() > 2 * 1024 * 1024 {
        return Err(bad("SPIR-V byte length"));
    }
    let words = code
        .as_chunks::<4>()
        .0
        .iter()
        .map(|w| u32::from_le_bytes(*w))
        .collect::<Vec<_>>();
    if words[0] != 0x07230203 {
        return Err(bad("SPIR-V header"));
    }
    // Count actual emitted instruction classes, not hardware loads. Local
    // function variables are OpVariable with storage class Function (7).
    let mut i = 5;
    while i < words.len() {
        let n = (words[i] >> 16) as usize;
        let op = words[i] & 0xffff;
        if n == 0 || n > words.len() - i {
            return Err(bad("SPIR-V instruction boundary"));
        }
        match op {
            59 if n >= 4 && words[i + 3] == 7 => stats.spirv_function_variables += 1,
            61 => stats.spirv_loads += 1,
            62 => stats.spirv_stores += 1,
            245 => stats.spirv_phi += 1,
            _ => {}
        }
        i += n;
    }
    Ok(())
}
impl VulkanBackend {
    /// Trusted compiler and validator executables are explicit host inputs;
    /// the generated shader dialect is closed and independently validated.
    /// No unchecked/SPIR-V-by-user public entry point is introduced.
    pub fn execute_local_program(
        &self,
        program: &LocalProgram,
        mode: LocalMode,
        input: &GpuBuffer,
        compiler: &Path,
        validator: &Path,
        temp_parent: &Path,
    ) -> Result<LocalResult> {
        let mut lowered = program.lower(mode)?;
        let (output, bytes) = self.run_closed_pointwise(
            &lowered.source,
            mode == LocalMode::Promoted,
            input,
            compiler,
            validator,
            temp_parent,
            "LocalSsa",
        )?;
        if !bytes.is_empty() {
            inspect(&bytes, &mut lowered.stats)?;
        }
        Ok(LocalResult {
            output,
            stats: lowered.stats,
        })
    }

    #[allow(clippy::too_many_arguments)]
    pub(super) fn run_closed_pointwise(
        &self,
        source: &str,
        optimize: bool,
        input: &GpuBuffer,
        compiler: &Path,
        validator: &Path,
        temp_parent: &Path,
        name: &'static str,
    ) -> Result<(GpuBuffer, Vec<u8>)> {
        let count = u32::try_from(input.len()).map_err(|_| Error::Overflow)?;
        self.run_closed_kernel(
            source,
            optimize,
            input,
            input.len(),
            [groups_for(count, 64), 1, 1],
            compiler,
            validator,
            temp_parent,
            name,
        )
    }

    #[allow(clippy::too_many_arguments)]
    pub(super) fn run_closed_kernel(
        &self,
        source: &str,
        optimize: bool,
        input: &GpuBuffer,
        output_len: usize,
        groups: [u32; 3],
        compiler: &Path,
        validator: &Path,
        temp_parent: &Path,
        name: &'static str,
    ) -> Result<(GpuBuffer, Vec<u8>)> {
        self.check(input)?;
        let count = u32::try_from(output_len).map_err(|_| Error::Overflow)?;
        memory::f32_buffer_bytes(output_len, self.info().max_storage_buffer_range)?;
        if count == 0 {
            return Ok((self.empty_or_output(0)?, Vec::new()));
        }
        check_dispatch(groups, self.info().max_compute_work_group_count)?;
        let tmp = Temp::new(temp_parent)?;
        let src = tmp.0.join("kernel.comp");
        let spv = tmp.0.join("kernel.spv");
        fs::write(&src, source).map_err(io)?;
        let mut cmd = Command::new(compiler);
        if optimize {
            cmd.arg("-Os");
        }
        let out = cmd
            .args(["-V", "--target-env", "vulkan1.1", "-S", "comp", "-o"])
            .arg(&spv)
            .arg(&src)
            .output()
            .map_err(io)?;
        if !out.status.success() {
            return Err(Error::InvalidShader(
                String::from_utf8_lossy(&out.stderr).into_owned(),
            ));
        }
        let status = Command::new(validator)
            .args(["--target-env", "vulkan1.1"])
            .arg(&spv)
            .status()
            .map_err(io)?;
        if !status.success() {
            return Err(bad("SPIR-V validation rejected generated local program"));
        }
        if fs::metadata(&spv).map_err(io)?.len() > 2 * 1024 * 1024 {
            return Err(bad("SPIR-V size cap"));
        }
        let bytes = fs::read(&spv).map_err(io)?;
        let pipeline = Pipeline::new_generated(self.ctx.clone(), &bytes, 3)?;
        let output = self.empty_or_output(output_len)?;
        let params = self.upload_params(&[count, 0, 0, 0])?;
        let descriptors =
            pipeline.descriptors(&[&input.allocation, &output.allocation, &params])?;
        let probe = self.dispatch_probe(name, groups)?;
        let duration = self.ctx.submit(|command| unsafe {
            probe.start(command);
            self.ctx.device.cmd_bind_pipeline(
                command,
                vk::PipelineBindPoint::COMPUTE,
                pipeline.pipeline,
            );
            self.ctx.device.cmd_bind_descriptor_sets(
                command,
                vk::PipelineBindPoint::COMPUTE,
                pipeline.layout,
                0,
                &[descriptors.set],
                &[],
            );
            self.ctx
                .device
                .cmd_dispatch(command, groups[0], groups[1], groups[2]);
            barrier(
                &self.ctx,
                command,
                output.allocation.buffer,
                vk::PipelineStageFlags::COMPUTE_SHADER,
                vk::AccessFlags::SHADER_WRITE,
                vk::PipelineStageFlags::COMPUTE_SHADER | vk::PipelineStageFlags::TRANSFER,
                vk::AccessFlags::SHADER_READ | vk::AccessFlags::TRANSFER_READ,
            );
            probe.end(command);
        })?;
        self.stats.completed(duration);
        add_counter(&self.stats.dispatches, 1);
        probe.complete(duration)?;
        Ok((output, bytes))
    }
}
