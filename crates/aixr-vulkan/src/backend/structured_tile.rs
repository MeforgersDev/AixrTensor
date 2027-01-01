//! Closed rank-two affine iteration-map lowering. A pointwise producer
//! (two checked affine maps + multiply + bias) is fused into a cooperative
//! halo tile; a fixed weighted stencil reads the shared tile. Tile shape and
//! vector width do not alter mathematical output or zero-padding semantics.
use super::*;
use std::{fmt::Write as _, path::Path};

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct AffineMap2 {
    pub offset: i32,
    pub row_stride: i32,
    pub col_stride: i32,
}
#[derive(Debug, Clone, Copy)]
pub struct StencilTerm {
    pub row: i32,
    pub col: i32,
    pub weight: f32,
}
#[derive(Debug, Clone)]
pub struct StructuredTileProgram {
    pub rows: u32,
    pub cols: u32,
    pub first: AffineMap2,
    pub second: AffineMap2,
    pub bias: f32,
    pub terms: Vec<StencilTerm>,
}
#[derive(Debug, Clone, Copy)]
pub struct TileGeometry {
    pub rows: u32,
    pub cols: u32,
    pub vector_width: u32,
}
#[derive(Debug, Clone, Copy)]
pub struct TileLimits {
    pub scratch_bytes: u64,
    pub padded_scalar_work: u64,
}
impl Default for TileLimits {
    fn default() -> Self {
        Self {
            scratch_bytes: 32768,
            padded_scalar_work: 100_000_000,
        }
    }
}
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct StructuredTilePlan {
    pub groups: [u32; 3],
    pub output_elements: usize,
    pub halo_rows: u32,
    pub halo_cols: u32,
    pub shared_bytes: u64,
    pub padded_scalar_work: u64,
    pub vector_width: u32,
}
#[derive(Debug)]
pub struct StructuredTileShader {
    pub plan: StructuredTilePlan,
    pub source: String,
}
#[derive(Debug)]
pub struct StructuredTileResult {
    pub plan: StructuredTilePlan,
    pub output: GpuBuffer,
}
fn bad(s: &str) -> Error {
    Error::InvalidShape(format!("structured tile: {s}"))
}
fn mul(a: u64, b: u64) -> Result<u64> {
    a.checked_mul(b).ok_or(Error::Overflow)
}
fn add(a: u64, b: u64) -> Result<u64> {
    a.checked_add(b).ok_or(Error::Overflow)
}
impl AffineMap2 {
    fn validate(self, rows: u32, cols: u32, storage: usize) -> Result<()> {
        if rows == 0 || cols == 0 {
            return Ok(());
        }
        let r = i64::from(self.row_stride) * i64::from(rows - 1);
        let c = i64::from(self.col_stride) * i64::from(cols - 1);
        let o = i64::from(self.offset);
        // Ensure even intermediate signed shader indexing cannot overflow.
        if o.abs() + r.abs() + c.abs() > i64::from(i32::MAX) {
            return Err(bad("affine intermediate index overflow"));
        }
        let min = o + r.min(0) + c.min(0);
        let max = o + r.max(0) + c.max(0);
        if min < 0 || usize::try_from(max).map_err(|_| Error::Overflow)? >= storage {
            return Err(bad("affine map exceeds input"));
        }
        Ok(())
    }
    fn offset(self, row: i32, col: i32) -> usize {
        (i64::from(self.offset)
            + i64::from(self.row_stride) * i64::from(row)
            + i64::from(self.col_stride) * i64::from(col)) as usize
    }
    fn glsl(self) -> String {
        format!(
            "({} + p.x*{} + p.y*{})",
            self.offset, self.row_stride, self.col_stride
        )
    }
}
impl StructuredTileProgram {
    fn radii(&self) -> Result<(u32, u32)> {
        if self.terms.is_empty() || self.terms.len() > 32 || !self.bias.is_finite() {
            return Err(bad("stencil count/bias"));
        }
        let mut r = 0;
        let mut c = 0;
        for t in &self.terms {
            if !t.weight.is_finite() || t.row.unsigned_abs() > 4 || t.col.unsigned_abs() > 4 {
                return Err(bad("stencil radius/weight"));
            }
            r = r.max(t.row.unsigned_abs());
            c = c.max(t.col.unsigned_abs());
        }
        Ok((r, c))
    }
    pub fn plan(
        &self,
        storage_len: usize,
        tile: TileGeometry,
        limits: TileLimits,
    ) -> Result<StructuredTilePlan> {
        if tile.rows == 0
            || tile.cols == 0
            || tile.rows > 32
            || tile.cols > 32
            || !matches!(tile.vector_width, 1 | 2 | 4)
        {
            return Err(bad("tile dimensions/vector width"));
        }
        let (r, c) = self.radii()?;
        if self.rows > i32::MAX as u32 - 40 || self.cols > i32::MAX as u32 - 40 {
            return Err(bad("signed coordinate range"));
        }
        self.first.validate(self.rows, self.cols, storage_len)?;
        self.second.validate(self.rows, self.cols, storage_len)?;
        let out = mul(u64::from(self.rows), u64::from(self.cols))?;
        if out > u64::from(u32::MAX) {
            return Err(bad("output index range"));
        }
        let halo_rows = tile.rows + 2 * r;
        let halo_cols = tile.cols + 2 * c;
        let scratch = mul(u64::from(halo_rows), u64::from(halo_cols))?;
        let shared_bytes = mul(scratch, 4)?;
        if shared_bytes > limits.scratch_bytes {
            return Err(bad("shared scratch budget"));
        }
        let groups = [
            self.cols.div_ceil(tile.cols),
            self.rows.div_ceil(tile.rows),
            1,
        ];
        // Conservative padded cooperative loads, producer ops, output
        // stencil operations. Independent from actual GPU counters.
        let halo_padded =
            scratch.div_ceil(u64::from(tile.vector_width) * 64) * u64::from(tile.vector_width) * 64;
        let tile_area = u64::from(tile.rows) * u64::from(tile.cols);
        let output_padded = tile_area.div_ceil(64) * 64;
        let work = mul(
            mul(groups[0].into(), groups[1].into())?,
            add(
                mul(halo_padded, 4)?,
                mul(output_padded, self.terms.len() as u64 * 2)?,
            )?,
        )?;
        if work > limits.padded_scalar_work {
            return Err(bad("padded work budget"));
        }
        Ok(StructuredTilePlan {
            groups,
            output_elements: out as usize,
            halo_rows,
            halo_cols,
            shared_bytes,
            padded_scalar_work: work,
            vector_width: tile.vector_width,
        })
    }
    /// Direct native CPU coordinate evaluator; no tiling scratch, uses
    /// ascending ordered terms and explicit zero padding. No silent fallback
    /// from native GPU execution.
    pub fn evaluate_cpu(&self, input: &[f32], limits: TileLimits) -> Result<Vec<f32>> {
        self.plan(
            input.len(),
            TileGeometry {
                rows: 8,
                cols: 8,
                vector_width: 1,
            },
            limits,
        )?;
        let mut output = Vec::new();
        output
            .try_reserve_exact((u64::from(self.rows) * u64::from(self.cols)) as usize)
            .map_err(|_| bad("CPU output allocation"))?;
        for r in 0..self.rows as i32 {
            for c in 0..self.cols as i32 {
                let mut sum = 0.;
                for t in &self.terms {
                    let rr = r + t.row;
                    let cc = c + t.col;
                    let value =
                        if rr >= 0 && cc >= 0 && rr < self.rows as i32 && cc < self.cols as i32 {
                            input[self.first.offset(rr, cc)] * input[self.second.offset(rr, cc)]
                                + self.bias
                        } else {
                            0.
                        };
                    sum += t.weight * value;
                }
                output.push(sum);
            }
        }
        Ok(output)
    }
    pub fn lower(
        &self,
        storage_len: usize,
        tile: TileGeometry,
        limits: TileLimits,
    ) -> Result<StructuredTileShader> {
        let plan = self.plan(storage_len, tile, limits)?;
        let (r, c) = self.radii()?;
        let tr = tile.rows;
        let tc = tile.cols;
        let hr = plan.halo_rows;
        let hc = plan.halo_cols;
        let hn = hr * hc;
        let v = tile.vector_width;
        let vec_type = match v {
            1 => "float",
            2 => "vec2",
            _ => "vec4",
        };
        let bias = self.bias.to_bits();
        let rows = self.rows;
        let cols = self.cols;
        let mut source=format!("#version 450\nlayout(local_size_x=64) in;\nlayout(set=0,binding=0,std430) readonly buffer In {{float x[];}};\nlayout(set=0,binding=1,std430) writeonly buffer Out {{float y[];}};\nlayout(set=0,binding=2,std430) readonly buffer Params {{uint count;}};\nshared float tile_data[{hn}];\nivec2 coord(uint j,ivec2 origin){{return origin+ivec2(int(j/{hc}u)-{r},int(j%{hc}u)-{c});}}\nbool valid(uint j,ivec2 origin){{ivec2 p=coord(j,origin);return j<{hn}u&&p.x>=0&&p.y>=0&&p.x<{rows}&&p.y<{cols};}}\nfloat gather_a(uint j,ivec2 origin){{if(!valid(j,origin))return 0.;ivec2 p=coord(j,origin);return x[{}];}}\nfloat gather_b(uint j,ivec2 origin){{if(!valid(j,origin))return 0.;ivec2 p=coord(j,origin);return x[{}];}}\nvoid main(){{\nivec2 origin=ivec2(int(gl_WorkGroupID.y)*{tr},int(gl_WorkGroupID.x)*{tc});\nuint lane=gl_LocalInvocationID.x;\nfor(uint base=0u;base<{hn}u;base+=64u*{v}u){{\nuint j=base+lane*{v}u;\n",self.first.glsl(),self.second.glsl());
        let args = |which: &str| {
            (0..v)
                .map(|i| format!("gather_{which}(j+{i}u,origin)"))
                .collect::<Vec<_>>()
                .join(",")
        };
        writeln!(source,"precise {vec_type} a={vec_type}({}); precise {vec_type} b={vec_type}({}); precise {vec_type} value=a*b+{vec_type}(uintBitsToFloat({bias}u));",args("a"),args("b")).unwrap();
        for i in 0..v {
            let value = if v == 1 {
                "value".to_owned()
            } else {
                format!("value[{i}]")
            };
            writeln!(
                source,
                "if(j+{i}u<{hn}u)tile_data[j+{i}u]=valid(j+{i}u,origin)?{value}:0.;"
            )
            .unwrap();
        }
        let area = tr * tc;
        writeln!(source,"}}\nbarrier();\nfor(uint q=lane;q<{area}u;q+=64u){{\nuint rr=q/{tc}u; uint cc=q%{tc}u; ivec2 p=origin+ivec2(int(rr),int(cc));\nif(p.x<{rows}&&p.y<{cols}){{\nprecise float sum=0.;").unwrap();
        for term in &self.terms {
            let ri = (r as i32 + term.row) as u32;
            let ci = (c as i32 + term.col) as u32;
            let bits = term.weight.to_bits();
            writeln!(
                source,
                "sum=sum+uintBitsToFloat({bits}u)*tile_data[(rr+{ri}u)*{hc}u+cc+{ci}u];"
            )
            .unwrap();
        }
        writeln!(
            source,
            "uint idx=uint(p.x)*{cols}u+uint(p.y); if(idx<count)y[idx]=sum;\n}}\n}}\n}}"
        )
        .unwrap();
        Ok(StructuredTileShader { plan, source })
    }
}
impl VulkanBackend {
    #[allow(clippy::too_many_arguments)]
    pub fn execute_structured_tile(
        &self,
        program: &StructuredTileProgram,
        tile: TileGeometry,
        limits: TileLimits,
        input: &GpuBuffer,
        compiler: &Path,
        validator: &Path,
        temp_parent: &Path,
    ) -> Result<StructuredTileResult> {
        self.check(input)?;
        let shader = program.lower(input.len(), tile, limits)?;
        if shader.plan.shared_bytes > u64::from(self.info().max_compute_shared_memory_size)
            || self.info().max_compute_work_group_invocations < 64
            || self.info().max_compute_work_group_size[0] < 64
        {
            return Err(bad("device workgroup/scratch capability"));
        }
        let (output, _) = self.run_closed_kernel(
            &shader.source,
            false,
            input,
            shader.plan.output_elements,
            shader.plan.groups,
            compiler,
            validator,
            temp_parent,
            "StructuredTile",
        )?;
        Ok(StructuredTileResult {
            plan: shader.plan,
            output,
        })
    }
}
