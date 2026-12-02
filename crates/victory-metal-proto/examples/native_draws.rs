//! End-to-end test of native draw lists (#35, step 4) under Wine: lists of
//! `victory_metal_proto::native::ListOp` (what the game records with
//! `VICTORY_METAL_NATIVE_DRAWS=1`) encoded by `native::records` and run
//! through the Mac side over title memory (NoCopy), with textures and
//! pipelines of the bridge's own (Metal source). The pixels are read back
//! and checked from the CPU: render passes cut from targets, clears and
//! draws, state set once per pass, a pixel stage reading the top-level
//! buffer, vertex buffers at the converter's bind point, indexed and
//! indirect draws, mesh dispatches (direct and indirect), a dispatch between
//! passes, a pixel stage sampling a texture through a heap entry (declared in
//! use for the pass, `Cmd::UseTextures`) that an earlier pass of the list drew,
//! and one that picks its heap entry by an index it reads at run time and
//! declares nothing (bindless: the textures are the Mac side's to keep
//! resident, `VICTORY_METAL_TEXTURE_RESIDENCY=1` for its residency set).
//!   native_draws.exe
//! Built and run by tools/metal/writes/run.sh (`native_draws`).

#[cfg(not(windows))]
fn main() {
    eprintln!("native_draws runs under Wine (x86_64-pc-windows-gnullvm)");
}

#[cfg(windows)]
fn main() {
    std::process::exit(win::main());
}

#[cfg(windows)]
mod win {
    use std::time::Duration;
    use victory_metal_proto::native::{Draw, Env, Geometry, Heaps, ListOp, Scratch, records, scratch_needed};
    use victory_metal_proto::{Client, Raster, Record, RenderState, TextureUse, TextureView};
    use windows_sys::Win32::System::Memory::*;

    const T: Duration = Duration::from_secs(20);
    const LEN: usize = 1 << 20;
    const SIDE: u32 = 64;
    const ROW: u32 = SIDE * 4;
    // Layout of the memory (byte offsets).
    const VERTS_A: usize = 0;
    const VERTS_B: usize = 0x100;
    const IDX: usize = 0x200;
    const RECORD: usize = 0x300;
    const SCRATCH: usize = 0x400;
    const TOP: usize = 0x500;
    const PIXEL: usize = 0x600;
    const PIXELS: usize = 0x10000;
    const NOTHING: usize = 0x700;
    /// The heap's first entry, a texture's (`IRDescriptorTableEntry`); the
    /// rest of the memory the heap names is not read.
    const HEAP: usize = NOTHING;
    /// A triangle covering the whole target.
    const FULL: usize = 0x800;
    const COLOR: u32 = 1;
    const OTHER: u32 = 2;
    /// A texture the textured pipeline samples, and the view of it whose
    /// `gpuResourceID` the heap entry holds.
    const SAMPLED: u32 = 3;
    const SAMPLED_VIEW: u32 = 4;
    const BUF: u32 = 1;
    const ALIAS: u32 = 2;
    const RGBA8: u32 = 28;
    /// Render pipelines: the pixel stage reads the top-level buffer; the
    /// pixel stage returns the vertex color.
    const FROM_TOP: u32 = 1;
    const FROM_VERTEX: u32 = 2;
    /// A mesh pipeline (no vertex slots; its pixel stage returns the vertex color).
    const MESH: u32 = 3;
    /// The pixel stage samples the texture of heap entry 0.
    const TEXTURED: u32 = 4;
    /// The pixel stage samples the heap entry whose index the top-level
    /// buffer holds (its second word).
    const DYNAMIC: u32 = 5;
    /// Three more textures, their views, and the heap entries (1 to 3) that
    /// hold the views' `gpuResourceID`s.
    const BINDLESS: [(u32, u32); 3] = [(5, 8), (6, 9), (7, 10)];
    const BLUE: [u8; 4] = [64, 128, 191, 255];
    const LOWER_LEFT: usize = (SIDE as usize - 4) * SIDE as usize + 4;
    const UPPER_RIGHT: usize = 4 * SIDE as usize + (SIDE as usize - 4);

    // The vertex stage reads its vertices at buffer 6, where the converter
    // binds vertex slot 0 (`native::VERTEX_BUFFER_INDEX`).
    const SHADERS: &str = r#"
#include <metal_stdlib>
using namespace metal;
struct V { float4 pos [[position]]; float4 color; };
vertex V victory_test_vs(uint vid [[vertex_id]], device const float4 *v [[buffer(6)]]) {
    V o;
    o.pos = v[2 * vid];
    o.color = v[2 * vid + 1];
    return o;
}
using Tri = metal::mesh<V, void, 3, 1, metal::topology::triangle>;
// Group 0 draws the lower left half, group 1 the upper right one.
[[mesh]] void victory_test_mesh(Tri m, uint g [[threadgroup_position_in_grid]], uint t [[thread_index_in_threadgroup]]) {
    if (t == 0) {
        float s = g == 0 ? 1.0 : -1.0;
        V a;
        a.color = float4(0.0, 1.0, 1.0, 1.0);
        a.pos = float4(-s, -s, 0.5, 1.0); m.set_vertex(0, a);
        a.pos = float4(s, -s, 0.5, 1.0); m.set_vertex(1, a);
        a.pos = float4(-s, s, 0.5, 1.0); m.set_vertex(2, a);
        m.set_index(0, 0); m.set_index(1, 1); m.set_index(2, 2);
        m.set_primitive_count(1);
    }
}
struct Top { device const float4 *pixel; };
// What Metal Shader Converter's descriptor heap holds for a texture: its
// gpuResourceID in the second word.
struct Entry { ulong va; texture2d<float> tex; ulong meta; };
fragment float4 victory_test_fs_tex(V in [[stage_in]], device const Entry *heap [[buffer(0)]]) {
    constexpr sampler s(filter::nearest, address::clamp_to_edge);
    return heap[0].tex.sample(s, in.pos.xy / 64.0);
}
struct TopIndex { device const float4 *pixel; uint index; };
// The texture is whichever entry the index names: nothing tells the host
// which, so nothing declares it.
fragment float4 victory_test_fs_dyn(V in [[stage_in]], device const Entry *heap [[buffer(0)]], device const TopIndex &top [[buffer(2)]]) {
    constexpr sampler s(filter::nearest, address::clamp_to_edge);
    return heap[top.index].tex.sample(s, in.pos.xy / 64.0);
}
fragment float4 victory_test_fs_top(V in [[stage_in]], device const Top &top [[buffer(2)]]) { return top.pixel[0]; }
fragment float4 victory_test_fs(V in [[stage_in]]) { return in.color; }
"#;

    pub fn main() -> i32 {
        match run() {
            Ok(0) => {
                println!("\nNATIVE DRAWS PASS");
                0
            }
            Ok(n) => {
                println!("\nNATIVE DRAWS FAIL: {n} case(s)");
                1
            }
            Err(e) => {
                println!("\nNATIVE DRAWS ERROR: {e}");
                2
            }
        }
    }

    struct Run {
        c: Client,
        mem: *mut u8,
        gpu: u64,
        failures: u32,
    }

    impl Run {
        fn title(&self, at: u64) -> Option<(u32, u64)> {
            let base = self.mem as u64;
            (base..base + LEN as u64).contains(&at).then(|| (BUF, at - base))
        }
        fn gpu_at(&self, offset: usize) -> u64 {
            self.gpu + offset as u64
        }
        fn locate(&self, a: u64) -> Option<(u32, u64)> {
            (self.gpu..self.gpu + LEN as u64).contains(&a).then(|| (BUF, a - self.gpu))
        }
        /// A triangle of `color` at `at`, its sides `side` long in clip space.
        fn triangle(&self, at: usize, side: f32, color: [f32; 4], upper_right: bool) {
            let z = 0.5;
            let e = 2.0 * side - 1.0;
            let v: [[f32; 4]; 6] = if upper_right {
                [[1.0, 1.0, z, 1.0], color, [-e, 1.0, z, 1.0], color, [1.0, -e, z, 1.0], color]
            } else {
                [[-1.0, -1.0, z, 1.0], color, [e, -1.0, z, 1.0], color, [-1.0, e, z, 1.0], color]
            };
            // SAFETY: inside the committed memory, 4-byte aligned.
            unsafe { std::slice::from_raw_parts_mut(self.mem.add(at) as *mut [f32; 4], 6) }.copy_from_slice(&v);
        }
        fn state(pipeline: u32) -> RenderState {
            RenderState {
                pipeline,
                depth_stencil: 0,
                raster: Raster::default(),
                viewport: [0.0, 0.0, SIDE as f32, SIDE as f32, 0.0, 1.0],
                scissor: [0, 0, SIDE, SIDE],
                stencil_ref: 0,
                blend: [0.0; 4],
            }
        }
        fn draw(&self, pipeline: u32, vertices: usize, geometry: Geometry) -> ListOp {
            ListOp::Draw(Draw {
                state: Self::state(pipeline),
                primitive: 3,
                geometry,
                args: self.gpu_at(TOP),
                vertex: vec![(0, self.mem as u64 + vertices as u64)],
                textures: Vec::new(),
            })
        }
        fn direct(&self, pipeline: u32, vertices: usize) -> ListOp {
            self.draw(pipeline, vertices, Geometry::Direct { vertices: 3, instances: 1, first_vertex: 0, first_instance: 0 })
        }
        /// A draw whose pixel stage reads `textures` through the heap.
        fn textured(&self, vertices: usize, textures: &[TextureUse]) -> ListOp {
            let mut op = self.direct(TEXTURED, vertices);
            if let ListOp::Draw(d) = &mut op {
                d.textures = textures.to_vec();
            }
            op
        }
        fn targets() -> ListOp {
            ListOp::Targets { colors: vec![COLOR], depth: None }
        }
        fn blue() -> ListOp {
            ListOp::ClearColor { texture: COLOR, color: [0.25, 0.5, 0.75, 1.0] }
        }
        /// Encodes and pushes `ops`; the records' count and the pixels of `texture`.
        fn run(&mut self, ops: &[ListOp], texture: u32) -> Result<(usize, Vec<[u8; 4]>), String> {
            let env = Env {
                heaps: Heaps { resources: Some((BUF, NOTHING as u64)), samplers: None },
                scratch: Some(Scratch { buffer: BUF, offset: SCRATCH as u64, len: scratch_needed(ops).max(16) }),
                widest: 1 << 20,
            };
            let r = records(ops, &[], env, |a| self.locate(a), |a| self.title(a)).map_err(|e| format!("refused: {e:?}"))?;
            for rec in &r {
                self.c.push(rec);
            }
            self.c.push(&Record::read_texture(texture, BUF, PIXELS as u64, ROW));
            let f = self.c.commit();
            self.c.wait(f, T)?;
            // SAFETY: what the GPU wrote, inside the committed memory.
            let p = unsafe { std::slice::from_raw_parts(self.mem.add(PIXELS) as *const [u8; 4], (SIDE * SIDE) as usize) };
            Ok((r.len(), p.to_vec()))
        }
        fn check(&mut self, name: &str, ok: bool, detail: String) {
            println!("{} {name}: {detail}", if ok { "ok  " } else { "FAIL" });
            if !ok {
                self.failures += 1;
            }
        }
    }

    fn run() -> Result<u32, String> {
        let c = Client::connect(Duration::from_secs(15))?;
        println!("connected to {}\n", c.shared().device());
        // SAFETY: plain allocation, checked.
        let mem = unsafe { VirtualAlloc(std::ptr::null(), LEN, MEM_COMMIT | MEM_RESERVE, PAGE_READWRITE) } as *mut u8;
        if mem.is_null() {
            return Err("no memory".into());
        }
        let reply = Box::new(0u64);
        let mut r = Run { c, mem, gpu: 0, failures: 0 };
        // Two buffers over the memory: the second names what the pixel
        // stage reaches by GPU address, resident.
        r.c.push(&Record::make_buffer(BUF, mem as u64, LEN as u64));
        r.c.push(&Record::make_buffer_reply(ALIAS, mem as u64, LEN as u64, &*reply as *const u64 as u64));
        r.c.push(&Record::resident(ALIAS, true));
        let f = r.c.commit();
        r.c.wait(f, T)?;
        // SAFETY: the Mac side wrote the address before the wait ended.
        r.gpu = unsafe { (&*reply as *const u64).read_volatile() };
        if r.gpu == 0 {
            return Err("no GPU address".into());
        }
        r.c.push(&Record::make_texture(COLOR, RGBA8, SIDE, SIDE));
        r.c.push(&Record::make_texture(OTHER, RGBA8, SIDE, SIDE));
        r.c.push(&Record::make_library_source(1, SHADERS));
        r.c.push(&Record::make_render_source(FROM_TOP, 1, &[RGBA8], 0, "victory_test_vs", "victory_test_fs_top"));
        r.c.push(&Record::make_render_source(FROM_VERTEX, 1, &[RGBA8], 0, "victory_test_vs", "victory_test_fs"));
        r.c.push(&Record::make_render_source_as(MESH, 1, true, &[RGBA8], 0, "victory_test_mesh", "victory_test_fs"));
        r.c.push(&Record::make_render_source(TEXTURED, 1, &[RGBA8], 0, "victory_test_vs", "victory_test_fs_tex"));
        r.c.push(&Record::make_render_source(DYNAMIC, 1, &[RGBA8], 0, "victory_test_vs", "victory_test_fs_dyn"));
        // SAFETY: inside the committed memory, aligned.
        unsafe {
            (mem.add(TOP) as *mut u64).write(r.gpu_at(PIXEL));
            (mem.add(PIXEL) as *mut [f32; 4]).write([0.0, 0.5, 1.0, 1.0]);
        }
        r.triangle(VERTS_A, 1.0, [1.0, 0.0, 0.0, 1.0], false);
        r.triangle(VERTS_B, 1.0, [0.0, 1.0, 0.0, 1.0], true);
        let skyblue = [0, 128, 255, 255];
        let green = [0, 255, 0, 255];

        // 1. A clear is the load action; a draw reads the top-level buffer
        //    in its pixel stage; its vertices come through slot 0.
        let ops = [Run::targets(), Run::blue(), r.direct(FROM_TOP, VERTS_A)];
        let (n, p) = r.run(&ops, COLOR)?;
        r.check("clear as load action, pixel stage reads the top-level buffer", p[LOWER_LEFT] == skyblue && p[UPPER_RIGHT] == BLUE, format!("{n} records, inside {:?}, outside {:?}", p[LOWER_LEFT], p[UPPER_RIGHT]));

        // 2. Two draws of different state in one pass, the second over
        //    the other half: both are there.
        let ops = [Run::targets(), Run::blue(), r.direct(FROM_TOP, VERTS_A), r.direct(FROM_VERTEX, VERTS_B)];
        let (n, p) = r.run(&ops, COLOR)?;
        r.check("two draws with other state in one pass", p[LOWER_LEFT] == skyblue && p[UPPER_RIGHT] == green, format!("{n} records, {:?} and {:?}", p[LOWER_LEFT], p[UPPER_RIGHT]));

        // 3. A pass with no clear loads what the last list drew.
        let ops = [Run::targets(), r.direct(FROM_VERTEX, VERTS_A)];
        let (n, p) = r.run(&ops, COLOR)?;
        r.check("a pass without a clear loads", p[LOWER_LEFT] == [255, 0, 0, 255] && p[UPPER_RIGHT] == green, format!("{n} records, {:?} and {:?}", p[LOWER_LEFT], p[UPPER_RIGHT]));

        // 4. A barrier ends the pass; the draws after it load the first's
        //    pixels.
        let ops = [
            Run::targets(),
            Run::blue(),
            r.direct(FROM_TOP, VERTS_A),
            ListOp::Barrier,
            r.direct(FROM_VERTEX, VERTS_B),
        ];
        let (n, p) = r.run(&ops, COLOR)?;
        r.check("a barrier between two passes", p[LOWER_LEFT] == skyblue && p[UPPER_RIGHT] == green, format!("{n} records, {:?} and {:?}", p[LOWER_LEFT], p[UPPER_RIGHT]));

        // 5. A clear of a target after a draw starts a new pass: the draw
        //    before it is gone, the one after stays.
        let ops = [Run::targets(), r.direct(FROM_TOP, VERTS_A), Run::blue(), r.direct(FROM_VERTEX, VERTS_B)];
        let (n, p) = r.run(&ops, COLOR)?;
        r.check("a clear in the middle of a list", p[LOWER_LEFT] == BLUE && p[UPPER_RIGHT] == green, format!("{n} records, {:?} and {:?}", p[LOWER_LEFT], p[UPPER_RIGHT]));

        // 6. A clear of another texture, between draws of the first.
        let ops = [
            Run::targets(),
            Run::blue(),
            r.direct(FROM_TOP, VERTS_A),
            ListOp::ClearColor { texture: OTHER, color: [1.0, 0.0, 0.0, 1.0] },
            r.direct(FROM_VERTEX, VERTS_B),
        ];
        let (n, p) = r.run(&ops, COLOR)?;
        let (_, other) = r.run(&[ListOp::ClearColor { texture: OTHER, color: [1.0, 0.0, 0.0, 1.0] }], OTHER)?;
        r.check(
            "a clear of another texture is a pass of its own",
            p[LOWER_LEFT] == skyblue && p[UPPER_RIGHT] == green && other[0] == [255, 0, 0, 255],
            format!("{n} records, {:?} and {:?}, the other texture {:?}", p[LOWER_LEFT], p[UPPER_RIGHT], other[0]),
        );

        // 7. An indexed draw (first index 2, base vertex 1, 32-bit indices
        //    over a junk vertex) and an indirect one, clamped on the GPU.
        r.triangle(VERTS_A + 32, 1.0, [1.0, 0.5, 0.0, 1.0], false);
        // SAFETY: inside the committed memory.
        unsafe { std::slice::from_raw_parts_mut(mem.add(IDX) as *mut u32, 5) }.copy_from_slice(&[7, 7, 0, 1, 2]);
        let indexed = Geometry::Indexed { index_type: 1, indices: mem as u64 + IDX as u64, counts: [3, 1, 2], base_vertex: 1, first_instance: 0 };
        let ops = [Run::targets(), Run::blue(), r.draw(FROM_VERTEX, VERTS_A, indexed)];
        let (n, p) = r.run(&ops, COLOR)?;
        r.check("an indexed draw (first index 2, base vertex 1)", p[LOWER_LEFT] == [255, 128, 0, 255] && p[UPPER_RIGHT] == BLUE, format!("{n} records, {:?}", p[LOWER_LEFT]));
        r.triangle(VERTS_A, 1.0, [1.0, 1.0, 0.0, 1.0], false);
        // SAFETY: inside the committed memory.
        unsafe { std::slice::from_raw_parts_mut(mem.add(RECORD) as *mut u32, 4) }.copy_from_slice(&[3, 1, 0, 0]);
        let ops = [Run::targets(), Run::blue(), r.draw(FROM_VERTEX, VERTS_A, Geometry::DirectIndirect { record: mem as u64 + RECORD as u64 })];
        let (n, p) = r.run(&ops, COLOR)?;
        r.check("an indirect draw, clamped by the list's clamp run", p[LOWER_LEFT] == [255, 255, 0, 255] && p[UPPER_RIGHT] == BLUE, format!("{n} records, {:?}", p[LOWER_LEFT]));
        // A record of 0 vertices draws nothing.
        // SAFETY: inside the committed memory.
        unsafe { std::slice::from_raw_parts_mut(mem.add(RECORD) as *mut u32, 4) }.copy_from_slice(&[0, 1, 0, 0]);
        let (_, p) = r.run(&ops, COLOR)?;
        r.check("an indirect draw of no vertices", p[LOWER_LEFT] == BLUE, format!("{:?}", p[LOWER_LEFT]));

        // 8. Mesh dispatches in a list: one group draws the lower left half;
        //    an indirect one (2x5x5, x only after the clamp) draws both.
        let cyan = [0, 255, 255, 255];
        let mesh = |r: &Run, geometry| {
            let mut op = r.draw(MESH, VERTS_A, geometry);
            if let ListOp::Draw(d) = &mut op {
                d.vertex.clear();
            }
            op
        };
        let one = Geometry::Mesh { groups: [1, 1, 1], object: [1, 1, 1], mesh: [32, 1, 1] };
        let ops = [Run::targets(), Run::blue(), mesh(&r, one)];
        let (n, p) = r.run(&ops, COLOR)?;
        r.check("a mesh dispatch of 1 group", p[LOWER_LEFT] == cyan && p[UPPER_RIGHT] == BLUE, format!("{n} records, {:?} and {:?}", p[LOWER_LEFT], p[UPPER_RIGHT]));
        // SAFETY: inside the committed memory.
        unsafe { std::slice::from_raw_parts_mut(mem.add(RECORD) as *mut u32, 4) }.copy_from_slice(&[2, 5, 5, 0]);
        let indirect = Geometry::MeshIndirect { record: mem as u64 + RECORD as u64, object: [1, 1, 1], mesh: [32, 1, 1] };
        let ops = [Run::targets(), Run::blue(), mesh(&r, indirect)];
        let (n, p) = r.run(&ops, COLOR)?;
        r.check("an indirect mesh dispatch, clamped by the list's clamp run", p[LOWER_LEFT] == cyan && p[UPPER_RIGHT] == cyan, format!("{n} records, {:?} and {:?}", p[LOWER_LEFT], p[UPPER_RIGHT]));

        // 9. A pixel stage samples a texture only through a heap entry's
        //    gpuResourceID, as converted shaders reach theirs. Pass one draws
        //    into SAMPLED, pass two draws it back into COLOR with a triangle
        //    that covers the target; the pass names the texture's view in use
        //    (`UseTextures`) before the draw.
        r.c.push(&Record::make_texture(SAMPLED, RGBA8, SIDE, SIDE));
        let answer = Box::new(0u64);
        let view = TextureView { view: SAMPLED_VIEW, texture: SAMPLED, texture_type: 2, first_mip: 0, mips: 1, first_slice: 0, slices: 1 };
        r.c.push(&Record::make_texture_view(&view, &*answer as *const u64 as u64));
        let f = r.c.commit();
        r.c.wait(f, T)?;
        // SAFETY: the Mac side wrote the answer before the wait ended.
        let resource = unsafe { (&*answer as *const u64).read_volatile() };
        if resource == 0 {
            return Err("no texture view of the sampled texture".into());
        }
        // SAFETY: inside the committed memory, 8-byte aligned.
        unsafe { (mem.add(HEAP) as *mut [u64; 3]).write([0, resource, 0]) };
        let big = [[-1.0, -1.0, 0.5, 1.0], [0.0; 4], [3.0, -1.0, 0.5, 1.0], [0.0; 4], [-1.0, 3.0, 0.5, 1.0], [0.0; 4]];
        // SAFETY: inside the committed memory.
        unsafe { std::slice::from_raw_parts_mut(mem.add(FULL) as *mut [f32; 4], 6) }.copy_from_slice(&big);
        let magenta = [255, 0, 255, 255];
        r.triangle(VERTS_A, 1.0, [1.0, 0.0, 1.0, 1.0], false);
        let read = [TextureUse { texture: SAMPLED_VIEW, write: false }];
        let into_sampled = |r: &Run| {
            [
                ListOp::Targets { colors: vec![SAMPLED], depth: None },
                ListOp::ClearColor { texture: SAMPLED, color: [0.25, 0.5, 0.75, 1.0] },
                r.direct(FROM_VERTEX, VERTS_A),
                r.direct(FROM_VERTEX, VERTS_B),
            ]
        };
        let mut ops = into_sampled(&r).to_vec();
        ops.extend([Run::targets(), r.textured(FULL, &read)]);
        let (n, p) = r.run(&ops, COLOR)?;
        r.check("a pixel stage samples a texture an earlier pass drew", p[LOWER_LEFT] == magenta && p[UPPER_RIGHT] == green, format!("{n} records, {:?} and {:?}", p[LOWER_LEFT], p[UPPER_RIGHT]));

        // 10. The same texture read by two draws of one pass and again by a
        //     later pass, with the texture drawn over in between: each pass
        //     names it once, and a draw reads the texture as the passes before
        //     it left it (the last read sees the blue and green drawn over the
        //     magenta of the first, a stale one would show magenta).
        let mut ops = into_sampled(&r).to_vec();
        ops.extend([
            Run::targets(),
            r.textured(FULL, &read),
            r.textured(FULL, &read),
            ListOp::Targets { colors: vec![SAMPLED], depth: None },
            ListOp::ClearColor { texture: SAMPLED, color: [0.25, 0.5, 0.75, 1.0] },
            r.direct(FROM_VERTEX, VERTS_B),
            Run::targets(),
            r.textured(FULL, &read),
        ]);
        let (n, p) = r.run(&ops, COLOR)?;
        r.check("a texture read in two passes is the texture as the passes before them left it", p[LOWER_LEFT] == BLUE && p[UPPER_RIGHT] == green, format!("{n} records, {:?} and {:?}", p[LOWER_LEFT], p[UPPER_RIGHT]));

        // 11. Bindless: a pixel stage takes the texture of the heap entry its
        //     index names, the index read from the top-level buffer when the
        //     GPU runs (the host cannot know it), and the draw declares no
        //     texture. Three textures are drawn into by passes of the list
        //     (red, green, yellow), entries 1 to 3 name their views; two lists
        //     pick entry 3 and entry 2.
        let mut entries = [0u64; 3];
        let answers: Vec<Box<u64>> = BINDLESS.iter().map(|_| Box::new(0u64)).collect();
        for (&(texture, view), answer) in BINDLESS.iter().zip(&answers) {
            r.c.push(&Record::make_texture(texture, RGBA8, SIDE, SIDE));
            let v = TextureView { view, texture, texture_type: 2, first_mip: 0, mips: 1, first_slice: 0, slices: 1 };
            r.c.push(&Record::make_texture_view(&v, &**answer as *const u64 as u64));
        }
        let f = r.c.commit();
        r.c.wait(f, T)?;
        for (entry, answer) in entries.iter_mut().zip(&answers) {
            // SAFETY: the Mac side wrote the answer before the wait ended.
            *entry = unsafe { (&**answer as *const u64).read_volatile() };
            if *entry == 0 {
                return Err("no texture view for a bindless texture".into());
            }
        }
        for (k, entry) in entries.iter().enumerate() {
            // SAFETY: entries 1 to 3 of the heap, inside the committed memory.
            unsafe { (mem.add(HEAP) as *mut [u64; 3]).add(k + 1).write([0, *entry, 0]) };
        }
        let colors = [[1.0, 0.0, 0.0, 1.0], [0.0, 1.0, 0.0, 1.0], [1.0, 1.0, 0.0, 1.0]];
        let bytes = [[255, 0, 0, 255], [0, 255, 0, 255], [255, 255, 0, 255]];
        let fill: Vec<ListOp> = BINDLESS
            .iter()
            .zip(colors)
            .flat_map(|(&(texture, _), color)| [ListOp::Targets { colors: vec![texture], depth: None }, ListOp::ClearColor { texture, color }])
            .collect();
        for (pick, expect) in [(3u32, 2usize), (2, 1), (1, 0)] {
            // SAFETY: the top-level buffer's second word, inside the committed memory.
            unsafe { (mem.add(TOP + 8) as *mut u32).write(pick) };
            let mut ops = fill.clone();
            ops.extend([Run::targets(), r.direct(DYNAMIC, FULL)]);
            let (n, p) = r.run(&ops, COLOR)?;
            r.check(
                &format!("a texture picked by a heap index read at run time (entry {pick}), declared nowhere"),
                p.iter().all(|t| *t == bytes[expect]),
                format!("{n} records, {:?} and {:?}, wanted {:?}", p[LOWER_LEFT], p[UPPER_RIGHT], bytes[expect]),
            );
        }
        Ok(r.failures)
    }
}
