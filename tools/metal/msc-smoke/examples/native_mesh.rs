//! End-to-end test of a native mesh draw of real DXIL under Wine (the native
//! draw lists' mesh dispatch, `victory_metal_proto::native::Geometry::Mesh`):
//! a mesh stage and a pixel stage compiled by DXC (D3DMetal's), converted by
//! Metal Shader Converter on the Mac side (`Cmd::MakeComputeDxil`, the mesh
//! stage's threadgroup size from its reflection), a mesh render pipeline
//! (`Cmd::MakeRender`), and lists run over title memory (NoCopy) whose mesh
//! dispatches carry sizes of 0, as the game records them: the Mac side runs
//! the pipeline's own. The pixels are read back and checked from the CPU.
//!   native_mesh.exe <ms.dxil> <ps.dxil> [<emitted_ms.dxil> <ps_flat.dxil>]   (Windows paths)
//! Built and run by tools/metal/msc-smoke/run-mesh.sh, which has
//! tools/metal/msc-probes' `ms_tri.hlsl` and `ps_color.hlsl` compiled by DXC
//! and victory-shader's own one-triangle mesh program emitted
//! (`emit::msc_tests`) with the pixel stage of `ps_flat.hlsl`. It lives with
//! the Mac-side tool, not in victory-metal-proto's examples, and uses only
//! that crate's public API.
//!
//! The DXC mesh stage has 64 threads in a group. Group 0 draws the lower left
//! half of the target, group 1 the upper right one, and corner 2 is written
//! by thread 63 only: a group of fewer threads leaves the half undrawn. The
//! emitter's program has 32 threads and one triangle that covers the target.

#[cfg(not(windows))]
fn main() {
    eprintln!("native_mesh runs under Wine (x86_64-pc-windows-gnullvm)");
}

#[cfg(windows)]
fn main() {
    std::process::exit(win::main());
}

#[cfg(windows)]
mod win {
    use std::time::{Duration, Instant};
    use victory_metal_proto::native::{Draw, Env, Geometry, Heaps, ListOp, Scratch, records, scratch_needed};
    use victory_metal_proto::{Client, Raster, Record, RenderDesc, RenderState, STAGE_MESH};
    use windows_sys::Win32::System::Memory::*;

    const T: Duration = Duration::from_secs(20);
    const LEN: usize = 1 << 20;
    const SIDE: u32 = 64;
    const ROW: u32 = SIDE * 4;
    // Layout of the memory (byte offsets).
    const RECORD: usize = 0x300;
    const SCRATCH: usize = 0x400;
    const TOP: usize = 0x500;
    const PIXELS: usize = 0x10000;
    const NOTHING: usize = 0x700;
    const COLOR: u32 = 1;
    const BUF: u32 = 1;
    const ALIAS: u32 = 2;
    const RGBA8: u32 = 28;
    // Stage function ids, and the render pipelines'.
    const MESH_STAGE: u32 = 10;
    const PIXEL_STAGE: u32 = 11;
    const PIPELINE: u32 = 12;
    const EMITTED_MESH_STAGE: u32 = 20;
    const FLAT_PIXEL_STAGE: u32 = 21;
    const EMITTED_PIPELINE: u32 = 22;
    /// The flags the game converts graphics stages with (`native_metal::send_stage`).
    const GRAPHICS_FLAGS: u32 = 0xc01;
    const STAGE_PIXEL: u32 = 2;
    const BLUE: [u8; 4] = [64, 128, 191, 255];
    const CYAN: [u8; 4] = [0, 255, 255, 255];
    const LOWER_LEFT: usize = (SIDE as usize - 4) * SIDE as usize + 4;
    const UPPER_RIGHT: usize = 4 * SIDE as usize + (SIDE as usize - 4);

    pub fn main() -> i32 {
        match run() {
            Ok(0) => {
                println!("\nNATIVE MESH PASS");
                0
            }
            Ok(n) => {
                println!("\nNATIVE MESH FAIL: {n} case(s)");
                1
            }
            Err(e) => {
                println!("\nNATIVE MESH ERROR: {e}");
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
        /// A mesh dispatch of pipeline `pipeline` with the given sizes.
        fn mesh(&self, pipeline: u32, geometry: Geometry) -> ListOp {
            ListOp::Draw(Draw {
                state: RenderState {
                    pipeline,
                    depth_stencil: 0,
                    raster: Raster::default(),
                    viewport: [0.0, 0.0, SIDE as f32, SIDE as f32, 0.0, 1.0],
                    scissor: [0, 0, SIDE, SIDE],
                    stencil_ref: 0,
                    blend: [0.0; 4],
                },
                primitive: 3,
                geometry,
                args: self.gpu_at(TOP),
                vertex: Vec::new(),
            })
        }
        /// Encodes and pushes `ops`; the pixels of the target.
        fn run(&mut self, ops: &[ListOp]) -> Result<Vec<[u8; 4]>, String> {
            let env = Env {
                heaps: Heaps { resources: Some((BUF, NOTHING as u64)), samplers: None },
                scratch: Some(Scratch { buffer: BUF, offset: SCRATCH as u64, len: scratch_needed(ops).max(16) }),
                widest: 1 << 20,
            };
            let r = records(ops, &[], env, |a| self.locate(a), |a| self.title(a)).map_err(|e| format!("refused: {e:?}"))?;
            for rec in &r {
                self.c.push(rec);
            }
            self.c.push(&Record::read_texture(COLOR, BUF, PIXELS as u64, ROW));
            let f = self.c.commit();
            self.c.wait(f, T)?;
            // SAFETY: what the GPU wrote, inside the committed memory.
            let p = unsafe { std::slice::from_raw_parts(self.mem.add(PIXELS) as *const [u8; 4], (SIDE * SIDE) as usize) };
            Ok(p.to_vec())
        }
        fn check(&mut self, name: &str, ok: bool, detail: String) {
            println!("{} {name}: {detail}", if ok { "ok  " } else { "FAIL" });
            if !ok {
                self.failures += 1;
            }
        }
        /// Pushes `record`, whose answer lands at `answer`, and waits for it.
        fn answered(&mut self, what: &str, record: &Record, answer: &u64) -> Result<u64, String> {
            self.c.push(record);
            let t = Instant::now();
            let mut got = 0;
            while got == 0 && t.elapsed() < T {
                // The Mac side converts off its queue thread: the answer comes after some commit.
                let f = self.c.commit();
                self.c.wait(f, T)?;
                // SAFETY: the Mac side writes the answer once.
                got = unsafe { std::ptr::read_volatile(answer) };
                if got == 0 {
                    std::thread::sleep(Duration::from_millis(5));
                }
            }
            println!("{what}: answer {got}, {:.1} ms", t.elapsed().as_secs_f64() * 1e3);
            Ok(got)
        }
    }

    impl Run {
        /// Has the Mac side convert `ms` and `ps` and make mesh pipeline `ids[2]` of them.
        fn pipeline(&mut self, ids: [u32; 3], ms: &[u8], ps: &[u8]) -> Result<(), String> {
            let [mesh_id, pixel_id, pipeline] = ids;
            for (id, stage, dxil, what) in [(mesh_id, STAGE_MESH, ms, "mesh stage"), (pixel_id, STAGE_PIXEL, ps, "pixel stage")] {
                let answer = Box::new(0u64);
                let record = Record::make_stage_dxil(id, stage, GRAPHICS_FLAGS, &[], &[], dxil, &*answer as *const u64 as u64);
                if self.answered(&format!("{what} from DXIL ({} bytes)", dxil.len()), &record, &answer)? != 1 {
                    return Err(format!("{what} not converted: {:?}", self.c.shared().error()));
                }
            }
            let mut d = RenderDesc { id: pipeline, mesh: true, first: mesh_id, fragment: pixel_id, targets: 1, topology: 3, samples: 1, ..Default::default() };
            d.formats[0] = RGBA8;
            d.blend[0][7] = 0xf;
            let answer = Box::new(0u64);
            if self.answered("mesh render pipeline", &Record::make_render(&d, &*answer as *const u64 as u64), &answer)? != 1 {
                return Err(format!("mesh pipeline not made: {:?}", self.c.shared().error()));
            }
            Ok(())
        }
    }

    fn run() -> Result<u32, String> {
        let mut args = std::env::args().skip(1);
        let (ms_path, ps_path) = (args.next(), args.next());
        let (Some(ms_path), Some(ps_path)) = (ms_path, ps_path) else {
            return Err("usage: native_mesh.exe <ms.dxil> <ps.dxil> [<emitted_ms.dxil> <ps_flat.dxil>]".into());
        };
        let emitted = args.next().zip(args.next());
        let read = |p: &str| std::fs::read(p).map_err(|e| format!("{p}: {e}"));
        let (ms, ps) = (read(&ms_path)?, read(&ps_path)?);
        let c = Client::connect(Duration::from_secs(15))?;
        println!("connected to {}\n", c.shared().device());
        // SAFETY: plain allocation, checked.
        let mem = unsafe { VirtualAlloc(std::ptr::null(), LEN, MEM_COMMIT | MEM_RESERVE, PAGE_READWRITE) } as *mut u8;
        if mem.is_null() {
            return Err("no memory".into());
        }
        let reply = Box::new(0u64);
        let mut r = Run { c, mem, gpu: 0, failures: 0 };
        // Two buffers over the memory: the second names what the stages
        // reach by GPU address, resident.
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

        // The stages from DXIL, then the pipelines.
        r.pipeline([MESH_STAGE, PIXEL_STAGE, PIPELINE], &ms, &ps)?;
        if let Some((ms, ps)) = &emitted {
            r.pipeline([EMITTED_MESH_STAGE, FLAT_PIXEL_STAGE, EMITTED_PIPELINE], &read(ms)?, &read(ps)?)?;
        }
        // SAFETY: inside the committed memory, aligned.
        unsafe { (mem.add(TOP) as *mut u64).write(0) };

        let targets = ListOp::Targets { colors: vec![COLOR], depth: None };
        let blue = ListOp::ClearColor { texture: COLOR, color: [0.25, 0.5, 0.75, 1.0] };

        // 1. One group with the sizes the game records (all 0): the Mac side
        //    runs the mesh stage's own 64 threads, and the lower left half draws.
        let zero = |groups| Geometry::Mesh { groups, object: [0; 3], mesh: [0; 3] };
        let (ops, p) = {
            let ops = [targets.clone(), blue.clone(), r.mesh(PIPELINE, zero([1, 1, 1]))];
            let p = r.run(&ops)?;
            (ops, p)
        };
        r.check(
            "a mesh dispatch of 1 group, sizes 0 (the pipeline's threads)",
            p[LOWER_LEFT] == CYAN && p[UPPER_RIGHT] == BLUE,
            format!("{} ops, lower left {:?}, upper right {:?}", ops.len(), p[LOWER_LEFT], p[UPPER_RIGHT]),
        );

        // 2. Two groups: both halves.
        let p = r.run(&[targets.clone(), blue.clone(), r.mesh(PIPELINE, zero([2, 1, 1]))])?;
        r.check("a mesh dispatch of 2 groups, sizes 0", p[LOWER_LEFT] == CYAN && p[UPPER_RIGHT] == CYAN, format!("lower left {:?}, upper right {:?}", p[LOWER_LEFT], p[UPPER_RIGHT]));

        // 3. An indirect dispatch (2 x 5 x 5: x only, after the list's clamp), sizes 0.
        // SAFETY: inside the committed memory.
        unsafe { std::slice::from_raw_parts_mut(mem.add(RECORD) as *mut u32, 4) }.copy_from_slice(&[2, 5, 5, 0]);
        let indirect = Geometry::MeshIndirect { record: mem as u64 + RECORD as u64, object: [0; 3], mesh: [0; 3] };
        let p = r.run(&[targets.clone(), blue.clone(), r.mesh(PIPELINE, indirect)])?;
        r.check("an indirect mesh dispatch, sizes 0, clamped by the list's clamp run", p[LOWER_LEFT] == CYAN && p[UPPER_RIGHT] == CYAN, format!("lower left {:?}, upper right {:?}", p[LOWER_LEFT], p[UPPER_RIGHT]));

        // 4. Not a check, a measurement: the same dispatch with 32 threads
        //    asked for (below the shader's 64) leaves corner 2 unwritten.
        let short = Geometry::Mesh { groups: [1, 1, 1], object: [1, 1, 1], mesh: [32, 1, 1] };
        let p = r.run(&[targets.clone(), blue.clone(), r.mesh(PIPELINE, short)])?;
        println!("info mesh dispatch with 32 threads asked for (the shader has 64): lower left {:?}, upper right {:?}", p[LOWER_LEFT], p[UPPER_RIGHT]);

        // 5. The emitter's own mesh program (32 threads, one triangle over the
        //    whole target), sizes 0: the converter's reflection gives its 32.
        if emitted.is_some() {
            let p = r.run(&[targets, blue, r.mesh(EMITTED_PIPELINE, zero([1, 1, 1]))])?;
            let covered = p.iter().filter(|t| **t == CYAN).count();
            r.check(
                "the emitter's mesh program, 1 group, sizes 0",
                covered == p.len(),
                format!("{covered} of {} pixels cyan, lower left {:?}, upper right {:?}", p.len(), p[LOWER_LEFT], p[UPPER_RIGHT]),
            );
        }
        Ok(r.failures)
    }
}
