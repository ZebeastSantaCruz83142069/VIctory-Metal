//! Tests of the Metal bridge, run under Wine with the bridge on the paths
//! (VICTORY_METAL_DLL, WINEDLLPATH, VICTORY_MSC_LIB; the Wine test runner sets
//! them when the bridge is built). Without it each test prints SKIPPED and
//! passes.

use std::time::{Duration, Instant};

use windows_sys::Win32::System::Memory::{MEM_COMMIT, MEM_RELEASE, MEM_RESERVE, PAGE_READWRITE, VirtualAlloc, VirtualFree};

use super::*;

fn bridge(test: &str) -> Option<&'static Metal> {
    let m = metal();
    if m.is_none() {
        println!("SKIPPED {test}: no Metal bridge (VICTORY_METAL_DLL, WINEDLLPATH)");
    }
    m
}

/// Committed memory of our own, 64 KiB aligned as title memory is.
struct Memory {
    at: *mut u8,
    len: usize,
}

impl Memory {
    fn new(len: usize) -> Memory {
        // SAFETY: a plain allocation of fresh pages.
        let at = unsafe { VirtualAlloc(std::ptr::null(), len, MEM_RESERVE | MEM_COMMIT, PAGE_READWRITE) };
        assert!(!at.is_null());
        Memory { at: at.cast(), len }
    }

    fn bytes(&self) -> &mut [u8] {
        // SAFETY: our committed pages; tests read them only when the GPU is done.
        unsafe { std::slice::from_raw_parts_mut(self.at, self.len) }
    }

    fn words(&self) -> &mut [u32] {
        // SAFETY: as `bytes`; the allocation is page-aligned.
        unsafe { std::slice::from_raw_parts_mut(self.at.cast(), self.len / 4) }
    }
}

impl Drop for Memory {
    fn drop(&mut self) {
        // SAFETY: our allocation, no longer used.
        unsafe { VirtualFree(self.at.cast(), 0, MEM_RELEASE) };
    }
}

#[test]
fn wrapped_memory_is_filled_then_copied_by_the_gpu_in_order() {
    let Some(m) = bridge("wrapped_memory_is_filled_then_copied_by_the_gpu_in_order") else { return };
    let memory = Memory::new(1 << 20);
    let w = m.wrap(memory.at, memory.len).expect("wrap");
    let mut s = Stream::default();
    s.fill(w.handle, 0x1_0000, 0x1_0000, 0xab);
    s.barrier();
    s.copy((w.handle, 0x1_0000), (w.handle, 0x4_0000), 0x100);
    let serial = m.submit(&mut s).expect("submit");
    assert!(m.wait(serial, Duration::from_secs(5)) >= serial, "the GPU did not finish");
    let b = memory.bytes();
    assert!(b[0x1_0000..0x2_0000].iter().all(|&x| x == 0xab));
    assert!(b[0x4_0000..0x4_0100].iter().all(|&x| x == 0xab), "the copy ran before the fill");
    assert_eq!((b[0xffff], b[0x2_0000], b[0x4_0100]), (0, 0, 0));
    assert_eq!(m.errors(), 0);
    m.release(w.handle);
}

/// A buffer wrapped without residency (`VICTORY_METAL_LAZY_RESIDENCY`'s
/// steps) is made resident before the first submission that reaches it, and
/// the GPU's work lands in it as in any wrap; making it resident twice does
/// nothing.
#[test]
fn a_wrap_made_resident_later_takes_the_gpus_work() {
    let Some(m) = bridge("a_wrap_made_resident_later_takes_the_gpus_work") else { return };
    let memory = Memory::new(1 << 20);
    let w = m.wrap_deferred(memory.at, memory.len).expect("wrap");
    m.make_resident(w.handle);
    m.make_resident(w.handle);
    let mut s = Stream::default();
    s.fill(w.handle, 0x1_0000, 0x1_0000, 0xcd);
    s.barrier();
    s.copy((w.handle, 0x1_0000), (w.handle, 0x4_0000), 0x100);
    let serial = m.submit(&mut s).expect("submit");
    assert!(m.wait(serial, Duration::from_secs(5)) >= serial, "the GPU did not finish");
    let b = memory.bytes();
    assert!(b[0x1_0000..0x2_0000].iter().all(|&x| x == 0xcd));
    assert!(b[0x4_0000..0x4_0100].iter().all(|&x| x == 0xcd));
    assert_eq!(m.errors(), 0);
    m.release(w.handle);
}

/// Title memory the write watch guards is read-only when it is wrapped;
/// Metal then maps it read-only for the GPU and drops its stores without
/// an error. The backend's wraps open such pages meanwhile
/// (`memory::wrap_writable`): the GPU's fill lands.
#[test]
fn gpu_writes_land_in_memory_read_only_when_wrapped() {
    use windows_sys::Win32::System::Memory::{PAGE_READONLY, VirtualProtect};
    let Some(m) = bridge("gpu_writes_land_in_memory_read_only_when_wrapped") else { return };
    let memory = Memory::new(1 << 16);
    let mut old = 0;
    // SAFETY: ours.
    assert_ne!(unsafe { VirtualProtect(memory.at.cast(), memory.len, PAGE_READONLY, &mut old) }, 0);
    memory::wrap(memory.at as usize, memory.len);
    let place = memory::translate(memory.at as u64, 4096).expect("wrapped");
    let mut s = Stream::default();
    s.fill(place.handle, 0, 4096, 0xab);
    let serial = m.submit(&mut s).expect("submit");
    assert!(m.wait(serial, Duration::from_secs(5)) >= serial, "the GPU did not finish");
    assert_eq!(m.errors(), 0);
    let b = memory.bytes();
    assert!(b[..4096].iter().all(|&x| x == 0xab), "the GPU's fill was dropped: {:x?}", &b[..8]);
    memory::unwrap(memory.at as usize, 0);
    // SAFETY: ours; writable again for its drop.
    unsafe { VirtualProtect(memory.at.cast(), memory.len, old, &mut old) };
}

#[test]
fn the_completion_word_moves_with_no_wait() {
    let Some(m) = bridge("the_completion_word_moves_with_no_wait") else { return };
    let memory = Memory::new(1 << 16);
    let w = m.wrap(memory.at, memory.len).expect("wrap");
    let mut s = Stream::default();
    s.fill(w.handle, 0, 4096, 1);
    let serial = m.submit(&mut s).expect("submit");
    let start = Instant::now();
    while m.completed() < serial {
        assert!(start.elapsed() < Duration::from_secs(5), "the completion word stayed at {}", m.completed());
        std::thread::sleep(Duration::from_millis(1));
    }
    assert_eq!(memory.bytes()[4095], 1);
    m.release(w.handle);
}

#[test]
fn wait_keeps_every_write_visible_across_completion_ring_wrap() {
    let Some(m) = bridge("wait_keeps_every_write_visible_across_completion_ring_wrap") else { return };
    const COMMANDS: usize = 280;
    let memory = Memory::new(1 << 16);
    memory.bytes().fill(0);
    let wrapped = m.wrap(memory.at, memory.len).expect("wrap");
    let errors = m.errors();
    let mut last = 0;
    for i in 0..COMMANDS {
        let mut stream = Stream::default();
        stream.fill(wrapped.handle, (i * 4) as u64, 4, (i % 251 + 1) as u8);
        last = m.submit(&mut stream).expect("submit after reusing a completion slot");
    }
    assert!(m.wait(last, Duration::from_secs(5)) >= last);
    assert_eq!(m.errors(), errors);
    for (i, bytes) in memory.bytes()[..COMMANDS * 4].chunks_exact(4).enumerate() {
        assert_eq!(bytes, [(i % 251 + 1) as u8; 4], "missing fill {i}");
    }
    m.release(wrapped.handle);
}

/// binding-test.hlsl: VIctory's host binding contract (user data at b0,
/// root views in space 1, the space-2 tables, a static sampler, both heaps
/// directly indexed), compiled by the build script's DXC.
#[cfg(victory_dxc_metal)]
const BINDING: &[u8] = include_bytes!(concat!(env!("OUT_DIR"), "/metal-binding.dxil"));

/// The converter runtime's heap entry: GPU address, texture view id, metadata.
#[cfg(victory_dxc_metal)]
#[repr(C)]
#[derive(Clone, Copy)]
struct Entry {
    gpu: u64,
    view: u64,
    metadata: u64,
}

#[cfg(victory_dxc_metal)]
#[test]
fn the_binding_contract_runs_on_metal_through_the_converter() {
    let name = "the_binding_contract_runs_on_metal_through_the_converter";
    let Some(m) = bridge(name) else { return };
    run_binding(m, BINDING, name);
}

#[cfg(victory_dxc_metal)]
fn binding_static_sampler() -> victory_shader::emit::root::RootSampler {
    use victory_shader::emit::root::{RootSampler, Visibility};
    let sampler = victory_shader::emit::StaticSampler {
        filter: 0x15,
        address: [1, 1, 1],
        mip_lod_bias: 0.0,
        max_anisotropy: 16,
        comparison: 4,
        border: 2,
        min_lod: 0.0,
        max_lod: f32::MAX,
    };
    RootSampler {
        sampler,
        filter: sampler.filter,
        register: 0,
        space: 0,
        visibility: Visibility::All,
    }
}

/// The same shader built with no root signature, given one by
/// `victory_shader::emit::root` (the Metal backend's way): the converter
/// must read it as DXC's.
#[cfg(victory_dxc_metal)]
#[test]
fn a_root_signature_of_ours_binds_as_dxcs_does() {
    use victory_shader::emit::root::{Param, ParamKind, RootLayout, Visibility, with_root_signature};
    let name = "a_root_signature_of_ours_binds_as_dxcs_does";
    let Some(m) = bridge(name) else { return };
    let view = |kind, register, space| Param { kind, register, space, visibility: Visibility::All };
    let layout = RootLayout {
        params: vec![
            view(ParamKind::Constants { dwords: 16 }, 0, 0),
            view(ParamKind::Cbv, 3, 1),
            view(ParamKind::Srv, 5, 1),
            view(ParamKind::Uav, 2, 1),
            view(ParamKind::Srv, 0, 2),
            view(ParamKind::Uav, 0, 2),
            view(ParamKind::Srv, 1, 2),
        ],
        samplers: vec![binding_static_sampler()],
        flags: RootLayout::flags_for(true),
    };
    let container = with_root_signature(BARE, &layout.serialize()).expect("container");
    run_binding(m, &container, name);
}

#[cfg(victory_dxc_metal)]
const BARE: &[u8] = include_bytes!(concat!(env!("OUT_DIR"), "/metal-binding-bare.dxil"));

/// Converts `container` (binding-test.hlsl with a root signature), runs it
/// with every binding filled, and checks every output.
#[cfg(victory_dxc_metal)]
fn run_binding(m: &Metal, container: &[u8], name: &str) {
    let pipeline = match m.compute_pipeline(container) {
        Ok(p) => p,
        Err(e) if e.contains("VICTORY_MSC_LIB") => {
            println!("SKIPPED {name}: {e}");
            return;
        }
        Err(e) => panic!("pipeline: {e}"),
    };
    assert_eq!(pipeline.threads, [64, 1, 1]);
    // At the fixture's UV, nearest samples the first column (1.0), while
    // linear interpolates a quarter of the way toward the second (2.0).
    const RGBA32_FLOAT: u64 = 125;
    let texture = m
        .texture(TextureArgs { kind: 2, format: RGBA32_FLOAT, width: 4, height: 4, usage: 1, storage: 0, ..Default::default() })
        .expect("texture");
    let mut texels = [0.0f32; 64];
    for (i, texel) in texels.chunks_exact_mut(4).enumerate() {
        texel.fill((1 + 4 * (i % 4)) as f32);
    }
    m.texture_region(texture.handle, true, (4, 4), texels.as_mut_ptr().cast(), 64);
    let sampler = m
        .sampler(SamplerArgs {
            lod_max: u64::from(f32::MAX.to_bits()),
            normalized: 1,
            ..Default::default()
        })
        .expect("sampler");
    // Heaps and data, each its own wrap (a heap is bound from its start).
    let (heap, samplers, data) = (Memory::new(1 << 16), Memory::new(1 << 16), Memory::new(1 << 20));
    let (wh, ws, wd) = (
        m.wrap(heap.at, heap.len).unwrap(),
        m.wrap(samplers.at, samplers.len).unwrap(),
        m.wrap(data.at, data.len).unwrap(),
    );
    let at = |offset: u64| wd.gpu + offset;
    // SAFETY: both heaps hold well over 8 entries of 24 bytes.
    unsafe {
        let views = heap.at.cast::<Entry>();
        views.add(5).write(Entry { gpu: 0, view: texture.resource_id, metadata: 0 });
        views.add(7).write(Entry { gpu: at(0x2000), view: 0, metadata: 512 });
        samplers.at.cast::<Entry>().add(3).write(Entry { gpu: sampler.resource_id, view: 0, metadata: 0 });
    }
    let words = data.words();
    words[0x5000 / 4] = 10;
    words[0x6000 / 4] = 100;
    words[0x7000 / 4] = 1000;
    for i in 0..64 {
        words[0x8000 / 4 + i] = 7 * i as u32;
    }
    // The top-level argument buffer, as the converter's reflection lays it
    // out: 16 user-data dwords, the root view GPU addresses, then the
    // converter's extra table for static samplers.
    let mut arguments = [0u8; 128];
    for (i, v) in [5u32, 3, 7].iter().enumerate() {
        arguments[i * 4..i * 4 + 4].copy_from_slice(&v.to_le_bytes());
    }
    for (i, offset) in [0x5000u64, 0x6000, 0x3000, 0x8000, 0x4000, 0x7000].iter().enumerate() {
        arguments[64 + i * 8..72 + i * 8].copy_from_slice(&at(*offset).to_le_bytes());
    }
    let static_samplers = crate::descriptor::metal::static_sampler_table(&[binding_static_sampler()])
        .expect("static sampler table");
    arguments[112..120].copy_from_slice(&static_samplers.to_le_bytes());
    let mut s = Stream::default();
    s.dispatch(pipeline.handle, pipeline.threads, (wh.handle, ws.handle), &arguments, [1, 1, 1]);
    let serial = m.submit(&mut s).expect("submit");
    assert!(m.wait(serial, Duration::from_secs(5)) >= serial, "the GPU did not finish");
    assert_eq!(m.errors(), 0);
    for i in 0..64u32 {
        let expected = 1.0f32.to_bits() + 7 * i + 10 + 100 + 1000;
        let output = 0x2000 / 4 + 2 * i as usize;
        assert_eq!(words[output], expected, "heap sampler and buffer inputs, thread {i}");
        assert_eq!(words[output + 1], 2.0f32.to_bits(), "static sampler, thread {i}");
        assert_eq!(words[0x3000 / 4 + i as usize], expected, "root UAV, thread {i}");
    }
    assert_eq!(words[0x4000 / 4], 1, "the written-pages bitmap");
    for h in [wh.handle, ws.handle, wd.handle, texture.handle, sampler.handle, pipeline.handle] {
        m.release(h);
    }
}

#[cfg(victory_dxc_metal)]
const DRAW_VS: &[u8] = include_bytes!(concat!(env!("OUT_DIR"), "/metal-draw-vs.dxil"));
#[cfg(victory_dxc_metal)]
const DRAW_PS: &[u8] = include_bytes!(concat!(env!("OUT_DIR"), "/metal-draw-ps.dxil"));
#[cfg(victory_dxc_metal)]
const DRAW_MS: &[u8] = include_bytes!(concat!(env!("OUT_DIR"), "/metal-draw-ms.dxil"));

/// Draws draw-test.hlsl's triangle over a 64x64 RGBA8 target, from its
/// vertex program or (with `mesh`) its mesh program, with each stage given
/// its root signature as the backend gives it, and checks every pixel took
/// the pixel program's colour from its user data.
#[cfg(victory_dxc_metal)]
fn draw_triangle(name: &str, mesh: bool) {
    use victory_shader::emit::root::{Param, ParamKind, RootLayout, Visibility, with_root_signature};
    let Some(m) = bridge(name) else { return };
    // The pipeline's root signature: 4 dwords of user data for the pixel
    // stage; nothing for the first stage.
    let layout = RootLayout {
        params: vec![Param { kind: ParamKind::Constants { dwords: 4 }, register: 0, space: 0, visibility: Visibility::Pixel }],
        samplers: Vec::new(),
        flags: RootLayout::flags_for(false),
    };
    let first_stage = if mesh { Visibility::Mesh } else { Visibility::Vertex };
    let first = with_root_signature(if mesh { DRAW_MS } else { DRAW_VS }, &layout.for_stage(first_stage).serialize()).unwrap();
    let pixel = with_root_signature(DRAW_PS, &layout.for_stage(Visibility::Pixel).serialize()).unwrap();
    const RGBA8_UNORM: u64 = 70;
    let mut targets = RenderTargets { samples: 1, topology: 3, ..Default::default() };
    targets.colors[0] = RGBA8_UNORM;
    targets.blend[0] = blend_word(false, [1, 0, 0], [1, 0, 0], 15);
    let program = if mesh { crate::metal::Program::Mesh(&first) } else { crate::metal::Program::Vertex(&first) };
    let pipeline = match m.render_pipeline(program, Some(&pixel), &targets, &[], 0) {
        Ok(p) => p,
        Err(e) if e.contains("VICTORY_MSC_LIB") => {
            println!("SKIPPED {name}: {e}");
            return;
        }
        Err(e) => panic!("pipeline: {e}"),
    };
    if mesh {
        assert_eq!(pipeline.threads, [1, 1, 1]);
    }
    // Shader read, render target; shared, so the CPU reads it back.
    let target = m
        .texture(TextureArgs { kind: 2, format: RGBA8_UNORM, width: 64, height: 64, usage: 1 | 4, storage: 0, ..Default::default() })
        .expect("target");
    let colours = [[0.25f32, 0.5, 0.75, 1.0], [0.75, 0.25, 0.5, 1.0]];
    let arguments = colours.map(|colour| colour.into_iter().flat_map(f32::to_le_bytes).collect::<Vec<_>>());
    let mut s = Stream::default();
    let attachment = stream::Attachment { texture: target.handle, load: 1, ..Default::default() };
    s.pass(&[(attachment, [0.0; 4])], None, None, (64, 64), 1, 1);
    s.render_pipeline(pipeline.handle, 0);
    s.raster(0, 0, 0, [0.0; 3], 0);
    s.viewports(&[[0.0, 0.0, 64.0, 64.0, 0.0, 1.0]]);
    const TRIANGLE: u64 = 3;
    for (x, bytes) in [(0, &arguments[0]), (0, &arguments[0]), (32, &arguments[1])] {
        s.scissors(&[[x, 0, 32, 64]]);
        s.args(stream::RenderStage::Fragment, (0, 0), bytes);
        if mesh {
            s.draw_mesh([1, 1, 1], pipeline.threads);
        } else {
            s.draw(TRIANGLE, 0, 3, 1, 0);
        }
    }
    s.end_pass();
    let serial = m.submit(&mut s).unwrap_or_else(|bad| panic!("the stream stopped at word {bad}"));
    assert!(m.wait(serial, Duration::from_secs(5)) >= serial, "the GPU did not finish");
    assert_eq!(m.errors(), 0, "a command buffer ended in an error");
    let mut pixels = vec![0u8; 64 * 64 * 4];
    m.texture_region(target.handle, false, (64, 64), pixels.as_mut_ptr(), 256);
    let expected = [[64u8, 128, 191, 255], [191, 64, 128, 255]];
    for (i, actual) in pixels.chunks_exact(4).enumerate() {
        let want = expected[usize::from(i % 64 >= 32)];
        assert!(actual.iter().zip(want).all(|(&a, b)| a.abs_diff(b) <= 1), "pixel {i}: expected {want:?}, got {actual:?}");
    }
    for h in [target.handle, pipeline.handle] {
        m.release(h);
    }
}

#[cfg(victory_dxc_metal)]
#[test]
fn a_vertex_and_pixel_pipeline_draws_with_its_own_root_signatures() {
    draw_triangle("a_vertex_and_pixel_pipeline_draws_with_its_own_root_signatures", false);
}

#[cfg(victory_dxc_metal)]
#[test]
fn a_mesh_and_pixel_pipeline_draws_with_its_own_root_signatures() {
    draw_triangle("a_mesh_and_pixel_pipeline_draws_with_its_own_root_signatures", true);
}

#[cfg(victory_dxc_metal)]
const DRAW_DUAL: &[u8] = include_bytes!(concat!(env!("OUT_DIR"), "/metal-draw-dual.dxil"));

/// Dual-source blending (D3D12's SRC1 factors): the target takes the first
/// source times the second, (0.25, 0.5, 0.75, 1) x 0.5. Metal refuses such
/// a pipeline unless the pixel program writes the second source as target
/// 0's index 1, which the converter does when told to.
#[cfg(victory_dxc_metal)]
#[test]
fn a_dual_source_blend_reads_the_pixel_programs_second_target() {
    use victory_shader::emit::root::{Param, ParamKind, RootLayout, Visibility, with_root_signature};
    let name = "a_dual_source_blend_reads_the_pixel_programs_second_target";
    let Some(m) = bridge(name) else { return };
    let layout = RootLayout {
        params: vec![Param { kind: ParamKind::Constants { dwords: 4 }, register: 0, space: 0, visibility: Visibility::Pixel }],
        samplers: Vec::new(),
        flags: RootLayout::flags_for(false),
    };
    let vertex = with_root_signature(DRAW_VS, &layout.for_stage(Visibility::Vertex).serialize()).unwrap();
    let pixel = with_root_signature(DRAW_DUAL, &layout.for_stage(Visibility::Pixel).serialize()).unwrap();
    const RGBA8_UNORM: u64 = 70;
    // MTLBlendFactorSource1Color and Source1Alpha, zero, add.
    let mut targets = RenderTargets { samples: 1, topology: 3, ..Default::default() };
    targets.colors[0] = RGBA8_UNORM;
    targets.blend[0] = blend_word(true, [15, 0, 0], [17, 0, 0], 15);
    let pipeline = match m.render_pipeline(crate::metal::Program::Vertex(&vertex), Some(&pixel), &targets, &[], 0) {
        Ok(p) => p,
        Err(e) if e.contains("VICTORY_MSC_LIB") => {
            println!("SKIPPED {name}: {e}");
            return;
        }
        Err(e) => panic!("pipeline: {e}"),
    };
    let target = m
        .texture(TextureArgs { kind: 2, format: RGBA8_UNORM, width: 64, height: 64, usage: 1 | 4, storage: 0, ..Default::default() })
        .expect("target");
    let colour = [0.25f32, 0.5, 0.75, 1.0];
    let arguments: Vec<u8> = colour.iter().flat_map(|c| c.to_le_bytes()).collect();
    let mut s = Stream::default();
    let attachment = stream::Attachment { texture: target.handle, load: 1, ..Default::default() };
    s.pass(&[(attachment, [0.0; 4])], None, None, (64, 64), 1, 1);
    s.render_pipeline(pipeline.handle, 0);
    s.raster(0, 0, 0, [0.0; 3], 0);
    s.viewports(&[[0.0, 0.0, 64.0, 64.0, 0.0, 1.0]]);
    s.scissors(&[[0, 0, 64, 64]]);
    s.args(stream::RenderStage::Fragment, (0, 0), &arguments);
    s.draw(3, 0, 3, 1, 0);
    s.end_pass();
    let serial = m.submit(&mut s).unwrap_or_else(|bad| panic!("the stream stopped at word {bad}"));
    assert!(m.wait(serial, Duration::from_secs(5)) >= serial, "the GPU did not finish");
    assert_eq!(m.errors(), 0, "a command buffer ended in an error");
    let mut pixels = vec![0u8; 64 * 64 * 4];
    m.texture_region(target.handle, false, (64, 64), pixels.as_mut_ptr(), 256);
    let want = [32u8, 64, 96, 128];
    let wrong = pixels.chunks(4).filter(|p| p.iter().zip(want).any(|(&a, b)| a.abs_diff(b) > 1)).count();
    assert_eq!(wrong, 0, "{wrong} of 4096 pixels are not {want:?}; the first is {:?}", &pixels[..4]);
    for h in [target.handle, pipeline.handle] {
        m.release(h);
    }
}

#[cfg(victory_dxc_metal)]
const DRAW_INPUT: &[u8] = include_bytes!(concat!(env!("OUT_DIR"), "/metal-draw-input.dxil"));

/// An input layout through Metal's vertex fetch: vs_input reads POSITION
/// (two floats) from the title's slot 0, a vertex buffer in title memory
/// with a stride of 12 (the stride comes with the draw's buffers); two
/// triangles cover the target's left half, every pixel checked.
#[cfg(victory_dxc_metal)]
#[test]
fn an_input_layout_reads_vertex_buffers_through_metals_vertex_fetch() {
    use victory_shader::emit::root::{Param, ParamKind, RootLayout, Visibility, with_root_signature};
    let name = "an_input_layout_reads_vertex_buffers_through_metals_vertex_fetch";
    let Some(m) = bridge(name) else { return };
    let layout = RootLayout {
        params: vec![Param { kind: ParamKind::Constants { dwords: 4 }, register: 0, space: 0, visibility: Visibility::Pixel }],
        samplers: Vec::new(),
        flags: RootLayout::flags_for(false),
    };
    let vertex = with_root_signature(DRAW_INPUT, &layout.for_stage(Visibility::Vertex).serialize()).unwrap();
    let pixel = with_root_signature(DRAW_PS, &layout.for_stage(Visibility::Pixel).serialize()).unwrap();
    const RGBA8_UNORM: u64 = 70;
    let mut targets = RenderTargets { samples: 1, topology: 3, ..Default::default() };
    targets.colors[0] = RGBA8_UNORM;
    targets.blend[0] = blend_word(false, [1, 0, 0], [1, 0, 0], 15);
    let mut position = VertexInput { format: 29, ..Default::default() };
    position.name[..9].copy_from_slice(b"position0");
    let pipeline = match m.render_pipeline(crate::metal::Program::Vertex(&vertex), Some(&pixel), &targets, &[position], 0) {
        Ok(p) => p,
        Err(e) if e.contains("VICTORY_MSC_LIB") => {
            println!("SKIPPED {name}: {e}");
            return;
        }
        Err(e) => panic!("pipeline: {e}"),
    };
    let memory = Memory::new(1 << 16);
    let w = m.wrap(memory.at, memory.len).expect("wrap");
    // The left half, x in [-1, 0]: two triangles, 12 bytes a vertex.
    let corners = [[-1.0f32, 1.0], [0.0, 1.0], [-1.0, -1.0], [0.0, 1.0], [0.0, -1.0], [-1.0, -1.0]];
    for (i, c) in corners.iter().enumerate() {
        memory.bytes()[i * 12..i * 12 + 4].copy_from_slice(&c[0].to_le_bytes());
        memory.bytes()[i * 12 + 4..i * 12 + 8].copy_from_slice(&c[1].to_le_bytes());
    }
    let target = m
        .texture(TextureArgs { kind: 2, format: RGBA8_UNORM, width: 64, height: 64, usage: 1 | 4, storage: 0, ..Default::default() })
        .expect("target");
    let colour = [0.25f32, 0.5, 0.75, 1.0];
    let arguments: Vec<u8> = colour.iter().flat_map(|c| c.to_le_bytes()).collect();
    let mut s = Stream::default();
    let attachment = stream::Attachment { texture: target.handle, load: 1, ..Default::default() };
    s.pass(&[(attachment, [0.0; 4])], None, None, (64, 64), 1, 1);
    s.render_pipeline(pipeline.handle, 0);
    s.raster(0, 0, 0, [0.0; 3], 0);
    s.viewports(&[[0.0, 0.0, 64.0, 64.0, 0.0, 1.0]]);
    s.scissors(&[[0, 0, 64, 64]]);
    s.args(stream::RenderStage::Fragment, (0, 0), &arguments);
    s.vertex_buffers(&[(0, w.handle, 0, 12)]);
    s.draw(3, 0, 6, 1, 0);
    s.end_pass();
    let serial = m.submit(&mut s).unwrap_or_else(|bad| panic!("the stream stopped at word {bad}"));
    assert!(m.wait(serial, Duration::from_secs(5)) >= serial, "the GPU did not finish");
    assert_eq!(m.errors(), 0, "a command buffer ended in an error");
    let mut pixels = vec![0u8; 64 * 64 * 4];
    m.texture_region(target.handle, false, (64, 64), pixels.as_mut_ptr(), 256);
    let want = [64u8, 128, 191, 255];
    let wrong = pixels
        .chunks(4)
        .enumerate()
        .filter(|(i, p)| {
            let expected = if i % 64 < 32 { want } else { [0; 4] };
            p.iter().zip(expected).any(|(&a, b)| a.abs_diff(b) > 1)
        })
        .count();
    assert_eq!(wrong, 0, "{wrong} of 4096 pixels wrong");
    m.release(target.handle);
    m.release(w.handle);
    m.release(pipeline.handle);
}

#[cfg(victory_dxc_metal)]
const DRAW_RECT: &[u8] = include_bytes!(concat!(env!("OUT_DIR"), "/metal-draw-rect.dxil"));

/// Rectangle lists as the backend draws them: draw-test.hlsl's vs_rect with
/// the geometry shader the D3D12 path makes for it (`rectangle_gs`), through
/// the converter's geometry emulation. 16 rectangles with their right angle
/// at each corner in turn, drawn as 2 instances of 8; then 8 of them picked
/// by 16-bit indices from the second half of a 16-rectangle draw. Every
/// pixel is checked: the rectangles' in the pixel program's colour, the
/// rest clear.
#[cfg(victory_dxc_metal)]
#[test]
fn rectangle_lists_draw_through_the_geometry_emulation() {
    use victory_shader::emit::root::{Param, ParamKind, RootLayout, Visibility, with_root_signature};
    let name = "rectangle_lists_draw_through_the_geometry_emulation";
    let Some(m) = bridge(name) else { return };
    let layout = RootLayout {
        params: vec![Param { kind: ParamKind::Constants { dwords: 4 }, register: 0, space: 0, visibility: Visibility::Pixel }],
        samplers: Vec::new(),
        flags: RootLayout::flags_for(false),
    };
    let vertex = with_root_signature(DRAW_RECT, &layout.for_stage(Visibility::Vertex).serialize()).unwrap();
    let geometry = victory_shader::emit::rectangle_gs(&vertex).expect("the rectangle geometry shader");
    let pixel = with_root_signature(DRAW_PS, &layout.for_stage(Visibility::Pixel).serialize()).unwrap();
    const RGBA8_UNORM: u64 = 70;
    let mut targets = RenderTargets { samples: 1, topology: 3, ..Default::default() };
    targets.colors[0] = RGBA8_UNORM;
    targets.blend[0] = blend_word(false, [1, 0, 0], [1, 0, 0], 15);
    let program = crate::metal::Program::Geometry { vertex: &vertex, geometry: &geometry };
    let pipeline = match m.render_pipeline(program, Some(&pixel), &targets, &[], 0) {
        Ok(p) => p,
        Err(e) if e.contains("VICTORY_MSC_LIB") => {
            println!("SKIPPED {name}: {e}");
            return;
        }
        Err(e) => panic!("pipeline: {e}"),
    };
    let [vertices, prims, instances] = pipeline.threads;
    assert!(vertices >= 3 && vertices % 3 == 0 && prims > 0 && instances == 1, "sizes {:?}", pipeline.threads);
    // The indices: rectangles 8 to 15, as a 16-bit index buffer in title
    // memory (wrapped, as the recorder finds it).
    let memory = Memory::new(64 << 10);
    for (i, v) in memory.bytes().chunks_mut(2).take(24).enumerate() {
        v.copy_from_slice(&(24 + i as u16).to_le_bytes());
    }
    let wrapped = m.wrap(memory.at, memory.len).expect("wrap the indices");
    let colour = [0.25f32, 0.5, 0.75, 1.0];
    let arguments: Vec<u8> = colour.iter().flat_map(|c| c.to_le_bytes()).collect();
    for indexed in [false, true] {
        let target = m
            .texture(TextureArgs { kind: 2, format: RGBA8_UNORM, width: 64, height: 64, usage: 1 | 4, storage: 0, ..Default::default() })
            .expect("target");
        let mut s = Stream::default();
        let attachment = stream::Attachment { texture: target.handle, load: 1, ..Default::default() };
        s.pass(&[(attachment, [0.0; 4])], None, None, (64, 64), 1, 1);
        s.render_pipeline(pipeline.handle, 0);
        s.raster(0, 0, 0, [0.0; 3], 0);
        s.viewports(&[[0.0, 0.0, 64.0, 64.0, 0.0, 1.0]]);
        s.scissors(&[[0, 0, 64, 64]]);
        s.args(stream::RenderStage::Object, (0, 0), &[]);
        s.args(stream::RenderStage::Fragment, (0, 0), &arguments);
        if indexed {
            let at = stream::GeometryIndices { wide: false, address: wrapped.gpu };
            s.draw_geometry(pipeline.threads, Some(at), 24, 1, 0, 0, 0);
        } else {
            s.draw_geometry(pipeline.threads, None, 24, 2, 0, 0, 0);
        }
        s.end_pass();
        let serial = m.submit(&mut s).unwrap_or_else(|bad| panic!("the stream stopped at word {bad}"));
        assert!(m.wait(serial, Duration::from_secs(5)) >= serial, "the GPU did not finish");
        assert_eq!(m.errors(), 0, "a command buffer ended in an error");
        let mut pixels = vec![0u8; 64 * 64 * 4];
        m.texture_region(target.handle, false, (64, 64), pixels.as_mut_ptr(), 256);
        let want = [64u8, 128, 191, 255];
        let first = if indexed { 8 } else { 0 };
        let mut wrong = Vec::new();
        for (i, p) in pixels.chunks(4).enumerate() {
            // Row 0 is clip space's top (y = 1).
            let (x, y) = (i % 64, 63 - i / 64);
            let r = y / 16 * 4 + x / 16;
            let inside = (first..16).contains(&r) && (4..12).contains(&(x % 16)) && (4..12).contains(&(y % 16));
            let expected = if inside { want } else { [0; 4] };
            if p.iter().zip(expected).any(|(&a, b)| a.abs_diff(b) > 1) {
                wrong.push((x, y));
            }
        }
        assert!(wrong.is_empty(), "indexed {indexed}: {} pixels wrong, the first at {:?}", wrong.len(), wrong.first());
        m.release(target.handle);
    }
    for h in [wrapped.handle, pipeline.handle] {
        m.release(h);
    }
}

#[cfg(victory_dxc_metal)]
const PAGES: &[u8] = include_bytes!(concat!(env!("OUT_DIR"), "/metal-pages.dxil"));

/// Title memory at computed addresses, through the page table and pairs a
/// view heap's twin keeps (`super::pages`) for wraps made as the backend
/// makes them (`super::memory`), named where title buffers cover them:
/// pages-test.hlsl reads 64 dwords across a page boundary of a wrap the
/// table named when it was made, and writes each plus one into a wrap made
/// after it; reads of memory never wrapped, of a wrap no buffer covers, and
/// of a wrap gone, miss (and read the null view, which must not fault),
/// and writes there are dropped.
#[cfg(victory_dxc_metal)]
#[test]
fn title_memory_is_read_and_written_through_the_page_table() {
    use victory_shader::emit::root::{Param, ParamKind, RootLayout, Visibility, with_root_signature};
    let name = "title_memory_is_read_and_written_through_the_page_table";
    let Some(m) = bridge(name) else { return };
    let layout = RootLayout {
        params: vec![
            Param { kind: ParamKind::Constants { dwords: 4 }, register: 0, space: 0, visibility: Visibility::All },
            Param { kind: ParamKind::Srv, register: 0, space: 2, visibility: Visibility::All },
        ],
        samplers: Vec::new(),
        flags: RootLayout::flags_for(true),
    };
    let container = with_root_signature(PAGES, &layout.serialize()).expect("container");
    let pipeline = match m.compute_pipeline(&container) {
        Ok(p) => p,
        Err(e) if e.contains("VICTORY_MSC_LIB") => {
            println!("SKIPPED {name}: {e}");
            return;
        }
        Err(e) => panic!("pipeline: {e}"),
    };
    let (read, written, never) = (Memory::new(1 << 20), Memory::new(1 << 16), Memory::new(1 << 16));
    let uncovered = Memory::new(1 << 16);
    for (k, w) in read.words().iter_mut().enumerate() {
        *w = 1000 + k as u32;
    }
    uncovered.words().fill(77);
    // Title buffers over `read` and `written`; none over `uncovered`.
    for m in [&read, &written] {
        pages::name_buffer(m.at as u64, m.len as u64);
    }
    memory::wrap(read.at as usize, read.len);
    memory::wrap(uncovered.at as usize, uncovered.len);
    let heap = crate::descriptor::metal::MetalHeap::new(false, 8).expect("a view heap twin");
    let (table, _) = heap.memory().expect("the twin's page table");
    memory::wrap(written.at as usize, written.len);
    let run = |from: u64, to: u64| {
        let mut arguments = Vec::new();
        for v in [from as u32, (from >> 32) as u32, to as u32, (to >> 32) as u32] {
            arguments.extend(v.to_le_bytes());
        }
        arguments.extend(table.to_le_bytes());
        let mut s = Stream::default();
        s.dispatch(pipeline.handle, pipeline.threads, (heap.handle(), 0), &arguments, [1, 1, 1]);
        let serial = m.submit(&mut s).expect("submit");
        assert!(m.wait(serial, Duration::from_secs(5)) >= serial, "the GPU did not finish");
        assert_eq!(m.errors(), 0, "a command buffer ended in an error");
    };
    // Across the first page boundary of `read`.
    let from = read.at as u64 + 0x1_0000 - 0x80;
    run(from, written.at as u64);
    for (i, &w) in written.words()[..64].iter().enumerate() {
        assert_eq!(w, 1000 + (0x1_0000 - 0x80) / 4 + i as u32 + 1, "dword {i} read through the table");
    }
    run(never.at as u64, written.at as u64 + 0x100);
    let out = &written.words()[0x40..0x80];
    assert!(out.iter().all(|&w| w == 0xdead), "memory never wrapped misses: {:x?}", &out[..8]);
    // Wrapped, but no buffer covers it: reads miss, writes are dropped.
    run(uncovered.at as u64, written.at as u64 + 0x300);
    let out = &written.words()[0xc0..0x100];
    assert!(out.iter().all(|&w| w == 0xdead), "memory no buffer covers misses: {:x?}", &out[..8]);
    run(from, uncovered.at as u64);
    assert!(uncovered.words()[..64].iter().all(|&w| w == 77), "no write lands where no buffer covers");
    memory::unwrap(read.at as usize, 0);
    run(from, written.at as u64 + 0x200);
    let out = &written.words()[0x80..0xc0];
    assert!(out.iter().all(|&w| w == 0xdead), "a wrap gone misses: {:x?}", &out[..8]);
    memory::unwrap(written.at as usize, 0);
    memory::unwrap(uncovered.at as usize, 0);
    for m in [&read, &written] {
        pages::buffer_released(m.at as u64, m.len as u64);
    }
    drop(heap);
    m.release(pipeline.handle);
}

#[cfg(victory_dxc_metal)]
const COUNT: &[u8] = include_bytes!(concat!(env!("OUT_DIR"), "/metal-count.dxil"));

/// Indirect dispatches clamped on the GPU as the D3D12 path clamps them:
/// records 16 bytes apart in title memory, {3, 1, 1}, {70000, 70000, 1}
/// (past 2^20 groups: runs empty), {2, 2, 1}, {5, 1, 1}; with a count of 3
/// the last never runs. count-test.hlsl counts the groups that ran.
#[cfg(victory_dxc_metal)]
#[test]
fn indirect_dispatches_run_their_clamped_records_up_to_the_count() {
    use victory_shader::emit::root::{Param, ParamKind, RootLayout, Visibility, with_root_signature};
    let name = "indirect_dispatches_run_their_clamped_records_up_to_the_count";
    let Some(m) = bridge(name) else { return };
    let layout = RootLayout {
        params: vec![Param { kind: ParamKind::Uav, register: 0, space: 0, visibility: Visibility::All }],
        samplers: Vec::new(),
        flags: RootLayout::flags_for(false),
    };
    let container = with_root_signature(COUNT, &layout.serialize()).expect("container");
    let pipeline = match m.compute_pipeline(&container) {
        Ok(p) => p,
        Err(e) if e.contains("VICTORY_MSC_LIB") => {
            println!("SKIPPED {name}: {e}");
            return;
        }
        Err(e) => panic!("pipeline: {e}"),
    };
    let memory = Memory::new(1 << 16);
    let w = m.wrap(memory.at, memory.len).expect("wrap");
    let words = memory.words();
    for (i, r) in [[3u32, 1, 1], [70000, 70000, 1], [2, 2, 1], [5, 1, 1]].iter().enumerate() {
        words[i * 4..i * 4 + 3].copy_from_slice(r);
    }
    let run = |count: Option<u32>| -> u32 {
        let words = memory.words();
        words[0x100 / 4] = count.unwrap_or(0);
        words[0x200 / 4] = 0;
        let counter = (w.gpu + 0x200).to_le_bytes();
        let mut s = Stream::default();
        let what = stream::Indirect::Dispatch { pipeline: pipeline.handle, threads: pipeline.threads, heaps: (0, 0), arguments: &counter };
        s.indirect(what, (w.handle, 0), 16, 4, count.map(|_| (w.handle, 0x100)), 1 << 20);
        let serial = m.submit(&mut s).unwrap_or_else(|bad| panic!("the stream stopped at word {bad}"));
        assert!(m.wait(serial, Duration::from_secs(5)) >= serial, "the GPU did not finish");
        assert_eq!(m.errors(), 0, "a command buffer ended in an error");
        memory.words()[0x200 / 4]
    };
    assert_eq!(run(Some(3)), 3 + 4, "the first three records, the second run empty");
    assert_eq!(run(None), 3 + 4 + 5, "all four");
    assert_eq!(run(Some(0)), 0, "a count of 0 runs none");
    m.release(w.handle);
    m.release(pipeline.handle);
}

#[cfg(victory_dxc_metal)]
const PRODUCER: &[u8] = include_bytes!(concat!(env!("OUT_DIR"), "/metal-indirect-producer.dxil"));

/// The two pipelines of the tests below: indirect-producer-test.hlsl, which
/// writes four argument records, a count (from the word at 0x300) and a zero
/// counter, and count-test.hlsl. `None` without the shader converter.
#[cfg(victory_dxc_metal)]
fn producer_and_counter(m: &Metal, name: &str) -> Option<(ComputePipeline, ComputePipeline)> {
    use victory_shader::emit::root::{Param, ParamKind, RootLayout, Visibility, with_root_signature};
    let layout = RootLayout {
        params: vec![Param { kind: ParamKind::Uav, register: 0, space: 0, visibility: Visibility::All }],
        samplers: Vec::new(),
        flags: RootLayout::flags_for(false),
    }
    .serialize();
    let mut made = Vec::new();
    for code in [PRODUCER, COUNT] {
        let container = with_root_signature(code, &layout).expect("container");
        match m.compute_pipeline(&container) {
            Ok(p) => made.push(p),
            Err(e) if e.contains("VICTORY_MSC_LIB") => {
                println!("SKIPPED {name}: {e}");
                return None;
            }
            Err(e) => panic!("pipeline: {e}"),
        }
    }
    let consumer = made.pop()?;
    Some((made.pop()?, consumer))
}

/// The arguments of a counted indirect dispatch,
/// its count and the counter are all written by a dispatch earlier in the
/// same submission, with a barrier between: the clamp and the indirect
/// dispatch read what the GPU wrote, not what memory held at the submit.
#[cfg(victory_dxc_metal)]
#[test]
fn gpu_written_arguments_drive_indirect_dispatch_in_one_submission() {
    const SENTINEL: u32 = 0xcafe_beef;
    const RECORDS: [[u32; 3]; 4] = [[3, 1, 1], [70000, 70000, 1], [2, 2, 1], [5, 1, 1]];
    let name = "gpu_written_arguments_drive_indirect_dispatch_in_one_submission";
    let Some(m) = bridge(name) else { return };
    let Some((producer, consumer)) = producer_and_counter(m, name) else { return };
    let memory = Memory::new(1 << 16);
    let wrapped = m.wrap(memory.at, memory.len).expect("wrap");
    let output = (wrapped.gpu + 0x200).to_le_bytes();
    let before = m.errors();
    for (count, groups) in [(0, 0), (3, 7), (u32::MAX, 12), (2, 3)] {
        memory.words().fill(SENTINEL);
        memory.words()[0x300 / 4] = count;
        let mut list = Stream::default();
        list.dispatch(producer.handle, producer.threads, (0, 0), &wrapped.gpu.to_le_bytes(), [1, 1, 1]);
        list.barrier();
        let what = stream::Indirect::Dispatch { pipeline: consumer.handle, threads: consumer.threads, heaps: (0, 0), arguments: &output };
        list.indirect(what, (wrapped.handle, 0), 16, 4, Some((wrapped.handle, 0x100)), 1 << 20);
        let serial = m.submit(&mut list).unwrap_or_else(|bad| panic!("the stream stopped at word {bad}"));
        assert!(m.wait(serial, Duration::from_secs(5)) >= serial, "the GPU did not finish");
        assert_eq!(m.errors(), before, "a command buffer ended in an error");
        let mut expected = vec![SENTINEL; memory.len / 4];
        for (i, record) in RECORDS.iter().enumerate() {
            expected[4 * i..4 * i + 3].copy_from_slice(record);
        }
        expected[0x300 / 4] = count;
        expected[0x100 / 4] = count;
        expected[0x200 / 4] = groups;
        for (i, (&actual, &want)) in memory.words().iter().zip(&expected).enumerate() {
            assert_eq!(actual, want, "count {count}, word {i}");
        }
    }
    m.release(wrapped.handle);
    m.release(producer.handle);
    m.release(consumer.handle);
}

/// Indirect dispatches of one record and no count,
/// their arguments written by a dispatch earlier in the same submission:
/// the kind `VICTORY_METAL_DIRECT_INDIRECT_COMPUTE` runs from the title's own
/// arguments. Memory holds zeros at the submit, so a dispatch that fetched
/// its arguments before the producer ran would run no group. A bridge-side
/// UAV clear writes one more record immediately after each indirect run. Both
/// the clamped path and direct modes must count 3 + 4 + 5 + 1 groups.
#[cfg(victory_dxc_metal)]
#[test]
fn gpu_written_single_record_uncounted_indirect_dispatch_in_one_submission() {
    let name = "gpu_written_single_record_uncounted_indirect_dispatch_in_one_submission";
    let Some(m) = bridge(name) else { return };
    let Some((producer, consumer)) = producer_and_counter(m, name) else { return };
    let memory = Memory::new(1 << 16);
    let wrapped = m.wrap(memory.at, memory.len).expect("wrap");
    let output = (wrapped.gpu + 0x200).to_le_bytes();
    let before = m.errors();
    for round in 0..64u32 {
        memory.words().fill(0);
        memory.words()[0x300 / 4] = 4;
        let mut list = Stream::default();
        for _ in 0..2 {
            list.dispatch(producer.handle, producer.threads, (0, 0), &wrapped.gpu.to_le_bytes(), [1, 1, 1]);
            list.barrier();
            for off in [0u64, 32, 48] {
                let what = stream::Indirect::Dispatch { pipeline: consumer.handle, threads: consumer.threads, heaps: (0, 0), arguments: &output };
                list.indirect(what, (wrapped.handle, off), 16, 1, None, 1 << 20);
            }
            // The producer does not touch this record. Start from zero on both
            // passes so an early indirect fetch cannot see the previous clear.
            list.clear_uav(0, wrapped.handle, 0x40, 3, 0, [1; 4]);
            let what = stream::Indirect::Dispatch {
                pipeline: consumer.handle,
                threads: consumer.threads,
                heaps: (0, 0),
                arguments: &output,
            };
            list.indirect(what, (wrapped.handle, 0x40), 16, 1, None, 1 << 20);
            list.barrier();
            list.clear_uav(0, wrapped.handle, 0x40, 3, 0, [0; 4]);
            list.barrier();
        }
        let serial = m.submit(&mut list).unwrap_or_else(|bad| panic!("the stream stopped at word {bad}"));
        assert!(m.wait(serial, Duration::from_secs(5)) >= serial, "the GPU did not finish in round {round}");
        assert_eq!(m.errors(), before, "a command buffer ended in an error in round {round}");
        assert_eq!(memory.words()[0x200 / 4], 13, "round {round}: 3 + 4 + 5 + 1 groups from arguments the GPU wrote");
    }
    m.release(wrapped.handle);
    m.release(producer.handle);
    m.release(consumer.handle);
}

/// Indirect draws, clamped before their render pass: records of
/// draw-test.hlsl's triangle blended additively, so the target shows how
/// many ran: 2 of 4 by their count, then 3 indexed ones of 4.
#[cfg(victory_dxc_metal)]
#[test]
fn indirect_draws_run_their_records_up_to_the_count() {
    use victory_shader::emit::root::{Param, ParamKind, RootLayout, Visibility, with_root_signature};
    let name = "indirect_draws_run_their_records_up_to_the_count";
    let Some(m) = bridge(name) else { return };
    let layout = RootLayout {
        params: vec![Param { kind: ParamKind::Constants { dwords: 4 }, register: 0, space: 0, visibility: Visibility::Pixel }],
        samplers: Vec::new(),
        flags: RootLayout::flags_for(false),
    };
    let vertex = with_root_signature(DRAW_VS, &layout.for_stage(Visibility::Vertex).serialize()).unwrap();
    let pixel = with_root_signature(DRAW_PS, &layout.for_stage(Visibility::Pixel).serialize()).unwrap();
    const RGBA8_UNORM: u64 = 70;
    let mut targets = RenderTargets { samples: 1, topology: 3, ..Default::default() };
    targets.colors[0] = RGBA8_UNORM;
    // One, one, add: each draw adds the colour.
    targets.blend[0] = blend_word(true, [1, 1, 0], [1, 1, 0], 15);
    let pipeline = match m.render_pipeline(crate::metal::Program::Vertex(&vertex), Some(&pixel), &targets, &[], 0) {
        Ok(p) => p,
        Err(e) if e.contains("VICTORY_MSC_LIB") => {
            println!("SKIPPED {name}: {e}");
            return;
        }
        Err(e) => panic!("pipeline: {e}"),
    };
    let memory = Memory::new(1 << 16);
    let w = m.wrap(memory.at, memory.len).expect("wrap");
    let words = memory.words();
    for i in 0..4 {
        // Draws 16 bytes apart; indexed draws 20 bytes apart from 0x100.
        words[i * 4..i * 4 + 4].copy_from_slice(&[3, 1, 0, 0]);
        words[0x100 / 4 + i * 5..0x100 / 4 + i * 5 + 5].copy_from_slice(&[3, 1, 0, 0, 0]);
    }
    words[0x300 / 4] = 2;
    words[0x304 / 4] = 3;
    // The indices, 16-bit, at 0x400.
    memory.bytes()[0x400..0x406].copy_from_slice(&[0, 0, 1, 0, 2, 0]);
    let colour = [0.125f32, 0.25, 0.0625, 0.25];
    let arguments: Vec<u8> = colour.iter().flat_map(|c| c.to_le_bytes()).collect();
    for (indexed, want) in [(false, [64u8, 128, 32, 128]), (true, [96, 191, 48, 191])] {
        let target = m
            .texture(TextureArgs { kind: 2, format: RGBA8_UNORM, width: 64, height: 64, usage: 1 | 4, storage: 0, ..Default::default() })
            .expect("target");
        let mut s = Stream::default();
        let attachment = stream::Attachment { texture: target.handle, load: 1, ..Default::default() };
        s.pass(&[(attachment, [0.0; 4])], None, None, (64, 64), 1, 1);
        s.render_pipeline(pipeline.handle, 0);
        s.raster(0, 0, 0, [0.0; 3], 0);
        s.viewports(&[[0.0, 0.0, 64.0, 64.0, 0.0, 1.0]]);
        s.scissors(&[[0, 0, 64, 64]]);
        s.args(stream::RenderStage::Fragment, (0, 0), &arguments);
        const TRIANGLE: u64 = 3;
        if indexed {
            let what = stream::Indirect::Indexed { primitive: TRIANGLE, wide: false, index: (w.handle, 0x400) };
            s.indirect(what, (w.handle, 0x100), 20, 4, Some((w.handle, 0x304)), 1 << 20);
        } else {
            s.indirect(stream::Indirect::Draw { primitive: TRIANGLE }, (w.handle, 0), 16, 4, Some((w.handle, 0x300)), 1 << 20);
        }
        s.end_pass();
        let serial = m.submit(&mut s).unwrap_or_else(|bad| panic!("the stream stopped at word {bad}"));
        assert!(m.wait(serial, Duration::from_secs(5)) >= serial, "the GPU did not finish");
        assert_eq!(m.errors(), 0, "a command buffer ended in an error");
        let mut pixels = vec![0u8; 64 * 64 * 4];
        m.texture_region(target.handle, false, (64, 64), pixels.as_mut_ptr(), 256);
        let wrong = pixels.chunks(4).filter(|p| p.iter().zip(want).any(|(&a, b)| a.abs_diff(b) > 1)).count();
        assert_eq!(wrong, 0, "indexed {indexed}: {wrong} of 4096 pixels are not {want:?}; the first is {:?}", &pixels[..4]);
        m.release(target.handle);
    }
    m.release(w.handle);
    m.release(pipeline.handle);
}

/// The title's GPU heaps are physical pages the runtime maps one 64 KiB
/// view of a section at a time into a placeholder (`xmem::map`). Whether
/// Metal takes one wrap over two such views side by side, and the GPU reads
/// both through it: if so, a run of mapped pages can be one GPU range.
#[test]
fn two_adjacent_mapped_views_are_one_wrap() {
    use windows_sys::Win32::Foundation::INVALID_HANDLE_VALUE;
    use windows_sys::Win32::System::Memory::{
        CreateFileMappingW, MEM_PRESERVE_PLACEHOLDER, MEM_REPLACE_PLACEHOLDER, MEM_RESERVE_PLACEHOLDER, MEMORY_MAPPED_VIEW_ADDRESS,
        MapViewOfFile3, PAGE_NOACCESS, SEC_COMMIT, UnmapViewOfFile2, VirtualAlloc2,
    };
    use windows_sys::Win32::System::Threading::GetCurrentProcess;
    let Some(m) = bridge("two_adjacent_mapped_views_are_one_wrap") else { return };
    const PAGE: usize = 64 << 10;
    // SAFETY: a section, a placeholder split in two, a view in each half;
    // all ours.
    let (section, base) = unsafe {
        let section = CreateFileMappingW(INVALID_HANDLE_VALUE, std::ptr::null(), PAGE_READWRITE | SEC_COMMIT, 0, (2 * PAGE) as u32, std::ptr::null());
        assert!(!section.is_null());
        let base = VirtualAlloc2(GetCurrentProcess(), std::ptr::null(), 2 * PAGE, MEM_RESERVE | MEM_RESERVE_PLACEHOLDER, PAGE_NOACCESS, std::ptr::null_mut(), 0);
        assert!(!base.is_null());
        VirtualFree(base, PAGE, MEM_RELEASE | MEM_PRESERVE_PLACEHOLDER);
        for k in 0..2 {
            let view = MapViewOfFile3(section, GetCurrentProcess(), base.cast::<u8>().add(k * PAGE).cast(), (k * PAGE) as u64, PAGE, MEM_REPLACE_PLACEHOLDER, PAGE_READWRITE, std::ptr::null_mut(), 0);
            assert_eq!(view.Value, base.cast::<u8>().add(k * PAGE).cast(), "view {k}");
        }
        (section, base.cast::<u8>())
    };
    // SAFETY: both views, mapped read-write.
    let words = unsafe { std::slice::from_raw_parts_mut(base.cast::<u32>(), 2 * PAGE / 4) };
    for (i, w) in words.iter_mut().enumerate() {
        *w = i as u32 ^ 0x5a5a_0000;
    }
    let one = m.wrap(base, 2 * PAGE);
    println!("one wrap over two mapped views: {}", if one.is_some() { "taken" } else { "refused" });
    if let Some(w) = one {
        // The GPU copies the last 4 KiB of each view into memory of ours.
        let out = Memory::new(PAGE);
        let o = m.wrap(out.at, out.len).expect("wrap the output");
        let mut s = Stream::default();
        s.copy((w.handle, (PAGE - 4096) as u64), (o.handle, 0), 4096);
        s.copy((w.handle, (2 * PAGE - 4096) as u64), (o.handle, 4096), 4096);
        let serial = m.submit(&mut s).expect("submit");
        assert!(m.wait(serial, Duration::from_secs(5)) >= serial);
        assert_eq!(m.errors(), 0, "a command buffer ended in an error");
        let got = out.words();
        let first = (PAGE - 4096) / 4;
        let second = (2 * PAGE - 4096) / 4;
        assert!((0..1024).all(|i| got[i] == words[first + i]), "the first view through the wrap");
        assert!((0..1024).all(|i| got[1024 + i] == words[second + i]), "the second view through the wrap");
        m.release(o.handle);
        m.release(w.handle);
    }
    // As the backend wraps them, a wrap per view; a range across both
    // takes a span over the two.
    for k in 0..2 {
        // SAFETY: inside our two views.
        memory::wrap(unsafe { base.add(k * PAGE) } as usize, PAGE);
    }
    let across = memory::translate(base as u64 + PAGE as u64 - 64, 128).expect("a span");
    assert!(across.left >= PAGE + 64, "the span holds both views: {} bytes left", across.left);
    memory::unwrap(base as usize, 2 * PAGE);
    // SAFETY: our views and placeholder, no longer used.
    unsafe {
        for k in 0..2 {
            UnmapViewOfFile2(GetCurrentProcess(), MEMORY_MAPPED_VIEW_ADDRESS { Value: base.add(k * PAGE).cast() }, MEM_PRESERVE_PLACEHOLDER);
        }
        VirtualFree(base.cast(), 0, MEM_RELEASE);
        windows_sys::Win32::Foundation::CloseHandle(section);
    }
    assert!(one.is_some(), "Metal refused one wrap over two adjacent mapped views");
}

/// As [`two_adjacent_mapped_views_are_one_wrap`], with the views mapping
/// the section's pages out of order (page 1, then page 0), as the title
/// maps physical pages: one wrap over both must read each view's own page.
#[test]
fn a_wrap_over_views_of_pages_out_of_order_reads_each_page() {
    use windows_sys::Win32::Foundation::INVALID_HANDLE_VALUE;
    use windows_sys::Win32::System::Memory::{
        CreateFileMappingW, MEM_PRESERVE_PLACEHOLDER, MEM_REPLACE_PLACEHOLDER, MEM_RESERVE_PLACEHOLDER, MEMORY_MAPPED_VIEW_ADDRESS,
        MapViewOfFile3, PAGE_NOACCESS, SEC_COMMIT, UnmapViewOfFile2, VirtualAlloc2,
    };
    use windows_sys::Win32::System::Threading::GetCurrentProcess;
    let Some(m) = bridge("a_wrap_over_views_of_pages_out_of_order_reads_each_page") else { return };
    const PAGE: usize = 64 << 10;
    // SAFETY: a section of two pages; a placeholder split in two; view k
    // shows section page 1 - k.
    let (section, base) = unsafe {
        let section = CreateFileMappingW(INVALID_HANDLE_VALUE, std::ptr::null(), PAGE_READWRITE | SEC_COMMIT, 0, (2 * PAGE) as u32, std::ptr::null());
        assert!(!section.is_null());
        let base = VirtualAlloc2(GetCurrentProcess(), std::ptr::null(), 2 * PAGE, MEM_RESERVE | MEM_RESERVE_PLACEHOLDER, PAGE_NOACCESS, std::ptr::null_mut(), 0);
        assert!(!base.is_null());
        VirtualFree(base, PAGE, MEM_RELEASE | MEM_PRESERVE_PLACEHOLDER);
        for k in 0..2 {
            let view = MapViewOfFile3(section, GetCurrentProcess(), base.cast::<u8>().add(k * PAGE).cast(), ((1 - k) * PAGE) as u64, PAGE, MEM_REPLACE_PLACEHOLDER, PAGE_READWRITE, std::ptr::null_mut(), 0);
            assert_eq!(view.Value, base.cast::<u8>().add(k * PAGE).cast(), "view {k}");
        }
        (section, base.cast::<u8>())
    };
    // SAFETY: both views, mapped read-write: view 0 holds 0xa..., view 1 0xb....
    let words = unsafe { std::slice::from_raw_parts_mut(base.cast::<u32>(), 2 * PAGE / 4) };
    for (i, w) in words.iter_mut().enumerate() {
        *w = if i < PAGE / 4 { 0xa000_0000 } else { 0xb000_0000 } | i as u32;
    }
    let w = m.wrap(base, 2 * PAGE).expect("one wrap over both views");
    let out = Memory::new(PAGE);
    let o = m.wrap(out.at, out.len).expect("wrap the output");
    let mut s = Stream::default();
    s.copy((w.handle, 0), (o.handle, 0), 4096);
    s.copy((w.handle, PAGE as u64), (o.handle, 4096), 4096);
    let serial = m.submit(&mut s).expect("submit");
    assert!(m.wait(serial, Duration::from_secs(5)) >= serial);
    assert_eq!(m.errors(), 0);
    let got = out.words();
    let (first, second) = (got[0], got[1024]);
    m.release(o.handle);
    m.release(w.handle);
    // SAFETY: our views and placeholder, no longer used.
    unsafe {
        for k in 0..2 {
            UnmapViewOfFile2(GetCurrentProcess(), MEMORY_MAPPED_VIEW_ADDRESS { Value: base.add(k * PAGE).cast() }, MEM_PRESERVE_PLACEHOLDER);
        }
        VirtualFree(base.cast(), 0, MEM_RELEASE);
        windows_sys::Win32::Foundation::CloseHandle(section);
    }
    println!("first view read {first:#x}, second view read {second:#x}");
    assert_eq!(first, 0xa000_0000, "the first view's page through the wrap");
    assert_eq!(second, 0xb000_0000 | (PAGE / 4) as u32, "the second view's page through the wrap");
}

/// Title memory is reserved in large blocks and committed in parts. Metal
/// refuses a no-copy wrap over a reservation only partly committed (Wine
/// maps the rest with no access), which is why `memory` wraps each commit
/// on its own. If this starts to pass a wrap, whole reservations could be
/// wrapped instead.
#[test]
fn a_partly_committed_reservation_cannot_be_wrapped() {
    let Some(m) = bridge("a_partly_committed_reservation_cannot_be_wrapped") else { return };
    const LEN: usize = 4 << 20;
    // SAFETY: a fresh reservation of our own; its first MiB committed.
    let base = unsafe { VirtualAlloc(std::ptr::null(), LEN, MEM_RESERVE, PAGE_READWRITE) }.cast::<u8>();
    assert!(!base.is_null());
    // SAFETY: inside our reservation.
    assert!(!unsafe { VirtualAlloc(base.cast(), 1 << 20, MEM_COMMIT, PAGE_READWRITE) }.is_null());
    let wrapped = m.wrap(base, LEN);
    if let Some(w) = wrapped {
        m.release(w.handle);
    }
    // The committed part alone can be wrapped.
    let part = m.wrap(base, 1 << 20).expect("the committed MiB");
    m.release(part.handle);
    // SAFETY: our reservation, no longer used.
    unsafe { VirtualFree(base.cast(), 0, MEM_RELEASE) };
    assert!(wrapped.is_none(), "Metal now wraps a partly committed reservation: whole reservations can be wrapped");
}

/// A title texture the title wrote itself is detiled into staging memory
/// and copied into its Metal texture; it is uploaded again only after its
/// memory changes, and at most once a frame.
#[test]
fn a_title_written_texture_is_uploaded_once_and_again_when_it_changes() {
    let Some(m) = bridge("a_title_written_texture_is_uploaded_once_and_again_when_it_changes") else { return };
    const RGBA8_UNORM: u32 = 28;
    let resource = crate::resource::test_texture(64, 64, RGBA8_UNORM, 1);
    let (memory, _) = crate::resource::texture_memory(resource).expect("title memory");
    // SAFETY: the texture's 64 x 64 x 4 bytes, linear.
    let texels = unsafe { std::slice::from_raw_parts_mut(memory.cast_mut(), 64 * 64 * 4) };
    for (i, b) in texels.iter_mut().enumerate() {
        *b = (i * 7 % 251) as u8;
    }
    let t = texture::texture(resource).expect("Metal texture");
    assert!(!t.target);
    let read_back = |t: &texture::MetalTexture, frame: u64| -> (bool, Vec<u8>) {
        let out = Memory::new(1 << 16);
        let w = m.wrap(out.at, out.len).unwrap();
        let mut s = Stream::default();
        let staging = t.refresh(frame, &mut s);
        s.download(t.handle, 0, 0, [0; 3], [64, 64, 1], w.handle, 0, 256, 256 * 64);
        let serial = m.submit(&mut s).expect("submit");
        assert!(m.wait(serial, Duration::from_secs(5)) >= serial);
        drop(staging);
        let bytes = out.bytes()[..64 * 64 * 4].to_vec();
        m.release(w.handle);
        (s.commands() > 1, bytes)
    };
    let (uploaded, bytes) = read_back(&t, 1);
    assert!(uploaded, "the first use uploads");
    assert_eq!(bytes, texels.to_vec(), "the Metal texture holds the title's texels");
    assert_eq!(m.errors(), 0);
    let (again, _) = read_back(&t, 1);
    assert!(!again, "once a frame");
    let (unchanged, _) = read_back(&t, 2);
    assert!(!unchanged, "not again while the memory is the same");
    texels[256] ^= 0xff;
    let (changed, bytes) = read_back(&t, 3);
    assert!(changed, "again once the memory changed");
    assert_eq!(bytes, texels.to_vec());
}

/// Wine implements `MEM_WRITE_WATCH` by mapping untouched pages Mach
/// `VM_PROT_READ` even though `VirtualQuery` reports `PAGE_READWRITE`.
/// Wrapping them without lifting Mach `VM_PROT_WRITE` faults on GPU stores;
/// `m.wrap` must open them so untouched write-watch pages accept GPU writes.
#[test]
fn wrap_opens_write_watch_pages_for_gpu_writes() {
    let Some(m) = bridge("wrap_opens_write_watch_pages_for_gpu_writes") else { return };
    const MEM_WRITE_WATCH: u32 = 0x0020_0000;
    const LEN: usize = 4 << 16;
    // SAFETY: fresh untouched write-watch allocation we own and release below.
    let base = unsafe { VirtualAlloc(std::ptr::null(), LEN, MEM_RESERVE | MEM_COMMIT | MEM_WRITE_WATCH, PAGE_READWRITE) }.cast::<u8>();
    assert!(!base.is_null());
    // Do NOT touch `base` from the CPU before wrapping!
    let w = m.wrap(base, LEN).expect("wrap write-watch allocation");
    let errors_before = m.errors();
    let mut s = Stream::default();
    s.fill(w.handle, 2 << 16, 1 << 16, 0x5a);
    let serial = m.submit(&mut s).expect("submit fill");
    assert!(m.wait(serial, Duration::from_secs(5)) >= serial, "the GPU did not finish");
    assert_eq!(m.errors(), errors_before, "GPU write to untouched write-watch page must not error");
    // SAFETY: GPU finished writing page 2.
    let written = unsafe { std::slice::from_raw_parts(base.add(2 << 16), 1 << 16) };
    assert!(written.iter().all(|&b| b == 0x5a), "expected 0x5a across filled page, got {:?}", &written[..8]);
    m.release(w.handle);
    // SAFETY: ours, no longer used.
    unsafe { VirtualFree(base.cast(), 0, MEM_RELEASE) };
}

/// GTA VI copies its scene depth (Depth32Float_Stencil8) into a Depth32Float
/// texture every frame. Metal copies neither between those formats nor one
/// plane texture to texture, so the list copies through a buffer, the depth
/// read out with `DepthFromDepthStencil` (`Stream::download_plane`): each
/// plane reads out, and the depth goes into a depth texture and back.
#[test]
fn a_depth_stencil_textures_planes_read_out_and_its_depth_copies_to_a_depth_texture() {
    let name = "a_depth_stencil_textures_planes_read_out_and_its_depth_copies_to_a_depth_texture";
    let Some(m) = bridge(name) else { return };
    use format::mtl::{DEPTH32_FLOAT, DEPTH32_FLOAT_STENCIL8};
    let (w, h) = (64u32, 32u32);
    let ds = m
        .texture(TextureArgs { kind: 2, format: DEPTH32_FLOAT_STENCIL8, width: 64, height: 32, usage: 1 | 4, storage: 2, ..Default::default() })
        .expect("depth-stencil texture");
    let d = m
        .texture(TextureArgs { kind: 2, format: DEPTH32_FLOAT, width: 64, height: 32, usage: 1 | 4, storage: 2, ..Default::default() })
        .expect("depth texture");
    let out = Memory::new(1 << 16);
    out.bytes().fill(0x55);
    let wrap = m.wrap(out.at, out.len).expect("wrap");
    let (row, image) = (u64::from(w) * 4, u64::from(w) * 4 * u64::from(h));
    let mut s = Stream::default();
    // The bridge's actions: load 1 clears, store 0 stores.
    let a = stream::Attachment { texture: ds.handle, level: 0, slice: 0, load: 1, store: 0 };
    s.pass(&[], Some((a, 0.25)), Some((a, 7)), (w, h), 1, 1);
    s.end_pass();
    s.barrier();
    s.download_plane(ds.handle, 0, 0, [0; 3], [w, h, 1], wrap.handle, 0, row, image, false);
    s.download_plane(ds.handle, 0, 0, [0; 3], [w, h, 1], wrap.handle, 0x8000, u64::from(w), u64::from(w * h), true);
    s.barrier();
    s.upload(wrap.handle, 0, row, image, d.handle, 0, 0, [0; 3], [w, h, 1]);
    s.barrier();
    s.download(d.handle, 0, 0, [0; 3], [w, h, 1], wrap.handle, 0x4000, row, image);
    let serial = m.submit(&mut s).expect("submit");
    assert!(m.wait(serial, Duration::from_secs(5)) >= serial, "the GPU did not finish");
    assert_eq!(m.errors(), 0);
    let words = out.words();
    let quarter = 0.25f32.to_bits();
    let n = (w * h) as usize;
    assert!(words[..n].iter().all(|&x| x == quarter), "depth plane: {:#x}", words[0]);
    assert!(out.bytes()[0x8000..0x8000 + n].iter().all(|&x| x == 7), "stencil plane: {}", out.bytes()[0x8000]);
    assert!(words[0x1000..0x1000 + n].iter().all(|&x| x == quarter), "depth texture: {:#x}", words[0x1000]);
    for handle in [wrap.handle, d.handle, ds.handle] {
        m.release(handle);
    }
}
/// The depth plane of a combined depth-stencil texture moves to and from a
/// buffer, as a copy between D32_FLOAT_S8X24 and D32_FLOAT bounces it
/// (`list::metal`, `copy_region_inner`): a cleared depth comes back out of a
/// depth texture it was copied into.
#[test]
fn a_depth_stencil_textures_depth_plane_copies_into_a_depth_texture_through_a_buffer() {
    let Some(m) = bridge("a_depth_stencil_textures_depth_plane_copies_into_a_depth_texture_through_a_buffer") else {
        return;
    };
    let (w, h) = (64u32, 32u32);
    let depth_texture = |format| {
        m.texture(TextureArgs {
            kind: texture::kind::TWO,
            format,
            width: u64::from(w),
            height: u64::from(h),
            usage: 1 | 4,
            storage: 2,
            ..Default::default()
        })
    };
    let ds = depth_texture(format::mtl::DEPTH32_FLOAT_STENCIL8).expect("Depth32Float_Stencil8");
    let d = depth_texture(format::mtl::DEPTH32_FLOAT).expect("Depth32Float");
    let memory = Memory::new(1 << 20);
    let wrapped = m.wrap(memory.at, memory.len).expect("wrap");
    let (row, image) = (u64::from(w) * 4, u64::from(w) * 4 * u64::from(h));
    const BACK: u64 = 0x8_0000;

    let errors_before = m.errors();
    let mut s = Stream::default();
    let clear = |texture| stream::Attachment { texture, load: 1, store: 0, ..Default::default() };
    s.pass(&[], Some((clear(ds.handle), 0.75)), Some((clear(ds.handle), 0x5a)), (w, h), 1, 1);
    s.end_pass();
    s.barrier();
    s.download(ds.handle, 0, 0, [0; 3], [w, h, 1], wrapped.handle, 0, row, image);
    s.barrier();
    s.upload(wrapped.handle, 0, row, image, d.handle, 0, 0, [0; 3], [w, h, 1]);
    s.barrier();
    s.download(d.handle, 0, 0, [0; 3], [w, h, 1], wrapped.handle, BACK, row, image);
    let serial = m.submit(&mut s).expect("submit");
    assert!(m.wait(serial, Duration::from_secs(5)) >= serial, "the GPU did not finish");
    assert_eq!(m.errors(), errors_before, "the depth-plane copies made GPU errors");

    let words = memory.words();
    let texels = (w * h) as usize;
    let want = 0.75f32.to_bits();
    assert!(words[..texels].iter().all(|&x| x == want), "the depth plane read out of the depth-stencil texture");
    let back = (BACK / 4) as usize;
    assert!(words[back..back + texels].iter().all(|&x| x == want), "the depth texture it was copied into");
    for handle in [ds.handle, d.handle, wrapped.handle] {
        m.release(handle);
    }
}

fn held_segment(waits: Vec<crate::hold::ValueWait>, done: u64, value: u64) -> std::sync::Arc<crate::list::metal::Segment> {
    let mut segment = crate::list::metal::Segment::default();
    segment.waits = waits;
    segment.after = vec![(done, crate::queue::Written::Value(value), 8)];
    std::sync::Arc::new(segment)
}

fn wait_for_word(at: u64, value: u64) {
    let start = Instant::now();
    // SAFETY: a word of the test's own memory, written by the completion thread.
    while unsafe { (at as *const u64).read_volatile() } != value {
        assert!(start.elapsed() < Duration::from_secs(5), "the held work's write never landed");
        std::thread::sleep(Duration::from_millis(1));
    }
}

#[test]
fn a_cpu_signal_runs_work_held_behind_its_fence_at_once() {
    use crate::object::{HRESULT, S_OK, This, slot};
    let Some(_m) = bridge("a_cpu_signal_runs_work_held_behind_its_fence_at_once") else { return };
    if !crate::metal::queue::held_poll() {
        println!("SKIPPED a_cpu_signal_runs_work_held_behind_its_fence_at_once: VICTORY_METAL_HELD_POLL is off");
        return;
    }
    let memory = Memory::new(1 << 16);
    let done = memory.at as u64;
    let mut fence = std::ptr::null();
    assert_eq!(crate::fence::create(std::ptr::null(), 0, 0, &crate::fence::FENCE_IIDS[0], &mut fence), S_OK);
    let queue = memory.at as usize + 0x100;
    queue::wait(queue as This, fence, 1);
    queue::hold(queue, held_segment(Vec::new(), done, 7));
    assert!(queue::holds(queue), "nothing held behind the fence wait");
    assert_eq!(slot::<extern "system" fn(This, u64) -> HRESULT>(fence, 0x50)(fence, 1), S_OK);
    assert!(!queue::holds(queue), "the CPU Signal left the work held");
    wait_for_word(done, 7);
    assert_eq!(slot::<extern "system" fn(This) -> u32>(fence, 0x10)(fence), 0);
}

#[test]
fn work_held_behind_a_title_store_runs_soon_with_no_call() {
    let Some(_m) = bridge("work_held_behind_a_title_store_runs_soon_with_no_call") else { return };
    if !crate::metal::queue::held_poll() {
        println!("SKIPPED work_held_behind_a_title_store_runs_soon_with_no_call: VICTORY_METAL_HELD_POLL is off");
        return;
    }
    let memory = Memory::new(1 << 16);
    let flag = memory.at as u64;
    let done = flag + 64;
    let queue = memory.at as usize + 0x200;
    for round in 1..=3u64 {
        // D3D12_COMPARISON_FUNC_GREATER_EQUAL.
        let wait = crate::hold::ValueWait { address: flag, bytes: 8, comparison: 7, reference: round, mask: u64::MAX };
        queue::hold(queue, held_segment(vec![wait], done, round));
        assert!(queue::holds(queue), "round {round}: nothing held behind the memory wait");
        // SAFETY: a word of the test's own memory, as a title's CPU store.
        unsafe { (flag as *mut u64).write_volatile(round) };
        let start = Instant::now();
        while queue::holds(queue) {
            assert!(start.elapsed() < Duration::from_millis(20), "round {round}: held {:?} after the store", start.elapsed());
            std::thread::sleep(Duration::from_micros(200));
        }
        wait_for_word(done, round);
    }
}

// The upscales of the FidelityFX stand-in (`VICTORY_FIDELITYFX_METALFX`).
#[test]
fn spatial_upscale_interpolates_the_active_input_region() {
    let Some(m) = bridge("spatial_upscale_interpolates_the_active_input_region") else { return };
    // The third source pixel is padding. It must never reach the output.
    let texture = |width, usage| m.texture(TextureArgs {
        kind: texture::kind::TWO, format: format::mtl::RGBA8_UNORM, width, height: 1, usage, storage: 0,
        ..Default::default()
    }).expect("RGBA8 texture");
    let src = texture(3, 1);
    let dst = texture(4, 2);
    let mut pixels = [0, 0, 0, 255, 255, 0, 0, 255, 0, 255, 0, 255];
    m.texture_region(src.handle, true, (3, 1), pixels.as_mut_ptr(), 12);
    let mut commands = Stream::default();
    commands.spatial_upscale(src.handle, dst.handle, [2, 1], [4, 1]);
    let serial = m.submit(&mut commands).expect("submit spatial upscale");
    assert!(m.wait(serial, Duration::from_secs(5)) >= serial);
    let mut output = [0u8; 16];
    m.texture_region(dst.handle, false, (4, 1), output.as_mut_ptr(), 16);
    for (p, red) in output.chunks_exact(4).zip([0u8, 64, 191, 255]) {
        assert!(p[0].abs_diff(red) <= 1 && p[1..] == [0, 0, 255], "{p:?}");
    }
}

#[test]
fn spatial_upscale_packs_rgb9e5_destinations_backed_by_r32_uint() {
    let Some(m) = bridge("spatial_upscale_packs_rgb9e5_destinations_backed_by_r32_uint") else { return };
    let src = m.texture(TextureArgs {
        kind: texture::kind::TWO, format: format::mtl::RGBA16_FLOAT, width: 2, height: 1, usage: 1, storage: 0,
        ..Default::default()
    }).expect("RGBA16F texture");
    let dst = m.texture(TextureArgs {
        kind: texture::kind::TWO, format: format::mtl::R32_UINT, width: 4, height: 1, usage: 2 | 16, storage: 0,
        ..Default::default()
    }).expect("R32_UINT texture");
    // Half-precision (0.0, 0.0, 0.0, 1.0) and (2.0, 1.0, 0.5, 1.0).
    let mut pixels: [u16; 8] = [0x0000, 0x0000, 0x0000, 0x3c00, 0x4000, 0x3c00, 0x3800, 0x3c00];
    m.texture_region(src.handle, true, (2, 1), pixels.as_mut_ptr().cast(), 16);
    let mut commands = Stream::default();
    commands.spatial_upscale(src.handle, dst.handle, [2, 1], [4, 1]);
    let serial = m.submit(&mut commands).expect("submit rgb9e5 spatial upscale");
    assert!(m.wait(serial, Duration::from_secs(5)) >= serial);
    let mut packed = [0u32; 4];
    m.texture_region(dst.handle, false, (4, 1), packed.as_mut_ptr().cast(), 16);
    let unpack = |w: u32| -> [f32; 3] {
        let scale = f32::exp2(((w >> 27) as i32 - 24) as f32);
        [(w & 0x1ff) as f32 * scale, ((w >> 9) & 0x1ff) as f32 * scale, ((w >> 18) & 0x1ff) as f32 * scale]
    };
    let expected = [[0.0, 0.0, 0.0], [0.5, 0.25, 0.125], [1.5, 0.75, 0.375], [2.0, 1.0, 0.5]];
    for (w, want) in packed.into_iter().zip(expected) {
        let got = unpack(w);
        for c in 0..3 {
            assert!((got[c] - want[c]).abs() < 0.02, "got {got:?} want {want:?} raw={w:#x}");
        }
    }
}

#[test]
fn temporal_upscale_runs_metalfx_and_packs_rgb9e5() {
    let Some(m) = bridge("temporal_upscale_runs_metalfx_and_packs_rgb9e5") else { return };
    let (in_w, in_h) = (64u32, 64u32);
    let (out_w, out_h) = (128u32, 128u32);
    let color = m.texture(TextureArgs {
        kind: texture::kind::TWO, format: format::mtl::RGBA16_FLOAT, width: u64::from(in_w), height: u64::from(in_h), usage: 1, storage: 0,
        ..Default::default()
    }).expect("RGBA16F color");
    let depth = m.texture(TextureArgs {
        kind: texture::kind::TWO, format: format::mtl::R32_FLOAT, width: u64::from(in_w), height: u64::from(in_h), usage: 1, storage: 0,
        ..Default::default()
    }).expect("R32F depth");
    let motion = m.texture(TextureArgs {
        kind: texture::kind::TWO, format: format::mtl::RG16_FLOAT, width: u64::from(in_w), height: u64::from(in_h), usage: 1, storage: 0,
        ..Default::default()
    }).expect("RG16F motion");
    let dst = m.texture(TextureArgs {
        kind: texture::kind::TWO, format: format::mtl::R32_UINT, width: u64::from(out_w), height: u64::from(out_h), usage: 1 | 2 | 16, storage: 0,
        ..Default::default()
    }).expect("R32_UINT rgb9e5 dst");

    // Constant HDR color (1.0, 0.5, 0.25, 1.0), constant depth 0.5, zero motion.
    let mut color_px = vec![0u16; (in_w * in_h * 4) as usize];
    for px in color_px.chunks_exact_mut(4) {
        px.copy_from_slice(&[0x3c00, 0x3800, 0x3400, 0x3c00]);
    }
    let mut depth_px = vec![0.5f32; (in_w * in_h) as usize];
    let mut motion_px = vec![0u16; (in_w * in_h * 2) as usize];
    m.texture_region(color.handle, true, (in_w, in_h), color_px.as_mut_ptr().cast(), (in_w * 8) as usize);
    m.texture_region(depth.handle, true, (in_w, in_h), depth_px.as_mut_ptr().cast(), (in_w * 4) as usize);
    m.texture_region(motion.handle, true, (in_w, in_h), motion_px.as_mut_ptr().cast(), (in_w * 4) as usize);

    let errors_before = m.errors();
    let mut commands = Stream::default();
    for (frame, jitter) in [(0usize, [0.0f32, 0.0]), (1, [0.25, -0.1667])] {
        let flags = (0x01u64 | 0x08 | 0x20) | (u64::from(frame == 0) << 16);
        commands.temporal_upscale(
            color.handle,
            depth.handle,
            motion.handle,
            0,
            0,
            dst.handle,
            [in_w, in_h],
            [out_w, out_h],
            [in_w, in_h],
            jitter,
            [1.0, 1.0],
            1.0,
            0.0,
            [0.1, 1000.0, 60.0, 1.0 / 30.0],
            flags,
        );
    }
    let serial = m.submit(&mut commands).expect("submit temporal upscale");
    assert!(m.wait(serial, Duration::from_secs(5)) >= serial, "temporal upscale timed out");
    assert_eq!(m.errors(), errors_before, "MetalFX temporal upscale produced GPU errors");

    let mut packed = vec![0u32; (out_w * out_h) as usize];
    m.texture_region(dst.handle, false, (out_w, out_h), packed.as_mut_ptr().cast(), (out_w * 4) as usize);
    let unpack = |w: u32| -> [f32; 3] {
        let scale = f32::exp2(((w >> 27) as i32 - 24) as f32);
        [(w & 0x1ff) as f32 * scale, ((w >> 9) & 0x1ff) as f32 * scale, ((w >> 18) & 0x1ff) as f32 * scale]
    };
    let center = unpack(packed[(64 * out_w + 64) as usize]);
    let want = [1.0f32, 0.5, 0.25];
    for c in 0..3 {
        assert!((center[c] - want[c]).abs() < 0.08, "center={center:?} want={want:?}");
    }
    for h in [color.handle, depth.handle, motion.handle, dst.handle] {
        m.release(h);
    }
}

#[test]
fn temporal_upscale_unit_exposure_survives_inf_texel() {
    let Some(m) = bridge("temporal_upscale_unit_exposure_survives_inf_texel") else { return };
    let (in_w, in_h) = (64u32, 64u32);
    let (out_w, out_h) = (128u32, 128u32);
    let color = m.texture(TextureArgs {
        kind: texture::kind::TWO, format: format::mtl::RGBA16_FLOAT, width: u64::from(in_w), height: u64::from(in_h), usage: 1, storage: 0,
        ..Default::default()
    }).expect("RGBA16F color");
    let depth = m.texture(TextureArgs {
        kind: texture::kind::TWO, format: format::mtl::R32_FLOAT, width: u64::from(in_w), height: u64::from(in_h), usage: 1, storage: 0,
        ..Default::default()
    }).expect("R32F depth");
    let motion = m.texture(TextureArgs {
        kind: texture::kind::TWO, format: format::mtl::RG16_FLOAT, width: u64::from(in_w), height: u64::from(in_h), usage: 1, storage: 0,
        ..Default::default()
    }).expect("RG16F motion");
    let dst = m.texture(TextureArgs {
        kind: texture::kind::TWO, format: format::mtl::R32_UINT, width: u64::from(out_w), height: u64::from(out_h), usage: 1 | 2 | 16, storage: 0,
        ..Default::default()
    }).expect("R32_UINT rgb9e5 dst");

    // Constant HDR gray (0.5) with one +Inf texel at (5, 5): with autoExposureEnabled=YES
    // MetalFX writes all zeros, whereas unit R16Float exposure (1.0) preserves the frame.
    let mut color_px = vec![0u16; (in_w * in_h * 4) as usize];
    for px in color_px.chunks_exact_mut(4) {
        px.copy_from_slice(&[0x3800, 0x3800, 0x3800, 0x3c00]);
    }
    let inf_i = ((5 * in_w + 5) * 4) as usize;
    color_px[inf_i..inf_i + 3].copy_from_slice(&[0x7c00, 0x7c00, 0x7c00]);
    let mut depth_px = vec![0.5f32; (in_w * in_h) as usize];
    let mut motion_px = vec![0u16; (in_w * in_h * 2) as usize];
    m.texture_region(color.handle, true, (in_w, in_h), color_px.as_mut_ptr().cast(), (in_w * 8) as usize);
    m.texture_region(depth.handle, true, (in_w, in_h), depth_px.as_mut_ptr().cast(), (in_w * 4) as usize);
    m.texture_region(motion.handle, true, (in_w, in_h), motion_px.as_mut_ptr().cast(), (in_w * 4) as usize);

    let errors_before = m.errors();
    let mut commands = Stream::default();
    let flags = 0x01u64 | 0x08 | 0x20 | (1u64 << 16);
    commands.temporal_upscale(
        color.handle,
        depth.handle,
        motion.handle,
        0,
        0,
        dst.handle,
        [in_w, in_h],
        [out_w, out_h],
        [in_w, in_h],
        [0.0, 0.0],
        [1.0, 1.0],
        1.0,
        0.0,
        [0.1, 1000.0, 60.0, 1.0 / 30.0],
        flags,
    );
    let serial = m.submit(&mut commands).expect("submit +Inf temporal upscale");
    assert!(m.wait(serial, Duration::from_secs(5)) >= serial, "+Inf temporal upscale timed out");
    assert_eq!(m.errors(), errors_before, "MetalFX temporal upscale (+Inf) produced GPU errors");

    let mut packed = vec![0u32; (out_w * out_h) as usize];
    m.texture_region(dst.handle, false, (out_w, out_h), packed.as_mut_ptr().cast(), (out_w * 4) as usize);
    let unpack = |w: u32| -> [f32; 3] {
        let scale = f32::exp2(((w >> 27) as i32 - 24) as f32);
        [(w & 0x1ff) as f32 * scale, ((w >> 9) & 0x1ff) as f32 * scale, ((w >> 18) & 0x1ff) as f32 * scale]
    };
    let center = unpack(packed[(64 * out_w + 64) as usize]);
    for c in 0..3 {
        assert!(
            (center[c] - 0.5).abs() < 0.1,
            "+Inf texel blacked out MetalFX temporal output: center={center:?}"
        );
    }
    for h in [color.handle, depth.handle, motion.handle, dst.handle] {
        m.release(h);
    }
}

#[test]
fn temporal_upscale_after_render_pass_with_depth32_stencil8() {
    let Some(m) = bridge("temporal_upscale_after_render_pass_with_depth32_stencil8") else { return };
    let (in_w, in_h) = (64u32, 64u32);
    let (out_w, out_h) = (128u32, 128u32);
    let color = m.texture(TextureArgs {
        kind: texture::kind::TWO, format: format::mtl::RGBA16_FLOAT, width: u64::from(in_w), height: u64::from(in_h),
        usage: 1 | 4, storage: 2, ..Default::default()
    }).expect("private RGBA16F color");
    let depth = m.texture(TextureArgs {
        kind: texture::kind::TWO, format: format::mtl::DEPTH32_FLOAT_STENCIL8, width: u64::from(in_w), height: u64::from(in_h),
        usage: 1 | 4, storage: 2, ..Default::default()
    }).expect("private Depth32Float_Stencil8 depth");
    let motion = m.texture(TextureArgs {
        kind: texture::kind::TWO, format: format::mtl::RG16_FLOAT, width: u64::from(in_w), height: u64::from(in_h),
        usage: 1 | 4, storage: 2, ..Default::default()
    }).expect("private RG16F motion");
    let dst = m.texture(TextureArgs {
        kind: texture::kind::TWO, format: format::mtl::R32_UINT, width: u64::from(out_w), height: u64::from(out_h),
        usage: 1 | 2 | 16, storage: 0, ..Default::default()
    }).expect("R32_UINT rgb9e5 dst");

    let errors_before = m.errors();
    let mut commands = Stream::default();
    // Clear colour, motion and depth/stencil in a render pass right before
    // `K_TEMPORAL_UPSCALE` commits what was encoded and takes a command buffer of its own.
    let clear = |tex| stream::Attachment { texture: tex, level: 0, slice: 0, load: 1, store: 0 };
    commands.pass(
        &[
            (clear(color.handle), [1.0, 0.5, 0.25, 1.0]),
            (clear(motion.handle), [0.0, 0.0, 0.0, 0.0]),
        ],
        Some((clear(depth.handle), 0.5)),
        Some((clear(depth.handle), 0)),
        (in_w, in_h),
        1,
        1,
    );
    commands.end_pass();
    // First temporal pass (mode 0, flags HDR | depthReversed | autoExposure | reset),
    // then a second temporal pass (reset=0), then a spatial pass (mode 1).
    for (i, mode) in [(0usize, 0u64), (1, 0), (2, 1)] {
        let flags = (0x01u64 | 0x08 | 0x20) | (u64::from(i == 0) << 16) | (mode << 18);
        commands.temporal_upscale(
            color.handle,
            depth.handle,
            motion.handle,
            0,
            0,
            dst.handle,
            [in_w, in_h],
            [out_w, out_h],
            [in_w, in_h],
            if i == 1 { [0.25, -0.1667] } else { [0.0, 0.0] },
            [1.0, 1.0],
            1.0,
            0.0,
            [0.1, 1000.0, 60.0, 1.0 / 30.0],
            flags,
        );
    }
    let serial = m.submit(&mut commands).expect("submit render + temporal/spatial upscale");
    assert!(m.wait(serial, Duration::from_secs(5)) >= serial, "render + temporal upscale timed out");
    assert_eq!(m.errors(), errors_before, "render + temporal/spatial upscale produced GPU errors");

    let mut packed = vec![0u32; (out_w * out_h) as usize];
    m.texture_region(dst.handle, false, (out_w, out_h), packed.as_mut_ptr().cast(), (out_w * 4) as usize);
    let unpack = |w: u32| -> [f32; 3] {
        let scale = f32::exp2(((w >> 27) as i32 - 24) as f32);
        [(w & 0x1ff) as f32 * scale, ((w >> 9) & 0x1ff) as f32 * scale, ((w >> 18) & 0x1ff) as f32 * scale]
    };
    let center = unpack(packed[(64 * out_w + 64) as usize]);
    let want = [1.0f32, 0.5, 0.25];
    for c in 0..3 {
        assert!((center[c] - want[c]).abs() < 0.08, "center={center:?} want={want:?}");
    }
    for h in [color.handle, depth.handle, motion.handle, dst.handle] {
        m.release(h);
    }
}


/// The bridge's entry 20 (`VICTORY_METAL_GOVERNOR`, `governor`): the
/// device's memory and, when asked, its heap pools. Other tests make and
/// release their own resources meanwhile, so only what holds whatever they
/// do is asserted.
#[test]
fn the_devices_memory_is_told_with_its_heap_pools() {
    let Some(m) = bridge("the_devices_memory_is_told_with_its_heap_pools") else { return };
    // A private texture of 16 MiB, which goes to the texture heaps and stays there while held.
    let held = m
        .texture(TextureArgs {
            kind: texture::kind::TWO,
            format: format::mtl::RGBA8_UNORM,
            width: 2048,
            height: 2048,
            usage: 1,
            storage: 2,
            ..Default::default()
        })
        .expect("a private RGBA8 texture");
    let plain = m.memory(0, false);
    assert!(plain.working_set >= 1 << 30, "the working set: {plain:?}");
    assert!(plain.allocated >= 16 << 20, "allocated: {plain:?}");
    assert_eq!([plain.tex, plain.tex_used, plain.rt, plain.rt_used, plain.buf, plain.buf_used], [0; 6], "no detail was asked for");
    let detail = m.memory(0, true);
    assert_eq!(detail.working_set, plain.working_set);
    assert!(detail.tex_used >= 16 << 20 && detail.tex >= detail.tex_used, "the held texture's heap: {detail:?}");
    assert!(detail.rt >= detail.rt_used && detail.buf >= detail.buf_used, "{detail:?}");
    // A target under the use has the empty heaps given back, and nothing that is in use: the texture is still there.
    let pressed = m.memory(1, true);
    assert!(pressed.pruned >= detail.pruned, "{pressed:?}");
    assert!(pressed.tex_used >= 16 << 20, "{pressed:?}");
    // The governor's own figures from the same call.
    let f = governor::Figures { budget: detail.working_set, system: detail.working_set, used: detail.allocated };
    assert!(f.target() < f.budget && f.target() >= f.budget - f.budget / 16 - (256 << 20));
    m.memory(0, false);
    m.release(held.handle);
}

/// The bridge's entry 21 (`VICTORY_METAL_ALIAS_SHARE`, `poolheap`): a
/// placement heap, the size and alignment a texture takes in one, and
/// textures placed in it. Two at one offset share memory (the copy into the
/// second runs with the first still alive, and what the first holds after
/// is not asked); one placed apart keeps what it held.
#[test]
fn textures_placed_in_a_heap_overlap_where_asked_and_nowhere_else() {
    let Some(m) = bridge("textures_placed_in_a_heap_overlap_where_asked_and_nowhere_else") else { return };
    const N: u32 = 256;
    // A render target as the title's are made: read, views, render target, shader write.
    let target = TextureArgs {
        kind: texture::kind::TWO,
        format: format::mtl::RGBA8_UNORM,
        width: u64::from(N),
        height: u64::from(N),
        usage: 1 | 2 | 4 | 0x10,
        storage: 2,
        ..Default::default()
    };
    let (size, align) = m.heap_texture_size(&target).expect("a size for a render target");
    assert!(size >= u64::from(N * N * 4) && align.is_power_of_two(), "size {size}, alignment {align}");
    // Kinds the pool has: depth, multisampled, 16-bit float with mips, a 3D texture.
    for other in [
        TextureArgs { format: format::mtl::DEPTH32_FLOAT, usage: 1 | 4, ..target },
        TextureArgs { kind: texture::kind::TWO_MULTISAMPLE, samples: 4, usage: 1 | 4, ..target },
        TextureArgs { format: format::mtl::RGBA16_FLOAT, levels: 9, ..target },
        TextureArgs { kind: texture::kind::THREE, depth: 32, usage: 1 | 2 | 0x10, ..target },
    ] {
        let (s, a) = m.heap_texture_size(&other).unwrap_or_else(|| panic!("a size for {other:?}"));
        assert!(s > 0 && a.is_power_of_two(), "{other:?}: size {s}, alignment {a}");
    }
    let apart = size.next_multiple_of(align);
    let (heap, heap_size) = m.placement_heap(apart + size).expect("a placement heap");
    assert!(heap_size >= apart + size);
    let a = m.placed_texture(heap, 0, &target).expect("a texture at 0");
    let b = m.placed_texture(heap, 0, &target).expect("a second texture at 0, over the first");
    let c = m.placed_texture(heap, apart, &target).expect("a texture behind them");
    assert!(a.resource_id != b.resource_id && b.resource_id != c.resource_id);
    // Refused: off its alignment, and past the heap's end.
    assert!(m.placed_texture(heap, 1, &target).is_none(), "placed off its alignment");
    assert!(m.placed_texture(heap, heap_size.next_multiple_of(align), &target).is_none(), "placed past the end");
    let shared = |fill: u8| {
        let t = m.texture(TextureArgs { usage: 1, storage: 0, ..target }).expect("a shared RGBA8 texture");
        let mut pixels = vec![fill; (N * N * 4) as usize];
        m.texture_region(t.handle, true, (N, N), pixels.as_mut_ptr(), (N * 4) as usize);
        t
    };
    let (ones, twos, out) = (shared(0x11), shared(0x22), shared(0));
    let run = |from: Handle, to: Handle| {
        let mut s = Stream::default();
        s.copy_texture((from, 0, 0), [0; 3], [N, N, 1], (to, 0, 0), [0; 3]);
        let serial = m.submit(&mut s).expect("submit a copy");
        assert!(m.wait(serial, Duration::from_secs(5)) >= serial);
    };
    let read = |from: Handle| {
        run(from, out.handle);
        let mut pixels = vec![0u8; (N * N * 4) as usize];
        m.texture_region(out.handle, false, (N, N), pixels.as_mut_ptr(), (N * 4) as usize);
        pixels
    };
    run(ones.handle, a.handle);
    run(ones.handle, c.handle);
    assert!(read(a.handle).iter().all(|&p| p == 0x11), "the first holds what was copied into it");
    // Written over through the second: the second holds it, the one apart is as it was, and reading the first again
    // is no error (what it holds is undefined).
    run(twos.handle, b.handle);
    assert!(read(b.handle).iter().all(|&p| p == 0x22), "the second holds what was copied into it");
    assert!(read(c.handle).iter().all(|&p| p == 0x11), "the one placed apart was written through another");
    let first = read(a.handle);
    println!(
        "the first of two textures at one offset, after the second was written: {} of {} bytes are the second's",
        first.iter().filter(|&&p| p == 0x22).count(),
        first.len()
    );
    for h in [a.handle, b.handle, c.handle, ones.handle, twos.handle, out.handle, heap] {
        m.release(h);
    }
}

/// A buffer made without residency (`VICTORY_METAL_ALIAS_LAZY`'s sections
/// of the alias pool): zeroed and writable by the CPU at once, and once
/// made resident (through `memory::resident_now`, which asks the bridge
/// once for a section) the GPU's work lands in it as in any buffer.
#[test]
fn a_buffer_made_without_residency_takes_the_gpus_work_once_resident() {
    let Some(m) = bridge("a_buffer_made_without_residency_takes_the_gpus_work_once_resident") else { return };
    const LEN: usize = 1 << 20;
    let b = m.new_buffer_deferred(LEN).expect("a buffer");
    assert!(b.cpu != 0 && b.cpu.is_multiple_of(1 << 14), "its CPU address: {:#x}", b.cpu);
    // SAFETY: the buffer's own bytes; the GPU has no work on it.
    let bytes = unsafe { std::slice::from_raw_parts_mut(b.cpu as *mut u8, LEN) };
    assert!(bytes.iter().all(|&x| x == 0), "made zeroed");
    bytes[0x100..0x200].fill(0x5a);
    memory::section_lazy(b.handle, LEN);
    let before = memory::lazy_sections();
    memory::resident_now(b.handle, 0);
    memory::resident_now(b.handle, 0);
    let after = memory::lazy_sections();
    assert_eq!((after[2] - before[2], after[3] - before[3]), (1, LEN as u64), "counted resident once");
    let mut s = Stream::default();
    s.copy((b.handle, 0x100), (b.handle, 0x8_0000), 0x100);
    s.barrier();
    s.fill(b.handle, 0x4_0000, 0x1000, 0xcd);
    let serial = m.submit(&mut s).expect("submit");
    assert!(m.wait(serial, Duration::from_secs(5)) >= serial, "the GPU did not finish");
    assert!(bytes[0x8_0000..0x8_0100].iter().all(|&x| x == 0x5a), "the CPU's bytes copied by the GPU");
    assert!(bytes[0x4_0000..0x4_1000].iter().all(|&x| x == 0xcd));
    assert_eq!(m.errors(), 0);
    memory::section_gone(b.handle);
    assert_eq!(memory::lazy_sections()[0], before[0] - 1);
    m.release(b.handle);
}

/// `VICTORY_METAL_RT` (the roadmap's Stage 1): two bottom levels and a top level are built
/// through the bridge from buffers this test fills, as `rt::record_jobs` builds the title's
/// (title memory through `memory::translate`, the instances' bottom levels rewritten to
/// resource IDs), and traced with the view kernel; the rays that hit and the sum of the hit
/// instances' IDs are those of a ray-triangle loop on the CPU over the same triangles. In
/// it: float positions at a stride of 20 from an address off the stride, 16-bit and 32-bit
/// indices and none, signed 16-bit positions, a geometry transform, a geometry with no
/// triangle, an instance of an address nothing was built at, of none, and one the title
/// masks out (none of them may be hit), an instance of a copy's destination, and instances
/// over one another (the nearest counts). Then everything is built again where it stands.
#[test]
fn metal_structures_built_from_descriptions_trace_as_a_cpu_loop_does() {
    use crate::rt::{C_IN_PLACE, C_NULL, C_UNBUILT, Described, Geometry, Job};
    let name = "metal_structures_built_from_descriptions_trace_as_a_cpu_loop_does";
    let Some(m) = bridge(name) else { return };
    assert!(rt::positions_for_test(64), "the positions' pool");
    let memory = Memory::new(1 << 20);
    memory::wrap(memory.at as usize, memory.len);
    let base = memory.at as u64;
    let put = |at: usize, bytes: &[u8]| memory.bytes()[at..at + bytes.len()].copy_from_slice(bytes);
    // Geometry 0 of the first bottom level: a bumpy 8x8 grid over the unit square, float
    // positions 20 bytes apart from an address that is not a multiple of 20, 16-bit indices.
    const GRID: usize = 8;
    let (grid_vb, grid_ib) = (0x1008usize, 0x8000usize);
    let mut grid = Vec::new();
    for j in 0..=GRID {
        for i in 0..=GRID {
            let (x, y) = (i as f32 / GRID as f32, j as f32 / GRID as f32);
            let p = [x, y, 0.1 * (3.0 * x).sin() * (2.0 * y).cos()];
            let at = grid_vb + 20 * grid.len();
            for (k, c) in p.iter().enumerate() {
                put(at + 4 * k, &c.to_le_bytes());
            }
            grid.push(p.map(f64::from));
        }
    }
    let mut grid_indices = Vec::new();
    for j in 0..GRID {
        for i in 0..GRID {
            let a = (j * (GRID + 1) + i) as u16;
            let row = (GRID + 1) as u16;
            grid_indices.extend([a, a + 1, a + row, a + 1, a + row + 1, a + row]);
        }
    }
    for (k, i) in grid_indices.iter().enumerate() {
        put(grid_ib + 2 * k, &i.to_le_bytes());
    }
    // Geometry 2: a square of signed 16-bit positions (four components, eight bytes), 32-bit
    // indices, moved by a transform: its side 0.4, its centre (0.5, 0.5), its height 0.8.
    let (quad_vb, quad_ib) = (0xA000usize, 0xB000usize);
    let half = 16384i16;
    let quad_shorts: [[i16; 4]; 4] = [[-32767, -32767, half, 0], [32767, -32767, half, 0], [32767, 32767, half, 0], [-32767, 32767, half, 0]];
    for (v, s) in quad_shorts.iter().enumerate() {
        for (k, c) in s.iter().enumerate() {
            put(quad_vb + 8 * v + 2 * k, &c.to_le_bytes());
        }
    }
    let quad_indices = [0u32, 1, 2, 0, 2, 3];
    for (k, i) in quad_indices.iter().enumerate() {
        put(quad_ib + 4 * k, &i.to_le_bytes());
    }
    let quad_transform: [f32; 12] = [0.2, 0.0, 0.0, 0.5, 0.0, 0.2, 0.0, 0.5, 0.0, 0.0, 1.0, 0.3];
    let quad: Vec<[f64; 3]> = quad_shorts.iter().map(|s| [0, 1, 2].map(|k| f64::from(f32::from(s[k]) / 32767.0))).collect();
    // The second bottom level: one triangle, float positions, no indices.
    let tri_vb = 0xC000usize;
    let tri: [[f32; 3]; 3] = [[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0]];
    for (v, p) in tri.iter().enumerate() {
        for (k, c) in p.iter().enumerate() {
            put(tri_vb + 12 * v + 4 * k, &c.to_le_bytes());
        }
    }
    let described = |index_format: u32, vertex_format: u32, indices: u32, vertices: u32, ib: usize, vb: usize, stride: u64| Described {
        flags: 1,
        index_format,
        vertex_format,
        transform: 0,
        indices,
        vertices,
        ib: if ib == 0 { 0 } else { base + ib as u64 },
        vb: if vb == 0 { 0 } else { base + vb as u64 },
        stride,
        swap: false,
    };
    let geometry = |d: Described, transform: Option<[f32; 12]>| {
        let size = match d.index_format {
            57 => 2,
            42 => 4,
            _ => 0,
        };
        Geometry {
            described: d,
            vertex_len: if d.vertices == 0 { 0 } else { u64::from(d.vertices - 1) * d.stride + crate::rt::vertex_bytes(d.vertex_format) },
            index_len: u64::from(d.indices) * size,
            transform: transform.map(|t| (1, t.map(f32::to_bits))),
        }
    };
    // The structures' names: addresses in the test's memory, as the title's are in its own.
    let (first, second, copy, top, nothing) = (base + 0xF_0000, base + 0xF_1000, base + 0xF_2000, base + 0xF_3000, base + 0xF_4000);
    let bottoms = || {
        vec![
            Job {
                dest: first,
                top: false,
                flags: 0,
                count: 3,
                geometries: vec![
                    geometry(described(57, 6, grid_indices.len() as u32, grid.len() as u32, grid_ib, grid_vb, 20), None),
                    geometry(described(57, 6, 0, 0, 0, 0, 12), None),
                    geometry(described(42, 13, 6, 4, quad_ib, quad_vb, 8), Some(quad_transform)),
                ],
                instances: Vec::new(),
            },
            Job { dest: second, top: false, flags: 8, count: 1, geometries: vec![geometry(described(0, 6, 0, 3, 0, tri_vb, 12), None)], instances: Vec::new() },
        ]
    };
    // (transform, ID, mask, the bottom level's name)
    let placed: [([f32; 12], u32, u32, u64); 7] = [
        ([1.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0], 0x101, 0xFF, first),
        ([0.5, 0.0, 0.0, 1.5, 0.0, 0.5, 0.0, 0.2, 0.0, 0.0, 0.5, 2.0], 0x202, 0xFF, first),
        ([3.0, 0.0, 0.0, -1.0, 0.0, 3.0, 0.0, -1.0, 0.0, 0.0, 1.0, 50.0], 0x999, 0xFF, nothing),
        ([0.0, -1.0, 0.0, 0.9, 1.0, 0.0, 0.0, 1.2, 0.0, 0.0, 1.0, 1.0], 0x303, 0xFF, copy),
        ([3.0, 0.0, 0.0, -1.0, 0.0, 3.0, 0.0, -1.0, 0.0, 0.0, 1.0, 60.0], 0x404, 0, first),
        ([3.0, 0.0, 0.0, -1.0, 0.0, 3.0, 0.0, -1.0, 0.0, 0.0, 1.0, 70.0], 0x606, 0xFF, 0),
        ([1.0, 0.0, 0.0, 0.2, 0.0, 1.0, 0.0, 0.2, 0.0, 0.0, 1.0, -1.0], 0x505, 0xFF, second),
    ];
    let tops = || {
        let instances = placed
            .iter()
            .enumerate()
            .map(|(i, (t, id, mask, bottom))| {
                let mut d = [0u32; 16];
                for (k, f) in t.iter().enumerate() {
                    d[k] = f.to_bits();
                }
                d[12] = id | mask << 24;
                // A contribution, and D3D12 flags with bits above them that are not flags.
                d[13] = (7 * i as u32) | 0xA0 << 24;
                d[14] = *bottom as u32;
                d[15] = (*bottom >> 32) as u32;
                d
            })
            .collect();
        vec![Job { dest: top, top: true, flags: 8, count: placed.len() as u32, geometries: Vec::new(), instances }]
    };
    // The same triangles on the CPU, in the world: (ID, corners).
    let apply = |m: &[f32; 12], p: [f64; 3]| -> [f64; 3] {
        [0, 1, 2].map(|r| f64::from(m[4 * r]) * p[0] + f64::from(m[4 * r + 1]) * p[1] + f64::from(m[4 * r + 2]) * p[2] + f64::from(m[4 * r + 3]))
    };
    let mut first_triangles: Vec<[[f64; 3]; 3]> = grid_indices.chunks_exact(3).map(|t| [0, 1, 2].map(|k| grid[t[k] as usize])).collect();
    first_triangles.extend(quad_indices.chunks_exact(3).map(|t| [0, 1, 2].map(|k| apply(&quad_transform, quad[t[k] as usize]))));
    let second_triangles = vec![tri.map(|p| p.map(f64::from))];
    let mut world: Vec<(u32, [[f64; 3]; 3])> = Vec::new();
    for (t, id, mask, bottom) in &placed {
        let triangles = match *bottom {
            b if b == first => &first_triangles,
            b if b == copy => &second_triangles,
            b if b == second => &second_triangles,
            _ => continue,
        };
        if *mask != 0 {
            world.extend(triangles.iter().map(|c| (*id, c.map(|p| apply(t, p)))));
        }
    }
    // The view kernel's rays: straight down from z 100 through each texel's centre.
    const SIZE: u32 = 256;
    let view: [f32; 6] = [1.0, 0.5, 1.6, 100.0, -1.0, 2.0];
    let (mut hits, mut ids) = (0u64, 0u64);
    for py in 0..SIZE {
        for px in 0..SIZE {
            let u = (px as f32 + 0.5) / SIZE as f32 * 2.0 - 1.0;
            let v = (py as f32 + 0.5) / SIZE as f32 * 2.0 - 1.0;
            let (x, y) = (f64::from(view[0] + u * view[2]), f64::from(view[1] - v * view[2]));
            let mut nearest: Option<(f64, u32)> = None;
            for (id, [a, b, c]) in &world {
                let det = (b[1] - c[1]) * (a[0] - c[0]) + (c[0] - b[0]) * (a[1] - c[1]);
                if det == 0.0 {
                    continue;
                }
                let wa = ((b[1] - c[1]) * (x - c[0]) + (c[0] - b[0]) * (y - c[1])) / det;
                let wb = ((c[1] - a[1]) * (x - c[0]) + (a[0] - c[0]) * (y - c[1])) / det;
                let wc = 1.0 - wa - wb;
                if wa < 0.0 || wb < 0.0 || wc < 0.0 {
                    continue;
                }
                let z = wa * a[2] + wb * b[2] + wc * c[2];
                if nearest.is_none_or(|(best, _)| z > best) {
                    nearest = Some((z, *id));
                }
            }
            if let Some((_, id)) = nearest {
                hits += 1;
                ids += u64::from(id);
            }
        }
    }
    assert!(hits > 5000 && hits < u64::from(SIZE * SIZE) / 2, "the scene on the CPU: {hits} hits");
    let counts = m.new_buffer(1 << 16).expect("a buffer");
    // SAFETY: the buffer's own first two dwords, read when the GPU is done.
    let counted = || unsafe { [(counts.cpu as *const u32).read_volatile(), (counts.cpu as *const u32).add(1).read_volatile()] };
    let before = (crate::rt::counts(), rt::held());
    let mut handles = Vec::new();
    for pass in 0..2 {
        let mut s = Stream::default();
        // As a list's recording does: the title memory the builds name is pinned.
        let (kept, _pins) = memory::collecting(|| {
            let mut kept = rt::record_jobs(m, &mut s, bottoms(), false);
            rt::copied(0, copy, second, false);
            kept.extend(rt::record_jobs(m, &mut s, tops(), false));
            kept
        });
        assert_eq!(kept.len(), 4, "a call's transforms, two bottom levels and a top level");
        let built = rt::structure(top).expect("the top level is in the table");
        assert!(built.top && built.header().is_some_and(|gpu| gpu != 0));
        assert_eq!(built.members, placed.len() as u64);
        let bottom = rt::structure(first).expect("the first bottom level is in the table");
        assert!(!bottom.top && bottom.header().is_none());
        assert_eq!(bottom.members, first_triangles.len() as u64, "its triangles");
        assert_eq!(rt::structure(copy).expect("the copy's destination").object.handle, rt::structure(second).expect("its source").object.handle);
        assert!(rt::structure(nothing).is_none());
        handles.push([built.object.handle, bottom.object.handle]);
        // SAFETY: as `counted`; no GPU work is on the buffer.
        unsafe { (counts.cpu as *mut u32).write_bytes(0, 2) };
        s.rt_view(built.object.handle, Some((counts.handle, 0)), [SIZE, SIZE], view);
        let serial = m.submit(&mut s).expect("submit");
        assert!(m.wait(serial, Duration::from_secs(20)) >= serial, "the GPU did not finish");
        assert_eq!(m.errors(), 0);
        // The first bottom level's copy in the positions' pool: its header (three geometries, the second with
        // no triangle), and each triangle's corners in index order after its geometry's transform.
        let copy = bottom.positions.as_ref().expect("its copy").at();
        let n = first_triangles.len();
        assert_eq!(rt::positions_read(copy, 5), [3, 0, (n - 2) as u32, (n - 2) as u32, n as u32], "the copy's header");
        let copied = rt::positions_read(copy + 20, 9 * n);
        for (t, corners) in first_triangles.iter().enumerate() {
            for (k, c) in corners.iter().flatten().enumerate() {
                let got = f64::from(f32::from_bits(copied[9 * t + k]));
                assert!((got - c).abs() < 1e-4, "pass {pass}: triangle {t} number {k}: {got} in the copy, {c} on the CPU");
            }
        }
        assert!(rt::structure(second).expect("the second").positions.is_some() && built.positions.is_none());
        let [gpu_hits, gpu_ids] = counted();
        println!("{name}: pass {pass}: the GPU's rays hit {gpu_hits} times (IDs' sum {gpu_ids:#x}), the CPU's {hits} ({ids:#x})");
        // A ray through a triangle's edge may fall either way: a few of 65,536.
        let off = (i64::from(gpu_hits) - hits as i64).unsigned_abs();
        assert!(off <= 16, "pass {pass}: {gpu_hits} hits on the GPU, {hits} on the CPU");
        // The IDs' sum wraps at 32 bits on the GPU.
        let ids_off = (i64::from(gpu_ids) - (ids & 0xFFFF_FFFF) as i64).unsigned_abs();
        assert!(ids_off <= 16 * 0x505, "pass {pass}: the hit instances' IDs sum to {gpu_ids:#x} on the GPU, {ids:#x} on the CPU");
        drop(kept);
    }
    // The second pass built the top level and the first bottom level into the objects that
    // stood there; the second bottom level was shared with its copy, so it got a new one.
    assert_eq!(handles[0], handles[1]);
    let after = (crate::rt::counts(), rt::held());
    assert_eq!(after.0[C_IN_PLACE] - before.0[C_IN_PLACE], 2);
    assert_eq!(after.0[C_UNBUILT] - before.0[C_UNBUILT], 2, "one instance a pass names an address nothing was built at");
    assert_eq!(after.0[C_NULL] - before.0[C_NULL], 2);
    // (The structures' count and bytes are the process's: other tests make and end structures beside this one,
    // so only that this test's own are alive is checked.)
    let own: u64 = [top, first, second].iter().filter_map(|a| rt::structure(*a)).map(|b| b.object.size).sum();
    assert!(own > 0 && after.1.0 >= own.min(after.1.0) && after.1.1 >= 1, "structures are counted: {:?} then {:?}", before.1, after.1);
    memory::unwrap(memory.at as usize, 0);
    m.release(counts.handle);
}

/// A generator of test inputs: the same sequence every run.
struct Lcg(u64);

impl Lcg {
    fn next(&mut self) -> u32 {
        self.0 = self.0.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
        (self.0 >> 33) as u32
    }
}

/// A packed index buffer (the console's index format 53) made from the format as its
/// description gives it (`DECODE`, `crate::bvh::packed_indices`):
/// a 12-byte header (dword 0 bits 16:0 the block records, dword 1 the triangle dwords), the
/// 16-byte block records (a block's base in indices is dword 0 bit 14 << 16 | dword 1 bits
/// 15:0), a dword a triangle (corners in bits 6:0, 13:7, 20:14, its block in bits 31:21),
/// then the 16-bit indices. `triangles`: (block, the three corners). Every bit the format
/// does not name is set from `noise`, so a decoder that reads one is found out.
fn packed_buffer(bases: &[u32], triangles: &[(u32, [u32; 3])], indices: &[u16], noise: &mut Lcg) -> Vec<u8> {
    let mut b = Vec::new();
    let put = |b: &mut Vec<u8>, w: u32| b.extend(w.to_le_bytes());
    put(&mut b, bases.len() as u32 | noise.next() << 17);
    put(&mut b, triangles.len() as u32);
    put(&mut b, noise.next());
    for base in bases {
        assert!(*base < 1 << 17);
        put(&mut b, ((base >> 16) & 1) << 14 | (noise.next() & !(1 << 14)));
        put(&mut b, (base & 0xFFFF) | noise.next() << 16);
        put(&mut b, noise.next());
        put(&mut b, noise.next());
    }
    for (block, c) in triangles {
        assert!((*block as usize) < bases.len() && c.iter().all(|c| *c < 128));
        put(&mut b, c[0] | c[1] << 7 | c[2] << 14 | block << 21);
    }
    for i in indices {
        b.extend(i.to_le_bytes());
    }
    b
}

/// What the indices' pass writes for the first `asked` triangles of a packed buffer, from
/// the same description: 16-bit indices in triangle order, corners 0 and 2 changed places
/// with `swap`; a triangle past the buffer's triangle dwords is 0 0 0, and so is the second
/// triangle of an odd count's last pair; with `most`, a triangle that names an index of
/// `most` or more is 0 0 0 (the bridge's own rule).
fn unpacked_on_the_cpu(b: &[u8], asked: u32, swap: bool, most: u32) -> Vec<u16> {
    let dword = |at: usize| u32::from_le_bytes([b[at], b[at + 1], b[at + 2], b[at + 3]]);
    let blocks = (dword(0) & 0x1_FFFF) as usize;
    let words = dword(4);
    let first = 12 + 16 * blocks;
    let indices = first + 4 * words as usize;
    let mut out = Vec::new();
    for t in 0..asked.div_ceil(2) * 2 {
        if t >= asked || t >= words {
            out.extend([0, 0, 0]);
            continue;
        }
        let tri = dword(first + 4 * t as usize);
        let record = 12 + 16 * (tri >> 21) as usize;
        let base = ((((dword(record) >> 14) & 1) << 16) | (dword(record + 4) & 0xFFFF)) as usize;
        let mut c = [tri & 0x7F, (tri >> 7) & 0x7F, (tri >> 14) & 0x7F];
        if swap {
            c.swap(0, 2);
        }
        let i = c.map(|c| {
            let at = indices + 2 * (base + c as usize);
            u16::from_le_bytes([b[at], b[at + 1]])
        });
        if most != 0 && i.iter().any(|i| u32::from(*i) >= most) {
            out.extend([0, 0, 0]);
        } else {
            out.extend(i);
        }
    }
    out
}

/// `VICTORY_METAL_RT_DECODE` (the roadmap's Stage 2): the bridge's indices pass (`DECODE`
/// in Metal shading language) decodes generated packed index buffers as a CPU
/// reference written here from the format's description does. In it: one triangle, even and
/// odd counts on both sides of a thread group's 128 triangles, more triangles asked than the
/// buffer holds, the corner swap, block bases over 65,535 (bit 14 of a record's first dword),
/// sources 4, 8 and 12 bytes off a 16-byte boundary, indices at odd dwords, and the bridge's
/// limit on an index. Bytes past a pass's output stay as they were.
#[test]
fn packed_indices_are_decoded_on_the_gpu_as_on_the_cpu() {
    use super::stream::RtPass;
    let name = "packed_indices_are_decoded_on_the_gpu_as_on_the_cpu";
    let Some(m) = bridge(name) else { return };
    let memory = Memory::new(8 << 20);
    memory::wrap(memory.at as usize, memory.len);
    let out = m.new_buffer(1 << 20).expect("a buffer");
    // SAFETY: the buffer's own bytes, written before the submission and read when the GPU is done.
    let out_bytes = unsafe { std::slice::from_raw_parts_mut(out.cpu as *mut u8, 1 << 20) };
    out_bytes.fill(0xEE);
    let mut noise = Lcg(53);
    // (triangle dwords, triangles asked, swap, a base over 65,535, the most an index may be)
    let cases: [(u32, u32, bool, bool, u32); 14] = [
        (1, 1, false, false, 0),
        (2, 2, true, false, 0),
        (3, 3, false, false, 0),
        (63, 63, true, false, 0),
        (64, 64, false, true, 0),
        (127, 127, true, false, 0),
        (128, 128, false, false, 0),
        (129, 129, true, true, 0),
        (1001, 1001, false, false, 0),
        (1001, 1001, true, true, 0),
        (5, 9, false, false, 0),
        (40, 33, true, false, 0),
        (300, 300, false, false, 0x8000),
        (301, 301, true, true, 0xC000),
    ];
    let mut s = Stream::default();
    let (mut at, mut out_at) = (0usize, 0usize);
    let mut expected = Vec::new();
    for (k, &(words, asked, swap, high, most)) in cases.iter().enumerate() {
        let blocks = 1 + noise.next() % 7;
        let bases: Vec<u32> = (0..blocks).map(|_| if high { 0x1_0000 + noise.next() % 0x4000 } else { noise.next() % 0x3000 }).collect();
        let triangles: Vec<(u32, [u32; 3])> = (0..words).map(|_| (noise.next() % blocks, [0, 1, 2].map(|_| noise.next() % 128))).collect();
        let pool = *bases.iter().max().expect("a block") as usize + 128;
        let indices: Vec<u16> = (0..pool).map(|_| noise.next() as u16).collect();
        let b = packed_buffer(&bases, &triangles, &indices, &mut noise);
        // On 4 bytes, off 16 in three cases of four.
        let source = at + 4 * (k % 4);
        memory.bytes()[source..source + b.len()].copy_from_slice(&b);
        let va = memory.at as u64 + source as u64;
        // The size rule holds the buffer and stays inside what the block records allow.
        let len = crate::bvh::packed_indices(va);
        assert!(len >= b.len() as u64 && len <= b.len() as u64 + 260, "case {k}: sized {len} for {} bytes", b.len());
        let place = memory::translate(va, len).expect("the source is wrapped");
        s.rt_decode(RtPass::Indices, (place.handle, place.offset), (out.handle, out_at as u64), asked, u32::from(swap), most, 0);
        let cpu = unpacked_on_the_cpu(&b, asked, swap, most);
        assert_eq!(cpu.len(), 6 * asked.div_ceil(2) as usize);
        if most != 0 {
            let dropped = cpu.chunks_exact(3).filter(|t| t == &[0, 0, 0]).count();
            assert!(dropped > 10 && dropped < asked as usize, "case {k}: the limit drops some triangles and keeps some ({dropped})");
        }
        expected.push((out_at, cpu));
        out_at += (12 * asked.div_ceil(2) as usize).next_multiple_of(256) + 256;
        at = (source + len as usize).next_multiple_of(1 << 16);
        assert!(at < memory.len && out_at < out_bytes.len());
    }
    let serial = m.submit(&mut s).expect("submit");
    assert!(m.wait(serial, Duration::from_secs(20)) >= serial, "the GPU did not finish");
    assert_eq!(m.errors(), 0);
    let mut end = 0;
    for (k, (out_at, cpu)) in expected.iter().enumerate() {
        assert!(out_bytes[end..*out_at].iter().all(|b| *b == 0xEE), "case {k}: bytes before its output were written");
        let gpu: Vec<u16> = out_bytes[*out_at..*out_at + 2 * cpu.len()].chunks_exact(2).map(|p| u16::from_le_bytes([p[0], p[1]])).collect();
        let off = gpu.iter().zip(cpu).position(|(g, c)| g != c);
        assert!(off.is_none(), "case {k} {:?}: index {off:?} is {:?} on the GPU, {:?} on the CPU", cases[k], off.map(|i| gpu[i]), off.map(|i| cpu[i]));
        end = out_at + 2 * cpu.len();
    }
    assert!(out_bytes[end..].iter().all(|b| *b == 0xEE), "bytes after the last output were written");
    println!("{name}: {} buffers, {} indices as on the CPU", expected.len(), expected.iter().map(|e| e.1.len()).sum::<usize>());
    memory::unwrap(memory.at as usize, 0);
    m.release(out.handle);
}

/// The console's vertex format 16 made from the format as its description gives it
/// (`POSITIONS`): a 32-byte header (the offset's three floats,
/// a mode dword, the scale's three floats, a dword nothing reads), then a vertex every
/// `stride` bytes: two dwords d0, d1 that hold three unsigned integers, a in d0 bits 31:8, b
/// in d1 bits 15:0 (high) and d0 bits 7:0 (low), c in d1 bits 31:16. The bytes of a vertex
/// past its eight are noise.
fn quantised_buffer(offset: [f32; 3], mode: u32, scale: [f32; 3], vertices: &[[u32; 3]], stride: usize, noise: &mut Lcg) -> Vec<u8> {
    let mut b = Vec::new();
    for f in offset {
        b.extend(f.to_le_bytes());
    }
    b.extend(mode.to_le_bytes());
    for f in scale {
        b.extend(f.to_le_bytes());
    }
    b.extend(noise.next().to_le_bytes());
    assert_eq!(b.len(), 32);
    for [a, bb, c] in vertices {
        assert!(*a < 1 << 24 && *bb < 1 << 24 && *c < 1 << 16);
        let d0 = a << 8 | (bb & 0xFF);
        let d1 = c << 16 | bb >> 8;
        b.extend(d0.to_le_bytes());
        b.extend(d1.to_le_bytes());
        for _ in 8..stride {
            b.push(noise.next() as u8);
        }
    }
    b
}

/// What the positions' pass writes for a vertex, from the same description: each integer
/// times its scale plus its offset, in single precision, as two operations; the mode orders
/// the three as x, y, z: 0 (p2, p1, p0), 1 (p1, p2, p0), any other (p0, p1, p2).
fn dequantised_on_the_cpu(offset: [f32; 3], mode: u32, scale: [f32; 3], q: [u32; 3]) -> [f32; 3] {
    let p: [f32; 3] = std::array::from_fn(|i| {
        let scaled = q[i] as f32 * scale[i];
        scaled + offset[i]
    });
    match mode {
        0 => [p[2], p[1], p[0]],
        1 => [p[1], p[2], p[0]],
        _ => p,
    }
}

/// `VICTORY_METAL_RT_DECODE` (the roadmap's Stage 2): the bridge's positions pass (`POSITIONS`
/// in Metal shading language) decodes generated buffers of vertex format 16 as
/// a CPU reference written here from the format's description does, bit for bit. In it:
/// each of the three axis orders (and two modes that are not 0 or 1), one vertex, counts on
/// both sides of a thread group's 64, strides of 8, 12, 16 and 24, the largest integers the
/// format holds, headers 4, 8 and 12 bytes off a 16-byte boundary. Bytes past a pass's
/// output stay as they were.
#[test]
fn quantised_positions_are_decoded_on_the_gpu_as_on_the_cpu() {
    use super::stream::RtPass;
    let name = "quantised_positions_are_decoded_on_the_gpu_as_on_the_cpu";
    let Some(m) = bridge(name) else { return };
    let memory = Memory::new(1 << 20);
    memory::wrap(memory.at as usize, memory.len);
    let out = m.new_buffer(1 << 20).expect("a buffer");
    // SAFETY: the buffer's own bytes, written before the submission and read when the GPU is done.
    let out_bytes = unsafe { std::slice::from_raw_parts_mut(out.cpu as *mut u8, 1 << 20) };
    out_bytes.fill(0xEE);
    let mut noise = Lcg(16);
    // (vertices, stride, mode)
    let cases: [(usize, usize, u32); 12] = [
        (1, 8, 0),
        (1, 8, 1),
        (1, 8, 2),
        (63, 12, 0),
        (64, 16, 1),
        (65, 24, 2),
        (1000, 8, 0),
        (1001, 12, 1),
        (999, 16, 7),
        (130, 8, u32::MAX),
        (257, 24, 0),
        (3, 12, 1),
    ];
    let mut s = Stream::default();
    let (mut at, mut out_at) = (0usize, 0usize);
    let mut expected = Vec::new();
    for (k, &(count, stride, mode)) in cases.iter().enumerate() {
        let unit = |n: &mut Lcg| n.next() as f32 / (1u32 << 31) as f32;
        let offset = [0, 1, 2].map(|_| -2000.0 * unit(&mut noise) - 3.0);
        let scale = [0, 1, 2].map(|i| (0.0001 + 0.003 * unit(&mut noise)) * if i == 2 { 256.0 } else { 1.0 });
        let mut vertices: Vec<[u32; 3]> = (0..count).map(|_| [noise.next() & 0xFF_FFFF, (noise.next() >> 3) & 0xFF_FFFF, noise.next() & 0xFFFF]).collect();
        // The largest and the smallest integers of each field.
        vertices[0] = [0xFF_FFFF, 0xFF_FFFF, 0xFFFF];
        if count > 1 {
            vertices[1] = [0, 0, 0];
        }
        let b = quantised_buffer(offset, mode, scale, &vertices, stride, &mut noise);
        let source = at + 4 * (k % 4);
        memory.bytes()[source..source + b.len()].copy_from_slice(&b);
        let va = memory.at as u64 + source as u64;
        // The bytes the pass reads: the header and up to the last vertex's eighth byte.
        let len = 32 + (count as u64 - 1) * stride as u64 + 8;
        let place = memory::translate(va, len).expect("the source is wrapped");
        s.rt_decode(RtPass::Positions, (place.handle, place.offset), (out.handle, out_at as u64), count as u32, stride as u32, 0, 0);
        let cpu: Vec<[f32; 3]> = vertices.iter().map(|q| dequantised_on_the_cpu(offset, mode, scale, *q)).collect();
        // The orders differ: a decoder that ignores the mode is found out.
        assert!(cpu[0][0] != cpu[0][1] && cpu[0][1] != cpu[0][2] && cpu[0][0] != cpu[0][2]);
        expected.push((out_at, cpu));
        out_at += (12 * count).next_multiple_of(256) + 256;
        at = (source + b.len()).next_multiple_of(256);
        assert!(at < memory.len && out_at < out_bytes.len());
    }
    let serial = m.submit(&mut s).expect("submit");
    assert!(m.wait(serial, Duration::from_secs(20)) >= serial, "the GPU did not finish");
    assert_eq!(m.errors(), 0);
    let mut end = 0;
    for (k, (out_at, cpu)) in expected.iter().enumerate() {
        assert!(out_bytes[end..*out_at].iter().all(|b| *b == 0xEE), "case {k}: bytes before its output were written");
        for (v, c) in cpu.iter().enumerate() {
            let at = out_at + 12 * v;
            let gpu: [u32; 3] = std::array::from_fn(|i| u32::from_le_bytes([out_bytes[at + 4 * i], out_bytes[at + 4 * i + 1], out_bytes[at + 4 * i + 2], out_bytes[at + 4 * i + 3]]));
            assert_eq!(gpu, c.map(f32::to_bits), "case {k} {:?}: vertex {v} is {:?} on the GPU, {c:?} on the CPU", cases[k], gpu.map(f32::from_bits));
        }
        end = out_at + 12 * cpu.len();
    }
    assert!(out_bytes[end..].iter().all(|b| *b == 0xEE), "bytes after the last output were written");
    println!("{name}: {} buffers, {} vertices as on the CPU, bit for bit", expected.len(), expected.iter().map(|e| e.1.len()).sum::<usize>());
    memory::unwrap(memory.at as usize, 0);
    m.release(out.handle);
}

/// The view kernel's rays on the CPU: straight down through each texel's centre of a
/// `size` x `size` map of `view`, over `world` (an instance's ID, a triangle's corners); the
/// rays that hit and the sum of the nearest hits' IDs.
fn rays_down_on_the_cpu(world: &[(u32, [[f64; 3]; 3])], view: [f32; 6], size: u32) -> (u64, u64) {
    let (mut hits, mut ids) = (0u64, 0u64);
    for py in 0..size {
        for px in 0..size {
            let u = (px as f32 + 0.5) / size as f32 * 2.0 - 1.0;
            let v = (py as f32 + 0.5) / size as f32 * 2.0 - 1.0;
            let (x, y) = (f64::from(view[0] + u * view[2]), f64::from(view[1] - v * view[2]));
            let mut nearest: Option<(f64, u32)> = None;
            for (id, [a, b, c]) in world {
                let det = (b[1] - c[1]) * (a[0] - c[0]) + (c[0] - b[0]) * (a[1] - c[1]);
                if det == 0.0 {
                    continue;
                }
                let wa = ((b[1] - c[1]) * (x - c[0]) + (c[0] - b[0]) * (y - c[1])) / det;
                let wb = ((c[1] - a[1]) * (x - c[0]) + (a[0] - c[0]) * (y - c[1])) / det;
                let wc = 1.0 - wa - wb;
                if wa < 0.0 || wb < 0.0 || wc < 0.0 {
                    continue;
                }
                let z = wa * a[2] + wb * b[2] + wc * c[2];
                if nearest.is_none_or(|(best, _)| z > best) {
                    nearest = Some((z, *id));
                }
            }
            if let Some((_, id)) = nearest {
                hits += 1;
                ids += u64::from(id);
            }
        }
    }
    (hits, ids)
}

/// `VICTORY_METAL_RT_DECODE` (the roadmap's Stage 2): a bottom level whose geometries are in
/// the console's formats is built through `rt::record_jobs` from the title's own 56-byte
/// descriptions (`crate::rt::geometry_with`), its decode passes and its build in one
/// submission, and traced with the view kernel. Beside it the same triangles are built from
/// plain float positions and 16-bit indices (what the CPU references of the two pass tests
/// decode the inputs to). The two trace alike to the ray, and as a ray-triangle loop on the
/// CPU does. In it: packed indices with quantised positions (the corner swap, axis order 0),
/// packed indices of an odd triangle count with float positions, and 16-bit indices with
/// quantised positions (axis order 1, a stride of 12). The decoded buffer is the list's
/// while the list lives and gone after it; the structure built from it traces the same then.
#[test]
fn a_bottom_level_of_decoded_inputs_traces_as_one_of_plain_inputs_does() {
    use crate::rt::{C_DECODED, C_POSITION_VERTICES, C_POSITIONS, C_REFUSED, Job, Refusal};
    let name = "a_bottom_level_of_decoded_inputs_traces_as_one_of_plain_inputs_does";
    let Some(m) = bridge(name) else { return };
    let memory = Memory::new(2 << 20);
    memory::wrap(memory.at as usize, memory.len);
    let base = memory.at as u64;
    let put = |at: usize, bytes: &[u8]| memory.bytes()[at..at + bytes.len()].copy_from_slice(bytes);
    let mut noise = Lcg(2);
    // Three patches, each a bumpy grid of GRID x GRID squares one unit wide, 1.5 apart in x.
    const GRID: usize = 12;
    let row = GRID + 1;
    let mut grid_triangles: Vec<[u16; 3]> = Vec::new();
    for j in 0..GRID {
        for i in 0..GRID {
            let a = (j * row + i) as u16;
            grid_triangles.push([a, a + 1, a + row as u16]);
            grid_triangles.push([a + 1, a + row as u16 + 1, a + row as u16]);
        }
    }
    // A patch's quantised vertices: the grid in two fields, a height in the third; which
    // field is which axis is the mode's (0: x in c, y in b, z in a; 1: x in b, y in c, z in a).
    let heights: Vec<u32> = (0..row * row).map(|v| 20_000 + ((v % row) * 3_000 + (v / row) * 1_500) as u32 + noise.next() % 2_000).collect();
    let quantised_patch = |mode: u32, x0: f32| -> ([f32; 3], [f32; 3], Vec<[u32; 3]>) {
        let step = 1.0 / GRID as f32;
        let vertices = (0..row * row).map(|v| {
            let (i, j) = ((v % row) as u32, (v / row) as u32);
            if mode == 0 { [heights[v], j, i] } else { [heights[v], i, j] }
        });
        // (offset, scale) by field: the height's field a, then b and c.
        let (offset, scale) = if mode == 0 { ([0.0, 0.0, x0], [1.0e-5, step, step]) } else { ([0.0, x0, 0.0], [1.0e-5, step, step]) };
        (offset, scale, vertices.collect())
    };
    // The packed form of a triangle list: its indices as they are, 42 triangles a block.
    let pack = |triangles: &[[u16; 3]], noise: &mut Lcg| -> Vec<u8> {
        let indices: Vec<u16> = triangles.iter().flatten().copied().collect();
        let bases: Vec<u32> = (0..triangles.len().div_ceil(42)).map(|b| 126 * b as u32).collect();
        let words: Vec<(u32, [u32; 3])> = (0..triangles.len()).map(|t| ((t / 42) as u32, [0, 1, 2].map(|c| (3 * (t % 42) + c) as u32))).collect();
        packed_buffer(&bases, &words, &indices, noise)
    };
    // Where the inputs lie in the test's memory; the vertex buffers on 4 bytes, off 16.
    let (ib0, vb0, ib1, vb1, ib2, vb2) = (0x1_0000usize, 0x2_0004usize, 0x3_0008usize, 0x4_0000usize, 0x5_0000usize, 0x6_000Cusize);
    let (descs_at, plain_at) = (0x7_0000usize, 0x8_0000usize);
    let mut world: Vec<(u32, [[f64; 3]; 3])> = Vec::new();
    // The plain copy: (positions, indices) a geometry.
    let mut plain: Vec<(Vec<[f32; 3]>, Vec<u16>)> = Vec::new();
    const ID: u32 = 0x77;
    let describe = |k: usize, formats: (u32, u32), counts: (u32, u32), ib: usize, vb: usize, stride: u64| {
        let mut d = Vec::new();
        d.extend(0u32.to_le_bytes());
        d.extend(1u32.to_le_bytes());
        d.extend(0u64.to_le_bytes());
        for w in [formats.0, formats.1, counts.0, counts.1] {
            d.extend(w.to_le_bytes());
        }
        for q in [base + ib as u64, base + vb as u64, stride] {
            d.extend(q.to_le_bytes());
        }
        put(descs_at + 56 * k, &d);
    };
    // Geometry 0: packed indices, the corners swapped, and quantised positions, axis order 0.
    {
        let (offset, scale, q) = quantised_patch(0, 0.0);
        put(vb0 - 32, &quantised_buffer(offset, 0, scale, &q, 8, &mut noise));
        let packed = pack(&grid_triangles, &mut noise);
        put(ib0, &packed);
        describe(0, (53, 16), (3 * grid_triangles.len() as u32, q.len() as u32), ib0, vb0, 0x8000 | 8);
        let positions: Vec<[f32; 3]> = q.iter().map(|q| dequantised_on_the_cpu(offset, 0, scale, *q)).collect();
        plain.push((positions, unpacked_on_the_cpu(&packed, grid_triangles.len() as u32, true, 0)));
    }
    // Geometry 1: packed indices of an odd triangle count and float positions 16 bytes apart.
    {
        let odd = &grid_triangles[..grid_triangles.len() - 1];
        let packed = pack(odd, &mut noise);
        put(ib1, &packed);
        let positions: Vec<[f32; 3]> = (0..row * row).map(|v| [1.5 + (v % row) as f32 / GRID as f32, (v / row) as f32 / GRID as f32, heights[v] as f32 * 2.0e-5]).collect();
        for (v, p) in positions.iter().enumerate() {
            for (c, f) in p.iter().enumerate() {
                put(vb1 + 16 * v + 4 * c, &f.to_le_bytes());
            }
        }
        describe(1, (53, 6), (3 * odd.len() as u32, positions.len() as u32), ib1, vb1, 16);
        let mut indices = unpacked_on_the_cpu(&packed, odd.len() as u32, false, 0);
        indices.truncate(3 * odd.len());
        plain.push((positions, indices));
    }
    // Geometry 2: 16-bit indices and quantised positions 12 bytes apart, axis order 1.
    {
        let (offset, scale, q) = quantised_patch(1, 3.0);
        put(vb2 - 32, &quantised_buffer(offset, 1, scale, &q, 12, &mut noise));
        let indices: Vec<u16> = grid_triangles.iter().flatten().copied().collect();
        for (k, i) in indices.iter().enumerate() {
            put(ib2 + 2 * k, &i.to_le_bytes());
        }
        describe(2, (57, 16), (indices.len() as u32, q.len() as u32), ib2, vb2, 12);
        let positions: Vec<[f32; 3]> = q.iter().map(|q| dequantised_on_the_cpu(offset, 1, scale, *q)).collect();
        plain.push((positions, indices));
    }
    // The plain copy's buffers and descriptions, and the triangles for the CPU's loop.
    let mut at = plain_at;
    for (k, (positions, indices)) in plain.iter().enumerate() {
        let (vb, ib) = (at, at + 12 * positions.len().next_multiple_of(4));
        for (v, p) in positions.iter().enumerate() {
            for (c, f) in p.iter().enumerate() {
                put(vb + 12 * v + 4 * c, &f.to_le_bytes());
            }
        }
        for (i, x) in indices.iter().enumerate() {
            put(ib + 2 * i, &x.to_le_bytes());
        }
        describe(3 + k, (57, 6), (indices.len() as u32, positions.len() as u32), ib, vb, 12);
        at = (ib + 2 * indices.len()).next_multiple_of(256);
        world.extend(indices.chunks_exact(3).map(|t| (ID, [0, 1, 2].map(|c| positions[t[c] as usize].map(f64::from)))));
    }
    assert_eq!(world.len(), 3 * grid_triangles.len() - 1);
    let (decoded, copy, top_decoded, top_copy) = (base + 0x1F_0000, base + 0x1F_1000, base + 0x1F_2000, base + 0x1F_3000);
    let bottom = |dest: u64, first: usize| Job {
        dest,
        top: false,
        flags: 0,
        count: 3,
        geometries: (0..3).map(|k| crate::rt::geometry_with(base + (descs_at + 56 * (first + k)) as u64, true).expect("a geometry")).collect(),
        instances: Vec::new(),
    };
    let top = |dest: u64, bottom: u64| {
        let mut d = [0u32; 16];
        for k in [0, 5, 10] {
            d[k] = 1.0f32.to_bits();
        }
        d[12] = ID | 0xFF << 24;
        d[14] = bottom as u32;
        d[15] = (bottom >> 32) as u32;
        Job { dest, top: true, flags: 0, count: 1, geometries: Vec::new(), instances: vec![d] }
    };
    const SIZE: u32 = 256;
    let view: [f32; 6] = [2.0, 0.5, 2.2, 100.0, -1.0, 2.0];
    let (hits, ids) = rays_down_on_the_cpu(&world, view, SIZE);
    assert!(hits > 5000 && hits < u64::from(SIZE * SIZE) / 2, "the scene on the CPU: {hits} hits");
    let counts = m.new_buffer(1 << 16).expect("a buffer");
    // SAFETY: the buffer's own first two dwords, written with no GPU work on it and read when the GPU is done.
    let counted = || unsafe { [(counts.cpu as *const u32).read_volatile(), (counts.cpu as *const u32).add(1).read_volatile()] };
    let trace = |s: &mut Stream, top: u64| -> [u32; 2] {
        // SAFETY: as `counted`.
        unsafe { (counts.cpu as *mut u32).write_bytes(0, 2) };
        s.rt_view(rt::structure(top).expect("the top level").object.handle, Some((counts.handle, 0)), [SIZE, SIZE], view);
        let serial = m.submit(s).expect("submit");
        assert!(m.wait(serial, Duration::from_secs(20)) >= serial, "the GPU did not finish");
        assert_eq!(m.errors(), 0);
        counted()
    };
    let before = (crate::rt::counts(), rt::held());
    // The decoded bottom level: its three passes, its build, its top level and the view, in
    // one submission, in the order `record_jobs` put them.
    let mut s = Stream::default();
    let (kept, _pins) = memory::collecting(|| {
        let mut kept = rt::record_jobs(m, &mut s, vec![bottom(decoded, 0)], false);
        kept.extend(rt::record_jobs(m, &mut s, vec![top(top_decoded, decoded)], false));
        kept
    });
    assert_eq!(kept.len(), 3, "the call's decoded buffer, the bottom level and the top level");
    assert!(matches!(kept[0], rt::Kept::Buffer(_)), "the decoded buffer is the list's to keep");
    assert_eq!(rt::structure(decoded).expect("the decoded bottom level").members, world.len() as u64);
    let after = (crate::rt::counts(), rt::held());
    // (At least: the counters are the process's, and another test decodes beside this one.)
    assert!(after.0[C_DECODED] - before.0[C_DECODED] >= 2, "two packed index buffers");
    assert!(after.0[C_POSITIONS] - before.0[C_POSITIONS] >= 2, "two geometries of quantised positions");
    assert!(after.0[C_POSITION_VERTICES] - before.0[C_POSITION_VERTICES] >= 2 * (row * row) as u64);
    let refused = |c: &[u64]| Refusal::ALL.iter().enumerate().map(|(i, _)| c[C_REFUSED + i]).sum::<u64>();
    assert_eq!(refused(&after.0), refused(&before.0), "nothing is refused");
    let gpu_decoded = trace(&mut s, top_decoded);
    // The list has run: its decoded buffer goes, and the structure built from it stays whole.
    let with_buffer = rt::held().2;
    drop(kept);
    assert!(rt::held().2 < with_buffer, "the decoded buffer is released with the list");
    let gpu_again = trace(&mut Stream::default(), top_decoded);
    // The same triangles from plain inputs.
    let mut s = Stream::default();
    let (kept, _pins) = memory::collecting(|| {
        let mut kept = rt::record_jobs(m, &mut s, vec![bottom(copy, 3)], false);
        kept.extend(rt::record_jobs(m, &mut s, vec![top(top_copy, copy)], false));
        kept
    });
    assert_eq!(kept.len(), 2, "no decoded buffer for plain inputs");
    let gpu_plain = trace(&mut s, top_copy);
    println!(
        "{name}: the GPU's rays hit {} times through the decoded inputs (IDs' sum {:#x}), {} through the plain ones, the CPU's {hits} ({ids:#x})",
        gpu_decoded[0], gpu_decoded[1], gpu_plain[0]
    );
    assert_eq!(gpu_decoded, gpu_plain, "decoded and plain inputs trace alike");
    assert_eq!(gpu_again, gpu_decoded, "the structure traces the same once its decoded buffer is gone");
    assert_eq!(u64::from(gpu_decoded[1]), u64::from(gpu_decoded[0]) * u64::from(ID));
    // A ray through a triangle's edge may fall either way: a few of 65,536.
    let off = (i64::from(gpu_decoded[0]) - hits as i64).unsigned_abs();
    assert!(off <= 16, "{} hits on the GPU, {hits} on the CPU", gpu_decoded[0]);
    drop(kept);
    memory::unwrap(memory.at as usize, 0);
    m.release(counts.handle);
}

/// `VICTORY_METAL_RT`: title memory a build or a decode pass names can be unmapped between
/// The title's call and its list's submission; the address then resolves to the layer's
/// scratch buffer (`memory::resolve`), 1 MiB of whatever was last written there. The bridge
/// builds such a geometry with no triangle and decodes such a source as zeros, where it
/// would have read a vertex range or indices out of the scratch buffer. Here two bottom
/// levels (plain float positions; packed indices with quantised positions) are recorded as
/// The title's, traced, then recorded again and submitted with every title address resolved
/// to the scratch buffer: no ray hits, and the GPU reports no error.
#[test]
fn a_build_whose_title_memory_is_gone_at_submission_is_built_empty() {
    use crate::rt::{Described, Geometry, Job};
    let name = "a_build_whose_title_memory_is_gone_at_submission_is_built_empty";
    let Some(m) = bridge(name) else { return };
    let Some((scratch, scratch_gpu)) = pages::scratch() else {
        println!("SKIPPED {name}: no scratch buffer");
        return;
    };
    let memory = Memory::new(1 << 20);
    memory::wrap(memory.at as usize, memory.len);
    let base = memory.at as u64;
    let put = |at: usize, bytes: &[u8]| memory.bytes()[at..at + bytes.len()].copy_from_slice(bytes);
    let mut noise = Lcg(7);
    // A square of two triangles over (0, 0) to (1, 1) at height 0.5, as plain floats.
    let (plain_vb, packed_ib, quantised_vb) = (0x1000usize, 0x2000usize, 0x3020usize);
    let corners: [[f32; 3]; 6] = [[0.0, 0.0, 0.5], [1.0, 0.0, 0.5], [0.0, 1.0, 0.5], [1.0, 0.0, 0.5], [1.0, 1.0, 0.5], [0.0, 1.0, 0.5]];
    for (v, p) in corners.iter().enumerate() {
        for (c, f) in p.iter().enumerate() {
            put(plain_vb + 12 * v + 4 * c, &f.to_le_bytes());
        }
    }
    // The same square 2 to the right, quantised (axis order 2: a, b, c are x, y, z), packed indices.
    let q: Vec<[u32; 3]> = vec![[0, 0, 1], [100, 0, 1], [100, 100, 1], [0, 100, 1]];
    put(quantised_vb - 32, &quantised_buffer([2.0, 0.0, 0.0], 2, [0.01, 0.01, 0.5], &q, 8, &mut noise));
    let packed = packed_buffer(&[0], &[(0, [0, 1, 2]), (0, [3, 4, 5])], &[0, 1, 2, 0, 2, 3], &mut noise);
    put(packed_ib, &packed);
    let (first, second, top) = (base + 0xF_0000, base + 0xF_1000, base + 0xF_2000);
    let jobs = || {
        let plain = Geometry {
            described: Described { flags: 1, index_format: 0, vertex_format: 6, transform: 0, indices: 0, vertices: 6, ib: 0, vb: base + plain_vb as u64, stride: 12, swap: false },
            vertex_len: 72,
            index_len: 0,
            transform: None,
        };
        let decoded = Geometry {
            described: Described { flags: 1, index_format: 53, vertex_format: 16, transform: 0, indices: 6, vertices: 4, ib: base + packed_ib as u64, vb: base + quantised_vb as u64, stride: 8, swap: false },
            vertex_len: 32,
            index_len: crate::bvh::packed_indices(base + packed_ib as u64),
            transform: None,
        };
        let instance = |bottom: u64| {
            let mut d = [0u32; 16];
            for k in [0, 5, 10] {
                d[k] = 1.0f32.to_bits();
            }
            d[12] = 1 | 0xFF << 24;
            d[14] = bottom as u32;
            d[15] = (bottom >> 32) as u32;
            d
        };
        (
            vec![
                Job { dest: first, top: false, flags: 0, count: 1, geometries: vec![plain], instances: Vec::new() },
                Job { dest: second, top: false, flags: 0, count: 1, geometries: vec![decoded], instances: Vec::new() },
            ],
            vec![Job { dest: top, top: true, flags: 0, count: 2, geometries: Vec::new(), instances: vec![instance(first), instance(second)] }],
        )
    };
    const SIZE: u32 = 128;
    let view: [f32; 6] = [1.5, 0.5, 1.6, 100.0, -1.0, 2.0];
    let counts = m.new_buffer(1 << 16).expect("a buffer");
    // The scratch buffer holds what was last written there: here, large numbers, which as
    // indices or positions would send a build far outside any buffer.
    // SAFETY: the layer's own scratch memory, 1 MiB; no GPU work is on it in this test.
    unsafe { std::slice::from_raw_parts_mut(pages::scratch_cpu().expect("its bytes"), 1 << 20).fill(0xF7) };
    let mut hits = Vec::new();
    for gone in [false, true] {
        let mut s = Stream::default();
        let (kept, _pins) = memory::collecting(|| {
            let (bottoms, tops) = jobs();
            let mut kept = rt::record_jobs(m, &mut s, bottoms, false);
            kept.extend(rt::record_jobs(m, &mut s, tops, false));
            kept
        });
        // As the queue submits a list: every title address is resolved again. `gone`: none
        // is mapped any more.
        let resolved = s.resolved(|va, len, _| if gone { (scratch, 0, 0, scratch_gpu, None) } else { memory::resolve(va, len) });
        assert_eq!(resolved.is_some(), gone, "the stream changes only where an address moved");
        let serial = match &resolved {
            Some((words, _bytes)) => m.submit_words(words).expect("submit"),
            None => m.submit(&mut s).expect("submit"),
        };
        assert!(m.wait(serial, Duration::from_secs(20)) >= serial, "the GPU did not finish");
        // SAFETY: the buffer's own first two dwords, with no GPU work on it.
        unsafe { (counts.cpu as *mut u32).write_bytes(0, 2) };
        let mut v = Stream::default();
        v.rt_view(rt::structure(top).expect("the top level").object.handle, Some((counts.handle, 0)), [SIZE, SIZE], view);
        let serial = m.submit(&mut v).expect("submit");
        assert!(m.wait(serial, Duration::from_secs(20)) >= serial, "the GPU did not finish");
        assert_eq!(m.errors(), 0, "gone: {gone}");
        // SAFETY: as above, read when the GPU is done.
        hits.push(unsafe { (counts.cpu as *const u32).read_volatile() });
        drop(kept);
    }
    println!("{name}: {} rays hit the two squares as recorded, {} with their title memory gone at submission", hits[0], hits[1]);
    // Each square is a unit of a view 3.2 wide: 40 texels a side of 128.
    assert!((2 * 1500..=2 * 1700).contains(&hits[0]), "the two squares: {} hits", hits[0]);
    assert_eq!(hits[1], 0, "geometry whose memory is gone has no triangle");
    memory::unwrap(memory.at as usize, 0);
    m.release(counts.handle);
}

/// replace-test.hlsl: a program that binds as one of the replacement shaders does
/// (`crate::shader_replace`), compiled by the build script's DXC with the replacements' flags.
#[cfg(victory_dxc_metal)]
const REPLACE: &[u8] = include_bytes!(concat!(env!("OUT_DIR"), "/metal-replace.dxil"));

/// A bare translation of a compute program whose user data is `user_data`.
#[cfg(victory_dxc_metal)]
fn translation_for_replacement(user_data: Vec<victory_shader::emit::UserData>) -> victory_shader::emit::HostShader {
    victory_shader::emit::HostShader {
        stage: victory_shader::HwStage::Cs,
        dxil: Vec::new(),
        user_data,
        samplers: Vec::new(),
        static_samplers: Vec::new(),
        root_cbvs: Vec::new(),
        root_srvs: Vec::new(),
        root_uavs: Vec::new(),
        root_srv_bytes: Vec::new(),
        memory: false,
        memory_writes: false,
        view_addresses: false,
        heap: false,
        heap_writes: false,
        view_marks: false,
        host_reads: Default::default(),
    }
}

/// The top-level argument buffer of a replaced compute program with user data `user`: its root
/// constants, then its root views, of which only the table lists and the shifts are known here.
#[cfg(victory_dxc_metal)]
fn replacement_arguments(layout: &crate::pipeline::layout::Layout, user: &[(usize, u32)]) -> Vec<u8> {
    replacement_arguments_with(layout, user, &[])
}

/// [`replacement_arguments`], with the root views `views` (a UAV, register, GPU address) too: a structure slot's header, the positions' views.
#[cfg(victory_dxc_metal)]
fn replacement_arguments_with(layout: &crate::pipeline::layout::Layout, user: &[(usize, u32)], views: &[(bool, u32, u64)]) -> Vec<u8> {
    use victory_shader::emit::root::ParamKind;
    let (tables, shifts) = crate::shader_replace::lists().expect("the table lists and the shifts");
    let mut arguments = Vec::new();
    for p in &layout.root.params {
        match p.kind {
            ParamKind::Constants { dwords } => {
                let mut values = vec![0u32; dwords as usize];
                for &(index, value) in user {
                    values[index] = value;
                }
                arguments.extend(values.iter().flat_map(|v| v.to_le_bytes()));
            }
            ParamKind::Srv | ParamKind::Uav | ParamKind::Cbv => {
                arguments.resize(arguments.len().next_multiple_of(8), 0);
                let gpu = match (p.kind, p.register) {
                    (ParamKind::Srv, 252) => tables,
                    (ParamKind::Srv, 253) => shifts,
                    (ParamKind::Srv, r) => views.iter().find(|v| !v.0 && v.1 == u32::from(r)).map_or(0, |v| v.2),
                    (ParamKind::Uav, r) => views.iter().find(|v| v.0 && v.1 == u32::from(r)).map_or(0, |v| v.2),
                    _ => 0,
                };
                arguments.extend(gpu.to_le_bytes());
            }
        }
    }
    arguments
}

/// The loader's interface on Metal, without the game: a program written as the replacements
/// are (user data at `b0 space0`, the table lists at `t252 space1`, the shifts at `t253 space1`,
/// `ResourceDescriptorHeap[slot]`, the null slot) is given the interface the loader makes from
/// this port's translation (two tables), the root signature the pipeline makes from that, the
/// fixed lists and a real twin of a view heap, and reads a texture and a buffer at the title's
/// slots and nothing at the null slot. This is the roadmap's inference that a list in which
/// dword i holds i, and shifts of zero, make the replacements' look-up give the twin's slot.
#[cfg(victory_dxc_metal)]
#[test]
fn a_program_bound_as_a_replacement_reads_its_views_through_the_lists() {
    use victory_shader::RootType;
    use victory_shader::emit::UserData;
    use victory_shader::emit::root::{Visibility, with_root_signature};
    let name = "a_program_bound_as_a_replacement_reads_its_views_through_the_lists";
    let Some(m) = bridge(name) else { return };
    let table = |index, slot| UserData { index, slot, root: RootType::Table, dword: 0 };
    let translation = translation_for_replacement(vec![table(4, 0), table(5, 1)]);
    let host = crate::shader_replace::replaced_for_test(&translation, REPLACE, Some(6)).expect("the loader takes it");
    assert_eq!(host.root_srvs, [crate::shader_replace::SLOT_TABLES, crate::shader_replace::SLOT_SHIFTS]);
    assert_eq!(host.user_data_dwords(), 8);
    let layout = crate::pipeline::layout::layout(&[(&host, Visibility::All)], true, true);
    let container = with_root_signature(&host.dxil, &layout.root.for_stage(Visibility::All).serialize()).expect("container");
    let pipeline = match m.compute_pipeline(&container) {
        Ok(p) => p,
        Err(e) if e.contains("VICTORY_MSC_LIB") => {
            println!("SKIPPED {name}: {e}");
            return;
        }
        Err(e) => panic!("pipeline: {e}"),
    };
    assert_eq!(pipeline.threads, [64, 1, 1]);
    // The view heap's twin as a title's heap of 2^17 slots has it: 2^21 entries, null but ours.
    let twin = crate::descriptor::metal::MetalHeap::new(false, 1 << 17).expect("a view heap's twin");
    let samplers = crate::descriptor::metal::MetalHeap::new(true, 16).expect("a sampler heap's twin");
    // A 4x4 texture whose texel k holds k + 0.5.
    const RGBA32_FLOAT: u64 = 125;
    let texture = m
        .texture(TextureArgs { kind: 2, format: RGBA32_FLOAT, width: 4, height: 4, usage: 1, storage: 0, ..Default::default() })
        .expect("texture");
    let mut texels = [0f32; 64];
    for k in 0..16 {
        texels[4 * k] = k as f32 + 0.5;
    }
    m.texture_region(texture.handle, true, (4, 4), texels.as_mut_ptr().cast(), 64);
    let data = Memory::new(1 << 20);
    let wd = m.wrap(data.at, data.len).unwrap();
    let words = data.words();
    for i in 0..64 {
        words[0x8000 / 4 + i] = 7 * i as u32 + 3;
    }
    // Table 0 starts at the title's slot 1000 and table 1 at slot 70,000: the texture at table 0
    // +0x20, the buffer read at table 0 +0x40, the buffer written at table 1 +0x0.
    const TABLE0: usize = 1000;
    const TABLE1: usize = 70_000;
    let entry = |gpu, view, metadata| crate::descriptor::metal::Entry { gpu, view, metadata };
    twin.set_for_test(TABLE0 + 1, entry(0, texture.resource_id, 0));
    twin.set_for_test(TABLE0 + 2, entry(wd.gpu + 0x8000, 0, 256));
    twin.set_for_test(TABLE1, entry(wd.gpu + 0x2000, 0, 1024));
    // A table's dword is its byte offset in the title's heap, 32 bytes a descriptor
    // (`list::metal`, `user_value`); the first group as the list fills it.
    let group_base = crate::shader_replace::host_word(crate::shader_replace::USER_GROUP_BASE).expect("the replacements' word");
    let arguments = replacement_arguments(&layout, &[(4, TABLE0 as u32 * 32), (5, TABLE1 as u32 * 32), (6, group_base)]);
    let mut s = Stream::default();
    s.dispatch(pipeline.handle, pipeline.threads, (twin.handle(), samplers.handle()), &arguments, [1, 1, 1]);
    let serial = m.submit(&mut s).expect("submit");
    assert!(m.wait(serial, Duration::from_secs(5)) >= serial, "the GPU did not finish");
    assert_eq!(m.errors(), 0);
    for i in 0..64u32 {
        let texel = ((i & 3) + 4 * ((i >> 2) & 3)) as f32 + 0.5;
        let at = 0x2000 / 4 + 4 * i as usize;
        assert_eq!(words[at..at + 4], [texel.to_bits(), 7 * i + 3, 0, 0], "thread {i}: texel, buffer dword, null slot, group");
    }
    for h in [wd.handle, texture.handle, pipeline.handle] {
        m.release(h);
    }
}

/// The roadmap's Stage 3: a bottom level built to allow updates and compaction is refitted after
/// its vertices moved and the moved triangles are hit; the title's compacting copy of it is a
/// smaller Metal structure of its own that traces the same; and structures ended (as a free
/// ends them) while a submission that traces them is in flight, and kept by it as a list's segment keeps
/// them, do not fault.
#[test]
fn a_refit_moves_the_hits_a_compacted_copy_traces_the_same_and_an_end_in_flight_is_safe() {
    use crate::rt::{Described, Geometry, Job};
    let name = "a_refit_moves_the_hits_a_compacted_copy_traces_the_same_and_an_end_in_flight_is_safe";
    let Some(m) = bridge(name) else { return };
    rt::switches_for_test(7);
    let memory = Memory::new(1 << 20);
    memory::wrap(memory.at as usize, memory.len);
    let base = memory.at as u64;
    // A grid of 32x32 squares over `side` x `side` from the origin, at z 0.
    const GRID: usize = 32;
    let (vb, ib) = (0x1000usize, 0x8000usize);
    let place = |side: f32| {
        for j in 0..=GRID {
            for i in 0..=GRID {
                let at = vb / 4 + 3 * (j * (GRID + 1) + i);
                for (k, c) in [side * i as f32 / GRID as f32, side * j as f32 / GRID as f32, 0.0].iter().enumerate() {
                    memory.words()[at + k] = c.to_bits();
                }
            }
        }
    };
    place(1.0);
    let mut indices = Vec::new();
    for j in 0..GRID {
        for i in 0..GRID {
            let a = (j * (GRID + 1) + i) as u16;
            let row = (GRID + 1) as u16;
            indices.extend([a, a + 1, a + row, a + 1, a + row + 1, a + row]);
        }
    }
    for (k, i) in indices.iter().enumerate() {
        memory.bytes()[ib + 2 * k..ib + 2 * k + 2].copy_from_slice(&i.to_le_bytes());
    }
    let vertices = ((GRID + 1) * (GRID + 1)) as u32;
    let (bottom, top, copy, top_of_copy) = (base + 0xD_0000, base + 0xD_1000, base + 0xD_2000, base + 0xD_3000);
    // D3D12's flags: 1 allows updates, 2 compaction, 0x20 is an update.
    let grid = |flags: u32| Job {
        dest: bottom,
        top: false,
        flags,
        count: 1,
        geometries: vec![Geometry {
            described: Described { flags: 1, index_format: 57, vertex_format: 6, transform: 0, indices: indices.len() as u32, vertices, ib: base + ib as u64, vb: base + vb as u64, stride: 12, swap: false },
            vertex_len: 12 * u64::from(vertices),
            index_len: 2 * indices.len() as u64,
            transform: None,
        }],
        instances: Vec::new(),
    };
    let over = |dest: u64, names: u64| {
        let mut d = [0u32; 16];
        for (k, f) in [1.0f32, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0].iter().enumerate() {
            d[k] = f.to_bits();
        }
        d[12] = 0x77 | 0xFF << 24;
        d[14] = names as u32;
        d[15] = (names >> 32) as u32;
        Job { dest, top: true, flags: 0, count: 1, geometries: Vec::new(), instances: vec![d] }
    };
    let counts = m.new_buffer(1 << 16).expect("a buffer");
    // The view's rays: 256x256 straight down over the square from -0.5 to 1.5: a quarter meet the unit square.
    let trace = |s: &mut Stream, of: u64| {
        // SAFETY: the buffer's own first two dwords; no GPU work is on it.
        unsafe { (counts.cpu as *mut u32).write_bytes(0, 2) };
        s.rt_view(rt::structure(of).expect("a top level").object.handle, Some((counts.handle, 0)), [256, 256], [0.5, 0.5, 1.0, 10.0, -1.0, 1.0]);
    };
    let run = |s: &mut Stream| -> u32 {
        let serial = m.submit(s).expect("submit");
        assert!(m.wait(serial, Duration::from_secs(20)) >= serial, "the GPU did not finish");
        assert_eq!(m.errors(), 0);
        *s = Stream::default();
        // SAFETY: as above; the GPU is done.
        unsafe { (counts.cpu as *const u32).read_volatile() }
    };
    let near = |got: u32, want: u32| got.abs_diff(want) <= 600;
    let before = rt::stage3();
    // Built in full, to allow updates and compaction.
    let mut s = Stream::default();
    let (mut kept, _pins) = memory::collecting(|| {
        let mut kept = rt::record_jobs(m, &mut s, vec![grid(3)], false);
        kept.extend(rt::record_jobs(m, &mut s, vec![over(top, bottom)], false));
        kept
    });
    trace(&mut s, top);
    let whole = run(&mut s);
    assert!(near(whole, 65536 / 4), "the unit square: {whole} hits");
    let first = rt::structure(bottom).expect("the bottom level").object.handle;
    // The vertices move (the square is now half as wide): an update is a refit of the same object.
    place(0.5);
    let (more, _pins) = memory::collecting(|| {
        let mut kept = rt::record_jobs(m, &mut s, vec![grid(3 | 0x20)], false);
        kept.extend(rt::record_jobs(m, &mut s, vec![over(top, bottom)], false));
        kept
    });
    kept.extend(more);
    trace(&mut s, top);
    let moved = run(&mut s);
    assert!(near(moved, 65536 / 16), "the square at half its side after the refit: {moved} hits");
    let after = rt::stage3();
    assert_eq!((after[0] - before[0], rt::structure(bottom).expect("it").object.handle), (1, first), "one refit, where the structure stood");
    // The title's compacting copy: a structure of its own, smaller, that traces the same.
    let source_size = rt::structure(bottom).expect("it").object.size;
    let made = rt::copy_into(m, &mut s, copy, bottom, true);
    assert_eq!(made.len(), 2, "the copy and its source are the list's to keep");
    kept.extend(made);
    let copied = rt::structure(copy).expect("the copy");
    assert!(copied.object.handle != first && copied.object.size < source_size, "compacted: {} bytes of {source_size}", copied.object.size);
    kept.extend(rt::record_jobs(m, &mut s, vec![over(top_of_copy, copy)], false));
    trace(&mut s, top_of_copy);
    let through_copy = run(&mut s);
    assert_eq!(through_copy, moved, "the compacted copy traces as its source");
    let after = rt::stage3();
    assert_eq!((after[2] - before[2], after[3] - before[3]), (1, 1), "one copy, compacted");
    println!("{name}: {whole} hits, {moved} after the refit, {through_copy} through the compacted copy of {} bytes for {source_size}", copied.object.size);
    drop(copied);
    // Ended while a submission that traces them is in flight: nothing faults, and the trace is whole.
    trace(&mut s, top_of_copy);
    let serial = m.submit(&mut s).expect("submit");
    assert_eq!(rt::end_for_test(base + 0xD_0000, base + 0xD_4000), 4, "the four structures end");
    assert!(m.wait(serial, Duration::from_secs(20)) >= serial, "the GPU did not finish");
    assert_eq!(m.errors(), 0);
    // What the submission names is the list's to keep until it has run, as a segment keeps it in the game.
    drop(kept);
    // SAFETY: as above.
    assert_eq!(unsafe { (counts.cpu as *const u32).read_volatile() }, moved);
    rt::switches_for_test(0);
    memory::unwrap(memory.at as usize, 0);
    m.release(counts.handle);
}

/// replace-rt-test.hlsl: a program that traces as one of the tracing replacements does.
#[cfg(victory_dxc_metal)]
const REPLACE_RT: &[u8] = include_bytes!(concat!(env!("OUT_DIR"), "/metal-replace-rt.dxil"));

/// The roadmap's Stage 5: a program bound as a tracing replacement is (a structure view declared at
/// `t248 space1`, the loader's interface, the pipeline's root signature) traces the Metal top level
/// `rt::record_jobs` built at the address its view names, through the header `rt::traced` gives for
/// the slot: the rays that hit, the hit instances' IDs and their contributions are a CPU loop's, and so
/// are the hit's geometry index (a geometry with no triangle keeps its place), primitive index and
/// instance index; a geometry that is not opaque comes as a candidate and an opaque one does not; an
/// instance without the query's mask bit is not hit, and D3D12's facing holds (the square's corners
/// run counterclockwise seen from the rays' origin with x right and y up: a front face). A view
/// that names nothing, or an address nothing is built at, gets the empty top level and no ray hits.
#[cfg(victory_dxc_metal)]
#[test]
fn a_replacements_query_traces_the_top_level_its_structure_view_names() {
    use crate::rt::{Described, Geometry, Job};
    use victory_shader::RootType;
    use victory_shader::emit::UserData;
    use victory_shader::emit::root::{Visibility, with_root_signature};
    let name = "a_replacements_query_traces_the_top_level_its_structure_view_names";
    let Some(m) = bridge(name) else { return };
    assert!(rt::positions_for_test(64), "the positions' pool");
    let translation = translation_for_replacement(vec![UserData { index: 4, slot: 0, root: RootType::Table, dword: 0 }]);
    let host = crate::shader_replace::replaced_with_views_for_test(&translation, REPLACE_RT, Some(5), "0 0 8 positions\n").expect("the loader takes it");
    assert_eq!(host.root_srvs, [crate::shader_replace::SLOT_TABLES, crate::shader_replace::SLOT_SHIFTS, crate::shader_replace::SLOT_RTAS]);
    assert_eq!(host.root_uavs, [248, 254, 252], "the instance array, the pool and the counters");
    assert_eq!(crate::shader_replace::structure_view(&host, crate::shader_replace::SLOT_RTAS), Some((0, 8)));
    let layout = crate::pipeline::layout::layout(&[(&host, Visibility::All)], true, true);
    let container = with_root_signature(&host.dxil, &layout.root.for_stage(Visibility::All).serialize()).expect("container");
    let pipeline = match m.compute_pipeline(&container) {
        Ok(p) => p,
        Err(e) if e.contains("VICTORY_MSC_LIB") => {
            println!("SKIPPED {name}: {e}");
            return;
        }
        Err(e) => panic!("pipeline: {e}"),
    };
    // The scene, in memory wrapped as the title's is: a bottom level of three geometries: a unit square at z 0 of
    // two triangles, opaque; one with no triangle; and beside the first, from x 1 to 1.5, a rectangle that is not
    // opaque, its own vertices and the same indices.
    let memory = Memory::new(1 << 20);
    memory::wrap(memory.at as usize, memory.len);
    let base = memory.at as u64;
    let (vb, ib) = (0x1000usize, 0x2000usize);
    let corners: [[f32; 3]; 4] = [[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [1.0, 1.0, 0.0], [0.0, 1.0, 0.0]];
    for (k, c) in corners.iter().flatten().enumerate() {
        memory.words()[vb / 4 + k] = c.to_bits();
    }
    for (k, i) in [0u16, 1, 2, 0, 2, 3].iter().enumerate() {
        memory.bytes()[ib + 2 * k..ib + 2 * k + 2].copy_from_slice(&i.to_le_bytes());
    }
    let vb2 = 0x1800usize;
    let beside: [[f32; 3]; 4] = [[1.0, 0.0, 0.0], [1.5, 0.0, 0.0], [1.5, 1.0, 0.0], [1.0, 1.0, 0.0]];
    for (k, c) in beside.iter().flatten().enumerate() {
        memory.words()[vb2 / 4 + k] = c.to_bits();
    }
    let (bottom, top, nothing) = (base + 0xE_0000, base + 0xE_1000, base + 0xE_2000);
    let four = |flags: u32, vb: usize| Geometry {
        described: Described { flags, index_format: 57, vertex_format: 6, transform: 0, indices: 6, vertices: 4, ib: base + ib as u64, vb: base + vb as u64, stride: 12, swap: false },
        vertex_len: 48,
        index_len: 12,
        transform: None,
    };
    let none = Geometry { described: Described { flags: 1, index_format: 57, vertex_format: 6, transform: 0, indices: 0, vertices: 0, ib: 0, vb: 0, stride: 12, swap: false }, vertex_len: 0, index_len: 0, transform: None };
    let geometries = vec![four(1, vb), none, four(0, vb2)];
    // (scale, x, y, z, ID, mask, contribution): the third is over everything and lacks the query's mask bit (6).
    let placed: [(f32, f32, f32, f32, u32, u32, u32); 3] = [(1.0, 0.0, 0.0, 0.0, 0x11, 0xFF, 7), (0.5, 2.0, 0.0, 1.0, 0x22, 0x40, 14), (10.0, -3.0, -3.0, 5.0, 0x33, 0xBF, 21)];
    let instances = placed
        .iter()
        .map(|&(s, x, y, z, id, mask, contribution)| {
            let mut d = [0u32; 16];
            for (k, f) in [s, 0.0, 0.0, x, 0.0, s, 0.0, y, 0.0, 0.0, 1.0, z].iter().enumerate() {
                d[k] = f.to_bits();
            }
            d[12] = id | mask << 24;
            d[13] = contribution;
            d[14] = bottom as u32;
            d[15] = (bottom >> 32) as u32;
            d
        })
        .collect();
    let mut s = Stream::default();
    let (kept, _pins) = memory::collecting(|| {
        let mut kept = rt::record_jobs(m, &mut s, vec![Job { dest: bottom, top: false, flags: 0, count: 3, geometries, instances: Vec::new() }], false);
        kept.extend(rt::record_jobs(m, &mut s, vec![Job { dest: top, top: true, flags: 0, count: 3, geometries: Vec::new(), instances }], false));
        kept
    });
    let twin = crate::descriptor::metal::MetalHeap::new(false, 1 << 12).expect("a view heap's twin");
    let samplers = crate::descriptor::metal::MetalHeap::new(true, 16).expect("a sampler heap's twin");
    const TABLE: usize = 500;
    const OUT: usize = 0x8000;
    let place = memory::translate(base + OUT as u64, 16384).expect("the output's place");
    twin.set_for_test(TABLE, crate::descriptor::metal::Entry { gpu: place.gpu, view: 0, metadata: 16384 });
    let (pool, _counts) = rt::positions_views().expect("the pool's address");
    let group_base = crate::shader_replace::host_word(crate::shader_replace::USER_GROUP_BASE).expect("the replacements' word");
    let mut run = |title: Option<u64>, built: bool| -> Vec<[u32; 12]> {
        let (header, array, held) = rt::traced(title, 0).expect("a header for the slot");
        assert_eq!(held.is_some(), built, "the list keeps a built top level, and nothing for the empty one");
        let arguments = replacement_arguments_with(&layout, &[(4, TABLE as u32 * 32), (5, group_base)], &[(false, u32::from(crate::shader_replace::SLOT_RTAS), header), (true, 248, array), (true, 254, pool)]);
        memory.bytes()[OUT..OUT + 16384].fill(0xEE);
        s.dispatch(pipeline.handle, pipeline.threads, (twin.handle(), samplers.handle()), &arguments, [4, 1, 1]);
        let serial = m.submit(&mut s).expect("submit");
        assert!(m.wait(serial, Duration::from_secs(20)) >= serial, "the GPU did not finish");
        assert_eq!(m.errors(), 0);
        s = Stream::default();
        memory.words()[OUT / 4..OUT / 4 + 4096].chunks_exact(16).map(|c| std::array::from_fn(|k| c[k])).collect()
    };
    let got = run(Some(top), true);
    let mut hits = 0;
    for (i, g) in got.iter().enumerate() {
        let x = -0.5 + ((i & 15) as f32 + 0.5) * 3.5 / 16.0;
        let y = -0.5 + ((i >> 4) as f32 + 0.5) * 2.0 / 16.0;
        // The second instance is above the first's plane and beside it; the third would cover both.
        // In an instance's own space (u, v): the square is geometry 0 over u 0 to 1, the rectangle geometry 2 over
        // u 1 to 1.5; a triangle's primitive index is its place among its geometry's: 0 below its diagonal.
        // The last four: the hit triangle in the bottom level's copy of its positions: its first corner's x, its
        // second's y, its third's x (the indices are 0 1 2 and 0 2 3 of the four corners).
        let f = f32::to_bits;
        let local = |u: f32, v: f32, id: u32, contribution: u32, instance: u32| -> Option<[u32; 12]> {
            if !(v > 0.0 && v < 1.0) {
                None
            } else if u > 0.0 && u < 1.0 {
                let upper = v > u;
                Some([1, id, contribution, 2, 0, u32::from(upper), instance, 0x100, 1, f(0.0), f(if upper { 1.0 } else { 0.0 }), f(if upper { 0.0 } else { 1.0 })])
            } else if u > 1.0 && u < 1.5 {
                let upper = v > 2.0 * (u - 1.0);
                Some([1, id, contribution, 2, 2, u32::from(upper), instance, 0x101, 1, f(1.0), f(if upper { 1.0 } else { 0.0 }), f(if upper { 1.0 } else { 1.5 })])
            } else {
                None
            }
        };
        let want = local(x, y, 0x11, 7, 0).or_else(|| local((x - 2.0) / 0.5, y / 0.5, 0x22, 14, 1)).unwrap_or([0; 12]);
        hits += want[0];
        assert_eq!(
            *g, want,
            "ray {i} at ({x}, {y}): hit, instance ID, contribution, bit 0 hit with front faces culled and bit 1 with back faces, geometry, primitive, instance index, candidates and bit 8 a hit after them; a copy of positions, and three numbers of the hit triangle's corners in it"
        );
    }
    assert!(hits > 30, "the scene: {hits} hits");
    println!("{name}: {hits} of 256 rays hit, IDs and contributions as placed; front faces as D3D12 has them");
    for (title, what) in [(None, "no view"), (Some(nothing), "an address nothing is built at"), (Some(bottom), "a bottom level's address")] {
        assert!(run(title, false).iter().all(|g| *g == [0; 12]), "{what}: the empty top level, no ray hits");
    }
    drop(kept);
    memory::unwrap(memory.at as usize, 0);
    m.release(pipeline.handle);
}

/// replace-typed-test.hlsl: a typed view read through a handle typed `RWBuffer<float4>`, as the
/// replacements read one.
#[cfg(victory_dxc_metal)]
const REPLACE_TYPED: &[u8] = include_bytes!(concat!(env!("OUT_DIR"), "/metal-replace-typed.dxil"));

/// What the words of a typed view are through a replacement's `RWBuffer<float4>` handle: `format`
/// is the Metal pixel format of the view's texture buffer (one 32-bit channel). The words read
/// (thread i's is dword i of the result) and the words stored (each read word plus one), or
/// `None` where the test cannot run.
#[cfg(victory_dxc_metal)]
fn words_through_a_float_handle(name: &str, format: u64, words_in: &[u32; 64]) -> Option<([u32; 64], [u32; 64])> {
    use victory_shader::RootType;
    use victory_shader::emit::UserData;
    use victory_shader::emit::root::{Visibility, with_root_signature};
    let m = bridge(name)?;
    let translation = translation_for_replacement(vec![UserData { index: 4, slot: 0, root: RootType::Table, dword: 0 }]);
    let host = crate::shader_replace::replaced_for_test(&translation, REPLACE_TYPED, Some(5)).expect("the loader takes it");
    let layout = crate::pipeline::layout::layout(&[(&host, Visibility::All)], true, true);
    let container = with_root_signature(&host.dxil, &layout.root.for_stage(Visibility::All).serialize()).expect("container");
    let pipeline = match m.compute_pipeline(&container) {
        Ok(p) => p,
        Err(e) if e.contains("VICTORY_MSC_LIB") => {
            println!("SKIPPED {name}: {e}");
            return None;
        }
        Err(e) => panic!("pipeline: {e}"),
    };
    let twin = crate::descriptor::metal::MetalHeap::new(false, 1 << 12).expect("a view heap's twin");
    let samplers = crate::descriptor::metal::MetalHeap::new(true, 16).expect("a sampler heap's twin");
    let data = Memory::new(1 << 20);
    let wd = m.wrap(data.at, data.len).unwrap();
    let words = data.words();
    words[..64].copy_from_slice(words_in);
    // The typed view: 128 texels of one 32-bit channel from the memory's start.
    let view = m.buffer_view(wd.handle, 0, 128, format, 4).expect("a texture buffer");
    const TABLE: usize = 2000;
    let entry = |gpu, view, metadata| crate::descriptor::metal::Entry { gpu, view, metadata };
    twin.set_for_test(TABLE, entry(wd.gpu, view.resource_id, 512));
    twin.set_for_test(TABLE + 1, entry(wd.gpu + 0x8000, 0, 256));
    let arguments = replacement_arguments(&layout, &[(4, TABLE as u32 * 32)]);
    let mut s = Stream::default();
    s.dispatch(pipeline.handle, pipeline.threads, (twin.handle(), samplers.handle()), &arguments, [1, 1, 1]);
    let serial = m.submit(&mut s).expect("submit");
    assert!(m.wait(serial, Duration::from_secs(5)) >= serial, "the GPU did not finish");
    assert_eq!(m.errors(), 0);
    let read: [u32; 64] = words[0x8000 / 4..0x8000 / 4 + 64].try_into().unwrap();
    let stored: [u32; 64] = words[64..128].try_into().unwrap();
    for h in [view.handle, wd.handle, pipeline.handle] {
        m.release(h);
    }
    Some((read, stored))
}

/// The hazard of the roadmap's section 2.5 ("typed views are made as the translation reads
/// them"), measured: the replacements type a handle `RWBuffer<float4>` and take a word as the
/// bits of x, and a host could make the view to match. Here the twin's texture buffer has the
/// title's format, not the handle's. Through a view of a float format the words pass both ways, small integers
/// (denormals as floats) and NaN patterns among them.
#[cfg(victory_dxc_metal)]
#[test]
fn a_float_typed_view_passes_a_replacements_words_through_a_float_handle() {
    let name = "a_float_typed_view_passes_a_replacements_words_through_a_float_handle";
    let words: [u32; 64] = std::array::from_fn(replacement_word);
    let Some((read, stored)) = words_through_a_float_handle(name, format::mtl::R32_FLOAT, &words) else { return };
    assert_eq!(read, words, "the words read");
    assert_eq!(stored, words.map(|w| w.wrapping_add(1)), "the words stored");
}

/// The same through a view of an integer format, which is what the title gives its ray tile sort
/// for its two lists (their view-stride dwords are 0x80000004 in the game): the words pass both
/// ways here too. Metal does not promise it (the handle's type and the texture's differ); it is
/// what an M5 Pro does, and what the replacement file needs of a host that does not remake the view.
#[cfg(victory_dxc_metal)]
#[test]
fn an_integer_typed_view_passes_a_replacements_words_through_a_float_handle() {
    let name = "an_integer_typed_view_passes_a_replacements_words_through_a_float_handle";
    let words: [u32; 64] = std::array::from_fn(replacement_word);
    let Some((read, stored)) = words_through_a_float_handle(name, format::mtl::R32_UINT, &words) else { return };
    assert_eq!(read, words, "the words read");
    assert_eq!(stored, words.map(|w| w.wrapping_add(1)), "the words stored");
}

/// Words a sort's lists may hold: small integers, large ones, and patterns that are NaNs as floats.
#[cfg(victory_dxc_metal)]
fn replacement_word(i: usize) -> u32 {
    let i = i as u32;
    [3 * i + 1, 0x7fc0_0001 + i, 0xdead_bee0 + i, 0x8000_0000 | i][i as usize % 4]
}

/// Every replacement shader the build compiled (`target/shader-replace`, from
/// `shaders/replace/`) is read by the loader, given a root signature of the shape the
/// replacements' interface has, made from its own bindings, and converted; the compute ones are made Metal
/// pipelines. Skips without the folder (a build without the helper DXC) or the bridge. The two
/// pixel programs are read and wrapped but not converted here: a render pipeline needs the
/// vertex stage they are drawn with.
#[test]
fn every_compiled_replacement_is_read_wrapped_and_made_a_pipeline() {
    use victory_shader::emit::root::{Visibility, with_root_signature};
    let name = "every_compiled_replacement_is_read_wrapped_and_made_a_pipeline";
    let Some(m) = bridge(name) else { return };
    // Tests run in the crate's folder.
    let dir = std::path::Path::new("../../target/shader-replace");
    let Ok(entries) = std::fs::read_dir(dir) else {
        println!("SKIPPED {name}: no target/shader-replace (a build with VICTORY_HELPER_DXC compiles it)");
        return;
    };
    let mut paths: Vec<_> = entries.flatten().map(|e| e.path()).filter(|p| p.extension().is_some_and(|e| e == "dxil")).collect();
    paths.sort();
    let sources = std::fs::read_dir("../../shaders/replace")
        .map(|d| d.flatten().filter(|e| e.path().extension().is_some_and(|x| x == "hlsl")).count())
        .unwrap_or(0);
    assert_eq!(paths.len(), sources, "a compiled container for each source of shaders/replace");
    let started = Instant::now();
    let (mut compute, mut pixel, mut structures) = (0, 0, 0);
    for path in &paths {
        let (host, stage) = crate::shader_replace::standalone_for_test(path).unwrap_or_else(|e| panic!("{}: {e}", path.display()));
        let is_compute = stage == "compute";
        let visibility = if is_compute { Visibility::All } else { Visibility::Pixel };
        let layout = crate::pipeline::layout::layout(&[(&host, visibility)], is_compute, true);
        let container = with_root_signature(&host.dxil, &layout.root.for_stage(visibility).serialize())
            .unwrap_or_else(|e| panic!("{}: {e}", path.display()));
        structures += usize::from(host.root_srvs.iter().any(|s| (248..252).contains(s)));
        if !is_compute {
            pixel += 1;
            continue;
        }
        match m.compute_pipeline(&container) {
            Ok(p) => m.release(p.handle),
            Err(e) if e.contains("VICTORY_MSC_LIB") => {
                println!("SKIPPED {name}: {e}");
                return;
            }
            Err(e) => panic!("{}: {e}", path.display()),
        }
        compute += 1;
    }
    println!(
        "{name}: {compute} compute replacements converted and made pipelines ({structures} files bind a structure), {pixel} pixel ones read and wrapped only, in {:.0} s",
        started.elapsed().as_secs_f32()
    );
    assert_eq!(m.errors(), 0);
}
