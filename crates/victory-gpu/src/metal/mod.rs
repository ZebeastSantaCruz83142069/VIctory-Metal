//! mac: the native Metal backend, `VICTORY_GPU=metal`.
//!
//! VIctory calls Metal directly through a Wine unix library ([`bridge`]),
//! bypassing D3D12/D3DMetal (`crate::host::host()` is `None`). Translated
//! DXIL shaders carry serialized RTS0 root signatures converted by Apple's
//! Metal shader converter (`libmetalirconverter`), title memory is wrapped
//! zero-copy via `MTLResidencySet` / shared `MTLHeap`s, and command lists
//! stream directly into Metal command buffers and `CAMetalLayer`.

pub(crate) mod bridge;
pub(crate) mod fault_scan;
pub(crate) mod format;
pub(crate) mod gamemv;
pub(crate) mod governor;
pub(crate) mod memory;
pub(crate) mod mipcard;
pub(crate) mod pages;
pub(crate) mod poolheap;
pub(crate) mod queue;
// `VICTORY_METAL_RT`: Metal acceleration structures beside the console's.
pub(crate) mod rt;
pub(crate) mod stream;
pub(crate) mod texture;
#[cfg(test)]
mod tests;

use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Mutex, OnceLock};
use std::time::{Duration, Instant};

#[cfg(all(test, victory_dxc_metal))]
use bridge::RegionArgs;
use bridge::{
    Bridge, Call, InitArgs, LayerArgs, NewBufferArgs, PanelArgs, PipelineArgs, PresentArgs, ReleaseArgs, SubmitArgs,
    WaitArgs, ResidentArgs, WrapArgs,
};
pub(crate) use bridge::{DepthArgs, SamplerArgs, TextureArgs, VertexInput, ViewArgs, blend_word};
pub(crate) use stream::{Handle, Stream};

/// Whether `VICTORY_GPU=metal` asks for this backend (read once).
pub(crate) fn on() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| {
        let on = std::env::var("VICTORY_GPU").is_ok_and(|v| v.eq_ignore_ascii_case("metal"));
        if on {
            tracing::info!("VICTORY_GPU=metal: native Metal backend enabled (D3D12 host disabled)");
        }
        on
    })
}

/// The Metal device behind the bridge.
pub(crate) struct Metal {
    bridge: Bridge,
    presenting: Mutex<Presenting>,
}

static METAL: OnceLock<Option<Metal>> = OnceLock::new();

/// The Metal backend if it has been made already (input's mouse look asks without making it).
pub(crate) fn made() -> Option<&'static Metal> {
    METAL.get()?.as_ref()
}

/// The Metal backend, made on first use; `None` when the bridge or the
/// device is missing (said once, with why).
pub(crate) fn metal() -> Option<&'static Metal> {
    METAL
        .get_or_init(|| match make() {
            Ok(metal) => Some(metal),
            Err(e) => {
                tracing::error!("VICTORY_GPU=metal: no Metal backend: {e}");
                None
            }
        })
        .as_ref()
}

/// Words the library writes: the last serial the GPU finished, and how many
/// command buffers ended in an error.
static COMPLETED: AtomicU64 = AtomicU64::new(0);
static ERRORS: AtomicU64 = AtomicU64::new(0);
/// The GPU's time running command buffers, summed (ns; the library adds).
static GPU_NS: AtomicU64 = AtomicU64::new(0);

fn make() -> Result<Metal, String> {
    let bridge = Bridge::load()?;
    let mut init = InitArgs {
        abi: bridge::ABI,
        ok: 0,
        completion: COMPLETED.as_ptr() as u64,
        errors: ERRORS.as_ptr() as u64,
        gpu_ns: GPU_NS.as_ptr() as u64,
        max_buffer: 0,
        working_set: 0,
        unified: 0,
        max_samplers: 0,
        name: [0; 64],
        err: [0; 128],
    };
    // SAFETY: the entry's struct.
    unsafe { bridge.call(Call::Init, &mut init) };
    if init.ok == 0 {
        return Err(bridge::text(&init.err));
    }
    // The cost of one call into the library, for the rule of one call per
    // submission, present or batch and never one per draw.
    let calls = 10_000u32;
    let start = Instant::now();
    for _ in 0..calls {
        bridge.nop();
    }
    let call_ns = start.elapsed().as_nanos() as u64 / u64::from(calls);
    tracing::info!(
        device = bridge::text(&init.name),
        max_buffer_gib = init.max_buffer as f64 / f64::from(1u32 << 30),
        working_set_gib = init.working_set as f64 / f64::from(1u32 << 30),
        unified = init.unified != 0,
        argument_buffer_samplers = init.max_samplers,
        call_ns,
        "Metal device ready through the bridge"
    );
    crate::pipeline::note_skips();
    crate::pipeline::no_depth_write::note();
    crate::ambient::announce();
    crate::ray_skip::announce();
    crate::alpha_light::announce();
    crate::exposure_rate::announce();
    crate::texback::announce();
    fault_scan::start();
    Ok(Metal { bridge, presenting: Mutex::new(Presenting::default()) })
}

/// A compute pipeline: its handle and thread-group size.
#[derive(Clone, Copy, Debug)]
pub(crate) struct ComputePipeline {
    pub(crate) handle: Handle,
    pub(crate) threads: [u64; 3],
}

/// A render pipeline: its handle and, for a mesh pipeline, its programs'
/// thread-group size.
#[derive(Clone, Copy, Debug)]
pub(crate) struct RenderPipeline {
    pub(crate) handle: Handle,
    pub(crate) threads: [u64; 3],
}

/// The programs before a render pipeline's fragment program.
#[derive(Clone, Copy, Debug)]
pub(crate) enum Program<'a> {
    Vertex(&'a [u8]),
    Mesh(&'a [u8]),
    /// A vertex program feeding a geometry program (triangles in), through
    /// the shader converter's emulation; the pipeline's `threads` are its
    /// [`stream::GeometrySizes`].
    Geometry { vertex: &'a [u8], geometry: &'a [u8] },
}

/// What a render pipeline is made of besides its programs.
#[derive(Clone, Copy, Debug, Default)]
pub(crate) struct RenderTargets {
    /// `MTLPixelFormat` per target (0: none), depth and stencil formats.
    pub(crate) colors: [u64; 8],
    pub(crate) depth: u64,
    pub(crate) stencil: u64,
    pub(crate) samples: u64,
    pub(crate) alpha_to_coverage: bool,
    /// [`blend_word`] per target.
    pub(crate) blend: [u64; 8],
    /// A vertex pipeline's `MTLPrimitiveTopologyClass`.
    pub(crate) topology: u64,
}

/// Memory wrapped as a Metal buffer: its handle and GPU address.
#[derive(Clone, Copy, Debug)]
pub(crate) struct Wrapped {
    pub(crate) handle: Handle,
    pub(crate) gpu: u64,
}

/// A shared, untracked Metal buffer allocated for backing physical pages.
#[derive(Clone, Copy, Debug)]
pub(crate) struct SharedBuffer {
    pub(crate) handle: Handle,
    pub(crate) gpu: u64,
    pub(crate) cpu: usize,
}

/// A texture or sampler: its handle and the resource id heap entries hold.
#[derive(Clone, Copy, Debug)]
pub(crate) struct Object {
    pub(crate) handle: Handle,
    pub(crate) resource_id: u64,
}

impl Metal {
    /// Wraps `len` bytes of our memory at `va` (both page-aligned) as a Metal
    /// buffer, with no copy; resident until released.
    pub(crate) fn wrap(&self, va: *const u8, len: usize) -> Option<Wrapped> {
        let mut a = WrapArgs { va: va as u64, len: len as u64, ..Default::default() };
        // SAFETY: the entry's struct; the memory is the caller's to share.
        unsafe { self.bridge.call(Call::Wrap, &mut a) };
        (a.ok != 0).then_some(Wrapped { handle: a.handle, gpu: a.gpu })
    }

    /// As [`Metal::wrap`], but the buffer is not resident: nothing the GPU
    /// does may reach it before [`Metal::make_resident`] and the submission
    /// after it. Its pages are not wired until then.
    pub(crate) fn wrap_deferred(&self, va: *const u8, len: usize) -> Option<Wrapped> {
        let mut a = WrapArgs { va: va as u64, len: len as u64, ok: 2, ..Default::default() };
        // SAFETY: the entry's struct; the memory is the caller's to share.
        unsafe { self.bridge.call(Call::Wrap, &mut a) };
        (a.ok != 0).then_some(Wrapped { handle: a.handle, gpu: a.gpu })
    }

    /// Makes a buffer of [`Metal::wrap_deferred`] resident, and returns
    /// when it is (the set committed and asked to be resident): work the
    /// GPU already has may reach it at once. One that is resident stays so.
    pub(crate) fn make_resident(&self, handle: Handle) {
        let mut a = ResidentArgs { handle };
        // SAFETY: the entry's struct; the handle is a live buffer's.
        unsafe { self.bridge.call(Call::Resident, &mut a) };
    }

    /// Allocates a shared, untracked Metal buffer of `len` zeroed bytes,
    /// resident until released (directly or via its owning heap).
    pub(crate) fn new_buffer(&self, len: usize) -> Option<SharedBuffer> {
        let mut a = NewBufferArgs { len: len as u64, ..Default::default() };
        // SAFETY: the entry's struct.
        unsafe { self.bridge.call(Call::NewBuffer, &mut a) };
        (a.ok != 0 && a.cpu != 0).then_some(SharedBuffer {
            handle: a.handle,
            gpu: a.gpu,
            cpu: a.cpu as usize,
        })
    }

    /// As [`Metal::new_buffer`], but the buffer is of its own (in no heap)
    /// and not resident: nothing the GPU does may reach it before
    /// [`Metal::make_resident`]. A page of it nothing writes does not exist
    /// until then (`VICTORY_METAL_ALIAS_LAZY`).
    pub(crate) fn new_buffer_deferred(&self, len: usize) -> Option<SharedBuffer> {
        let mut a = NewBufferArgs { len: len as u64, ok: 2, ..Default::default() };
        // SAFETY: the entry's struct.
        unsafe { self.bridge.call(Call::NewBuffer, &mut a) };
        (a.ok != 0 && a.cpu != 0).then_some(SharedBuffer {
            handle: a.handle,
            gpu: a.gpu,
            cpu: a.cpu as usize,
        })
    }

    /// `VICTORY_METAL_RT`: the device's sizes of the structures `descs` describe, written into
    /// them; false on a device with no ray tracing. One call for a title call's structures.
    pub(crate) fn structure_sizes(&self, descs: &mut [bridge::RtDesc]) -> bool {
        let mut a = bridge::StructureArgs { op: 0, count: descs.len() as u64, descs: descs.as_mut_ptr() as u64, ..Default::default() };
        // SAFETY: the entry's struct; the descriptions and the geometry words they name live
        // through the call.
        unsafe { self.bridge.call(Call::Structure, &mut a) };
        a.ok != 0
    }

    /// `VICTORY_METAL_RT`: a Metal acceleration structure of `size` bytes, resident until
    /// released; its resource ID is what an indirect instance names it by.
    pub(crate) fn structure(&self, size: u64) -> Option<Object> {
        let mut a = bridge::StructureArgs { op: 1, size, ..Default::default() };
        // SAFETY: the entry's struct.
        unsafe { self.bridge.call(Call::Structure, &mut a) };
        (a.ok != 0).then_some(Object { handle: a.handle, resource_id: a.resource_id })
    }

    /// Releases a handle the library handed out.
    pub(crate) fn release(&self, handle: Handle) {
        let mut a = ReleaseArgs { handle };
        // SAFETY: the entry's struct; the handle is no longer used.
        unsafe { self.bridge.call(Call::Release, &mut a) };
    }

    /// A compute pipeline from a DXIL container that carries its root
    /// signature.
    pub(crate) fn compute_pipeline(&self, dxil: &[u8]) -> Result<ComputePipeline, String> {
        self.title_compute_pipeline(dxil, false)
    }

    /// [`Self::compute_pipeline`] for a title pipeline: with `keep_checks`
    /// (`VICTORY_METAL_NOBOUNDS_SKIP` names one of its title shaders) it gets
    /// no twin without bounds checks.
    pub(crate) fn title_compute_pipeline(&self, dxil: &[u8], keep_checks: bool) -> Result<ComputePipeline, String> {
        let mut a = PipelineArgs {
            kind: if keep_checks { bridge::KEEP_BOUNDS_CHECKS } else { 0 },
            dxil: dxil.as_ptr() as u64,
            len: dxil.len() as u64,
            ok: 0,
            handle: 0,
            threads: [0; 3],
            convert_us: 0,
            build_us: 0,
            err: [0; 256],
        };
        // SAFETY: the entry's struct; `dxil` outlives the call.
        unsafe { self.bridge.call(Call::Pipeline, &mut a) };
        if a.ok == 0 {
            return Err(bridge::text(&a.err));
        }
        tracing::debug!(convert_us = a.convert_us, build_us = a.build_us, "metal: compute pipeline");
        Ok(ComputePipeline { handle: a.handle, threads: a.threads })
    }

    /// A render pipeline from a vertex (or, with `mesh`, a mesh) program and
    /// an optional fragment program, each a DXIL container that carries its
    /// own root signature.
    pub(crate) fn render_pipeline(
        &self,
        first: Program<'_>,
        fragment: Option<&[u8]>,
        targets: &RenderTargets,
        inputs: &[VertexInput],
        keep_bits: u64,
    ) -> Result<RenderPipeline, String> {
        let mut input = [VertexInput::default(); 16];
        for (to, from) in input.iter_mut().zip(inputs) {
            *to = *from;
        }
        let (kind, first, geometry) = match first {
            Program::Vertex(v) => (1, v, None),
            Program::Mesh(m) => (2, m, None),
            Program::Geometry { vertex, geometry } => (3, vertex, Some(geometry)),
        };
        let mesh = kind == 2;
        let mut a = bridge::GraphicsArgs {
            kind: kind | (keep_bits & (0xfu64 << 32)),
            first: first.as_ptr() as u64,
            first_len: first.len() as u64,
            geometry: geometry.map_or(0, |g| g.as_ptr() as u64),
            geometry_len: geometry.map_or(0, |g| g.len() as u64),
            fragment: fragment.map_or(0, |f| f.as_ptr() as u64),
            fragment_len: fragment.map_or(0, |f| f.len() as u64),
            colors: targets.colors,
            depth: targets.depth,
            stencil: targets.stencil,
            samples: targets.samples,
            alpha_to_coverage: u64::from(targets.alpha_to_coverage),
            topology: targets.topology,
            blend: targets.blend,
            inputs: inputs.len().min(16) as u64,
            input,
            ok: 0,
            handle: 0,
            threads: [0; 3],
            convert_us: 0,
            build_us: 0,
            err: [0; 256],
        };
        // SAFETY: the entry's struct; the containers outlive the call.
        unsafe { self.bridge.call(Call::Graphics, &mut a) };
        if a.ok == 0 {
            return Err(bridge::text(&a.err));
        }
        tracing::debug!(convert_us = a.convert_us, build_us = a.build_us, mesh, "metal: render pipeline");
        Ok(RenderPipeline { handle: a.handle, threads: a.threads })
    }

    /// A depth-stencil state.
    pub(crate) fn depth_state(&self, mut desc: DepthArgs) -> Option<Handle> {
        // SAFETY: the entry's struct.
        unsafe { self.bridge.call(Call::Depth, &mut desc) };
        (desc.ok != 0).then_some(desc.handle)
    }

    /// Encodes `stream` into one command buffer and commits it; the serial
    /// [`Metal::completed`] reaches when the GPU has finished it, or the
    /// word where decoding stopped.
    pub(crate) fn submit(&self, stream: &mut Stream) -> Result<u64, u64> {
        let words = stream.sealed();
        let mut a = SubmitArgs { stream: words.as_ptr() as u64, words: words.len() as u64, ..Default::default() };
        // SAFETY: the entry's struct; the stream and its argument bytes
        // outlive the call (the library copies arguments as it encodes).
        let began = Instant::now();
        unsafe { self.bridge.call(Call::Submit, &mut a) };
        SUBMIT_ALL_NS.fetch_add(began.elapsed().as_nanos() as u64, Ordering::Relaxed);
        if a.ok == 0 { Err(a.bad) } else { Ok(a.serial) }
    }

    /// [`Metal::submit`] of a stream sealed already ([`Stream::sealed`]),
    /// which nothing recorded into since.
    pub(crate) fn submit_words(&self, words: &[u64]) -> Result<u64, u64> {
        let mut a = SubmitArgs { stream: words.as_ptr() as u64, words: words.len() as u64, ..Default::default() };
        // SAFETY: the entry's struct; the words and the argument bytes they
        // point at outlive the call.
        let began = Instant::now();
        unsafe { self.bridge.call(Call::Submit, &mut a) };
        SUBMIT_ALL_NS.fetch_add(began.elapsed().as_nanos() as u64, Ordering::Relaxed);
        if a.ok == 0 { Err(a.bad) } else { Ok(a.serial) }
    }

    /// The last serial the GPU finished (one atomic load).
    pub(crate) fn completed(&self) -> u64 {
        COMPLETED.load(Ordering::Acquire)
    }

    /// Command buffers that ended in an error so far.
    pub(crate) fn errors(&self) -> u64 {
        ERRORS.load(Ordering::Relaxed)
    }

    /// Waits until the GPU has finished `serial` or `timeout` passed; the
    /// last serial finished.
    pub(crate) fn wait(&self, serial: u64, timeout: Duration) -> u64 {
        let mut a = WaitArgs { serial, timeout_ms: timeout.as_millis() as u64, done: 0 };
        // SAFETY: the entry's struct.
        unsafe { self.bridge.call(Call::Wait, &mut a) };
        a.done
    }

    /// A texture, resident until released.
    pub(crate) fn texture(&self, mut desc: TextureArgs) -> Option<Object> {
        // SAFETY: the entry's struct.
        unsafe { self.bridge.call(Call::Texture, &mut desc) };
        (desc.ok != 0).then_some(Object { handle: desc.handle, resource_id: desc.resource_id })
    }

    /// A view of a texture (another format, type, levels, slices or
    /// channel order).
    /// A typed buffer view: `width` texels of Metal pixel format `format`
    /// (`bytes` each) over buffer `buffer` from byte `offset` (16-byte
    /// aligned).
    pub(crate) fn buffer_view(&self, buffer: Handle, offset: u64, width: u64, format: u64, bytes: u64) -> Option<Object> {
        let mut a = bridge::BufferViewArgs { buffer, offset, width, format, bytes_per_texel: bytes, ..Default::default() };
        // SAFETY: the entry's struct.
        unsafe { self.bridge.call(Call::BufferView, &mut a) };
        (a.ok != 0).then_some(Object { handle: a.handle, resource_id: a.resource_id })
    }

    pub(crate) fn texture_view(&self, mut desc: ViewArgs) -> Option<Object> {
        // SAFETY: the entry's struct.
        unsafe { self.bridge.call(Call::View, &mut desc) };
        (desc.ok != 0).then_some(Object { handle: desc.handle, resource_id: desc.resource_id })
    }

    /// A sampler that heaps can hold.
    pub(crate) fn sampler(&self, mut desc: SamplerArgs) -> Option<Object> {
        // SAFETY: the entry's struct.
        unsafe { self.bridge.call(Call::Sampler, &mut desc) };
        (desc.ok != 0).then_some(Object { handle: desc.handle, resource_id: desc.resource_id })
    }

    /// Copies a 2D region of level 0, slice 0 of a shared texture from
    /// (`upload`) or into `memory`, rows `row_bytes` apart, on the CPU.
    #[cfg(all(test, victory_dxc_metal))]
    pub(crate) fn texture_region(&self, texture: Handle, upload: bool, size: (u32, u32), memory: *mut u8, row_bytes: usize) {
        let mut a = RegionArgs {
            texture,
            write: u64::from(upload),
            width: u64::from(size.0),
            height: u64::from(size.1),
            depth: 1,
            memory: memory as u64,
            row_bytes: row_bytes as u64,
            image_bytes: (row_bytes * size.1 as usize) as u64,
            ..Default::default()
        };
        // SAFETY: the entry's struct; `memory` holds the region's rows.
        unsafe { self.bridge.call(Call::Region, &mut a) };
    }
}

/// The window's layer and what presenting cost.
#[derive(Default)]
struct Presenting {
    /// The window, once it has a layer.
    window: Option<usize>,
    /// When the next try for a layer may come, after a failed one.
    retry: Option<Instant>,
    failures: u32,
    /// Since the last report: frames, CPU in our call, and the first frame's time.
    frames: u64,
    cpu_ns: u64,
    since: Option<Instant>,
    size: (u64, u64),
    /// mac: the last present, the longest frame since the last report, and
    /// each frame's time when `VICTORY_FRAME_TIMES` is set (for p95/p99 over
    /// a benchmark's frames, which 5 s means hide).
    last: Option<Instant>,
    longest_ns: u64,
    times_ms: Vec<f32>,
    /// The counters at the last present (`VICTORY_METAL_SLOW_FRAME_MS`).
    counters: Counters,
    /// Frames longer than [`hitch_ms`] since the last report, and what the
    /// pipelines made and the wraps counted at the frame before (for a long
    /// frame's line).
    hitches: u32,
    before: ([u64; 4], usize),
    /// At the frame before: the guard lock's waits (us), and the bridge's
    /// submit, the GPU's busy and the uploads' time (ns), all since the start.
    clocks: [u64; 4],
    /// The GPU's busy time since the start, summed from [`GPU_NS`] (which
    /// the frame line resets), and what that showed at the frame before.
    gpu_all: u64,
    gpu_seen: u64,
    /// Frames since the last report done with `VICTORY_METAL_CLEAN_VERIFY`'s fast checks.
    fast_verify_frames: u64,
}

/// Running sums whose growth over one frame the slow-frame line reports.
#[derive(Default, Clone, Copy)]
struct Counters {
    gpu_ns: u64,
    upload_ns: u64,
    wait_us: u64,
    pipelines: u64,
    wraps: u64,
}

impl Counters {
    fn now() -> Counters {
        Counters {
            gpu_ns: GPU_NS.load(Ordering::Relaxed),
            upload_ns: queue::upload_ns(),
            wait_us: crate::stream_times::waited_total_us(),
            pipelines: crate::pipeline::metal::made().iter().sum(),
            wraps: memory::wrap_epoch(),
        }
    }
}

/// mac: `VICTORY_METAL_SLOW_FRAME_MS=<ms>` (off by default): a line for each
/// frame that took at least that long, with what happened during it, in ns.
fn slow_frame_ns() -> Option<u64> {
    static SET: OnceLock<Option<u64>> = OnceLock::new();
    *SET.get_or_init(|| {
        let ms: u64 = std::env::var("VICTORY_METAL_SLOW_FRAME_MS").ok()?.trim().parse().ok()?;
        (ms > 0).then(|| ms.saturating_mul(1_000_000))
    })
}

/// mac: `VICTORY_FRAME_TIMES=1` adds every frame's time (present to present,
/// ms) to the frame line.
fn frame_times_on() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var("VICTORY_FRAME_TIMES").is_ok_and(|v| !matches!(v.trim(), "" | "0" | "off")))
}

/// mac, diagnostics: `VICTORY_METAL_HITCH_MS=<n>` (off unless set) writes a
/// line for every frame longer than `n` ms, with the pipelines made and the
/// memory wrapped during it, so that what stands near it in the log (a
/// shader translated, a texture made again, a storage burst) can be read
/// against it. The frame line always has the window's longest frame
/// (`worst_ms`), and with the switch the count of such frames (`hitches`).
/// The time in the bridge's submit calls, never reset: for a long frame's
/// line (`VICTORY_METAL_HITCH_MS`) to take the difference of.
static SUBMIT_ALL_NS: AtomicU64 = AtomicU64::new(0);

/// When the last frame was presented, in nanoseconds since [`epoch`] (0: none yet).
static LAST_PRESENT_NS: AtomicU64 = AtomicU64::new(0);

fn epoch() -> Instant {
    static EPOCH: std::sync::OnceLock<Instant> = std::sync::OnceLock::new();
    *EPOCH.get_or_init(Instant::now)
}

/// mac, diagnostics: `VICTORY_METAL_HITCH_STACKS=<n>` (off unless set; with
/// `VICTORY_METAL_HITCH_MS`) has `dump` called while a frame is overdue, at
/// most `n` times in a run: every thread's stack at the moment the title
/// stands still, which a line written after the frame cannot give. Only
/// where frames came at 12 a second or more before it (not while loading).
/// A stall observer (given the loader's `dump_stacks`) does the same for a
/// title that stops for good.
pub(crate) fn watch_hitches(dump: fn()) {
    let most: u32 = std::env::var("VICTORY_METAL_HITCH_STACKS").ok().and_then(|v| v.trim().parse().ok()).unwrap_or(0);
    let limit = hitch_ms();
    if limit == 0 {
        return;
    }
    let _ = std::thread::Builder::new().name("victory hitch watch".into()).spawn(move || {
        let (mut dumped, mut seen) = (0u32, 0u64);
        // A title that stops for good (with `VICTORY_METAL_HITCH_MS` alone):
        // the stacks once when no frame has come for `FROZEN_S` seconds and
        // once more `FROZEN_S` later, to tell threads that wait for each
        // other from ones that are slow; at most `FREEZES` such stops a run.
        const FROZEN_S: u64 = 5;
        const FREEZES: u32 = 2;
        let (mut freezes, mut frozen_at, mut frozen_dumps) = (0u32, 0u64, 0u64);
        loop {
            std::thread::sleep(Duration::from_millis(10));
            let last = LAST_PRESENT_NS.load(Ordering::Relaxed);
            let usual = FRAME_NS.load(Ordering::Relaxed);
            if last == 0 || usual == 0 || usual > 83_000_000 {
                continue;
            }
            let overdue = (epoch().elapsed().as_nanos() as u64).saturating_sub(last);
            if frozen_at != last {
                (frozen_at, frozen_dumps) = (last, 0);
            }
            if freezes < FREEZES && frozen_dumps < 2 && overdue >= (frozen_dumps + 1) * FROZEN_S * 1_000_000_000 {
                frozen_dumps += 1;
                if frozen_dumps == 2 {
                    freezes += 1;
                }
                eprintln!(
                    "VIctory: no frame for {} s, dump {frozen_dumps} of 2 (VICTORY_METAL_HITCH_MS); every thread's stack follows",
                    overdue / 1_000_000_000
                );
                dump();
                eprintln!("VIctory: frozen, dump {frozen_dumps}: stacks done");
            }
            if dumped < most && last != seen && overdue >= limit * 1_000_000 {
                seen = last;
                dumped += 1;
                eprintln!("VIctory: hitch {dumped} of {most}: no frame for {} ms (VICTORY_METAL_HITCH_STACKS); every thread's stack follows", overdue / 1_000_000);
                dump();
                eprintln!("VIctory: hitch {dumped}: stacks done");
            }
        }
    });
}

fn hitch_ms() -> u64 {
    static MS: std::sync::OnceLock<u64> = std::sync::OnceLock::new();
    *MS.get_or_init(|| std::env::var("VICTORY_METAL_HITCH_MS").ok().and_then(|v| v.trim().parse().ok()).unwrap_or(0))
}

/// How often the frame line is written.
const REPORT: Duration = Duration::from_secs(5);
/// Frames between checks that the drawable still has the window's size.
pub(crate) const REFIT: u64 = 30;
/// Tries for a layer before presenting stops for the run.
const TRIES: u32 = 20;

/// Every title frame's time (present to present), for the frame line.
static FRAME_NS: AtomicU64 = AtomicU64::new(0);
static HAS_LAYER: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);

impl Metal {
    /// mac: gives the bridge the layer's own panels that changed
    /// (`crate::overlay::mac`), drawn for a drawable of `size` (the last
    /// present's), and the options the settings menu asked for
    /// (`crate::live`). On the presenting thread, under its lock.
    fn panels(&self, size: (u64, u64)) {
        for (slot, value) in crate::live::take() {
            let mut args = PanelArgs { op: 2, slot, value, ..Default::default() };
            // SAFETY: the entry's struct.
            unsafe { self.bridge.call(Call::Panel, &mut args) };
            crate::live::answered(slot, args.value, args.ok != 0);
        }
        for change in crate::overlay::mac::changes(size.0 as u32, size.1 as u32) {
            let mut args = match &change.picture {
                Some((width, height, pixels, inset)) => PanelArgs {
                    op: 0,
                    slot: change.place,
                    width: u64::from(*width),
                    height: u64::from(*height),
                    pitch: u64::from(*width) * 4,
                    pixels: pixels.as_ptr() as u64,
                    place: change.place,
                    inset: u64::from(*inset),
                    ..Default::default()
                },
                None => PanelArgs { op: 1, slot: change.place, ..Default::default() },
            };
            // SAFETY: the entry's struct; the pixels live until the call
            // returns, and the bridge copies them into its texture.
            unsafe { self.bridge.call(Call::Panel, &mut args) };
        }
    }

    /// The mouse look's input since the last call (`bridge::PollMouseArgs`); `None` until the window's monitor
    /// is in.
    pub(crate) fn poll_mouse(&self) -> Option<bridge::PollMouseArgs> {
        let mut a = bridge::PollMouseArgs::default();
        // SAFETY: the entry's struct.
        unsafe { self.bridge.call(Call::PollMouse, &mut a) };
        (a.ok != 0).then_some(a)
    }

    /// The device's memory now (`governor`): `target` is what the layer
    /// aims to stay under, 0 for none; with `detail` the pools are counted.
    pub(crate) fn memory(&self, target: u64, detail: bool) -> bridge::MemoryArgs {
        let mut args = bridge::MemoryArgs { target, detail: u64::from(detail), ..Default::default() };
        // SAFETY: the entry's struct.
        unsafe { self.bridge.call(Call::Memory, &mut args) };
        args
    }

    /// The size and alignment a private texture of `desc` takes in a heap
    /// (`poolheap`); `None` for one a heap cannot hold.
    pub(crate) fn heap_texture_size(&self, desc: &TextureArgs) -> Option<(u64, u64)> {
        let mut a = Self::placed_args(0, desc);
        // SAFETY: the entry's struct.
        unsafe { self.bridge.call(Call::Placed, &mut a) };
        (a.ok != 0 && a.align != 0).then_some((a.size, a.align))
    }

    /// A private placement heap of `size` bytes, resident until released
    /// (`poolheap`): its handle and the size it was made with.
    pub(crate) fn placement_heap(&self, size: u64) -> Option<(Handle, u64)> {
        let mut a = bridge::PlacedArgs { op: 1, size, ..Default::default() };
        // SAFETY: the entry's struct.
        unsafe { self.bridge.call(Call::Placed, &mut a) };
        (a.ok != 0).then_some((a.handle, a.size))
    }

    /// A texture of `desc` in placement heap `heap` at `offset` (on the
    /// alignment [`Metal::heap_texture_size`] gives, its size inside the
    /// heap): it shares memory with every texture of the heap its range
    /// meets.
    pub(crate) fn placed_texture(&self, heap: Handle, offset: u64, desc: &TextureArgs) -> Option<Object> {
        let mut a = bridge::PlacedArgs { heap, offset, ..Self::placed_args(2, desc) };
        // SAFETY: the entry's struct.
        unsafe { self.bridge.call(Call::Placed, &mut a) };
        (a.ok != 0).then_some(Object { handle: a.handle, resource_id: a.resource_id })
    }

    fn placed_args(op: u64, d: &TextureArgs) -> bridge::PlacedArgs {
        bridge::PlacedArgs {
            op,
            kind: d.kind,
            format: d.format,
            width: d.width,
            height: d.height,
            depth: d.depth,
            layers: d.layers,
            levels: d.levels,
            samples: d.samples,
            usage: d.usage,
            ..Default::default()
        }
    }

    /// Whether the window's Metal layer has already been attached.
    pub(crate) fn has_layer(&self) -> bool {
        HAS_LAYER.load(Ordering::Acquire)
    }

    /// Shows title frame `frame`, whose shown plane is `size` (width,
    /// height) when known, in VIctory's window.
    pub(crate) fn present(&self, frame: u64, size: Option<(u32, u32)>, texture: Handle, overlay: Handle, diagnostic: [Handle; 2]) {
        let mut p = self.presenting.lock().unwrap_or_else(|e| e.into_inner());
        if p.window.is_none() && !self.find_layer(&mut p, size) {
            return;
        }
        HAS_LAYER.store(true, Ordering::Release);
        // The settings menu's panel and what it changed, ahead of the present that shows them.
        if crate::overlay::mac::wanted() || crate::live::pending() {
            self.panels(p.size);
        }
        // `VICTORY_METAL_RT`: its counters' line, once a second.
        rt::tick();
        // `VICTORY_HEAP_PROFILE`: its lines, every ten seconds.
        crate::heapprof::tick();
        let mut args = PresentArgs {
            frame,
            refit: u64::from(frame % REFIT == 0),
            texture,
            overlay,
            velocity: diagnostic[0],
            depth: diagnostic[1],
            pipes_left: crate::pipeline::making(),
            pipes_done: crate::pipeline::made_so_far(),
            ..Default::default()
        };
        // SAFETY: the entry's struct.
        unsafe { self.bridge.call(Call::Present, &mut args) };
        let now = Instant::now();
        LAST_PRESENT_NS.store(now.duration_since(epoch()).as_nanos().max(1) as u64, Ordering::Relaxed);
        let since = *p.since.get_or_insert(now);
        if let Some(last) = p.last.replace(now) {
            let ns = (now - last).as_nanos() as u64;
            p.longest_ns = p.longest_ns.max(ns);
            if frame_times_on() {
                p.times_ms.push(ns as f32 / 1e6);
            }
            if let Some(slow) = slow_frame_ns() {
                let (was, at) = (p.counters, Counters::now());
                if ns >= slow {
                    let took = ns as f64 / 1e6;
                    // The GPU's time of the command buffers that finished during this frame.
                    let gpu = at.gpu_ns.saturating_sub(was.gpu_ns) as f64 / 1e6;
                    let upload = at.upload_ns.saturating_sub(was.upload_ns) as f64 / 1e6;
                    let present = args.cpu_ns as f64 / 1e6;
                    let wait = at.wait_us.saturating_sub(was.wait_us) as f64 / 1e3;
                    tracing::info!(
                        frame,
                        took_ms = format_args!("{took:.1}"),
                        gpu_ms = format_args!("{gpu:.1}"),
                        upload_ms = format_args!("{upload:.1}"),
                        present_ms = format_args!("{present:.1}"),
                        pipeline_wait_ms = format_args!("{wait:.1}"),
                        pipelines_made = at.pipelines.saturating_sub(was.pipelines),
                        wraps_added = at.wraps.saturating_sub(was.wraps),
                        "metal: slow frame"
                    );
                }
                p.counters = at;
            }
            let limit = hitch_ms();
            if limit != 0 {
                let made = crate::pipeline::metal::made();
                let wraps = memory::counts().1;
                let gpu = GPU_NS.load(Ordering::Relaxed);
                p.gpu_all += if gpu >= p.gpu_seen { gpu - p.gpu_seen } else { gpu };
                p.gpu_seen = gpu;
                let clocks = [
                    crate::watch::guard_waited_us() * 1000,
                    SUBMIT_ALL_NS.load(Ordering::Relaxed),
                    p.gpu_all,
                    queue::upload_all_ns(),
                ];
                if ns >= limit * 1_000_000 {
                    p.hitches += 1;
                    let new: [u64; 4] = std::array::from_fn(|i| made[i].saturating_sub(p.before.0[i]));
                    let ms = |i: usize| clocks[i].saturating_sub(p.clocks[i]) as f64 / 1e6;
                    // What stood in the frame: the guard lock's waits are all
                    // threads' together, so they can pass the frame's length.
                    tracing::info!(
                        frame,
                        ms = format_args!("{:.0}", ns as f64 / 1e6),
                        guard_wait_ms = format_args!("{:.0}", ms(0)),
                        submit_ms = format_args!("{:.0}", ms(1)),
                        gpu_ms = format_args!("{:.0}", ms(2)),
                        upload_ms = format_args!("{:.0}", ms(3)),
                        new_pipelines = ?new,
                        new_wraps = wraps as i64 - p.before.1 as i64,
                        "metal hitch: a frame longer than VICTORY_METAL_HITCH_MS"
                    );
                }
                p.before = (made, wraps);
                p.clocks = clocks;
            }
        }
        p.frames += 1;
        p.cpu_ns += args.cpu_ns;
        p.fast_verify_frames += u64::from(texture::advance_verify_mode(now).unwrap_or(false));
        crate::pipeline::metal::cv_latch();
        if args.ok != 0 {
            p.size = (args.width, args.height);
        }
        let elapsed = now - since;
        if elapsed >= REPORT {
            let frames = p.frames.max(1) as f64;
            let seconds = elapsed.as_secs_f64();
            FRAME_NS.store((seconds * 1e9 / frames) as u64, Ordering::Relaxed);
            let gpu_ms = GPU_NS.swap(0, Ordering::Relaxed) as f64 / 1e6 / frames;
            p.gpu_seen = 0;
            let upload_ms = queue::take_upload_ns() as f64 / 1e6 / frames;
            // Both sums start again from 0.
            (p.counters.gpu_ns, p.counters.upload_ns) = (0, 0);
            let (bytes, wraps, refused, crossings, misses) = memory::counts();
            let (pinned, buried, grave) = memory::held();
            let (physical, physical_bytes) = crate::alias::metal_physical_live();
            let (shadows, shadow_bytes, shadow_data) = crate::descriptor::metal::shadow_typed_live();
            let (unmap_waits, unmap_wait_ms) = memory::take_unmap_waits();
            memory::sites::report();
            crate::stream_times::report(frames);
            crate::shader_ab::report();
            // `VICTORY_GUARD_STORES=1`: that the translations guard writes.
            let guarded = victory_shader::emit::guarded_stores();
            if guarded > 0 {
                tracing::info!(guarded, "VICTORY_GUARD_STORES: buffer writes guarded by their view's size in the translations so far");
            }
            crate::descriptor::reports::log(frames);
            crate::texback::log(frames);
            crate::ray_skip::log(frames);
            crate::uav_watch::log(frames);
            let times = std::mem::take(&mut p.times_ms);
            let times = times.iter().map(|t| format!("{t:.1}")).collect::<Vec<_>>().join(" ");
            tracing::info!(
                frame,
                fps = format_args!("{:.2}", frames / seconds),
                frame_ms = format_args!("{:.1}", seconds * 1e3 / frames),
                gpu_ms = format_args!("{gpu_ms:.1}"),
                upload_ms = format_args!("{upload_ms:.1}"),
                present_ms = format_args!("{:.2}", p.cpu_ns as f64 / 1e6 / frames),
                longest_ms = format_args!("{:.1}", p.longest_ns as f64 / 1e6),
                drawable = format_args!("{}x{}", p.size.0, p.size.1),
                wrapped_mib = bytes >> 20,
                wraps,
                wraps_refused = refused,
                crossings,
                misses,
                physical,
                physical_mib = physical_bytes >> 20,
                pinned,
                buried,
                grave,
                shadows,
                shadow_mib = shadow_bytes >> 20,
                shadow_data_mib = shadow_data >> 20,
                unmap_waits,
                unmap_wait_ms = format_args!("{unmap_wait_ms:.0}"),
                pipelines = ?crate::pipeline::metal::made(),
                mesh_twins = ?crate::pipeline::metal::cv_made(),
                mesh_twin_gate = ?crate::pipeline::metal::cv_gate_counts(),
                mesh_twin_sync = ?crate::pipeline::metal::cv_sync_counts(),
                mesh_twin_us = ?crate::pipeline::metal::cv_phase_us(),
                gpu_errors = self.errors(),
                completed = self.completed(),
                worst_ms = format_args!("{:.0}", p.longest_ns as f64 / 1e6),
                hitches = p.hitches,
                held_poll = queue::take_poll_runs(),
                skipped = crate::pipeline::take_pending_skips(),
                times_ms = %times,
                "metal frame summary"
            );
            if let Some(line) = crate::exception_sites::line(frames) {
                tracing::info!("{line}");
                // With it, the guard lock's waits and the protection calls a frame, as the D3D12 host's frame line has them.
                tracing::info!("guards{}", crate::watch::frame_line(frames));
            }
            // Slots written from a kept entry a frame (`VICTORY_METAL_VIEW_CACHE`; nothing without it).
            let (cache_hits, cache_misses) = crate::descriptor::metal::take_view_cache_counts();
            if cache_hits + cache_misses != 0 {
                tracing::info!(
                    hits = format_args!("{:.0}", cache_hits as f64 / frames),
                    made = format_args!("{:.0}", cache_misses as f64 / frames),
                    "metal view cache: slots a frame written from a kept entry, and slots that made theirs"
                );
            }
            // Frames with the fast checks, zero pages found by comparison and upload plans skipped
            // a report (`VICTORY_METAL_CLEAN_VERIFY`; nothing without it).
            if texture::clean_verify_set() {
                let (zero_page_hits, clean_plan_skips) = texture::take_verify_hits();
                tracing::info!(
                    verify_frames = p.frames,
                    fast_verify_frames = p.fast_verify_frames,
                    zero_page_hits,
                    clean_plan_skips,
                    "metal clean verify: frames with the fast checks, zero pages compared, upload plans skipped"
                );
            }
            p.fast_verify_frames = 0;
            // Sweeps of the placed view cache's shards a frame, and their CPU time a frame
            // (`VICTORY_METAL_PLACED_CACHE`; the time with `VICTORY_METAL_STATS`; nothing without sweeps).
            let (placed_sweeps, placed_sweep_ns) = crate::descriptor::metal::take_placed_sweeps();
            if placed_sweeps != 0 {
                tracing::info!(
                    sweeps = format_args!("{:.2}", placed_sweeps as f64 / frames),
                    sweep_ms = format_args!("{:.3}", placed_sweep_ns as f64 / 1e6 / frames),
                    "metal placed view cache: shard sweeps a frame and their CPU time a frame"
                );
            }
            // Entries the GPU wrote after uploads, and copies bound again whose memory may
            // have changed (`VICTORY_METAL_LATE_ENTRIES`; nothing without it).
            if crate::descriptor::metal::late_entries() {
                tracing::info!(
                    late_entries = format_args!("{:.1}", crate::descriptor::metal::take_late_writes() as f64 / frames),
                    stale_binds = format_args!("{:.1}", texture::take_stale_binds() as f64 / frames),
                    "metal late entries: slot entries a frame written by the GPU after an upload, and copies a frame bound again while changed"
                );
            }
            // mac: streamed chunks final from placement to release (`VICTORY_FINAL_RANGES`), and what the
            // title's stream pool holds (`VICTORY_STREAM_CENSUS`); nothing without them.
            crate::streamed::census_line(p.frames.max(1) as u64);
            crate::pager::line(frames);
            if let Some(line) = texture::finals_line(frames) {
                tracing::info!("{line}");
            }
            // mac: 4 KiB pages opened beside trackers' bytes (`VICTORY_WATCH_SUBPAGES`; nothing without it).
            if let Some(line) = crate::watch::subpages_line(frames) {
                tracing::info!("{line}");
            }
            // mac: guarded pages and write faults by what holds the page (`VICTORY_NMT_PAGES`; nothing without it).
            crate::nmt_pages::log(frames);
            // mac: the same by the kind of memory the title asked for (`VICTORY_MEMORY_KINDS`; nothing without it).
            crate::memory_kinds::log(frames);
            // mac: pages left open for the title's every-frame writes (`VICTORY_HOT_OPEN`; nothing without it).
            crate::hot_pages::log(frames);
            memory::zero_scan(frame);
            {
                let [calls, read, textures, buffers] = crate::list::metal::barrier_group_counts();
                if read != 0 {
                    tracing::info!(
                        frame,
                        calls,
                        read,
                        textures,
                        buffers,
                        "metal barrier groups (VICTORY_METAL_BARRIER_GROUPS): calls, those read as about the textures they name, and their texture and buffer records"
                    );
                }
            }
            if memory::lazy_residency() {
                let [steps, used, used_bytes, bytes] = memory::lazy_counts();
                tracing::info!(
                    frame,
                    steps,
                    used,
                    mib = bytes >> 20,
                    resident_mib = used_bytes >> 20,
                    "metal lazy residency (VICTORY_METAL_LAZY_RESIDENCY): steps of large title commits, and those made resident because something used them"
                );
            }
            if hitch_ms() != 0 {
                // Each wrap that is a buffer of its own is an allocation the
                // residency set must take in before the next submission runs.
                let made = memory::take_wrap_counts();
                let part = |i: usize| format!("{}/{:.1}", made[i].0, made[i].1 as f64 / 1048576.0);
                tracing::info!(
                    frame,
                    commits = part(0),
                    mapped_views = part(1),
                    lists = part(2),
                    others = part(3),
                    slices = part(4),
                    "metal wraps made since the last line (calls/MiB): buffers of their own by who asked, and slices of a section"
                );
                let now = memory::wrapped_by_kind();
                let part = |i: usize| format!("{}/{:.0}", now[i].0, now[i].1 as f64 / 1048576.0);
                tracing::info!(
                    frame,
                    own_buffers = part(0),
                    slices = part(1),
                    spans_own = part(2),
                    spans_shared = part(3),
                    "metal memory wrapped now (count/MiB): buffers of their own over title memory, slices of a section, spans"
                );
                let spans = memory::take_span_counts();
                let part = |i: usize| format!("{}/{:.1}", spans[i].0, spans[i].1 as f64 / 1048576.0);
                tracing::info!(
                    frame,
                    never = part(0),
                    within_8_frames = part(1),
                    within_120 = part(2),
                    longer_ago = part(3),
                    "metal spans made as buffers since the last line (calls/MiB), by when the same physical pages were last spanned"
                );
            }
            (p.frames, p.cpu_ns, p.since, p.longest_ns) = (0, 0, Some(now), 0);
            p.hitches = 0;
        }
    }

    /// Puts a Metal layer on the title's window, or on a window of ours
    /// (the plane's size, else 1280x720). False while there is none yet.
    fn find_layer(&self, p: &mut Presenting, size: Option<(u32, u32)>) -> bool {
        let now = Instant::now();
        if p.failures >= TRIES || p.retry.is_some_and(|at| now < at) {
            return false;
        }
        let (width, height) = size.unwrap_or((1280, 720));
        let hwnd = match crate::host::title_window() {
            Some(hwnd) => hwnd,
            None => match crate::host::window(width, height) {
                Ok(hwnd) => hwnd,
                Err(e) => {
                    p.failures = TRIES;
                    tracing::error!(error = %e, "metal: no window to present to");
                    return false;
                }
            },
        };
        let mut args = LayerArgs { hwnd: hwnd.0 as usize as u64, ok: 0, width: 0, height: 0, err: [0; 128] };
        // SAFETY: the entry's struct.
        unsafe { self.bridge.call(Call::Layer, &mut args) };
        if args.ok == 0 {
            p.failures += 1;
            p.retry = Some(now + Duration::from_millis(250));
            tracing::warn!(tries = p.failures, "metal: no layer on the window yet: {}", bridge::text(&args.err));
            return false;
        }
        tracing::info!(width = args.width, height = args.height, "metal: presenting through the window's Metal layer");
        p.window = Some(hwnd.0 as usize);
        true
    }
}
