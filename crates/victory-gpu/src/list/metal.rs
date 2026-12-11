//! mac: the title's command lists recorded for Metal (`VICTORY_GPU=metal`).
//!
//! A list gets its own method table here ([`table`]): the same slots as
//! [`super::list_table`], the commands recorded into plain command streams
//! (`crate::metal::Stream`) instead of a host D3D12 list. A list is cut
//! into segments where it waits for a memory value after commands, as on
//! the D3D12 path; the queues run segments in order once their waits hold
//! (`crate::queue`, `crate::hold`).
//!
//! What each draw or dispatch binds is worked out when it is recorded, from
//! the pipeline's layout (`crate::pipeline::layout`): each stage's root
//! arguments (user data by the D3D12 path's rules, root views as GPU
//! addresses of title memory) and the view and sampler heaps' Metal twins
//! (`crate::descriptor::metal`), whose view heap twin holds the page table
//! and view addresses of shaders reading title memory at addresses they
//! compute (`crate::metal::pages`). Render passes follow the render targets.
//!
//! Not recorded yet, and counted ([`dropped`]): indirect calls of other
//! signatures, texture copies of depth, resolves, unordered-access clears,
//! draws in topologies Metal has not, and what needs a page table where a
//! view heap's twin has none (root views read through the heap, title
//! memory).

use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::Arc;

use windows::Win32::Foundation::RECT;
use windows::Win32::Graphics::Direct3D12::D3D12_VIEWPORT;

use super::{List, list_table};
use crate::descriptor::RtvRecord;
use crate::draw::{IndexView, VertexView};
use crate::hold::ValueWait;
use crate::metal::stream::{Attachment, RenderStage};
use crate::metal::texture::MetalTexture;
use crate::metal::{Handle, Stream, format};
use crate::object::This;
use crate::pipeline::metal::MetalPipeline;
use crate::queue::Written;
use victory_shader::emit::root::{ParamKind, Visibility};
use victory_shader::native::RootType;

/// Expanded vertex buffer for a rectangle-list draw with an input layout:
/// filled at submission time via `crate::primitive::expand_rects` so updates
/// written by the title between recording and submission are seen.
pub(crate) struct RectExpand {
    src_va: u64,
    dst_ptr: *mut u8,
    rects: usize,
    stride: usize,
    elements: Vec<(u32, u32)>,
    handle: Handle,
}

// SAFETY: `dst_ptr` points into the Metal shared buffer `handle`, owned here.
unsafe impl Send for RectExpand {}
unsafe impl Sync for RectExpand {}

impl Drop for RectExpand {
    fn drop(&mut self) {
        if self.handle != 0
            && let Some(m) = crate::metal::metal()
        {
            m.release(self.handle);
        }
    }
}

/// A temporary Metal buffer kept alive until its owning segment finishes on the GPU.
struct TempBuffer(Handle);

impl Drop for TempBuffer {
    fn drop(&mut self) {
        if self.0 != 0
            && let Some(m) = crate::metal::metal()
        {
            m.release(self.0);
        }
    }
}

/// CPU-to-GPU staging copy for a `CopyTextureRegion` whose source title buffer
/// lives outside wrapped memory: filled from title memory at submission time.
pub(crate) struct BufferUpload {
    src_va: u64,
    dst_ptr: *mut u8,
    len: usize,
    handle: Handle,
}

// SAFETY: `dst_ptr` points into the Metal shared buffer `handle`, owned here.
unsafe impl Send for BufferUpload {}
unsafe impl Sync for BufferUpload {}

impl Drop for BufferUpload {
    fn drop(&mut self) {
        if self.handle != 0
            && let Some(m) = crate::metal::metal()
        {
            m.release(self.handle);
        }
    }
}

/// GPU-to-CPU staging copy for a `CopyTextureRegion` whose destination title
/// buffer lives outside wrapped memory: copied into title memory on completion.
pub(crate) struct BufferDownload {
    dst_va: u64,
    src_ptr: *const u8,
    len: usize,
    handle: Handle,
}

// SAFETY: `src_ptr` points into the Metal shared buffer `handle`, owned here.
unsafe impl Send for BufferDownload {}
unsafe impl Sync for BufferDownload {}

impl Drop for BufferDownload {
    fn drop(&mut self) {
        if self.handle != 0
            && let Some(m) = crate::metal::metal()
        {
            m.release(self.handle);
        }
    }
}

/// A depth texture's use in a segment: which side its first use needs,
/// an optional second side needed before any write in the segment, and
/// which side the segment left newer (`None`: unchanged).
pub(crate) struct TwinUse {
    pub(crate) depth: Arc<MetalTexture>,
    pub(crate) first: u8,
    pub(crate) late: Option<u8>,
    pub(crate) last: Option<u8>,
}

/// Submission-order depth-twin transition (matches `crate::twin::submitted`):
/// returns `(Some(to_depth), after_newer)` when a prelude sync is needed.
pub(crate) fn twin_submitted(first: u8, late: Option<u8>, last: Option<u8>, newer: u8) -> (Option<bool>, u8) {
    use crate::metal::texture::{BOTH, DEPTH, TWIN};
    let copy = if newer == DEPTH && (first == TWIN || late == Some(TWIN)) {
        Some(false)
    } else if newer == TWIN && (first == DEPTH || late == Some(DEPTH)) {
        Some(true)
    } else {
        None
    };
    let start = if copy.is_some() { BOTH } else { newer };
    (copy, last.unwrap_or(start))
}

/// What a list has recorded and keeps until the queue has run it.
#[derive(Default)]
pub(crate) struct Segment {
    pub(crate) stream: Stream,
    /// It starts a command buffer of its own (`VICTORY_METAL_DRAIN_BEFORE`).
    pub(crate) own_submission: bool,
    pub(crate) framegen_taps: Vec<crate::metal::gamemv::Tap>,
    /// The waits at its start.
    pub(crate) waits: Vec<ValueWait>,
    /// Bottom-of-pipe writes and query values, stored once the GPU has run it.
    pub(crate) after: Vec<(u64, Written, usize)>,
    /// Optional recording metadata for the guest visibility-query census.
    pub(crate) query_trace: Option<Box<crate::query::metal_census::consumers::SegmentTrace>>,
    pub(crate) query_recording: u64,
    /// Depth/stencil textures used in this segment, synced at submission in order.
    pub(crate) twin_uses: Vec<TwinUse>,
    /// What its commands name, kept alive until then.
    keep: Vec<Arc<MetalTexture>>,
    /// Staging memory of the uploads it records (copy sources brought up
    /// to date), kept until then.
    staging: Vec<crate::metal::texture::Staging>,
    /// Rectangle-list vertex expansions to run before submission.
    rect_expands: Vec<RectExpand>,
    /// Unwrapped buffer-to-texture staging uploads populated before submission.
    buffer_uploads: Vec<BufferUpload>,
    /// Unwrapped texture-to-buffer staging downloads copied back on completion.
    buffer_downloads: Vec<BufferDownload>,
    /// `VICTORY_TEXTURE_BACK` GPU->CPU texture copy-backs tiled into title memory on completion.
    pub(crate) texbacks: Vec<Arc<crate::texback::MetalBack>>,
    /// Title memory ranges written directly on the GPU (`copy_memory`, `t2b`),
    /// notified to `crate::watch` once the segment finishes.
    gpu_writes: Vec<(usize, usize)>,
    /// `VICTORY_METAL_UAV_WATCH`: coalesced, page-aligned `[start, end)` title
    /// memory ranges bound as buffer UAVs, notified to `crate::watch` once the
    /// segment finishes. Empty while the switch is off.
    uav_writes: Vec<(usize, usize)>,
    /// `VICTORY_METAL_LATE_COPY_SOURCE`: textures its copies read, brought up
    /// to date from title memory when it is submitted, not when recorded.
    pub(crate) copy_sources: Vec<Arc<MetalTexture>>,
    /// Temporary GPU buffers (e.g. uncompressed <-> BC texture copies).
    temp_buffers: Vec<TempBuffer>,
    /// List upload allocations (0x4a0) kept alive until this segment finishes on the GPU.
    uploads: Vec<Arc<super::Upload>>,
    /// `VICTORY_METAL_RT`: the Metal structures and layer buffers its build and view commands
    /// name, kept alive until it finishes on the GPU.
    structures: Vec<crate::metal::rt::Kept>,
    /// The wraps and spans its commands name, kept alive while it lives.
    pub(crate) pins: crate::metal::memory::Pins,
    /// `memory::move_epoch()` captured before the first command in this segment
    /// was recorded (0: no commands yet). When unchanged at submission and
    /// `!pins.had_miss`, no title address in `stream` could have moved.
    pub(crate) move_epoch: u64,
    /// The title queue that last executed it (`metal::queue::execute`), for
    /// `VICTORY_METAL_QUEUE_CHAINS`.
    pub(crate) title_queue: std::sync::atomic::AtomicUsize,
}

impl Segment {
    /// Expands any recorded rectangle-list input-layout vertex buffers and fills
    /// any unwrapped buffer-to-texture staging uploads from live title memory
    /// before submission.
    pub(crate) fn expand_rects(&self) {
        // `VICTORY_METAL_RT`: the segment's structure builds are on their way to the GPU from here.
        crate::metal::rt::handed_over(&self.structures);
        for r in &self.rect_expands {
            let in_bytes = r.rects.saturating_mul(3).saturating_mul(r.stride);
            let out_bytes = r.rects.saturating_mul(6).saturating_mul(r.stride);
            if in_bytes == 0 || out_bytes == 0 {
                continue;
            }
            let mut src = vec![0u8; in_bytes];
            if crate::host::read_into(r.src_va as *const u8, &mut src) {
                // SAFETY: `dst_ptr` points to a shared Metal buffer of at least `out_bytes`.
                let dst = unsafe { std::slice::from_raw_parts_mut(r.dst_ptr, out_bytes) };
                crate::primitive::expand_rects(&src, dst, r.stride, &r.elements);
            }
        }
        for u in &self.buffer_uploads {
            if u.len == 0 {
                continue;
            }
            // SAFETY: `dst_ptr` points to a shared Metal buffer of at least `u.len` bytes.
            let dst = unsafe { std::slice::from_raw_parts_mut(u.dst_ptr, u.len) };
            let _ = crate::host::read_into(u.src_va as *const u8, dst);
        }
    }

    /// Copies any unwrapped texture-to-buffer staging downloads back into title
    /// memory once the GPU has finished running this segment, and notifies
    /// `crate::watch` of any GPU writes into title memory.
    pub(crate) fn finish_downloads(&self) {
        for d in &self.buffer_downloads {
            if d.len > 0 {
                let _writing = crate::watch::writing(d.dst_va as usize, d.len);
                crate::host::copy_mapped(d.dst_va as *mut u8, d.src_ptr, d.len, true);
            }
        }
        for &(at, len) in &self.gpu_writes {
            crate::watch::notify_written(at, len);
        }
        for &(start, end) in &self.uav_writes {
            crate::watch::notify_written(start, end.saturating_sub(start));
        }
    }
}

/// Root views a stage's argument bytes hold ([`Recording::arguments`]):
/// resolved again at submission (`metal::stream::Stream::fix_bytes`).
type ArgFixes = Vec<crate::metal::stream::ArgFix>;

// SAFETY: the stream's words and bytes are plain memory; textures are shared.
unsafe impl Send for Segment {}
// SAFETY: as above.
unsafe impl Sync for Segment {}

/// A root argument the title set.
#[derive(Clone, Debug, Default)]
enum Root {
    #[default]
    None,
    Table(u64),
    Constants(Vec<u32>),
    View(u64),
}

/// The open render pass: its colour and depth records, and size for targetless passes.
#[derive(Clone, Copy, PartialEq)]
struct PassKey {
    colors: [Option<(usize, [u32; 7])>; 8],
    depth: Option<(usize, [u32; 7])>,
    no_target_size: (u32, u32),
}

/// A full-target `ClearRenderTargetView` / `ClearDepthStencilView` deferred so
/// the next `pass()` targeting the same subresource can merge it into
/// `MTLLoadActionClear` instead of opening an empty store+reload render pass.
struct PendingClear {
    resource: This,
    a: Attachment,
    tex: Arc<MetalTexture>,
    size: (u32, u32),
    slice_count: u32,
    view_format: u64,
    depth: bool,
    flags: u32,
    color: [f32; 4],
    dval: f32,
    sval: u8,
}

// SAFETY: `resource` is only used for pointer identity comparison, never dereferenced.
unsafe impl Send for PendingClear {}

/// `VICTORY_METAL_GPU_TIMES=3`: says what made a clear of a large target run
/// as a pass of its own.
fn big_clear_log() -> bool {
    static ON: std::sync::LazyLock<bool> = std::sync::LazyLock::new(|| {
        std::env::var("VICTORY_METAL_GPU_TIMES").is_ok_and(|v| v == "3")
    });
    *ON
}

/// One list's recording.
#[derive(Default)]
pub(crate) struct Recording {
    /// Segments closed before the current one (cut at waits), in order.
    done: Vec<Arc<Segment>>,
    current: Segment,
    query_recording: u64,
    /// The root views the last [`Recording::arguments`] put in its bytes.
    arg_fixes: ArgFixes,
    pipeline: usize,
    /// mac: the list's `VICTORY_AB` side (`crate::ab`), which picks
    /// `VICTORY_SHADER_AB`'s twin pipelines ([`Recording::metal_pipeline`]).
    ab: bool,
    /// Graphics (0) and compute (1) root arguments.
    roots: [Vec<Root>; 2],
    /// The view and sampler heaps.
    heaps: [usize; 2],
    /// Cached `(start, end, step, twin)` for bound `[view, sampler]` heaps.
    heap_spans: [Option<(u64, u64, u64, &'static crate::descriptor::metal::MetalHeap)>; 2],
    /// Reusable scratch buffers for `arguments_into` (avoiding per-draw/dispatch Vec allocs).
    arg_buf: Vec<u8>,
    stage_args: Vec<(RenderStage, Vec<u8>, ArgFixes)>,
    colors: Vec<Option<RtvRecord>>,
    depth: Option<RtvRecord>,
    viewports: Vec<[f32; 6]>,
    scissors: Vec<[u32; 4]>,
    topology: u32,
    /// D3D12 starts a command list with a blend factor of all ones.
    blend: Option<[f32; 4]>,
    stencil: u32,
    index: Option<(u64, u32, u32)>,
    pass: Option<PassKey>,
    /// Targets changed, or a viewport/scissor changed for a pass without targets.
    pass_key_dirty: bool,
    /// Whether the open pass renders into a standalone shadow atlas.
    pass_shadow_atlas: bool,
    /// `VICTORY_METAL_PASS_SKIP`: the depth record last asked about, the frame and the answer (per-draw cache).
    pass_skip_memo: Option<((usize, [u32; 7]), usize, u64, (u32, u32), bool)>,
    /// Thread counts of the dispatch being bound (`DispatchX` counted in threads).
    thread_counts: [u32; 3],
    /// The title's vertex buffers by slot (pipelines with input layouts).
    vertex: [Option<VertexView>; 16],
    /// Depth/stencil textures used in the current segment (keyed by `Arc::as_ptr`).
    twin_uses: std::collections::HashMap<usize, TwinUse>,
    /// Depth/stencil table descriptors discovered in `arguments()` for the current call.
    pending_twin_uses: Vec<(Arc<MetalTexture>, bool)>,
    /// `VICTORY_TEXTURE_BACK` textures written in the current segment, downloaded on segment close.
    texback_targets: Vec<crate::texback::MetalTarget>,
    /// Deferred full-target RTV/DSV clears merged into the next matching render pass.
    pending_clears: Vec<PendingClear>,
    /// `(resource, memory, handle)` of attachments in the currently open pass
    /// (valid while `self.pass.is_some()`). Used under `DEFER_CLEARS` so an
    /// unrelated full-target clear does not split an open render pass.
    pass_targets: [(usize, usize, Handle); 9],
    pass_target_count: usize,
    /// Render state already emitted in the open pass (reset when a pass opens/ends).
    pass_rpipe: Option<(Handle, Handle)>,
    pass_raster: Option<(u64, u64, u64, [u32; 3], u64)>,
    pass_vp_dirty: bool,
    pass_sc_dirty: bool,
    pass_blend_dirty: bool,
    pass_sref_dirty: bool,
    /// Bitmask of vertex buffer slots already emitted in the open render pass.
    pass_vb_valid: u32,
    /// Epoch-validated per-segment wrap & root-view translation caches (cleared
    /// on segment close or `move_epoch` change so every hit is already pinned
    /// in `self.current.pins`).
    cache_epoch: u64,
    wrap_cache: [Option<(u64, u64, crate::metal::memory::Place)>; 8],
    wrap_cache_next: usize,
    root_cache: [Option<(u64, crate::metal::memory::Place)>; 16],
    root_cache_next: usize,
    /// `VICTORY_METAL_UAV_WATCH=2`: per-recording direct-mapped cache of
    /// descriptor-slot `[tag, i, generation]` -> `(va, len)` buffer-UAV ranges
    /// (`None` while `< 2`; cleared on `reset`).
    uav_view_cache: Option<Box<[(u32, u32, u32, u64, u64); 256]>>,
    /// Test-only override for `VICTORY_METAL_DEFER_CLEARS` so unit tests can
    /// exercise both default and deferred modes in parallel without env races.
    #[cfg(test)]
    defer_clears_test: Option<bool>,
}

const UAV_WRITE_CAP: u64 = 256 << 20;
const MAX_UAV_WRITES: usize = 256;

fn parse_uav_watch(value: Option<&str>) -> u8 {
    match value.map(str::trim).unwrap_or_default().to_ascii_lowercase().as_str() {
        "" | "0" | "off" => 0,
        "1" | "on" => 1,
        "2" | "all" => 2,
        _ => 0,
    }
}

/// `VICTORY_METAL_UAV_WATCH`: off (0) by default; `1` notifies `crate::watch`
/// of root buffer UAV writes (`ParamKind::Uav`, `ROOT_UAV_VIEW`); `2` also
/// notifies descriptor-table buffer UAVs (e.g. `CS_UavMemMove`, `CS_DefragHeap_*`).
fn uav_watch() -> u8 {
    static MODE: std::sync::OnceLock<u8> = std::sync::OnceLock::new();
    *MODE.get_or_init(|| {
        let raw = std::env::var("VICTORY_METAL_UAV_WATCH").ok();
        let mode = parse_uav_watch(raw.as_deref());
        if mode != 0 {
            tracing::info!(
                mode,
                "VICTORY_METAL_UAV_WATCH: notifying write-watch on Metal buffer UAV writes ({})",
                if mode >= 2 { "root + descriptor-table buffer UAVs" } else { "root buffer UAVs" }
            );
        }
        mode
    })
}

fn parse_defer_clears(value: Option<&str>) -> bool {
    matches!(value.map(str::trim).unwrap_or_default().to_ascii_lowercase().as_str(), "1" | "on" | "true")
}

/// `VICTORY_METAL_DEFER_CLEARS`: off by default; when `1`, keeps deferred
/// full-target RTV/DSV clears across unrelated render passes and compute
/// dispatches (flushing only affected resources on barriers, copies, UAV
/// clears, waits, syncs, and segment close) and omits the uncleared depth or
/// stencil plane on partial standalone `ClearDSV` passes.
fn defer_clears() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| {
        let raw = std::env::var("VICTORY_METAL_DEFER_CLEARS").ok();
        let on = parse_defer_clears(raw.as_deref());
        if on {
            tracing::info!(
                "VICTORY_METAL_DEFER_CLEARS: deferring full-target clears across unrelated passes and compute dispatches"
            );
        }
        on
    })
}

/// One rule of `VICTORY_METAL_PASS_SKIP`: a target of `w` x `h`, drawn in every `every`-th frame only, the one
/// whose number leaves `phase` (modulo `every`).
type PassSkipRule = (u32, u32, u32, u32);

/// The depth-only targets the title draws its shadows into on the Series X profile (the `shadows` rule).
const SHADOW_SIZES: [(u32, u32); 6] = [(2048, 8192), (1024, 4096), (2048, 2048), (1024, 1024), (512, 512), (768, 768)];

/// The tall depth-only shadow atlases are separate from the scene depth.
fn mesh_cv_shadow_atlas(size: (u32, u32), depth_only: bool, layers: u32) -> bool {
    depth_only && layers == 1 && matches!(size, (1024, 4096) | (2048, 8192))
}

/// `VICTORY_METAL_PASS_SKIP=<w>x<h>[/<n>[@<k>]],...` (off by default; `report` alone counts instead):
/// the draws to a depth-only target of that size, and the full-target depth clears of it, are left out in every
/// frame but each `n`-th (`/1`: never left out; no `/n` or `/0`: left out in every frame), the kept ones being the
/// frames numbered `k` modulo `n` (`@0` when no `@k`). The target keeps what it held, so for a shadow map the
/// shadows lag by up to `n - 1` frames. `shadows[/<n>[@<k>]]` names the six shadow targets ([`SHADOW_SIZES`]); with
/// no `@k` their kept frames are staggered (the i-th keeps frames numbered i modulo n), so the frames cost alike.
/// It measures what those passes cost and what the picture loses without them; in-run A/B:
/// `VICTORY_AB=VICTORY_METAL_PASS_SKIP=<rules>:<seconds>`.
fn parse_pass_skip(value: Option<&str>) -> Vec<PassSkipRule> {
    let mut rules = Vec::new();
    for part in value.unwrap_or_default().split(',') {
        let part = part.trim();
        let (size, rest) = part.split_once('/').unwrap_or((part, "0"));
        let (every, phase) = match rest.split_once('@') {
            Some((n, k)) => (n.trim().parse::<u32>(), k.trim().parse::<u32>().map(Some)),
            None => (rest.trim().parse::<u32>(), Ok(None)),
        };
        let (Ok(every), Ok(phase)) = (every, phase) else { continue };
        if size.trim().eq_ignore_ascii_case("shadows") {
            for (i, (w, h)) in SHADOW_SIZES.into_iter().enumerate() {
                let k = phase.unwrap_or(if every > 1 { i as u32 % every } else { 0 });
                rules.push((w, h, every, k));
            }
            continue;
        }
        let Some((w, h)) = size.trim().split_once(['x', 'X']) else { continue };
        let (Ok(w), Ok(h)) = (w.trim().parse::<u32>(), h.trim().parse::<u32>()) else { continue };
        if w > 0 && h > 0 {
            rules.push((w, h, every, phase.unwrap_or(0)));
        }
    }
    rules
}

/// Whether a depth target of `size` is left out in `frame` under `rules`.
fn pass_skip_frame(rules: &[PassSkipRule], size: (u32, u32), frame: u64) -> bool {
    rules.iter().any(|&(w, h, every, phase)| {
        (w, h) == size && (every == 0 || (every > 1 && frame % u64::from(every) != u64::from(phase) % u64::from(every)))
    })
}

/// `VICTORY_METAL_PASS_SKIP`'s rules on side `b` of the in-run A/B (A: the environment's; B: the toggle's value).
fn pass_skip_rules(b: bool) -> &'static [PassSkipRule] {
    static RULES: std::sync::OnceLock<[Vec<PassSkipRule>; 2]> = std::sync::OnceLock::new();
    let rules = RULES.get_or_init(|| {
        let raw = std::env::var("VICTORY_METAL_PASS_SKIP").ok();
        let a = parse_pass_skip(raw.as_deref());
        let b = match crate::ab::at("VICTORY_METAL_PASS_SKIP", true) {
            Some(Some(v)) => parse_pass_skip(Some(v)),
            // No value: the opposite of side A (off when A leaves something out, else nothing to flip to).
            Some(None) => Vec::new(),
            None => a.clone(),
        };
        if !a.is_empty() || !b.is_empty() {
            tracing::info!(a = ?a, b = ?b, "VICTORY_METAL_PASS_SKIP: depth-only passes left out (rules are (width, height, frames between the ones kept; 0: none kept))");
        }
        [a, b]
    });
    &rules[usize::from(b)]
}

/// `VICTORY_METAL_PASS_SKIP=report`: draws per target size seen (`<w>x<h>` and the colour targets bound), logged
/// every 300 frames, to say which sizes are depth-only passes.
fn pass_skip_report() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var("VICTORY_METAL_PASS_SKIP").is_ok_and(|v| v.trim().eq_ignore_ascii_case("report")))
}

static PASS_SKIP_DRAWS: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
static PASS_SKIP_CLEARS: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
static PASS_SKIP_LOGGED: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
static PASS_SEEN: std::sync::Mutex<Vec<((u32, u32, usize), u64)>> = std::sync::Mutex::new(Vec::new());

/// Logs what was left out (and, with `report`, the draws by target size) every 300 frames.
fn pass_skip_log(frame: u64) {
    use std::sync::atomic::Ordering::Relaxed;
    let last = PASS_SKIP_LOGGED.load(Relaxed);
    if frame < last + 300 || PASS_SKIP_LOGGED.compare_exchange(last, frame, Relaxed, Relaxed).is_err() {
        return;
    }
    let (draws, clears) = (PASS_SKIP_DRAWS.swap(0, Relaxed), PASS_SKIP_CLEARS.swap(0, Relaxed));
    if draws != 0 || clears != 0 {
        tracing::info!(frame, draws, clears, "VICTORY_METAL_PASS_SKIP: draws and depth clears left out since the last line");
    }
    let mut seen = PASS_SEEN.lock().unwrap_or_else(|e| e.into_inner());
    if !seen.is_empty() {
        seen.sort_by_key(|&(_, n)| std::cmp::Reverse(n));
        let top: Vec<String> = seen.iter().take(16).map(|&((w, h, c), n)| format!("{w}x{h} c{c}: {n}")).collect();
        tracing::info!(frame, "VICTORY_METAL_PASS_SKIP report, draws by target (colour targets bound): {}", top.join(", "));
        seen.clear();
    }
}

/// Whether two texture identities refer to the same underlying resource
/// (matching non-null title pointer, non-zero backing address, or non-zero
/// Metal texture handle).
#[inline]
fn key_matches(res_a: This, mem_a: usize, handle_a: Handle, res_b: This, mem_b: usize, handle_b: Handle) -> bool {
    (!res_a.is_null() && res_a == res_b)
        || (mem_a != 0 && mem_a == mem_b)
        || (handle_a != 0 && handle_a == handle_b)
}

/// Whether two `(level, slice..slice+count)` subresource ranges intersect.
#[inline]
fn slices_overlap(level_a: u16, slice_a: u16, count_a: u32, level_b: u16, slice_b: u16, count_b: u32) -> bool {
    if level_a != level_b {
        return false;
    }
    let a0 = u32::from(slice_a);
    let a1 = a0.saturating_add(count_a);
    let b0 = u32::from(slice_b);
    let b1 = b0.saturating_add(count_b);
    a0 < b1 && b0 < a1
}

/// Whether pending clear `c` targets the same resource (by title pointer,
/// backing memory address, or Metal texture handle), regardless of subresource.
#[inline]
fn clear_matches_resource(c: &PendingClear, resource: This, memory: usize, handle: Handle) -> bool {
    key_matches(c.resource, c.tex.memory, c.tex.handle, resource, memory, handle)
}

/// Whether pending clear `c` targets the same resource and overlaps
/// `(level, slice..slice+slice_count)`.
#[inline]
fn clear_overlaps(
    c: &PendingClear,
    resource: This,
    memory: usize,
    handle: Handle,
    level: u16,
    slice: u16,
    slice_count: u32,
) -> bool {
    clear_matches_resource(c, resource, memory, handle)
        && slices_overlap(c.a.level, c.a.slice, c.slice_count, level, slice, slice_count)
}

/// Pure read-only lookup of a title texture's backing memory address (0 for
/// null/buffer resources); avoids lazily allocating a `MetalTexture`.
#[inline]
fn resource_texture_memory(resource: This) -> usize {
    crate::resource::texture_memory(resource).map_or(0, |(ptr, _)| ptr as usize)
}

/// Records `[va, va + len)` into `writes` as a page-aligned, sorted, disjoint
/// `[start, end)` interval list, coalescing overlapping/adjacent runs and
/// capping distinct intervals at `max_entries` to prevent runaway growth.
fn record_uav_write(writes: &mut Vec<(usize, usize)>, va: u64, len: u64, page: usize, max_entries: usize) {
    if va == 0 || len == 0 || page == 0 || !page.is_power_of_two() || max_entries == 0 {
        return;
    }
    let va = va as usize;
    let len = len.min(UAV_WRITE_CAP) as usize;
    let mask = page - 1;
    let start = va & !mask;
    let end = match va.checked_add(len) {
        Some(raw_end) => raw_end.checked_add(mask).map_or(usize::MAX & !mask, |v| v & !mask),
        None => usize::MAX & !mask,
    };
    if start >= end {
        return;
    }
    let pos = writes.partition_point(|&(a, _)| a <= start);
    if pos > 0 && writes[pos - 1].1 >= end {
        return;
    }
    let mut lo = pos;
    let mut merged_start = start;
    let mut merged_end = end;
    if lo > 0 && writes[lo - 1].1 >= merged_start {
        lo -= 1;
        merged_start = writes[lo].0;
        merged_end = merged_end.max(writes[lo].1);
    }
    let mut hi = pos;
    while hi < writes.len() && writes[hi].0 <= merged_end {
        merged_end = merged_end.max(writes[hi].1);
        hi += 1;
    }
    if lo < hi {
        writes[lo] = (merged_start, merged_end);
        if hi > lo + 1 {
            writes.drain(lo + 1..hi);
        }
    } else if writes.len() < max_entries {
        writes.insert(lo, (merged_start, merged_end));
    }
}

/// Root views by what went wrong (no wrap holds the address, its wrap ends
/// before the view's range does, a null view), and the shaders of the
/// first few: what the GPU would fault on (a root view has no bounds).
static ROOT_VIEW_MISSES: [AtomicU64; 3] = [const { AtomicU64::new(0) }; 3];

fn root_view_note(hash: &str, why: usize, address: u64, len: u64, left: u64) {
    if ROOT_VIEW_MISSES[why].fetch_add(1, Ordering::Relaxed) < 8 {
        let what = ["no wrap holds it", "its wrap ends first", "null"][why];
        tracing::warn!(hash, address = format_args!("{address:#x}"), len, left, "metal: a root view {what}");
    }
}

/// Sample the view-table arguments of one translated shader. Enable with
/// `VICTORY_METAL_TRACE_TABLE=<shader hash>`. Record the first few bindings
/// and logarithmically fewer after that.
fn trace_table(hash: &str) -> Option<u64> {
    static HASH: std::sync::OnceLock<Option<String>> = std::sync::OnceLock::new();
    static CALLS: AtomicU64 = AtomicU64::new(0);
    if HASH.get_or_init(|| std::env::var("VICTORY_METAL_TRACE_TABLE").ok()).as_deref() != Some(hash) {
        return None;
    }
    let n = CALLS.fetch_add(1, Ordering::Relaxed) + 1;
    (n <= 16 || n.is_power_of_two()).then_some(n)
}

/// Runs `f` with list `this`'s recording for state-only methods (never calls
/// `memory::translate`, so skips `collecting_into` and timing overhead).
#[inline]
fn with_state(this: This, f: impl FnOnce(&mut Recording)) {
    // SAFETY: called from the list's own methods.
    let list = unsafe { &*this.cast::<List>() };
    let mut r = list.metal.lock().unwrap_or_else(|e| e.into_inner());
    let r = r.get_or_insert_with(Recording::default);
    r.ab = list.ab.load(std::sync::atomic::Ordering::Relaxed);
    f(&mut *r);
}

/// Runs `f` with list `this`'s recording for command methods that may resolve
/// title memory, pinning wraps directly into the current segment's `Pins`.
fn with(this: This, f: impl FnOnce(&mut Recording)) {
    // SAFETY: called from the list's own methods.
    let list = unsafe { &*this.cast::<List>() };
    let mut r = list.metal.lock().unwrap_or_else(|e| e.into_inner());
    let r = r.get_or_insert_with(Recording::default);
    r.ab = list.ab.load(std::sync::atomic::Ordering::Relaxed);
    let epoch = crate::metal::memory::move_epoch();
    if r.current.move_epoch == 0 {
        r.current.move_epoch = epoch;
        r.cache_epoch = epoch;
    } else if r.cache_epoch != epoch {
        r.wrap_cache = [None; 8];
        r.root_cache = [None; 16];
        r.cache_epoch = epoch;
    }
    // Pin directly into `r.current.pins` so wraps already pinned by this
    // segment never touch `PIN_STATE` again.
    let mut pins = std::mem::take(&mut r.current.pins);
    crate::metal::memory::collecting_into(&mut pins, || f(&mut *r));
    r.current.pins = pins;
}

/// The list's segments to submit: those it closed, in order.
pub(crate) fn segments(this: This) -> Vec<Arc<Segment>> {
    // SAFETY: the queue passes lists the title submits.
    let list = unsafe { &*this.cast::<List>() };
    let r = list.metal.lock().unwrap_or_else(|e| e.into_inner());
    r.as_ref().map(|r| r.done.clone()).unwrap_or_default()
}

impl Recording {
    #[inline]
    fn defer_clears_on(&self) -> bool {
        #[cfg(test)]
        if let Some(v) = self.defer_clears_test {
            return v;
        }
        // In-run A/B (`VICTORY_AB=VICTORY_METAL_DEFER_CLEARS:<s>`): the list's side, taken at its reset, so one
        // list records all of its clears in one mode (pending clears never outlive the list's segments).
        crate::ab::flag_at("VICTORY_METAL_DEFER_CLEARS", self.ab, defer_clears(), |v| parse_defer_clears(Some(v)))
    }

    /// The bound pipeline's Metal pipeline on this list's side.
    fn metal_pipeline<'a>(&self) -> Option<&'a MetalPipeline> {
        crate::pipeline::metal_pipeline_side(self.pipeline as This, self.ab)
    }

    fn reset_pass_state(&mut self) {
        self.pass_rpipe = None;
        self.pass_raster = None;
        self.pass_vp_dirty = true;
        self.pass_sc_dirty = true;
        self.pass_blend_dirty = true;
        self.pass_sref_dirty = true;
        self.pass_vb_valid = 0;
    }

    fn set_targets(&mut self, colors: Vec<Option<RtvRecord>>, depth: Option<RtvRecord>) {
        self.colors = colors;
        self.depth = depth;
        self.pass_key_dirty = true;
    }

    fn set_viewports(&mut self, viewports: impl IntoIterator<Item = [f32; 6]>) {
        self.viewports.clear();
        self.viewports.extend(viewports);
        self.pass_vp_dirty = true;
        self.pass_key_dirty |= self.pass.as_ref().is_some_and(|key| key.no_target_size != (0, 0));
    }

    fn set_scissors(&mut self, scissors: impl IntoIterator<Item = [u32; 4]>) {
        self.scissors.clear();
        self.scissors.extend(scissors);
        self.pass_sc_dirty = true;
        self.pass_key_dirty |= self.pass.as_ref().is_some_and(|key| key.no_target_size != (0, 0));
    }

    #[track_caller]
    fn translate_cached(&mut self, va: u64, len: u64) -> Option<crate::metal::memory::Place> {
        if va != 0
            && let Some(end_need) = va.checked_add(len.max(1))
        {
            for entry in &self.wrap_cache {
                if let Some((start, end, base)) = *entry
                    && va >= start
                    && end_need <= end
                {
                    let d = va - start;
                    return Some(crate::metal::memory::Place {
                        handle: base.handle,
                        offset: base.offset + d,
                        wrap_offset: d,
                        gpu: base.gpu + d,
                        left: (end - va) as usize,
                        id: base.id,
                        wrap_id: base.wrap_id,
                    });
                }
            }
        }
        let (p, is_single) = crate::metal::memory::translate_checked(va, len)?;
        if is_single && va != 0 && (p.left as u64) >= len && p.offset >= p.wrap_offset && p.gpu >= p.wrap_offset {
            let start = va - p.wrap_offset;
            let end = va + p.left as u64;
            let base = crate::metal::memory::Place {
                handle: p.handle,
                offset: p.offset - p.wrap_offset,
                wrap_offset: 0,
                gpu: p.gpu - p.wrap_offset,
                left: (end - start) as usize,
                id: p.id,
                wrap_id: p.wrap_id,
            };
            let slot = self.wrap_cache_next & 7;
            self.wrap_cache[slot] = Some((start, end, base));
            self.wrap_cache_next = self.wrap_cache_next.wrapping_add(1);
        }
        Some(p)
    }

    fn translate_root_view_cached(&mut self, va: u64) -> Option<crate::metal::memory::Place> {
        if va == 0 {
            return None;
        }
        for entry in &self.root_cache {
            if let Some((cached_va, place)) = *entry
                && cached_va == va
            {
                return Some(place);
            }
        }
        let p = crate::metal::memory::translate_root_view(va)?;
        let slot = self.root_cache_next & 15;
        self.root_cache[slot] = Some((va, p));
        self.root_cache_next = self.root_cache_next.wrapping_add(1);
        Some(p)
    }

    fn end_pass(&mut self) {
        if self.pass.take().is_some() {
            self.pass_shadow_atlas = false;
            self.pass_target_count = 0;
            self.current.stream.end_pass();
            self.reset_pass_state();
        }
    }

    /// Closes the current segment (its pass ended, its stream sealed) into
    /// `done`.
    #[cfg_attr(not(test), allow(dead_code))]
    fn close(&mut self) {
        self.close_with(Vec::new());
    }

    fn note_texback(&mut self, resource: This) {
        if !crate::texback::wanted(resource)
            || self.texback_targets.iter().any(|t| t.owner() == resource as usize && t.valid())
        {
            return;
        }
        if let Some(target) = crate::texback::MetalTarget::new(resource) {
            self.texback_targets.push(target);
        }
    }

    fn emit_clear(&mut self, c: PendingClear, why: &'static str) {
        if c.size.0 >= 1280 && big_clear_log() {
            static N: AtomicU64 = AtomicU64::new(0);
            if N.fetch_add(1, Ordering::Relaxed) < 24 {
                tracing::info!(why, depth = c.depth, size = ?c.size, format = c.tex.format, frame = crate::frame::current(), "metal: a large clear ran as its own pass");
            }
        }
        let mut a = c.a;
        let first = a.slice;
        let layered = c.slice_count > 1 && c.tex.kind != crate::metal::texture::kind::THREE;
        if c.depth {
            let has_stencil = format::has_stencil(c.tex.format);
            let defer = self.defer_clears_on();
            // Under `DEFER_CLEARS`, omit the uncleared depth or stencil plane
            // on partial standalone `ClearDSV` passes to avoid loading and
            // storing the untouched plane of `Depth32Float_Stencil8`.
            let (emit_d, emit_s) = if defer {
                (c.flags & 1 != 0, has_stencil && (c.flags & 2 != 0))
            } else {
                (true, has_stencil)
            };
            if !emit_d && !emit_s {
                return;
            }
            let emit = |stream: &mut crate::metal::Stream, base: Attachment, layers: u32| {
                let depth = emit_d.then(|| (Attachment { load: if c.flags & 1 != 0 { 1 } else { 0 }, ..base }, c.dval));
                let stencil = emit_s.then(|| (Attachment { load: if c.flags & 2 != 0 { 1 } else { 0 }, ..base }, c.sval));
                stream.pass(&[], depth, stencil, c.size, 1, layers);
                stream.end_pass();
            };
            if layered && first == 0 {
                emit(&mut self.current.stream, a, c.slice_count);
            } else if layered
                && let Some(v) = c.tex.view((c.view_format, c.tex.kind, 0, c.tex.mips, u32::from(first), c.slice_count, 0))
            {
                a.texture = v.handle;
                a.slice = 0;
                emit(&mut self.current.stream, a, c.slice_count);
            } else {
                for s in 0..c.slice_count {
                    a.slice = first + s as u16;
                    emit(&mut self.current.stream, a, 1);
                }
            }
        } else {
            a.load = 1;
            if layered && first == 0 {
                self.current.stream.pass(&[(a, c.color)], None, None, c.size, 1, c.slice_count);
                self.current.stream.end_pass();
            } else if layered
                && let Some(v) = c.tex.view((c.view_format, c.tex.kind, 0, c.tex.mips, u32::from(first), c.slice_count, 0))
            {
                a.texture = v.handle;
                a.slice = 0;
                self.current.stream.pass(&[(a, c.color)], None, None, c.size, 1, c.slice_count);
                self.current.stream.end_pass();
            } else {
                for s in 0..c.slice_count {
                    a.slice = first + s as u16;
                    self.current.stream.pass(&[(a, c.color)], None, None, c.size, 1, 1);
                    self.current.stream.end_pass();
                }
            }
        }
        self.current.keep.push(c.tex);
    }

    fn flush_pending_clears(&mut self, why: &'static str) {
        if self.pending_clears.is_empty() {
            return;
        }
        self.end_pass();
        let pending = std::mem::take(&mut self.pending_clears);
        for c in pending {
            self.emit_clear(c, why);
        }
    }

    fn flush_clears_for(&mut self, resource: This) {
        if self.pending_clears.is_empty() {
            return;
        }
        let memory = if self.defer_clears_on() {
            resource_texture_memory(resource)
        } else {
            0
        };
        self.flush_clears_for_key(resource, memory, 0);
    }

    fn flush_clears_for_key(&mut self, resource: This, memory: usize, handle: Handle) {
        if self.pending_clears.is_empty() {
            return;
        }
        if !self.pending_clears.iter().any(|c| clear_matches_resource(c, resource, memory, handle)) {
            return;
        }
        self.end_pass();
        let mut keep = Vec::new();
        let pending = std::mem::take(&mut self.pending_clears);
        for c in pending {
            if clear_matches_resource(&c, resource, memory, handle) {
                self.emit_clear(c, "its resource is used");
            } else {
                keep.push(c);
            }
        }
        self.pending_clears = keep;
    }

    /// Flushes any pending clears overlapping `(resource, memory, handle, level, slice..slice+slice_count)`
    /// in FIFO order, leaving all disjoint pending clears deferred.
    fn flush_overlapping_clears(
        &mut self,
        resource: This,
        memory: usize,
        handle: Handle,
        level: u16,
        slice: u16,
        slice_count: u32,
    ) {
        if self.pending_clears.is_empty() {
            return;
        }
        if !self
            .pending_clears
            .iter()
            .any(|c| clear_overlaps(c, resource, memory, handle, level, slice, slice_count))
        {
            return;
        }
        self.end_pass();
        let mut keep = Vec::new();
        let pending = std::mem::take(&mut self.pending_clears);
        for c in pending {
            if clear_overlaps(&c, resource, memory, handle, level, slice, slice_count) {
                self.emit_clear(c, "its range is used");
            } else {
                keep.push(c);
            }
        }
        self.pending_clears = keep;
    }

    /// Whether the currently open render pass attaches `resource` (by title
    /// pointer, backing address, or Metal texture handle).
    fn open_pass_uses(&self, resource: This, memory: usize, handle: Handle) -> bool {
        if self.pass.is_none() {
            return false;
        }
        self.pass_targets[..self.pass_target_count]
            .iter()
            .any(|&(r, m, h)| key_matches(r as This, m, h, resource, memory, handle))
    }

    /// Ends the segment here, inside a list: what follows is recorded into a new one, submitted in a command buffer of
    /// its own. Like the end of a list without its copy-backs (`drain_before` uses the stream's drain
    /// command instead, so only its test calls this now). Call it between
    /// commands (`with_state`), never inside `with`.
    #[cfg(test)]
    fn cut_submission(&mut self) {
        self.end_pass();
        self.wrap_cache = [None; 8];
        self.root_cache = [None; 16];
        self.cache_epoch = 0;
        let mut segment = std::mem::take(&mut self.current);
        segment.twin_uses = self.twin_uses.drain().map(|(_, u)| u).collect();
        segment.stream.sealed();
        self.done.push(Arc::new(segment));
        self.current.own_submission = true;
    }

    fn close_with(&mut self, uploads: Vec<Arc<super::Upload>>) {
        self.flush_pending_clears("close_with");
        self.end_pass();
        if !self.texback_targets.is_empty() {
            self.current.stream.barrier();
            for target in self.texback_targets.drain(..) {
                if let Some((back, tex)) = crate::texback::record_metal(&mut self.current.stream, target) {
                    self.current.texbacks.push(back);
                    self.current.keep.push(tex);
                }
            }
            self.current.stream.barrier();
        }
        self.wrap_cache = [None; 8];
        self.root_cache = [None; 16];
        self.cache_epoch = 0;
        let mut segment = std::mem::take(&mut self.current);
        segment.twin_uses = self.twin_uses.drain().map(|(_, u)| u).collect();
        segment.uploads = uploads;
        if crate::query::shadow_visibility() {
            segment.stream.discard_visibility_only();
        }
        segment.stream.sealed();
        if crate::query::metal_census::consumers::on() {
            if self.query_recording == 0 {
                self.query_recording = crate::query::metal_census::consumers::id();
            }
            segment.query_recording = self.query_recording;
        }
        self.done.push(Arc::new(segment));
    }

    /// Tracks a use of depth/stencil texture `t` on `side` (`DEPTH` or `TWIN`),
    /// recording an intra-segment sync when an earlier write in this segment
    /// left the other side newer.
    fn use_depth_twin(&mut self, t: &Arc<MetalTexture>, side: u8, writes: bool) {
        use crate::metal::texture::{BOTH, DEPTH};
        if !format::has_depth(t.format) {
            return;
        }
        let key = Arc::as_ptr(t) as usize;
        let copy = match self.twin_uses.entry(key) {
            std::collections::hash_map::Entry::Vacant(e) => {
                e.insert(TwinUse { depth: t.clone(), first: side, late: None, last: writes.then_some(side) });
                None
            }
            std::collections::hash_map::Entry::Occupied(mut e) => {
                let u = e.get_mut();
                let current = match u.last {
                    None => u.first == side,
                    Some(newer) => newer == BOTH || newer == side,
                };
                let mut copy = (!current).then_some(side == DEPTH);
                if copy.is_some() && u.last.is_none() {
                    u.late = u.late.or(Some(side));
                    copy = None;
                }
                if copy.is_some() {
                    u.last = Some(BOTH);
                }
                if writes {
                    u.last = Some(side);
                }
                copy
            }
        };
        if let Some(to_depth) = copy {
            if self.defer_clears_on() {
                self.flush_clears_for_key(std::ptr::null(), t.memory, t.handle);
            }
            self.end_pass();
            if t.record_twin_sync(to_depth, &mut self.current.stream) {
                self.current.keep.push(t.clone());
            }
        }
    }

    /// Applies depth/stencil descriptor uses collected by `arguments()`.
    fn apply_pending_twin_uses(&mut self) {
        use crate::metal::texture::{DEPTH, TWIN};
        let pending = std::mem::take(&mut self.pending_twin_uses);
        for (t, uav) in pending {
            if self.defer_clears_on() && !self.pending_clears.is_empty() {
                self.flush_clears_for_key(std::ptr::null(), t.memory, t.handle);
            }
            let side = if uav { TWIN } else { DEPTH };
            self.use_depth_twin(&t, side, uav);
        }
    }

    /// The view and sampler heaps' Metal twins; with no view heap bound,
    /// ours (for title memory).
    #[inline]
    fn heap_handles(&self) -> (Handle, Handle) {
        let views = self.view_twin().map_or(0, |t| t.handle());
        let samplers = self.heap_spans[1]
            .map(|(_, _, _, t)| t.handle())
            .or_else(|| (self.heaps[1] != 0).then(|| crate::descriptor::heap(self.heaps[1] as This).metal().map(|t| t.handle())).flatten())
            .unwrap_or(0);
        (views, samplers)
    }

    /// The bound view heap's Metal twin, else ours.
    #[inline]
    fn view_twin(&self) -> Option<&'static crate::descriptor::metal::MetalHeap> {
        if let Some((_, _, _, t)) = self.heap_spans[0] {
            return Some(t);
        }
        match self.heaps[0] {
            0 => crate::descriptor::metal::own(),
            h => crate::descriptor::heap(h as This).metal(),
        }
    }

    /// The bound heap holding `handle`: its start, and which.
    fn heap_of(&self, handle: u64) -> Option<(u64, usize)> {
        for (i, span) in self.heap_spans.iter().enumerate() {
            if let Some((start, end, _, _)) = *span
                && handle >= start
                && handle < end
            {
                return Some((start, i));
            }
        }
        self.heaps.iter().enumerate().filter(|(_, h)| **h != 0).find_map(|(i, &h)| {
            let heap = crate::descriptor::heap(h as This);
            heap.index(handle).map(|_| (heap.start, i))
        })
    }

    #[inline]
    fn note_uav_write(&mut self, va: u64, len: u64) {
        if crate::uav_watch::log_on() && va != 0 {
            let pages = crate::watch::tracked_pages(va as usize, len.min(UAV_WRITE_CAP) as usize);
            if pages > 0 {
                crate::uav_watch::note_write(crate::pipeline::shader_hashes(self.pipeline as This), pages);
            }
        }
        record_uav_write(&mut self.current.uav_writes, va, len, crate::watch::PAGE, MAX_UAV_WRITES);
    }

    fn note_uav_table_slot(&mut self, at: u64) {
        // SAFETY: caller verified `at` lies inside a bound descriptor heap (`twin.needs_mirror` just read it).
        let [w0, w1, w2] = unsafe { (at as *const [u32; 3]).read_unaligned() };
        if w0 == 0 {
            return;
        }
        let slot = ((w1.wrapping_mul(0x9e37_79b1) ^ w2) as usize) & 255;
        let cache = self.uav_view_cache.get_or_insert_with(|| Box::new([(0, 0, 0, 0, 0); 256]));
        let entry = cache[slot];
        let (va, len) = if entry.0 == w0 && entry.1 == w1 && entry.2 == w2 {
            (entry.3, entry.4)
        } else {
            let resolved = match crate::descriptor::view(at) {
                Some(pin)
                    if matches!(
                        &*pin,
                        crate::descriptor::View::Unordered(..) | crate::descriptor::View::Placed(true, ..)
                    ) =>
                {
                    crate::descriptor::host::view_layout(&pin)
                        .map_or((0, 0), |(va, len, _)| (va, len.min(UAV_WRITE_CAP)))
                }
                _ => (0, 0),
            };
            cache[slot] = (w0, w1, w2, resolved.0, resolved.1);
            resolved
        };
        if va != 0 && len != 0 {
            self.note_uav_write(va, len);
        }
    }

    /// Stage `stage`'s root arguments into `out` and `arg_fixes` (cleared and
    /// reused by the caller to avoid per-draw/dispatch heap allocations).
    fn arguments_into(
        &mut self,
        p: &crate::pipeline::metal::MetalPipeline,
        stage: usize,
        compute: bool,
        out: &mut Vec<u8>,
        arg_fixes: &mut ArgFixes,
    ) -> bool {
        use crate::metal::stream::ArgFix;
        out.clear();
        arg_fixes.clear();
        let (shader, visibility) = &p.stages[stage];
        let Some(translated) = shader.translated() else { return false };
        let t = &translated.host;
        // `VICTORY_METAL_RT=only`: a program that walks the console's structures, with no replacement taken (a
        // replacement that traces declares its structure slots), has nothing to walk: dropped and counted.
        if compute && crate::mac_switches::metal_rt_only() && walks_cached(&shader.hash) && !t.root_srvs.iter().any(|s| crate::shader_replace::structure_view(t, *s).is_some()) {
            crate::metal::rt::walk_dropped(&shader.hash);
            return false;
        }
        let binding = &p.layout.stages[stage];
        let roots_i = usize::from(compute);
        // `VICTORY_METAL_UAV_WATCH_ONLY` narrows it to the pipelines it names.
        // In-run A/B (`VICTORY_AB=VICTORY_METAL_UAV_WATCH[=<mode B>]:<s>`): the list's side (taken at its reset);
        // side B is off when side A watches (mode 2 when side A is off), or the mode given.
        let asked = crate::ab::value_at(
            "VICTORY_METAL_UAV_WATCH",
            self.ab,
            uav_watch(),
            |&m| if m == 0 { 2 } else { 0 },
            |v| parse_uav_watch(Some(v)),
        );
        let uav_watch_mode = match asked {
            0 => 0,
            mode if crate::pipeline::uav_watched(self.pipeline as This) => mode,
            _ => 0,
        };
        if out.capacity() < 192 {
            out.reserve(192 - out.len());
        }
        let seen = |v: Visibility| v == *visibility || v == Visibility::All;
        for (index, param) in p.layout.root.params.iter().enumerate() {
            // Each stage's container carries `layout.root.for_stage(*visibility)`,
            // so its top-level argument buffer holds only parameters visible to
            // this stage (or all stages), in order from offset 0.
            if !seen(param.visibility) {
                continue;
            }
            let index = index as u32;
            match param.kind {
                ParamKind::Constants { dwords } => {
                    let base = out.len();
                    let n = dwords as usize;
                    let mut values_stack = [0u32; 64];
                    let mut values_heap = Vec::new();
                    let values: &mut [u32] = if n <= values_stack.len() {
                        &mut values_stack[..n]
                    } else {
                        values_heap.resize(n, 0);
                        &mut values_heap
                    };
                    if binding.user_data.is_some_and(|(at, _)| at == index) {
                        let mut rp_stack = [(0u64, None); 16];
                        let mut rp_len = 0usize;
                        let mut rp_heap: Vec<(u64, Option<crate::metal::memory::Place>)> = Vec::new();
                        for u in &t.user_data {
                            let root_addr = if u.root == RootType::Descriptor
                                && matches!(
                                    u.dword,
                                    victory_shader::emit::ROOT_SRV_VIEW
                                        | victory_shader::emit::ROOT_UAV_VIEW
                                        | victory_shader::emit::ROOT_VIEW_OFFSET
                                )
                                && let Some(Root::View(address)) = self.roots[roots_i].get(usize::from(u.slot))
                                && *address != 0
                            {
                                Some(*address)
                            } else {
                                None
                            };
                            let cached_place = if let Some(address) = root_addr {
                                if let Some(&(_, p)) = rp_stack[..rp_len]
                                    .iter()
                                    .chain(rp_heap.iter())
                                    .find(|&&(a, _)| a == address)
                                {
                                    Some(p)
                                } else {
                                    crate::metal::pages::name_holding(address, 1);
                                    let p = self.translate_root_view_cached(address);
                                    if rp_len < rp_stack.len() {
                                        rp_stack[rp_len] = (address, p);
                                        rp_len += 1;
                                    } else {
                                        rp_heap.push((address, p));
                                    }
                                    Some(p)
                                }
                            } else {
                                None
                            };
                            let value = match cached_place {
                                Some(place) => self.root_view_value(u.dword, place),
                                None => self.user_value(compute, u.slot, u.root, u.dword),
                            };
                            if let Some(v) = values.get_mut(u.index as usize) {
                                let Some(val) = value else { return false };
                                *v = val;
                                if let Some(address) = root_addr {
                                    let byte = base + u.index as usize * 4;
                                    if u.dword == victory_shader::emit::ROOT_VIEW_OFFSET {
                                        arg_fixes.push(ArgFix::WrapOffset { byte, va: address });
                                    } else if u.dword == victory_shader::emit::ROOT_SRV_VIEW
                                        || u.dword == victory_shader::emit::ROOT_UAV_VIEW
                                    {
                                        let is_uav = u.dword == victory_shader::emit::ROOT_UAV_VIEW;
                                        if let Some(first) = self.view_twin().and_then(|tw| tw.pair_first()) {
                                            arg_fixes.push(ArgFix::PairIndex {
                                                byte,
                                                va: address,
                                                first,
                                                uav: is_uav,
                                            });
                                        }
                                        if is_uav && uav_watch_mode >= 1 {
                                            let fallback = cached_place
                                                .flatten()
                                                .map_or(1u64 << 20, |p| (p.left as u64).clamp(4, 1 << 20));
                                            let len = crate::shadow::buffer_holding(address, 1)
                                                .map_or(fallback, |(start, len)| (start + len - address).clamp(4, UAV_WRITE_CAP));
                                            self.note_uav_write(address, len);
                                        }
                                    }
                                }
                            }
                        }
                    }
                    out.extend(values.iter().flat_map(|v| v.to_le_bytes()));
                }
                _ => {
                    let title_slot = binding
                        .root_cbvs
                        .iter()
                        .chain(&binding.root_srvs)
                        .chain(&binding.root_uavs)
                        .find(|(_, at)| *at == index)
                        .map(|(slot, _)| *slot);
                    // The view-stride table (root SRV t255): the view heap
                    // twin's, as the D3D12 path binds its host heap's.
                    let strides = matches!(param.kind, ParamKind::Srv) && title_slot == Some(victory_shader::emit::VIEW_STRIDES);
                    // A replacement shader's table lists and shifts (root SRVs t252 and t253,
                    // `crate::shader_replace`): the fixed buffers, dword i holding i, and zeros.
                    let lists = match title_slot {
                        Some(crate::shader_replace::SLOT_TABLES) if matches!(param.kind, ParamKind::Srv) => {
                            Some(crate::shader_replace::lists().map_or(0, |l| l.0))
                        }
                        Some(crate::shader_replace::SLOT_SHIFTS) if matches!(param.kind, ParamKind::Srv) => {
                            Some(crate::shader_replace::lists().map_or(0, |l| l.1))
                        }
                        _ => None,
                    };
                    // A replacement's structure slot (root SRVs t248 to t251): the header of the Metal top
                    // level built at the address the title's structure view names (`crate::metal::rt::traced`).
                    // And its positions' views (root UAVs u248 to u251: that top level's instance array; u254: the
                    // positions' pool; u252: the ray counters).
                    let positions = title_slot.filter(|_| matches!(param.kind, ParamKind::Uav)).and_then(|s| crate::shader_replace::positions_view(t, s));
                    let traced_view = match positions {
                        Some(crate::shader_replace::Positions::Instances(slot, dword)) => Some((slot, dword)),
                        Some(_) => None,
                        None => title_slot.filter(|_| matches!(param.kind, ParamKind::Srv)).and_then(|s| crate::shader_replace::structure_view(t, s)),
                    };
                    let structure = match traced_view {
                        Some((slot, dword)) => {
                            let s_k = title_slot.map_or(0, |s| s - crate::shader_replace::SLOT_RTAS);
                            let title = match self.roots[roots_i].get(usize::from(slot)) {
                                Some(&Root::Table(table)) => crate::descriptor::view(table + u64::from(dword) * 4)
                                    .as_deref()
                                    .and_then(crate::descriptor::host::structure_location),
                                _ => None,
                            };
                            let Some((header, array, kept)) = crate::metal::rt::traced(title, s_k) else { return false };
                            self.current.structures.extend(kept);
                            Some(if positions.is_some() { array } else { header })
                        }
                        None => match positions {
                            Some(crate::shader_replace::Positions::Pool) => Some(crate::metal::rt::positions_views().map_or(0, |v| v.0)),
                            Some(crate::shader_replace::Positions::Counts) => Some(crate::metal::rt::positions_views().map_or(0, |v| v.1)),
                            _ => None,
                        },
                    };
                    let mut fix = None;
                    let slot_addr = title_slot.map(|s| match self.roots[roots_i].get(usize::from(s)) {
                        Some(Root::View(a)) => Some(*a),
                        _ => None,
                    });
                    let gpu = match slot_addr {
                        _ if strides => self.view_twin().and_then(|t| t.strides()).unwrap_or(0),
                        // A mesh twin's output buffer: the bridge writes it in.
                        _ if title_slot == Some(victory_shader::emit::CV_SLOT) => 0,
                        _ if lists.is_some() => lists.unwrap_or(0),
                        _ if structure.is_some() => structure.unwrap_or(0),
                        Some(Some(address)) if address != 0 => {
                            let fallback: u64 = if matches!(param.kind, ParamKind::Cbv) { 1 << 16 } else { 1 << 20 };
                            let cap: u64 = if matches!(param.kind, ParamKind::Cbv) { 1 << 16 } else { UAV_WRITE_CAP };
                            let len = crate::shadow::buffer_holding(address, 1)
                                .map_or(fallback, |(start, len)| (start + len - address).clamp(4, cap));
                            if matches!(param.kind, ParamKind::Uav) && uav_watch_mode >= 1 {
                                self.note_uav_write(address, len);
                            }
                            crate::metal::pages::name_holding(address, len);
                            // Resolved again at submission (below, `fix`).
                            fix = Some((address, len));
                            match self.translate_cached(address, len) {
                                Some(p) => {
                                    if (p.left as u64) < len {
                                        root_view_note(&shader.hash, 1, address, len, p.left as u64);
                                    }
                                    p.gpu
                                }
                                None => {
                                    root_view_note(&shader.hash, 0, address, len, 0);
                                    crate::metal::pages::no_memory(matches!(param.kind, ParamKind::Uav)).unwrap_or(0)
                                }
                            }
                        }
                        // A null root view (address 0, or never set): ours,
                        // as above, rather than GPU address 0.
                        Some(_) => {
                            root_view_note(&shader.hash, 2, 0, 0, 0);
                            crate::metal::pages::no_memory(matches!(param.kind, ParamKind::Uav)).unwrap_or(0)
                        }
                        // Title memory: the page table, the written-pages
                        // bitmap and the view addresses (`crate::metal::pages`).
                        None => {
                            let memory = self.view_twin().and_then(|t| t.memory());
                            let ours = if binding.memory == Some(index) {
                                memory.map(|(table, _)| table)
                            } else if binding.memory_dirty == Some(index) {
                                crate::metal::pages::bitmap()
                            } else if binding.view_addresses == Some(index) {
                                memory.map(|(_, addresses)| addresses)
                            } else if p.layout.marks.is_some_and(|(marks, _)| marks == index) {
                                self.view_twin().and_then(|t| t.marks())
                            } else if p.layout.marks.is_some_and(|(_, writes)| writes == index) {
                                crate::metal::pages::view_writes()
                            } else {
                                None
                            };
                            ours.unwrap_or(0)
                        }
                    };
                    // 8-byte entries at 8-byte offsets, as the converter
                    // lays them out after an odd count of constants.
                    out.resize(out.len().next_multiple_of(8), 0);
                    if let Some((va, len)) = fix {
                        arg_fixes.push(ArgFix::Gpu { byte: out.len(), va, len });
                    }
                    out.extend(gpu.to_le_bytes());
                }
            }
        }
        // The stage's static samplers' table, after its parameters
        // (`descriptor::metal::static_sampler_table`).
        if p.layout.root.samplers.iter().any(|s| seen(s.visibility)) {
            out.resize(out.len().next_multiple_of(8), 0);
            out.extend(p.static_samplers.get(stage).copied().unwrap_or(0).to_le_bytes());
        }
        // A compute pipeline reading graphics roots is the mesh twin. The mesh
        // stage just mirrored these same title tables and applied their depth
        // and writeback uses in bind_draw. Only its root bytes differ.
        if p.compute && !compute {
            return true;
        }
        // Each table the stage reads: batch-mirror any newly written slots
        // (sharing one `BUILDING` read lock, `WrapCacheGuard`, stripe lock,
        // `VIEWS` read lock, and `USES` update) and record depth-twin uses.
        let mut last_slot: Option<(u8, u64, u64, u64, u64, &'static crate::descriptor::metal::MetalHeap)> = None;
        let mut dirty_twin: Option<&'static crate::descriptor::metal::MetalHeap> = None;
        let mut dirty_stack = [(0u32, 0u64); 32];
        let mut dirty_len = 0usize;
        let mut dirty_heap: Vec<(u32, u64)> = Vec::new();
        let trace = trace_table(&shader.hash);
        let mut bindings = Vec::new();
        for u in translated.used.iter().filter(|u| u.root == RootType::Table) {
            let resolved = match last_slot {
                Some((s, handle, start, end, step, twin)) if s == u.slot => Some((handle, start, end, step, twin)),
                _ => {
                    let found = self.roots[roots_i].get(usize::from(u.slot)).and_then(|r| {
                        let Root::Table(handle) = *r else { return None };
                        for span in self.heap_spans.into_iter().flatten() {
                            if handle >= span.0 && handle < span.1 {
                                return Some((handle, span.0, span.1, span.2, span.3));
                            }
                        }
                        None
                    });
                    if let Some((h, st, en, sp, tw)) = found {
                        last_slot = Some((u.slot, h, st, en, sp, tw));
                    }
                    found
                }
            };
            let mut binding = None;
            if let Some((handle, start, end, step, twin)) = resolved {
                let at = handle + u64::from(u.table_offset_dwords) * 4;
                if at >= start && at < end {
                    let index = ((at - start) / step) as u32;
                    binding = Some((twin, index));
                    let dirty = twin.needs_mirror(index, at);
                    if uav_watch_mode >= 2 && u.kind == victory_shader::native::ResourceType::Uav {
                        self.note_uav_table_slot(at);
                    }
                    if dirty {
                        if dirty_twin.is_some_and(|dt| !std::ptr::eq(dt, twin)) {
                            let prev = dirty_twin.unwrap();
                            if !dirty_heap.is_empty() {
                                prev.sync_indices(&mut dirty_heap);
                                for &(idx, _) in &dirty_heap {
                                    if let Some(dt) = prev.depth_at(idx) {
                                        self.pending_twin_uses.push(dt);
                                    }
                                    if let Some(res) = prev.texback_at(idx) {
                                        self.note_texback(res);
                                    }
                                }
                                dirty_heap.clear();
                            } else {
                                prev.sync_indices(&mut dirty_stack[..dirty_len]);
                                for &(idx, _) in &dirty_stack[..dirty_len] {
                                    if let Some(dt) = prev.depth_at(idx) {
                                        self.pending_twin_uses.push(dt);
                                    }
                                    if let Some(res) = prev.texback_at(idx) {
                                        self.note_texback(res);
                                    }
                                }
                            }
                            dirty_len = 0;
                        }
                        dirty_twin = Some(twin);
                        if !dirty_heap.is_empty() {
                            dirty_heap.push((index, at));
                        } else if dirty_len < dirty_stack.len() {
                            dirty_stack[dirty_len] = (index, at);
                            dirty_len += 1;
                        } else {
                            dirty_heap.extend_from_slice(&dirty_stack);
                            dirty_heap.push((index, at));
                        }
                    } else {
                        if let Some(dt) = twin.depth_at(index) {
                            self.pending_twin_uses.push(dt);
                        }
                        if let Some(res) = twin.texback_at(index) {
                            self.note_texback(res);
                        }
                    }
                }
            }
            if trace.is_some() {
                bindings.push((u, binding));
            }
        }
        if let Some(twin) = dirty_twin {
            if !dirty_heap.is_empty() {
                twin.sync_indices(&mut dirty_heap);
                for &(idx, _) in &dirty_heap {
                    if let Some(dt) = twin.depth_at(idx) {
                        self.pending_twin_uses.push(dt);
                    }
                    if let Some(res) = twin.texback_at(idx) {
                        self.note_texback(res);
                    }
                }
            } else if dirty_len > 0 {
                twin.sync_indices(&mut dirty_stack[..dirty_len]);
                for &(idx, _) in &dirty_stack[..dirty_len] {
                    if let Some(dt) = twin.depth_at(idx) {
                        self.pending_twin_uses.push(dt);
                    }
                    if let Some(res) = twin.texback_at(idx) {
                        self.note_texback(res);
                    }
                }
            }
        }
        if let Some(call) = trace {
            let frame = crate::queue::presented();
            for (u, binding) in bindings {
                let info = binding.and_then(|(heap, index)| {
                    heap.diagnostic_entry(index).map(|(key, wrap, entry)| (index, key, wrap, entry))
                });
                tracing::info!(
                    hash = %shader.hash, frame, call, root_slot = u.slot,
                    register = u.lower_bound, kind = ?u.kind, stride = u.stride,
                    offset_dwords = u.table_offset_dwords, binding = ?info,
                    "metal: traced descriptor table binding"
                );
            }
        }
        // `VICTORY_METAL_VIEW_BYTES=<hash>:<root parameter>:<byte offset>` (a diagnostic): what a program's buffer
        // view holds in title memory.
        if let Some((slot, offset)) = view_bytes_of(&shader.hash)
            && let Some(&Root::Table(table)) = self.roots[roots_i].get(usize::from(slot))
            && let Some(view) = crate::descriptor::view(table + offset)
            && let Some((at, len)) = crate::descriptor::host::buffer_range(&view)
        {
            let mut bytes = vec![0u8; len.min(16 << 20) as usize];
            if crate::host::read_into(at as *const u8, &mut bytes) {
                let mut counts = [0u64; 256];
                for b in &bytes {
                    counts[usize::from(*b)] += 1;
                }
                let mut most: Vec<(u64, usize)> = counts.iter().copied().zip(0..).filter(|c| c.0 > 0).collect();
                most.sort_by(|a, b| b.cmp(a));
                let text: Vec<String> = most.iter().take(6).map(|(n, v)| format!("{v:#04x} x {n}")).collect();
                // `VICTORY_METAL_VIEW_BYTES_FILE=<path>`: the bytes as they are now, written over each time.
                if let Ok(path) = std::env::var("VICTORY_METAL_VIEW_BYTES_FILE") {
                    let _ = std::fs::write(path, &bytes);
                }
                tracing::info!(hash = %shader.hash, "view bytes: {len} bytes at {at:#x}, the byte values most seen: {}", text.join(", "));
            }
        }
        // A replaced program (`VICTORY_SHADER_REPLACE`): the views its tables hold, said once.
        if t.root_srvs.contains(&crate::shader_replace::SLOT_TABLES) && crate::shader_replace::logs_views(&shader.hash) {
            let views: Vec<String> = translated
                .used
                .iter()
                .filter(|u| u.root == RootType::Table)
                .filter_map(|u| {
                    let Some(&Root::Table(handle)) = self.roots[roots_i].get(usize::from(u.slot)) else { return None };
                    let (start, _, step, twin) = self.heap_spans.into_iter().flatten().find(|s| handle >= s.0 && handle < s.1)?;
                    let index = ((handle + u64::from(u.table_offset_dwords) * 4 - start) / step) as usize;
                    let (entry, stride) = twin.peek(index)?;
                    Some(format!(
                        "{}+{:#x}:{:?} slot {index} stride {stride:#x} buffer {} typed {} bytes {}",
                        u.slot,
                        u.table_offset_dwords * 4,
                        u.kind,
                        entry.gpu != 0,
                        entry.view != 0,
                        entry.metadata & 0xffff_ffff
                    ))
                })
                .collect();
            tracing::info!(
                hash = %shader.hash,
                views = %views.join("; "),
                "shader replacement views: root parameter+byte offset:kind, the twin's slot, its view-stride dword (bit 31: an integer format) and entry, at the program's 64th bind"
            );
        }
        true
    }

    fn root_view_value(&self, dword: u32, place: Option<crate::metal::memory::Place>) -> Option<u32> {
        if dword == victory_shader::emit::ROOT_VIEW_OFFSET {
            return Some(place.map_or(0, |p| p.wrap_offset as u32));
        }
        let uav = u32::from(dword == victory_shader::emit::ROOT_UAV_VIEW);
        Some(self.view_twin().and_then(|t| t.pair_index(place.and_then(|p| p.id))).map_or(0, |index| index + uav))
    }

    /// A user-data dword as the D3D12 path computes it (`draw::State::user_value`).
    fn user_value(&mut self, compute: bool, slot: u8, root: RootType, dword: u32) -> Option<u32> {
        let roots_i = usize::from(compute);
        Some(match (self.roots[roots_i].get(usize::from(slot)), root) {
            (_, RootType::Other(victory_shader::emit::USER_DISPATCH_THREADS)) => {
                self.thread_counts.get(dword as usize).copied().unwrap_or(0)
            }
            // mac: the host's frame time, as f32 bits (`crate::exposure_rate`).
            (_, RootType::Other(victory_shader::emit::USER_FRAME_SECONDS)) => {
                let step = crate::exposure_rate::step_bits();
                static TRACE: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
                if *TRACE.get_or_init(|| std::env::var("VICTORY_METAL_EXPOSURE_TRACE").as_deref() == Ok("1")) {
                    static SAMPLES: std::sync::atomic::AtomicU32 = std::sync::atomic::AtomicU32::new(0);
                    let sample = SAMPLES.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                    if sample < 512 || sample.is_multiple_of(120) {
                        tracing::info!(sample, frame = crate::queue::presented(), dt = f32::from_bits(step),
                            "metal exposure USER_FRAME_SECONDS packed");
                    }
                }
                step
            }
            // A replacement shader's host-computed words, by the reference numbering
            // (`crate::shader_replace::REPLACE_TAG`): the first group of a dispatch in parts, 0.
            (_, RootType::Other(kind)) if crate::shader_replace::host_word(kind).is_some() => {
                crate::shader_replace::host_word(kind).unwrap_or(0)
            }
            // A root view the shader reads through the heap
            // (`victory_shader::emit`, "Root SRVs and root UAVs"): the raw
            // view of the wrap (or contiguous multi-wrap span) holding the
            // root address, which the view heap's twin keeps in its pairs,
            // and the address's offset in it. No wrap holds it: the null pair,
            // which reads 0.
            (Some(Root::View(address)), RootType::Descriptor)
                if dword == victory_shader::emit::ROOT_SRV_VIEW
                    || dword == victory_shader::emit::ROOT_UAV_VIEW
                    || dword == victory_shader::emit::ROOT_VIEW_OFFSET =>
            {
                let address = *address;
                if address != 0 {
                    crate::metal::pages::name_holding(address, 1);
                }
                let place = (address != 0).then(|| self.translate_root_view_cached(address)).flatten();
                return self.root_view_value(dword, place);
            }
            (Some(Root::View(address)), RootType::Descriptor) if dword < 2 => {
                // The shader reads title memory there through the page table:
                // named, as the D3D12 path makes sure a copy holds it.
                if dword == 0 && *address != 0 {
                    crate::metal::pages::name_holding(*address, 1);
                }
                (address >> (32 * dword)) as u32
            }
            (Some(Root::Table(handle)), RootType::Table) => {
                self.heap_of(*handle).map_or(0, |(start, _)| (handle - start) as u32)
            }
            (Some(Root::Constants(c)), RootType::Constants) => c.get(dword as usize).copied().unwrap_or(0),
            _ => 0,
        })
    }

    /// `VICTORY_METAL_PASS_SKIP`: whether the draws to the bound targets are left out in this frame (a depth-only
    /// target of a size a rule names), counted; with `report` the draws are counted by target size.
    fn pass_skipped(&mut self) -> bool {
        use std::sync::atomic::Ordering::Relaxed;
        let rules = pass_skip_rules(self.ab);
        let report = pass_skip_report();
        if rules.is_empty() && !report {
            return false;
        }
        let colors = self.colors.iter().filter(|c| c.is_some()).count();
        let Some((rec, is_depth)) =
            self.depth.map(|d| (d, true)).or_else(|| self.colors.iter().copied().flatten().next().map(|c| (c, false)))
        else {
            return false;
        };
        let frame = crate::frame::current();
        let key = rec.key();
        let (size, skip) = match self.pass_skip_memo {
            Some((k, n, f, size, skip)) if k == key && n == colors && f == frame => (size, skip),
            _ => {
                let size = attachment(&rec, is_depth).map_or((0, 0), |(_, _, size, _, _)| size);
                let skip = is_depth && colors == 0 && pass_skip_frame(rules, size, frame);
                self.pass_skip_memo = Some((key, colors, frame, size, skip));
                (size, skip)
            }
        };
        if report {
            let mut seen = PASS_SEEN.lock().unwrap_or_else(|e| e.into_inner());
            match seen.iter_mut().find(|(k, _)| *k == (size.0, size.1, colors)) {
                Some((_, n)) => *n += 1,
                None => seen.push(((size.0, size.1, colors), 1)),
            }
        }
        if skip {
            PASS_SKIP_DRAWS.fetch_add(1, Relaxed);
        }
        pass_skip_log(frame);
        skip
    }

    /// Opens the render pass the targets need, unless it is open.
    #[inline]
    fn pass(&mut self) -> bool {
        if self.pass.is_some() && !self.pass_key_dirty {
            return true;
        }
        self.update_pass()
    }

    /// Rechecks the key after a state change, or opens a new pass.
    fn update_pass(&mut self) -> bool {
        let mut no_target_size = (0, 0);
        if self.colors.iter().all(|c| c.is_none()) && self.depth.is_none() {
            no_target_size = self
                .viewports
                .first()
                .map(|v| ((v[0] + v[2]).ceil().clamp(0.0, 16384.0) as u32, (v[1] + v[3]).ceil().clamp(0.0, 16384.0) as u32))
                .filter(|&(w, h)| w > 0 && h > 0)
                .or_else(|| {
                    self.scissors
                        .first()
                        .map(|s| ((s[0] + s[2]).min(16384), (s[1] + s[3]).min(16384)))
                        .filter(|&(w, h)| w > 0 && h > 0)
                })
                .unwrap_or((0, 0));
        }
        let key = PassKey {
            colors: std::array::from_fn(|i| self.colors.get(i).copied().flatten().map(|r| r.key())),
            depth: self.depth.map(|r| r.key()),
            no_target_size,
        };
        if self.pass == Some(key) {
            self.pass_key_dirty = false;
            return true;
        }
        self.end_pass();
        let mut color_meta: Vec<Option<(This, Attachment, Arc<MetalTexture>, u32, u64)>> = Vec::with_capacity(self.colors.len());
        let mut size = (0, 0);
        let mut layers = u32::MAX;
        let mut back_colors = Vec::new();
        for record in &self.colors {
            match record.and_then(|r| attachment(&r, false).map(|x| (r.resource, x))) {
                Some((res, (a, t, dims, slice_count, view_format))) => {
                    // What every target holds, as D3D12 renders only
                    // there (a store past a smaller target faults).
                    size = smallest(size, dims);
                    let eff_layers = if t.kind == crate::metal::texture::kind::THREE && a.slice > 0 { 1 } else { slice_count };
                    layers = layers.min(eff_layers);
                    t.written.store(crate::frame::current(), Ordering::Relaxed);
                    crate::metal::texture::note_target(&t);
                    if crate::texback::wanted(res) {
                        back_colors.push(res);
                    }
                    color_meta.push(Some((res, a, t, slice_count, view_format)));
                }
                None => color_meta.push(None),
            }
        }
        for res in back_colors {
            self.note_texback(res);
        }
        let depth = self.depth.and_then(|r| {
            let (_, words) = r.key();
            let (a, t, dims, slice_count, view_format) = attachment(&r, true)?;
            let has_stencil = format::has_stencil(t.format);
            let read_only = words[0] != 0 && (words[3] & 1 != 0) && (!has_stencil || (words[3] & 2 != 0));
            Some((r.resource, a, t, dims, slice_count, view_format, has_stencil, !read_only))
        });
        if let Some((_, _, ref t, _, _, _, _, writes)) = depth {
            self.use_depth_twin(t, crate::metal::texture::DEPTH, writes);
        }
        let mut depth = depth.map(|(res, a, t, dims, slice_count, view_format, stencil, _)| {
            size = smallest(size, dims);
            let eff_layers = if t.kind == crate::metal::texture::kind::THREE && a.slice > 0 { 1 } else { slice_count };
            layers = layers.min(eff_layers);
            (res, a, t, view_format, stencil)
        });
        if layers == u32::MAX || layers == 0 {
            layers = 1;
        }
        let mut pass_attachments = [(std::ptr::null::<std::ffi::c_void>() as This, 0usize, 0 as Handle, 0u16, 0u16, 0u32); 9];
        let mut n_pass_attachments = 0usize;
        let mut colors = Vec::with_capacity(color_meta.len());
        for entry in color_meta {
            let (a, clear_color) = match entry {
                Some((res, mut a, t, slice_count, view_format)) => {
                    let orig_tex = a.texture;
                    let orig_slice = a.slice;
                    if n_pass_attachments < pass_attachments.len() {
                        pass_attachments[n_pass_attachments] = (res, t.memory, t.handle, a.level, orig_slice, layers);
                        n_pass_attachments += 1;
                    }
                    let mut cval = [0.0; 4];
                    if let Some(pos) = self.pending_clears.iter().position(|c| {
                        !c.depth
                            && c.a.texture == orig_tex
                            && c.a.level == a.level
                            && c.a.slice == orig_slice
                            && c.slice_count == slice_count
                            && slice_count == layers
                    }) {
                        let c = self.pending_clears.remove(pos);
                        a.load = 1;
                        cval = c.color;
                    }
                    if layers > 1 && a.slice > 0 {
                        if let Some(v) = t.view((view_format, t.kind, 0, t.mips, u32::from(a.slice), layers, 0)) {
                            a.texture = v.handle;
                            a.slice = 0;
                        } else {
                            layers = 1;
                        }
                    }
                    self.current.keep.push(t);
                    (a, cval)
                }
                None => (Attachment::default(), [0.0; 4]),
            };
            colors.push((a, clear_color));
        }
        let depth = depth.take().map(|(res, mut a, t, view_format, stencil)| {
            let orig_tex = a.texture;
            let orig_slice = a.slice;
            if n_pass_attachments < pass_attachments.len() {
                pass_attachments[n_pass_attachments] = (res, t.memory, t.handle, a.level, orig_slice, layers);
                n_pass_attachments += 1;
            }
            let mut d_load = 0u8;
            let mut s_load = 0u8;
            let mut dval = 1.0f32;
            let mut sval = 0u8;
            if let Some(pos) = self.pending_clears.iter().position(|c| {
                c.depth
                    && c.a.texture == orig_tex
                    && c.a.level == a.level
                    && c.a.slice == orig_slice
                    && c.slice_count == layers
            }) {
                let c = self.pending_clears.remove(pos);
                if c.flags & 1 != 0 {
                    d_load = 1;
                    dval = c.dval;
                }
                if c.flags & 2 != 0 {
                    s_load = 1;
                    sval = c.sval;
                }
            }
            if layers > 1 && a.slice > 0 {
                if let Some(v) = t.view((view_format, t.kind, 0, t.mips, u32::from(a.slice), layers, 0)) {
                    a.texture = v.handle;
                    a.slice = 0;
                } else {
                    layers = 1;
                }
            }
            self.current.keep.push(t);
            let d = Attachment { load: d_load, ..a };
            let s = Attachment { load: s_load, ..a };
            (d, dval, stencil.then_some((s, sval)))
        });
        // Flush remaining pending clears before starting this pass: all of them
        // by default, or only those overlapping this pass's attachments under
        // `VICTORY_METAL_DEFER_CLEARS=1`.
        if !self.pending_clears.is_empty() {
            if self.defer_clears_on() {
                let mut keep = Vec::new();
                let rest = std::mem::take(&mut self.pending_clears);
                for c in rest {
                    let overlaps = pass_attachments[..n_pass_attachments]
                        .iter()
                        .any(|&(res, mem, h, lvl, sl, cnt)| clear_overlaps(&c, res, mem, h, lvl, sl, cnt));
                    if overlaps {
                        self.emit_clear(c, "another pass opens");
                    } else {
                        keep.push(c);
                    }
                }
                self.pending_clears = keep;
            } else {
                let rest = std::mem::take(&mut self.pending_clears);
                for c in rest {
                    self.emit_clear(c, "another pass opens");
                }
            }
        }
        if colors.iter().all(|(a, _)| a.texture == 0) && depth.is_none() {
            if no_target_size == (0, 0) {
                return false;
            }
            size = no_target_size;
            colors.clear();
            layers = 1;
        }
        self.current.stream.pass(
            &colors,
            depth.as_ref().map(|&(d, dval, _)| (d, dval)),
            depth.as_ref().and_then(|&(_, _, s)| s),
            size,
            1,
            layers,
        );
        self.pass_target_count = n_pass_attachments;
        for (i, &(res, mem, h, _, _, _)) in pass_attachments[..n_pass_attachments].iter().enumerate() {
            self.pass_targets[i] = (res as usize, mem, h);
        }
        self.pass = Some(key);
        self.pass_key_dirty = false;
        self.pass_shadow_atlas = mesh_cv_shadow_atlas(
            size,
            depth.is_some_and(|(_, _, stencil)| stencil.is_none()) && colors.iter().all(|(a, _)| a.texture == 0),
            layers,
        );
        self.reset_pass_state();
        true
    }

    /// Records the draw's state and arguments for the caller's ready pipeline.
    fn bind_draw(&mut self, p: &MetalPipeline) -> bool {
        self.bind_draw_rects(p, None)
    }

    /// Records the draw's state and arguments; when `expand` is `Some((rects, first))`,
    /// expands per-vertex input-layout rectangle buffers (`p.rect_inputs`) into shared
    /// Metal staging buffers for a triangle-list draw of `rects * 6` vertices from 0.
    fn bind_draw_rects(&mut self, p: &MetalPipeline, expand: Option<(u32, u32)>) -> bool {
        if p.compute || self.pass_skipped() {
            return false;
        }
        self.pending_twin_uses.clear();
        let heaps = self.heap_handles();
        let n_stages = p.stages.len();
        let mut stages = std::mem::take(&mut self.stage_args);
        if stages.len() < n_stages {
            stages.resize_with(n_stages, || (RenderStage::Vertex, Vec::new(), Vec::new()));
        }
        let mut ok_stages = true;
        for i in 0..n_stages {
            let stage = match p.stages[i].1 {
                Visibility::Pixel => RenderStage::Fragment,
                Visibility::Mesh => RenderStage::Mesh,
                // The converter's geometry emulation runs the vertex
                // program as an object program.
                _ if p.geometry.is_some() => RenderStage::Object,
                _ => RenderStage::Vertex,
            };
            let entry = &mut stages[i];
            entry.0 = stage;
            if !self.arguments_into(p, i, false, &mut entry.1, &mut entry.2) {
                ok_stages = false;
                break;
            }
        }
        if !ok_stages {
            self.stage_args = stages;
            return false;
        }
        self.apply_pending_twin_uses();
        if !self.pass() {
            self.stage_args = stages;
            return false;
        }
        // Prepare any expanded rectangle vertex buffers before writing into stream.
        let mut expanded_slots: Vec<(u32, Handle, u32)> = Vec::new();
        if let Some((rects, first)) = expand {
            let Some(m) = crate::metal::metal() else {
                self.stage_args = stages;
                return false;
            };
            for slot in 0..16u32 {
                if p.vertex_slots & (1 << slot) == 0 {
                    continue;
                }
                let elems: Vec<(u32, u32)> = p
                    .rect_inputs
                    .iter()
                    .filter(|&&(s, _, _)| s == slot)
                    .map(|&(_, off, fmt)| (off, fmt))
                    .collect();
                if elems.is_empty() {
                    continue;
                }
                let Some(v) = self.vertex[slot as usize].filter(|v| v.address != 0 && v.stride > 0) else {
                    continue;
                };
                let stride = v.stride as usize;
                let out_bytes = (rects as usize).saturating_mul(6).saturating_mul(stride);
                if out_bytes == 0 {
                    continue;
                }
                let Some(buf) = m.new_buffer(out_bytes.next_multiple_of(65536)) else {
                    self.stage_args = stages;
                    return false;
                };
                let src_va = v.address + u64::from(first) * u64::from(v.stride);
                self.current.rect_expands.push(RectExpand {
                    src_va,
                    dst_ptr: buf.cpu as *mut u8,
                    rects: rects as usize,
                    stride,
                    elements: elems,
                    handle: buf.handle,
                });
                expanded_slots.push((slot, buf.handle, v.stride));
            }
        }
        let s = &mut self.current.stream;
        if self.pass_rpipe != Some((p.handle, p.depth)) {
            s.render_pipeline(p.handle, p.depth);
            self.pass_rpipe = Some((p.handle, p.depth));
        }
        let r = p.raster;
        let rkey = (r.cull, r.winding, r.fill, r.bias.map(f32::to_bits), r.clip);
        if self.pass_raster != Some(rkey) {
            s.raster(r.cull, r.winding, r.fill, r.bias, r.clip);
            self.pass_raster = Some(rkey);
        }
        if self.pass_vp_dirty && !self.viewports.is_empty() {
            s.viewports(&self.viewports);
            self.pass_vp_dirty = false;
        }
        if self.pass_sc_dirty && !self.scissors.is_empty() {
            s.scissors(&self.scissors);
            self.pass_sc_dirty = false;
        }
        if self.pass_blend_dirty {
            s.blend_color(self.blend.unwrap_or([1.0; 4]));
            self.pass_blend_dirty = false;
        }
        if self.pass_sref_dirty {
            s.stencil_ref(self.stencil, self.stencil);
            self.pass_sref_dirty = false;
        }
        // An input layout's slots: the title's buffers in title memory; a
        // slot left unbound reads zeros, as on D3D12. Skip re-emitting when
        // all needed slots were already emitted in this open pass and did not change.
        let need_vb = p.vertex_slots != 0
            && (expand.is_some() || (self.pass_vb_valid & p.vertex_slots) != p.vertex_slots);
        if need_vb {
            let zeros = crate::metal::pages::zeros().unwrap_or(0);
            let mut fixes = [(0usize, 0u64, 0u64); 16];
            let mut n_fixes = 0usize;
            let mut buffers = [(0u32, 0 as Handle, 0u64, 0u32); 16];
            let mut n_bufs = 0usize;
            for slot in 0..16u32 {
                if p.vertex_slots & (1 << slot) == 0 {
                    continue;
                }
                let k = n_bufs;
                buffers[n_bufs] = if let Some(&(_, handle, stride)) = expanded_slots.iter().find(|&&(es, _, _)| es == slot) {
                    (slot, handle, 0, stride)
                } else {
                    let v = self.vertex[slot as usize].filter(|v| v.address != 0);
                    let place = v
                        .inspect(|v| crate::metal::pages::name_holding(v.address, u64::from(v.size)))
                        .and_then(|v| Some((self.translate_cached(v.address, u64::from(v.size))?, v.stride)));
                    match (place, v) {
                        (Some((p, stride)), Some(v)) => {
                            fixes[n_fixes] = (k, v.address, u64::from(v.size));
                            n_fixes += 1;
                            (slot, p.handle, p.offset, stride)
                        }
                        _ => (slot, zeros, 0, 0),
                    }
                };
                n_bufs += 1;
            }
            let s = &mut self.current.stream;
            s.vertex_buffers(&buffers[..n_bufs]);
            // Per buffer k: its handle and offset, operands 2 + 4k and 3 + 4k.
            for &(k, va, len) in &fixes[..n_fixes] {
                s.fix_place(2 + 4 * k, 3 + 4 * k, va, len);
            }
            if expand.is_some() {
                self.pass_vb_valid &= !p.vertex_slots;
            } else {
                self.pass_vb_valid |= p.vertex_slots;
            }
        }
        let s = &mut self.current.stream;
        for (stage, args, fixes) in &stages[..n_stages] {
            s.args(*stage, heaps, args);
            s.fix_bytes(fixes);
        }
        self.stage_args = stages;
        if crate::ambient_estimate::on()
            && crate::pipeline::ambient_role(self.pipeline as This) & crate::ambient::DRAWS_SKY != 0
            && let Some(Some(sky)) = self.colors.first()
        {
            crate::ambient_estimate::metal_sky_drawn(sky.resource);
        }
        true
    }

    /// Runs `VICTORY_AMBIENT=estimate` passes on Metal right after matching
    /// compute dispatches (matching `draw::State::ambient`).
    fn ambient(&mut self, p: &crate::pipeline::metal::MetalPipeline) {
        use crate::descriptor::View;
        use victory_shader::native::ResourceType;
        if !crate::ambient_estimate::on() {
            return;
        }
        let role = crate::pipeline::ambient_role(self.pipeline as This);
        let estimate = crate::ambient_estimate::roles();
        if role & (crate::ambient::RESOLVES | crate::ambient::ENDS_REFLECTIONS | estimate) == 0 {
            return;
        }
        let Some((shader, _)) = p.stages.first() else { return };
        let Some(translated) = shader.translated() else { return };
        let image = |kind: ResourceType, (slot, offset): (u8, u32)| -> Option<This> {
            translated.used.iter().find(|u| {
                u.kind == kind && u.root == RootType::Table && (u.slot, u.table_offset_dwords) == (slot, offset)
            })?;
            let Some(Root::Table(table)) = self.roots[1].get(usize::from(slot)) else {
                return None;
            };
            let pin = crate::descriptor::view(table + u64::from(offset) * 4)?;
            let placed = crate::descriptor::host::placed_texture(&pin);
            let texture = match (placed.as_ref().unwrap_or(&pin), kind) {
                (&View::Unordered(r, ..), ResourceType::Uav) => r,
                (&View::Shader(r, _), ResourceType::Srv) => r,
                _ => 0,
            };
            (texture != 0).then_some(texture as This)
        };
        if role & crate::ambient_estimate::KEEPS != 0 {
            if let Some(radiance) = image(ResourceType::Uav, crate::ambient_estimate::RADIANCE) {
                if self.defer_clears_on() {
                    self.flush_clears_for(radiance);
                }
                crate::ambient_estimate::metal_keep(&mut self.current.stream, &mut self.current.keep, radiance);
            }
        } else if role & crate::ambient_estimate::LIGHTS_AIR != 0 {
            if let Some(scattered) = image(ResourceType::Uav, crate::ambient_estimate::AIR) {
                if self.defer_clears_on() {
                    self.flush_clears_for(scattered);
                }
                crate::ambient_estimate::metal_air(&mut self.current.stream, &mut self.current.keep, scattered);
            }
        } else if role & crate::ambient::RESOLVES != 0 {
            if let Some(light) = image(ResourceType::Uav, crate::ambient::LIGHT) {
                let depth = image(ResourceType::Srv, crate::ambient::DEPTH);
                if self.defer_clears_on() {
                    self.flush_clears_for(light);
                    if let Some(depth) = depth {
                        self.flush_clears_for(depth);
                    }
                }
                if let Some(dt) = depth.and_then(crate::metal::texture::texture)
                    && dt.twin_newer().is_some()
                {
                    self.use_depth_twin(&dt, crate::metal::texture::DEPTH, false);
                }
                crate::ambient_estimate::metal_raise(&mut self.current.stream, &mut self.current.keep, light, depth);
            }
        } else if let Some(reflections) = image(ResourceType::Uav, crate::ambient::REFLECTIONS) {
            if self.defer_clears_on() {
                self.flush_clears_for(reflections);
            }
            crate::ambient_estimate::metal_hold(&mut self.current.stream, &mut self.current.keep, reflections);
        }
    }

    /// Clears or scales the 3D ray-traced alpha-light volume right after
    /// the alpha lighting's spatial filter (`VICTORY_ALPHA_LIGHT`, matching `draw::State::alpha_light`).
    fn alpha_light(&mut self, p: &crate::pipeline::metal::MetalPipeline) {
        use crate::descriptor::View;
        use victory_shader::native::ResourceType;
        if !crate::pipeline::alpha_light(self.pipeline as This) {
            return;
        }
        let Some(mode) = crate::alpha_light::mode() else { return };
        let Some((shader, _)) = p.stages.first() else { return };
        let Some(translated) = shader.translated() else { return };
        let (slot, offset) = crate::alpha_light::VOLUME;
        let used = translated.used.iter().any(|u| {
            u.kind == ResourceType::Uav && u.root == RootType::Table && (u.slot, u.table_offset_dwords) == (slot, offset)
        });
        if !used {
            return;
        }
        let Some(Root::Table(table)) = self.roots[1].get(usize::from(slot)) else { return };
        let Some(pin) = crate::descriptor::view(table + u64::from(offset) * 4) else { return };
        let placed = crate::descriptor::host::placed_texture(&pin);
        let volume = match placed.as_ref().unwrap_or(&pin) {
            &View::Unordered(r, ..) if r != 0 => r as This,
            _ => return,
        };
        let Some(t) = crate::metal::texture::texture(volume) else { return };
        if t.kind != crate::metal::texture::kind::THREE || !format::shader_writable(t.format) {
            return;
        }
        if self.defer_clears_on() {
            self.flush_clears_for_key(volume, t.memory, t.handle);
        }
        let (op_mode, values) = match mode {
            crate::alpha_light_set::Mode::Clear => (7u64, [0u32; 4]),
            crate::alpha_light_set::Mode::Scale(s) => (10u64, [s.to_bits(), 0, 0, 0]),
        };
        note_clear(t.handle, || {
            format!("the alpha light volume (VICTORY_ALPHA_LIGHT), texture {:#x} {}x{}x{} format {}", volume as usize, t.width, t.height, t.depth_or_layers, t.format)
        });
        self.current.stream.clear_uav(
            op_mode,
            t.handle,
            0,
            u64::from(t.width) | (u64::from(t.height) << 32),
            u64::from(t.depth_or_layers.max(1)),
            values,
        );
        self.current.keep.push(t);
    }
}

/// A render-target or depth record's attachment: its texture (or a view in
/// the record's format), level and slice, with the texture and its level's size.
/// The level, first slice (or 3D depth plane) and slice count a render target
/// view (`depth` false) or depth view description names: `words` as
/// [`RtvRecord::key`] gives them (described flag, then the view).
fn view_subresources(words: &[u32; 7], depth: bool, total_slices: u32) -> (u32, u32, u32) {
    let total = total_slices.max(1);
    if words[0] == 0 {
        return (0, 0, total);
    }
    let count = |raw: u32, first: u32| {
        let avail = total.saturating_sub(first).max(1);
        if raw == 0 || raw == u32::MAX { avail } else { raw.min(avail) }
    };
    if depth {
        // D3D12_DEPTH_STENCIL_VIEW_DESC: format, dimension, flags, then
        // 1D and 2D (mip), 1D and 2D arrays (mip, first slice, slices),
        // 2D multisample (nothing), its array (first slice, slices).
        return match words[2] {
            2 | 4 => (words[4], words[5], count(words[6], words[5])),
            5 => (0, 0, 1),
            6 => (0, words[4], count(words[5], words[4])),
            _ => (words[4], 0, 1),
        };
    }
    // D3D12_RENDER_TARGET_VIEW_DESC: format, dimension, then 1D (mip),
    // 2D (mip, plane), 1D and 2D arrays and 3D (mip, first slice or depth
    // plane, slices), 2D multisample (nothing), its array (first slice, slices).
    match words[2] {
        3 | 5 | 8 => (words[3], words[4], count(words[5], words[4])),
        6 => (0, 0, 1),
        7 => (0, words[3], count(words[4], words[3])),
        _ => (words[3], 0, 1),
    }
}

#[cfg(test)]
fn view_level_and_slice(words: &[u32; 7], depth: bool) -> (u32, u32) {
    let (level, slice, _) = view_subresources(words, depth, 1);
    (level, slice)
}

/// Render target and depth views refused for naming a level or slice their
/// texture has not (a pass with one faults the GPU).
static OUT_OF_RANGE_VIEWS: AtomicU64 = AtomicU64::new(0);

fn attachment(r: &RtvRecord, depth: bool) -> Option<(Attachment, Arc<MetalTexture>, (u32, u32), u32, u64)> {
    let t = crate::metal::texture::texture(r.resource)?;
    let (_, words) = r.key();
    let (described, format) = (words[0] != 0, words[1]);
    // Probe level first so 3D depth-plane count uses that mip's depth.
    let (level_probe, _, _) = view_subresources(&words, depth, 1);
    let slices = if t.kind == crate::metal::texture::kind::THREE {
        (t.depth_or_layers >> level_probe).max(1)
    } else {
        t.depth_or_layers.max(1)
    };
    let (level, slice, slice_count) = view_subresources(&words, depth, slices);
    // Metal renders only into textures made to be rendered into.
    if t.usage & 4 == 0 {
        if OUT_OF_RANGE_VIEWS.fetch_add(1, Ordering::Relaxed) < 8 {
            tracing::warn!(depth, ?words, usage = t.usage, "metal: a target view of a texture not made for rendering");
        }
        return None;
    }
    if level >= t.mips.max(1) || slice >= slices {
        if OUT_OF_RANGE_VIEWS.fetch_add(1, Ordering::Relaxed) < 8 {
            tracing::warn!(depth, ?words, mips = t.mips, slices, "metal: a target view past its texture");
        }
        return None;
    }
    let view_format = if described && format != 0 && !format::has_depth(t.format) {
        format::pixel(crate::resource::pc_format(format))
    } else {
        t.format
    };
    let texture = if view_format == t.format {
        t.handle
    } else {
        let view_slices = if t.kind == crate::metal::texture::kind::THREE { 1 } else { t.depth_or_layers.max(1) };
        t.view((view_format, t.kind, 0, t.mips, 0, view_slices, 0))?.handle
    };
    let size = ((t.width >> level).max(1), (t.height >> level).max(1));
    Some((Attachment { texture, level: level as u16, slice: slice as u16, load: 0, store: 0 }, t, size, slice_count, view_format))
}

/// The smaller of two sizes in each dimension, (0, 0) taken as none yet.
fn smallest(a: (u32, u32), b: (u32, u32)) -> (u32, u32) {
    if a == (0, 0) { b } else { (a.0.min(b.0), a.1.min(b.1)) }
}

/// The console's rectangle lists: three corners each, the fourth added by
/// the pipeline's geometry program.
const RECTANGLE_LIST: u32 = 17;

/// `D3D_PRIMITIVE_TOPOLOGY` as `MTLPrimitiveType`. The console's triangle
/// fans, line loops, quads and quad strips are drawn as triangle lists, as
/// the D3D12 path draws them; rectangle lists only through a pipeline with a
/// geometry program ([`Recording::geometry_draw`]).
fn primitive(topology: u32) -> Option<u64> {
    match topology {
        1 => Some(0),
        2 => Some(1),
        3 => Some(2),
        4 | 6 | 18 | 19 | 20 => Some(3),
        5 => Some(4),
        _ => None,
    }
}

fn list_uploads(this: This) -> Vec<Arc<super::Upload>> {
    // SAFETY: called from the list's own methods.
    let list = unsafe { &*this.cast::<List>() };
    list.uploads.lock().unwrap_or_else(|e| e.into_inner()).clone()
}

extern "system" fn close(this: This) -> crate::object::HRESULT {
    let uploads = list_uploads(this);
    with_state(this, |r| r.close_with(uploads));
    crate::object::S_OK
}

extern "system" fn reset(this: This, _allocator: This, pipeline: This) -> crate::object::HRESULT {
    // Drop the list's upload references; any segments already submitted retain
    // their own `Arc<Upload>` clones until the GPU finishes running them.
    // SAFETY: called from the list's own methods.
    let uploads = unsafe { &(*this.cast::<List>()).uploads };
    let old = std::mem::take(&mut *uploads.lock().unwrap_or_else(|e| e.into_inner()));
    // mac: the list records on the `VICTORY_AB` side now (`crate::ab`). The D3D12 route's reset takes it; without it
    // here every Metal list kept its creation's side (A), and `VICTORY_SHADER_AB`'s twins never drew.
    // SAFETY: called from the list's own methods.
    super::take_side(unsafe { &*this.cast::<List>() });
    with_state(this, |r| {
        let arg_buf = std::mem::take(&mut r.arg_buf);
        let stage_args = std::mem::take(&mut r.stage_args);
        let mut uav_view_cache = r.uav_view_cache.take();
        if let Some(cache) = &mut uav_view_cache {
            cache.fill((0, 0, 0, 0, 0));
        }
        *r = Recording {
            pipeline: pipeline as usize,
            arg_buf,
            stage_args,
            uav_view_cache,
            ..Default::default()
        };
    });
    drop(old);
    crate::object::S_OK
}

extern "system" fn reset_x(this: This, allocator: This, pipeline: This, _flags: u32) -> crate::object::HRESULT {
    reset(this, allocator, pipeline)
}

extern "system" fn set_pipeline(this: This, pipeline: This) {
    with_state(this, |r| r.pipeline = pipeline as usize);
}

extern "system" fn topology(this: This, topology: u32) {
    with_state(this, |r| r.topology = topology);
}

extern "system" fn viewports(this: This, count: u32, viewports: *const D3D12_VIEWPORT) {
    if viewports.is_null() {
        return;
    }
    // SAFETY: the title passes `count` viewports.
    let v = unsafe { std::slice::from_raw_parts(viewports, count.min(16) as usize) };
    with_state(this, |r| {
        r.set_viewports(v.iter().map(|v| [v.TopLeftX, v.TopLeftY, v.Width, v.Height, v.MinDepth, v.MaxDepth]));
    });
}

extern "system" fn scissors(this: This, count: u32, rects: *const RECT) {
    if rects.is_null() {
        return;
    }
    // SAFETY: the title passes `count` rectangles.
    let v = unsafe { std::slice::from_raw_parts(rects, count.min(16) as usize) };
    with_state(this, |r| {
        r.set_scissors(v.iter().map(|s| {
            let (left, top) = (s.left.max(0) as u32, s.top.max(0) as u32);
            [left, top, (s.right.max(0) as u32).saturating_sub(left), (s.bottom.max(0) as u32).saturating_sub(top)]
        }));
    });
}

extern "system" fn blend_factor(this: This, factor: *const [f32; 4]) {
    // SAFETY: four floats, or null for ones.
    let f = unsafe { factor.as_ref() }.copied();
    with_state(this, |r| {
        r.blend = f;
        r.pass_blend_dirty = true;
    });
}

extern "system" fn stencil_ref(this: This, reference: u32) {
    with_state(this, |r| {
        r.stencil = reference;
        r.pass_sref_dirty = true;
    });
}

extern "system" fn heaps(this: This, count: u32, heaps: *const This) {
    if heaps.is_null() {
        return;
    }
    // SAFETY: the title passes `count` heaps.
    let hs = unsafe { std::slice::from_raw_parts(heaps, count.min(2) as usize) };
    with_state(this, |r| {
        r.heaps = [0; 2];
        r.heap_spans = [None; 2];
        for &h in hs {
            if h.is_null() {
                continue;
            }
            let heap = crate::descriptor::heap(h);
            let i = usize::from(heap.samplers());
            r.heaps[i] = h as usize;
            r.heap_spans[i] = heap.metal_span();
        }
    });
}

fn set_root(this: This, compute: bool, slot: u32, root: Root) {
    with_state(this, |r| {
        let roots = &mut r.roots[usize::from(compute)];
        if roots.len() <= slot as usize {
            roots.resize(slot as usize + 1, Root::None);
        }
        roots[slot as usize] = root;
    });
}

extern "system" fn compute_table(this: This, slot: u32, handle: u64) {
    set_root(this, true, slot, Root::Table(handle));
}

extern "system" fn graphics_table(this: This, slot: u32, handle: u64) {
    set_root(this, false, slot, Root::Table(handle));
}

fn constants(this: This, compute: bool, slot: u32, values: &[u32], offset: u32) {
    with_state(this, |r| {
        let roots = &mut r.roots[usize::from(compute)];
        if roots.len() <= slot as usize {
            roots.resize(slot as usize + 1, Root::None);
        }
        let mut c = match std::mem::take(&mut roots[slot as usize]) {
            Root::Constants(c) => c,
            _ => Vec::new(),
        };
        let end = offset as usize + values.len();
        if c.len() < end {
            c.resize(end, 0);
        }
        c[offset as usize..end].copy_from_slice(values);
        roots[slot as usize] = Root::Constants(c);
    });
}

extern "system" fn compute_constant(this: This, slot: u32, value: u32, offset: u32) {
    constants(this, true, slot, &[value], offset);
}

extern "system" fn graphics_constant(this: This, slot: u32, value: u32, offset: u32) {
    constants(this, false, slot, &[value], offset);
}

extern "system" fn compute_constants(this: This, slot: u32, count: u32, values: *const u32, offset: u32) {
    if !values.is_null() {
        // SAFETY: the title passes `count` values.
        constants(this, true, slot, unsafe { std::slice::from_raw_parts(values, count as usize) }, offset);
    }
}

extern "system" fn graphics_constants(this: This, slot: u32, count: u32, values: *const u32, offset: u32) {
    if !values.is_null() {
        // SAFETY: the title passes `count` values.
        constants(this, false, slot, unsafe { std::slice::from_raw_parts(values, count as usize) }, offset);
    }
}

extern "system" fn compute_view(this: This, slot: u32, address: u64) {
    set_root(this, true, slot, Root::View(address));
}

extern "system" fn graphics_view(this: This, slot: u32, address: u64) {
    set_root(this, false, slot, Root::View(address));
}

extern "system" fn index_buffer(this: This, view: *const IndexView) {
    // SAFETY: an index view or null.
    let v = (!view.is_null()).then(|| unsafe { view.read_unaligned() });
    with_state(this, |r| r.index = v.map(|v| (v.address, v.size, v.format)));
}

extern "system" fn vertex_buffers(this: This, start: u32, count: u32, views: *const VertexView) {
    // Translated vertex programs fetch from memory themselves; pipelines
    // with input layouts read these.
    with_state(this, |r| {
        for i in 0..count {
            let slot = (start + i) as usize;
            if slot < r.vertex.len() {
                // SAFETY: the title passes `count` views, or null to unbind.
                let next = (!views.is_null()).then(|| unsafe { views.add(i as usize).read_unaligned() });
                r.vertex[slot] = next;
                r.pass_vb_valid &= !(1u32 << slot);
            }
        }
    });
}

extern "system" fn targets(this: This, count: u32, handles: *const u64, one_range: i32, depth: *const u64) {
    let mut colors = Vec::with_capacity(count.min(8) as usize);
    for i in 0..count.min(8) as usize {
        let handle = if handles.is_null() {
            0
        } else if one_range != 0 {
            // SAFETY: the first handle; the others follow at the RTV step.
            unsafe { *handles + i as u64 * 128 }
        } else {
            // SAFETY: the title passes `count` handles.
            unsafe { *handles.add(i) }
        };
        colors.push(crate::descriptor::rtv_record(handle));
    }
    // SAFETY: a depth handle or null.
    let depth = (!depth.is_null()).then(|| crate::descriptor::dsv_record(unsafe { *depth })).flatten();
    with_state(this, |r| r.set_targets(colors, depth));
}

impl Recording {
    /// Whether the draw goes through the pipeline's geometry program (its
    /// sizes), the input being triangles: a rectangle list, or a triangle
    /// list for a pipeline that has one. `None` for other draws; a
    /// rectangle list without a geometry program is dropped (counted).
    fn geometry_draw(
        &self,
        sizes: Option<crate::metal::stream::GeometrySizes>,
    ) -> Result<Option<crate::metal::stream::GeometrySizes>, ()> {
        match (self.topology, sizes) {
            (RECTANGLE_LIST, None) => Err(()),
            (RECTANGLE_LIST, Some(s)) => Ok(Some(s)),
            (t, Some(s)) if primitive(t) == Some(3) => Ok(Some(s)),
            _ => Ok(None),
        }
    }
}

extern "system" fn draw(this: This, vertices: u32, instances: u32, first: u32, first_instance: u32) {
    super::count_draw();
    with(this, |r| {
        // Keep the readiness result used for geometry selection through binding.
        let Some(p) = r.metal_pipeline() else { return };
        if r.topology == RECTANGLE_LIST && p.rect_vs {
            let rects = vertices / 3;
            let first_rect = first / 3;
            if rects > 0 && instances > 0 && r.bind_draw(p) {
                r.current.stream.draw(3, first_rect * 6, rects * 6, instances, first_instance);
            }
            return;
        }
        if r.topology == RECTANGLE_LIST && !p.rect_inputs.is_empty() {
            let rects = vertices / 3;
            if rects > 0 && instances > 0 && r.bind_draw_rects(p, Some((rects, first))) {
                r.current.stream.draw(3, 0, rects * 6, instances, first_instance);
            }
            return;
        }
        let Ok(geometry) = r.geometry_draw(p.geometry) else {
            return;
        };
        let Some(kind) = primitive(r.topology).or(geometry.map(|_| 3)) else {
            return;
        };
        if r.bind_draw(p) {
            match geometry {
                Some(sizes) => r.current.stream.draw_geometry(sizes, None, vertices, instances, first, 0, first_instance),
                None => r.current.stream.draw(kind, first, vertices, instances, first_instance),
            }
        }
    });
}

extern "system" fn draw_indexed(this: This, indices: u32, instances: u32, first: u32, base: i32, first_instance: u32) {
    super::count_draw();
    with(this, |r| {
        let Some(p) = r.metal_pipeline() else { return };
        if r.topology == RECTANGLE_LIST && p.rect_vs {
            static WARNED: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);
            if !WARNED.swap(true, std::sync::atomic::Ordering::Relaxed) {
                tracing::warn!("rect_vs: unexpected DrawIndexedInstanced on RECTANGLE_LIST rect_vs pipeline");
            }
            return;
        }
        let Ok(geometry) = r.geometry_draw(p.geometry) else {
            return;
        };
        let Some(kind) = primitive(r.topology).or(geometry.map(|_| 3)) else {
            return;
        };
        let Some((address, size, format)) = r.index else { return };
        crate::metal::pages::name_holding(address, u64::from(size));
        // R16_UINT (57) or R32_UINT (42).
        let wide = format == 42;
        let Some(place) = r.translate_cached(address, u64::from(size)) else { return };
        if r.bind_draw(p) {
            match geometry {
                // The converter's emulation reads the indices from their
                // start, at the first index.
                Some(sizes) => {
                    let indices_at = crate::metal::stream::GeometryIndices { wide, address: place.gpu };
                    r.current.stream.draw_geometry(sizes, Some(indices_at), indices, instances, first, base, first_instance);
                    r.current.stream.fix_gpu(1, address, u64::from(size));
                }
                None => {
                    let skip = u64::from(first) * if wide { 4 } else { 2 };
                    let offset = place.offset + skip;
                    r.current.stream.draw_indexed(kind, indices, wide, (place.handle, offset), instances, base, first_instance);
                    r.current.stream.fix_place(3, 4, address + skip, u64::from(size).saturating_sub(skip).max(1));
                }
            }
        }
    });
}

extern "system" fn dispatch_mesh(this: This, x: u32, y: u32, z: u32) {
    super::count_draw();
    with(this, |r| {
        if let Some(p) = r.metal_pipeline()
            && r.bind_draw(p)
            && p.mesh
        {
            r.emit_mesh_cv(p);
            r.current.stream.draw_mesh([x, y, z], p.threads);
        }
    });
}

extern "system" fn dispatch_mesh_x(this: This, x: u32, _flags: u64, _indirect: u64, _payload: u64) {
    dispatch_mesh(this, x, 1, 1);
}

impl Recording {
    /// Whether the current compute dispatch is held back (BVH builder) or
    /// skipped by `VICTORY_RAY_SKIP`. When `probe_resolve` skips
    /// `CS_ScreenProbes_TemporalResolve*` with `VICTORY_AMBIENT=estimate`
    /// (and `VICTORY_AMBIENT_LEFT == 0`), still runs `flush_pending_clears`,
    /// `end_pass`, and `ambient(p)` so `ambient_raise` writes `LIGHT`.
    fn skip_compute_dispatch(&mut self) -> bool {
        let pipeline = self.pipeline as This;
        if crate::pipeline::held_back(pipeline) {
            return true;
        }
        if !crate::pipeline::ray_pass_left_out(pipeline, self.ab) {
            return false;
        }
        if crate::ambient_estimate::on()
            && crate::pipeline::ambient_role(pipeline) & crate::ambient::RESOLVES != 0
            && let Some(p) = crate::metal::metal()
                .and(self.metal_pipeline())
                .filter(|p| p.compute)
        {
            if !self.defer_clears_on() {
                self.flush_pending_clears("an ambient estimate");
            }
            self.end_pass();
            self.ambient(p);
        }
        true
    }
}

/// Whether the command buffer is committed before the indirect dispatch of
/// `pipeline`, and whether the encoding thread then waits for the GPU: `VICTORY_DRAIN_BEFORE=<hash
/// prefixes>[:cut]`. The group count of such a dispatch is filled in by GPU passes recorded just before it; in
/// the same command buffer the dispatch ran with a stale count (measured on the meshlet cull `4fb41636`, whose
/// draws then got no geometry in random frames: distant trees and buildings popping in a still view). Fences,
/// events and a tracked argument buffer did not help there; ending the command buffer and waiting does.
/// `VICTORY_METAL_DRAIN_BEFORE=<hash prefixes>` adds programs too (8 hex digits or more; by itself it commits
/// without waiting, as `:cut` does).
fn drain_before(pipeline: This) -> Option<bool> {
    static RULE: std::sync::OnceLock<(Vec<String>, bool)> = std::sync::OnceLock::new();
    let (hashes, wait) = RULE.get_or_init(|| {
        let v = std::env::var("VICTORY_DRAIN_BEFORE").unwrap_or_default();
        let (list, mode) = v.split_once(':').unwrap_or((v.as_str(), ""));
        let mut hashes: Vec<String> = list.split(',').map(|h| h.trim().to_owned()).filter(|h| !h.is_empty()).collect();
        let waits = !hashes.is_empty() && mode != "cut";
        let cuts = std::env::var("VICTORY_METAL_DRAIN_BEFORE").unwrap_or_default();
        hashes.extend(
            cuts.split(',').map(|h| h.trim().to_owned()).filter(|h| h.len() >= 8 && h.chars().all(|c| c.is_ascii_hexdigit())),
        );
        if !hashes.is_empty() {
            tracing::info!(programs = ?hashes, wait = waits, "VICTORY_DRAIN_BEFORE: the command buffer is committed before these programs' indirect dispatches");
        }
        (hashes, waits)
    });
    if hashes.is_empty() {
        return None;
    }
    crate::pipeline::has_shader(pipeline, hashes).then_some(*wait)
}

/// `VICTORY_METAL_VIEW_BYTES=<hash>:<root parameter>:<byte offset>` (a diagnostic, off unless set): at every 128th
/// bind of compute or draw program `hash`, the bytes in title memory of the buffer view at that place of its
/// descriptor table are counted by value and the six most seen are logged, as the GPU's work up to the frame
/// before left them. For comparing what a program writes between two runs (a walk and a query, say). The table's
/// root parameter and the view's byte offset for `hash`, when this bind is one that logs.
fn view_bytes_of(hash: &str) -> Option<(u8, u64)> {
    static ASKED: std::sync::OnceLock<Option<(String, u8, u64)>> = std::sync::OnceLock::new();
    static BINDS: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
    let (asked, slot, offset) = ASKED
        .get_or_init(|| {
            let v = std::env::var("VICTORY_METAL_VIEW_BYTES").ok()?;
            let mut parts = v.trim().split(':');
            let hash = parts.next()?.to_owned();
            let slot = parts.next()?.parse().ok()?;
            let offset = parts.next()?;
            let offset = match offset.strip_prefix("0x") {
                Some(hex) => u64::from_str_radix(hex, 16).ok()?,
                None => offset.parse().ok()?,
            };
            tracing::info!("VICTORY_METAL_VIEW_BYTES: program {hash}, root parameter {slot}, byte offset {offset:#x}");
            Some((hash, slot, offset))
        })
        .as_ref()?;
    (asked == hash && BINDS.fetch_add(1, std::sync::atomic::Ordering::Relaxed) % 128 == 127).then_some((*slot, *offset))
}

/// [`crate::shader_replace::walks`], kept by hash.
fn walks_cached(hash: &str) -> bool {
    static KNOWN: std::sync::Mutex<Option<std::collections::HashMap<String, bool>>> = std::sync::Mutex::new(None);
    let mut known = KNOWN.lock().unwrap_or_else(|e| e.into_inner());
    let known = known.get_or_insert_with(Default::default);
    if let Some(&w) = known.get(hash) {
        return w;
    }
    let w = crate::shader_replace::walks(hash);
    known.insert(hash.to_owned(), w);
    w
}

/// `VICTORY_METAL_RT=only`: the GPU writes `len` bytes of title memory at `va` on list `list` (an answer
/// to the title's ask for a compacted size): told to the watch when the segment has run, as a copy's.
pub(crate) fn title_written(list: This, va: u64, len: usize) {
    if !list.is_null() {
        with(list, |r| r.current.gpu_writes.push((va as usize, len)));
    }
}

// The upscales the FidelityFX stand-in records (`VICTORY_FIDELITYFX_METALFX`).
/// `VICTORY_METAL_RT`: `f` records Metal structure builds into list `list`'s stream where the
/// title's call stands in it (after the commands recorded so far, outside any render pass),
/// and returns what the commands name, kept until the segment has run. Title memory `f`
/// places through `memory::translate` is pinned by the segment. False without a list.
pub(crate) fn structures(list: This, f: impl FnOnce(&mut Stream) -> Vec<crate::metal::rt::Kept>) -> bool {
    if list.is_null() {
        return false;
    }
    with(list, |r| {
        r.end_pass();
        r.current.stream.barrier();
        let kept = f(&mut r.current.stream);
        r.current.stream.barrier();
        r.current.structures.extend(kept);
    });
    true
}

pub(crate) fn spatial_upscale(list: This, src: This, dst: This, input: [u32; 2], output: [u32; 2]) -> bool {
    if list.is_null() || !crate::resource::is_resource(src) || !crate::resource::is_resource(dst) {
        return false;
    }
    let (Some(source), Some(target)) = (crate::metal::texture::texture(src), crate::metal::texture::texture(dst)) else { return false };
    if source.handle == target.handle || input.contains(&0) || output.contains(&0)
        || input[0] > source.width || input[1] > source.height
        || output[0] > target.width || output[1] > target.height
        || source.kind != crate::metal::texture::kind::TWO || target.kind != crate::metal::texture::kind::TWO || target.usage & 2 == 0
    {
        return false;
    }
    with(list, |r| {
        r.flush_clears_for(src);
        r.flush_clears_for(dst);
        r.end_pass();
        r.fresh(&source);
        r.current.stream.barrier();
        r.current.stream.spatial_upscale(source.handle, target.handle, input, output);
        r.current.stream.barrier();
        target.gpu_wrote();
        r.current.keep.extend([source, target]);
        r.note_texback(dst);
    });
    true
}

pub(crate) fn temporal_upscale(list: This, desc: &crate::external::TemporalUpscale) -> bool {
    if list.is_null() || !crate::resource::is_resource(desc.color) || !crate::resource::is_resource(desc.output) {
        return false;
    }
    let (Some(color), Some(target)) = (crate::metal::texture::texture(desc.color), crate::metal::texture::texture(desc.output)) else { return false };
    if color.handle == target.handle
        || desc.input_size.contains(&0)
        || desc.output_size.contains(&0)
        || desc.input_size[0] > color.width
        || desc.input_size[1] > color.height
        || desc.output_size[0] > target.width
        || desc.output_size[1] > target.height
        || color.kind != crate::metal::texture::kind::TWO
        || target.kind != crate::metal::texture::kind::TWO
        || target.usage & 2 == 0
    {
        return false;
    }
    let opt_tex = |p: This| (!p.is_null() && crate::resource::is_resource(p)).then(|| crate::metal::texture::texture(p)).flatten();
    let depth = opt_tex(desc.depth);
    let motion = opt_tex(desc.motion);
    let exposure = opt_tex(desc.exposure);
    let reactive = opt_tex(desc.reactive);
    static LOGGED: std::sync::Once = std::sync::Once::new();
    LOGGED.call_once(|| {
        tracing::info!(
            input = ?desc.input_size,
            output = ?desc.output_size,
            max_render = ?desc.max_render,
            color_fmt = color.format,
            dst_fmt = target.format,
            depth_fmt = depth.as_ref().map(|t| t.format),
            motion_fmt = motion.as_ref().map(|t| t.format),
            exposure_fmt = exposure.as_ref().map(|t| t.format),
            reactive_fmt = reactive.as_ref().map(|t| t.format),
            mv_scale = ?desc.mv_scale,
            pre_exposure = desc.pre_exposure,
            sharpness = desc.sharpness,
            near_plane = desc.near_plane,
            far_plane = desc.far_plane,
            fov_deg = desc.fov_deg,
            delta_time = desc.delta_time,
            flags = format_args!("{:#x}", desc.flags),
            "MetalFX upscaling first dispatch"
        );
    });
    with(list, |r| {
        r.flush_clears_for(desc.color);
        if depth.is_some() { r.flush_clears_for(desc.depth); }
        if motion.is_some() { r.flush_clears_for(desc.motion); }
        if exposure.is_some() { r.flush_clears_for(desc.exposure); }
        if reactive.is_some() { r.flush_clears_for(desc.reactive); }
        r.flush_clears_for(desc.output);
        r.end_pass();
        r.fresh(&color);
        if let Some(ref d) = depth {
            r.fresh(d);
            r.use_depth_twin(d, crate::metal::texture::DEPTH, false);
        }
        if let Some(ref m) = motion { r.fresh(m); }
        if let Some(ref e) = exposure { r.fresh(e); }
        if let Some(ref rx) = reactive { r.fresh(rx); }
        r.current.stream.barrier();
        r.current.stream.temporal_upscale(
            color.handle,
            depth.as_ref().map_or(0, |t| t.handle),
            motion.as_ref().map_or(0, |t| t.handle),
            exposure.as_ref().map_or(0, |t| t.handle),
            reactive.as_ref().map_or(0, |t| t.handle),
            target.handle,
            desc.input_size,
            desc.output_size,
            desc.max_render,
            desc.jitter,
            desc.mv_scale,
            desc.pre_exposure,
            desc.sharpness,
            [desc.near_plane, desc.far_plane, desc.fov_deg, desc.delta_time],
            desc.flags,
        );
        r.current.stream.barrier();
        target.gpu_wrote();
        r.current.keep.push(color);
        if let Some(d) = depth { r.current.keep.push(d); }
        if let Some(m) = motion { r.current.keep.push(m); }
        if let Some(e) = exposure { r.current.keep.push(e); }
        if let Some(rx) = reactive { r.current.keep.push(rx); }
        r.current.keep.push(target);
        r.note_texback(desc.output);
    });
    true
}

fn dispatch_with(this: This, asked: [u32; 3], flags: u32) {
    with(this, |r| {
        if r.skip_compute_dispatch() {
            return;
        }
        let (mut form, mut groups, mut threads) = (None, asked, [0; 3]);
        // Flag 0x20: counted in threads, not groups (as `draw::State::dispatch_x`).
        if flags & 0x20 != 0 {
            match crate::pipeline::metal_counted(r.pipeline as This) {
                crate::pipeline::MetalCounted::Groups => {}
                crate::pipeline::MetalCounted::Form(p, group) => {
                    form = Some(p);
                    threads = asked;
                    groups = std::array::from_fn(|i| asked[i].div_ceil(group[i]));
                }
                crate::pipeline::MetalCounted::Missing(why) => {
                    crate::pipeline::stop_builder(why);
                    return;
                }
            }
        }
        let Some(p) = crate::metal::metal()
            .and(form.or_else(|| r.metal_pipeline()))
            .filter(|p| p.compute)
        else {
            return;
        };
        if !r.defer_clears_on() {
            r.flush_pending_clears("dispatch_with");
        }
        r.end_pass();
        r.thread_counts = threads;
        r.pending_twin_uses.clear();
        let heaps = r.heap_handles();
        let mut args = std::mem::take(&mut r.arg_buf);
        let mut arg_fixes = std::mem::take(&mut r.arg_fixes);
        let ok = r.arguments_into(p, 0, true, &mut args, &mut arg_fixes);
        r.thread_counts = [0; 3];
        if !ok {
            r.arg_buf = args;
            r.arg_fixes = arg_fixes;
            return;
        }
        // The structure builder DLL's copy/init kernel: copies 16-byte chunks
        // from `src` (words[16..18]) to `dst` (words[18..20]) and resets the root AABB only
        // when `flag` (words[21]) != 0. When `src == dst && flag == 0` it is a pure self-copy
        // no-op that otherwise burns ~13 ms/frame running the page-table loop.
        if p.stages.len() == 1
            && p.stages[0].0.hash == "c42a31951201f9a0"
            && arg_fixes.is_empty()
            && args.len() >= 88
        {
            let w = |i: usize| u32::from_le_bytes(args[i * 4..i * 4 + 4].try_into().unwrap());
            let src_lo = w(16);
            let src_hi = w(17) & 0xffff;
            let dst_lo = w(18);
            let dst_hi = w(19) & 0xffff;
            let flag = w(21);
            if src_lo == dst_lo && src_hi == dst_hi && flag == 0 {
                r.arg_buf = args;
                r.arg_fixes = arg_fixes;
                return;
            }
        }
        r.apply_pending_twin_uses();
        r.current.stream.dispatch(p.handle, p.threads, heaps, &args, groups);
        r.current.stream.fix_bytes(&arg_fixes);
        r.arg_buf = args;
        r.arg_fixes = arg_fixes;
        if crate::metal::gamemv::enabled()
            && let Some((shader, _)) = p.stages.first()
            && crate::metal::gamemv::tapped(&shader.hash)
            && let Some(translated) = shader.translated()
        {
            use victory_shader::native::ResourceType;
            let view_heap = (r.heaps[0] != 0).then(|| crate::descriptor::heap(r.heaps[0] as This));
            let heap = view_heap.and_then(|h| h.framegen_heap());
            let mut bindings = Vec::new();
            for u in &translated.used {
                if !matches!(u.kind, ResourceType::Uav | ResourceType::Srv) { continue; }
                let address = match (u.root, r.roots[1].get(usize::from(u.slot))) {
                    (RootType::Table, Some(Root::Table(table))) => table.checked_add(u64::from(u.table_offset_dwords) * 4),
                    _ => None,
                };
                bindings.push(crate::metal::gamemv::Binding { uav: u.kind == ResourceType::Uav, table: u.root == RootType::Table, slot: u.slot,
                    offset: u.table_offset_dwords, register: u.lower_bound, index: view_heap.and_then(|h| h.framegen_index(address?)) });
            }
            r.current.framegen_taps.push(crate::metal::gamemv::Tap { after_word: r.current.stream.words().len(), heap, bindings });
        }
        r.ambient(p);
        r.alpha_light(p);
    });
}

extern "system" fn dispatch(this: This, x: u32, y: u32, z: u32) {
    super::count_dispatch();
    dispatch_with(this, [x, y, z], 0);
}

extern "system" fn dispatch_x(this: This, x: u32, y: u32, z: u32, flags: u32) {
    super::count_dispatch();
    dispatch_with(this, [x, y, z], flags);
}

extern "system" fn barrier(this: This, count: u32, barriers: *const super::Barrier) -> u32 {
    let mut syncs: Vec<(Arc<MetalTexture>, bool)> = Vec::new();
    let mut touched: Vec<This> = Vec::new();
    let mut global_barrier = count == 0 || barriers.is_null();
    // Why it is global, for the log: 1 none given, 2 aliasing, 4 no resource, 8 a depth twin.
    let mut global_why = u8::from(global_barrier);
    let mut need_barrier = global_barrier;
    if count > 0 && !barriers.is_null() {
        const BEGIN_ONLY: u32 = 1;
        const UAV: u32 = 0x8;
        // Pure texture read-only states (excluding COMMON=0, buffer-only states
        // VERTEX/INDEX/STREAM_OUT/INDIRECT_ARGUMENT, write states, and raytracing AS).
        const TEXTURE_READ_ONLY: u32 = 0x20 | 0x40 | 0x80 | 0x800 | 0x2000;
        let pure_tex_read = |s: u32| s != 0 && (s & !TEXTURE_READ_ONLY) == 0;
        // SAFETY: the title passes `count` barriers.
        let list = unsafe { std::slice::from_raw_parts(barriers, count as usize) };
        for b in list {
            if b.flags & BEGIN_ONLY != 0 {
                continue;
            }
            if b.kind != 0 {
                // Aliasing (1) or UAV (2) barrier.
                need_barrier = true;
                if b.kind == 1 || b.first.is_null() {
                    global_why |= if b.kind == 1 { 2 } else { 4 };
                    global_barrier = true;
                } else {
                    touched.push(b.first);
                }
                continue;
            }
            let before = ((b.second >> 32) as u32) & 0x01ff_ffff;
            let after = (b.last as u32) & 0x01ff_ffff;
            if pure_tex_read(before) && pure_tex_read(after) {
                continue;
            }
            need_barrier = true;
            if b.first.is_null() {
                global_why |= 4;
                global_barrier = true;
                continue;
            }
            touched.push(b.first);
            let before_uav = before & UAV != 0;
            let after_uav = after & UAV != 0;
            if before_uav != after_uav
                && let Some(t) = crate::metal::texture::texture(b.first)
                && format::has_depth(t.format)
                && t.depth_twin().is_some()
            {
                let to_depth = before_uav && !after_uav;
                static LOG_TWIN: AtomicU64 = AtomicU64::new(0);
                if LOG_TWIN.fetch_add(1, Ordering::Relaxed) < 12 {
                    tracing::warn!(
                        to_depth,
                        before = format_args!("{before:#x}"),
                        after = format_args!("{after:#x}"),
                        console = t.console_format,
                        fmt = t.format,
                        w = t.width,
                        h = t.height,
                        "metal: depth twin sync"
                    );
                }
                syncs.push((t, to_depth));
                global_why |= 8;
                global_barrier = true;
            }
        }
    }
    if !need_barrier && syncs.is_empty() {
        return 0;
    }
    const WHY: [&str; 9] = [
        "barrier",
        "barrier: none given",
        "barrier: aliasing",
        "barrier: none given, aliasing",
        "barrier: no resource",
        "barrier: none given, no resource",
        "barrier: aliasing, no resource",
        "barrier: none given, aliasing, no resource",
        "barrier: depth twin",
    ];
    barrier_apply(
        this,
        global_barrier.then_some(WHY[usize::from(global_why.min(8))]),
        need_barrier,
        &touched,
        syncs,
        false,
        false,
    );
    0
}

/// What a barrier does to the recording: `global` (and why, for the log) when it may be about anything, else
/// about the resources `touched`. `ends_pass`: the open pass ends whatever its targets are. `clears_wait`: a
/// clear waiting for the next pass on one of `touched` goes on waiting.
fn barrier_apply(
    this: This,
    global: Option<&'static str>,
    need_barrier: bool,
    touched: &[This],
    syncs: Vec<(Arc<MetalTexture>, bool)>,
    ends_pass: bool,
    clears_wait: bool,
) {
    with_state(this, |r| {
        if let Some(why) = global {
            r.flush_pending_clears(why);
            r.end_pass();
        } else {
            let hits_target = r.pass.is_some()
                && touched.iter().any(|&res| {
                    let direct = r.colors.iter().flatten().any(|c| c.resource == res)
                        || r.depth.is_some_and(|d| d.resource == res);
                    if direct {
                        return true;
                    }
                    let Some(th) = crate::metal::texture::texture(res).map(|t| t.handle) else {
                        return false;
                    };
                    r.colors
                        .iter()
                        .flatten()
                        .any(|c| crate::metal::texture::texture(c.resource).is_some_and(|t| t.handle == th))
                        || r.depth.is_some_and(|d| {
                            crate::metal::texture::texture(d.resource).is_some_and(|t| t.handle == th)
                        })
                });
            if !clears_wait {
                for &res in touched {
                    r.flush_clears_for(res);
                }
            }
            if hits_target || ends_pass {
                r.end_pass();
            }
        }
        if need_barrier {
            r.current.stream.barrier();
        }
        for (t, to_depth) in syncs {
            let side = if to_depth { crate::metal::texture::DEPTH } else { crate::metal::texture::TWIN };
            r.use_depth_twin(&t, side, !to_depth);
        }
    });
}

/// `VICTORY_METAL_BARRIER_GROUPS=1`: the title's barrier groups are read for the textures they name. Off unless
/// set: a group call is then a barrier about everything, as before.
///
/// The records' layout: the title
/// records its orderings as groups only, PC `D3D12_BARRIER_GROUP`s of buffer and texture barriers. A D3D12 host
/// would take them as they are; here they only say what a barrier is about. As a barrier about everything, each ran
/// every waiting clear as a pass of its own. Each frame the title clears its back buffer, states a barrier on
/// it (to a shader's read and back, in one call) and draws the frame into it with one quad: the clear was a
/// pass that stored the target for the next to load. In the menus and on the loading screens the back buffer
/// is 3840x2160, in the game 1280x720.
fn barrier_groups_read() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| crate::switch::on("VICTORY_METAL_BARRIER_GROUPS"))
}

/// `D3D12_BARRIER_GROUP` as the title builds it.
#[repr(C)]
struct BarrierGroup {
    kind: u32,
    count: u32,
    records: *const u8,
}
const _: () = assert!(size_of::<BarrierGroup>() == 16);
const GROUP_TEXTURE: u32 = 1;
const GROUP_BUFFER: u32 = 2;
/// A record's size and where its resource is: `D3D12_TEXTURE_BARRIER` (sync, access and layout before and
/// after, the resource, the subresource range, the flags) and `D3D12_BUFFER_BARRIER` (sync and access before
/// and after, the resource, offset, size).
const TEXTURE_RECORD: (usize, usize) = (64, 24);
const BUFFER_RECORD: (usize, usize) = (40, 16);
/// Groups and records a call is read up to (the title's batch holds 256 groups); more, and it is about
/// everything.
const GROUPS_READ: u32 = 256;
const RECORDS_READ: u32 = 4096;

/// Barrier group calls, those read as about named resources only, and their texture and buffer records.
static GROUP_COUNTS: [AtomicU64; 4] = [const { AtomicU64::new(0) }; 4];

/// Since the last call: barrier group calls, those read, and their texture and buffer records.
pub(crate) fn barrier_group_counts() -> [u64; 4] {
    std::array::from_fn(|i| GROUP_COUNTS[i].swap(0, Ordering::Relaxed))
}

/// The textures `groups` name, each once, and how many texture and buffer records there are. `Err` (why, for
/// the log) for a call that may be about anything: a global group or a kind unknown here, a record with no
/// resource, more than is read.
///
/// # Safety
/// Each group's `records` is null or `count` records of its kind.
unsafe fn group_textures(groups: &[BarrierGroup]) -> Result<(Vec<This>, [u64; 2]), &'static str> {
    let mut textures: Vec<This> = Vec::new();
    let mut records = [0u64; 2];
    for g in groups {
        let (len, at, which) = match g.kind {
            GROUP_TEXTURE => (TEXTURE_RECORD.0, TEXTURE_RECORD.1, 0),
            GROUP_BUFFER => (BUFFER_RECORD.0, BUFFER_RECORD.1, 1),
            _ => return Err("barrier group: global"),
        };
        if g.count == 0 {
            continue;
        }
        if g.records.is_null() || g.count > RECORDS_READ {
            return Err("barrier group: not read");
        }
        records[which] += u64::from(g.count);
        for i in 0..g.count as usize {
            // SAFETY: `g.count` records of `len` bytes, the resource pointer `at` bytes in.
            let resource = unsafe { g.records.add(i * len + at).cast::<This>().read_unaligned() };
            if resource.is_null() {
                return Err("barrier group: no resource");
            }
            // A buffer is no target and has no clear waiting: only the order matters, which the barrier in
            // the stream keeps.
            if which == 0 && !textures.contains(&resource) {
                textures.push(resource);
            }
        }
    }
    Ok((textures, records))
}

extern "system" fn barrier_groups(this: This, count: u32, groups: *const u8) {
    GROUP_COUNTS[0].fetch_add(1, Ordering::Relaxed);
    if !barrier_groups_read() || count == 0 || count > GROUPS_READ || groups.is_null() {
        barrier(this, 0, std::ptr::null());
        return;
    }
    // SAFETY: the title passes `count` groups, each with its records.
    let read = unsafe {
        group_textures(std::slice::from_raw_parts(
            groups.cast::<BarrierGroup>(),
            count as usize,
        ))
    };
    match read {
        Err(why) => barrier_apply(this, Some(why), true, &[], Vec::new(), false, false),
        Ok((textures, records)) => {
            GROUP_COUNTS[1].fetch_add(1, Ordering::Relaxed);
            GROUP_COUNTS[2].fetch_add(records[0], Ordering::Relaxed);
            GROUP_COUNTS[3].fetch_add(records[1], Ordering::Relaxed);
            // The open pass ends as it did (keeping it open across calls that name none of its targets was
            // measured: no fewer passes a frame). A clear waits for the next pass on its target, and no pass
            // is open while one waits (a clear ends it): whatever reads the target runs the clear first, a
            // pass that opens, a dispatch, a copy, the segment's end. A barrier reads nothing, so a clear of
            // a texture it names goes on waiting.
            barrier_apply(this, None, true, &textures, Vec::new(), true, true);
        }
    }
}

/// `VICTORY_METAL_INT_CLEARS=1`: a render target of an integer format is cleared with
/// integers. ClearRenderTargetView saturates the float colour to the format's range, so a title clearing R32_UINT
/// to +inf gets all ones (a common "nothing in front" depth). As a load action's clear colour such a value did not
/// land as all ones on Metal, and a clear of rectangles wrote the floats' bits; a pass reading the target then saw
/// garbage (seen: a depth-of-field pass drew large blocks). Off unless set.
fn int_clears() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| crate::switch::on("VICTORY_METAL_INT_CLEARS"))
}

/// Which of the bridge's clear programs writes a view of `view_format`: 0 float, 1 unsigned, 2 signed.
fn int_type_off(view_format: u64) -> u64 {
    match view_format {
        format::mtl::R8_UINT
        | format::mtl::R16_UINT
        | format::mtl::R32_UINT
        | format::mtl::RG8_UINT
        | format::mtl::RG16_UINT
        | format::mtl::RG32_UINT
        | format::mtl::RGBA8_UINT
        | format::mtl::RGBA16_UINT
        | format::mtl::RGBA32_UINT
        | format::mtl::RGB10A2_UINT => 1,
        format::mtl::R8_SINT
        | format::mtl::R16_SINT
        | format::mtl::R32_SINT
        | format::mtl::RG8_SINT
        | format::mtl::RG16_SINT
        | format::mtl::RG32_SINT
        | format::mtl::RGBA8_SINT
        | format::mtl::RGBA16_SINT
        | format::mtl::RGBA32_SINT => 2,
        _ => 0,
    }
}

impl Recording {
    #[allow(clippy::too_many_arguments)]
    fn defer_rtv_clear(
        &mut self,
        resource: This,
        a: Attachment,
        tex: Arc<MetalTexture>,
        size: (u32, u32),
        slice_count: u32,
        view_format: u64,
        colour: [f32; 4],
    ) {
        if self.defer_clears_on() {
            if self.open_pass_uses(resource, tex.memory, tex.handle) {
                self.end_pass();
            }
            let a0 = u32::from(a.slice);
            let a1 = a0.saturating_add(slice_count);
            // Any older non-depth clear on the exact same MetalTexture and mip
            // whose slice range is completely covered by this clear is dead
            // (even under a different view format); flush any remaining
            // overlapping clear (including memory aliases) first so GPU
            // execution order matches API order.
            self.pending_clears.retain(|c| {
                if !c.depth
                    && tex.handle != 0
                    && c.tex.handle == tex.handle
                    && c.a.level == a.level
                {
                    let c0 = u32::from(c.a.slice);
                    let c1 = c0.saturating_add(c.slice_count);
                    if c0 >= a0 && c1 <= a1 {
                        return false;
                    }
                }
                true
            });
            self.flush_overlapping_clears(resource, tex.memory, tex.handle, a.level, a.slice, slice_count);
        } else {
            // Defer full-target clear so the next render pass can merge it into MTLLoadActionClear.
            self.pending_clears.retain(|c| {
                !(!c.depth && c.a.texture == a.texture && c.a.level == a.level && c.a.slice == a.slice && c.slice_count == slice_count)
            });
        }
        self.pending_clears.push(PendingClear {
            resource,
            a,
            tex,
            size,
            slice_count,
            view_format,
            depth: false,
            flags: 0,
            color: colour,
            dval: 1.0,
            sval: 0,
        });
    }

    #[allow(clippy::too_many_arguments)]
    fn defer_dsv_clear(
        &mut self,
        resource: This,
        a: Attachment,
        tex: Arc<MetalTexture>,
        size: (u32, u32),
        slice_count: u32,
        view_format: u64,
        flags: u32,
        depth: f32,
        stencil: u8,
    ) {
        if self.defer_clears_on() {
            let has_stencil = format::has_stencil(tex.format);
            let eff_flags = flags & if has_stencil { 3 } else { 1 };
            if eff_flags == 0 {
                return;
            }
            if self.open_pass_uses(resource, tex.memory, tex.handle) {
                self.end_pass();
            }
            self.use_depth_twin(&tex, crate::metal::texture::DEPTH, true);
            if let Some(prev) = self.pending_clears.iter_mut().find(|c| {
                c.depth
                    && tex.handle != 0
                    && c.tex.handle == tex.handle
                    && c.a.level == a.level
                    && c.a.slice == a.slice
                    && c.slice_count == slice_count
            }) {
                prev.flags |= eff_flags;
                if eff_flags & 1 != 0 {
                    prev.dval = depth;
                }
                if eff_flags & 2 != 0 {
                    prev.sval = stencil;
                }
            } else {
                self.flush_overlapping_clears(resource, tex.memory, tex.handle, a.level, a.slice, slice_count);
                self.pending_clears.push(PendingClear {
                    resource,
                    a,
                    tex,
                    size,
                    slice_count,
                    view_format,
                    depth: true,
                    flags: eff_flags,
                    color: [0.0; 4],
                    dval: depth,
                    sval: stencil,
                });
            }
        } else {
            self.use_depth_twin(&tex, crate::metal::texture::DEPTH, true);
            // Merge with an existing pending clear on the exact same DSV subresource
            // (e.g. separate depth clear followed by stencil clear).
            if let Some(prev) = self.pending_clears.iter_mut().find(|c| {
                c.depth && c.a.texture == a.texture && c.a.level == a.level && c.a.slice == a.slice && c.slice_count == slice_count
            }) {
                prev.flags |= flags;
                if flags & 1 != 0 {
                    prev.dval = depth;
                }
                if flags & 2 != 0 {
                    prev.sval = stencil;
                }
            } else {
                self.pending_clears.push(PendingClear {
                    resource,
                    a,
                    tex,
                    size,
                    slice_count,
                    view_format,
                    depth: true,
                    flags,
                    color: [0.0; 4],
                    dval: depth,
                    sval: stencil,
                });
            }
        }
    }
}

extern "system" fn clear_rtv(this: This, handle: u64, color: *const [f32; 4], count: u32, rects: *const super::Rect) {
    let Some(record) = crate::descriptor::rtv_record(handle) else { return };
    // SAFETY: four floats.
    let colour = if color.is_null() { [0.0; 4] } else { unsafe { *color } };
    // SAFETY: `count` rects when non-null.
    let rects = if count > 0 && !rects.is_null() { unsafe { std::slice::from_raw_parts(rects, count as usize) } } else { &[] };
    with_state(this, |r| {
        let defer = r.defer_clears_on();
        if !defer {
            r.end_pass();
        }
        if let Some((a, t, size, slice_count, view_format)) = attachment(&record, false) {
            let full_clear = rects.is_empty()
                || (rects.len() == 1
                    && rects[0].left <= 0
                    && rects[0].top <= 0
                    && rects[0].right >= size.0 as i32
                    && rects[0].bottom >= size.1 as i32);
            let first = a.slice;
            let type_off = if int_clears() { int_type_off(view_format) } else { 0 };
            // An integer clear that a load action's colour cannot carry exactly (R32_UINT cleared to +inf, which
            // D3D saturates to all ones) is written as integers, the way a clear of rectangles is.
            let inexact = type_off != 0 && colour.iter().any(|c| !(c.abs() < 16_777_216.0));
            let whole = [super::Rect { left: 0, top: 0, right: size.0 as i32, bottom: size.1 as i32 }];
            if (!full_clear || inexact) && format::shader_writable(view_format) && t.usage & 2 != 0 {
                let rects: &[super::Rect] = if full_clear { &whole } else { rects };
                if defer {
                    r.flush_clears_for_key(record.resource, t.memory, t.handle);
                    r.end_pass();
                } else {
                    r.flush_clears_for(record.resource);
                }
                let kind = if slice_count > 1 && t.kind != crate::metal::texture::kind::THREE {
                    crate::metal::texture::kind::TWO_ARRAY
                } else if t.kind == crate::metal::texture::kind::THREE {
                    crate::metal::texture::kind::THREE
                } else {
                    crate::metal::texture::kind::TWO
                };
                let (v_slice, v_slices) = if kind == crate::metal::texture::kind::THREE { (0, 1) } else { (u32::from(first), slice_count) };
                if let Some(v) = t.view((view_format, kind, u32::from(a.level), 1, v_slice, v_slices, 0)) {
                    let base = match kind {
                        crate::metal::texture::kind::TWO_ARRAY => 4,
                        crate::metal::texture::kind::THREE => 7,
                        _ => 1,
                    };
                    // Float to integer as D3D converts a clear colour: saturating, NaN as 0.
                    let vals = match type_off {
                        1 => colour.map(|c| c as u32),
                        2 => colour.map(|c| (c as i32) as u32),
                        _ => colour.map(f32::to_bits),
                    };
                    for rc in rects {
                        let x0 = rc.left.max(0) as u32;
                        let y0 = rc.top.max(0) as u32;
                        let x1 = (rc.right.max(0) as u32).min(size.0);
                        let y1 = (rc.bottom.max(0) as u32).min(size.1);
                        if x1 > x0 && y1 > y0 {
                            note_clear(v.handle, || {
                                format!("render target {:#x} {}x{} format {view_format}, rects {}, values {vals:x?}", record.resource as usize, size.0, size.1, rects.len())
                            });
                            r.current.stream.clear_uav(
                                base + type_off,
                                v.handle,
                                u64::from(x0) | (u64::from(y0) << 32),
                                u64::from(x1 - x0) | (u64::from(y1 - y0) << 32),
                                u64::from(slice_count),
                                vals,
                            );
                        }
                    }
                    r.current.keep.push(t);
                    return;
                }
            }
            r.defer_rtv_clear(record.resource, a, t, size, slice_count, view_format, colour);
        }
    });
}

extern "system" fn clear_dsv(this: This, handle: u64, flags: u32, depth: f32, stencil: u8, count: u32, rects: *const super::Rect) {
    let Some(record) = crate::descriptor::dsv_record(handle) else { return };
    // SAFETY: `count` rects when non-null.
    let rects = if count > 0 && !rects.is_null() { unsafe { std::slice::from_raw_parts(rects, count as usize) } } else { &[] };
    with_state(this, |r| {
        if !r.defer_clears_on() {
            r.end_pass();
        }
        if let Some((a, t, size, slice_count, view_format)) = attachment(&record, true) {
            // VICTORY_METAL_PASS_SKIP: a target whose draws are left out this frame keeps what it holds.
            if pass_skip_frame(pass_skip_rules(r.ab), size, crate::frame::current()) {
                PASS_SKIP_CLEARS.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                return;
            }
            if !rects.is_empty()
                && !(rects.len() == 1
                    && rects[0].left <= 0
                    && rects[0].top <= 0
                    && rects[0].right >= size.0 as i32
                    && rects[0].bottom >= size.1 as i32)
            {
                static SAID: std::sync::Once = std::sync::Once::new();
                SAID.call_once(|| tracing::warn!(count = rects.len(), ?size, "metal: partial-rect clear_dsv cleared whole target"));
            }
            r.defer_dsv_clear(record.resource, a, t, size, slice_count, view_format, flags, depth, stencil);
        }
    });
}

extern "system" fn copy_buffer_region(this: This, dst: This, dst_offset: u64, src: This, src_offset: u64, len: u64) {
    let (Some((to, _)), Some((from, _))) = (crate::resource::buffer_bytes(dst), crate::resource::buffer_bytes(src)) else {
        return;
    };
    copy_memory(this, to as u64 + dst_offset, from as u64 + src_offset, len, 0);
}

extern "system" fn copy_memory(this: This, dst: u64, src: u64, len: u64, _flags: u32) {
    if len == 0 {
        return;
    }
    with(this, |r| {
        let (to, from) = (crate::metal::memory::translate(dst, len), crate::metal::memory::translate(src, len));
        let (Some(to), Some(from)) = (to, from) else {
            return;
        };
        let bytes = len.min(to.left as u64).min(from.left as u64);
        if bytes == 0 {
            return;
        }
        r.end_pass();
        // Metal blit encoders execute copies strictly in order and automatically
        // synchronize via the bridge fence when switching to/from compute or render
        // encoders, so consecutive buffer copies coalesce into one blit encoder.
        r.current.stream.copy((from.handle, from.offset), (to.handle, to.offset), bytes);
        r.current.stream.fix_place(0, 1, src, bytes);
        r.current.stream.fix_place(2, 3, dst, bytes);
        r.current.gpu_writes.push((dst as usize, bytes as usize));
    });
}

impl Recording {
    /// `ExecuteIndirect` of a signature of one argument (a draw, an indexed
    /// draw, a dispatch or a mesh dispatch, as the D3D12 path runs them),
    /// its records in title memory, clamped on the GPU before they run
    /// (`metal-bridge.sh`, as `crate::indirect` clamps them). False if it
    /// cannot run (counted as an indirect call dropped): other signatures,
    /// records or a count outside the wraps, geometry pipelines.
    fn indirect(&mut self, signature: This, max: u32, records: This, offset: u64, count: This, count_offset: u64) -> bool {
        use crate::metal::stream::Indirect;
        static WHY_LOG: [AtomicU64; 8] = [const { AtomicU64::new(0) }; 8];
        let topo = self.topology;
        let why = |idx: usize, msg: &str| -> bool {
            if WHY_LOG[idx].fetch_add(1, Ordering::Relaxed) < 3 {
                tracing::warn!(idx, msg, max, offset, count_null = count.is_null(), topology = topo, "metal: indirect dropped");
            }
            false
        };
        let Some((stride, [[kind, ..]])) = crate::signature::layout(signature) else {
            return why(0, "multi-arg or missing signature");
        };
        // D3D12's kinds: draw 0, indexed 1, dispatch 2 (105, the console's
        // single dispatch), mesh 10.
        let kind = match *kind {
            0 => 0,
            1 => 1,
            2 | 105 => 2,
            10 => 3,
            _ => return why(1, "unknown kind"),
        };
        if max == 0 {
            return true;
        }
        let len = u64::from(stride) * u64::from(max - 1) + [16, 20, 12, 12][kind];
        let address = |resource: This, offset: u64| crate::resource::buffer_bytes(resource).map(|(base, _)| base as u64 + offset);
        let records_va = address(records, offset).unwrap_or(0);
        let Some(at) = (records_va != 0)
            .then(|| self.translate_cached(records_va, len).filter(|p| p.left as u64 >= len).map(|p| (p.handle, p.offset)))
            .flatten()
        else {
            return why(2, "records outside wrap");
        };
        let count_va = (!count.is_null()).then(|| address(count, count_offset)).flatten();
        let counted = match count.is_null() {
            true => None,
            false => match count_va
                .and_then(|va| self.translate_cached(va, 4).filter(|p| p.left >= 4).map(|p| (p.handle, p.offset)))
            {
                Some(c) => Some(c),
                None => return why(3, "count outside wrap"),
            },
        };
        // Resolved again at submission: the records (operands 1 and 2) and
        // the count (5 and 6).
        let fix_indirect = |s: &mut crate::metal::Stream| {
            s.fix_place(1, 2, records_va, len);
            if let Some(va) = count_va {
                s.fix_place(5, 6, va, 4);
            }
        };
        let widest = crate::indirect::widest();
        if kind == 2 && self.skip_compute_dispatch() {
            return true;
        }
        if kind == 2 {
            let Some(p) = self.metal_pipeline().filter(|p| p.compute) else {
                return true;
            };
            if !self.defer_clears_on() {
                self.flush_pending_clears("indirect");
            }
            self.end_pass();
            // Group counts come from the records: user data reads 0, every lane.
            self.thread_counts = [0; 3];
            self.pending_twin_uses.clear();
            let heaps = self.heap_handles();
            let mut arguments = std::mem::take(&mut self.arg_buf);
            let mut arg_fixes = std::mem::take(&mut self.arg_fixes);
            if !self.arguments_into(p, 0, true, &mut arguments, &mut arg_fixes) {
                self.arg_buf = arguments;
                self.arg_fixes = arg_fixes;
                return true;
            }
            self.apply_pending_twin_uses();
            if let Some(wait) = drain_before(self.pipeline as This) {
                self.current.stream.drain(wait);
            }
            let what = Indirect::Dispatch { pipeline: p.handle, threads: p.threads, heaps, arguments: &arguments };
            self.current.stream.indirect(what, at, stride, max, counted, widest);
            fix_indirect(&mut self.current.stream);
            self.current.stream.fix_bytes(&arg_fixes);
            self.arg_buf = arguments;
            self.arg_fixes = arg_fixes;
            self.ambient(p);
            self.alpha_light(p);
            return true;
        }
        let pipeline = self.metal_pipeline();
        // Indirect RECTANGLE_LIST draws (indexed or non-indexed) with a vertex input layout:
        // expand 3-corner rects into 6-vertex triangles on the GPU before the pass.
        if (kind == 0 || kind == 1)
            && max == 1
            && self.topology == RECTANGLE_LIST
            && let Some(p) = pipeline
                .filter(|p| !p.compute && p.geometry.is_none() && !p.rect_inputs.is_empty())
        {
            let rect_index = if kind == 1 {
                let Some((address, size, format)) = self.index else {
                    return why(6, "no index buffer");
                };
                let Some(place) = self.translate_cached(address, u64::from(size)) else {
                    return why(5, "index outside wrap");
                };
                let wide = format == 42;
                let avail = u64::from(size).min(place.left as u64);
                let idx_rects = ((avail / if wide { 4 } else { 2 }) / 3).min(u64::from(u32::MAX)) as u32;
                if idx_rects == 0 {
                    return true;
                }
                Some((place.handle, place.offset, wide, idx_rects, address, u64::from(size)))
            } else {
                None
            };
            if !self.bind_draw(p) {
                return true;
            }
            let mut expands = Vec::new();
            for slot in 0..16u32 {
                if p.vertex_slots & (1 << slot) == 0 {
                    continue;
                }
                let elems: Vec<u64> = p
                    .rect_inputs
                    .iter()
                    .filter(|&&(s, _, _)| s == slot)
                    .filter_map(|&(_, off, fmt)| {
                        let (n, code) = crate::primitive::rect_element_spec(fmt)?;
                        Some(u64::from(off) | (u64::from(code) << 32) | (u64::from(n) << 40))
                    })
                    .collect();
                if elems.is_empty() {
                    continue;
                }
                let Some(v) = self.vertex[slot as usize].filter(|v| v.address != 0 && v.stride > 0) else {
                    continue;
                };
                let Some(place) = self.translate_cached(v.address, u64::from(v.size)) else {
                    return why(4, "rect vertex outside wrap");
                };
                let avail = u64::from(v.size).min(place.left as u64);
                let src_verts = (avail / u64::from(v.stride)).min(u64::from(u32::MAX)) as u32;
                let max_rects = match rect_index {
                    Some((_, _, _, idx_rects, _, _)) => idx_rects,
                    None => src_verts / 3,
                };
                if src_verts == 0 || max_rects == 0 {
                    continue;
                }
                expands.push((slot, place.handle, place.offset, v.stride, src_verts, max_rects, v.address, u64::from(v.size), elems));
            }
            if !expands.is_empty() {
                for (slot, handle, offset, stride_v, src_verts, max_rects, va, vsize, elems) in expands {
                    self.current.stream.expand_rects_indirect(
                        slot,
                        handle,
                        offset,
                        stride_v,
                        src_verts,
                        max_rects,
                        rect_index.map(|(h, o, w, ..)| (h, o, w)),
                        &elems,
                    );
                    self.current.stream.fix_place(1, 2, va, vsize);
                    if let Some((_, _, _, _, idx_va, idx_len)) = rect_index {
                        self.current.stream.fix_place(6, 7, idx_va, idx_len);
                    }
                }
                let what = match rect_index {
                    Some((ih, io, wide, ..)) => Indirect::Indexed { primitive: 3, wide, index: (ih, io) },
                    None => Indirect::Draw { primitive: 3 },
                };
                self.current.stream.indirect(what, at, stride, max, counted, widest);
                fix_indirect(&mut self.current.stream);
                if let Some((_, _, _, _, idx_va, idx_len)) = rect_index {
                    self.current.stream.fix_place(10, 11, idx_va, idx_len);
                }
                return true;
            }
        }
        if self.topology == RECTANGLE_LIST
            && kind == 0
            && let Some(p) = pipeline.filter(|p| p.rect_vs)
        {
            if self.bind_draw(p) {
                self.current.stream.indirect(Indirect::RectDraw, at, stride, max, counted, widest);
                fix_indirect(&mut self.current.stream);
            }
            return true;
        }
        if self.topology == RECTANGLE_LIST
            && kind == 1
            && pipeline.is_some_and(|p| p.rect_vs)
        {
            static WARNED: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);
            if !WARNED.swap(true, std::sync::atomic::Ordering::Relaxed) {
                tracing::warn!("rect_vs: unexpected indexed ExecuteIndirect on RECTANGLE_LIST rect_vs pipeline");
            }
            return why(4, "indexed indirect on rect_vs");
        }
        let geometry = match kind {
            3 => None,
            _ => match self.geometry_draw(pipeline.and_then(|p| p.geometry)) {
                Ok(g) => g,
                Err(()) => return why(4, "geometry draw indirect"),
            },
        };
        let primitive = primitive(self.topology);
        let index = match kind {
            1 => match self.index {
                // R32_UINT (42), else R16_UINT.
                Some((address, size, format)) => match self.translate_cached(address, u64::from(size)) {
                    Some(p) => Some((p.handle, p.offset, p.gpu, format == 42, address, u64::from(size))),
                    None => return why(5, "index outside wrap"),
                },
                None => return why(6, "no index buffer"),
            },
            _ => None,
        };
        let Some(p) = pipeline else { return true };
        if !self.bind_draw(p) {
            return true;
        }
        let what = match (kind, geometry, primitive, index) {
            (0, Some(sizes), _, _) => Indirect::Geometry { sizes, indices: None },
            (1, Some(sizes), _, Some((_, _, gpu, wide, _, _))) => {
                Indirect::Geometry { sizes, indices: Some(crate::metal::stream::GeometryIndices { wide, address: gpu }) }
            }
            (0, None, Some(primitive), _) => Indirect::Draw { primitive },
            (1, None, Some(primitive), Some((handle, offset, _, wide, _, _))) => {
                Indirect::Indexed { primitive, wide, index: (handle, offset) }
            }
            (3, _, _, _) if p.mesh => Indirect::Mesh { threads: p.threads },
            _ => return why(7, "topology or non-mesh mismatch"),
        };
        // `VICTORY_METAL_MESH_CV`: a one-record mesh ExecuteIndirect may run
        // as its pipeline's twin; the bridge decides (`K_MESH_CV`). The
        // twin's compute arguments are the mesh stage's, laid out for it.
        if kind == 3 {
            if max == 1 {
                self.emit_mesh_cv(p);
            } else if crate::pipeline::mesh_cv_frame_hold(self.ab, self.pass_shadow_atlas) == Some(true) {
                // Multi-record mesh batches are always native. A depth pass
                // and a colour pass for the same mesh must take the same path.
                self.current.stream.mesh_cv_hold();
            }
        }
        // `VICTORY_METAL_MESH_MERGE=1`: the bridge may draw it with its
        // neighbours as one draw of the twin.
        if kind == 3 && max == 1 && let Some(t) = p.merge.as_ref().and_then(|s| s.twin()) {
            self.current.stream.mesh_merge(t.handle, t.user_bytes, t.table_at);
        }
        self.current.stream.indirect(what, at, stride, max, counted, widest);
        fix_indirect(&mut self.current.stream);
        // An indexed one's index buffer: operands 10 and 11 (plain) or operand 12 (geometry GPU address).
        if let Some((_, _, _, _, va, len)) = index {
            if geometry.is_some() {
                self.current.stream.fix_gpu(12, va, len);
            } else {
                self.current.stream.fix_place(10, 11, va, len);
            }
        }
        true
    }

    /// `VICTORY_METAL_MESH_CV`: if this side has MESH_CV on and `p` has a
    /// twin, records right before the mesh draw (`K_INDIRECT` kind 3 or
    /// `K_DRAW_MESH`) its stage-4 compute args and `K_MESH_CV` when it is
    /// made. A pass that must stay consistent with the rest of the frame
    /// emits a hold if the twin is unavailable.
    fn emit_mesh_cv(&mut self, p: &crate::pipeline::metal::MetalPipeline) {
        use crate::pipeline::metal::{CvDraw, cv_for_draw};
        let Some(hold_frame) = crate::pipeline::mesh_cv_frame_hold(self.ab, self.pass_shadow_atlas) else {
            return;
        };
        let Some(twin) = p.cv.as_ref() else { return };
        let cv = match cv_for_draw(twin, hold_frame) {
            CvDraw::Twin(cv) => cv,
            CvDraw::Hold => {
                if hold_frame {
                    self.current.stream.mesh_cv_hold();
                }
                return;
            }
        };
        let heaps = self.heap_handles();
        let mut args = std::mem::take(&mut self.arg_buf);
        let mut fixes = std::mem::take(&mut self.arg_fixes);
        // The same tables as the mesh stage's: their twin uses were applied.
        let ok = self.arguments_into(&cv.compute, 0, false, &mut args, &mut fixes);
        if ok {
            let s = &mut self.current.stream;
            s.args(RenderStage::CvCompute, heaps, &args);
            s.fix_bytes(&fixes);
            s.mesh_cv(
                cv.compute.handle,
                cv.render,
                cv.threads,
                cv.block,
                cv.group_vertices,
                cv.out_at,
                cv.vgroup_bytes,
                cv.igroup_bytes,
            );
        } else if hold_frame {
            // No twin record for this draw: hold, so the bridge does not draw it as mesh in a frame that
            // draws its siblings as twins (equal depth tests across passes).
            self.current.stream.mesh_cv_hold();
        }
        self.arg_buf = args;
        self.arg_fixes = fixes;
    }
}

extern "system" fn execute_indirect(this: This, signature: This, max: u32, records: This, offset: u64, count: This, count_offset: u64) {
    super::count_draw();
    with(this, |r| {
        let _ = r.indirect(signature, max, records, offset, count, count_offset);
    });
}

/// Resolves and unordered clears: dropped for now, counted.

/// A copy location's Metal texture, with the level and slice of
/// subresource `index` and the title's format; none for a stencil plane.
fn texture_at(resource: This, index: u32) -> Option<(Arc<MetalTexture>, u32, u32, u32)> {
    let (_, desc) = crate::resource::texture_memory(resource)?;
    let mut t = crate::metal::texture::texture(resource)?;
    let (mips, layers) = (t.mips.max(1), if t.kind == 7 { 1 } else { t.depth_or_layers.max(1) });
    let (level, slice, plane) = (index % mips, index / mips % layers, index / mips / layers);
    // A level the texture leaves out (`MetalTexture::drop`) cannot be copied.
    if plane == 0 && level < t.drop {
        crate::metal::texture::keep_all_mips(&t);
        // mac (`VICTORY_METAL_MIP_COPY_WHOLE=1`, off unless set): the texture is made again with every level
        // now, and this copy goes on with that one. Without it the copy that found the level left out was
        // itself dropped, and what it carried never arrived: the title copies a person's skin together from
        // parts once (1024x1024, block-compressed), and a session with `VICTORY_METAL_TEX_MIP_DROP=1` had a
        // woman's arms and chest in coloured noise right after two such copies were dropped (7 December 2026).
        static WHOLE: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
        if *WHOLE.get_or_init(|| crate::switch::on("VICTORY_METAL_MIP_COPY_WHOLE"))
            && let Some(whole) = crate::metal::texture::texture(resource)
            && level >= whole.drop
        {
            t = whole;
        }
        static LEFT_OUT: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
        let n = LEFT_OUT.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        if n < 16 || n % 1024 == 0 {
            tracing::warn!(n, level, drop = t.drop, width = t.width, height = t.height, format = desc.format, "metal: a copy names a mip level that MIP_DROP left out");
        }
    }
    (plane == 0 && level >= t.drop).then_some((t.clone(), level - t.drop, slice, desc.format))
}

/// A level's size in texels (and depth, for a 3D texture).
/// Whether `a` and `b` are `Depth32Float` and `Depth32Float_Stencil8`, in
/// either order: their depth planes hold the same 32-bit floats.
fn depth32_pair(a: u64, b: u64) -> bool {
    use crate::metal::format::mtl::{DEPTH32_FLOAT, DEPTH32_FLOAT_STENCIL8};
    matches!((a, b), (DEPTH32_FLOAT, DEPTH32_FLOAT_STENCIL8) | (DEPTH32_FLOAT_STENCIL8, DEPTH32_FLOAT))
}

fn level_size(t: &MetalTexture, level: u32) -> [u32; 3] {
    let level = level + t.drop;
    let depth = if t.kind == 7 { (t.depth_or_layers >> level).max(1) } else { 1 };
    [(t.width >> level).max(1), (t.height >> level).max(1), depth]
}

/// A copy's region: the box's origin and size, else `whole` from 0; cut to
/// what `source` and the destination's `room` from `at` hold.
fn region(source_box: Option<[u32; 6]>, whole: [u32; 3], source: [u32; 3], at: [u32; 3], room: [u32; 3]) -> ([u32; 3], [u32; 3]) {
    let (origin, size) = match source_box {
        Some(b) => ([b[0], b[1], b[2]], [b[3].saturating_sub(b[0]), b[4].saturating_sub(b[1]), b[5].saturating_sub(b[2])]),
        None => ([0; 3], whole),
    };
    let size = std::array::from_fn(|k| size[k].min(source[k].saturating_sub(origin[k])).min(room[k].saturating_sub(at[k])));
    (origin, size)
}

/// Where a footprint's texel `at` is in its buffer, and the bytes a `size`
/// texel region from it spans: (byte offset, bytes, row pitch, image pitch).
fn footprint_span(f: &crate::resource::PlacedFootprint, at: [u32; 3], size: [u32; 3]) -> Option<(u64, u64, u64, u64)> {
    let (element, block) = crate::resource::element(f.format)?;
    let blocks = |t: u32| u64::from(t).div_ceil(block);
    let pitch = u64::from(f.row_pitch);
    let image = pitch * blocks(f.height);
    let offset = f.offset + u64::from(at[2]) * image + u64::from(at[1]) / block * pitch + u64::from(at[0]) / block * element;
    let bytes = u64::from(size[2]).saturating_sub(1) * image + blocks(size[1]).saturating_sub(1) * pitch + blocks(size[0]) * element;
    Some((offset, bytes, pitch, image))
}

impl Recording {
    /// Brings copy source `t` up to date with what the title wrote into its
    /// memory, as before a draw reads it (bypassing the once-per-frame check
    /// so reused staging textures updated mid-frame are never copied stale).
    fn fresh(&mut self, t: &Arc<MetalTexture>) {
        if late_copy_source() {
            if !self.current.copy_sources.iter().any(|s| Arc::ptr_eq(s, t)) {
                self.current.copy_sources.push(t.clone());
            }
            return;
        }
        if let Some(staging) = t.refresh_now(crate::frame::current(), &mut self.current.stream) {
            self.current.staging.push(staging);
        }
    }

    /// `CopyTextureRegion` on the GPU: texture to texture, buffer rows to a
    /// texture (title memory, read as the GPU runs the copy) and a texture
    /// to buffer rows (written into title memory, which the title reads
    /// after its fence). False if it cannot be (counted): depth and stencil
    /// textures, formats of different texel sizes, regions past a wrap.
    fn copy_region(&mut self, dst: &super::CopyLocation, at: [u32; 3], src: &super::CopyLocation, source_box: Option<[u32; 6]>) -> bool {
        self.copy_region_inner(dst, at, src, source_box, true)
    }

    fn copy_region_inner(
        &mut self,
        dst: &super::CopyLocation,
        at: [u32; 3],
        src: &super::CopyLocation,
        source_box: Option<[u32; 6]>,
        bracket: bool,
    ) -> bool {
        self.flush_clears_for(src.resource);
        self.flush_clears_for(dst.resource);
        const FOOTPRINT: u32 = 1;
        let plain = |t: &MetalTexture| !format::has_depth(t.format) && !format::has_stencil(t.format);
        match (src.kind == FOOTPRINT, dst.kind == FOOTPRINT) {
            (false, false) => {
                let (Some((from, level, slice, from_format)), Some((to, to_level, to_slice, to_format))) =
                    (texture_at(src.resource, src.footprint.offset as u32), texture_at(dst.resource, dst.footprint.offset as u32))
                else {
                    return false;
                };
                let from_elem = crate::resource::element(from_format);
                let to_elem = crate::resource::element(to_format);
                // Block-size-matched uncompressed <-> BC copy (e.g. RGBA32_UINT -> BC3):
                // Metal forbids direct texture-to-texture copy between uncompressed and
                // block-compressed formats, so bounce through a pooled GPU buffer.
                if let (Some((fe, fb)), Some((te, tb))) = (from_elem, to_elem)
                    && fe == te
                    && ((fb == 1 && tb == 4) || (fb == 4 && tb == 1))
                    && plain(&from)
                    && plain(&to)
                {
                    let whole = level_size(&from, level);
                    let to_lvl = level_size(&to, to_level);
                    let (origin, src_size, dst_size, bw, bh) = if fb == 1 && tb == 4 {
                        let to_blocks = [
                            to_lvl[0].saturating_sub(at[0]).div_ceil(4),
                            to_lvl[1].saturating_sub(at[1]).div_ceil(4),
                            to_lvl[2].saturating_sub(at[2]),
                        ];
                        let (orig, sz) = region(source_box, whole, whole, [0; 3], to_blocks);
                        let dsz = [
                            (sz[0].saturating_mul(4)).min(to_lvl[0].saturating_sub(at[0])),
                            (sz[1].saturating_mul(4)).min(to_lvl[1].saturating_sub(at[1])),
                            sz[2],
                        ];
                        (orig, sz, dsz, sz[0], sz[1])
                    } else {
                        let room_texels = [
                            to_lvl[0].saturating_sub(at[0]).saturating_mul(4),
                            to_lvl[1].saturating_sub(at[1]).saturating_mul(4),
                            to_lvl[2].saturating_sub(at[2]),
                        ];
                        let (orig, sz) = region(source_box, whole, whole, [0; 3], room_texels);
                        let (bw, bh) = (sz[0].div_ceil(4), sz[1].div_ceil(4));
                        let dsz = [
                            bw.min(to_lvl[0].saturating_sub(at[0])),
                            bh.min(to_lvl[1].saturating_sub(at[1])),
                            sz[2],
                        ];
                        (orig, sz, dsz, bw, bh)
                    };
                    if src_size.contains(&0) || dst_size.contains(&0) {
                        return true;
                    }
                    let row = u64::from(bw) * fe;
                    let image = row * u64::from(bh);
                    let bytes = (image * u64::from(src_size[2])) as usize;
                    let Some(buf) = crate::metal::metal().and_then(|m| m.new_buffer(bytes.next_multiple_of(1 << 16))) else {
                        return false;
                    };
                    self.end_pass();
                    self.fresh(&from);
                    let s = &mut self.current.stream;
                    s.barrier();
                    s.download(from.handle, level, slice, origin, src_size, buf.handle, 0, row, image);
                    s.barrier();
                    s.upload(buf.handle, 0, row, image, to.handle, to_level, to_slice, at, dst_size);
                    s.barrier();
                    to.gpu_wrote_sub(to_level, to_slice);
                    self.current.keep.extend([from, to]);
                    self.current.temp_buffers.push(TempBuffer(buf.handle));
                    return true;
                }
                let whole = level_size(&from, level);
                let (origin, size) = region(source_box, whole, whole, at, level_size(&to, to_level));
                if size.contains(&0) {
                    return true;
                }
                // The depth of a Depth32Float_Stencil8 texture into a
                // Depth32Float one (GTA VI copies its 1024x576 scene depth,
                // R32G8X24 to R32, every frame; it was dropped, 37,888 times in
                // a 70-minute session on an M1 Max). Metal copies neither
                // between those formats nor one plane texture to texture, so
                // through a buffer: the depth read out with
                // DepthFromDepthStencil, four bytes a texel, then into the
                // destination. `VICTORY_DEPTH_PLANE_COPY=0` drops it as before. The other
                // way, depth to depth-stencil, runs only with
                // `VICTORY_METAL_DEPTH_PLANE_COPY=1` (which also turns this way on).
                let from_stencil = from.format == format::mtl::DEPTH32_FLOAT_STENCIL8;
                let (to_depth, to_stencil) = depth_plane_copy();
                if from.format != to.format
                    && depth32_pair(from.format, to.format)
                    && (if from_stencil { to_depth } else { to_stencil })
                {
                    let row = u64::from(size[0]) * 4;
                    let image = row * u64::from(size[1]);
                    let bytes = (image * u64::from(size[2])) as usize;
                    let Some(buf) = crate::metal::metal().and_then(|m| m.new_buffer(bytes.next_multiple_of(1 << 16))) else {
                        return false;
                    };
                    self.end_pass();
                    self.fresh(&from);
                    self.use_depth_twin(&from, crate::metal::texture::DEPTH, false);
                    self.use_depth_twin(&to, crate::metal::texture::DEPTH, true);
                    let s = &mut self.current.stream;
                    s.barrier();
                    if from_stencil {
                        s.download_plane(from.handle, level, slice, origin, size, buf.handle, 0, row, image, false);
                    } else {
                        s.download(from.handle, level, slice, origin, size, buf.handle, 0, row, image);
                    }
                    s.barrier();
                    s.upload(buf.handle, 0, row, image, to.handle, to_level, to_slice, at, size);
                    s.barrier();
                    to.gpu_wrote();
                    self.current.keep.extend([from, to]);
                    self.current.temp_buffers.push(TempBuffer(buf.handle));
                    self.note_texback(dst.resource);
                    return true;
                }
                // Formats that differ but hold texels of one size: through a
                // view of the source in the destination's format.
                let source = if from.format == to.format {
                    from.handle
                } else {
                    let same = from_elem.is_some() && from_elem == to_elem;
                    let slices = if from.kind == 7 { 1 } else { from.depth_or_layers };
                    if !plain(&from) || !plain(&to) {
                        return false;
                    }
                    match same.then(|| from.view((to.format, from.kind, 0, from.mips, 0, slices, 0))).flatten() {
                        Some(v) => v.handle,
                        None => {
                            static LOG_C1: AtomicU64 = AtomicU64::new(0);
                            if LOG_C1.fetch_add(1, Ordering::Relaxed) < 5 {
                                tracing::warn!(from_format, to_format, from_mtl = from.format, to_mtl = to.format, from_w = from.width, from_h = from.height, to_w = to.width, to_h = to.height, same, "metal: copy refused (formats)");
                            }
                            return false;
                        }
                    }
                };
                self.end_pass();
                self.fresh(&from);
                self.use_depth_twin(&from, crate::metal::texture::DEPTH, false);
                self.use_depth_twin(&to, crate::metal::texture::DEPTH, true);
                let s = &mut self.current.stream;
                if bracket {
                    s.barrier();
                }
                s.copy_texture((source, level, slice), origin, size, (to.handle, to_level, to_slice), at);
                if bracket {
                    s.barrier();
                }
                to.gpu_wrote_sub(to_level, to_slice);
                self.current.keep.extend([from, to]);
                self.note_texback(dst.resource);
                true
            }
            (true, false) => {
                let Some((to, level, slice, _)) = texture_at(dst.resource, dst.footprint.offset as u32) else { return false };
                let f = &src.footprint;
                let Some((base, _)) = crate::resource::buffer_bytes(src.resource) else { return false };
                let extent = [f.width, f.height, f.depth];
                let (origin, size) = region(source_box, extent, extent, at, level_size(&to, level));
                if size.contains(&0) {
                    return true;
                }
                let Some((offset, bytes, pitch, image)) = footprint_span(f, origin, size) else { return false };
                if !plain(&to) {
                    return false;
                }
                let place = crate::metal::memory::translate(base as u64 + offset, bytes);
                if let Some(place) = place.filter(|p| p.left as u64 >= bytes) {
                    self.end_pass();
                    let s = &mut self.current.stream;
                    s.barrier();
                    s.upload(place.handle, place.offset, pitch, image, to.handle, level, slice, at, size);
                    s.fix_place(0, 1, base as u64 + offset, bytes);
                    s.barrier();
                } else {
                    let alloc = (bytes as usize).next_multiple_of(65536);
                    let Some(buf) = crate::metal::metal().and_then(|m| m.new_buffer(alloc)) else {
                        return false;
                    };
                    self.end_pass();
                    let s = &mut self.current.stream;
                    s.barrier();
                    s.upload(buf.handle, 0, pitch, image, to.handle, level, slice, at, size);
                    s.barrier();
                    self.current.buffer_uploads.push(BufferUpload {
                        src_va: base as u64 + offset,
                        dst_ptr: buf.cpu as *mut u8,
                        len: bytes as usize,
                        handle: buf.handle,
                    });
                }
                to.gpu_wrote_sub(level, slice);
                self.current.keep.push(to);
                true
            }
            (false, true) => {
                let Some((from, level, slice, _)) = texture_at(src.resource, src.footprint.offset as u32) else { return false };
                let f = &dst.footprint;
                let Some((base, _)) = crate::resource::buffer_bytes(dst.resource) else { return false };
                let whole = level_size(&from, level);
                let (origin, size) = region(source_box, whole, whole, at, [f.width, f.height, f.depth]);
                if size.contains(&0) {
                    return true;
                }
                let Some((offset, bytes, pitch, image)) = footprint_span(f, at, size) else { return false };
                if !plain(&from) {
                    return false;
                }
                let place = crate::metal::memory::translate(base as u64 + offset, bytes);
                if let Some(place) = place.filter(|p| p.left as u64 >= bytes) {
                    self.end_pass();
                    self.fresh(&from);
                    let s = &mut self.current.stream;
                    s.barrier();
                    s.download(from.handle, level, slice, origin, size, place.handle, place.offset, pitch, image);
                    s.fix_place(9, 10, base as u64 + offset, bytes);
                    self.current.gpu_writes.push(((base as u64 + offset) as usize, bytes as usize));
                    s.barrier();
                } else {
                    let alloc = (bytes as usize).next_multiple_of(65536);
                    let Some(buf) = crate::metal::metal().and_then(|m| m.new_buffer(alloc)) else {
                        return false;
                    };
                    self.end_pass();
                    self.fresh(&from);
                    let s = &mut self.current.stream;
                    s.barrier();
                    s.download(from.handle, level, slice, origin, size, buf.handle, 0, pitch, image);
                    s.barrier();
                    self.current.buffer_downloads.push(BufferDownload {
                        dst_va: base as u64 + offset,
                        src_ptr: buf.cpu as *const u8,
                        len: bytes as usize,
                        handle: buf.handle,
                    });
                }
                self.current.keep.push(from);
                true
            }
            (true, true) => false,
        }
    }

    /// `CopyResource` of two textures: every level and slice the two share.
    fn copy_whole(&mut self, dst: This, src: This) -> bool {
        let (Some(from), Some(to)) = (crate::metal::texture::texture(src), crate::metal::texture::texture(dst)) else {
            return false;
        };
        let (mips, layers) = (from.mips.min(to.mips), if from.kind == 7 { 1 } else { from.depth_or_layers.min(to.depth_or_layers) });
        let location = |resource, index| super::CopyLocation {
            resource,
            kind: 0,
            // A subresource index shares the footprint's first dword.
            footprint: crate::resource::PlacedFootprint { offset: u64::from(index), format: 0, width: 0, height: 0, depth: 0, row_pitch: 0 },
        };
        if self.defer_clears_on() {
            self.flush_clears_for_key(src, from.memory, from.handle);
            self.flush_clears_for_key(dst, to.memory, to.handle);
        } else {
            self.flush_clears_for(src);
            self.flush_clears_for(dst);
        }
        self.end_pass();
        self.current.stream.barrier();
        let mut all = true;
        for slice in 0..layers {
            for level in 0..mips {
                let (s, d) = (slice * from.mips + level, slice * to.mips + level);
                all &= self.copy_region_inner(&location(dst, d), [0; 3], &location(src, s), None, false);
            }
        }
        self.current.stream.barrier();
        all
    }
}

/// `VICTORY_METAL_LATE_COPY_SOURCE=1` (off by default): a texture a copy
/// reads is brought up to date from title memory when the segment holding
/// the copy is submitted (after the waits that held it), in a prelude before
/// its commands, instead of when the copy is recorded. The title may record
/// a copy before the CPU or DirectStorage finishes writing its source and
/// run it after a fence; a refresh at recording then copies stale or half
/// written texels, which land in the destination's levels (coarse levels
/// a streamed texture takes from a smaller one) and stay there.
pub(crate) fn late_copy_source() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| crate::switch::on("VICTORY_METAL_LATE_COPY_SOURCE"))
}

/// Which depth-plane copies between D32_FLOAT_S8X24 and D32_FLOAT textures
/// run: (depth-stencil to depth, depth to depth-stencil). The first is on by
/// default and `VICTORY_DEPTH_PLANE_COPY=0` drops it again, as before
/// 2 December 2026; `VICTORY_METAL_DEPTH_PLANE_COPY=1` turns on both.
fn depth_plane_copy() -> (bool, bool) {
    static ON: std::sync::OnceLock<(bool, bool)> = std::sync::OnceLock::new();
    *ON.get_or_init(|| {
        let both = crate::switch::on("VICTORY_METAL_DEPTH_PLANE_COPY");
        let off = std::env::var("VICTORY_DEPTH_PLANE_COPY").is_ok_and(|v| matches!(v.trim(), "0" | "off"));
        (both || !off, both)
    })
}

/// A copy location for the dropped-copy line: for a subresource index, the
/// level, slice and plane it names and what the texture is (console and
/// Metal formats, size, mips, layers, levels left out, depth and stencil);
/// for a footprint, its format, size and pitch.
fn describe_location(loc: &super::CopyLocation) -> String {
    let f = &loc.footprint;
    if loc.kind == 1 {
        return format!(
            "footprint format={} {}x{}x{} pitch={} offset={} buffer={}",
            f.format,
            f.width,
            f.height,
            f.depth,
            f.row_pitch,
            f.offset,
            crate::resource::buffer_bytes(loc.resource).is_some()
        );
    }
    let index = f.offset as u32;
    let Some((_, desc)) = crate::resource::texture_memory(loc.resource) else {
        return format!("index={index} not a texture (null or buffer: {})", loc.resource.is_null());
    };
    let Some(t) = crate::metal::texture::texture(loc.resource) else {
        return format!(
            "index={index} console format={} {}x{}x{} mips={} dim={} flags={:#x}: no Metal texture",
            desc.format, desc.width, desc.height, desc.depth_or_array_size, desc.mip_levels, desc.dimension, desc.flags
        );
    };
    let (mips, layers) = (t.mips.max(1), if t.kind == 7 { 1 } else { t.depth_or_layers.max(1) });
    format!(
        "index={index} (level {} slice {} plane {}) console format={} mtl={} kind={} {}x{}x{} mips={} drop={} \
         depth={} stencil={} target={} flags={:#x}",
        index % mips,
        index / mips % layers,
        index / mips / layers,
        desc.format,
        t.format,
        t.kind,
        t.width,
        t.height,
        t.depth_or_layers,
        t.mips,
        t.drop,
        crate::metal::format::has_depth(t.format),
        crate::metal::format::has_stencil(t.format),
        t.target,
        desc.flags
    )
}

extern "system" fn copy_texture_region(
    this: This,
    dst: *const super::CopyLocation,
    x: u32,
    y: u32,
    z: u32,
    src: *const super::CopyLocation,
    source_box: *const [u32; 6],
) {
    // SAFETY: the title passes both locations (null tolerated) and a box or null.
    let (Some(dst), Some(src), b) = (unsafe { dst.as_ref() }, unsafe { src.as_ref() }, unsafe { source_box.as_ref() }.copied())
    else {
        return;
    };
    with(this, |r| {
        if !r.copy_region(dst, [x, y, z], src, b) {
            // A copy the GPU path cannot make is dropped: counted, and named
            // for the first 16 and every 1024th after.
            static DROPPED: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
            let n = DROPPED.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
            if n < 16 || n % 1024 == 0 {
                tracing::warn!(
                    n,
                    dst_kind = dst.kind,
                    src_kind = src.kind,
                    dst = %describe_location(dst),
                    src = %describe_location(src),
                    at = ?[x, y, z],
                    source_box = ?b,
                    "metal: a texture copy was dropped"
                );
            }
        }
    });
}

extern "system" fn copy_texture_region_x(
    this: This,
    dst: *const super::CopyLocation,
    x: u32,
    y: u32,
    z: u32,
    src: *const super::CopyLocation,
    source_box: *const [u32; 6],
    _flags: u32,
) {
    copy_texture_region(this, dst, x, y, z, src, source_box);
}

extern "system" fn copy_resource(this: This, dst: This, src: This) {
    match (crate::resource::buffer_bytes(dst), crate::resource::buffer_bytes(src)) {
        (Some((_, a)), Some((_, b))) => copy_buffer_region(this, dst, 0, src, 0, a.min(b)),
        _ => with(this, |r| {
            let _ = r.copy_whole(dst, src);
        }),
    }
}

extern "system" fn copy_resource_x(this: This, dst: This, src: This, _flags: u32) {
    copy_resource(this, dst, src);
}

extern "system" fn resolve(_: This, _: This, _: u32, _: This, _: u32, _: u32) {
    // Dropped: the first few are logged, so a run says whether the title resolves.
    static DROPPED: AtomicU64 = AtomicU64::new(0);
    let n = DROPPED.fetch_add(1, Ordering::Relaxed);
    if n < 4 || n.is_power_of_two() {
        tracing::warn!(n, "metal: a multisample resolve was dropped");
    }
}

extern "system" fn clear_unordered_uint(
    this: This,
    _gpu: u64,
    cpu: u64,
    _resource: This,
    values: *const [u32; 4],
    count: u32,
    rects: *const RECT,
) {
    clear_unordered(this, cpu, values, false, count, rects);
}

extern "system" fn clear_unordered_float(
    this: This,
    _gpu: u64,
    cpu: u64,
    _resource: This,
    values: *const [f32; 4],
    count: u32,
    rects: *const RECT,
) {
    clear_unordered(this, cpu, values.cast(), true, count, rects);
}

fn clear_unordered(this: This, cpu: u64, values: *const [u32; 4], float: bool, count: u32, rects: *const RECT) {
    // SAFETY: four 32-bit values (null tolerated).
    let Some(&vals) = (unsafe { values.as_ref() }) else { return };
    // SAFETY: `count` rects when non-null.
    let rects = if count > 0 && !rects.is_null() { unsafe { std::slice::from_raw_parts(rects, count as usize) } } else { &[] };
    let Some(view) = crate::descriptor::view(cpu) else { return };
    let (buf_target, tex_target) = match &*view {
        crate::descriptor::View::Unordered(res, _, desc) => match crate::resource::buffer_bytes(*res as This) {
            Some((at, len)) => (Some((at as u64, len, *desc)), None),
            None => (None, Some((*res as This, *desc))),
        },
        crate::descriptor::View::Placed(_, res, desc) if res[0] == 1 => {
            let len = u64::from(res[4]) | (u64::from(res[5]) << 32);
            let at = u64::from(desc[10]) | (u64::from(desc[11]) << 32);
            let words: Option<[u32; 10]> = desc[..10].try_into().ok();
            (Some((at, len, words)), None)
        }
        crate::descriptor::View::Placed(..) => match crate::descriptor::host::placed_texture(&view) {
            Some(crate::descriptor::View::Unordered(res, _, desc)) => (None, Some((res as This, desc))),
            _ => (None, None),
        },
        _ => (None, None),
    };
    with_state(this, |r| {
        if let Some((at, len, desc)) = buf_target {
            let (offset, size) = desc.as_ref().map_or((0, len), |d| crate::descriptor::metal::buffer_range(d, true, len));
            if size == 0 {
                return;
            }
            let va = at.saturating_add(offset);
            let Some(place) = r.translate_cached(va, size) else { return };
            let avail = size.min(place.left as u64);
            if avail == 0 {
                return;
            }
            r.end_pass();
            let channels: u32 = desc.as_ref().map_or(1, |d| {
                if d[1] != 1 || d[8] & 1 != 0 || d[5] != 0 || d[0] == 0 {
                    1
                } else {
                    match crate::resource::element(d[0]).map(|(b, _)| b) {
                        Some(16) => 4,
                        Some(8) => 2,
                        _ => 1,
                    }
                }
            });
            let v0 = vals[0];
            let byte = (v0 & 0xff) as u8;
            let uniform_byte = v0 == u32::from_ne_bytes([byte; 4]);
            if vals == [0; 4] || (channels == 1 && uniform_byte) {
                r.current.stream.fill(place.handle, place.offset, avail, byte);
                r.current.stream.fix_place(0, 1, va, avail);
            } else {
                let dwords = (avail / 4) as u32;
                if dwords > 0 {
                    note_clear(place.handle, || format!("buffer at {va:#x}, {avail} bytes, offset {:#x} in its span, values {vals:x?}", place.offset));
                    r.current.stream.clear_uav(
                        0,
                        place.handle,
                        place.offset,
                        u64::from(dwords) | (u64::from(channels) << 32),
                        0,
                        vals,
                    );
                    r.current.stream.fix_place(1, 2, va, avail);
                }
            }
            r.current.gpu_writes.push((va as usize, avail as usize));
            return;
        }
        let Some((resource, desc)) = tex_target else { return };
        let t = match desc.map(|d| d[0]) {
            Some(dxgi) if dxgi != 0 => crate::metal::texture::texture_as(resource, dxgi),
            _ => crate::metal::texture::texture(resource),
        };
        let Some(t) = t else { return };
        if r.defer_clears_on() {
            r.flush_clears_for_key(resource, t.memory, t.handle);
        } else {
            r.flush_clears_for(resource);
        }
        r.end_pass();
        crate::metal::texture::note_unordered(&t);
        r.note_texback(resource);
        let all = |n: u32, of: u32| if n == u32::MAX || n == 0 { of } else { n };
        let (dxgi, dim, level, first_slice, slice_count, plane) = match desc {
            Some(d) => {
                let w = &d[2..];
                let pl = match d[1] {
                    4 => w[1] as usize,
                    5 => w[3] as usize,
                    _ => 0,
                };
                let (lvl, sl, sls) = match d[1] {
                    3 | 5 | 8 => (w[0], w[1], all(w[2], t.depth_or_layers.saturating_sub(w[1]))),
                    _ => (w[0], 0, 1),
                };
                (d[0], d[1], lvl, sl, sls, pl)
            }
            None => (0, 4, 0, 0, 1, 0),
        };
        let pc = if dxgi == 0 { 0 } else { crate::resource::pc_format(dxgi) };
        let (dst_tex, view_format, int_kind) = if format::has_depth(t.format) || format::has_stencil(t.format) {
            let Some(twin) = t.depth_twin() else { return };
            let Some(pt) = twin.planes.get(plane) else { return };
            r.use_depth_twin(&t, crate::metal::texture::TWIN, true);
            let vf = if plane == 1 {
                format::mtl::R8_UINT
            } else if twin.is_u16 {
                format::mtl::R16_UINT
            } else {
                format::mtl::R32_UINT
            };
            (pt.clone(), vf, Some(false))
        } else {
            if !format::shader_writable(t.format) {
                return;
            }
            let req = if pc == 0 { format::mtl::INVALID } else { format::pixel(pc) };
            let vf = if req != format::mtl::INVALID && format::shader_writable(req) { req } else { t.format };
            let ik = if pc != 0 {
                crate::descriptor::host::integer_format(pc)
            } else {
                match vf {
                    format::mtl::R8_UINT | format::mtl::R16_UINT | format::mtl::R32_UINT | format::mtl::RG8_UINT
                    | format::mtl::RG16_UINT | format::mtl::RG32_UINT | format::mtl::RGBA8_UINT
                    | format::mtl::RGBA16_UINT | format::mtl::RGBA32_UINT | format::mtl::RGB10A2_UINT => Some(false),
                    format::mtl::R8_SINT | format::mtl::R16_SINT | format::mtl::R32_SINT | format::mtl::RG8_SINT
                    | format::mtl::RG16_SINT | format::mtl::RG32_SINT | format::mtl::RGBA8_SINT
                    | format::mtl::RGBA16_SINT | format::mtl::RGBA32_SINT => Some(true),
                    _ => None,
                }
            };
            (t.clone(), vf, ik)
        };
        let level = level.min(dst_tex.mips.saturating_sub(1));
        let is_3d = dst_tex.kind == crate::metal::texture::kind::THREE;
        let max_slices = if is_3d { (dst_tex.depth_or_layers >> level).max(1) } else { dst_tex.depth_or_layers.max(1) };
        let first_slice = if is_3d { 0 } else { first_slice.min(max_slices.saturating_sub(1)) };
        let avail_slices = max_slices.saturating_sub(first_slice).max(1);
        let view_kind = if is_3d {
            crate::metal::texture::kind::THREE
        } else if matches!(dim, 3 | 5) || slice_count > 1 {
            crate::metal::texture::kind::TWO_ARRAY
        } else {
            crate::metal::texture::kind::TWO
        };
        let view_slices = if view_kind == crate::metal::texture::kind::TWO { 1 } else { slice_count.min(avail_slices).max(1) };
        let (v_sl, v_cnt) = if is_3d { (0, 1) } else { (first_slice, view_slices) };
        let Some(v) = dst_tex.view((view_format, view_kind, level, 1, v_sl, v_cnt, 0)) else { return };
        let mip_w = (dst_tex.width >> level).max(1);
        let mip_h = (dst_tex.height >> level).max(1);
        let base = match view_kind {
            crate::metal::texture::kind::TWO_ARRAY => 4,
            crate::metal::texture::kind::THREE => 7,
            _ => 1,
        };
        let type_off = match int_kind {
            None => 0,
            Some(false) => 1,
            Some(true) => 2,
        };
        let clear_vals = if !float && int_kind.is_none() {
            vals.map(|u| (u as f32).to_bits())
        } else {
            vals
        };
        let z = if is_3d { max_slices } else { view_slices };
        note_clear(v.handle, || {
            format!(
                "texture {:#x} {}x{}x{} kind {} format {} mips {}, level {level} slices {v_sl}+{v_cnt}, view format {view_format}, values {clear_vals:x?}, rects {}",
                resource as usize, dst_tex.width, dst_tex.height, dst_tex.depth_or_layers, dst_tex.kind, dst_tex.format, dst_tex.mips, rects.len()
            )
        });
        if rects.is_empty() {
            r.current.stream.clear_uav(
                base + type_off,
                v.handle,
                0,
                u64::from(mip_w) | (u64::from(mip_h) << 32),
                u64::from(z),
                clear_vals,
            );
        } else {
            for rc in rects {
                let x0 = rc.left.max(0) as u32;
                let y0 = rc.top.max(0) as u32;
                let x1 = (rc.right.max(0) as u32).min(mip_w);
                let y1 = (rc.bottom.max(0) as u32).min(mip_h);
                if x1 > x0 && y1 > y0 {
                    r.current.stream.clear_uav(
                        base + type_off,
                        v.handle,
                        u64::from(x0) | (u64::from(y0) << 32),
                        u64::from(x1 - x0) | (u64::from(y1 - y0) << 32),
                        u64::from(z),
                        clear_vals,
                    );
                }
            }
        }
        r.current.keep.push(dst_tex);
        if !Arc::ptr_eq(&t, r.current.keep.last().unwrap()) {
            r.current.keep.push(t);
        }
    });
}

fn defer_write(this: This, address: u64, what: Written, bytes: usize) {
    if address == 0 {
        return;
    }
    with_state(this, |r| r.current.after.push((address, what, bytes)));
}

/// mac: with `VICTORY_METAL_FRAME_LEVELS=2` (the bridge's per-frame counts, which name a UAV clear by the handle it
/// clears): what each handle a UAV clear goes to is, once, so that a clear the counts show on alternate frames can be
/// named.
fn note_clear(handle: u64, what: impl FnOnce() -> String) {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    static SEEN: std::sync::Mutex<Option<std::collections::HashSet<u64>>> = std::sync::Mutex::new(None);
    if !*ON.get_or_init(|| std::env::var("VICTORY_METAL_FRAME_LEVELS").as_deref() == Ok("2")) {
        return;
    }
    let mut seen = SEEN.lock().unwrap_or_else(|e| e.into_inner());
    if seen.get_or_insert_with(Default::default).insert(handle) {
        tracing::info!(handle = format_args!("{handle:#x}"), what = %what(), "metal: a UAV clear's target");
    }
}

extern "system" fn write32(this: This, address: u64, value: u32, _flush: u32, _flags: u32) {
    defer_write(this, address, Written::Value(u64::from(value)), 4);
}

extern "system" fn write64(this: This, address: u64, value: u64, _flush: u32, flags: u32) {
    let what = super::written_kind(value, flags);
    defer_write(this, address, what, 8);
}

impl Recording {
    fn record_wait(&mut self, wait: ValueWait, uploads: Vec<Arc<super::Upload>>) {
        if !self.current.stream.is_empty()
            || !self.current.after.is_empty()
            || (self.defer_clears_on() && !self.pending_clears.is_empty())
        {
            self.close_with(uploads);
        }
        self.current.waits.push(wait);
    }
}

fn wait(this: This, wait: ValueWait) {
    let uploads = list_uploads(this);
    with_state(this, |r| r.record_wait(wait, uploads));
}

extern "system" fn sync(this: This, _flags: u32, _control: u32, _address: u64, _size: u64) {
    static SYNCS: AtomicU64 = AtomicU64::new(0);
    let n = SYNCS.fetch_add(1, Ordering::Relaxed) + 1;
    if n == 1 || n == 100 || n == 10_000 {
        tracing::info!(n, "metal: console pipeline sync recorded");
    }
    with_state(this, |r| {
        r.flush_pending_clears("sync");
        r.end_pass();
        r.current.stream.barrier();
    });
}

extern "system" fn wait32(this: This, address: u64, comparison: u32, reference: u32, mask: u32, _flags: u32) {
    wait(this, ValueWait { address, bytes: 4, comparison, reference: u64::from(reference), mask: u64::from(mask) });
}

extern "system" fn wait64(this: This, address: u64, comparison: u32, reference: u64, _flags: u32) {
    wait(this, ValueWait { address, bytes: 8, comparison, reference, mask: u64::MAX });
}

extern "system" fn begin_query(this: This, heap: This, kind: u32, index: u32) {
    crate::query::metal_census::begin(kind);
    shadow_visibility_scope(this, heap, kind, index, true);
}

extern "system" fn end_query(this: This, heap: This, kind: u32, index: u32) {
    crate::query::metal_census::end(kind);
    shadow_visibility_scope(this, heap, kind, index, false);
}

fn shadow_visibility_scope(this: This, heap: This, kind: u32, index: u32, begin: bool) {
    if kind == 0 && crate::query::shadow_visibility()
        && let Some(id) = crate::query::shadow_heap_id(heap, index)
    {
        with_state(this, |r| {
            if r.query_recording == 0 {
                r.query_recording = crate::query::metal_census::consumers::id();
            }
            r.current.stream.visibility_scope(begin, r.query_recording, id, index);
        });
    }
}

/// The complete eight-byte pieces of a resolve that fit the destination.
fn query_write_range(base: u64, len: u64, offset: u64, requested: u64) -> Option<std::ops::Range<u64>> {
    if base == 0 {
        return None;
    }
    let start = base.checked_add(offset)?;
    let available = len.checked_sub(offset)?.min(requested);
    let end = start.checked_add(available / 8 * 8)?;
    Some(start..end)
}

extern "system" fn resolve_queries(this: This, heap: This, kind: u32, first: u32, count: u32, buffer: This, offset: u64) {
    let destination = crate::resource::buffer_bytes(buffer);
    crate::query::metal_census::resolve(kind, count, buffer, offset, destination);
    let Some((at, len)) = destination else { return };
    use crate::query::metal_census::consumers::{self, Region};
    let trace_region = if kind <= 1 && offset.is_multiple_of(8) && consumers::on() {
        Region::buffer(at as u64, len, offset, u64::from(count) * 8)
    } else {
        None
    };
    // As the D3D12 path: occlusion counts pass (1 << 20), binary ones 1,
    // timestamps the clock, statistics zero.
    let (what, bytes) = super::query_value(kind);
    let Some(addresses) = query_write_range(at as u64, len, offset, u64::from(count) * bytes) else { return };
    if addresses.is_empty() {
        return;
    }
    let trace_range = trace_region.map(|region| {
        let scope = if kind == 0 && crate::query::shadow_visibility() {
            count.checked_sub(1).and_then(|tail| first.checked_add(tail)).and_then(|last| {
                crate::query::shadow_heap_id(heap, last).map(|id| (id, first, last))
            })
        } else {
            None
        };
        (region, scope)
    });
    with_state(this, |r| {
        if let Some((region, scope)) = trace_range {
            let word = r.current.stream.words().len();
            r.current.query_trace.get_or_insert_with(Box::default).resolve(word, region, buffer as usize, at as u64, scope);
        }
        // Keep writes ordered after the segment while locking the recording
        // once for the whole resolve.
        let pieces_per_query = (bytes / 8) as usize;
        r.current.after.extend(addresses.step_by(8).enumerate().map(|(piece, address)| {
            let value = if piece.is_multiple_of(pieces_per_query) { what } else { Written::Value(0) };
            (address, value, 8)
        }));
    });
}

/// Check the payload of the existing unsupported list slot. The generic
/// fallback still returns the same HRESULT and performs no predication.
pub(crate) fn note_predicate_shaped_slot(this: This, buffer: This, offset: u64, operation: usize) {
    use crate::query::metal_census::consumers;
    if this.is_null() || buffer.is_null() || operation > 1 || !offset.is_multiple_of(8)
        || !consumers::on() || !crate::metal::on()
    {
        return;
    }
    // The Xbox method signature is unverified. Keep its argument as an
    // opaque value and compare it to known ResolveQueryData buffer objects.
    with_state(this, |r| {
        r.current.query_trace.get_or_insert_with(Box::default).predicate_slot(buffer as usize, offset);
    });
}

/// The Metal method table: [`super::list_table`]'s, with these in their slots.
pub(super) const fn table(newer: bool) -> [*const (); 160] {
    const METHODS: [(usize, *const ()); 46] = [
        (9, close as *const ()),
        (10, reset as *const ()),
        (12, draw as *const ()),
        (13, draw_indexed as *const ()),
        (14, dispatch as *const ()),
        (15, copy_buffer_region as *const ()),
        (16, copy_texture_region as *const ()),
        (17, copy_resource as *const ()),
        (19, resolve as *const ()),
        (20, topology as *const ()),
        (21, viewports as *const ()),
        (22, scissors as *const ()),
        (23, blend_factor as *const ()),
        (24, stencil_ref as *const ()),
        (25, set_pipeline as *const ()),
        (26, barrier as *const ()),
        (28, begin_query as *const ()),
        (29, end_query as *const ()),
        (30, resolve_queries as *const ()),
        (32, heaps as *const ()),
        (35, compute_table as *const ()),
        (36, graphics_table as *const ()),
        (37, compute_constant as *const ()),
        (38, graphics_constant as *const ()),
        (39, compute_constants as *const ()),
        (40, graphics_constants as *const ()),
        (41, compute_view as *const ()),
        (42, graphics_view as *const ()),
        (43, compute_view as *const ()),
        (44, graphics_view as *const ()),
        (45, compute_view as *const ()),
        (46, graphics_view as *const ()),
        (47, index_buffer as *const ()),
        (48, vertex_buffers as *const ()),
        (50, targets as *const ()),
        (51, clear_dsv as *const ()),
        (52, clear_rtv as *const ()),
        (53, clear_unordered_uint as *const ()),
        (54, clear_unordered_float as *const ()),
        (59, execute_indirect as *const ()),
        (60, copy_memory as *const ()),
        (69, write32 as *const ()),
        (70, write64 as *const ()),
        (71, wait32 as *const ()),
        (72, wait64 as *const ()),
        (78, dispatch_x as *const ()),
    ];
    const MORE: [(usize, *const ()); 8] = [
        (83, copy_texture_region_x as *const ()),
        (84, copy_resource_x as *const ()),
        (98, dispatch_mesh_x as *const ()),
        (127, dispatch_mesh as *const ()),
        (129, sync as *const ()),
        (130, sync as *const ()),
        (137, reset_x as *const ()),
        (146, barrier_groups as *const ()),
    ];
    let mut f = list_table(newer);
    let mut i = 0;
    while i < METHODS.len() + MORE.len() {
        let (slot, method) = if i < METHODS.len() { METHODS[i] } else { MORE[i - METHODS.len()] };
        // 146 (enhanced barriers) is a newer list's own slot; the rest move
        // as `newer_slot` says.
        let at = if slot == 146 { slot } else if newer { super::newer_slot(slot) } else { slot };
        if slot != 146 || newer {
            f[at] = method;
        }
        i += 1;
    }
    f
}

#[cfg(test)]
mod tests {
    #[test]
    fn query_write_range_keeps_complete_pieces_without_wrapping() {
        let range = super::query_write_range;
        assert_eq!(range(0x1000, 32, 8, 16), Some(0x1008..0x1018));
        assert_eq!(range(0x1000, 19, 8, 24), Some(0x1008..0x1010));
        assert_eq!(range(0x1000, 19, 19, 24), Some(0x1013..0x1013));
        assert_eq!(range(0x1000, 19, 20, 24), None);
        assert_eq!(range(0x1000, 19, u64::MAX, 24), None);
        assert_eq!(range(u64::MAX - 7, 19, 0, 8), None);
        assert_eq!(range(0, 19, 0, 8), None);
    }

    use super::*;

    #[test]
    fn targetless_render_pass_rechecks_viewport_and_scissor_size() {
        let mut r = Recording::default();
        assert!(!r.pass());

        r.set_scissors([[0, 0, 64, 40]]);
        assert!(r.pass());
        assert!(r.pass());
        assert_eq!(r.pass.unwrap().no_target_size, (64, 40));
        assert_eq!(r.current.stream.commands(), 1);

        r.set_targets(Vec::new(), None);
        r.set_scissors([[0, 0, 64, 40]]);
        assert!(r.pass());
        assert_eq!(r.current.stream.commands(), 1);

        r.set_viewports([[0.0, 0.0, 80.0, 48.0, 0.0, 1.0]]);
        assert!(r.pass());
        r.set_scissors([[0, 0, 96, 56]]);
        assert!(r.pass());
        assert_eq!(r.pass.unwrap().no_target_size, (80, 48));
        assert_eq!(r.current.stream.commands(), 3);

        r.set_viewports([]);
        assert!(r.pass());
        assert_eq!(r.pass.unwrap().no_target_size, (96, 56));
        assert_eq!(r.current.stream.commands(), 5);

        r.end_pass();
        assert!(r.pass());
        assert_eq!(r.current.stream.commands(), 7);
    }

    #[test]
    fn cut_submission_leaves_pins_with_the_first_half() {
        let mut r = Recording::default();
        r.current.stream.barrier();
        r.current.pins.had_miss = true;
        r.cut_submission();
        r.current.stream.barrier();
        r.close();
        assert_eq!(r.done.len(), 2);
        assert!(!r.done[0].own_submission && r.done[1].own_submission);
        assert!(r.done[0].pins.had_miss && !r.done[1].pins.had_miss);
    }
    use super::super::CopyLocation;
    use crate::resource::{PlacedFootprint, buffer_bytes, test_buffer, test_texture, texture_memory};

    /// Barrier groups as the title builds them: the textures named, once each; a buffer record names no
    /// texture; a global group or a record without a resource is about everything.
    #[test]
    fn barrier_groups_name_their_textures() {
        fn texture_record(resource: usize) -> [u8; 64] {
            let mut r = [0u8; 64];
            // Layout RENDER_TARGET to SHADER_RESOURCE, every subresource.
            r[16..20].copy_from_slice(&2u32.to_le_bytes());
            r[20..24].copy_from_slice(&6u32.to_le_bytes());
            r[24..32].copy_from_slice(&resource.to_le_bytes());
            r[32..36].copy_from_slice(&u32::MAX.to_le_bytes());
            r
        }
        fn buffer_record(resource: usize) -> [u8; 40] {
            let mut r = [0u8; 40];
            r[16..24].copy_from_slice(&resource.to_le_bytes());
            r[32..40].copy_from_slice(&u64::MAX.to_le_bytes());
            r
        }
        let textures = [texture_record(0x1000), texture_record(0x2000), texture_record(0x1000)].concat();
        let buffers = [buffer_record(0x3000)].concat();
        let groups = [
            BarrierGroup { kind: GROUP_TEXTURE, count: 3, records: textures.as_ptr() },
            BarrierGroup { kind: GROUP_BUFFER, count: 1, records: buffers.as_ptr() },
            BarrierGroup { kind: GROUP_TEXTURE, count: 0, records: std::ptr::null() },
        ];
        // SAFETY: the records above.
        let (named, records) = unsafe { group_textures(&groups) }.unwrap();
        assert_eq!(named, [0x1000 as This, 0x2000 as This]);
        assert_eq!(records, [3, 1]);

        let globals = [0u8; 16];
        let global = [BarrierGroup { kind: 0, count: 1, records: globals.as_ptr() }];
        // SAFETY: as above.
        assert!(unsafe { group_textures(&global) }.is_err());
        let unnamed = texture_record(0);
        let no_resource = [BarrierGroup { kind: GROUP_TEXTURE, count: 1, records: unnamed.as_ptr() }];
        // SAFETY: as above.
        assert!(unsafe { group_textures(&no_resource) }.is_err());
        let unread = [BarrierGroup { kind: GROUP_BUFFER, count: 1, records: std::ptr::null() }];
        // SAFETY: as above.
        assert!(unsafe { group_textures(&unread) }.is_err());
    }

    /// Texture copies as the recorder records them, run on the GPU (under
    /// Wine with the bridge; else SKIPPED): a box of title texture A into B
    /// at an offset (A brought up to date from its memory first), all of B
    /// into title buffer rows, a box of those rows into texture C at an
    /// offset, and all of C into another buffer; every texel checked.
    #[test]
    fn depth_views_name_their_level_and_slice_after_their_flags() {
        // A read-only (flags 1) 2D depth view of mip 0: level 0, not 1.
        assert_eq!(view_level_and_slice(&[1, 40, 3, 1, 0, 0, 0], true), (0, 0));
        // A 2D array depth view: flags 2, mip 1, first slice 3.
        assert_eq!(view_level_and_slice(&[1, 40, 4, 2, 1, 3, 1], true), (1, 3));
        // Its multisample array: first slice 2.
        assert_eq!(view_level_and_slice(&[1, 40, 6, 0, 2, 1, 0], true), (0, 2));
        // Render target views keep theirs: a 2D array (mip 2, slice 5), 3D (mip 0, plane 7).
        assert_eq!(view_level_and_slice(&[1, 28, 5, 2, 5, 1, 0], false), (2, 5));
        assert_eq!(view_level_and_slice(&[1, 28, 8, 0, 7, 1, 0], false), (0, 7));
        assert_eq!(view_level_and_slice(&[0, 0, 0, 3, 3, 3, 3], true), (0, 0), "no description: the whole");
        assert_eq!(smallest((0, 0), (64, 32)), (64, 32));
        assert_eq!(smallest((1280, 720), (640, 1080)), (640, 720));
    }

    #[test]
    fn pass_skip_rules_name_sizes_and_the_frames_that_keep_their_draws() {
        assert!(parse_pass_skip(None).is_empty());
        assert!(parse_pass_skip(Some("")).is_empty());
        assert!(parse_pass_skip(Some("report")).is_empty(), "report counts and leaves nothing out");
        assert!(parse_pass_skip(Some("0x512,512x0,bogus,512/2")).is_empty());
        let rules = parse_pass_skip(Some(" 2048x8192/2, 512X512 ,1024x1024/4,64x64/1"));
        assert_eq!(rules, vec![(2048, 8192, 2, 0), (512, 512, 0, 0), (1024, 1024, 4, 0), (64, 64, 1, 0)]);
        // /2: every second frame is kept; none or /0: every frame is left out; /1: none is.
        assert!(!pass_skip_frame(&rules, (2048, 8192), 10));
        assert!(pass_skip_frame(&rules, (2048, 8192), 11));
        assert!(pass_skip_frame(&rules, (512, 512), 10));
        assert!(pass_skip_frame(&rules, (512, 512), 11));
        assert!(!pass_skip_frame(&rules, (1024, 1024), 12));
        assert!(pass_skip_frame(&rules, (1024, 1024), 13));
        assert!(!pass_skip_frame(&rules, (64, 64), 13));
        assert!(!pass_skip_frame(&rules, (1024, 576), 13), "a size no rule names");
        assert!(!pass_skip_frame(&[], (512, 512), 13));
        // /n@k keeps the frames numbered k modulo n.
        let odd = parse_pass_skip(Some("512x512/2@1,1024x1024/4@3,64x64/2@5"));
        assert_eq!(odd, vec![(512, 512, 2, 1), (1024, 1024, 4, 3), (64, 64, 2, 5)]);
        assert!(pass_skip_frame(&odd, (512, 512), 10) && !pass_skip_frame(&odd, (512, 512), 11));
        assert!(pass_skip_frame(&odd, (1024, 1024), 4) && !pass_skip_frame(&odd, (1024, 1024), 7));
        assert!(!pass_skip_frame(&odd, (64, 64), 7), "a phase past n counts modulo n");
        assert!(parse_pass_skip(Some("512x512/2@x,512x512/y@1")).is_empty());
    }

    #[test]
    fn pass_skip_shadows_names_the_six_shadow_targets_and_staggers_their_frames() {
        let every = |v: &str| parse_pass_skip(Some(v));
        let phases = |r: &[PassSkipRule]| r.iter().map(|&(_, _, _, k)| k).collect::<Vec<_>>();
        let two = every("shadows/2");
        assert_eq!(two.len(), 6);
        assert_eq!((two[0].0, two[0].1), (2048, 8192));
        assert_eq!(phases(&two), vec![0, 1, 0, 1, 0, 1]);
        assert_eq!(phases(&every("shadows/4")), vec![0, 1, 2, 3, 0, 1]);
        assert_eq!(phases(&every("SHADOWS/2@1")), vec![1; 6], "an explicit phase is the same for all");
        let never = every("shadows");
        assert_eq!(never.len(), 6);
        assert!(never.iter().all(|&(_, _, n, _)| n == 0), "no /n: every frame left out");
        // Staggered: the first target is kept on even frames and left out on odd ones, the second the other way.
        assert!(!pass_skip_frame(&two, (2048, 8192), 10) && pass_skip_frame(&two, (2048, 8192), 11));
        assert!(pass_skip_frame(&two, (1024, 4096), 10) && !pass_skip_frame(&two, (1024, 4096), 11));
        assert!(every("shadows/x").is_empty());
    }

    #[test]
    fn mesh_cv_keeps_scene_depth_and_color_on_the_native_path() {
        assert!(mesh_cv_shadow_atlas((1024, 4096), true, 1));
        assert!(mesh_cv_shadow_atlas((2048, 8192), true, 1));
        assert!(!mesh_cv_shadow_atlas((1024, 576), true, 1));
        assert!(!mesh_cv_shadow_atlas((1024, 4096), false, 1));
        assert!(!mesh_cv_shadow_atlas((1024, 4096), true, 2));
    }

    #[test]
    fn texture_copies_run_on_the_gpu_between_textures_and_title_memory() {
        let name = "texture_copies_run_on_the_gpu_between_textures_and_title_memory";
        let Some(m) = crate::metal::metal() else {
            println!("SKIPPED {name}: no Metal bridge (VICTORY_METAL_DLL, WINEDLLPATH)");
            return;
        };
        const RGBA8_UNORM: u32 = 28;
        let [a, b, c] = [(); 3].map(|_| test_texture(64, 64, RGBA8_UNORM, 1));
        let (memory, _) = texture_memory(a).expect("title memory");
        // SAFETY: A's 64 x 64 x 4 bytes, linear.
        let texels = unsafe { std::slice::from_raw_parts_mut(memory.cast_mut(), 64 * 64 * 4) };
        for (i, t) in texels.iter_mut().enumerate() {
            *t = (i * 7 % 251) as u8 | 1;
        }
        let rows = [(); 2].map(|_| test_buffer(1 << 16));
        for &buffer in &rows {
            let (at, len) = buffer_bytes(buffer).expect("buffer memory");
            assert_eq!(at as usize % (1 << 16), 0, "64 KiB aligned, as the wrap needs");
            crate::metal::memory::wrap(at as usize, len as usize);
        }
        let footprint = PlacedFootprint { offset: 0, format: RGBA8_UNORM, width: 64, height: 64, depth: 1, row_pitch: 256 };
        let mut r = Recording::default();
        assert!(r.copy_region(&CopyLocation::whole(b), [16, 0, 0], &CopyLocation::whole(a), Some([8, 8, 0, 40, 40, 1])));
        assert!(r.copy_region(&CopyLocation::placed(rows[0], footprint), [0; 3], &CopyLocation::whole(b), None));
        assert!(r.copy_region(&CopyLocation::whole(c), [32, 32, 0], &CopyLocation::placed(rows[0], footprint), Some([0, 0, 0, 32, 32, 1])));
        assert!(r.copy_region(&CopyLocation::placed(rows[1], footprint), [0; 3], &CopyLocation::whole(c), None));
        r.close();
        for segment in &r.done {
            let serial = m.submit_words(segment.stream.words()).expect("the stream decodes");
            assert!(m.wait(serial, std::time::Duration::from_secs(5)) >= serial, "the GPU did not finish");
        }
        assert_eq!(m.errors(), 0, "a command buffer ended in an error");
        let a_at = |x: usize, y: usize| -> [u8; 4] { texels[(y * 64 + x) * 4..][..4].try_into().unwrap() };
        let b_at = |x: usize, y: usize| if (16..48).contains(&x) && y < 32 { a_at(x - 16 + 8, y + 8) } else { [0; 4] };
        let c_at = |x: usize, y: usize| if x >= 32 && y >= 32 { b_at(x - 32, y - 32) } else { [0; 4] };
        for (buffer, want, what) in [(rows[0], &b_at as &dyn Fn(usize, usize) -> [u8; 4], "B"), (rows[1], &c_at, "C")] {
            let (at, _) = buffer_bytes(buffer).unwrap();
            // SAFETY: the buffer's first 64 rows of 256 bytes; the GPU is done.
            let got = unsafe { std::slice::from_raw_parts(at.cast_const(), 64 * 256) };
            let wrong: Vec<(usize, usize)> =
                (0..64 * 64).map(|i| (i % 64, i / 64)).filter(|&(x, y)| got[y * 256 + x * 4..][..4] != want(x, y)).collect();
            assert!(wrong.is_empty(), "{what}: {} texels wrong, the first at {:?}", wrong.len(), wrong.first());
        }
        for &buffer in &rows {
            crate::metal::memory::unwrap(buffer_bytes(buffer).unwrap().0 as usize, 0);
        }
    }

    #[cfg(victory_dxc_metal)]
    const ROOT_VIEW: &[u8] = include_bytes!(concat!(env!("OUT_DIR"), "/metal-root-view.dxil"));

    /// Root views a shader reads through the heap: the user data the
    /// recorder works out for a root SRV and a root UAV (heap indices of
    /// their wraps' raw views in the view heap twin, and the addresses'
    /// offsets there), given to root-view-test.hlsl, which reads 64 dwords
    /// through one and writes them plus one through the other. A root
    /// address no wrap holds reads 0.
    #[cfg(victory_dxc_metal)]
    #[test]
    fn root_views_read_through_the_heap_find_their_wraps() {
        use victory_shader::emit::root::{Param, ParamKind, RootLayout, with_root_signature};
        use victory_shader::emit::{ROOT_SRV_VIEW, ROOT_UAV_VIEW, ROOT_VIEW_OFFSET};
        let name = "root_views_read_through_the_heap_find_their_wraps";
        let Some(m) = crate::metal::metal() else {
            println!("SKIPPED {name}: no Metal bridge (VICTORY_METAL_DLL, WINEDLLPATH)");
            return;
        };
        let layout = RootLayout {
            params: vec![Param { kind: ParamKind::Constants { dwords: 4 }, register: 0, space: 0, visibility: Visibility::All }],
            samplers: Vec::new(),
            flags: RootLayout::flags_for(true),
        };
        let container = with_root_signature(ROOT_VIEW, &layout.serialize()).expect("container");
        let pipeline = match m.compute_pipeline(&container) {
            Ok(p) => p,
            Err(e) if e.contains("VICTORY_MSC_LIB") => {
                println!("SKIPPED {name}: {e}");
                return;
            }
            Err(e) => panic!("pipeline: {e}"),
        };
        let [from, to] = [(); 2].map(|_| test_buffer(1 << 16));
        let at = |b: This| buffer_bytes(b).expect("buffer memory");
        for b in [from, to] {
            crate::metal::memory::wrap(at(b).0 as usize, at(b).1 as usize);
        }
        // SAFETY: the source's 64 KiB.
        let source = unsafe { std::slice::from_raw_parts_mut(at(from).0.cast::<u32>(), 1 << 14) };
        for (k, w) in source.iter_mut().enumerate() {
            *w = 5000 + k as u32;
        }
        let run = |read: u64, write: u64| {
            let mut r = Recording::default();
            r.roots[1] = vec![Root::View(read), Root::View(write)];
            let values = [(0, ROOT_SRV_VIEW), (0, ROOT_VIEW_OFFSET), (1, ROOT_UAV_VIEW), (1, ROOT_VIEW_OFFSET)]
                .map(|(slot, dword)| r.user_value(true, slot, RootType::Descriptor, dword).expect("a value"));
            let arguments: Vec<u8> = values.iter().flat_map(|v| v.to_le_bytes()).collect();
            let heaps = r.heap_handles();
            assert_ne!(heaps.0, 0, "our view heap twin");
            let mut s = Stream::default();
            s.dispatch(pipeline.handle, pipeline.threads, heaps, &arguments, [1, 1, 1]);
            let serial = m.submit(&mut s).expect("submit");
            assert!(m.wait(serial, std::time::Duration::from_secs(5)) >= serial, "the GPU did not finish");
            assert_eq!(m.errors(), 0, "a command buffer ended in an error");
        };
        let (read, write) = (at(from).0 as u64 + 0x1234 * 4, at(to).0 as u64 + 0x100);
        run(read, write);
        // SAFETY: the target's first 64 KiB; the GPU is done.
        let out = unsafe { std::slice::from_raw_parts(at(to).0.cast::<u32>(), 1 << 14) };
        for i in 0..64 {
            assert_eq!(out[0x40 + i], 5000 + 0x1234 + i as u32 + 1, "dword {i} through the root views");
        }
        // A root address in no wrap reads 0 (through the null pair).
        run(0x10, write + 0x400);
        // SAFETY: as above.
        let out = unsafe { std::slice::from_raw_parts(at(to).0.cast::<u32>(), 1 << 14) };
        assert!(out[0x140..0x180].iter().all(|&w| w == 1), "{:?}", &out[0x140..0x148]);
        for b in [from, to] {
            crate::metal::memory::unwrap(at(b).0 as usize, 0);
        }
        m.release(pipeline.handle);
    }

    /// Verifies blit-based depth-twin sync (twin -> depth/stencil -> twin) for
    /// both `Depth16Unorm` and `Depth32Float_Stencil8`, plus `K_CLEAR_UAV` for
    /// buffers and partial-rect 2D textures on real Apple Silicon Metal hardware.
    #[test]
    fn depth_twin_sync_and_clear_uav_work_on_metal() {
        let name = "depth_twin_sync_and_clear_uav_work_on_metal";
        let Some(m) = crate::metal::metal() else {
            println!("SKIPPED {name}: no Metal bridge (VICTORY_METAL_DLL, WINEDLLPATH)");
            return;
        };
        let test_depth = |dxgi: u32, check_stencil: bool| {
            let res = test_texture(16, 16, dxgi, 1);
            let mt = crate::metal::texture::texture(res).expect("depth metal texture");
            assert_eq!(mt.usage & 2, 0, "depth textures must not request ShaderWrite");
            let twin = mt.depth_twin().expect("depth twin");
            let p0 = &twin.planes[0];
            let (bpp, pattern_u32): (u64, u32) = if twin.is_u16 { (2, 0x7fff) } else { (4, 0.25f32.to_bits()) };
            let bpr = (16 * bpp).next_multiple_of(256);
            let out_d = m.new_buffer((bpr * 16).next_multiple_of(65536) as usize).expect("readback d");
            let out_s = m.new_buffer(65536).expect("readback s");
            let mut s = Stream::default();
            // Fill twin plane 0 (and stencil plane 1) via K_CLEAR_UAV, sync -> depth,
            // zero twin, sync depth -> twin, and download to verify exact round-trip.
            let v0 = p0.view((p0.format, crate::metal::texture::kind::TWO, 0, 1, 0, 1, 0)).expect("v0");
            s.clear_uav(2, v0.handle, 0, 16 | (16 << 32), 1, [pattern_u32, 0, 0, 0]);
            if check_stencil {
                let p1 = &twin.planes[1];
                let v1 = p1.view((p1.format, crate::metal::texture::kind::TWO, 0, 1, 0, 1, 0)).expect("v1");
                s.clear_uav(2, v1.handle, 0, 16 | (16 << 32), 1, [0x5a, 0, 0, 0]);
            }
            s.barrier();
            assert!(mt.record_twin_sync(true, &mut s));
            s.barrier();
            s.clear_uav(2, v0.handle, 0, 16 | (16 << 32), 1, [0, 0, 0, 0]);
            if check_stencil {
                let p1 = &twin.planes[1];
                let v1 = p1.view((p1.format, crate::metal::texture::kind::TWO, 0, 1, 0, 1, 0)).expect("v1");
                s.clear_uav(2, v1.handle, 0, 16 | (16 << 32), 1, [0, 0, 0, 0]);
            }
            s.barrier();
            assert!(mt.record_twin_sync(false, &mut s));
            s.barrier();
            s.download(p0.handle, 0, 0, [0, 0, 0], [16, 16, 1], out_d.handle, 0, bpr, bpr * 16);
            if check_stencil {
                let p1 = &twin.planes[1];
                s.download(p1.handle, 0, 0, [0, 0, 0], [16, 16, 1], out_s.handle, 0, 256, 256 * 16);
            }
            let serial = m.submit(&mut s).expect("submit");
            assert!(m.wait(serial, std::time::Duration::from_secs(5)) >= serial);
            assert_eq!(m.errors(), 0, "depth twin sync GPU error for dxgi={dxgi}");
            // SAFETY: GPU finished; read first texel of row 0 and row 15.
            unsafe {
                for row in [0usize, 15] {
                    let row_ptr = (out_d.cpu + row * bpr as usize) as *const u8;
                    if twin.is_u16 {
                        let got = u16::from_le_bytes([*row_ptr, *row_ptr.add(1)]);
                        assert_eq!(got, pattern_u32 as u16, "dxgi={dxgi} row {row}");
                    } else {
                        let got = u32::from_le_bytes([*row_ptr, *row_ptr.add(1), *row_ptr.add(2), *row_ptr.add(3)]);
                        assert_eq!(got, pattern_u32, "dxgi={dxgi} row {row}");
                    }
                    if check_stencil {
                        let sp = (out_s.cpu + row * 256) as *const u8;
                        assert_eq!(*sp, 0x5a, "stencil dxgi={dxgi} row {row}");
                    }
                }
            }
            m.release(out_d.handle);
            m.release(out_s.handle);
        };
        test_depth(55, false); // DXGI_FORMAT_D16_UNORM -> Depth16Unorm
        test_depth(20, true);  // DXGI_FORMAT_D32_FLOAT_S8X24_UINT -> Depth32Float_Stencil8

        // Buffer pattern clear via K_CLEAR_UAV (mode 0, 2-channel pattern).
        let buf = m.new_buffer(65536).expect("clear buf");
        let mut s = Stream::default();
        s.clear_uav(0, buf.handle, 0, 16 | (2 << 32), 0, [0x11223344, 0x55667788, 0, 0]);
        let serial = m.submit(&mut s).expect("submit buf clear");
        assert!(m.wait(serial, std::time::Duration::from_secs(5)) >= serial);
        assert_eq!(m.errors(), 0);
        // SAFETY: GPU finished; 16 dwords written.
        let words = unsafe { std::slice::from_raw_parts(buf.cpu as *const u32, 16) };
        for i in 0..16 {
            assert_eq!(words[i], if i % 2 == 0 { 0x11223344 } else { 0x55667788 }, "word {i}");
        }
        m.release(buf.handle);
    }

    #[test]
    fn uav_watch_switch_parsing_and_interval_coalescing() {
        assert_eq!(parse_uav_watch(None), 0);
        assert_eq!(parse_uav_watch(Some("")), 0);
        assert_eq!(parse_uav_watch(Some("0")), 0);
        assert_eq!(parse_uav_watch(Some("OFF")), 0);
        assert_eq!(parse_uav_watch(Some("1")), 1);
        assert_eq!(parse_uav_watch(Some(" on ")), 1);
        assert_eq!(parse_uav_watch(Some("2")), 2);
        assert_eq!(parse_uav_watch(Some("ALL")), 2);
        assert_eq!(parse_uav_watch(Some("bogus")), 0);

        const P: usize = 64 << 10;
        let mut w = Vec::new();
        // Zero VA or zero len ignored.
        record_uav_write(&mut w, 0, 4096, P, 8);
        record_uav_write(&mut w, 0x10_0000, 0, P, 8);
        assert!(w.is_empty());

        // Single sub-page write rounds to [0x10_0000, 0x11_0000).
        record_uav_write(&mut w, 0x10_1234, 64, P, 8);
        assert_eq!(w, [(0x10_0000, 0x11_0000)]);

        // Contained repeat is a no-op (fast path).
        record_uav_write(&mut w, 0x10_8000, 128, P, 8);
        assert_eq!(w, [(0x10_0000, 0x11_0000)]);

        // Adjacent right coalesces in place.
        record_uav_write(&mut w, 0x11_0000, 16, P, 8);
        assert_eq!(w, [(0x10_0000, 0x12_0000)]);

        // Disjoint higher interval inserts sorted.
        record_uav_write(&mut w, 0x14_0010, 100, P, 8);
        assert_eq!(w, [(0x10_0000, 0x12_0000), (0x14_0000, 0x15_0000)]);

        // Bridging interval merges all three into one.
        record_uav_write(&mut w, 0x11_f000, 0x2_2000, P, 8);
        assert_eq!(w, [(0x10_0000, 0x15_0000)]);

        // Adjacent left coalesces cleanly.
        record_uav_write(&mut w, 0x0f_0000, 0x100, P, 8);
        assert_eq!(w, [(0x0f_0000, 0x15_0000)]);

        // Cap bounds distinct intervals while still allowing merges with existing intervals.
        let mut capped = Vec::new();
        record_uav_write(&mut capped, 0x10_0000, 64, P, 2);
        record_uav_write(&mut capped, 0x30_0000, 64, P, 2);
        record_uav_write(&mut capped, 0x50_0000, 64, P, 2); // dropped by cap
        assert_eq!(capped, [(0x10_0000, 0x11_0000), (0x30_0000, 0x31_0000)]);
        record_uav_write(&mut capped, 0x11_0000, 64, P, 2); // merges into existing
        assert_eq!(capped, [(0x10_0000, 0x12_0000), (0x30_0000, 0x31_0000)]);

        // Near-MAX address does not overflow or panic.
        record_uav_write(&mut capped, (usize::MAX - 16) as u64, 4096, P, 8);
    }

    #[derive(Debug, PartialEq)]
    struct RecordedPass {
        color0_tex: Handle,
        color0_slice: u16,
        color0_load: u8,
        depth_tex: Handle,
        depth_load: u8,
        depth_val: u32,
        stencil_tex: Handle,
        stencil_load: u8,
        stencil_val: u8,
        layers: u32,
    }

    fn parse_recorded_passes(words: &[u64]) -> Vec<RecordedPass> {
        let mut out = Vec::new();
        let mut i = 0;
        while i < words.len() {
            let h = words[i];
            let kind = h & 0xffff;
            let len = ((h >> 16) & 0xffff) as usize;
            assert!(len > 0 && i + len <= words.len(), "malformed stream header at {i}");
            if kind == crate::metal::stream::Kind::Pass as u64 {
                assert_eq!(len, 53);
                let o = &words[i + 1..i + 53];
                out.push(RecordedPass {
                    color0_tex: o[0],
                    color0_slice: (o[1] >> 16) as u16,
                    color0_load: (o[2] & 0xff) as u8,
                    depth_tex: o[40],
                    depth_load: (o[42] & 0xff) as u8,
                    depth_val: o[43] as u32,
                    stencil_tex: o[44],
                    stencil_load: (o[46] & 0xff) as u8,
                    stencil_val: o[47] as u8,
                    layers: o[51] as u32,
                });
            }
            i += len;
        }
        out
    }

    fn title_target_texture(width: u32, height: u32, layers: u16, format: u32, flags: u32) -> This {
        let desc: [u32; 14] = [
            3,                             // D3D12_RESOURCE_DIMENSION_TEXTURE2D
            0,                             // padding before u64 alignment
            0, 0,                          // alignment
            width, 0,                      // width (u64)
            height,                        // height
            u32::from(layers) | (1 << 16), // depth_or_array_size | (mip_levels << 16)
            format,                        // DXGI_FORMAT
            1, 0,                          // sample_count, sample_quality
            1,                             // layout: linear
            flags,                         // 1: ALLOW_RENDER_TARGET, 2: ALLOW_DEPTH_STENCIL
            0,                             // trailing pad
        ];
        let properties = [1u32, 0, 0, 0, 0];
        let mut out = std::ptr::null();
        let iid = crate::object::guid(0x696442be, 0xa72e, 0x4059, [0xbc, 0x79, 0x5b, 0x5c, 0x98, 0x04, 0x0f, 0xad]);
        let made = crate::resource::create_committed(
            std::ptr::null(),
            properties.as_ptr().cast(),
            0,
            desc.as_ptr().cast(),
            0,
            std::ptr::null(),
            &iid,
            &mut out,
        );
        assert_eq!(made, crate::object::S_OK);
        out
    }

    fn make_rtv(resource: This, desc: Option<[u32; 6]>) -> RtvRecord {
        let mut slot = [0u64; 16];
        let handle = slot.as_mut_ptr() as u64;
        let desc_ptr = desc.as_ref().map_or(std::ptr::null(), |d| d.as_ptr().cast());
        crate::descriptor::create_rtv(std::ptr::null(), resource, desc_ptr, handle);
        crate::descriptor::rtv_record(handle).expect("rtv record")
    }

    fn make_dsv(resource: This, desc: Option<[u32; 6]>) -> RtvRecord {
        let mut slot = [0u64; 16];
        let handle = slot.as_mut_ptr() as u64;
        let desc_ptr = desc.as_ref().map_or(std::ptr::null(), |d| d.as_ptr().cast());
        crate::descriptor::create_dsv(std::ptr::null(), resource, desc_ptr, handle);
        crate::descriptor::dsv_record(handle).expect("dsv record")
    }

    #[test]
    fn defer_clears_switch_parsing_and_overlap_rules() {
        assert!(!parse_defer_clears(None));
        assert!(!parse_defer_clears(Some("")));
        assert!(!parse_defer_clears(Some("0")));
        assert!(!parse_defer_clears(Some("off")));
        assert!(!parse_defer_clears(Some("FALSE")));
        assert!(!parse_defer_clears(Some("bogus")));
        assert!(parse_defer_clears(Some("1")));
        assert!(parse_defer_clears(Some(" 1 ")));
        assert!(parse_defer_clears(Some("on")));
        assert!(parse_defer_clears(Some("TRUE")));

        let p1 = 0x1000usize as This;
        let p2 = 0x2000usize as This;
        let null = std::ptr::null();
        // Non-null pointer identity matches; null never matches null.
        assert!(key_matches(p1, 0, 0, p1, 0, 0));
        assert!(!key_matches(p1, 0, 0, p2, 0, 0));
        assert!(!key_matches(null, 0, 0, null, 0, 0));
        // Backing memory alias matches across distinct pointers; zero memory never matches.
        assert!(key_matches(p1, 0x8000, 10, p2, 0x8000, 20));
        assert!(!key_matches(p1, 0, 10, p2, 0, 20));
        // Handle match works even with null pointer and zero memory.
        assert!(key_matches(p1, 0, 42, null, 0, 42));
        assert!(!key_matches(p1, 0, 42, null, 0, 43));

        // Subresource slice overlap rules.
        assert!(slices_overlap(0, 0, 4, 0, 1, 1));
        assert!(slices_overlap(0, 0, 2, 0, 1, 2));
        assert!(!slices_overlap(0, 0, 1, 0, 1, 1));
        assert!(!slices_overlap(0, 0, 4, 1, 0, 4));
    }

    #[test]
    fn defer_clears_defers_across_unrelated_passes_and_flushes_selectively() {
        let name = "defer_clears_defers_across_unrelated_passes_and_flushes_selectively";
        if crate::metal::metal().is_none() {
            println!("SKIPPED {name}: no Metal bridge (VICTORY_METAL_DLL, WINEDLLPATH)");
            return;
        }
        const RGBA8_UNORM: u32 = 28;
        let a_res = title_target_texture(32, 32, 1, RGBA8_UNORM, 1);
        let b_res = title_target_texture(32, 32, 1, RGBA8_UNORM, 1);
        let c_res = title_target_texture(32, 32, 1, RGBA8_UNORM, 1);
        let arr_res = title_target_texture(32, 32, 4, RGBA8_UNORM, 1);
        let a_rtv = make_rtv(a_res, None);
        let b_rtv = make_rtv(b_res, None);
        let arr_all = make_rtv(arr_res, Some([RGBA8_UNORM, 5, 0, 0, 4, 0]));
        let arr_s0 = make_rtv(arr_res, Some([RGBA8_UNORM, 5, 0, 0, 1, 0]));
        let arr_s1 = make_rtv(arr_res, Some([RGBA8_UNORM, 5, 0, 1, 1, 0]));
        let (a_att, a_tex, a_sz, a_cnt, a_fmt) = attachment(&a_rtv, false).expect("a");
        let (b_att, b_tex, b_sz, b_cnt, b_fmt) = attachment(&b_rtv, false).expect("b");
        let (arr_all_att, arr_tex, arr_sz, arr_all_cnt, arr_fmt) = attachment(&arr_all, false).expect("arr all");
        let (arr_s0_att, _, _, arr_s0_cnt, _) = attachment(&arr_s0, false).expect("arr s0");
        let (arr_s1_att, _, _, arr_s1_cnt, _) = attachment(&arr_s1, false).expect("arr s1");

        // 1. Default mode flushes A before opening an unrelated pass on B (3 K_PASSes);
        //    DEFER_CLEARS=1 keeps A deferred across B's pass and merges it into A's pass (2 K_PASSes).
        for (defer, want_passes) in [(false, 3usize), (true, 2usize)] {
            let mut r = Recording { defer_clears_test: Some(defer), ..Default::default() };
            r.defer_rtv_clear(a_res, a_att, a_tex.clone(), a_sz, a_cnt, a_fmt, [1.0, 0.0, 0.0, 1.0]);
            r.set_targets(vec![Some(b_rtv)], None);
            assert!(r.pass());
            r.set_targets(vec![Some(a_rtv)], None);
            assert!(r.pass());
            r.close();
            let passes = parse_recorded_passes(r.done[0].stream.words());
            assert_eq!(passes.len(), want_passes, "defer={defer}");
            if defer {
                assert_eq!((passes[0].color0_tex, passes[0].color0_load), (b_tex.handle, 0));
                assert_eq!((passes[1].color0_tex, passes[1].color0_load), (a_tex.handle, 1));
            } else {
                assert_eq!((passes[0].color0_tex, passes[0].color0_load), (a_tex.handle, 1));
                assert_eq!((passes[1].color0_tex, passes[1].color0_load), (b_tex.handle, 0));
                assert_eq!((passes[2].color0_tex, passes[2].color0_load), (a_tex.handle, 0));
            }
        }

        // 2. Under DEFER_CLEARS=1: unrelated clear keeps open pass alive, and disjoint
        //    array-slice clears stay deferred across passes targeting other slices.
        {
            let mut r = Recording { defer_clears_test: Some(true), ..Default::default() };
            r.set_targets(vec![Some(a_rtv)], None);
            assert!(r.pass());
            r.defer_rtv_clear(b_res, b_att, b_tex.clone(), b_sz, b_cnt, b_fmt, [0.0, 1.0, 0.0, 1.0]);
            assert!(r.pass.is_some(), "unrelated clear must not close open pass on A");
            r.defer_rtv_clear(arr_res, arr_s0_att, arr_tex.clone(), arr_sz, arr_s0_cnt, arr_fmt, [0.1, 0.2, 0.3, 1.0]);
            r.defer_rtv_clear(arr_res, arr_s1_att, arr_tex.clone(), arr_sz, arr_s1_cnt, arr_fmt, [0.4, 0.5, 0.6, 1.0]);
            assert_eq!(r.pending_clears.len(), 3);
            r.set_targets(vec![Some(arr_s0)], None);
            assert!(r.pass());
            assert_eq!(r.pending_clears.len(), 2, "B and Arr slice 1 stay deferred");
            r.set_targets(vec![Some(arr_s1)], None);
            assert!(r.pass());
            assert_eq!(r.pending_clears.len(), 1, "B stays deferred");
            r.close();
            let passes = parse_recorded_passes(r.done[0].stream.words());
            assert_eq!(passes.len(), 4); // A(load), Arr s0(clear), Arr s1(clear), B(flushed on close)
            assert_eq!((passes[1].color0_tex, passes[1].color0_slice, passes[1].color0_load), (arr_tex.handle, 0, 1));
            assert_eq!((passes[2].color0_tex, passes[2].color0_slice, passes[2].color0_load), (arr_tex.handle, 1, 1));
            assert_eq!((passes[3].color0_tex, passes[3].color0_load), (b_tex.handle, 1));
        }

        // 3. Selective flush on copy_whole, aliased backing memory, overlapping slices, and wait().
        {
            let mut r = Recording { defer_clears_test: Some(true), ..Default::default() };
            r.defer_rtv_clear(a_res, a_att, a_tex.clone(), a_sz, a_cnt, a_fmt, [1.0, 0.0, 0.0, 1.0]);
            r.defer_rtv_clear(b_res, b_att, b_tex.clone(), b_sz, b_cnt, b_fmt, [0.0, 1.0, 0.0, 1.0]);
            assert!(r.copy_whole(c_res, a_res));
            assert_eq!(r.pending_clears.len(), 1, "copy_whole(C, A) flushes A only, keeping B deferred");
            assert_eq!(r.pending_clears[0].resource, b_res);
            // Aliased backing-memory flush (distinct/null pointer, matching `memory`).
            r.flush_clears_for_key(std::ptr::null(), b_tex.memory, 0);
            assert!(r.pending_clears.is_empty(), "memory-alias flush must flush B");

            // Overlapping subresource clear (0..4 followed by 1..2) flushes 0..4 first in FIFO order.
            r.defer_rtv_clear(arr_res, arr_all_att, arr_tex.clone(), arr_sz, arr_all_cnt, arr_fmt, [1.0, 0.0, 0.0, 1.0]);
            r.defer_rtv_clear(arr_res, arr_s1_att, arr_tex.clone(), arr_sz, arr_s1_cnt, arr_fmt, [0.0, 0.0, 1.0, 1.0]);
            assert_eq!(r.pending_clears.len(), 1);
            assert_eq!((r.pending_clears[0].a.slice, r.pending_clears[0].slice_count), (1, 1));
            r.close();
            let passes = parse_recorded_passes(r.done[0].stream.words());
            assert_eq!(passes.len(), 4); // A(copy), B(alias), Arr 0..4(overlap), Arr 1..2(close)
            assert_eq!((passes[2].color0_tex, passes[2].layers, passes[2].color0_load), (arr_tex.handle, 4, 1));
            assert_eq!((passes[3].color0_tex, passes[3].color0_slice, passes[3].layers), (arr_tex.handle, 1, 1));
        }

        // 4. ValueWait cuts segment when only pending_clears is non-empty (never delays clear past wait).
        {
            let mut r = Recording { defer_clears_test: Some(true), ..Default::default() };
            r.defer_rtv_clear(a_res, a_att, a_tex.clone(), a_sz, a_cnt, a_fmt, [0.5, 0.5, 0.5, 1.0]);
            assert!(r.current.stream.is_empty());
            r.record_wait(
                ValueWait { address: 0x1000, bytes: 4, comparison: 0, reference: 1, mask: u64::MAX },
                Vec::new(),
            );
            assert_eq!(r.done.len(), 1, "wait() must flush pending clear into pre-wait segment");
            assert!(r.pending_clears.is_empty());
            assert_eq!(r.current.waits.len(), 1);
            let pre_passes = parse_recorded_passes(r.done[0].stream.words());
            assert_eq!(pre_passes.len(), 1);
            assert_eq!((pre_passes[0].color0_tex, pre_passes[0].color0_load), (a_tex.handle, 1));
        }
    }

    #[test]
    fn defer_clears_omits_uncleared_depth_or_stencil_plane_on_metal() {
        let name = "defer_clears_omits_uncleared_depth_or_stencil_plane_on_metal";
        let Some(m) = crate::metal::metal() else {
            println!("SKIPPED {name}: no Metal bridge (VICTORY_METAL_DLL, WINEDLLPATH)");
            return;
        };
        const D32_FLOAT_S8X24_UINT: u32 = 20;
        let res = title_target_texture(16, 16, 1, D32_FLOAT_S8X24_UINT, 2);
        let dsv = make_dsv(res, None);
        let (a, mt, size, slice_count, view_format) = attachment(&dsv, true).expect("depth attachment");
        assert_eq!(mt.format, format::mtl::DEPTH32_FLOAT_STENCIL8);

        // Stream-word verification: default attaches both planes; DEFER_CLEARS=1 omits the uncleared plane.
        let emit_one = |defer: bool, flags: u32, dval: f32, sval: u8| {
            let mut r = Recording { defer_clears_test: Some(defer), ..Default::default() };
            r.defer_dsv_clear(res, a, mt.clone(), size, slice_count, view_format, flags, dval, sval);
            r.close();
            parse_recorded_passes(r.done[0].stream.words())
        };
        let def_d = emit_one(false, 1, 0.5, 0);
        assert_eq!(def_d.len(), 1);
        assert_eq!((def_d[0].depth_tex, def_d[0].depth_load, def_d[0].stencil_tex, def_d[0].stencil_load), (mt.handle, 1, mt.handle, 0));

        let opt_d = emit_one(true, 1, 0.5, 0);
        assert_eq!(opt_d.len(), 1);
        assert_eq!((opt_d[0].depth_tex, opt_d[0].depth_load, opt_d[0].stencil_tex), (mt.handle, 1, 0));

        let opt_s = emit_one(true, 2, 0.5, 0xa5);
        assert_eq!(opt_s.len(), 1);
        assert_eq!((opt_s[0].depth_tex, opt_s[0].stencil_tex, opt_s[0].stencil_load, opt_s[0].stencil_val), (0, mt.handle, 1, 0xa5));

        let opt_both = emit_one(true, 3, 0.25, 0x5a);
        assert_eq!(opt_both.len(), 1);
        assert_eq!((opt_both[0].depth_tex, opt_both[0].depth_load, opt_both[0].stencil_tex, opt_both[0].stencil_load), (mt.handle, 1, mt.handle, 1));

        let opt_none = emit_one(true, 0, 0.0, 0);
        assert!(opt_none.is_empty(), "flags=0 clear must emit no render pass");

        // Real Apple Silicon Metal execution: verify depth-only and stencil-only
        // K_PASSes execute with 0 GPU errors and preserve the omitted plane bit-for-bit.
        let twin = mt.depth_twin().expect("depth twin");
        let p0 = &twin.planes[0];
        let p1 = &twin.planes[1];
        let out_d = m.new_buffer(65536).expect("readback d");
        let out_s = m.new_buffer(65536).expect("readback s");
        let run_clear = |flags: u32, dval: f32, sval: u8| -> (u32, u8) {
            let mut r = Recording { defer_clears_test: Some(true), ..Default::default() };
            r.defer_dsv_clear(res, a, mt.clone(), size, slice_count, view_format, flags, dval, sval);
            r.flush_pending_clears("a test");
            r.current.stream.barrier();
            assert!(mt.record_twin_sync(false, &mut r.current.stream));
            r.current.stream.barrier();
            r.current.stream.download(p0.handle, 0, 0, [0, 0, 0], [16, 16, 1], out_d.handle, 0, 256, 256 * 16);
            r.current.stream.download(p1.handle, 0, 0, [0, 0, 0], [16, 16, 1], out_s.handle, 0, 256, 256 * 16);
            r.close();
            let serial = m.submit_words(r.done[0].stream.words()).expect("submit");
            assert!(m.wait(serial, std::time::Duration::from_secs(5)) >= serial);
            assert_eq!(m.errors(), 0, "partial DSV clear GPU error (flags={flags})");
            // SAFETY: GPU finished; read texel (0, 0) and verify (0, 15) matches.
            unsafe {
                let d0 = u32::from_le_bytes(std::slice::from_raw_parts(out_d.cpu as *const u8, 4).try_into().unwrap());
                let d15 = u32::from_le_bytes(std::slice::from_raw_parts((out_d.cpu + 15 * 256) as *const u8, 4).try_into().unwrap());
                let s0 = *(out_s.cpu as *const u8);
                let s15 = *((out_s.cpu + 15 * 256) as *const u8);
                assert_eq!(d0, d15);
                assert_eq!(s0, s15);
                (d0, s0)
            }
        };
        // Step 1: seed both planes -> (0.25, 0x5a).
        assert_eq!(run_clear(3, 0.25, 0x5a), (0.25f32.to_bits(), 0x5a));
        // Step 2: depth-only clear (stencil omitted) -> depth becomes 0.75, stencil stays 0x5a.
        assert_eq!(run_clear(1, 0.75, 0x99), (0.75f32.to_bits(), 0x5a));
        // Step 3: stencil-only clear (depth omitted) -> depth stays 0.75, stencil becomes 0xa5.
        assert_eq!(run_clear(2, 0.125, 0xa5), (0.75f32.to_bits(), 0xa5));
        m.release(out_d.handle);
        m.release(out_s.handle);
    }
}
