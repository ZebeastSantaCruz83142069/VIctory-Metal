//! mac: a title pipeline as a Metal pipeline (`VICTORY_GPU=metal`).
//!
//! The same stages and root signature as the D3D12 path (`super::layout`);
//! each stage's part of the root signature goes into that stage's DXIL
//! container, and Apple's shader converter turns the containers into Metal
//! programs (`crate::metal`). The render state becomes Metal's: target
//! formats and blending in the pipeline, depth and stencil in a state of
//! their own, and the rasterizer state the recorder sets with each draw.
//!
//! Rectangle lists take the geometry shader the D3D12 path gives them
//! (`victory_shader::emit::rectangle_gs`), run through the converter's
//! geometry emulation: the vertex shader as an object program, the geometry
//! shader as a mesh program. Quads are drawn as triangle lists, as on the
//! D3D12 path.
//!
//! Input layouts are Metal's vertex fetch (`metal-bridge.sh`): each element
//! by its semantic, the title's slot at buffer 6 + slot, strides with each
//! draw's buffers. Not yet: input layouts in rectangle lists; such
//! pipelines are refused and counted ([`refused`]).

use std::collections::{HashMap, VecDeque};
use std::sync::{Arc, Condvar, Mutex, OnceLock};
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};

use victory_shader::emit::root::{Visibility, with_root_signature};
use windows::Win32::Graphics::Direct3D12::*;

use super::Shader;
use super::host::{GraphicsState, QUADS, RECTANGLES, host_blend};
use super::layout::{Layout, layout};
use crate::metal::format::{self, mtl};
use crate::metal::stream::GeometrySizes;
use crate::metal::{DepthArgs, Handle, Program, RenderTargets, VertexInput, blend_word};

/// What a draw sets besides the pipeline: `MTLCullMode`, `MTLWinding`,
/// `MTLTriangleFillMode`, depth bias, slope and clamp, `MTLDepthClipMode`.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub(crate) struct Raster {
    pub(crate) cull: u64,
    pub(crate) winding: u64,
    pub(crate) fill: u64,
    pub(crate) bias: [f32; 3],
    pub(crate) clip: u64,
}

/// A title pipeline on Metal.
pub(crate) struct MetalPipeline {
    pub(crate) compute: bool,
    pub(crate) mesh: bool,
    /// The compute or render pipeline.
    pub(crate) handle: Handle,
    /// A compute program's or a mesh program's thread-group size.
    pub(crate) threads: [u64; 3],
    /// The depth-stencil state (0: none, for compute).
    pub(crate) depth: Handle,
    pub(crate) raster: Raster,
    /// Where each stage's bindings are (the stages in `stages`' order).
    pub(crate) layout: Layout,
    pub(crate) stages: Vec<(Arc<Shader>, Visibility)>,
    /// A pipeline with a geometry program: its draw sizes. Its vertex
    /// program's arguments go to the object stage.
    pub(crate) geometry: Option<GeometrySizes>,
    /// The title's vertex buffer slots its input layout reads (bit per slot).
    pub(crate) vertex_slots: u32,
    /// Per-vertex input elements `(slot, byte_offset, dxgi_format)` when this
    /// is a rectangle-list pipeline with an input layout (expanded to triangles
    /// by `crate::primitive::expand_rects` on `DrawInstanced`).
    pub(crate) rect_inputs: Vec<(u32, u32, u32)>,
    /// Native 6-vertex-per-rect triangle-list vertex shader (`VICTORY_METAL_RECT_VS=1`)
    /// replacing the MSC Object+Mesh geometry shader for `inputs.is_empty() && RECTANGLES`.
    pub(crate) rect_vs: bool,
    /// Per-stage GPU address of its static samplers' table (in `stages` order,
    /// matching `layout.root.for_stage(v).samplers`), which the converter reads
    /// after that stage's root arguments (0: none).
    pub(crate) static_samplers: Vec<u64>,
    /// A mesh pipeline's compute + vertex twin (`VICTORY_METAL_MESH_CV`),
    /// populated asynchronously by background workers so `MetalPipeline::new`
    /// never blocks a frame on twin translation or compilation.
    pub(crate) cv: Option<Arc<CvTwin>>,
    /// A mesh pipeline's merged-draw twin (`VICTORY_METAL_MESH_MERGE=1`),
    /// made off the pipeline workers ([`MergeSlot`]).
    pub(crate) merge: Option<Arc<MergeSlot>>,
}

/// Mac (`VICTORY_METAL_MESH_MERGE=1`): a mesh pipeline whose programs read
/// their user data and group id from a table (`victory_shader::emit::
/// mesh_merge`), so that the bridge can draw a run of the title's one-record
/// mesh ExecuteIndirects as one draw: on the M1 Max each mesh draw costs
/// about 4 us whatever it draws, merged records about 0.2 us. Its root
/// arguments are the pipeline's own with the table's address put in.
pub(crate) struct MergeTwin {
    pub(crate) handle: Handle,
    /// Bytes of user data at the start of the mesh and pixel stages' root
    /// arguments (the rows the bridge copies into the table).
    pub(crate) user_bytes: [u32; 2],
    /// Where in each stage's root arguments the table's address goes
    /// (`u32::MAX`: that stage reads no table).
    pub(crate) table_at: [u32; 2],
}

/// The merged twin of mesh pipeline `pipeline` (programs `ms` and `ps`, laid
/// out as `layout`), or `None` (said why, once per pair at most).
#[allow(clippy::too_many_arguments)]
fn merge_twin(
    m: &crate::metal::Metal,
    ms: &Arc<Shader>,
    ps: Option<&Arc<Shader>>,
    stages: &[(Arc<Shader>, Visibility)],
    layout: &Layout,
    targets: &RenderTargets,
    keep_bits: u64,
    threads: [u64; 3],
) -> Option<MergeTwin> {
    use victory_shader::emit::root::{Param, ParamKind};
    // A pair the pipeline linked (mesh outputs over Metal's budget) is
    // linked again for its twin.
    let link = (!Arc::ptr_eq(&stages[0].0, ms)).then(super::merge_mesh_rows);
    let pair = super::translate_merged(ms, ps.map(Arc::as_ref), link)?;
    let mut host = vec![(&pair.mesh.translated()?.host, Visibility::Mesh)];
    if let Some(p) = &pair.pixel {
        host.push((&p.translated()?.host, Visibility::Pixel));
    }
    if host.len() != stages.len() {
        return None;
    }
    let tl = layout_of(&host);
    let table = Param {
        kind: ParamKind::Srv,
        register: u32::from(victory_shader::emit::MERGE_SLOT),
        space: victory_shader::emit::ROOT_CBV_SPACE,
        visibility: Visibility::Mesh,
    };
    let mut user_bytes = [0u32; 2];
    let mut table_at = [u32::MAX; 2];
    for (i, &(_, v)) in host.iter().enumerate() {
        let (orig, twin) = (layout.root.for_stage(v), tl.root.for_stage(v));
        if orig.samplers != twin.samplers {
            tracing::info!(mesh = %ms.hash, stage = i, "mesh merge: the twin's static samplers differ");
            return None;
        }
        let found = twin.params.iter().position(|p| Param { visibility: p.visibility, ..table } == *p);
        let mut rest = twin.params.clone();
        if let Some(k) = found {
            rest.remove(k);
        }
        if rest != orig.params {
            tracing::info!(mesh = %ms.hash, stage = i, "mesh merge: the twin's root parameters are not the pipeline's");
            return None;
        }
        // Constants 4 bytes a dword, views 8 bytes at 8-byte offsets
        // (`list::metal` lays the arguments out so).
        let mut at = 0u32;
        for (k, p) in twin.params.iter().enumerate() {
            match p.kind {
                ParamKind::Constants { dwords } => {
                    if k == 0 {
                        user_bytes[i] = 4 * dwords;
                    }
                    at += 4 * dwords;
                }
                _ => {
                    at = at.next_multiple_of(8);
                    if Some(k) == found {
                        table_at[i] = at;
                    }
                    at += 8;
                }
            }
        }
        // A stage whose user data is not first has none the table holds.
        if layout.stages[i].user_data.is_some_and(|(param, _)| orig.params.first() != layout.root.params.get(param as usize)) {
            return None;
        }
    }
    if table_at[0] == u32::MAX {
        return None;
    }
    if table_at[1] == u32::MAX {
        user_bytes[1] = 0;  // the pixel program reads none: rows need not hold it
    }
    let containers: Option<Vec<Vec<u8>>> =
        host.iter().map(|&(h, v)| with_root_signature(&h.dxil, &tl.root.for_stage(v).serialize()).ok()).collect();
    let containers = containers?;
    let fragment = containers.get(1).map(Vec::as_slice);
    match m.render_pipeline(Program::Mesh(&containers[0]), fragment, targets, &[], keep_bits) {
        Ok(p) if p.threads == threads => Some(MergeTwin { handle: p.handle, user_bytes, table_at }),
        Ok(p) => {
            tracing::info!(mesh = %ms.hash, ?threads, twin = ?p.threads, "mesh merge: the twin's group size differs");
            crate::metal::memory::bury(p.handle);
            None
        }
        Err(e) => {
            tracing::info!(mesh = %ms.hash, error = %e, "mesh merge: twin pipeline refused");
            None
        }
    }
}

/// A mesh pipeline's merged twin as it is being made: on its own
/// lowest-priority worker (`victory-mesh-merge`), never on the pipeline
/// workers. Apple's converter takes minutes over some twins (vbo-mmg1, 8 Dec:
/// six pipeline workers waited in `convert_as` on twins, the title's mesh
/// pipelines stopped being made, and the world never drew).
pub(crate) struct MergeSlot {
    made: OnceLock<Option<MergeTwin>>,
    job: Mutex<Option<MergeJob>>,
    /// The first `CV_FRAME` (presents) it may draw in: two after it was
    /// made, so that the passes of one frame agree.
    ready_frame: AtomicU64,
    /// Put at the front of the queue already (a frame drew the pipeline).
    urgent: AtomicBool,
}

struct MergeJob {
    ms: Arc<Shader>,
    ps: Option<Arc<Shader>>,
    stages: Vec<(Arc<Shader>, Visibility)>,
    layout: Layout,
    targets: RenderTargets,
    keep_bits: u64,
    threads: [u64; 3],
}

impl MergeSlot {
    /// The twin, once made and past the frames it was made in; a pipeline
    /// drawn before its twin is made moves to the front of the queue.
    pub(crate) fn twin(self: &Arc<Self>) -> Option<&MergeTwin> {
        let Some(made) = self.made.get() else {
            if !self.urgent.swap(true, Ordering::AcqRel) {
                let (lock, cv) = merge_queue();
                lock.lock().unwrap_or_else(|e| e.into_inner()).push_front(self.clone());
                cv.notify_one();
            }
            return None;
        };
        let t = made.as_ref()?;
        (self.ready_frame.load(Ordering::Acquire) <= CV_FRAME.load(Ordering::Acquire)).then_some(t)
    }
}

/// Twins queued, made, and not made (logged every 25 done).
static MERGE_COUNTS: [AtomicU64; 3] = [const { AtomicU64::new(0) }; 3];

static MERGE_Q: OnceLock<(Mutex<VecDeque<Arc<MergeSlot>>>, Condvar)> = OnceLock::new();

fn merge_queue() -> &'static (Mutex<VecDeque<Arc<MergeSlot>>>, Condvar) {
    MERGE_Q.get_or_init(|| {
        // One worker by default (VICTORY_METAL_MESH_MERGE_WORKERS): the
        // converter is slow over twins and the title's threads come first.
        let workers = std::env::var("VICTORY_METAL_MESH_MERGE_WORKERS").ok().and_then(|v| v.trim().parse().ok()).unwrap_or(1usize).clamp(1, 4);
        for i in 0..workers {
            let _ = std::thread::Builder::new().name(format!("victory-mesh-merge-{i}")).spawn(merge_worker);
        }
        (Mutex::new(VecDeque::new()), Condvar::new())
    })
}

fn merge_worker() {
    // SAFETY: a plain call on our own thread.
    unsafe {
        use windows::Win32::System::Threading::*;
        let _ = SetThreadPriority(GetCurrentThread(), THREAD_PRIORITY_LOWEST);
    }
    let (lock, cv) = merge_queue();
    loop {
        let slot = {
            let mut q = lock.lock().unwrap_or_else(|e| e.into_inner());
            loop {
                if let Some(t) = q.pop_front() {
                    break t;
                }
                q = cv.wait(q).unwrap_or_else(|e| e.into_inner());
            }
        };
        let Some(job) = slot.job.lock().unwrap_or_else(|e| e.into_inner()).take() else { continue };
        // The pipeline is gone already: nothing to make.
        if Arc::strong_count(&slot) == 1 {
            continue;
        }
        let made = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
            let m = crate::metal::metal()?;
            merge_twin(m, &job.ms, job.ps.as_ref(), &job.stages, &job.layout, &job.targets, job.keep_bits, job.threads)
        }))
        .unwrap_or(None);
        MERGE_COUNTS[if made.is_some() { 1 } else { 2 }].fetch_add(1, Ordering::Relaxed);
        let [queued, ok, not] = [0, 1, 2].map(|i| MERGE_COUNTS[i].load(Ordering::Relaxed));
        if (ok + not) % 25 == 0 || ok + not == queued {
            tracing::info!(queued, made = ok, not_made = not, "mesh merge: twins so far");
        }
        slot.ready_frame.store(CV_FRAME.load(Ordering::Acquire).saturating_add(2), Ordering::Release);
        if let Err(Some(t)) = slot.made.set(made) {
            crate::metal::memory::bury(t.handle);
        }
        if Arc::strong_count(&slot) == 1
            && let Some(Some(t)) = slot.made.get()
        {
            // Dropped while it was being made: its Drop saw no twin.
            crate::metal::memory::bury(t.handle);
        }
    }
}

fn enqueue_merge(job: MergeJob) -> Arc<MergeSlot> {
    let slot = Arc::new(MergeSlot {
        made: OnceLock::new(),
        job: Mutex::new(Some(job)),
        ready_frame: AtomicU64::new(u64::MAX),
        urgent: AtomicBool::new(false),
    });
    MERGE_COUNTS[0].fetch_add(1, Ordering::Relaxed);
    let (lock, cv) = merge_queue();
    lock.lock().unwrap_or_else(|e| e.into_inner()).push_back(slot.clone());
    cv.notify_one();
    slot
}

fn layout_of(host: &[(&victory_shader::emit::HostShader, Visibility)]) -> Layout {
    layout(host, false, true)
}

/// A mesh pipeline's twin as it is being made ([`MetalPipeline::cv`]).
pub(crate) struct CvTwin {
    made: OnceLock<Option<Box<MeshCv>>>,
    /// The work to make it, taken by the first worker that gets to it (from
    /// the queue or, once a frame draws the pipeline, the urgent list).
    job: Mutex<Option<CvJob>>,
    /// On the urgent list already.
    urgent: AtomicBool,
    /// Currently counted in `CV_PENDING` (tracks lazy vs eager enqueue cleanly).
    queued: AtomicBool,
    /// Earliest `CV_FRAME` in which this twin may activate (prevents a
    /// background worker from turning a twin on mid-frame between depth
    /// pre-pass and G-buffer).
    ready_frame: AtomicU64,
    /// Key into `CV_COMPUTE_MADE` for fast cached-compute checks.
    ms_key: ([u8; 32], bool),
}

/// Mac (`VICTORY_METAL_MESH_CV=1`): a mesh pipeline's twin. On the M1 Max
/// an indirect mesh draw costs the driver about 4 us whatever it draws; the
/// title draws thousands a frame. The twin runs the mesh program as a
/// compute program that writes its vertices, indices and per-primitive
/// values to a buffer (`victory_shader::emit::mesh_cv`), then draws them as
/// indexed triangles (when `igroup_bytes != 0`, no per-primitive outputs) or
/// non-indexed triangles with a vertex program that reads them back and the
/// mesh pipeline's own pixel program. The bridge (`K_MESH_CV`) sizes the
/// buffer from the draw's group counts and patches its address in.
pub(crate) struct MeshCv {
    /// The mesh program as compute: one stage, visible to all; its root
    /// arguments are the mesh stage's (from the graphics roots) plus the
    /// output buffer's address at `out_at`.
    /// Shared by every mesh pipeline of the same mesh program ([`cv_compute`]).
    pub(crate) compute: Arc<MetalPipeline>,
    /// The vertex program that reads the buffer, with the mesh pipeline's
    /// pixel program; its root arguments are the buffer's address alone.
    /// Shared by every twin of the same vertex shape, pixel program and
    /// targets ([`cv_render`]), kept for the process's life (never buried).
    pub(crate) render: Handle,
    /// Byte of the output buffer's address in the compute program's root
    /// arguments.
    pub(crate) out_at: u32,
    /// The mesh program's thread-group size, one group's bytes in the
    /// buffer (non-indexed), and vertices/indices drawn per group (primitive
    /// slots times 3).
    pub(crate) threads: u32,
    pub(crate) block: u32,
    pub(crate) group_vertices: u32,
    /// Indexed mode (`shape.is_indexed()`): bytes of one group's vertices and
    /// bytes of one group's index triples (0 = non-indexed).
    pub(crate) vgroup_bytes: u32,
    pub(crate) igroup_bytes: u32,
}

/// A mesh program's compute twin and where its output address goes.
struct CvCompute {
    pipe: Arc<MetalPipeline>,
    out_at: u32,
    cv: Arc<super::CvTranslation>,
}

type CvComputeCell = Arc<OnceLock<Option<Arc<CvCompute>>>>;
static CV_COMPUTE_MADE: Mutex<Option<HashMap<([u8; 32], bool), CvComputeCell>>> = Mutex::new(None);

fn cv_compute_key(ms: &Arc<Shader>, keep_checks: bool, depth_only: bool) -> ([u8; 32], bool) {
    let options = ms.options.unwrap_or_else(crate::shader_cache::runtime_options);
    (crate::cv_cache::key(&ms.full_hash, options, depth_only), keep_checks)
}

fn cv_compute_cached(key: ([u8; 32], bool)) -> bool {
    CV_COMPUTE_MADE
        .lock()
        .unwrap_or_else(|e| e.into_inner())
        .as_ref()
        .and_then(|m| m.get(&key))
        .is_some_and(|cell| cell.get().is_some())
}

/// The compute twin of mesh program `ms` (with or without its bounds
/// checks), made once and shared by all its mesh pipelines: the title makes
/// ~2,000 mesh pipelines from a few hundred mesh programs (vbq85-cv1), and
/// each twin compile costs a converter run and a Metal compile.
fn cv_compute(m: &crate::metal::Metal, ms: &Arc<Shader>, keep_checks: bool, depth_only: bool) -> Option<Arc<CvCompute>> {
    let options = ms.options.unwrap_or_else(crate::shader_cache::runtime_options);
    let key = crate::cv_cache::key(&ms.full_hash, options, depth_only);
    let cell: CvComputeCell = CV_COMPUTE_MADE
        .lock()
        .unwrap_or_else(|e| e.into_inner())
        .get_or_insert_with(HashMap::new)
        .entry((key, keep_checks))
        .or_default()
        .clone();
    cell.get_or_init(|| {
        let cv = super::translate_cv(ms, key, options, depth_only)?;
        let host = &cv.shader.translated()?.host;
        let clayout = layout(&[(host, Visibility::All)], true, true);
        let stage = clayout.root.for_stage(Visibility::All);
        let c = with_root_signature(&host.dxil, &stage.serialize()).ok()?;
        let samplers =
            if stage.samplers.is_empty() { 0 } else { crate::descriptor::metal::static_sampler_table(&stage.samplers).unwrap_or(0) };
        // The output buffer's place in the root arguments, laid out as
        // `list::metal` lays them out: constants 4 bytes a dword, views 8
        // bytes at 8-byte offsets.
        let out_param = clayout.stages[0].root_uavs.iter().find(|(slot, _)| *slot == victory_shader::emit::CV_SLOT)?.1;
        let mut at = 0u32;
        let mut out_at = None;
        for (i, p) in clayout.root.params.iter().enumerate() {
            match p.kind {
                victory_shader::emit::root::ParamKind::Constants { dwords } => at += 4 * dwords,
                _ => {
                    at = at.next_multiple_of(8);
                    if i as u32 == out_param {
                        out_at = Some(at);
                    }
                    at += 8;
                }
            }
        }
        let out_at = out_at?;
        let p = match m.title_compute_pipeline(&c, keep_checks) {
            Ok(p) => p,
            Err(e) => {
                tracing::info!(mesh = %ms.hash, error = %e, "mesh as compute: compute pipeline refused");
                return None;
            }
        };
        let pipe = Arc::new(MetalPipeline {
            compute: true,
            mesh: false,
            handle: p.handle,
            threads: p.threads,
            depth: 0,
            raster: Raster::default(),
            layout: clayout,
            stages: vec![(cv.shader.clone(), Visibility::All)],
            geometry: None,
            vertex_slots: 0,
            rect_inputs: Vec::new(),
            rect_vs: false,
            static_samplers: vec![samplers],
            cv: None,
            merge: None,
        });
        Some(Arc::new(CvCompute { pipe, out_at, cv }))
    })
    .clone()
}

/// The twin's render pipeline for vertex shape `shape`, pixel container
/// `fragment` and `targets`, made once per distinct triple (Metal keeps
/// depth, stencil and raster state outside the pipeline, so many title
/// pipelines share one).
fn cv_render(
    m: &crate::metal::Metal,
    shape: &victory_shader::emit::CvShape,
    mesh_hash: &str,
    fragment: Option<&[u8]>,
    frag_hash: Option<&str>,
    targets: &RenderTargets,
) -> Option<Handle> {
    type Key = (victory_shader::emit::CvShape, Option<[u8; 32]>, [u64; 8], u64, u64, u64, bool, [u64; 8], u64, u64);
    type Cell = Arc<OnceLock<Option<Handle>>>;
    static MADE: Mutex<Option<HashMap<Key, Cell>>> = Mutex::new(None);
    let keep_bits = crate::mac_switches::nobounds_gfx_keep_bits(None, None, frag_hash);
    let t = targets;
    let key: Key = (
        shape.clone(),
        fragment.map(|f| *blake3::hash(f).as_bytes()),
        t.colors,
        t.depth,
        t.stencil,
        t.samples,
        t.alpha_to_coverage,
        t.blend,
        t.topology,
        keep_bits,
    );
    let cell: Cell =
        MADE.lock().unwrap_or_else(|e| e.into_inner()).get_or_insert_with(HashMap::new).entry(key).or_default().clone();
    *cell.get_or_init(|| {
        let vc = cv_vertex_container(shape, mesh_hash)?;
        match m.render_pipeline(Program::Vertex(&vc), fragment, targets, &[], keep_bits) {
            Ok(r) => Some(r.handle),
            Err(e) => {
                tracing::info!(mesh = %mesh_hash, error = %e, "mesh as compute: vertex pipeline refused");
                None
            }
        }
    })
}

/// Pipelines with a mesh twin made, and mesh pipelines refused one.
static CV_MADE: [AtomicU64; 2] = [const { AtomicU64::new(0) }; 2];

/// (made, refused) mesh twins so far.
pub(crate) fn cv_made() -> [u64; 2] {
    [CV_MADE[0].load(Ordering::Relaxed), CV_MADE[1].load(Ordering::Relaxed)]
}

/// Twin jobs queued or compiling ([`enqueue_mesh_cv`]).
static CV_PENDING: AtomicU64 = AtomicU64::new(0);
/// Frames Rust saw a mesh pipeline drawn without its twin in that frame or
/// the one before, so far ([`cv_latch`]; the bridge holds the twins back
/// itself, see [`CvDraw::Hold`]).
static CV_HELD: AtomicU64 = AtomicU64::new(0);
/// The frame being recorded (counted at presents) and the last one in which
/// a mesh pipeline was drawn without a twin ready ([`cv_for_draw`]).
static CV_FRAME: AtomicU64 = AtomicU64::new(0);
static CV_MISSING: AtomicU64 = AtomicU64::new(0);
/// The last frame a draw took its twin ([`cv_for_draw`]; 0: none yet).
static CV_TWIN_FRAME: AtomicU64 = AtomicU64::new(0);
/// Set once twins drew and no drawn mesh pipeline lacked its twin for 8
/// frames: from then on a drawn pipeline whose twin is not made yet has it
/// made right there, within a budget a frame ([`cv_sync_ms`]).
static CV_WARM: AtomicBool = AtomicBool::new(false);
/// Twins made on the recording thread ([`cv_make_now`]) and how long they
/// took (ns), and the draws that held the twins back.
static CV_SYNC: [AtomicU64; 3] = [const { AtomicU64::new(0) }; 3];
/// The frame [`CV_SYNC_SPENT`] counts for, and the ns spent in it.
static CV_SYNC_AT: AtomicU64 = AtomicU64::new(u64::MAX);
static CV_SYNC_SPENT: AtomicU64 = AtomicU64::new(0);

/// `VICTORY_METAL_MESH_CV_SYNC=<ms>` (default 0, off since vmb89; was 100): once the twins
/// are warm ([`CV_WARM`]), a draw of a mesh pipeline whose twin is not made
/// yet makes it on the recording thread, up to this many ms of such work a
/// frame (a hitch when new title pipelines first draw), instead of drawing as
/// mesh and holding every twin back for the frames until a worker gets to
/// it. Held frames are safe (the bridge switches whole frames), but the
/// frame the new pipeline first draws in can draw one object both ways (its
/// depth pass's pipeline with a twin, its colour pass's without one).
/// Off by default: CV_WARM turns on before the world's own pipelines first
/// draw, so at world load 218-251 twins were made on the recording thread
/// at 200-280 ms each (vbq88-cv1, vbq88-mvcv: 1-10 fps for 1-2 minutes);
/// holding draws natively at the base frame rate until the workers are done.
fn cv_sync_ms() -> u64 {
    static MS: OnceLock<u64> = OnceLock::new();
    *MS.get_or_init(|| {
        std::env::var("VICTORY_METAL_MESH_CV_SYNC").ok().and_then(|v| v.trim().parse::<u64>().ok()).unwrap_or(0)
    })
}

/// `VICTORY_METAL_MESH_CV_LAZY=1` (off by default): enqueue mesh twins only when
/// their pipeline is first drawn rather than eagerly at pipeline creation.
fn cv_lazy_on() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| {
        std::env::var("VICTORY_METAL_MESH_CV_LAZY")
            .ok()
            .is_some_and(|v| !matches!(v.trim(), "" | "0" | "off" | "false"))
    })
}

/// `VICTORY_METAL_MESH_CV_DEPTH_ONLY=1` (off by default): prune arbitrary
/// outputs on depth-only (`fragment.is_none()`) MESH_CV twins so they write
/// only `SV_Position` (16 B/v) / clip distances, draw 100% indexed, and let
/// DCE drop unused attribute math from shadow and Z-prepass mesh shaders.
fn cv_depth_only_on() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| {
        let on = std::env::var("VICTORY_METAL_MESH_CV_DEPTH_ONLY")
            .ok()
            .is_some_and(|v| !matches!(v.trim(), "" | "0" | "off" | "false"));
        if on {
            tracing::info!("VICTORY_METAL_MESH_CV_DEPTH_ONLY=1: depth-only MESH_CV twins prune arbitrary outputs (position/clip only)");
        }
        on
    })
}

/// `VICTORY_METAL_MESH_CV_SYNC_RENDER` (default on): during a live twin frame,
/// if a newly drawn pipeline's mesh compute twin is already cached (e.g. drawn
/// as a twin in the depth pre-pass), link its `cv_render` synchronously so the
/// G-buffer draw matches the depth pre-pass instead of splitting twin vs mesh.
fn cv_sync_render_on() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| {
        std::env::var("VICTORY_METAL_MESH_CV_SYNC_RENDER")
            .ok()
            .map_or(true, |v| !matches!(v.trim(), "0" | "off" | "false"))
    })
}

/// At a present (on the submit worker, in submission order): the frame
/// count moves on; counts the frames a drawn mesh pipeline lacked its twin
/// in it or the 7 before, and notes when the twins are first warm.
pub(crate) fn cv_latch() {
    let frame = CV_FRAME.fetch_add(1, Ordering::AcqRel);
    if CV_MISSING.load(Ordering::Acquire) + 8 <= frame {
        if CV_TWIN_FRAME.load(Ordering::Acquire) + 8 > frame
            && CV_TWIN_FRAME.load(Ordering::Acquire) > 0
            && !CV_WARM.swap(true, Ordering::AcqRel)
        {
            tracing::info!(frame, "mesh as compute: every drawn mesh pipeline has its twin; new ones are made when first drawn");
        }
    } else {
        CV_HELD.fetch_add(1, Ordering::Relaxed);
    }
}

/// What a draw of a mesh pipeline with a twin records ([`cv_for_draw`]).
pub(crate) enum CvDraw<'a> {
    /// The twin is made: its arguments and `K_MESH_CV` (the bridge draws it
    /// unless it holds the twins back in this frame).
    Twin(&'a MeshCv),
    /// The draw will use the native pipeline while the twin is unavailable.
    /// Passes that need consistent depth also emit a hold. The bridge
    /// applies it in submission order: a switch
    /// made at recording time landed in the middle of frames the title had
    /// started recording before the present (vbq87-cv2: dark mottled frames
    /// where one pass drew an object as the twin and the next as mesh, so the
    /// equal depth test failed).
    Hold,
}

/// What a draw of a pipeline with `twin` records ([`CvDraw`]). A pipeline
/// drawn without its twin goes to the urgent queue. Passes that need a
/// frame-wide hold can also make it synchronously.
pub(crate) fn cv_for_draw(twin: &Arc<CvTwin>, hold_frame: bool) -> CvDraw<'_> {
    let frame = CV_FRAME.load(Ordering::Acquire);
    match twin.made.get() {
        Some(Some(cv)) => {
            if twin.ready_frame.load(Ordering::Acquire) <= frame {
                CV_TWIN_FRAME.fetch_max(frame, Ordering::AcqRel);
                CvDraw::Twin(&**cv)
            } else {
                CV_MISSING.fetch_max(frame, Ordering::AcqRel);
                CvDraw::Hold
            }
        }
        Some(None) => {
            CV_MISSING.fetch_max(frame, Ordering::AcqRel);
            CvDraw::Hold
        }
        None => {
            let warm = hold_frame && CV_WARM.load(Ordering::Acquire);
            let fast_render =
                warm && CV_MISSING.load(Ordering::Acquire) + 8 <= frame && cv_sync_render_on() && cv_compute_cached(twin.ms_key);
            if (warm && cv_sync_budget(frame)) || fast_render {
                if let Some(Some(cv)) = cv_make_now(twin, frame) {
                    CV_TWIN_FRAME.fetch_max(frame, Ordering::AcqRel);
                    return CvDraw::Twin(&**cv);
                }
            }
            CV_MISSING.fetch_max(frame, Ordering::AcqRel);
            if !twin.urgent.swap(true, Ordering::AcqRel) {
                if !twin.queued.swap(true, Ordering::AcqRel) {
                    CV_PENDING.fetch_add(1, Ordering::AcqRel);
                }
                cv_urgent(twin.clone());
            }
            CV_SYNC[2].fetch_add(1, Ordering::Relaxed);
            CvDraw::Hold
        }
    }
}

/// Whether frame `frame` has budget left for twins made when first drawn
/// ([`cv_sync_ms`]).
fn cv_sync_budget(frame: u64) -> bool {
    let ms = cv_sync_ms();
    if ms == 0 {
        return false;
    }
    if CV_SYNC_AT.swap(frame, Ordering::AcqRel) != frame {
        CV_SYNC_SPENT.store(0, Ordering::Release);
    }
    CV_SYNC_SPENT.load(Ordering::Acquire) < ms * 1_000_000
}

/// Makes `twin` on this thread, or waits (at most 1 s) for the worker that
/// is making it ([`cv_sync_ms`]); what it holds then (`None`: not made yet).
fn cv_make_now(twin: &Arc<CvTwin>, frame: u64) -> Option<&Option<Box<MeshCv>>> {
    let start = std::time::Instant::now();
    let job = twin.job.lock().unwrap_or_else(|e| e.into_inner()).take();
    if let Some(job) = job {
        let made = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
            let m = crate::metal::metal()?;
            mesh_cv(m, &job.ms, job.fragment.as_deref(), job.frag_hash.as_deref(), &job.targets, job.keep_checks, job.depth_only)
        }))
        .unwrap_or(None);
        twin.ready_frame.store(frame, Ordering::Release);
        if twin.made.set(made).is_ok() && twin.queued.swap(false, Ordering::AcqRel) {
            CV_PENDING.fetch_sub(1, Ordering::AcqRel);
        }
    } else {
        while twin.made.get().is_none() && start.elapsed() < std::time::Duration::from_secs(1) {
            std::thread::sleep(std::time::Duration::from_millis(1));
        }
        if twin.made.get().is_some() {
            twin.ready_frame.fetch_min(frame, Ordering::AcqRel);
        }
    }
    let ns = start.elapsed().as_nanos() as u64;
    CV_SYNC[0].fetch_add(1, Ordering::Relaxed);
    CV_SYNC[1].fetch_add(ns, Ordering::Relaxed);
    if CV_SYNC_AT.load(Ordering::Acquire) == frame {
        CV_SYNC_SPENT.fetch_add(ns, Ordering::AcqRel);
    }
    if ns > 50_000_000 {
        tracing::info!(ms = ns / 1_000_000, "mesh as compute: a twin made when first drawn took this long");
    }
    twin.made.get()
}

/// (twins made when first drawn, their total ms, draws that held the twins
/// back).
/// Microseconds spent making twins (any thread): the compute side ([`cv_compute`], translation included) and the
/// vertex + pixel side ([`cv_render`]); with [`CV_MADE`], where a twin's time goes (frame summary `mesh_twin_us`).
static CV_PHASE_US: [AtomicU64; 2] = [const { AtomicU64::new(0) }; 2];
pub(crate) fn cv_phase_us() -> [u64; 2] {
    [CV_PHASE_US[0].load(Ordering::Relaxed), CV_PHASE_US[1].load(Ordering::Relaxed)]
}

pub(crate) fn cv_sync_counts() -> [u64; 3] {
    [CV_SYNC[0].load(Ordering::Relaxed), CV_SYNC[1].load(Ordering::Relaxed) / 1_000_000, CV_SYNC[2].load(Ordering::Relaxed)]
}

/// (twin jobs pending, frames held back so far).
pub(crate) fn cv_gate_counts() -> [u64; 2] {
    [CV_PENDING.load(Ordering::Relaxed), CV_HELD.load(Ordering::Relaxed)]
}

/// Deduplicated `cv_vertex_shader` DXIL containers keyed by `CvShape`.
fn cv_vertex_container(shape: &victory_shader::emit::CvShape, mesh_hash: &str) -> Option<Arc<Vec<u8>>> {
    static CACHE: Mutex<Option<HashMap<victory_shader::emit::CvShape, Option<Arc<Vec<u8>>>>>> = Mutex::new(None);
    if let Some(hit) = CACHE.lock().unwrap_or_else(|e| e.into_inner()).as_ref().and_then(|m| m.get(shape)) {
        return hit.clone();
    }
    let made = (|| {
        let vs = match victory_shader::emit::cv_vertex_shader(shape) {
            Ok(vs) => vs,
            Err(e) => {
                tracing::info!(mesh = %mesh_hash, error = %e, "mesh as compute: no vertex program");
                return None;
            }
        };
        let vl = layout(&[(&vs, Visibility::Vertex)], false, true);
        let vc = with_root_signature(&vs.dxil, &vl.root.for_stage(Visibility::Vertex).serialize()).ok()?;
        Some(Arc::new(vc))
    })();
    CACHE.lock().unwrap_or_else(|e| e.into_inner()).get_or_insert_with(HashMap::new).insert(shape.clone(), made.clone());
    made
}

/// Background job to compile a `MeshCv` twin off the main pipeline workers.
struct CvJob {
    ms: Arc<Shader>,
    fragment: Option<Vec<u8>>,
    frag_hash: Option<String>,
    targets: RenderTargets,
    keep_checks: bool,
    depth_only: bool,
}

/// The twin workers' queues: [0] twins of pipelines a frame drew without
/// one (first), [1] the rest in the order made.
static CV_Q: OnceLock<(Mutex<[VecDeque<Arc<CvTwin>>; 2]>, Condvar)> = OnceLock::new();

/// The queues, with the workers (`victory-mesh-cv-*`) started on first use.
fn cv_queues() -> &'static (Mutex<[VecDeque<Arc<CvTwin>>; 2]>, Condvar) {
    CV_Q.get_or_init(|| {
        // Three workers at the lowest priority: a burst of new title
        // pipelines (2,000 mesh pipelines in ~20 s, vbq85-cv1) otherwise
        // takes the CPU from the title's threads (fps 4-9 while it lasts).
        let workers = std::thread::available_parallelism().map_or(2, |n| (n.get() / 3).clamp(2, 3));
        for i in 0..workers {
            let _ = std::thread::Builder::new().name(format!("victory-mesh-cv-{i}")).spawn(cv_worker);
        }
        (Mutex::new([VecDeque::new(), VecDeque::new()]), Condvar::new())
    })
}

/// A twin worker: makes twins, urgent ones first.
fn cv_worker() {
    // SAFETY: a plain call on our own thread.
    unsafe {
        use windows::Win32::System::Threading::*;
        let _ = SetThreadPriority(GetCurrentThread(), THREAD_PRIORITY_LOWEST);
    }
    let (lock, cv) = cv_queues();
    loop {
        let twin = {
            let mut q = lock.lock().unwrap_or_else(|e| e.into_inner());
            loop {
                if let Some(t) = q[0].pop_front().or_else(|| q[1].pop_front()) {
                    break t;
                }
                q = cv.wait(q).unwrap_or_else(|e| e.into_inner());
            }
        };
        // Queued twice (urgent and in order): the first one makes it.
        let Some(job) = twin.job.lock().unwrap_or_else(|e| e.into_inner()).take() else { continue };
        let made = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
            let m = crate::metal::metal()?;
            mesh_cv(m, &job.ms, job.fragment.as_deref(), job.frag_hash.as_deref(), &job.targets, job.keep_checks, job.depth_only)
        }))
        .unwrap_or(None);
        // Never activate a background-compiled twin mid-frame (defer by 2 frames
        // so both depth pre-pass and G-buffer of any in-flight frame agree).
        let ready = CV_FRAME.load(Ordering::Acquire).saturating_add(2);
        twin.ready_frame.store(ready, Ordering::Release);
        let _ = twin.made.set(made);
        if twin.queued.swap(false, Ordering::AcqRel) {
            CV_PENDING.fetch_sub(1, Ordering::AcqRel);
        }
    }
}

/// Queues `job`'s twin in the order made (or holds it lazily until first drawn
/// when `VICTORY_METAL_MESH_CV_LAZY=1`); the pipeline keeps the returned handle
/// ([`MetalPipeline::cv`]).
fn enqueue_mesh_cv(job: CvJob) -> Arc<CvTwin> {
    let ms_key = cv_compute_key(&job.ms, job.keep_checks, job.depth_only);
    let lazy = cv_lazy_on();
    let twin = Arc::new(CvTwin {
        made: OnceLock::new(),
        job: Mutex::new(Some(job)),
        urgent: AtomicBool::new(false),
        queued: AtomicBool::new(!lazy),
        ready_frame: AtomicU64::new(u64::MAX),
        ms_key,
    });
    if !lazy {
        CV_PENDING.fetch_add(1, Ordering::AcqRel);
        let (lock, cv) = cv_queues();
        lock.lock().unwrap_or_else(|e| e.into_inner())[1].push_back(twin.clone());
        cv.notify_one();
    }
    twin
}

/// Puts `twin` at the front ([`cv_for_draw`]).
fn cv_urgent(twin: Arc<CvTwin>) {
    let (lock, cv) = cv_queues();
    lock.lock().unwrap_or_else(|e| e.into_inner())[0].push_back(twin);
    cv.notify_one();
}

/// The twin of the mesh pipeline of `ms` and pixel container `fragment`
/// drawing to `targets` ([`MeshCv`]); `None` where the program does not
/// translate so or a pipeline is refused (said once per shader).
fn mesh_cv(
    m: &crate::metal::Metal,
    ms: &Arc<Shader>,
    fragment: Option<&[u8]>,
    frag_hash: Option<&str>,
    targets: &RenderTargets,
    keep_checks: bool,
    depth_only: bool,
) -> Option<Box<MeshCv>> {
    let made = (|| {
        let t0 = std::time::Instant::now();
        let cc = cv_compute(m, ms, keep_checks, depth_only)?;
        let t1 = std::time::Instant::now();
        CV_PHASE_US[0].fetch_add((t1 - t0).as_micros() as u64, Ordering::Relaxed);
        let shape = &cc.cv.shape;
        let render = cv_render(m, shape, &ms.hash, fragment, frag_hash, targets)?;
        CV_PHASE_US[1].fetch_add(t1.elapsed().as_micros() as u64, Ordering::Relaxed);
        let (vgroup_bytes, igroup_bytes) = if shape.is_indexed() { (shape.vgroup_bytes(), shape.igroup_bytes()) } else { (0, 0) };
        Some(Box::new(MeshCv {
            compute: cc.pipe.clone(),
            render,
            out_at: cc.out_at,
            threads: shape.threads,
            block: shape.block_bytes(),
            group_vertices: shape.max_primitives * 3,
            vgroup_bytes,
            igroup_bytes,
        }))
    })();
    CV_MADE[usize::from(made.is_none())].fetch_add(1, Ordering::Relaxed);
    made
}

/// Whether pixel programs `a` and `b` take the same root arguments (a
/// linked pair's pixel program and the original, [`MeshCv`]).
fn binds_alike(a: &victory_shader::emit::HostShader, b: &victory_shader::emit::HostShader) -> bool {
    a.user_data == b.user_data
        && a.root_cbvs == b.root_cbvs
        && a.root_srvs == b.root_srvs
        && a.root_uavs == b.root_uavs
        && a.static_samplers == b.static_samplers
        && (a.memory, a.memory_writes, a.view_addresses, a.view_marks) == (b.memory, b.memory_writes, b.view_addresses, b.view_marks)
}

/// An input layout as the bridge takes it, its slots, and per-vertex
/// `(slot, byte_offset, dxgi_format)` descriptors for rectangle expansion;
/// `None` for one Metal's vertex fetch cannot read (a format, more than 16
/// elements or slots past 15).
fn vertex_inputs(inputs: &[D3D12_INPUT_ELEMENT_DESC]) -> Option<(Vec<VertexInput>, u32, Vec<(u32, u32, u32)>)> {
    if inputs.len() > 16 {
        return None;
    }
    let mut ends = [0u64; 16];
    let mut slots = 0u32;
    let mut out = Vec::new();
    let mut rect_elems = Vec::new();
    for e in inputs {
        let slot = e.InputSlot as usize;
        if slot >= 16 {
            return None;
        }
        let format = format::vertex(e.Format.0 as u32)?;
        let bytes = crate::resource::element(e.Format.0 as u32)?.0;
        // D3D12_APPEND_ALIGNED_ELEMENT: after the slot's last element.
        let offset = if e.AlignedByteOffset == u32::MAX { ends[slot] } else { u64::from(e.AlignedByteOffset) };
        ends[slot] = offset + bytes;
        // SAFETY: the element's name points into the state's own strings.
        let semantic = unsafe { e.SemanticName.to_string() }.ok()?;
        let name = format!("{}{}", semantic.to_ascii_lowercase(), e.SemanticIndex);
        let instanced = e.InputSlotClass == D3D12_INPUT_CLASSIFICATION_PER_INSTANCE_DATA;
        if !instanced {
            rect_elems.push((slot as u32, offset as u32, e.Format.0 as u32));
        }
        let mut input = VertexInput {
            format,
            offset,
            slot: slot as u64,
            instanced: u64::from(instanced),
            step_rate: u64::from(e.InstanceDataStepRate),
            ..Default::default()
        };
        let n = name.len().min(39);
        input.name[..n].copy_from_slice(&name.as_bytes()[..n]);
        out.push(input);
        slots |= 1 << slot;
    }
    Some((out, slots, rect_elems))
}

impl Drop for MetalPipeline {
    // Lists recorded or running may still use it (command buffers keep no
    // references): released frames on (`metal::memory::bury`).
    fn drop(&mut self) {
        for h in [self.handle, self.depth, self.merge.as_ref().and_then(|s| s.made.get().and_then(Option::as_ref)).map_or(0, |t| t.handle)] {
            if h != 0 {
                crate::metal::memory::bury(h);
            }
        }
    }
}

/// Pipelines made: compute, vertex, mesh, geometry.
static MADE: [AtomicU64; 4] = [const { AtomicU64::new(0) }; 4];

/// (compute, vertex, mesh, geometry) pipelines made so far.
pub(crate) fn made() -> [u64; 4] {
    MADE.each_ref().map(|r| r.load(Ordering::Relaxed))
}

fn refuse(_why: usize, text: &str, shaders: &[Arc<Shader>]) -> Option<MetalPipeline> {
    tracing::debug!(?shaders, "metal: pipeline refused: {text}");
    None
}

/// `D3D12_BLEND` as `MTLBlendFactor`.
fn blend_factor(b: D3D12_BLEND) -> u64 {
    match b.0 {
        1 => 0,
        2 => 1,
        3 => 2,
        4 => 3,
        5 => 4,
        6 => 5,
        7 => 8,
        8 => 9,
        9 => 6,
        10 => 7,
        11 => 10,
        14 => 11,
        15 => 12,
        16 => 15,
        17 => 16,
        18 => 17,
        19 => 18,
        20 => 13,
        21 => 14,
        _ => 1,
    }
}

/// `D3D12_BLEND_OP` as `MTLBlendOperation`.
fn blend_op(o: D3D12_BLEND_OP) -> u64 {
    (o.0 as u64).saturating_sub(1).min(4)
}

/// `D3D12_COMPARISON_FUNC` as `MTLCompareFunction` (0, none, as always).
pub(crate) fn compare(c: D3D12_COMPARISON_FUNC) -> u64 {
    match c.0 {
        1..=8 => c.0 as u64 - 1,
        _ => 7,
    }
}

/// `D3D12_STENCIL_OP` as `MTLStencilOperation`.
fn stencil_op(o: D3D12_STENCIL_OP) -> u64 {
    (o.0 as u64).saturating_sub(1).min(7)
}

/// The D3D12 write mask (red 1, green 2, blue 4, alpha 8) as Metal's
/// (red 8, green 4, blue 2, alpha 1).
fn write_mask(m: u8) -> u64 {
    u64::from(m & 1) << 3 | u64::from(m & 2) << 1 | u64::from(m & 4) >> 1 | u64::from(m & 8) >> 3
}

/// The targets, blending, depth state and raster state of `g`.
fn graphics(g: &GraphicsState) -> Result<(RenderTargets, DepthArgs, bool, Raster), &'static str> {
    let mut t = RenderTargets { samples: u64::from(g.samples.Count.max(1)), ..Default::default() };
    let blend = host_blend(&g.blend, &g.targets);
    let independent = blend.IndependentBlendEnable.as_bool();
    for i in 0..(g.targets.NumRenderTargets as usize).min(8) {
        let format = format::pixel(g.targets.RTFormats[i].0 as u32);
        if format == mtl::INVALID && g.targets.RTFormats[i].0 != 0 {
            return Err("a target format Metal has not");
        }
        t.colors[i] = format;
        let b = &blend.RenderTarget[if independent { i } else { 0 }];
        t.blend[i] = blend_word(
            b.BlendEnable.as_bool(),
            [blend_factor(b.SrcBlend), blend_factor(b.DestBlend), blend_op(b.BlendOp)],
            [blend_factor(b.SrcBlendAlpha), blend_factor(b.DestBlendAlpha), blend_op(b.BlendOpAlpha)],
            write_mask(b.RenderTargetWriteMask),
        );
    }
    t.alpha_to_coverage = blend.AlphaToCoverageEnable.as_bool();
    let depth_format = format::pixel(g.depth_format.0 as u32);
    if format::has_depth(depth_format) {
        t.depth = depth_format;
    }
    let stencil_target = format::has_stencil(depth_format);
    if stencil_target {
        t.stencil = depth_format;
    }
    t.topology = match g.topology.0 {
        0..=3 => g.topology.0 as u64,
        QUADS | RECTANGLES => 3,
        _ => return Err("a topology Metal has not"),
    };
    let d = &g.depth;
    let depth_on = d.DepthEnable.as_bool() && t.depth != 0;
    let stencil_on = d.StencilEnable.as_bool() && stencil_target;
    let face = |f: &D3D12_DEPTH_STENCILOP_DESC| {
        [stencil_op(f.StencilFailOp), stencil_op(f.StencilDepthFailOp), stencil_op(f.StencilPassOp), compare(f.StencilFunc)]
    };
    let depth = DepthArgs {
        compare: if depth_on { compare(d.DepthFunc) } else { 7 },
        write: u64::from(depth_on && d.DepthWriteMask == D3D12_DEPTH_WRITE_MASK_ALL),
        stencil: u64::from(stencil_on),
        front: face(&d.FrontFace),
        back: face(&d.BackFace),
        read_mask: u64::from(d.StencilReadMask),
        write_mask: u64::from(d.StencilWriteMask),
        ..Default::default()
    };
    let r = &g.rasterizer;
    let raster = Raster {
        cull: match r.CullMode.0 {
            2 => 1,
            3 => 2,
            _ => 0,
        },
        winding: u64::from(r.FrontCounterClockwise.as_bool()),
        fill: u64::from(r.FillMode == D3D12_FILL_MODE_WIREFRAME),
        bias: [r.DepthBias as f32, r.SlopeScaledDepthBias, r.DepthBiasClamp],
        clip: u64::from(!r.DepthClipEnable.as_bool()),
    };
    Ok((t, depth, depth_on || stencil_on, raster))
}

/// `VICTORY_METAL_DUMP_COMPUTE=<folder>[:<hash>,<hash>...]`: the translated container of each compute program
/// a pipeline is made of (all, or those named by the 16 hex digits the log gives), with its root signature,
/// written as `<folder>/<hash>.compute.dxil`, and what the host binds for it as `<hash>.compute.txt`. For
/// reading a translation: `DXC_LIB=<D3DMetal's libdxcompiler.dylib> target/dxc-d3dmetal -dumpbin <file>`
/// disassembles it.
fn dump_compute(hash: &str, container: &[u8], host: &victory_shader::emit::HostShader) {
    static WHAT: std::sync::OnceLock<Option<(std::path::PathBuf, Vec<String>)>> = std::sync::OnceLock::new();
    let Some((dir, hashes)) = WHAT.get_or_init(|| {
        let spec = std::env::var("VICTORY_METAL_DUMP_COMPUTE").ok()?;
        // A drive letter's colon is part of the folder.
        let (dir, hashes) = match spec.rfind(':') {
            Some(at) if at > 1 => (&spec[..at], spec[at + 1..].split(',').map(str::to_owned).collect()),
            _ => (spec.as_str(), Vec::new()),
        };
        std::fs::create_dir_all(dir).ok()?;
        Some((std::path::PathBuf::from(dir), hashes))
    }) else {
        return;
    };
    if !hashes.is_empty() && !hashes.iter().any(|h| h == hash) {
        return;
    }
    let _ = std::fs::write(dir.join(format!("{hash}.compute.dxil")), container);
    let text = format!(
        "user_data: {:?}\nsamplers: {:?}\nroot_cbvs: {:?}\nroot_srvs: {:?}\nroot_uavs: {:?}\nmemory: {} memory_writes: {}\n",
        host.user_data, host.samplers, host.root_cbvs, host.root_srvs, host.root_uavs, host.memory, host.memory_writes
    );
    let _ = std::fs::write(dir.join(format!("{hash}.compute.txt")), text);
}

impl MetalPipeline {
    /// A Metal pipeline for one compute shader, or vertex (or mesh) and
    /// pixel shaders with the graphics state `g`; `None` (said once per
    /// reason, counted in [`refused`]) when it cannot be made.
    pub(crate) fn new(shaders: &[Arc<Shader>], g: Option<&GraphicsState>) -> Option<MetalPipeline> {
        let m = crate::metal::metal()?;
        let find = |stage| shaders.iter().find(|s| s.stage == stage);
        let compute = match shaders {
            [cs] if cs.stage == "compute" => Some(cs),
            _ => None,
        };
        if compute.is_none() && shaders.iter().any(|s| !matches!(s.stage, "vertex" | "pixel" | "mesh")) {
            return refuse(2, "only vertex, mesh, pixel and compute stages are translated", shaders);
        }
        let mesh = find("mesh");
        let mut stages: Vec<(Arc<Shader>, Visibility)> = if let Some(cs) = compute {
            vec![(cs.clone(), Visibility::All)]
        } else {
            let first = match (mesh, find("vertex")) {
                (Some(ms), _) => (ms.clone(), Visibility::Mesh),
                (None, Some(vs)) => (vs.clone(), Visibility::Vertex),
                (None, None) => return refuse(2, "no vertex or mesh shader", shaders),
            };
            let mut v = vec![first];
            v.extend(find("pixel").map(|ps| (ps.clone(), Visibility::Pixel)));
            v
        };
        if stages.iter().any(|(s, _)| s.translated().is_none()) {
            return refuse(3, "a stage not translated", shaders);
        }
        // Mesh outputs over Metal's 32 KiB: translated again together with
        // the pixel shader, as the D3D12 path does.
        if let Some(ms) = mesh.filter(|_| super::link_mesh_outputs())
            && let Some(bytes) = victory_shader::emit::mesh_outputs(&ms.translated()?.host.dxil).map(|o| o.bytes())
            && bytes > super::link_mesh_over()
            && let Some((ms, ps)) = super::translate_linked(ms, find("pixel").map(Arc::as_ref))
        {
            stages = vec![(ms, Visibility::Mesh)];
            stages.extend(ps.map(|ps| (ps, Visibility::Pixel)));
        }
        // `VICTORY_SHADER_REPLACE`: a named program's stage takes its replacement's
        // code, and the interface it binds through, in the translation's place: the layout, the
        // container below and the list's binds are all made from the stage as it is here.
        for (s, _) in &mut stages {
            if let Some(with) = super::replaced(s) {
                *s = with;
            }
        }
        // Native 6-vertex-per-rect triangle vertex shader (`VICTORY_METAL_RECT_VS=1`):
        // swap the vertex stage before building the root signature layout so the
        // pipeline builds as a plain native Vertex+Fragment pipeline with no GS.
        let mut rect_vs = false;
        if compute.is_none()
            && super::rect_vs_on()
            && stages[0].1 == Visibility::Vertex
            && g.is_some_and(|g| g.inputs.is_empty() && g.topology.0 == RECTANGLES)
            && !stages
                .get(1)
                .and_then(|(ps, _)| ps.translated())
                .is_some_and(|t| victory_shader::emit::needs_vertex_deltas(&t.host.dxil))
            && let Some(rvs) = super::translate_rect_vs(&stages[0].0)
        {
            stages[0].0 = rvs;
            rect_vs = true;
        }
        let host: Vec<(&victory_shader::emit::HostShader, Visibility)> =
            stages.iter().map(|(s, v)| Some((&s.translated()?.host, *v))).collect::<Option<_>>()?;
        let layout = layout(&host, compute.is_some(), true);
        let stage_samplers = |v: Visibility| {
            let s = layout.root.for_stage(v).samplers;
            if s.is_empty() { 0 } else { crate::descriptor::metal::static_sampler_table(&s).unwrap_or(0) }
        };
        let container = |shader: &victory_shader::emit::HostShader, v: Visibility| {
            with_root_signature(&shader.dxil, &layout.root.for_stage(v).serialize())
        };
        if compute.is_some() {
            let c = match container(host[0].0, Visibility::All) {
                Ok(c) => c,
                Err(e) => {
                    tracing::warn!(error = %e, ?shaders, "metal: a translated container would not take its root signature");
                    return refuse(2, "container", shaders);
                }
            };
            let compute_samplers = vec![stage_samplers(Visibility::All)];
            dump_compute(&shaders[0].hash, &c, host[0].0);
            let keep_checks = crate::mac_switches::nobounds_keeps(shaders.iter().map(|s| s.hash.as_str()));
            return match m.title_compute_pipeline(&c, keep_checks) {
                Ok(p) => {
                    // With the bridge's GPU times: which program a pipeline it names is.
                    if names_handles() {
                        tracing::info!(handle = format_args!("{:#x}", p.handle), ?shaders, threads = ?p.threads, "metal: compute pipeline made");
                    }
                    Some(count_made(0, shaders, MetalPipeline {
                    compute: true,
                    mesh: false,
                    handle: p.handle,
                    threads: p.threads,
                    depth: 0,
                    raster: Raster::default(),
                    layout,
                    stages,
                    geometry: None,
                    vertex_slots: 0,
                    rect_inputs: Vec::new(),
                    rect_vs: false,
                    static_samplers: compute_samplers,
                    cv: None,
                    merge: None,
                }))
                }
                Err(e) => {
                    tracing::warn!(error = %e, ?shaders, "metal: compute pipeline refused");
                    refuse(2, "compute pipeline", shaders)
                }
            };
        }
        let Some(g) = g else {
            return refuse(2, "a graphics pipeline without its state", shaders);
        };
        let Some((inputs, vertex_slots, rect_elems)) = vertex_inputs(&g.inputs) else {
            return refuse(0, "an input layout Metal's vertex fetch cannot read", shaders);
        };
        let rect_inputs = if !inputs.is_empty() && g.topology.0 == RECTANGLES { rect_elems } else { Vec::new() };
        // Rectangle lists without input layouts: the geometry shader that adds
        // each rectangle's fourth corner, as on the D3D12 path (which refuses
        // those whose pixel shader reads non-provoking vertex values too).
        // Rectangle lists with input layouts run as plain vertex pipelines and
        // expand rectangles into triangles at submission (`primitive::expand_rects`).
        let geometry = if !rect_vs && inputs.is_empty() && g.topology.0 == RECTANGLES {
            if stages[0].1 != Visibility::Vertex {
                return refuse(1, "a rectangle list without a vertex shader", shaders);
            }
            if host.get(1).is_some_and(|(ps, _)| victory_shader::emit::needs_vertex_deltas(&ps.dxil)) {
                return refuse(1, "non-provoking vertex values in a rectangle list", shaders);
            }
            match victory_shader::emit::rectangle_gs(&host[0].0.dxil) {
                Ok(gs) => Some(gs),
                Err(e) => {
                    tracing::warn!(error = %e, ?shaders, "metal: no rectangle geometry shader");
                    return refuse(1, "no rectangle geometry shader", shaders);
                }
            }
        } else {
            None
        };
        let (targets, depth_args, depth_used, raster) = match graphics(g) {
            Ok(t) => t,
            Err(why) => return refuse(2, why, shaders),
        };
        let containers: Option<Vec<Vec<u8>>> = host.iter().map(|&(s, v)| container(s, v).ok()).collect();
        let Some(containers) = containers else {
            return refuse(2, "container", shaders);
        };
        let is_mesh = stages[0].1 == Visibility::Mesh;
        let fragment = (containers.len() > 1).then(|| containers[1].as_slice());
        let first = match &geometry {
            Some(gs) => Program::Geometry { vertex: &containers[0], geometry: gs },
            None if is_mesh => Program::Mesh(&containers[0]),
            None => Program::Vertex(&containers[0]),
        };
        let keep_bits = crate::mac_switches::nobounds_gfx_keep_bits(
            Some(stages[0].0.hash.as_str()),
            None,
            stages.get(1).map(|(s, _)| s.hash.as_str()),
        );
        let pipeline = match m.render_pipeline(first, fragment, &targets, &inputs, keep_bits) {
            Ok(p) => p,
            Err(e) => {
                tracing::warn!(error = %e, ?shaders, "metal: render pipeline refused");
                return refuse(2, "render pipeline", shaders);
            }
        };
        // With the bridge's GPU times or frame pipelines: which programs a render pipeline it names holds.
        if names_handles() {
            tracing::info!(handle = format_args!("{:#x}", pipeline.handle), ?shaders, "metal: render pipeline made");
        }
        let depth = if depth_used { m.depth_state(depth_args).unwrap_or(0) } else { 0 };
        let static_samplers = stages.iter().map(|&(_, v)| stage_samplers(v)).collect();
        // The twin, for triangles (mesh pipelines often leave the type
        // undefined; the translation refuses programs that draw lines). A
        // pair translated again together (outputs over Metal's mesh budget)
        // takes the original programs: a vertex program has no such budget,
        // and the original pixel program binds as the linked one does, or
        // there is no twin.
        let make_cv = super::mesh_cv_pipeline(targets.colors.iter().any(|&format| format != 0));
        let cv = match mesh {
            Some(ms)
                if is_mesh
                    && make_cv
                    && matches!(g.topology, D3D12_PRIMITIVE_TOPOLOGY_TYPE_TRIANGLE | D3D12_PRIMITIVE_TOPOLOGY_TYPE_UNDEFINED) =>
            {
                let keep_checks = crate::mac_switches::nobounds_keeps(std::iter::once(ms.hash.as_str()));
                let frag_owned: Option<Option<Vec<u8>>> = if Arc::ptr_eq(&stages[0].0, ms) {
                    Some(fragment.map(|f| f.to_vec()))
                } else {
                    match (find("pixel"), host.get(1)) {
                        (None, _) => Some(None),
                        (Some(ps), Some(&(linked, _))) => ps
                            .translated()
                            .filter(|t| binds_alike(&t.host, linked))
                            .and_then(|t| container(&t.host, Visibility::Pixel).ok())
                            .map(Some),
                        (Some(_), None) => None,
                    }
                };
                match frag_owned {
                    Some(fragment_bytes) => {
                        let frag_hash = find("pixel").map(|ps| ps.hash.clone());
                        let depth_only = cv_depth_only_on() && fragment_bytes.is_none();
                        Some(enqueue_mesh_cv(CvJob { ms: ms.clone(), fragment: fragment_bytes, frag_hash, targets, keep_checks, depth_only }))
                    }
                    None => {
                        // No twin, but drawn it must hold the others back
                        // ([`cv_for_draw`]): a refused twin.
                        CV_MADE[1].fetch_add(1, Ordering::Relaxed);
                        let made = OnceLock::new();
                        let _ = made.set(None);
                        Some(Arc::new(CvTwin {
                            made,
                            job: Mutex::new(None),
                            urgent: AtomicBool::new(true),
                            queued: AtomicBool::new(false),
                            ready_frame: AtomicU64::new(0),
                            ms_key: ([0; 32], false),
                        }))
                    }
                }
            }
            Some(_) if is_mesh && make_cv => {
                // Non-triangle mesh pipeline: return a refused twin so if it draws, it holds
                // the frame cleanly instead of mixing native mesh with live twins.
                CV_MADE[1].fetch_add(1, Ordering::Relaxed);
                let made = OnceLock::new();
                let _ = made.set(None);
                Some(Arc::new(CvTwin {
                    made,
                    job: Mutex::new(None),
                    urgent: AtomicBool::new(true),
                    queued: AtomicBool::new(false),
                    ready_frame: AtomicU64::new(0),
                    ms_key: ([0; 32], false),
                }))
            }
            _ => None,
        };
        let merge = match mesh {
            Some(ms) if is_mesh && geometry.is_none() && super::mesh_merge_on() => Some(enqueue_merge(MergeJob {
                ms: ms.clone(),
                ps: find("pixel").cloned(),
                stages: stages.to_vec(),
                layout: layout.clone(),
                targets,
                keep_bits,
                threads: pipeline.threads,
            })),
            _ => None,
        };
        Some(count_made(if geometry.is_some() { 3 } else if is_mesh { 2 } else { 1 }, shaders, MetalPipeline {
            compute: false,
            mesh: is_mesh,
            handle: pipeline.handle,
            threads: pipeline.threads,
            depth,
            raster,
            layout,
            stages,
            geometry: geometry.map(|_| pipeline.threads),
            vertex_slots,
            rect_inputs,
            rect_vs,
            static_samplers,
            cv,
            merge,
        }))
    }
}

/// Whether pipelines are logged with the handle the bridge names them by: with
/// `VICTORY_METAL_GPU_TIMES` (its per-pipeline times) or `VICTORY_METAL_FRAME_LEVELS=2`
/// (its per-frame pipeline counts).
fn names_handles() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| {
        std::env::var_os("VICTORY_METAL_GPU_TIMES").is_some()
            || std::env::var("VICTORY_METAL_FRAME_LEVELS").as_deref() == Ok("2")
    })
}

/// Counts a pipeline made of kind `kind` (compute, vertex, mesh, geometry).
fn count_made(kind: usize, shaders: &[Arc<Shader>], p: MetalPipeline) -> MetalPipeline {
    MADE[kind].fetch_add(1, Ordering::Relaxed);
    // mac: `VICTORY_METAL_PIPE_NAMES=1` names each pipeline's bridge handle by its shaders, so the bridge's
    // per-encoder GPU times (`VICTORY_METAL_GPU_TIMES`) and fault reports (`VICTORY_METAL_ENCODER_STATUS`),
    // which give handles, can be read as shaders.
    static NAMES: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    if *NAMES.get_or_init(|| std::env::var("VICTORY_METAL_PIPE_NAMES").is_ok_and(|v| !matches!(v.trim(), "" | "0" | "off")))
    {
        let names: Vec<String> = shaders.iter().map(|s| format!("{} {}", s.stage, s.hash)).collect();
        tracing::info!(handle = format_args!("{:#x}", p.handle), kind, shaders = ?names, "metal pipeline named");
    }
    p
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn d3d12_render_state_values_become_metals() {
        // ZERO, ONE, SRC_ALPHA, INV_SRC_ALPHA, DEST_COLOR, BLEND_FACTOR.
        let got: Vec<u64> = [1, 2, 5, 6, 9, 14].iter().map(|&b| blend_factor(D3D12_BLEND(b))).collect();
        assert_eq!(got, [0, 1, 4, 5, 6, 11]);
        assert_eq!(blend_op(D3D12_BLEND_OP_REV_SUBTRACT), 2);
        assert_eq!(compare(D3D12_COMPARISON_FUNC_LESS_EQUAL), 3);
        assert_eq!(compare(D3D12_COMPARISON_FUNC(0)), 7);
        assert_eq!(stencil_op(D3D12_STENCIL_OP_REPLACE), 2);
        assert_eq!(write_mask(0xf), 0xf);
        assert_eq!(write_mask(1), 8, "red");
        assert_eq!(write_mask(8), 1, "alpha");
    }

    #[test]
    fn graphics_state_becomes_targets_depth_and_raster() {
        let mut g = GraphicsState::default();
        g.targets.NumRenderTargets = 2;
        g.targets.RTFormats[0] = windows::Win32::Graphics::Dxgi::Common::DXGI_FORMAT(28);
        g.targets.RTFormats[1] = windows::Win32::Graphics::Dxgi::Common::DXGI_FORMAT(10);
        g.depth_format = windows::Win32::Graphics::Dxgi::Common::DXGI_FORMAT(20);
        g.topology = D3D12_PRIMITIVE_TOPOLOGY_TYPE_TRIANGLE;
        g.rasterizer.CullMode = D3D12_CULL_MODE_NONE;
        g.rasterizer.FrontCounterClockwise = true.into();
        let (t, d, used, r) = graphics(&g).unwrap();
        assert_eq!(t.colors[..3], [mtl::RGBA8_UNORM, mtl::RGBA16_FLOAT, 0]);
        assert_eq!((t.depth, t.stencil), (mtl::DEPTH32_FLOAT_STENCIL8, mtl::DEPTH32_FLOAT_STENCIL8));
        assert_eq!(t.topology, 3);
        assert!(used);
        assert_eq!((d.compare, d.write, d.stencil), (1, 1, 0), "less, written, no stencil");
        assert_eq!((r.cull, r.winding, r.clip), (0, 1, 0));
        // D3D12's default blend: one, zero, add, every channel.
        assert_eq!(t.blend[0], blend_word(false, [1, 0, 0], [1, 0, 0], 15));
    }
}
