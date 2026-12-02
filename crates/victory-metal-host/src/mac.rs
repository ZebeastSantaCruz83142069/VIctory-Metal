//! Finding the ring, and serving it with Metal.

use block2::RcBlock;
use dispatch2::DispatchData;
use objc2::rc::Retained;
use objc2::runtime::ProtocolObject;
use objc2_foundation::NSString;
use objc2_metal::{
    MTLBarrierScope, MTLBlitCommandEncoder, MTLBuffer, MTLCommandBuffer, MTLCommandBufferStatus,
    MTLCommandEncoder, MTLCommandQueue, MTLComputeCommandEncoder, MTLComputePipelineState,
    MTLCreateSystemDefaultDevice, MTLDevice, MTLDispatchType, MTLEvent, MTLLibrary, MTLResource,
    MTLIndexType, MTLOrigin, MTLPrimitiveType, MTLRenderCommandEncoder, MTLRenderStages, MTLResourceOptions, MTLResourceUsage,
    MTLSharedEvent, MTLSize, MTLTexture,
};
use std::collections::{HashMap, HashSet};
use std::ptr::NonNull;
use std::sync::atomic::Ordering;
use std::sync::mpsc;
use std::time::{Duration, Instant};
use victory_metal_proto::{
    BOX_ENV, Cmd, Header, MAGIC, RING_OFFSET, Shared, VERSION, decode, root_params,
};

type Buffer = Retained<ProtocolObject<dyn MTLBuffer>>;
type Library = Retained<ProtocolObject<dyn MTLLibrary>>;
type Pipeline = Retained<ProtocolObject<dyn MTLComputePipelineState>>;
type CommandBuffer = Retained<ProtocolObject<dyn MTLCommandBuffer>>;
type Encoder = Retained<ProtocolObject<dyn MTLComputeCommandEncoder>>;

pub extern "C" fn start() {
    // The queue hooks (`spy`): with the bridge (it orders against D3DMetal
    // through them) or for the counts alone.
    let hooks = std::env::var_os(BOX_ENV).is_some()
        || std::env::var("VICTORY_METAL_SPY").is_ok_and(|v| v == "1");
    if hooks
        && !std::env::args()
            .next()
            .is_some_and(|a| a.contains("wineserver"))
    {
        // Early, before D3DMetal makes its queues: a command buffer of our
        // own shows the class to watch.
        let _ = std::thread::Builder::new()
            .name("victory-metal-spy-init".into())
            .spawn(|| {
                objc2::rc::autoreleasepool(|_| {
                    let Some(device) = MTLCreateSystemDefaultDevice() else {
                        return;
                    };
                    let Some(queue) = device.newCommandQueue() else {
                        return;
                    };
                    if let Some(cb) = queue.commandBuffer() {
                        crate::spy::install(
                            objc2::rc::Retained::as_ptr(&cb) as *mut std::ffi::c_void
                        );
                    }
                    // The texture probe (hybrid native draws, M3): samples of
                    // the classes D3DMetal makes its textures with. Also for
                    // texture identity (`VICTORY_METAL_TEXTURES=1`).
                    if std::env::var("VICTORY_METAL_SPY").is_ok_and(|v| v == "1")
                        || crate::identity::enabled()
                    {
                        let heap_desc = objc2_metal::MTLHeapDescriptor::new();
                        heap_desc.setSize(1 << 20);
                        heap_desc.setStorageMode(objc2_metal::MTLStorageMode::Private);
                        let heap = device.newHeapWithDescriptor(&heap_desc);
                        let buffer = device.newBufferWithLength_options(
                            4096,
                            MTLResourceOptions::StorageModeShared,
                        );
                        if let (Some(heap), Some(buffer)) = (heap, buffer) {
                            crate::spy::install_textures(
                                objc2::rc::Retained::as_ptr(&device) as *mut std::ffi::c_void,
                                objc2::rc::Retained::as_ptr(&heap) as *mut std::ffi::c_void,
                                objc2::rc::Retained::as_ptr(&buffer) as *mut std::ffi::c_void,
                            );
                        }
                    }
                    if let Some(q4) = device.newMTL4CommandQueue() {
                        crate::spy::install_queues(
                            objc2::rc::Retained::as_ptr(&q4) as *mut std::ffi::c_void,
                            objc2::rc::Retained::as_ptr(&queue) as *mut std::ffi::c_void,
                        );
                    }
                });
            });
    }
    let Some(path) = std::env::var_os(BOX_ENV) else {
        return;
    };
    // Wine's server and helper tools inherit the variable too; they never
    // write a matching box, but the server need not even look.
    if std::env::args()
        .next()
        .is_some_and(|a| a.contains("wineserver"))
    {
        return;
    }
    let _ = std::thread::Builder::new()
        .name("victory-metal".into())
        .spawn(move || watch(path.into()));
}

/// Waits (up to an hour) for the box file, then serves the ring it names.
fn watch(path: std::path::PathBuf) {
    let start = Instant::now();
    while start.elapsed() < Duration::from_secs(3600) {
        if let Some(base) = std::fs::read_to_string(&path).ok().and_then(|t| claim(&t)) {
            let _ = std::fs::rename(&path, path.with_extension("claimed"));
            // SAFETY: `claim` checked that `base` is readable and starts with
            // our header; the PE side keeps the memory for the process's life.
            serve(unsafe { Shared::new(base) });
            return;
        }
        std::thread::sleep(Duration::from_millis(20));
    }
}

unsafe extern "C" {
    static mach_task_self_: u32;
    fn mach_vm_read_overwrite(task: u32, address: u64, size: u64, data: u64, out: *mut u64) -> i32;
}

/// The header's address, when the box names one in this process.
fn claim(text: &str) -> Option<*mut u8> {
    let mut words = text.split_whitespace();
    let addr = u64::from_str_radix(words.next()?, 16).ok()?;
    if u64::from_str_radix(words.next()?, 16).ok()? != MAGIC || addr % 4096 != 0 {
        return None;
    }
    // Every Wine process sees the same file; only the writer has this header
    // at this address. Read it through the kernel, so another process's
    // unmapped address fails instead of faulting.
    let mut head = [0u64; 2];
    let mut got = 0u64;
    // SAFETY: reads into `head`, which is 16 bytes.
    let kr = unsafe {
        mach_vm_read_overwrite(
            mach_task_self_,
            addr,
            16,
            head.as_mut_ptr() as u64,
            &mut got,
        )
    };
    (kr == 0 && got == 16 && head[0] == MAGIC && head[1] as u32 == VERSION)
        .then_some(addr as *mut u8)
}

/// Executes commands until the process ends.
fn serve(shared: Shared) {
    let Some(device) = MTLCreateSystemDefaultDevice() else {
        shared.fail("no Metal device");
        return;
    };
    let Some(queue) = device.newCommandQueue() else {
        shared.fail("no command queue");
        return;
    };
    shared.set_device(&device.name().to_string());
    crate::identity::serve(&shared);
    // The textures shaders reach through heap entries stay resident through
    // a set on the queue (`VICTORY_METAL_TEXTURE_RESIDENCY=1`).
    crate::residency::attach(&device, &queue, crate::identity::resident_textures);
    let mut s = Server {
        device,
        queue,
        base: shared.base() as usize,
        buffers: HashMap::new(),
        libraries: HashMap::new(),
        pipelines: HashMap::new(),
        functions: HashMap::new(),
        render_pipelines: HashMap::new(),
        mesh_threads: HashMap::new(),
        bound_render: 0,
        unknown_formats: HashSet::new(),
        parked: Vec::new(),
        open: None,
        event: match device_event(&shared) {
            Some(e) => e,
            None => return,
        },
        barrier: match std::env::var("VICTORY_METAL_BARRIER").as_deref() {
            Ok("encoder") => BarrierKind::Encoder,
            Ok("concurrent") => BarrierKind::Concurrent,
            _ => BarrierKind::Scope,
        },
        resident: Vec::new(),
        untracked: std::env::var("VICTORY_METAL_UNTRACKED").is_ok_and(|v| v == "1"),
        jobs: None,
        done: None,
        pending: HashSet::new(),
        byte_copy: None,
        samplers: crate::sampler::Samplers::default(),
        depth: crate::depth::DepthStates::default(),
        clamp: None,
        clamp_run: None,
        compute_threads: HashMap::new(),
        textures: HashMap::new(),
        render: None,
        budget: None,
    };
    shared.header().alive.store(1, Ordering::Release);
    // The byte-copy kernel now (about 0.2 s to compile), not at the first
    // unaligned title copy in the middle of play.
    s.byte_copy(&shared);
    let mut idle = 0u32;
    loop {
        s.collect(&shared, false);
        let Some(rec) = shared.peek() else {
            // Spin briefly (a submission often follows), then nap, longer
            // the longer the ring stays empty (up to 1 ms): spinning on, under
            // Rosetta, kept a core busy while the title loaded.
            idle += 1;
            crate::residency::flush_idle();
            if idle < 2_000 {
                std::hint::spin_loop();
            } else {
                let naps = (idle - 2_000).min(4);
                std::thread::sleep(Duration::from_micros(50 << naps).min(Duration::from_millis(1)));
            }
            continue;
        };
        idle = 0;
        match decode(rec) {
            Ok((cmd, size)) => {
                if let Some(cmd) = cmd {
                    objc2::rc::autoreleasepool(|_| s.run(&shared, cmd));
                }
                shared.consumed(size);
            }
            Err(e) => {
                shared.fail(&format!(
                    "bad record at {}: {e:?}",
                    shared.header().tail.load(Ordering::Relaxed)
                ));
                return;
            }
        }
    }
}

struct Server {
    device: Retained<ProtocolObject<dyn MTLDevice>>,
    queue: Retained<ProtocolObject<dyn MTLCommandQueue>>,
    base: usize,
    buffers: HashMap<u32, Buffer>,
    libraries: HashMap<u32, Library>,
    pipelines: HashMap<u32, Pipeline>,
    /// Graphics stages' functions, by their ids, for render pipelines.
    functions: HashMap<u32, crate::render::Stage>,
    render_pipelines: HashMap<u32, crate::render::RenderPipeline>,
    /// Converted mesh pipelines' mesh threadgroup sizes: what a mesh draw
    /// asking for none (`mesh` all 0) runs per group.
    mesh_threads: HashMap<u32, [u32; 3]>,
    /// The render pipeline the open pass's state last named.
    bound_render: u32,
    /// DXGI formats seen without a Metal match (each logged once).
    unknown_formats: HashSet<u32>,
    /// Render pipelines waiting for their stages' conversions.
    parked: Vec<(Box<victory_metal_proto::RenderDesc>, u64)>,
    /// The command buffer being recorded, with its compute encoder.
    open: Option<(CommandBuffer, Option<Encoder>)>,
    /// Ours, which D3DMetal's queue waits for ([`Cmd::BeforeD3D`]).
    event: Retained<ProtocolObject<dyn MTLSharedEvent>>,
    barrier: BarrierKind,
    /// Buffers made resident in every encoder ([`Cmd::Resident`]).
    resident: Vec<u32>,
    /// Buffers made untracked (`VICTORY_METAL_UNTRACKED=1`; being measured).
    untracked: bool,
    /// DXIL conversions, off this thread ([`Server::convert`]).
    jobs: Option<mpsc::Sender<(Job, u64)>>,
    done: Option<mpsc::Receiver<SendBox<Done>>>,
    /// Pipelines being converted.
    pending: HashSet<u32>,
    /// The byte-copy kernel for title copies blits cannot do, compiled the
    /// first time one comes (`None` inside: Metal refused it).
    byte_copy: Option<Option<Pipeline>>,
    /// Static sampler states, for the tables of [`Cmd::MakeSamplers`].
    samplers: crate::sampler::Samplers,
    /// Depth and stencil states of [`Cmd::MakeDepthStencil`], by id.
    depth: crate::depth::DepthStates,
    /// The indirect clamp kernel (`crate::indirect::CLAMP`), compiled the
    /// first time a record comes (`None` inside: Metal refused it).
    clamp: Option<Option<Pipeline>>,
    /// The same for runs of calls (`victory_clamp_indirect_run`).
    clamp_run: Option<Option<Pipeline>>,
    /// Converted compute pipelines' threadgroup sizes: what a dispatch
    /// asking for none (`threads` all 0) runs per group.
    compute_threads: HashMap<u32, [u32; 3]>,
    /// The bridge's own textures ([`Cmd::MakeTexture`]).
    textures: HashMap<u32, crate::pass::Texture>,
    /// The open render pass's encoder ([`Cmd::BeginPass`]).
    render: Option<crate::pass::RenderEncoder>,
    /// The open command buffer's indirect budget word, by that buffer's
    /// address (`Cmd::ClampIndirect`).
    budget: Option<(usize, Buffer)>,
}

/// A compute pipeline to convert from DXIL and make.
struct Job {
    id: u32,
    /// `IRShaderStage`: compute makes a pipeline, a graphics stage a function.
    stage: u32,
    /// Convert with geometry emulation on (`FLAG_EMULATION`).
    emulation: bool,
    flags: u32,
    params: Vec<u8>,
    samplers: Vec<u8>,
    /// The pipeline's input layout (a vertex stage).
    inputs: Vec<crate::msc::Input>,
    dxil: Vec<u8>,
}

/// A conversion's result.
/// A compute pipeline, or `None` for a graphics stage's function (made, and
/// for now dropped: render pipelines are M3).
struct Done(u32, Result<Made, String>);

/// What a conversion made: a compute pipeline, or a graphics stage's function.
enum Made {
    /// A compute pipeline and its threadgroup size, if the converter gave it.
    Pipeline(Pipeline, Option<[u32; 3]>),
    Function(crate::render::Stage),
}

/// What crosses to and from the conversion threads.
struct SendBox<T>(T);
// SAFETY: Metal devices and pipeline states may be used from any thread.
unsafe impl<T> Send for SendBox<T> {}

/// Threads converting DXIL: Metal Shader Converter takes about 45 ms a
/// shader (DECISIONS D8), and the title makes thousands at once, which on
/// the ring's thread would fill the ring and stall the title.
const CONVERTERS: usize = 2;

/// How [`Cmd::Barrier`] is carried out (`VICTORY_METAL_BARRIER`; being measured).
#[derive(Clone, Copy, Debug)]
enum BarrierKind {
    /// `memoryBarrierWithScope` in a serial encoder.
    Scope,
    /// The same in a concurrent encoder.
    Concurrent,
    /// End the encoder and start another.
    Encoder,
}

unsafe extern "C" {
    fn pthread_set_qos_class_self_np(class: u32, relative_priority: i32) -> i32;
}

/// Our shared event, recording a failure when there is none.
fn device_event(shared: &Shared) -> Option<Retained<ProtocolObject<dyn MTLSharedEvent>>> {
    let e = MTLCreateSystemDefaultDevice().and_then(|d| d.newSharedEvent());
    if e.is_none() {
        shared.fail("no shared event");
    }
    e
}

/// An `AfterD3D` arrived before D3DMetal signalled anything (nothing to wait for).
static AFTER_UNKNOWN: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);

impl Server {
    /// The open command buffer, opened when there is none; its encoder ended.
    /// Binds a draw's vertex-stage buffers; false (after failing) if one
    /// is unknown.
    fn bind_draw_buffers(
        &self,
        shared: &Shared,
        enc: &ProtocolObject<dyn MTLRenderCommandEncoder>,
        buffers: victory_metal_proto::Bindings<'_>,
    ) -> bool {
        for b in buffers.iter() {
            let Some(buf) = self.buffers.get(&b.buffer) else {
                shared.fail(&format!("draw binds unknown buffer {}", b.buffer));
                return false;
            };
            // SAFETY: a live buffer.
            unsafe {
                enc.setVertexBuffer_offset_atIndex(Some(buf), b.offset as usize, b.index as usize);
                // The converter's fragment stages read the same heap, sampler
                // and top-level argument buffers (indices 0 to 2); the vertex
                // stage's draw arguments and stage-in buffers are its own.
                if b.index < victory_metal_proto::native::SHARED_BIND_POINTS {
                    enc.setFragmentBuffer_offset_atIndex(Some(buf), b.offset as usize, b.index as usize);
                }
            }
        }
        true
    }

    /// Bridge texture `id`: one the bridge made ([`Cmd::MakeTexture`]), or a
    /// title texture or view of one that the identity probe kept
    /// (`VICTORY_METAL_TEXTURES=1`, [`crate::identity`]).
    fn texture(&self, id: u32) -> Option<crate::pass::Texture> {
        self.textures.get(&id).cloned().or_else(|| crate::identity::texture(id))
    }

    /// [`Cmd::UseTextures`]: the textures declared in use by the open
    /// render pass, or else the compute encoder (opened when there is none,
    /// as a dispatch right after would). A texture neither table knows is
    /// skipped: its draw reads whatever the GPU finds, so each is counted
    /// and the first few named.
    fn use_textures(&mut self, shared: &Shared, textures: victory_metal_proto::TextureUses<'_>) {
        static UNKNOWN: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
        let found: Vec<(crate::pass::Texture, bool)> = textures
            .iter()
            .filter_map(|u| {
                let t = self.texture(u.texture);
                if t.is_none() && UNKNOWN.fetch_add(1, Ordering::Relaxed) < 8 {
                    eprintln!("victory-metal: a draw or dispatch uses unknown texture {}", u.texture);
                }
                t.map(|t| (t, u.write))
            })
            .collect();
        if found.is_empty() {
            return;
        }
        if let Some(enc) = &self.render {
            crate::pass::use_textures(enc, &found);
        } else if self.open_encoder(shared)
            && let Some((_, Some(enc))) = &self.open
        {
            for (t, write) in &found {
                enc.useResource_usage(ProtocolObject::from_ref(&**t), crate::pass::usage(*write));
            }
        }
    }

    /// Marks the resident buffers in use by every stage of a render pass,
    /// as [`Self::encoder`] does for compute: the argument buffers name
    /// them by GPU address only.
    fn render_resident(&self, enc: &ProtocolObject<dyn MTLRenderCommandEncoder>) {
        let stages = MTLRenderStages::Vertex | MTLRenderStages::Fragment | MTLRenderStages::Object | MTLRenderStages::Mesh;
        for b in self.resident.iter().filter_map(|id| self.buffers.get(id)) {
            enc.useResource_usage_stages(
                ProtocolObject::from_ref(&**b),
                MTLResourceUsage::Read | MTLResourceUsage::Write,
                stages,
            );
        }
    }

    /// The object and mesh threads of a mesh draw: as asked, or (all 0) the
    /// bound converted pipeline's.
    fn mesh_sizes(&self, shared: &Shared, object: [u32; 3], mesh: [u32; 3]) -> Option<([u32; 3], [u32; 3])> {
        let sizes = mesh_sizes(object, mesh, self.mesh_threads.get(&self.bound_render).copied());
        if sizes.is_none() {
            shared.fail(&format!("mesh draw of pipeline {} with no threadgroup size", self.bound_render));
        }
        sizes
    }

    /// Binds a mesh dispatch's buffers to the object and mesh stages.
    fn bind_mesh_buffers(
        &self,
        shared: &Shared,
        enc: &ProtocolObject<dyn MTLRenderCommandEncoder>,
        buffers: victory_metal_proto::Bindings<'_>,
    ) -> bool {
        for b in buffers.iter() {
            let Some(buf) = self.buffers.get(&b.buffer) else {
                shared.fail(&format!("mesh dispatch binds unknown buffer {}", b.buffer));
                return false;
            };
            // SAFETY: a live buffer.
            unsafe {
                enc.setObjectBuffer_offset_atIndex(Some(buf), b.offset as usize, b.index as usize);
                enc.setMeshBuffer_offset_atIndex(Some(buf), b.offset as usize, b.index as usize);
                if b.index < victory_metal_proto::native::SHARED_BIND_POINTS {
                    enc.setFragmentBuffer_offset_atIndex(Some(buf), b.offset as usize, b.index as usize);
                }
            }
        }
        true
    }

    /// Ends the open render pass, if any: anything else in the command
    /// buffer runs after it (the pass plan's breaks).
    fn end_pass(&mut self) {
        if let Some(r) = self.render.take() {
            r.endEncoding();
        }
    }

    fn open_buffer(&mut self, shared: &Shared) -> Option<&CommandBuffer> {
        self.end_pass();
        if let Some((_, enc)) = &mut self.open
            && let Some(e) = enc.take()
        {
            e.endEncoding();
        }
        if self.open.is_none() {
            let Some(cb) = self.queue.commandBuffer() else {
                shared.fail("no command buffer");
                return None;
            };
            self.open = Some((cb, None));
        }
        self.open.as_ref().map(|(cb, _)| cb)
    }

    /// An open command buffer with a compute encoder; false if Metal made none.
    fn open_encoder(&mut self, shared: &Shared) -> bool {
        self.end_pass();
        if self.open.is_none() {
            let Some(cb) = self.queue.commandBuffer() else {
                shared.fail("no command buffer");
                return false;
            };
            self.open = Some((cb, None));
        }
        if let Some((cb, None)) = &self.open {
            let Some(enc) = self.encoder(cb) else {
                shared.fail("no compute encoder");
                return false;
            };
            if let Some((_, e)) = &mut self.open {
                *e = Some(enc);
            }
        }
        true
    }

    /// Bottom-of-pipe value writes (`Cmd::WriteValues`, BINDING_SYNC §2.3):
    /// a blit encoder after the work so far copies each value from a small
    /// staging buffer into its buffer, in order. Buffers are hazard-tracked
    /// (unless `VICTORY_METAL_UNTRACKED`), so Metal runs the copies after the
    /// encoders before that write the same buffers.
    fn write_values(&mut self, shared: &Shared, writes: victory_metal_proto::ValueWrites<'_>) {
        if writes.is_empty() {
            return;
        }
        let staging: Vec<u64> = writes.iter().map(|w| w.value).collect();
        // SAFETY: Metal copies the `8 * n` bytes during the call.
        let Some(src) = (unsafe {
            self.device.newBufferWithBytes_length_options(
                NonNull::new(staging.as_ptr() as *mut std::ffi::c_void)
                    .expect("a vector's pointer"),
                8 * staging.len(),
                MTLResourceOptions::StorageModeShared,
            )
        }) else {
            shared.fail("no staging buffer for value writes");
            return;
        };
        let Some(cb) = self.open_buffer(shared) else {
            return;
        };
        let Some(blit) = cb.blitCommandEncoder() else {
            shared.fail("no blit encoder for value writes");
            return;
        };
        for (i, w) in writes.iter().enumerate() {
            let Some(dst) = self.buffers.get(&w.buffer) else {
                shared.fail(&format!("value write to unknown buffer {}", w.buffer));
                continue;
            };
            if !matches!(w.bytes, 4 | 8)
                || !w.offset.is_multiple_of(4)
                || w.offset + u64::from(w.bytes) > dst.length() as u64
            {
                shared.fail(&format!(
                    "value write of {} bytes at {:#x} outside buffer {} or misaligned",
                    w.bytes, w.offset, w.buffer
                ));
                continue;
            }
            // SAFETY: both ranges lie inside their buffers (checked above
            // for the destination; the staging buffer holds `8 * n` bytes)
            // and are 4-byte aligned, as macOS blits require.
            unsafe {
                blit.copyFromBuffer_sourceOffset_toBuffer_destinationOffset_size(
                    &src,
                    8 * i,
                    dst,
                    w.offset as usize,
                    w.bytes as usize,
                )
            };
        }
        blit.endEncoding();
    }

    /// Title copies (`Cmd::CopyBuffers`, BINDING_SYNC §2.3), in order: a
    /// blit for each copy whose offsets and length are 4-byte multiples (as
    /// macOS blits want), the byte-copy kernel ([`BYTE_COPY`]) for the
    /// others, switching encoders between them as the list goes. Overlapping
    /// ranges (the title's moves) go through a private staging buffer, as
    /// Metal does not define overlapping copies. Hazard tracking orders the
    /// encoders after the ones before them, as for value writes.
    fn copy_buffers(&mut self, shared: &Shared, copies: victory_metal_proto::BufferCopies<'_>) {
        if copies.is_empty() {
            return;
        }
        let aligned = |c: &victory_metal_proto::BufferCopy| {
            [c.src_offset, c.dst_offset, c.len]
                .iter()
                .all(|v| v.is_multiple_of(4))
        };
        let kernel = if copies.iter().any(|c| !aligned(&c)) {
            match self.byte_copy(shared) {
                Some(p) => Some(p),
                None => return,
            }
        } else {
            None
        };
        // Staging for the overlapping ones, one buffer for the whole record.
        let staging_len = copies
            .iter()
            .filter(|c| c.overlapping)
            .map(|c| c.len)
            .max()
            .unwrap_or(0);
        let staging = if staging_len > 0 {
            let Some(b) = self.device.newBufferWithLength_options(
                staging_len as usize,
                MTLResourceOptions::StorageModePrivate,
            ) else {
                shared.fail("no staging buffer for overlapping copies");
                return;
            };
            Some(b)
        } else {
            None
        };
        let Some(cb) = self.open_buffer(shared).cloned() else {
            return;
        };
        enum Enc {
            Blit(Retained<ProtocolObject<dyn MTLBlitCommandEncoder>>),
            Compute(Encoder),
        }
        let mut enc: Option<Enc> = None;
        for c in copies.iter() {
            let (Some(src), Some(dst)) = (self.buffers.get(&c.src), self.buffers.get(&c.dst))
            else {
                shared.fail(&format!(
                    "title copy between unknown buffers {} and {}",
                    c.src, c.dst
                ));
                continue;
            };
            if c.src_offset + c.len > src.length() as u64
                || c.dst_offset + c.len > dst.length() as u64
            {
                shared.fail(&format!(
                    "title copy of {} bytes {:#x} -> {:#x} outside its buffers",
                    c.len, c.src_offset, c.dst_offset
                ));
                continue;
            }
            if c.len == 0 {
                continue;
            }
            // Through the staging buffer when the ranges may overlap.
            let hops: Vec<(&Buffer, u64, &Buffer, u64)> = match (&staging, c.overlapping) {
                (Some(st), true) => vec![(src, c.src_offset, st, 0), (st, 0, dst, c.dst_offset)],
                _ => vec![(src, c.src_offset, dst, c.dst_offset)],
            };
            if aligned(&c) {
                if !matches!(enc, Some(Enc::Blit(_))) {
                    if let Some(Enc::Compute(e)) = enc.take() {
                        e.endEncoding();
                    }
                    let Some(b) = cb.blitCommandEncoder() else {
                        shared.fail("no blit encoder for title copies");
                        return;
                    };
                    enc = Some(Enc::Blit(b));
                }
                let Some(Enc::Blit(blit)) = &enc else {
                    unreachable!()
                };
                for (from, at, to, to_at) in hops {
                    // SAFETY: both ranges lie inside their buffers (checked
                    // above; the staging buffer holds the longest overlapping
                    // copy) and are 4-byte aligned.
                    unsafe {
                        blit.copyFromBuffer_sourceOffset_toBuffer_destinationOffset_size(
                            from,
                            at as usize,
                            to,
                            to_at as usize,
                            c.len as usize,
                        )
                    };
                }
            } else {
                if !matches!(enc, Some(Enc::Compute(_))) {
                    if let Some(Enc::Blit(b)) = enc.take() {
                        b.endEncoding();
                    }
                    let Some(e) = cb.computeCommandEncoder() else {
                        shared.fail("no compute encoder for title copies");
                        return;
                    };
                    enc = Some(Enc::Compute(e));
                }
                let (Some(Enc::Compute(e)), Some(kernel)) = (&enc, &kernel) else {
                    unreachable!()
                };
                e.setComputePipelineState(kernel);
                for (k, (from, at, to, to_at)) in hops.into_iter().enumerate() {
                    if k > 0 {
                        e.memoryBarrierWithScope(MTLBarrierScope::Buffers);
                    }
                    let params: [u64; 3] = [at, to_at, c.len];
                    // SAFETY: live buffers bound at their start; the kernel
                    // reads and writes `len` bytes from the offsets, inside
                    // both (checked above); Metal copies the 24 bytes.
                    unsafe {
                        e.setBuffer_offset_atIndex(Some(from), 0, 0);
                        e.setBuffer_offset_atIndex(Some(to), 0, 1);
                        e.setBytes_length_atIndex(
                            NonNull::from(&params).cast(),
                            std::mem::size_of_val(&params),
                            2,
                        );
                    }
                    e.dispatchThreadgroups_threadsPerThreadgroup(
                        MTLSize {
                            width: c.len.div_ceil(256) as usize,
                            height: 1,
                            depth: 1,
                        },
                        MTLSize {
                            width: 256,
                            height: 1,
                            depth: 1,
                        },
                    );
                }
            }
        }
        match enc {
            Some(Enc::Blit(b)) => b.endEncoding(),
            Some(Enc::Compute(e)) => e.endEncoding(),
            None => {}
        }
    }

    /// The byte-copy kernel, compiled from [`BYTE_COPY`] the first time
    /// (Metal's own compiler, so no toolchain is needed).
    /// Indirect records clamped on the GPU (`Cmd::ClampIndirect`): the
    /// kernel of [`crate::indirect::CLAMP`], one group of 64, in the open
    /// compute encoder, then a buffer barrier so the indirect work after it
    /// reads what it wrote. The budget is per command buffer.
    fn clamp_indirect(
        &mut self,
        shared: &Shared,
        [kind, stride, records, widest]: [u32; 4],
        args: victory_metal_proto::Binding,
        count: Option<victory_metal_proto::Binding>,
        dest: victory_metal_proto::Binding,
    ) {
        if records == 0 {
            return;
        }
        if kind > 3 || stride % 4 != 0 || args.offset % 4 != 0 || dest.offset % 4 != 0 {
            shared.fail(&format!("indirect clamp of kind {kind}, stride {stride}: not done"));
            return;
        }
        let size = [16u64, 20, 12, 12][kind as usize];
        let len = u64::from(stride) * u64::from(records - 1) + size;
        let get = |b: victory_metal_proto::Binding, len: u64| {
            self.buffers
                .get(&b.buffer)
                .filter(|buf| b.offset + len <= buf.length() as u64)
                .cloned()
        };
        let (Some(a), Some(d)) = (get(args, len), get(dest, len)) else {
            shared.fail(&format!("indirect clamp of {records} records outside its buffers"));
            return;
        };
        let c = match count {
            Some(c) => match get(c, 4) {
                Some(b) => Some((b, c.offset)),
                None => {
                    shared.fail("indirect count outside its buffer");
                    return;
                }
            },
            None => None,
        };
        if self.clamp.is_none() {
            let made = crate::indirect::compile(&self.device, crate::indirect::CLAMP, "victory_clamp_indirect");
            if let Err(e) = &made {
                shared.fail(&format!("indirect clamp kernel: {e}"));
            }
            self.clamp = Some(made.ok());
        }
        let Some(Some(pipeline)) = self.clamp.clone() else {
            return;
        };
        if !self.open_encoder(shared) {
            return;
        }
        let Some(budget) = self.budget_word(shared) else {
            return;
        };
        let Some((_, Some(enc))) = &self.open else {
            return;
        };
        let p = crate::indirect::Params {
            kind,
            stride,
            records,
            counted: c.is_some() as u32,
            widest,
        };
        enc.setComputePipelineState(&pipeline);
        // SAFETY: live buffers, the ranges checked above.
        unsafe {
            enc.setBuffer_offset_atIndex(Some(&a), args.offset as usize, 0);
            enc.setBuffer_offset_atIndex(Some(&d), dest.offset as usize, 1);
            enc.setBuffer_offset_atIndex(Some(&budget), 0, 2);
            match &c {
                Some((b, at)) => enc.setBuffer_offset_atIndex(Some(b), *at as usize, 3),
                None => enc.setBuffer_offset_atIndex(Some(&budget), 0, 3),
            }
            enc.setBytes_length_atIndex(
                NonNull::from(&p).cast(),
                std::mem::size_of::<crate::indirect::Params>(),
                4,
            );
        }
        let one = |n| MTLSize { width: n, height: 1, depth: 1 };
        enc.dispatchThreadgroups_threadsPerThreadgroup(one(1), one(64));
        enc.memoryBarrierWithScope(MTLBarrierScope::Buffers);
    }

    /// The budget word of the open command buffer (made on its first use).
    fn budget_word(&mut self, shared: &Shared) -> Option<Buffer> {
        let key = Retained::as_ptr(&self.open.as_ref()?.0) as *const () as usize;
        if self.budget.as_ref().is_none_or(|(k, _)| *k != key) {
            let Some(b) = self.device.newBufferWithLength_options(4, MTLResourceOptions::StorageModeShared) else {
                shared.fail("no indirect budget word");
                return None;
            };
            self.budget = Some((key, b));
        }
        self.budget.as_ref().map(|(_, b)| b.clone())
    }

    /// A run of one-record indirect calls clamped by one kernel
    /// (`Cmd::ClampIndirectRun`): a table of the records' and their clamped
    /// copies' GPU addresses, the buffers they lie in made resident, then a
    /// buffer barrier as for [`Self::clamp_indirect`].
    fn clamp_indirect_run(&mut self, shared: &Shared, widest: u32, calls: victory_metal_proto::IndirectCalls<'_>) {
        if calls.is_empty() {
            return;
        }
        let mut table = Vec::with_capacity(calls.len());
        let mut used: Vec<Buffer> = Vec::new();
        for c in calls.iter() {
            if c.kind > 3 || c.args.offset % 4 != 0 || c.dest.offset % 4 != 0 {
                shared.fail(&format!("indirect call of kind {}: not clamped", c.kind));
                return;
            }
            let size = [16u64, 20, 12, 12][c.kind as usize];
            let mut at = |b: victory_metal_proto::Binding| {
                let buf = self.buffers.get(&b.buffer).filter(|x| b.offset + size <= x.length() as u64)?;
                if !used.iter().any(|u| Retained::as_ptr(u) == Retained::as_ptr(buf)) {
                    used.push(buf.clone());
                }
                Some(buf.gpuAddress() + b.offset)
            };
            let (Some(args), Some(dest)) = (at(c.args), at(c.dest)) else {
                shared.fail("indirect call outside its buffers");
                return;
            };
            table.push(crate::indirect::Entry { args, dest, kind: c.kind, pad: 0 });
        }
        if self.clamp_run.is_none() {
            let made = crate::indirect::compile(&self.device, crate::indirect::CLAMP, "victory_clamp_indirect_run");
            if let Err(e) = &made {
                shared.fail(&format!("indirect run clamp kernel: {e}"));
            }
            self.clamp_run = Some(made.ok());
        }
        let Some(Some(pipeline)) = self.clamp_run.clone() else {
            return;
        };
        // SAFETY: the table's bytes, copied by Metal.
        let Some(entries) = (unsafe {
            self.device.newBufferWithBytes_length_options(
                NonNull::new(table.as_ptr() as *mut std::ffi::c_void).unwrap(),
                std::mem::size_of_val(table.as_slice()),
                MTLResourceOptions::StorageModeShared,
            )
        }) else {
            shared.fail("no indirect run table");
            return;
        };
        if !self.open_encoder(shared) {
            return;
        }
        let Some(budget) = self.budget_word(shared) else {
            return;
        };
        let Some((_, Some(enc))) = &self.open else {
            return;
        };
        let run = crate::indirect::Run { n: table.len() as u32, widest };
        enc.setComputePipelineState(&pipeline);
        // SAFETY: live buffers; the table names ranges checked above.
        unsafe {
            enc.setBuffer_offset_atIndex(Some(&entries), 0, 0);
            enc.setBuffer_offset_atIndex(Some(&budget), 0, 2);
            enc.setBytes_length_atIndex(NonNull::from(&run).cast(), std::mem::size_of::<crate::indirect::Run>(), 4);
        }
        for b in &used {
            enc.useResource_usage(ProtocolObject::from_ref(&**b), MTLResourceUsage::Read | MTLResourceUsage::Write);
        }
        let one = |n| MTLSize { width: n, height: 1, depth: 1 };
        enc.dispatchThreadgroups_threadsPerThreadgroup(one(1), one(256));
        enc.memoryBarrierWithScope(MTLBarrierScope::Buffers);
    }

    fn byte_copy(&mut self, shared: &Shared) -> Option<Pipeline> {
        if self.byte_copy.is_none() {
            let made = self
                .device
                .newLibraryWithSource_options_error(&NSString::from_str(BYTE_COPY), None)
                .map_err(|e| e.localizedDescription().to_string())
                .and_then(|lib| {
                    lib.newFunctionWithName(&NSString::from_str("victory_copy_bytes"))
                        .ok_or_else(|| "no victory_copy_bytes".to_string())
                })
                .and_then(|f| {
                    self.device
                        .newComputePipelineStateWithFunction_error(&f)
                        .map_err(|e| e.localizedDescription().to_string())
                });
            if let Err(e) = &made {
                shared.fail(&format!("byte-copy kernel: {e}"));
            }
            self.byte_copy = Some(made.ok());
        }
        self.byte_copy.clone().flatten()
    }

    /// Commits the work so far as `fence` (`completed` reaches it when the GPU
    /// is done); with `signal`, our event reaches it too.
    fn commit(&mut self, shared: &Shared, fence: u64, signal: bool) {
        self.end_pass();
        let cb = match self.open.take() {
            Some((cb, enc)) => {
                if let Some(e) = enc {
                    e.endEncoding();
                }
                cb
            }
            // A commit with no work still completes in order.
            None => match self.queue.commandBuffer() {
                Some(cb) => cb,
                None => {
                    shared.fail("no command buffer");
                    return;
                }
            },
        };
        if signal {
            let event: &ProtocolObject<dyn MTLEvent> = ProtocolObject::from_ref(&*self.event);
            cb.encodeSignalEvent_value(event, fence);
        }
        let base = self.base;
        let done = RcBlock::new(move |cb: NonNull<ProtocolObject<dyn MTLCommandBuffer>>| {
            // SAFETY: the shared memory lives for the process's life.
            let shared = unsafe { Shared::new(base as *mut u8) };
            // SAFETY: Metal passes the command buffer that completed.
            let cb = unsafe { cb.as_ref() };
            if cb.status() == MTLCommandBufferStatus::Error {
                let why = cb
                    .error()
                    .map(|e| e.localizedDescription().to_string())
                    .unwrap_or_default();
                shared.fail(&format!("fence {fence}: {why}"));
            }
            shared.header().completed.fetch_max(fence, Ordering::AcqRel);
        });
        // SAFETY: the block is valid and Metal copies it.
        unsafe { cb.addCompletedHandler(RcBlock::as_ptr(&done)) };
        // The textures kept since the last commit are in the set before this
        // buffer's turn.
        crate::residency::flush();
        cb.commit();
        shared.header().submitted.store(fence, Ordering::Release);
    }

    /// Queues a conversion, starting the converting threads the first time.
    /// Each answers at `reply` (1 made, 2 refused) when done.
    fn convert(&mut self, job: Job, reply: u64) {
        if self.jobs.is_none() {
            let (jobs, queue) = mpsc::channel::<(Job, u64)>();
            let (done_tx, done_rx) = mpsc::channel::<SendBox<Done>>();
            let queue = std::sync::Arc::new(std::sync::Mutex::new(queue));
            for k in 0..CONVERTERS {
                let (queue, done_tx, device) =
                    (queue.clone(), done_tx.clone(), SendBox(self.device.clone()));
                let _ = std::thread::Builder::new()
                    .name(format!("victory-msc-{k}"))
                    .spawn(move || {
                        let device = device;
                        // Below the title's threads: conversions only fill
                        // in native copies, which nothing waits for yet.
                        // SAFETY: plain call on this thread (QOS_CLASS_BACKGROUND).
                        unsafe { pthread_set_qos_class_self_np(0x09, 0) };
                        loop {
                            let next = queue.lock().unwrap_or_else(|e| e.into_inner()).recv();
                            let Ok((job, reply)) = next else { return };
                            let made =
                                objc2::rc::autoreleasepool(|_| make_compute(&device.0, &job));
                            if reply != 0 {
                                // SAFETY: the PE side names 8 bytes of its memory for the answer.
                                unsafe {
                                    (reply as *mut u64).write_volatile(if made.is_ok() {
                                        1
                                    } else {
                                        2
                                    })
                                };
                            }
                            if done_tx.send(SendBox(Done(job.id, made))).is_err() {
                                return;
                            }
                        }
                    });
            }
            self.jobs = Some(jobs);
            self.done = Some(done_rx);
        }
        if let Some(jobs) = &self.jobs {
            let _ = jobs.send((job, reply));
        }
    }

    /// Makes render pipeline `desc` from its stage functions and answers.
    fn make_render(&mut self, desc: &victory_metal_proto::RenderDesc, reply: u64) {
        let fragment = (desc.fragment != 0).then(|| self.functions.get(&desc.fragment));
        let gs = if desc.geometry {
            self.functions.get(&desc.gs)
        } else {
            None
        };
        let made = match (self.functions.get(&desc.first), fragment) {
            (Some(first), None) => crate::render::make(&self.device, desc, first, None, gs),
            (Some(first), Some(Some(f))) => {
                crate::render::make(&self.device, desc, first, Some(f), gs)
            }
            _ => Err(crate::render::Refused::Function),
        };
        let code = match made {
            Ok(p) => {
                self.render_pipelines.insert(desc.id, p);
                if let Some(t) = desc.mesh.then(|| self.functions.get(&desc.first).and_then(|f| f.threads)).flatten() {
                    self.mesh_threads.insert(desc.id, t);
                }
                1
            }
            Err(r) => {
                if let crate::render::Refused::Format(f) = r
                    && self.unknown_formats.insert(f)
                {
                    eprintln!(
                        "victory-metal: no Metal format for DXGI format {f} (render pipelines with it refused)"
                    );
                }
                if let crate::render::Refused::Metal(why) = &r {
                    static ONCE: std::sync::Once = std::sync::Once::new();
                    ONCE.call_once(|| {
                        eprintln!("victory-metal: first render pipeline Metal refused: {why}")
                    });
                }
                r.code()
            }
        };
        if reply != 0 {
            // SAFETY: the PE side names 8 bytes of its memory for the answer.
            unsafe { (reply as *mut u64).write_volatile(code) };
        }
    }

    /// Takes in finished conversions, then makes the parked render
    /// pipelines whose stages are in.
    fn collect(&mut self, shared: &Shared, wait: bool) {
        self.collect_done(shared, wait);
        if self.parked.is_empty() {
            return;
        }
        for (desc, reply) in std::mem::take(&mut self.parked) {
            if self.pending.contains(&desc.first)
                || self.pending.contains(&desc.fragment)
                || self.pending.contains(&desc.gs)
            {
                self.parked.push((desc, reply));
            } else {
                self.make_render(&desc, reply);
            }
        }
    }

    /// Takes in finished conversions; with `wait`, until none is pending.
    fn collect_done(&mut self, shared: &Shared, wait: bool) {
        let Some(done) = &self.done else { return };
        loop {
            let next = if wait && !self.pending.is_empty() {
                done.recv().ok()
            } else {
                done.try_recv().ok()
            };
            let Some(SendBox(Done(id, made))) = next else {
                return;
            };
            self.pending.remove(&id);
            match made {
                Ok(Made::Pipeline(p, threads)) => {
                    self.pipelines.insert(id, p);
                    if let Some(t) = threads {
                        self.compute_threads.insert(id, t);
                    }
                }
                Ok(Made::Function(f)) => {
                    self.functions.insert(id, f);
                }
                Err(e) => shared.fail(&format!("shader {id} from DXIL: {e}")),
            }
        }
    }

    /// A compute encoder on `cb`, with the resident buffers in use.
    fn encoder(&self, cb: &CommandBuffer) -> Option<Encoder> {
        let enc = match self.barrier {
            BarrierKind::Concurrent => {
                cb.computeCommandEncoderWithDispatchType(MTLDispatchType::Concurrent)
            }
            _ => cb.computeCommandEncoder(),
        }?;
        for b in self.resident.iter().filter_map(|id| self.buffers.get(id)) {
            let r: &ProtocolObject<dyn MTLResource> = ProtocolObject::from_ref(&**b);
            enc.useResource_usage(r, MTLResourceUsage::Read | MTLResourceUsage::Write);
        }
        Some(enc)
    }

    /// A NoCopy buffer over `[addr, addr + len)` of title memory.
    fn make_buffer(&self, addr: u64, len: u64) -> Option<Buffer> {
        NonNull::new(addr as *mut std::ffi::c_void).and_then(|p| {
            // SAFETY: the PE side hands over title memory it keeps
            // mapped while the buffer lives (until FreeBuffer).
            unsafe {
                self.device
                    .newBufferWithBytesNoCopy_length_options_deallocator(
                        p,
                        len as usize,
                        if self.untracked {
                            MTLResourceOptions::StorageModeShared
                                | MTLResourceOptions::HazardTrackingModeUntracked
                        } else {
                            MTLResourceOptions::StorageModeShared
                        },
                        None,
                    )
            }
        })
    }

    fn run(&mut self, shared: &Shared, cmd: Cmd<'_>) {
        match cmd {
            Cmd::MakeBuffer {
                id,
                addr,
                len,
                reply,
                lift,
            } => {
                // Over Wine's write watch: made with the range read-write for
                // a moment, the watch put back after (`lift`). First, since a
                // range Metal refused once stays refused.
                // The PE side still waits (it takes the word back when it
                // stops): only then is no title write possible.
                let taken = lift
                    && reply != 0
                    && reply % 8 == 0
                    && crate::lift::needs_lift(addr, len)
                    // SAFETY: the PE side's 8-byte reply word, 8-aligned.
                    && unsafe { &*(reply as *const std::sync::atomic::AtomicU64) }
                        .compare_exchange(
                            victory_metal_proto::LIFT_WAITING,
                            victory_metal_proto::LIFT_TAKEN,
                            std::sync::atomic::Ordering::AcqRel,
                            std::sync::atomic::Ordering::Acquire,
                        )
                        .is_ok();
                let made = if taken {
                    let (m, how) = crate::lift::with_read_write(addr, len, || self.make_buffer(addr, len));
                    eprintln!(
                        "victory-metal: NoCopy {len:#x} bytes at {addr:#x} with the write watch lifted: {} ({how:?})",
                        if m.is_some() { "made" } else { "refused" }
                    );
                    m
                } else {
                    self.make_buffer(addr, len)
                };
                let gpu = made.as_ref().map_or(0, |b| b.gpuAddress());
                if reply != 0 {
                    // SAFETY: the PE side names 8 bytes of its memory for the answer.
                    unsafe { (reply as *mut u64).write_volatile(gpu) };
                }
                match made {
                    Some(b) => {
                        self.buffers.insert(id, b);
                    }
                    None => {
                        let why = describe_range(addr, len);
                        eprintln!(
                            "victory-metal: NoCopy buffer refused: {len:#x} bytes at {addr:#x}: {why}"
                        );
                        shared.fail(&format!(
                            "newBufferWithBytesNoCopy refused {len:#x} bytes at {addr:#x}: {why}"
                        ));
                    }
                }
            }
            Cmd::MakeComputeDxil {
                id,
                stage,
                flags,
                params,
                samplers,
                inputs,
                dxil,
                reply,
            } => {
                self.pending.insert(id);
                let job = Job {
                    id,
                    stage,
                    emulation: flags & victory_metal_proto::FLAG_EMULATION != 0,
                    flags: flags & !victory_metal_proto::FLAG_EMULATION,
                    params: params.to_vec(),
                    samplers: samplers.to_vec(),
                    inputs: inputs
                        .iter()
                        .map(|e| crate::msc::Input {
                            name: e.name.to_string(),
                            index: e.index,
                            format: e.format,
                            slot: e.slot,
                            offset: e.offset,
                            step_rate: e.step_rate,
                            class: e.class,
                        })
                        .collect(),
                    dxil: dxil.to_vec(),
                };
                self.convert(job, reply);
            }
            Cmd::FreeBuffer { id } => {
                crate::identity::forget_buffer_views(id);
                self.buffers.remove(&id);
                self.resident.retain(|&r| r != id);
            }
            Cmd::ForgetTexture { id } => crate::identity::forget(id),
            Cmd::MakeTextureView {
                view,
                texture,
                texture_type,
                first_mip,
                mips,
                first_slice,
                slices,
                reply,
            } => {
                let id = crate::identity::make_view(self.texture(texture), &victory_metal_proto::TextureView {
                    view,
                    texture,
                    texture_type,
                    first_mip,
                    mips,
                    first_slice,
                    slices,
                });
                if reply != 0 {
                    // SAFETY: the PE side names 8 bytes of its memory for the answer.
                    unsafe { (reply as *mut u64).write_volatile(id) };
                }
            }
            Cmd::MakeBufferView {
                view,
                buffer,
                format,
                elements,
                offset,
                reply,
            } => {
                let (resource, misalign) = self.buffers.get(&buffer).map_or((0, 0), |b| {
                    crate::identity::make_buffer_view(
                        &self.device,
                        ProtocolObject::from_ref(&**b),
                        buffer,
                        view,
                        format,
                        elements,
                        offset,
                    )
                });
                if reply != 0 {
                    // SAFETY: the PE side names 16 bytes of its memory for the answer.
                    unsafe {
                        (reply as *mut [u64; 2]).write_volatile([resource, u64::from(misalign)])
                    };
                }
            }
            Cmd::UseTextures { textures } => self.use_textures(shared, textures),
            Cmd::Resident { id, on } => {
                self.resident.retain(|&r| r != id);
                if on {
                    self.resident.push(id);
                    if let (Some(enc), Some(b)) = (&self.render, self.buffers.get(&id)) {
                        enc.useResource_usage_stages(
                            ProtocolObject::from_ref(&**b),
                            MTLResourceUsage::Read | MTLResourceUsage::Write,
                            MTLRenderStages::Vertex | MTLRenderStages::Fragment | MTLRenderStages::Object | MTLRenderStages::Mesh,
                        );
                    }
                    if let (Some((_, Some(enc))), Some(b)) = (&self.open, self.buffers.get(&id)) {
                        enc.useResource_usage(
                            ProtocolObject::from_ref(&**b),
                            MTLResourceUsage::Read | MTLResourceUsage::Write,
                        );
                    }
                }
            }
            Cmd::MakeLibrary { id, bytes } => match self
                .device
                .newLibraryWithData_error(&DispatchData::from_bytes(bytes))
            {
                Ok(l) => {
                    self.libraries.insert(id, l);
                }
                Err(e) => shared.fail(&format!("metallib {id}: {}", e.localizedDescription())),
            },
            Cmd::MakeCompute { id, library, name } => {
                let Some(f) = self
                    .libraries
                    .get(&library)
                    .and_then(|l| l.newFunctionWithName(&NSString::from_str(name)))
                else {
                    shared.fail(&format!("no function {name} in library {library}"));
                    return;
                };
                match self.device.newComputePipelineStateWithFunction_error(&f) {
                    Ok(p) => {
                        self.pipelines.insert(id, p);
                    }
                    Err(e) => shared.fail(&format!("pipeline {id}: {}", e.localizedDescription())),
                }
            }
            Cmd::Dispatch {
                pipeline,
                groups,
                threads,
                buffers,
                bytes_index,
                bytes,
            } => {
                if self.pending.contains(&pipeline) {
                    self.collect(shared, true);
                }
                if !self.pipelines.contains_key(&pipeline) {
                    shared.fail(&format!("dispatch with unknown pipeline {pipeline}"));
                    return;
                }
                if !self.open_encoder(shared) {
                    return;
                }
                let p = &self.pipelines[&pipeline];
                let Some((_, Some(enc))) = &self.open else {
                    return;
                };
                enc.setComputePipelineState(p);
                for b in buffers.iter() {
                    let Some(buf) = self.buffers.get(&b.buffer) else {
                        shared.fail(&format!("dispatch binds unknown buffer {}", b.buffer));
                        return;
                    };
                    // SAFETY: a live buffer; the offset is the title's.
                    unsafe {
                        enc.setBuffer_offset_atIndex(Some(buf), b.offset as usize, b.index as usize)
                    };
                }
                if let Some(ptr) = NonNull::new(bytes.as_ptr() as *mut std::ffi::c_void)
                    .filter(|_| !bytes.is_empty())
                {
                    // SAFETY: Metal copies the bytes during the call.
                    unsafe { enc.setBytes_length_atIndex(ptr, bytes.len(), bytes_index as usize) };
                }
                let size = |v: [u32; 3]| MTLSize {
                    width: v[0] as usize,
                    height: v[1] as usize,
                    depth: v[2] as usize,
                };
                let threads = match (threads, self.compute_threads.get(&pipeline)) {
                    ([0, 0, 0], Some(t)) => *t,
                    ([0, 0, 0], None) => {
                        shared.fail(&format!("dispatch of pipeline {pipeline} with no threadgroup size"));
                        return;
                    }
                    (t, _) => t,
                };
                enc.dispatchThreadgroups_threadsPerThreadgroup(size(groups), size(threads));
            }
            Cmd::DispatchIndirect {
                pipeline,
                threads,
                indirect,
                buffers,
                bytes_index,
                bytes,
            } => {
                if self.pending.contains(&pipeline) {
                    self.collect(shared, true);
                }
                if !self.pipelines.contains_key(&pipeline) {
                    shared.fail(&format!("indirect dispatch with unknown pipeline {pipeline}"));
                    return;
                }
                let Some(args) = self.buffers.get(&indirect.buffer).cloned() else {
                    shared.fail(&format!("indirect dispatch reads unknown buffer {}", indirect.buffer));
                    return;
                };
                if !self.open_encoder(shared) {
                    return;
                }
                let p = &self.pipelines[&pipeline];
                let Some((_, Some(enc))) = &self.open else {
                    return;
                };
                enc.setComputePipelineState(p);
                for b in buffers.iter() {
                    let Some(buf) = self.buffers.get(&b.buffer) else {
                        shared.fail(&format!("dispatch binds unknown buffer {}", b.buffer));
                        return;
                    };
                    // SAFETY: a live buffer; the offset is the title's.
                    unsafe {
                        enc.setBuffer_offset_atIndex(Some(buf), b.offset as usize, b.index as usize)
                    };
                }
                if let Some(ptr) = NonNull::new(bytes.as_ptr() as *mut std::ffi::c_void)
                    .filter(|_| !bytes.is_empty())
                {
                    // SAFETY: Metal copies the bytes during the call.
                    unsafe { enc.setBytes_length_atIndex(ptr, bytes.len(), bytes_index as usize) };
                }
                let threads = match (threads, self.compute_threads.get(&pipeline)) {
                    ([0, 0, 0], Some(t)) => *t,
                    ([0, 0, 0], None) => {
                        shared.fail(&format!("indirect dispatch of pipeline {pipeline} with no threadgroup size"));
                        return;
                    }
                    (t, _) => t,
                };
                let size = MTLSize {
                    width: threads[0] as usize,
                    height: threads[1] as usize,
                    depth: threads[2] as usize,
                };
                // SAFETY: a live buffer; the clamp wrote three words there.
                unsafe {
                    enc.dispatchThreadgroupsWithIndirectBuffer_indirectBufferOffset_threadsPerThreadgroup(
                        &args,
                        indirect.offset as usize,
                        size,
                    )
                };
            }
            Cmd::ClampIndirect {
                kind,
                stride,
                records,
                widest,
                args,
                count,
                dest,
            } => self.clamp_indirect(shared, [kind, stride, records, widest], args, count, dest),
            Cmd::ClampIndirectRun { widest, calls } => self.clamp_indirect_run(shared, widest, calls),
            Cmd::MakeTexture { id, format, width, height } => {
                match crate::pass::make_texture(&self.device, format, width, height) {
                    Ok(t) => {
                        crate::residency::add(&t);
                        self.textures.insert(id, t);
                    }
                    Err(e) => shared.fail(&format!("texture {id}: {e}")),
                }
            }
            Cmd::ReadTexture {
                texture,
                buffer,
                offset,
                bytes_per_row,
            } => {
                let (Some(t), Some(b)) = (self.textures.get(&texture).cloned(), self.buffers.get(&buffer).cloned()) else {
                    shared.fail(&format!("texture read of unknown texture {texture} or buffer {buffer}"));
                    return;
                };
                let (w, h) = (t.width(), t.height());
                if offset as usize + bytes_per_row as usize * h > b.length() {
                    shared.fail("texture read past its buffer");
                    return;
                }
                let Some(cb) = self.open_buffer(shared).cloned() else {
                    return;
                };
                let Some(blit) = cb.blitCommandEncoder() else {
                    shared.fail("no blit encoder");
                    return;
                };
                let origin = MTLOrigin { x: 0, y: 0, z: 0 };
                let size = MTLSize { width: w, height: h, depth: 1 };
                // SAFETY: live objects; the buffer range checked above.
                unsafe {
                    blit.copyFromTexture_sourceSlice_sourceLevel_sourceOrigin_sourceSize_toBuffer_destinationOffset_destinationBytesPerRow_destinationBytesPerImage(
                        &t,
                        0,
                        0,
                        origin,
                        size,
                        &b,
                        offset as usize,
                        bytes_per_row as usize,
                        bytes_per_row as usize * h,
                    )
                };
                blit.endEncoding();
            }
            Cmd::MakeRenderSource {
                id,
                library,
                mesh,
                formats,
                depth,
                vertex,
                fragment,
            } => {
                let Some(lib) = self.libraries.get(&library) else {
                    shared.fail(&format!("render pipeline {id}: no library {library}"));
                    return;
                };
                match crate::pass::make_pipeline(&self.device, lib, mesh, formats, depth, vertex, fragment) {
                    Ok(p) => {
                        self.render_pipelines.insert(id, p);
                    }
                    Err(e) => shared.fail(&format!("render pipeline {id}: {e}")),
                }
            }
            Cmd::BeginPass { colors, depth } => {
                let d = match crate::pass::descriptor(colors, depth, |id| self.texture(id)) {
                    Ok(d) => d,
                    Err(e) => {
                        shared.fail(&format!("render pass: {e}"));
                        return;
                    }
                };
                let Some(cb) = self.open_buffer(shared).cloned() else {
                    return;
                };
                match cb.renderCommandEncoderWithDescriptor(&d) {
                    Some(r) => {
                        self.render_resident(&r);
                        self.render = Some(r);
                    }
                    None => shared.fail("no render encoder"),
                }
            }
            Cmd::EndPass => self.end_pass(),
            Cmd::RenderState(st) => {
                let Some(enc) = &self.render else {
                    shared.fail("render state outside a pass");
                    return;
                };
                let Some(p) = self.render_pipelines.get(&st.pipeline) else {
                    shared.fail(&format!("render state with unknown pipeline {}", st.pipeline));
                    return;
                };
                let depth = (st.depth_stencil != 0).then(|| self.depth.get(st.depth_stencil)).flatten();
                if st.depth_stencil != 0 && depth.is_none() {
                    shared.fail(&format!("unknown depth and stencil state {}", st.depth_stencil));
                    return;
                }
                crate::pass::set_state(enc, &st, p, depth);
                self.bound_render = st.pipeline;
            }
            Cmd::Draw {
                primitive,
                vertices,
                instances,
                first_vertex,
                first_instance,
                buffers,
            } => {
                let Some(enc) = &self.render else {
                    shared.fail("draw outside a pass");
                    return;
                };
                if !self.bind_draw_buffers(shared, enc, buffers) {
                    return;
                }
                // Metal Shader Converter's draw arguments and index type
                // (`IRRuntimeDrawPrimitives`): `IRRuntimeDrawParams`, then
                // `kIRNonIndexedDraw`.
                let params: [u32; 5] = [vertices, instances, first_vertex, first_instance, 0];
                let non_indexed: u16 = 0;
                // SAFETY: Metal copies the bytes during the calls.
                unsafe {
                    enc.setVertexBytes_length_atIndex(NonNull::from(&params).cast(), 20, 4);
                    enc.setVertexBytes_length_atIndex(NonNull::from(&non_indexed).cast(), 2, 5);
                    enc.drawPrimitives_vertexStart_vertexCount_instanceCount_baseInstance(
                        MTLPrimitiveType(primitive as usize),
                        first_vertex as usize,
                        vertices as usize,
                        instances as usize,
                        first_instance as usize,
                    );
                }
            }
            Cmd::DrawIndexed {
                primitive,
                index_type,
                indices,
                counts: [count, instances, first_index],
                base_vertex,
                first_instance,
                buffers,
            } => {
                let Some(enc) = &self.render else {
                    shared.fail("indexed draw outside a pass");
                    return;
                };
                let Some(ib) = self.buffers.get(&indices.buffer) else {
                    shared.fail(&format!("indexed draw reads unknown index buffer {}", indices.buffer));
                    return;
                };
                if !self.bind_draw_buffers(shared, enc, buffers) {
                    return;
                }
                let size = if index_type == 1 { 4 } else { 2 };
                // The converter's indexed draw arguments
                // (`IRRuntimeDrawIndexedPrimitives`), its index type 1 + Metal's.
                let params: [u32; 5] = [count, instances, first_index, base_vertex as u32, first_instance];
                let ir_index: u16 = index_type as u16 + 1;
                // SAFETY: Metal copies the bytes; a live index buffer.
                unsafe {
                    enc.setVertexBytes_length_atIndex(NonNull::from(&params).cast(), 20, 4);
                    enc.setVertexBytes_length_atIndex(NonNull::from(&ir_index).cast(), 2, 5);
                    enc.drawIndexedPrimitives_indexCount_indexType_indexBuffer_indexBufferOffset_instanceCount_baseVertex_baseInstance(
                        MTLPrimitiveType(primitive as usize),
                        count as usize,
                        MTLIndexType(index_type as usize),
                        ib,
                        indices.offset as usize + size * first_index as usize,
                        instances as usize,
                        base_vertex as isize,
                        first_instance as usize,
                    );
                }
            }
            Cmd::DrawIndexedIndirect {
                primitive,
                index_type,
                indices,
                indirect,
                buffers,
            } => {
                let Some(enc) = &self.render else {
                    shared.fail("indexed indirect draw outside a pass");
                    return;
                };
                let (Some(ib), Some(args)) = (self.buffers.get(&indices.buffer), self.buffers.get(&indirect.buffer)) else {
                    shared.fail("indexed indirect draw reads an unknown buffer");
                    return;
                };
                if !self.bind_draw_buffers(shared, enc, buffers) {
                    return;
                }
                let ir_index: u16 = index_type as u16 + 1;
                // SAFETY: live buffers; the clamp wrote the arguments.
                unsafe {
                    enc.setVertexBuffer_offset_atIndex(Some(args), indirect.offset as usize, 4);
                    enc.setVertexBytes_length_atIndex(NonNull::from(&ir_index).cast(), 2, 5);
                    enc.drawIndexedPrimitives_indexType_indexBuffer_indexBufferOffset_indirectBuffer_indirectBufferOffset(
                        MTLPrimitiveType(primitive as usize),
                        MTLIndexType(index_type as usize),
                        ib,
                        indices.offset as usize,
                        args,
                        indirect.offset as usize,
                    );
                }
            }
            Cmd::DrawMesh {
                groups,
                object,
                mesh,
                buffers,
            } => {
                let Some(enc) = &self.render else {
                    shared.fail("mesh dispatch outside a pass");
                    return;
                };
                if !self.bind_mesh_buffers(shared, enc, buffers) {
                    return;
                }
                let Some((object, mesh)) = self.mesh_sizes(shared, object, mesh) else { return };
                let size = |v: [u32; 3]| MTLSize { width: v[0] as usize, height: v[1] as usize, depth: v[2] as usize };
                enc.drawMeshThreadgroups_threadsPerObjectThreadgroup_threadsPerMeshThreadgroup(size(groups), size(object), size(mesh));
            }
            Cmd::DrawMeshIndirect {
                indirect,
                object,
                mesh,
                buffers,
            } => {
                let Some(enc) = &self.render else {
                    shared.fail("indirect mesh dispatch outside a pass");
                    return;
                };
                let Some(args) = self.buffers.get(&indirect.buffer) else {
                    shared.fail(&format!("indirect mesh dispatch reads unknown buffer {}", indirect.buffer));
                    return;
                };
                if !self.bind_mesh_buffers(shared, enc, buffers) {
                    return;
                }
                let Some((object, mesh)) = self.mesh_sizes(shared, object, mesh) else { return };
                let size = |v: [u32; 3]| MTLSize { width: v[0] as usize, height: v[1] as usize, depth: v[2] as usize };
                // SAFETY: a live buffer; the clamp wrote three group counts.
                unsafe {
                    enc.drawMeshThreadgroupsWithIndirectBuffer_indirectBufferOffset_threadsPerObjectThreadgroup_threadsPerMeshThreadgroup(
                        args,
                        indirect.offset as usize,
                        size(object),
                        size(mesh),
                    )
                };
            }
            Cmd::DrawIndirect {
                primitive,
                indirect,
                buffers,
            } => {
                let Some(enc) = &self.render else {
                    shared.fail("indirect draw outside a pass");
                    return;
                };
                let Some(args) = self.buffers.get(&indirect.buffer) else {
                    shared.fail(&format!("indirect draw reads unknown buffer {}", indirect.buffer));
                    return;
                };
                if !self.bind_draw_buffers(shared, enc, buffers) {
                    return;
                }
                let non_indexed: u16 = 0;
                // SAFETY: a live buffer; the clamp wrote the arguments there.
                // The converter reads the record itself as its draw
                // arguments, as `IRRuntimeDrawPrimitives` binds it.
                unsafe {
                    enc.setVertexBuffer_offset_atIndex(Some(args), indirect.offset as usize, 4);
                    enc.setVertexBytes_length_atIndex(NonNull::from(&non_indexed).cast(), 2, 5);
                    enc.drawPrimitives_indirectBuffer_indirectBufferOffset(
                        MTLPrimitiveType(primitive as usize),
                        args,
                        indirect.offset as usize,
                    );
                }
            }
            Cmd::MakeLibrarySource { id, source } => match self
                .device
                .newLibraryWithSource_options_error(&NSString::from_str(source), None)
            {
                Ok(l) => {
                    self.libraries.insert(id, l);
                }
                Err(e) => shared.fail(&format!("library {id} from source: {}", e.localizedDescription())),
            },
            Cmd::WriteValues { writes } => self.write_values(shared, writes),
            Cmd::CopyBuffers { copies } => self.copy_buffers(shared, copies),
            Cmd::Barrier => match self.barrier {
                // A new encoder: Metal orders encoders in a command buffer.
                BarrierKind::Encoder => {
                    if let Some((cb, Some(enc))) = self.open.take() {
                        enc.endEncoding();
                        match self.encoder(&cb) {
                            Some(e) => self.open = Some((cb, Some(e))),
                            None => shared.fail("no compute encoder"),
                        }
                    }
                }
                BarrierKind::Scope | BarrierKind::Concurrent => {
                    if let Some((_, Some(enc))) = &self.open {
                        enc.memoryBarrierWithScope(MTLBarrierScope::Buffers);
                    }
                }
            },
            Cmd::Commit { fence } => self.commit(shared, fence, false),
            Cmd::MakeRender { desc, reply } => {
                // Its stages may still be converting: made when they are, so
                // this thread (and the ring) never waits for them.
                if self.pending.contains(&desc.first)
                    || self.pending.contains(&desc.fragment)
                    || self.pending.contains(&desc.gs)
                {
                    self.parked.push((desc, reply));
                } else {
                    self.make_render(&desc, reply);
                }
            }
            Cmd::AfterD3D => match crate::spy::latest() {
                Some((_, event, value)) => {
                    let Some(cb) = self.open_buffer(shared) else {
                        return;
                    };
                    // SAFETY: D3DMetal's event, live while its queue is.
                    let event = unsafe { &*(event as *const ProtocolObject<dyn MTLEvent>) };
                    cb.encodeWaitForEvent_value(event, value);
                }
                None => AFTER_UNKNOWN.store(true, Ordering::Relaxed),
            },
            Cmd::MakeSamplers {
                samplers,
                table,
                reply,
            } => {
                // SAFETY: the PE side names a table of one entry per sampler.
                let made = unsafe { self.samplers.table(&self.device, samplers, table) };
                if let Err(e) = &made {
                    static LOGGED: std::sync::atomic::AtomicU32 = std::sync::atomic::AtomicU32::new(0);
                    if LOGGED.fetch_add(1, Ordering::Relaxed) < 8 {
                        eprintln!("victory-metal: a static sampler table not made: {e}");
                    }
                }
                if reply != 0 {
                    // SAFETY: the PE side names 8 bytes of its memory for the answer.
                    unsafe { (reply as *mut u64).write_volatile(if made.is_ok() { 1 } else { 2 }) };
                }
            }
            Cmd::MakeDepthStencil { id, desc, reply } => {
                let made = self.depth.make(&self.device, id, &desc);
                if let Err(e) = &made {
                    static LOGGED: std::sync::atomic::AtomicU32 = std::sync::atomic::AtomicU32::new(0);
                    if LOGGED.fetch_add(1, Ordering::Relaxed) < 8 {
                        eprintln!("victory-metal: depth and stencil state {id} not made: {e}");
                    }
                }
                if reply != 0 {
                    // SAFETY: the PE side names 8 bytes of its memory for the answer.
                    unsafe { (reply as *mut u64).write_volatile(if made.is_ok() { 1 } else { 2 }) };
                }
            }
            Cmd::BeforeD3D { fence, reply } => {
                self.commit(shared, fence, true);
                let queued = match crate::spy::latest() {
                    Some((queue, _, _)) => {
                        let event: &ProtocolObject<dyn MTLEvent> =
                            ProtocolObject::from_ref(&*self.event);
                        // SAFETY: D3DMetal's live Metal 4 queue and our event.
                        unsafe {
                            crate::spy::queue_wait(
                                queue,
                                event as *const _ as *mut std::ffi::c_void,
                                fence,
                            )
                        };
                        true
                    }
                    None => false,
                };
                if reply != 0 {
                    // SAFETY: the PE side names 8 bytes of its memory for the answer.
                    unsafe { (reply as *mut u64).write_volatile(if queued { 1 } else { 2 }) };
                }
            }
        }
    }
}

const _: () = assert!(std::mem::size_of::<Header>() <= RING_OFFSET);

/// The kernel for title copies a blit cannot do (offsets or length not
/// 4-byte multiples): one byte a thread, `len` bytes from `src + s` to
/// `dst + d` (offsets as 64-bit values; copies under 4 GiB).
const BYTE_COPY: &str = r#"
#include <metal_stdlib>
using namespace metal;
struct Copy { ulong src; ulong dst; ulong len; };
kernel void victory_copy_bytes(device const uchar *src [[buffer(0)]],
                               device uchar *dst [[buffer(1)]],
                               constant Copy &c [[buffer(2)]],
                               uint i [[thread_position_in_grid]]) {
    if (ulong(i) < c.len) {
        dst[c.dst + i] = src[c.src + i];
    }
}
"#;

/// Converts `job`'s DXIL and makes its compute pipeline.
fn make_compute(device: &ProtocolObject<dyn MTLDevice>, job: &Job) -> Result<Made, String> {
    let request = crate::cache::Request {
        dxil: &job.dxil,
        stage: job.stage,
        flags: job.flags,
        params: &job.params,
        samplers: &job.samplers,
        inputs: &job.inputs,
        emulation: job.emulation,
    };
    let converted = crate::cache::convert(&request, || {
        crate::msc::convert(
            &job.dxil,
            job.stage,
            job.flags,
            root_params(&job.params),
            &job.samplers,
            &job.inputs,
            job.emulation,
        )
    })?;
    let lib = device
        .newLibraryWithData_error(&DispatchData::from_bytes(&converted.metallib))
        .map_err(|e| format!("converted metallib: {}", e.localizedDescription()))?;
    let f = lib
        .newFunctionWithName(&NSString::from_str(crate::msc::ENTRY))
        .ok_or("no victory_main in the converted metallib")?;
    if job.stage != victory_metal_proto::STAGE_COMPUTE {
        // A vertex stage's stage-in function, made from its own library.
        let stage_in = converted.stage_in.and_then(|bytes| {
            let lib = device
                .newLibraryWithData_error(&DispatchData::from_bytes(&bytes))
                .ok()?;
            let name = lib.functionNames().firstObject()?;
            lib.newFunctionWithName(&name)
        });
        return Ok(Made::Function(crate::render::Stage {
            function: f,
            stage_in,
            library: job.emulation.then_some(lib),
            emulation: converted.emulation,
            threads: converted.threads,
        }));
    }
    device
        .newComputePipelineStateWithFunction_error(&f)
        .map(|p| Made::Pipeline(p, converted.threads))
        .map_err(|e| format!("pipeline: {}", e.localizedDescription()))
}

/// A mesh draw's `(object, mesh)` threads a group. `mesh` all 0 asks for the
/// pipeline's own (`pipeline`, from the converter's reflection; `None`: not
/// known, no draw); `object` all 0 is one thread, as for a pipeline without
/// an object (amplification) stage, where Metal ignores it.
pub(crate) fn mesh_sizes(object: [u32; 3], mesh: [u32; 3], pipeline: Option<[u32; 3]>) -> Option<([u32; 3], [u32; 3])> {
    let mesh = if mesh == [0; 3] { pipeline? } else { mesh };
    let object = if object == [0; 3] { [1; 3] } else { object };
    Some((object, mesh))
}

unsafe extern "C" {
    fn mach_vm_region_recurse(
        task: u32,
        address: *mut u64,
        size: *mut u64,
        depth: *mut u32,
        info: *mut i32,
        count: *mut u32,
    ) -> i32;
}

/// What the Mac side's memory map says about `[addr, addr + len)`: whether it
/// is mapped all through and how (the first gap or a range without read and
/// write), for the log when Metal refuses a buffer over it.
fn describe_range(addr: u64, len: u64) -> String {
    let end = addr + len;
    let mut at = addr;
    let (mut mapped, mut parts, mut bad) = (0u64, 0u32, None);
    while at < end {
        let (mut a, mut size, mut depth) = (at, 0u64, 0u32);
        // vm_region_submap_info_data_64_t is 19 words; its protection is word 2.
        let mut info = [0i32; 24];
        let mut count = 19u32;
        // SAFETY: a documented Mach call on this task, with a buffer big enough for its info.
        let kr = unsafe {
            mach_vm_region_recurse(
                mach_task_self_,
                &mut a,
                &mut size,
                &mut depth,
                info.as_mut_ptr(),
                &mut count,
            )
        };
        if kr != 0 || a >= end {
            return format!("gap from {at:#x} ({mapped:#x} mapped in {parts} parts)");
        }
        if a > at {
            return format!("gap {at:#x}..{a:#x} ({mapped:#x} mapped in {parts} parts)");
        }
        // vm_region_submap_info_64: protection, max_protection, inheritance, ...
        let (prot, max) = (info[0], info[1]);
        if (prot & 3 != 3 || max & 3 != 3) && bad.is_none() {
            bad = Some((a, prot, max));
        }
        mapped += size.min(end - a);
        parts += 1;
        at = a + size;
    }
    match bad {
        Some((a, prot, max)) => format!(
            "mapped in {parts} parts, but {a:#x} has protection {prot:#x}, maximum {max:#x}"
        ),
        None => format!("fully mapped read-write in {parts} parts"),
    }
}

#[cfg(test)]
mod mesh_size_tests {
    use super::mesh_sizes;

    #[test]
    fn zero_mesh_threads_are_the_pipelines() {
        assert_eq!(mesh_sizes([0; 3], [0; 3], Some([128, 1, 1])), Some(([1, 1, 1], [128, 1, 1])));
        assert_eq!(mesh_sizes([0; 3], [0; 3], None), None);
    }

    #[test]
    fn sizes_asked_for_win() {
        assert_eq!(mesh_sizes([32, 1, 1], [64, 1, 1], Some([128, 1, 1])), Some(([32, 1, 1], [64, 1, 1])));
        assert_eq!(mesh_sizes([0; 3], [8, 4, 2], None), Some(([1, 1, 1], [8, 4, 2])));
    }
}
