//! The command ring between `victory.exe` (a PE under Wine) and
//! `victory-metal-host` (our x86_64 Mac dylib, loaded into the same Wine
//! process with `DYLD_INSERT_LIBRARIES`); see `docs/metal/`.
//!
//! Both sides share one process, so the ring is ordinary memory the PE side
//! allocates: a [`Header`] page followed by the ring bytes. The PE side writes
//! commands and moves `head`; the Mac side executes them with Metal and
//! moves `tail`. Completion is a fence value the Mac side stores in
//! `completed`, so the PE side waits without any Wine call. No call ever
//! crosses between the Win64 and SysV ABIs.
//!
//! Commands are 8-byte aligned records, `[op: u32][size: u32][payload]`,
//! `size` counting the whole record. A record never wraps: when it does not
//! fit before the end of the ring, an [`Op::Wrap`] record fills the rest and
//! sends the reader back to the start (the ring size and every record are
//! multiples of 8, so a wrap record always fits).
//!
//! Title memory is shared, not copied: [`Cmd::MakeBuffer`] wraps a title
//! range in a `newBufferWithBytesNoCopy` buffer (M0 showed this is coherent
//! over Wine's private memory and section views).

use std::sync::atomic::{AtomicU32, AtomicU64, Ordering};

pub mod native;
pub mod registry;

#[cfg(windows)]
mod client;
pub mod texel;
#[cfg(windows)]
pub use client::Client;

/// `"VICTMTL1"`.
pub const MAGIC: u64 = 0x5649_4354_4d54_4c31;
/// Changes with any change to the layout or the commands.
pub const VERSION: u32 = 17;
/// Where the ring starts, from the header.
pub const RING_OFFSET: usize = 4096;
/// The ring's default size.
pub const RING_BYTES: usize = 64 << 20;
/// The environment variable naming the file the PE side writes the
/// header's address to (a Unix path; Wine passes the environment through).
pub const BOX_ENV: &str = "VICTORY_METAL_BOX";

/// The page at the start of the shared memory.
#[repr(C)]
pub struct Header {
    /// [`MAGIC`], written last by the PE side.
    pub magic: AtomicU64,
    /// [`VERSION`].
    pub version: u32,
    /// The ring's size in bytes, a multiple of 8.
    pub ring_bytes: u32,
    /// Bytes the PE side has written, ever (wraps included).
    pub head: AtomicU64,
    /// Bytes the Mac side has consumed, ever.
    pub tail: AtomicU64,
    /// The highest fence whose GPU work completed.
    pub completed: AtomicU64,
    /// The highest fence committed to the GPU.
    pub submitted: AtomicU64,
    /// Set to 1 by the Mac side once it serves the ring.
    pub alive: AtomicU32,
    /// Errors the Mac side met; the first one's text is in `error`.
    pub errors: AtomicU32,
    /// NUL-terminated.
    pub error: [u8; 256],
    /// The Metal device's name, NUL-terminated.
    pub device: [u8; 64],
    /// Texture identity (`VICTORY_METAL_TEXTURES=1`): the key of the host
    /// texture the PE side is making right now, 0 when none. The PE side
    /// sets it (after [`Header::texture_desc`]) and clears it around each
    /// creation, one at a time; the Mac side's texture hooks read it on the
    /// thread D3DMetal makes the `MTLTexture` on ([`Shared::texture_window`]).
    pub texture_key: AtomicU64,
    /// That texture's description: [`TextureDesc`]'s words.
    pub texture_desc: [AtomicU32; TextureDesc::WORDS],
    /// The `gpuResourceID` of the `MTLTexture` made for the window open
    /// now, written by the Mac side when it matched one (0: none yet). The
    /// Mac side keeps that texture under the key until
    /// [`Cmd::ForgetTexture`].
    pub texture_resource: AtomicU64,
    /// That texture's `MTLTextureType` plus 1 (0: not told).
    pub texture_type: AtomicU32,
}

/// What a [`Cmd::MakeTextureView`] makes.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub struct TextureView {
    pub view: u32,
    pub texture: u32,
    /// `MTLTextureType`.
    pub texture_type: u32,
    pub first_mip: u32,
    pub mips: u32,
    pub first_slice: u32,
    pub slices: u32,
}

/// A host texture's description, as D3D12 has it: what the Mac side checks
/// an `MTLTexture` made in a key window against.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct TextureDesc {
    /// `D3D12_RESOURCE_DIMENSION` (2 1D, 3 2D, 4 3D).
    pub dimension: u32,
    pub width: u32,
    pub height: u32,
    /// Depth for 3D textures, the array size for the others.
    pub depth_or_array: u32,
    pub mips: u32,
    /// The host's `DXGI_FORMAT`.
    pub format: u32,
    pub samples: u32,
    /// `D3D12_RESOURCE_FLAGS`.
    pub flags: u32,
}

impl TextureDesc {
    pub const WORDS: usize = 8;
    fn words(&self) -> [u32; Self::WORDS] {
        [
            self.dimension,
            self.width,
            self.height,
            self.depth_or_array,
            self.mips,
            self.format,
            self.samples,
            self.flags,
        ]
    }
    fn from_words(w: [u32; Self::WORDS]) -> TextureDesc {
        TextureDesc {
            dimension: w[0],
            width: w[1],
            height: w[2],
            depth_or_array: w[3],
            mips: w[4],
            format: w[5],
            samples: w[6],
            flags: w[7],
        }
    }
}

const _: () = assert!(std::mem::size_of::<Header>() <= RING_OFFSET);

/// Record kinds.
#[repr(u32)]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Op {
    /// Back to the start of the ring.
    Wrap = 0,
    MakeBuffer = 1,
    FreeBuffer = 2,
    MakeLibrary = 3,
    MakeCompute = 4,
    Dispatch = 5,
    Commit = 6,
    Barrier = 7,
    Resident = 8,
    MakeComputeDxil = 9,
    AfterD3D = 10,
    BeforeD3D = 11,
    MakeRender = 12,
    WriteValues = 13,
    CopyBuffers = 14,
    MakeSamplers = 15,
    MakeDepthStencil = 16,
    ClampIndirect = 17,
    DispatchIndirect = 18,
    MakeLibrarySource = 19,
    ClampIndirectRun = 20,
    ForgetTexture = 21,
    MakeTexture = 22,
    ReadTexture = 23,
    MakeRenderSource = 24,
    BeginPass = 25,
    EndPass = 26,
    RenderState = 27,
    Draw = 28,
    DrawIndirect = 29,
    DrawIndexed = 30,
    DrawIndexedIndirect = 31,
    DrawMesh = 32,
    DrawMeshIndirect = 33,
    MakeTextureView = 34,
    MakeBufferView = 35,
    UseTextures = 36,
}

impl Op {
    fn from_u32(v: u32) -> Option<Op> {
        Some(match v {
            0 => Op::Wrap,
            1 => Op::MakeBuffer,
            2 => Op::FreeBuffer,
            3 => Op::MakeLibrary,
            4 => Op::MakeCompute,
            5 => Op::Dispatch,
            6 => Op::Commit,
            7 => Op::Barrier,
            8 => Op::Resident,
            9 => Op::MakeComputeDxil,
            10 => Op::AfterD3D,
            11 => Op::BeforeD3D,
            12 => Op::MakeRender,
            13 => Op::WriteValues,
            14 => Op::CopyBuffers,
            15 => Op::MakeSamplers,
            16 => Op::MakeDepthStencil,
            17 => Op::ClampIndirect,
            18 => Op::DispatchIndirect,
            19 => Op::MakeLibrarySource,
            20 => Op::ClampIndirectRun,
            21 => Op::ForgetTexture,
            22 => Op::MakeTexture,
            23 => Op::ReadTexture,
            24 => Op::MakeRenderSource,
            25 => Op::BeginPass,
            26 => Op::EndPass,
            27 => Op::RenderState,
            28 => Op::Draw,
            29 => Op::DrawIndirect,
            30 => Op::DrawIndexed,
            31 => Op::DrawIndexedIndirect,
            32 => Op::DrawMesh,
            33 => Op::DrawMeshIndirect,
            34 => Op::MakeTextureView,
            35 => Op::MakeBufferView,
            36 => Op::UseTextures,
            _ => return None,
        })
    }
}

/// [`Record::make_buffer_lift`]'s reply word while the PE side waits, and
/// once the Mac side took it to lift the watch.
pub const LIFT_WAITING: u64 = u64::MAX;
pub const LIFT_TAKEN: u64 = u64::MAX - 1;

/// A buffer bound to a dispatch.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Binding {
    /// From [`Cmd::MakeBuffer`].
    pub buffer: u32,
    /// The argument table index (`[[buffer(n)]]`).
    pub index: u32,
    pub offset: u64,
}

/// A texture a draw or dispatch reaches through a descriptor table entry
/// (`Cmd::UseTextures`): a bridge texture id, and whether shaders write it
/// (an unordered access view) as well as read it.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct TextureUse {
    pub texture: u32,
    pub write: bool,
}

/// The textures of a [`Cmd::UseTextures`], as stored: 8 bytes each (the id,
/// then 1 for read or 3 for read and write).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct TextureUses<'a>(&'a [u8]);

impl<'a> TextureUses<'a> {
    pub fn len(&self) -> usize {
        self.0.len() / 8
    }
    pub fn is_empty(&self) -> bool {
        self.0.is_empty()
    }
    pub fn iter(&self) -> impl Iterator<Item = TextureUse> + 'a {
        self.0.as_chunks::<8>().0.iter().map(|c| TextureUse {
            texture: u32_at(c, 0),
            write: u32_at(c, 4) & 2 != 0,
        })
    }
}

/// A root parameter of a DXIL shader's root signature, as D3D12 describes
/// it (version 1.1; VIctory's host root signatures use no tables).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct RootParam {
    /// D3D12's type: 1 constants, 2 CBV, 3 SRV, 4 UAV.
    pub kind: u32,
    pub register: u32,
    pub space: u32,
    /// Constants: their count of dwords; descriptors: their flags.
    pub value: u32,
    pub visibility: u32,
}

impl RootParam {
    pub const CONSTANTS: u32 = 1;
    pub const CBV: u32 = 2;
    pub const SRV: u32 = 3;
    pub const UAV: u32 = 4;
}

/// A root signature's top-level argument buffer, as Metal Shader Converter
/// lays it out (checked against `IRRootSignatureGetResourceLocations` in
/// `victory-metal-host`): each parameter in order, constants 4-byte aligned
/// and 4 bytes a dword, a root view 8 bytes 8-byte aligned; with any static
/// sampler, one 8-byte pointer to the sampler table after them, 8-byte
/// aligned.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct TopLevel {
    /// Each parameter's offset.
    pub offsets: Vec<u32>,
    /// The static-sampler table pointer's offset, if there are any.
    pub samplers: Option<u32>,
    /// Bytes in all, a multiple of 8.
    pub size: u32,
}

impl TopLevel {
    /// [`TopLevel::new`]'s kind of a constants parameter.
    pub const CONSTANTS: u32 = RootParam::CONSTANTS;
    /// [`TopLevel::new`]'s kind of a root view (any of CBV, SRV, UAV).
    pub const VIEW: u32 = RootParam::SRV;
    /// The layout of parameters `params` (their [`RootParam`] kind, and for
    /// constants their dword count), with or without static samplers.
    pub fn new(params: impl IntoIterator<Item = (u32, u32)>, static_samplers: bool) -> TopLevel {
        let mut end = 0u32;
        let offsets = params
            .into_iter()
            .map(|(kind, dwords)| {
                if kind == RootParam::CONSTANTS {
                    let at = end.next_multiple_of(4);
                    end = at + 4 * dwords;
                    at
                } else {
                    let at = end.next_multiple_of(8);
                    end = at + 8;
                    at
                }
            })
            .collect();
        let samplers = static_samplers.then(|| {
            let at = end.next_multiple_of(8);
            end = at + 8;
            at
        });
        TopLevel {
            offsets,
            samplers,
            size: end.next_multiple_of(8),
        }
    }
}

/// A decoded record.
#[derive(Debug, PartialEq)]
pub enum Cmd<'a> {
    /// Wrap `len` bytes at `addr` (title memory) as buffer `id`, without a
    /// copy. When `reply` is not 0, the buffer's GPU address (`u64`, 0 when it
    /// could not be made) is stored there, PE memory, before `tail` passes the
    /// record: argument buffers and heap entries the PE side writes need it.
    MakeBuffer {
        id: u32,
        addr: u64,
        len: u64,
        reply: u64,
        /// The PE side waits for the answer, and nothing else can write the
        /// range meanwhile (a fresh commit, before the title has it): the
        /// Mac side may lift Wine's write watch over it for a moment if
        /// Metal refuses the range as it is (`victory_metal_host::lift`).
        lift: bool,
    },
    FreeBuffer {
        id: u32,
    },
    /// Title texture `id` went (texture identity, `VICTORY_METAL_TEXTURES=1`):
    /// the Mac side lets go of the `MTLTexture` it kept for it.
    ForgetTexture {
        id: u32,
    },
    /// Bridge texture `view`: a view of bridge texture `texture` in its own
    /// pixel format, of `MTLTextureType` `texture_type`, mips from
    /// `first_mip` for `mips`, slices from `first_slice` for `slices`. Its
    /// `gpuResourceID` (0 if Metal refused it) is written at `reply`, 8
    /// bytes of PE memory. Let go of with [`Cmd::ForgetTexture`].
    MakeTextureView {
        view: u32,
        texture: u32,
        texture_type: u32,
        first_mip: u32,
        mips: u32,
        first_slice: u32,
        slices: u32,
        reply: u64,
    },
    /// Bridge texture `view`: a texture buffer view of `buffer` for typed
    /// buffer views (`texel::fold`): `format` is a `DXGI_FORMAT` (`texel::format`), the
    /// view's `elements` start at byte `offset` of the buffer (the Mac side
    /// rounds the start down to Metal's alignment and widens the view by the
    /// gap, in elements). Two words of PE memory at `reply` get the view's
    /// `gpuResourceID` (0 if Metal refused it) and the gap in elements. Let
    /// go of with [`Cmd::ForgetTexture`], or when `buffer` is freed.
    MakeBufferView {
        view: u32,
        buffer: u32,
        format: u32,
        elements: u32,
        offset: u64,
        reply: u64,
    },
    /// Declares bridge textures (title textures kept by the texture identity
    /// probe, their views, or `MakeTexture`'s) in use by the commands that
    /// follow in the open render pass or compute encoder (`useResource`):
    /// shaders reach a texture through a descriptor table entry's
    /// `gpuResourceID` only, so Metal must be told it is read (or written)
    /// there, as `Resident` does for buffers. A texture the Mac side does not
    /// know is skipped and counted. VERSION 17.
    UseTextures {
        textures: TextureUses<'a>,
    },
    /// A metallib, carried in the ring.
    MakeLibrary {
        id: u32,
        bytes: &'a [u8],
    },
    /// A compute pipeline from `library`'s function `name`.
    MakeCompute {
        id: u32,
        library: u32,
        name: &'a str,
    },
    /// `bytes` are bound with `setBytes` at `bytes_index` (when not empty).
    Dispatch {
        pipeline: u32,
        groups: [u32; 3],
        threads: [u32; 3],
        buffers: Bindings<'a>,
        bytes_index: u32,
        bytes: &'a [u8],
    },
    /// Ends the work so far; `completed` reaches `fence` when the GPU is done.
    Commit {
        fence: u64,
    },
    /// Orders buffer memory accesses before it against those after it, within
    /// the open command buffer (D3D12's UAV and aliasing barriers). Metal
    /// tracks hazards per buffer object, not per page, so dispatches through
    /// buffers that overlap without being the same need this.
    Barrier,
    /// Adds buffer `id` to (or, `on` false, removes it from) the buffers made
    /// resident in every encoder (`useResource`): buffers shaders reach only
    /// through argument buffers (the descriptor heap's entries) need it. With
    /// one canonical buffer per title mapping, the list stays short.
    Resident {
        id: u32,
        on: bool,
    },
    /// Compute pipeline `id` from DXIL, converted on the Mac side by Metal
    /// Shader Converter (macOS 26, Apple9; entry point `victory_main`) with
    /// this root signature (`params`: 20 bytes each, `samplers`: D3D12's
    /// static sampler descriptions, 52 bytes each). `reply` (PE memory, 0:
    /// none) gets 1 when it is made, 2 when not. `stage` is Metal Shader
    /// Converter's (`IRShaderStage`): compute (8) makes pipeline `id`; a
    /// graphics stage (vertex 1, fragment 2, mesh 5, amplification 6) is
    /// converted and made a Metal function, which render pipelines use.
    /// A vertex stage with `inputs` (the pipeline's input layout) is
    /// converted with a separate stage-in function made from them, which
    /// fetches the vertex buffers.
    MakeComputeDxil {
        id: u32,
        stage: u32,
        flags: u32,
        params: &'a [u8],
        samplers: &'a [u8],
        inputs: Inputs<'a>,
        dxil: &'a [u8],
        reply: u64,
    },
    /// The work after this waits on the GPU for everything D3DMetal has
    /// committed so far (its latest event signal; DECISIONS D10).
    AfterD3D,
    /// Commits the work so far as `fence` (as [`Cmd::Commit`]) and makes
    /// D3DMetal's queue wait for it before its next commit. `reply` (PE
    /// memory) gets 1 once that wait is queued, 2 when no D3DMetal queue is
    /// known: the PE side submits to D3D12 only after the answer.
    BeforeD3D {
        fence: u64,
        reply: u64,
    },
    /// Render pipeline `desc.id`, from stage functions made before. `reply`
    /// (PE memory, 0: none) gets 1 when made, else a reason: 2 refused by
    /// Metal, 3 a format Metal has no match for, 4 an input layout whose
    /// vertex stage has no stage-in function (none sent, or Metal Shader
    /// Converter made none), 5 a geometry shader, 6 a stage function
    /// missing or refused.
    MakeRender {
        desc: Box<RenderDesc>,
        reply: u64,
    },
    /// A root signature's static sampler table: an `MTLSamplerState` (made
    /// for argument buffers, one per distinct description) for each of
    /// `samplers` (D3D12's static sampler descriptions, 52 bytes each), its
    /// Metal Shader Converter entry `{gpuResourceID, 0, MipLODBias's bits}`
    /// (24 bytes) written at `table` (PE memory) in their order, which is
    /// the converter's (BINDING_SYNC.md §8). `reply` (PE memory) then gets 1,
    /// or 2 when a sampler could not be made.
    MakeSamplers {
        samplers: &'a [u8],
        table: u64,
        reply: u64,
    },
    /// Depth and stencil state `id` (an `MTLDepthStencilState`) from `desc`,
    /// a [`DepthStencilDesc`]. `reply` (PE memory) then gets 1, or 2 when it
    /// could not be made.
    MakeDepthStencil {
        id: u32,
        desc: DepthStencilDesc,
        reply: u64,
    },
    /// Bottom-of-pipe value writes (D3D12.X's `WriteValueBottomOfPipe`,
    /// BINDING_SYNC §2.3): each value stored into its buffer by the GPU,
    /// after the work recorded before this in the same command buffer, in
    /// list order (a later write to the same bytes wins). Timestamps are not
    /// carried: the PE side writes those on the CPU once the fence passes.
    WriteValues {
        writes: ValueWrites<'a>,
    },
    /// Title copies (D3D12.X's buffer copies on title memory, BINDING_SYNC
    /// §2.3): each `len` bytes copied by the GPU from one buffer range to
    /// another, after the work recorded before this in the same command
    /// buffer, in list order. `overlapping` copies (the title's moves) go
    /// through a staging buffer. Offsets and lengths are 4-byte multiples.
    CopyBuffers {
        copies: BufferCopies<'a>,
    },
    /// The title's indirect records bounded on the GPU into `dest`, at the
    /// same stride, after the work before it (VIctory's clamp, done by a
    /// kernel of the Mac side): `records` of `kind` (0 draw, 1 indexed
    /// draw, 2 dispatch, 3 mesh dispatch) at `args`, `stride` bytes apart;
    /// with `count`, the records past the title's count are written empty,
    /// as Metal has no count buffer. Dispatches are held to `widest` groups
    /// in x. Offsets and the stride are 4-byte multiples.
    ClampIndirect {
        kind: u32,
        stride: u32,
        records: u32,
        widest: u32,
        args: Binding,
        count: Option<Binding>,
        dest: Binding,
    },
    /// [`Cmd::Dispatch`] with its group counts read by the GPU from
    /// `indirect` (three words, as [`Cmd::ClampIndirect`] writes them).
    DispatchIndirect {
        pipeline: u32,
        threads: [u32; 3],
        indirect: Binding,
        buffers: Bindings<'a>,
        bytes_index: u32,
        bytes: &'a [u8],
    },
    /// A run of indirect calls of one record each (the title's), clamped by
    /// one kernel as [`Cmd::ClampIndirect`] would clamp each, in order,
    /// against the same budget: for each call its record's kind (0 draw, 1
    /// indexed draw, 2 dispatch, 3 mesh dispatch) and where it and its
    /// clamped copy are.
    ClampIndirectRun {
        widest: u32,
        calls: IndirectCalls<'a>,
    },
    /// Texture `id`, 2D, private, as a render target and shader resource:
    /// DXGI `format`, a color or a depth one (the bridge's own, for tests
    /// until title textures have native identity, #29).
    MakeTexture {
        id: u32,
        format: u32,
        width: u32,
        height: u32,
    },
    /// Texture `texture`'s first mip copied into buffer `buffer` at
    /// `offset`, `bytes_per_row` apart, after the work before it.
    ReadTexture {
        texture: u32,
        buffer: u32,
        offset: u64,
        bytes_per_row: u32,
    },
    /// Render pipeline `id` from library `library`'s functions `vertex` (a
    /// mesh function if `mesh`) and `fragment` (Metal source,
    /// `MakeLibrarySource`), for color targets of DXGI `formats` and depth
    /// `depth` (0: none). For tests.
    MakeRenderSource {
        id: u32,
        library: u32,
        mesh: bool,
        formats: &'a [u8],
        depth: u32,
        vertex: &'a str,
        fragment: &'a str,
    },
    /// Ends the compute encoder and opens a render pass on `colors` and
    /// `depth` (docs/metal/RENDER_PATH.md: the pass plan's load and store
    /// actions, a clear before the first draw as the load action).
    BeginPass {
        colors: PassColors<'a>,
        depth: Option<PassDepth>,
    },
    /// Ends the render pass.
    EndPass,
    /// The render encoder's state before a draw: render pipeline
    /// `pipeline`, depth and stencil state `depth_stencil` (0: Metal's
    /// default), the rasterizer settings, viewport (x, y, width, height,
    /// min and max depth), scissor (x, y, width, height), stencil
    /// reference and blend color.
    RenderState(RenderState),
    /// A draw of `vertices` vertices and `instances` instances of
    /// `MTLPrimitiveType` `primitive`, its vertex stage's buffers bound,
    /// and Metal Shader Converter's draw arguments (`IRRuntimeDrawPrimitives`).
    Draw {
        primitive: u32,
        vertices: u32,
        instances: u32,
        first_vertex: u32,
        first_instance: u32,
        buffers: Bindings<'a>,
    },
    /// A draw whose arguments the GPU reads from `indirect`
    /// (`MTLDrawPrimitivesIndirectArguments`, as `ClampIndirect` writes
    /// them), bound as the converter's draw arguments too.
    DrawIndirect {
        primitive: u32,
        indirect: Binding,
        buffers: Bindings<'a>,
    },
    /// An indexed draw: `MTLIndexType` `index_type` (0 16-bit, 1 32-bit)
    /// indices from `indices`, D3D12's `DrawIndexedInstanced` counts, and
    /// the converter's indexed draw arguments (`IRRuntimeDrawIndexedPrimitives`).
    DrawIndexed {
        primitive: u32,
        index_type: u32,
        indices: Binding,
        counts: [u32; 3],
        base_vertex: i32,
        first_instance: u32,
        buffers: Bindings<'a>,
    },
    /// An indexed draw whose arguments the GPU reads from `indirect`
    /// (`MTLDrawIndexedPrimitivesIndirectArguments`, as the clamp writes
    /// them), bound as the converter's draw arguments too.
    DrawIndexedIndirect {
        primitive: u32,
        index_type: u32,
        indices: Binding,
        indirect: Binding,
        buffers: Bindings<'a>,
    },
    /// A mesh dispatch of `groups` threadgroups, `object` and `mesh` threads
    /// a group, the buffers bound to both the object and mesh stages.
    DrawMesh {
        groups: [u32; 3],
        object: [u32; 3],
        mesh: [u32; 3],
        buffers: Bindings<'a>,
    },
    /// A mesh dispatch whose group counts the GPU reads from `indirect`.
    DrawMeshIndirect {
        indirect: Binding,
        object: [u32; 3],
        mesh: [u32; 3],
        buffers: Bindings<'a>,
    },
    /// Library `id` from Metal source, compiled by Metal at run time (no
    /// toolchain), for [`Cmd::MakeCompute`].
    MakeLibrarySource {
        id: u32,
        source: &'a str,
    },
}

/// A color target of a [`Cmd::BeginPass`]: `load` 0 load, 1 clear, 2
/// don't care; `store` 0 store, 1 don't care.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct PassColor {
    pub texture: u32,
    pub load: u32,
    pub store: u32,
    pub clear: [f32; 4],
}

/// The color targets of a [`Cmd::BeginPass`], as stored: 32 bytes each.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct PassColors<'a>(&'a [u8]);

impl<'a> PassColors<'a> {
    pub fn len(&self) -> usize {
        self.0.len() / 32
    }
    pub fn is_empty(&self) -> bool {
        self.0.is_empty()
    }
    pub fn iter(&self) -> impl Iterator<Item = PassColor> + 'a {
        self.0.as_chunks::<32>().0.iter().map(|c| PassColor {
            texture: u32_at(c, 0),
            load: u32_at(c, 4),
            store: u32_at(c, 8),
            clear: std::array::from_fn(|k| f32::from_bits(u32_at(c, 12 + 4 * k))),
        })
    }
}

/// The depth and stencil target of a [`Cmd::BeginPass`], with the loads
/// and stores of [`PassColor`].
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct PassDepth {
    pub texture: u32,
    pub load: u32,
    pub store: u32,
    pub clear: f32,
    pub stencil_load: u32,
    pub stencil_clear: u32,
}

/// [`Cmd::RenderState`]'s contents.
#[derive(Clone, Copy, Debug, PartialEq, Default)]
pub struct RenderState {
    pub pipeline: u32,
    pub depth_stencil: u32,
    pub raster: Raster,
    pub viewport: [f32; 6],
    pub scissor: [u32; 4],
    pub stencil_ref: u32,
    pub blend: [f32; 4],
}

/// One call of a [`Cmd::ClampIndirectRun`]; the bindings' `index` is not
/// used.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct IndirectCall {
    pub kind: u32,
    pub args: Binding,
    pub dest: Binding,
}

/// The calls of a [`Cmd::ClampIndirectRun`], as stored: 32 bytes each.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct IndirectCalls<'a>(&'a [u8]);

impl<'a> IndirectCalls<'a> {
    pub fn len(&self) -> usize {
        self.0.len() / 32
    }
    pub fn is_empty(&self) -> bool {
        self.0.is_empty()
    }
    pub fn iter(&self) -> impl Iterator<Item = IndirectCall> + 'a {
        self.0.as_chunks::<32>().0.iter().map(|c| IndirectCall {
            kind: u32_at(c, 0),
            args: Binding { buffer: u32_at(c, 4), index: 0, offset: u64_at(c, 16) },
            dest: Binding { buffer: u32_at(c, 8), index: 0, offset: u64_at(c, 24) },
        })
    }
}

/// One copy of a [`Cmd::CopyBuffers`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct BufferCopy {
    pub src: u32,
    pub dst: u32,
    pub src_offset: u64,
    pub dst_offset: u64,
    pub len: u64,
    /// The ranges may overlap (`memmove`).
    pub overlapping: bool,
}

/// The copies of a [`Cmd::CopyBuffers`], as stored: 40 bytes each.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct BufferCopies<'a>(&'a [u8]);

impl<'a> BufferCopies<'a> {
    pub fn len(&self) -> usize {
        self.0.len() / 40
    }
    pub fn is_empty(&self) -> bool {
        self.0.is_empty()
    }
    pub fn iter(&self) -> impl Iterator<Item = BufferCopy> + 'a {
        self.0.as_chunks::<40>().0.iter().map(|c| BufferCopy {
            src: u32_at(c, 0),
            dst: u32_at(c, 4),
            src_offset: u64_at(c, 8),
            dst_offset: u64_at(c, 16),
            len: u64_at(c, 24),
            overlapping: u32_at(c, 32) & 1 != 0,
        })
    }
}

/// One value a [`Cmd::WriteValues`] stores: `bytes` (4 or 8) of `value`
/// (little-endian, the low ones for 4) at `offset` in buffer `buffer`
/// (from [`Cmd::MakeBuffer`]). The offset is 4-byte aligned (the title's
/// `WriteValueBottomOfPipe` addresses are).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ValueWrite {
    pub buffer: u32,
    pub bytes: u32,
    pub offset: u64,
    pub value: u64,
}

/// The writes of a [`Cmd::WriteValues`], as stored: 24 bytes each.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ValueWrites<'a>(&'a [u8]);

impl<'a> ValueWrites<'a> {
    pub fn len(&self) -> usize {
        self.0.len() / 24
    }
    pub fn is_empty(&self) -> bool {
        self.0.is_empty()
    }
    pub fn iter(&self) -> impl Iterator<Item = ValueWrite> + 'a {
        self.0.as_chunks::<24>().0.iter().map(|c| ValueWrite {
            buffer: u32_at(c, 0),
            bytes: u32_at(c, 4),
            offset: u64_at(c, 8),
            value: u64_at(c, 16),
        })
    }
}

/// A `D3D12_DEPTH_STENCIL_DESC` in D3D12's values, as [`Cmd::MakeDepthStencil`]
/// carries it: depth enable, depth write mask, depth function, stencil
/// enable, stencil read mask, stencil write mask, then the front face's
/// fail, depth fail and pass operations and function, then the back face's.
/// The PE side clears what the depth format has no room for.
pub type DepthStencilDesc = [u32; 14];

/// A graphics pipeline's rasterizer state as a render encoder's settings,
/// in Metal's values: what a native render pass sets before a draw.
#[derive(Clone, Copy, Debug, PartialEq, Default)]
pub struct Raster {
    /// `MTLTriangleFillMode`: 0 fill, 1 lines.
    pub fill: u32,
    /// `MTLCullMode`: 0 none, 1 front, 2 back.
    pub cull: u32,
    /// `MTLWinding`: 0 clockwise, 1 counterclockwise (front facing).
    pub winding: u32,
    /// `MTLDepthClipMode`: 0 clip, 1 clamp.
    pub clip: u32,
    /// `setDepthBias:slopeScale:clamp:`.
    pub bias: f32,
    pub slope: f32,
    pub clamp: f32,
}

/// A render pipeline's description, in D3D12's terms (the Mac side maps
/// them to Metal's): what [`Cmd::MakeRender`] carries.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Default)]
pub struct RenderDesc {
    pub id: u32,
    /// A mesh pipeline (`first` is the mesh function) or a vertex one.
    pub mesh: bool,
    /// Stage functions from [`Cmd::MakeComputeDxil`] (by their ids); 0: none.
    pub first: u32,
    pub fragment: u32,
    pub targets: u32,
    /// DXGI formats of the render targets.
    pub formats: [u32; 8],
    /// Per target: enable, src, dest, op, src alpha, dest alpha, op alpha,
    /// write mask (D3D12's values).
    pub blend: [[u32; 8]; 8],
    /// DXGI depth (and stencil) format; 0: none.
    pub depth: u32,
    pub samples: u32,
    /// D3D12's primitive topology type (1 points, 2 lines, 3 triangles).
    pub topology: u32,
    /// The pipeline has an input layout (vertex buffers through the vertex
    /// stage's stage-in function, [`Cmd::MakeComputeDxil`]'s `inputs`) or a
    /// geometry shader, which the native path does not take yet.
    pub inputs: bool,
    pub geometry: bool,
    /// With `geometry`: the geometry stage's function id (`first` is the
    /// vertex stage converted with [`FLAG_EMULATION`]).
    pub gs: u32,
}

const RENDER_WORDS: usize = 9 + 8 + 64 + 3;

/// Metal Shader Converter's compute stage (`IRShaderStageCompute`).
pub const STAGE_COMPUTE: u32 = 8;
/// Metal Shader Converter's vertex stage (`IRShaderStageVertex`).
pub const STAGE_VERTEX: u32 = 1;
/// Metal Shader Converter's geometry stage (`IRShaderStageGeometry`).
pub const STAGE_GEOMETRY: u32 = 7;
/// Metal Shader Converter's mesh stage (`IRShaderStageMesh`).
pub const STAGE_MESH: u32 = 5;
/// Metal Shader Converter's amplification stage (`IRShaderStageAmplification`).
pub const STAGE_AMPLIFICATION: u32 = 6;
/// A `flags` bit of [`Cmd::MakeComputeDxil`]: convert with geometry and
/// tessellation emulation on (a vertex stage becomes an object function, a
/// geometry stage a mesh function). Not passed on to the root signature.
pub const FLAG_EMULATION: u32 = 1 << 31;
/// The most input elements an input layout has (D3D12's and Metal Shader
/// Converter's `IRInputLayoutDescriptor1`).
pub const MAX_INPUTS: usize = 31;

/// One element of a pipeline's input layout, in D3D12's terms
/// (`D3D12_INPUT_ELEMENT_DESC`, which Metal Shader Converter's
/// `IRInputElementDescriptor1` follows).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct InputElement<'a> {
    pub name: &'a str,
    pub index: u32,
    /// DXGI format (Metal Shader Converter's `IRFormat` has its numbers).
    pub format: u32,
    pub slot: u32,
    /// The byte offset in its vertex buffer, worked out (never D3D12's
    /// `D3D12_APPEND_ALIGNED_ELEMENT`).
    pub offset: u32,
    pub step_rate: u32,
    /// 0 per vertex, 1 per instance.
    pub class: u32,
}

/// The input elements of a [`Cmd::MakeComputeDxil`], as stored: 24 bytes
/// each, and their names, each ended by a 0.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Default)]
pub struct Inputs<'a> {
    elements: &'a [u8],
    names: &'a [u8],
}

impl<'a> Inputs<'a> {
    pub fn len(&self) -> usize {
        self.elements.len() / 24
    }
    pub fn is_empty(&self) -> bool {
        self.elements.is_empty()
    }
    pub fn iter(&self) -> impl Iterator<Item = InputElement<'a>> + 'a {
        let mut names = self.names.split(|&b| b == 0);
        self.elements.as_chunks::<24>().0.iter().map(move |c| {
            let name = names.next().unwrap_or_default();
            InputElement {
                name: std::str::from_utf8(name).unwrap_or_default(),
                index: u32_at(c, 0),
                format: u32_at(c, 4),
                slot: u32_at(c, 8),
                offset: u32_at(c, 12),
                step_rate: u32_at(c, 16),
                class: u32_at(c, 20),
            }
        })
    }
}

/// The root parameters of a [`Cmd::MakeComputeDxil`], as stored.
pub fn root_params(b: &[u8]) -> impl Iterator<Item = RootParam> + '_ {
    b.as_chunks::<20>().0.iter().map(|c| RootParam {
        kind: u32_at(c, 0),
        register: u32_at(c, 4),
        space: u32_at(c, 8),
        value: u32_at(c, 12),
        visibility: u32_at(c, 16),
    })
}

/// The bindings of a [`Cmd::Dispatch`], as stored.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Bindings<'a>(&'a [u8]);

impl<'a> Bindings<'a> {
    pub fn len(&self) -> usize {
        self.0.len() / 16
    }
    pub fn is_empty(&self) -> bool {
        self.0.is_empty()
    }
    pub fn iter(&self) -> impl Iterator<Item = Binding> + 'a {
        self.0.as_chunks::<16>().0.iter().map(|c| Binding {
            buffer: u32_at(c, 0),
            index: u32_at(c, 4),
            offset: u64_at(c, 8),
        })
    }
}

fn u32_at(b: &[u8], at: usize) -> u32 {
    u32::from_le_bytes(b[at..at + 4].try_into().unwrap())
}
fn u64_at(b: &[u8], at: usize) -> u64 {
    u64::from_le_bytes(b[at..at + 8].try_into().unwrap())
}

const fn align8(n: usize) -> usize {
    (n + 7) & !7
}

/// One command, encoded (without the 8-byte record header).
pub struct Record {
    op: u32,
    bytes: Vec<u8>,
}

impl Record {
    fn new(op: Op) -> Record {
        Record {
            op: op as u32,
            bytes: Vec::with_capacity(64),
        }
    }
    fn u32(mut self, v: u32) -> Self {
        self.bytes.extend_from_slice(&v.to_le_bytes());
        self
    }
    fn u64(mut self, v: u64) -> Self {
        self.bytes.extend_from_slice(&v.to_le_bytes());
        self
    }
    fn raw(mut self, v: &[u8]) -> Self {
        self.bytes.extend_from_slice(v);
        self
    }
    /// For tallies: 0 dispatch, 1 indirect dispatch, 2 buffer copies, 3
    /// value writes, 4 barrier, 5 indirect clamp run; `None` for others.
    pub fn kind_index(&self) -> Option<usize> {
        Some(match Op::from_u32(self.op)? {
            Op::Dispatch => 0,
            Op::DispatchIndirect => 1,
            Op::CopyBuffers => 2,
            Op::WriteValues => 3,
            Op::Barrier => 4,
            Op::ClampIndirectRun => 5,
            _ => return None,
        })
    }

    /// The record's full size, header and padding included.
    pub fn size(&self) -> usize {
        8 + align8(self.bytes.len())
    }
    /// The record as the ring holds it (header and padding), for tests.
    #[cfg(test)]
    pub(crate) fn encoded(&self) -> Vec<u8> {
        let mut v = Vec::with_capacity(self.size());
        v.extend_from_slice(&self.op.to_le_bytes());
        v.extend_from_slice(&(self.size() as u32).to_le_bytes());
        v.extend_from_slice(&self.bytes);
        v.resize(self.size(), 0);
        v
    }

    /// The record as the ring holds it (header, payload, padding): what
    /// `VICTORY_METAL_DUMP` writes and [`decode`] reads back.
    pub fn to_bytes(&self) -> Vec<u8> {
        let mut out = Vec::with_capacity(self.size());
        out.extend_from_slice(&self.op.to_le_bytes());
        out.extend_from_slice(&(self.size() as u32).to_le_bytes());
        out.extend_from_slice(&self.bytes);
        out.resize(self.size(), 0);
        out
    }

    pub fn make_buffer(id: u32, addr: u64, len: u64) -> Record {
        Record::make_buffer_reply(id, addr, len, 0)
    }
    pub fn make_buffer_reply(id: u32, addr: u64, len: u64, reply: u64) -> Record {
        Record::make_buffer_with(id, addr, len, reply, false)
    }
    /// [`Cmd::MakeBuffer`] with `lift` set: only for a fresh commit the PE
    /// side waits on. `reply` must hold [`LIFT_WAITING`] when pushed: the
    /// Mac side lifts only if it takes that word from it ([`LIFT_TAKEN`]),
    /// and the PE side that stops waiting takes it back (0) first.
    pub fn make_buffer_lift(id: u32, addr: u64, len: u64, reply: u64) -> Record {
        Record::make_buffer_with(id, addr, len, reply, true)
    }
    fn make_buffer_with(id: u32, addr: u64, len: u64, reply: u64, lift: bool) -> Record {
        Record::new(Op::MakeBuffer)
            .u32(id)
            .u32(u32::from(lift))
            .u64(addr)
            .u64(len)
            .u64(reply)
    }
    pub fn make_compute_dxil(
        id: u32,
        flags: u32,
        params: &[RootParam],
        samplers: &[[u32; 13]],
        dxil: &[u8],
        reply: u64,
    ) -> Record {
        Record::make_stage_dxil(id, STAGE_COMPUTE, flags, params, samplers, dxil, reply)
    }
    /// As [`Record::make_compute_dxil`], for any `IRShaderStage`.
    pub fn make_stage_dxil(
        id: u32,
        stage: u32,
        flags: u32,
        params: &[RootParam],
        samplers: &[[u32; 13]],
        dxil: &[u8],
        reply: u64,
    ) -> Record {
        Record::stage_dxil(id, stage, flags, params, samplers, &[], dxil, reply)
    }
    /// A vertex stage with its pipeline's input layout (at most
    /// [`MAX_INPUTS`] elements; names without a 0 byte).
    pub fn make_vertex_dxil(
        id: u32,
        flags: u32,
        params: &[RootParam],
        samplers: &[[u32; 13]],
        inputs: &[InputElement<'_>],
        dxil: &[u8],
        reply: u64,
    ) -> Record {
        Record::stage_dxil(
            id,
            STAGE_VERTEX,
            flags,
            params,
            samplers,
            inputs,
            dxil,
            reply,
        )
    }
    #[allow(clippy::too_many_arguments)] // the command's fields
    fn stage_dxil(
        id: u32,
        stage: u32,
        flags: u32,
        params: &[RootParam],
        samplers: &[[u32; 13]],
        inputs: &[InputElement<'_>],
        dxil: &[u8],
        reply: u64,
    ) -> Record {
        let names: usize = inputs.iter().map(|e| e.name.len() + 1).sum();
        let mut r = Record::new(Op::MakeComputeDxil)
            .u32(id)
            .u32(flags)
            .u32(params.len() as u32)
            .u32(samplers.len() as u32)
            .u32(dxil.len() as u32)
            .u32(stage)
            .u64(reply)
            .u32(inputs.len() as u32)
            .u32(names as u32);
        for p in params {
            r = r
                .u32(p.kind)
                .u32(p.register)
                .u32(p.space)
                .u32(p.value)
                .u32(p.visibility);
        }
        for s in samplers {
            for &w in s {
                r = r.u32(w);
            }
        }
        for e in inputs {
            r = r
                .u32(e.index)
                .u32(e.format)
                .u32(e.slot)
                .u32(e.offset)
                .u32(e.step_rate)
                .u32(e.class);
        }
        for e in inputs {
            r = r.raw(e.name.as_bytes()).raw(&[0]);
        }
        r.raw(dxil)
    }
    pub fn resident(id: u32, on: bool) -> Record {
        Record::new(Op::Resident).u32(id).u32(on as u32)
    }
    pub fn free_buffer(id: u32) -> Record {
        Record::new(Op::FreeBuffer).u32(id)
    }
    pub fn forget_texture(id: u32) -> Record {
        Record::new(Op::ForgetTexture).u32(id)
    }
    /// [`Cmd::MakeTextureView`].
    pub fn make_texture_view(v: &TextureView, reply: u64) -> Record {
        Record::new(Op::MakeTextureView)
            .u32(v.view)
            .u32(v.texture)
            .u32(v.texture_type)
            .u32(v.first_mip)
            .u32(v.mips)
            .u32(v.first_slice)
            .u32(v.slices)
            .u32(0)
            .u64(reply)
    }
    /// [`Cmd::MakeBufferView`].
    pub fn make_buffer_view(
        view: u32,
        buffer: u32,
        format: u32,
        elements: u32,
        offset: u64,
        reply: u64,
    ) -> Record {
        Record::new(Op::MakeBufferView)
            .u32(view)
            .u32(buffer)
            .u32(format)
            .u32(elements)
            .u64(offset)
            .u64(reply)
    }
    /// [`Cmd::UseTextures`].
    pub fn use_textures(textures: &[TextureUse]) -> Record {
        let mut r = Record::new(Op::UseTextures)
            .u32(textures.len() as u32)
            .u32(0);
        for t in textures {
            r = r.u32(t.texture).u32(if t.write { 3 } else { 1 });
        }
        r
    }
    pub fn make_library(id: u32, metallib: &[u8]) -> Record {
        Record::new(Op::MakeLibrary)
            .u32(id)
            .u32(metallib.len() as u32)
            .raw(metallib)
    }
    pub fn make_compute(id: u32, library: u32, name: &str) -> Record {
        Record::new(Op::MakeCompute)
            .u32(id)
            .u32(library)
            .u32(name.len() as u32)
            .raw(name.as_bytes())
    }
    pub fn dispatch(
        pipeline: u32,
        groups: [u32; 3],
        threads: [u32; 3],
        buffers: &[Binding],
        bytes_index: u32,
        bytes: &[u8],
    ) -> Record {
        let mut r = Record::new(Op::Dispatch).u32(pipeline);
        for v in groups.into_iter().chain(threads) {
            r = r.u32(v);
        }
        r = r
            .u32(buffers.len() as u32)
            .u32(bytes_index)
            .u32(bytes.len() as u32)
            .u32(0);
        for b in buffers {
            r = r.u32(b.buffer).u32(b.index).u64(b.offset);
        }
        r.raw(bytes)
    }
    pub fn commit(fence: u64) -> Record {
        Record::new(Op::Commit).u64(fence)
    }
    pub fn make_render(d: &RenderDesc, reply: u64) -> Record {
        let mut r = Record::new(Op::MakeRender)
            .u32(d.id)
            .u32(d.mesh as u32)
            .u32(d.first)
            .u32(d.fragment)
            .u32(d.targets)
            .u32(d.depth)
            .u32(d.samples)
            .u32(d.topology)
            .u32(d.inputs as u32 | (d.geometry as u32) << 1);
        for f in d.formats {
            r = r.u32(f);
        }
        for t in d.blend {
            for v in t {
                r = r.u32(v);
            }
        }
        r.u32(d.gs).u32(0).u32(0).u64(reply)
    }
    pub fn make_samplers(samplers: &[[u32; 13]], table: u64, reply: u64) -> Record {
        let mut r = Record::new(Op::MakeSamplers)
            .u32(samplers.len() as u32)
            .u32(0)
            .u64(table)
            .u64(reply);
        for v in samplers.iter().flatten() {
            r = r.u32(*v);
        }
        r
    }
    /// [`Cmd::ClampIndirect`]; the bindings' `index` is not used.
    #[allow(clippy::too_many_arguments)] // the clamp's inputs, as D3D12 gives them
    pub fn clamp_indirect(
        kind: u32,
        stride: u32,
        records: u32,
        widest: u32,
        args: Binding,
        count: Option<Binding>,
        dest: Binding,
    ) -> Record {
        let c = count.unwrap_or(Binding { buffer: 0, index: 0, offset: 0 });
        Record::new(Op::ClampIndirect)
            .u32(kind)
            .u32(stride)
            .u32(records)
            .u32(widest)
            .u32(count.is_some() as u32)
            .u32(args.buffer)
            .u32(c.buffer)
            .u32(dest.buffer)
            .u64(args.offset)
            .u64(c.offset)
            .u64(dest.offset)
    }
    pub fn dispatch_indirect(
        pipeline: u32,
        threads: [u32; 3],
        indirect: Binding,
        buffers: &[Binding],
        bytes_index: u32,
        bytes: &[u8],
    ) -> Record {
        let mut r = Record::new(Op::DispatchIndirect).u32(pipeline);
        for v in threads {
            r = r.u32(v);
        }
        r = r
            .u32(indirect.buffer)
            .u32(0)
            .u64(indirect.offset)
            .u32(buffers.len() as u32)
            .u32(bytes_index)
            .u32(bytes.len() as u32)
            .u32(0);
        for b in buffers {
            r = r.u32(b.buffer).u32(b.index).u64(b.offset);
        }
        r.raw(bytes)
    }
    pub fn clamp_indirect_run(widest: u32, calls: &[IndirectCall]) -> Record {
        let mut r = Record::new(Op::ClampIndirectRun)
            .u32(calls.len() as u32)
            .u32(widest);
        for c in calls {
            r = r
                .u32(c.kind)
                .u32(c.args.buffer)
                .u32(c.dest.buffer)
                .u32(0)
                .u64(c.args.offset)
                .u64(c.dest.offset);
        }
        r
    }
    pub fn make_texture(id: u32, format: u32, width: u32, height: u32) -> Record {
        Record::new(Op::MakeTexture).u32(id).u32(format).u32(width).u32(height)
    }
    pub fn read_texture(texture: u32, buffer: u32, offset: u64, bytes_per_row: u32) -> Record {
        Record::new(Op::ReadTexture)
            .u32(texture)
            .u32(buffer)
            .u64(offset)
            .u32(bytes_per_row)
            .u32(0)
    }
    pub fn make_render_source(
        id: u32,
        library: u32,
        formats: &[u32],
        depth: u32,
        vertex: &str,
        fragment: &str,
    ) -> Record {
        Record::make_render_source_as(id, library, false, formats, depth, vertex, fragment)
    }
    /// [`Cmd::MakeRenderSource`] of a mesh function (`mesh`) or a vertex one.
    pub fn make_render_source_as(
        id: u32,
        library: u32,
        mesh: bool,
        formats: &[u32],
        depth: u32,
        vertex: &str,
        fragment: &str,
    ) -> Record {
        let mut r = Record::new(Op::MakeRenderSource)
            .u32(id)
            .u32(library)
            .u32(formats.len() as u32)
            .u32(depth)
            .u32(vertex.len() as u32)
            .u32(fragment.len() as u32)
            .u32(mesh as u32)
            .u32(0);
        for f in formats {
            r = r.u32(*f);
        }
        r.raw(vertex.as_bytes()).raw(fragment.as_bytes())
    }
    pub fn begin_pass(colors: &[PassColor], depth: Option<PassDepth>) -> Record {
        let d = depth.unwrap_or(PassDepth {
            texture: 0,
            load: 0,
            store: 0,
            clear: 0.0,
            stencil_load: 0,
            stencil_clear: 0,
        });
        let mut r = Record::new(Op::BeginPass)
            .u32(colors.len() as u32)
            .u32(depth.is_some() as u32)
            .u32(d.texture)
            .u32(d.load)
            .u32(d.store)
            .u32(d.clear.to_bits())
            .u32(d.stencil_load)
            .u32(d.stencil_clear);
        for c in colors {
            r = r.u32(c.texture).u32(c.load).u32(c.store);
            for v in c.clear {
                r = r.u32(v.to_bits());
            }
            r = r.u32(0);
        }
        r
    }
    pub fn end_pass() -> Record {
        Record::new(Op::EndPass)
    }
    pub fn render_state(s: &RenderState) -> Record {
        let x = &s.raster;
        let mut r = Record::new(Op::RenderState)
            .u32(s.pipeline)
            .u32(s.depth_stencil)
            .u32(x.fill)
            .u32(x.cull)
            .u32(x.winding)
            .u32(x.clip)
            .u32(x.bias.to_bits())
            .u32(x.slope.to_bits())
            .u32(x.clamp.to_bits());
        for v in s.viewport {
            r = r.u32(v.to_bits());
        }
        for v in s.scissor {
            r = r.u32(v);
        }
        r = r.u32(s.stencil_ref);
        for v in s.blend {
            r = r.u32(v.to_bits());
        }
        r
    }
    pub fn draw(
        primitive: u32,
        [vertices, instances, first_vertex, first_instance]: [u32; 4],
        buffers: &[Binding],
    ) -> Record {
        let mut r = Record::new(Op::Draw)
            .u32(primitive)
            .u32(vertices)
            .u32(instances)
            .u32(first_vertex)
            .u32(first_instance)
            .u32(buffers.len() as u32);
        for b in buffers {
            r = r.u32(b.buffer).u32(b.index).u64(b.offset);
        }
        r
    }
    pub fn draw_indirect(primitive: u32, indirect: Binding, buffers: &[Binding]) -> Record {
        let mut r = Record::new(Op::DrawIndirect)
            .u32(primitive)
            .u32(indirect.buffer)
            .u32(buffers.len() as u32)
            .u32(0)
            .u64(indirect.offset);
        for b in buffers {
            r = r.u32(b.buffer).u32(b.index).u64(b.offset);
        }
        r
    }
    fn bindings(mut self, buffers: &[Binding]) -> Self {
        for b in buffers {
            self = self.u32(b.buffer).u32(b.index).u64(b.offset);
        }
        self
    }
    pub fn draw_indexed(
        primitive: u32,
        index_type: u32,
        indices: Binding,
        counts: [u32; 3],
        base_vertex: i32,
        first_instance: u32,
        buffers: &[Binding],
    ) -> Record {
        Record::new(Op::DrawIndexed)
            .u32(primitive)
            .u32(index_type)
            .u32(indices.buffer)
            .u32(counts[0])
            .u32(counts[1])
            .u32(counts[2])
            .u32(base_vertex as u32)
            .u32(first_instance)
            .u32(buffers.len() as u32)
            .u32(0)
            .u64(indices.offset)
            .bindings(buffers)
    }
    pub fn draw_indexed_indirect(
        primitive: u32,
        index_type: u32,
        indices: Binding,
        indirect: Binding,
        buffers: &[Binding],
    ) -> Record {
        Record::new(Op::DrawIndexedIndirect)
            .u32(primitive)
            .u32(index_type)
            .u32(indices.buffer)
            .u32(indirect.buffer)
            .u32(buffers.len() as u32)
            .u32(0)
            .u64(indices.offset)
            .u64(indirect.offset)
            .bindings(buffers)
    }
    pub fn draw_mesh(groups: [u32; 3], object: [u32; 3], mesh: [u32; 3], buffers: &[Binding]) -> Record {
        let mut r = Record::new(Op::DrawMesh);
        for v in groups.into_iter().chain(object).chain(mesh) {
            r = r.u32(v);
        }
        r.u32(buffers.len() as u32).bindings(buffers)
    }
    pub fn draw_mesh_indirect(indirect: Binding, object: [u32; 3], mesh: [u32; 3], buffers: &[Binding]) -> Record {
        let mut r = Record::new(Op::DrawMeshIndirect)
            .u32(indirect.buffer)
            .u32(buffers.len() as u32);
        for v in object.into_iter().chain(mesh) {
            r = r.u32(v);
        }
        r.u64(indirect.offset).bindings(buffers)
    }
    pub fn make_library_source(id: u32, source: &str) -> Record {
        Record::new(Op::MakeLibrarySource)
            .u32(id)
            .u32(source.len() as u32)
            .raw(source.as_bytes())
    }
    pub fn make_depth_stencil(id: u32, desc: &DepthStencilDesc, reply: u64) -> Record {
        let mut r = Record::new(Op::MakeDepthStencil).u32(id).u32(0).u64(reply);
        for v in desc {
            r = r.u32(*v);
        }
        r
    }
    pub fn after_d3d() -> Record {
        Record::new(Op::AfterD3D)
    }
    pub fn before_d3d(fence: u64, reply: u64) -> Record {
        Record::new(Op::BeforeD3D).u64(fence).u64(reply)
    }
    pub fn barrier() -> Record {
        Record::new(Op::Barrier)
    }
    /// [`Cmd::CopyBuffers`] of `copies`, in order.
    pub fn copy_buffers(copies: &[BufferCopy]) -> Record {
        let mut r = Record::new(Op::CopyBuffers).u32(copies.len() as u32).u32(0);
        for c in copies {
            r = r
                .u32(c.src)
                .u32(c.dst)
                .u64(c.src_offset)
                .u64(c.dst_offset)
                .u64(c.len)
                .u32(c.overlapping as u32)
                .u32(0);
        }
        r
    }
    /// [`Cmd::WriteValues`] of `writes`, in order.
    pub fn write_values(writes: &[ValueWrite]) -> Record {
        let mut r = Record::new(Op::WriteValues).u32(writes.len() as u32).u32(0);
        for w in writes {
            r = r.u32(w.buffer).u32(w.bytes).u64(w.offset).u64(w.value);
        }
        r
    }
}

/// Why a record did not decode.
#[derive(Debug, PartialEq, Eq)]
pub enum DecodeError {
    BadSize(u32),
    BadOp(u32),
    Short(Op),
}

/// Decodes the record at the start of `rec`: the command (`None` for
/// [`Op::Wrap`]) and the record's size.
pub fn decode(rec: &[u8]) -> Result<(Option<Cmd<'_>>, usize), DecodeError> {
    if rec.len() < 8 {
        return Err(DecodeError::BadSize(rec.len() as u32));
    }
    let (op, size) = (u32_at(rec, 0), u32_at(rec, 4));
    if size < 8 || !size.is_multiple_of(8) || size as usize > rec.len() {
        return Err(DecodeError::BadSize(size));
    }
    let op = Op::from_u32(op).ok_or(DecodeError::BadOp(op))?;
    let p = &rec[8..size as usize];
    let need = |n: usize| {
        if p.len() >= n {
            Ok(())
        } else {
            Err(DecodeError::Short(op))
        }
    };
    let cmd = match op {
        Op::Wrap => None,
        Op::MakeBuffer => {
            need(32)?;
            Some(Cmd::MakeBuffer {
                id: u32_at(p, 0),
                addr: u64_at(p, 8),
                len: u64_at(p, 16),
                reply: u64_at(p, 24),
                lift: u32_at(p, 4) & 1 != 0,
            })
        }
        Op::FreeBuffer => {
            need(4)?;
            Some(Cmd::FreeBuffer { id: u32_at(p, 0) })
        }
        Op::ForgetTexture => {
            need(4)?;
            Some(Cmd::ForgetTexture { id: u32_at(p, 0) })
        }
        Op::MakeTextureView => {
            need(40)?;
            Some(Cmd::MakeTextureView {
                view: u32_at(p, 0),
                texture: u32_at(p, 4),
                texture_type: u32_at(p, 8),
                first_mip: u32_at(p, 12),
                mips: u32_at(p, 16),
                first_slice: u32_at(p, 20),
                slices: u32_at(p, 24),
                reply: u64_at(p, 32),
            })
        }
        Op::MakeBufferView => {
            need(32)?;
            Some(Cmd::MakeBufferView {
                view: u32_at(p, 0),
                buffer: u32_at(p, 4),
                format: u32_at(p, 8),
                elements: u32_at(p, 12),
                offset: u64_at(p, 16),
                reply: u64_at(p, 24),
            })
        }
        Op::UseTextures => {
            need(8)?;
            let n = u32_at(p, 0) as usize;
            need(8 + 8 * n)?;
            Some(Cmd::UseTextures {
                textures: TextureUses(&p[8..8 + 8 * n]),
            })
        }
        Op::MakeLibrary => {
            need(8)?;
            let n = u32_at(p, 4) as usize;
            need(8 + n)?;
            Some(Cmd::MakeLibrary {
                id: u32_at(p, 0),
                bytes: &p[8..8 + n],
            })
        }
        Op::MakeCompute => {
            need(12)?;
            let n = u32_at(p, 8) as usize;
            need(12 + n)?;
            let name = std::str::from_utf8(&p[12..12 + n]).map_err(|_| DecodeError::Short(op))?;
            Some(Cmd::MakeCompute {
                id: u32_at(p, 0),
                library: u32_at(p, 4),
                name,
            })
        }
        Op::Dispatch => {
            need(44)?;
            let g = |i: usize| u32_at(p, 4 + 4 * i);
            let (nbuf, bytes_index, nbytes) = (
                u32_at(p, 28) as usize,
                u32_at(p, 32),
                u32_at(p, 36) as usize,
            );
            need(44 + 16 * nbuf + nbytes)?;
            let b = 44 + 16 * nbuf;
            Some(Cmd::Dispatch {
                pipeline: u32_at(p, 0),
                groups: [g(0), g(1), g(2)],
                threads: [g(3), g(4), g(5)],
                buffers: Bindings(&p[44..b]),
                bytes_index,
                bytes: &p[b..b + nbytes],
            })
        }
        Op::Commit => {
            need(8)?;
            Some(Cmd::Commit {
                fence: u64_at(p, 0),
            })
        }
        Op::Barrier => Some(Cmd::Barrier),
        Op::MakeComputeDxil => {
            need(40)?;
            let (np, ns, nd, ni, nn) = (
                u32_at(p, 8) as usize,
                u32_at(p, 12) as usize,
                u32_at(p, 16) as usize,
                u32_at(p, 32) as usize,
                u32_at(p, 36) as usize,
            );
            let a = 40 + 20 * np;
            let b = a + 52 * ns;
            let (c, d) = (b + 24 * ni, b + 24 * ni + nn);
            need(d + nd)?;
            Some(Cmd::MakeComputeDxil {
                id: u32_at(p, 0),
                stage: match u32_at(p, 20) {
                    0 => STAGE_COMPUTE,
                    s => s,
                },
                flags: u32_at(p, 4),
                params: &p[40..a],
                samplers: &p[a..b],
                inputs: Inputs {
                    elements: &p[b..c],
                    names: &p[c..d],
                },
                dxil: &p[d..d + nd],
                reply: u64_at(p, 24),
            })
        }
        Op::CopyBuffers => {
            need(8)?;
            let n = u32_at(p, 0) as usize;
            need(8 + 40 * n)?;
            Some(Cmd::CopyBuffers {
                copies: BufferCopies(&p[8..8 + 40 * n]),
            })
        }
        Op::WriteValues => {
            need(8)?;
            let n = u32_at(p, 0) as usize;
            need(8 + 24 * n)?;
            Some(Cmd::WriteValues {
                writes: ValueWrites(&p[8..8 + 24 * n]),
            })
        }
        Op::MakeRender => {
            need(4 * RENDER_WORDS + 8)?;
            let w = |i: usize| u32_at(p, 4 * i);
            let mut d = RenderDesc {
                id: w(0),
                mesh: w(1) != 0,
                first: w(2),
                fragment: w(3),
                targets: w(4),
                depth: w(5),
                samples: w(6),
                topology: w(7),
                inputs: w(8) & 1 != 0,
                geometry: w(8) & 2 != 0,
                gs: w(81),
                ..Default::default()
            };
            for k in 0..8 {
                d.formats[k] = w(9 + k);
                for v in 0..8 {
                    d.blend[k][v] = w(17 + 8 * k + v);
                }
            }
            Some(Cmd::MakeRender {
                desc: Box::new(d),
                reply: u64_at(p, 4 * RENDER_WORDS),
            })
        }
        Op::MakeSamplers => {
            need(24)?;
            let n = u32_at(p, 0) as usize;
            need(24 + 52 * n)?;
            Some(Cmd::MakeSamplers {
                samplers: &p[24..24 + 52 * n],
                table: u64_at(p, 8),
                reply: u64_at(p, 16),
            })
        }
        Op::ClampIndirect => {
            need(56)?;
            let b = |buffer, offset| Binding { buffer, index: 0, offset };
            Some(Cmd::ClampIndirect {
                kind: u32_at(p, 0),
                stride: u32_at(p, 4),
                records: u32_at(p, 8),
                widest: u32_at(p, 12),
                args: b(u32_at(p, 20), u64_at(p, 32)),
                count: (u32_at(p, 16) != 0).then(|| b(u32_at(p, 24), u64_at(p, 40))),
                dest: b(u32_at(p, 28), u64_at(p, 48)),
            })
        }
        Op::DispatchIndirect => {
            need(48)?;
            let (nbuf, bytes_index, nbytes) = (
                u32_at(p, 32) as usize,
                u32_at(p, 36),
                u32_at(p, 40) as usize,
            );
            need(48 + 16 * nbuf + nbytes)?;
            let b = 48 + 16 * nbuf;
            Some(Cmd::DispatchIndirect {
                pipeline: u32_at(p, 0),
                threads: [u32_at(p, 4), u32_at(p, 8), u32_at(p, 12)],
                indirect: Binding {
                    buffer: u32_at(p, 16),
                    index: 0,
                    offset: u64_at(p, 24),
                },
                buffers: Bindings(&p[48..b]),
                bytes_index,
                bytes: &p[b..b + nbytes],
            })
        }
        Op::ClampIndirectRun => {
            need(8)?;
            let n = u32_at(p, 0) as usize;
            need(8 + 32 * n)?;
            Some(Cmd::ClampIndirectRun {
                widest: u32_at(p, 4),
                calls: IndirectCalls(&p[8..8 + 32 * n]),
            })
        }
        Op::MakeTexture => {
            need(16)?;
            Some(Cmd::MakeTexture {
                id: u32_at(p, 0),
                format: u32_at(p, 4),
                width: u32_at(p, 8),
                height: u32_at(p, 12),
            })
        }
        Op::ReadTexture => {
            need(24)?;
            Some(Cmd::ReadTexture {
                texture: u32_at(p, 0),
                buffer: u32_at(p, 4),
                offset: u64_at(p, 8),
                bytes_per_row: u32_at(p, 16),
            })
        }
        Op::MakeRenderSource => {
            need(32)?;
            let (n, vl, fl) = (u32_at(p, 8) as usize, u32_at(p, 16) as usize, u32_at(p, 20) as usize);
            need(32 + 4 * n + vl + fl)?;
            let names = 32 + 4 * n;
            let text = |a: usize, b: usize| std::str::from_utf8(&p[a..b]).map_err(|_| DecodeError::Short(op));
            Some(Cmd::MakeRenderSource {
                id: u32_at(p, 0),
                library: u32_at(p, 4),
                mesh: u32_at(p, 24) != 0,
                formats: &p[32..names],
                depth: u32_at(p, 12),
                vertex: text(names, names + vl)?,
                fragment: text(names + vl, names + vl + fl)?,
            })
        }
        Op::BeginPass => {
            need(32)?;
            let n = u32_at(p, 0) as usize;
            need(32 + 32 * n)?;
            Some(Cmd::BeginPass {
                colors: PassColors(&p[32..32 + 32 * n]),
                depth: (u32_at(p, 4) != 0).then(|| PassDepth {
                    texture: u32_at(p, 8),
                    load: u32_at(p, 12),
                    store: u32_at(p, 16),
                    clear: f32::from_bits(u32_at(p, 20)),
                    stencil_load: u32_at(p, 24),
                    stencil_clear: u32_at(p, 28),
                }),
            })
        }
        Op::EndPass => Some(Cmd::EndPass),
        Op::RenderState => {
            need(96)?;
            let w = |k: usize| u32_at(p, 4 * k);
            let f = |k: usize| f32::from_bits(w(k));
            Some(Cmd::RenderState(RenderState {
                pipeline: w(0),
                depth_stencil: w(1),
                raster: Raster {
                    fill: w(2),
                    cull: w(3),
                    winding: w(4),
                    clip: w(5),
                    bias: f(6),
                    slope: f(7),
                    clamp: f(8),
                },
                viewport: std::array::from_fn(|k| f(9 + k)),
                scissor: std::array::from_fn(|k| w(15 + k)),
                stencil_ref: w(19),
                blend: std::array::from_fn(|k| f(20 + k)),
            }))
        }
        Op::Draw => {
            need(24)?;
            let n = u32_at(p, 20) as usize;
            need(24 + 16 * n)?;
            Some(Cmd::Draw {
                primitive: u32_at(p, 0),
                vertices: u32_at(p, 4),
                instances: u32_at(p, 8),
                first_vertex: u32_at(p, 12),
                first_instance: u32_at(p, 16),
                buffers: Bindings(&p[24..24 + 16 * n]),
            })
        }
        Op::DrawIndirect => {
            need(24)?;
            let n = u32_at(p, 8) as usize;
            need(24 + 16 * n)?;
            Some(Cmd::DrawIndirect {
                primitive: u32_at(p, 0),
                indirect: Binding {
                    buffer: u32_at(p, 4),
                    index: 0,
                    offset: u64_at(p, 16),
                },
                buffers: Bindings(&p[24..24 + 16 * n]),
            })
        }
        Op::DrawIndexed => {
            need(48)?;
            let n = u32_at(p, 32) as usize;
            need(48 + 16 * n)?;
            Some(Cmd::DrawIndexed {
                primitive: u32_at(p, 0),
                index_type: u32_at(p, 4),
                indices: Binding { buffer: u32_at(p, 8), index: 0, offset: u64_at(p, 40) },
                counts: [u32_at(p, 12), u32_at(p, 16), u32_at(p, 20)],
                base_vertex: u32_at(p, 24) as i32,
                first_instance: u32_at(p, 28),
                buffers: Bindings(&p[48..48 + 16 * n]),
            })
        }
        Op::DrawIndexedIndirect => {
            need(40)?;
            let n = u32_at(p, 16) as usize;
            need(40 + 16 * n)?;
            Some(Cmd::DrawIndexedIndirect {
                primitive: u32_at(p, 0),
                index_type: u32_at(p, 4),
                indices: Binding { buffer: u32_at(p, 8), index: 0, offset: u64_at(p, 24) },
                indirect: Binding { buffer: u32_at(p, 12), index: 0, offset: u64_at(p, 32) },
                buffers: Bindings(&p[40..40 + 16 * n]),
            })
        }
        Op::DrawMesh => {
            need(40)?;
            let w = |k: usize| u32_at(p, 4 * k);
            let n = w(9) as usize;
            need(40 + 16 * n)?;
            Some(Cmd::DrawMesh {
                groups: [w(0), w(1), w(2)],
                object: [w(3), w(4), w(5)],
                mesh: [w(6), w(7), w(8)],
                buffers: Bindings(&p[40..40 + 16 * n]),
            })
        }
        Op::DrawMeshIndirect => {
            need(40)?;
            let w = |k: usize| u32_at(p, 4 * k);
            let n = w(1) as usize;
            need(40 + 16 * n)?;
            Some(Cmd::DrawMeshIndirect {
                indirect: Binding { buffer: w(0), index: 0, offset: u64_at(p, 32) },
                object: [w(2), w(3), w(4)],
                mesh: [w(5), w(6), w(7)],
                buffers: Bindings(&p[40..40 + 16 * n]),
            })
        }
        Op::MakeLibrarySource => {
            need(8)?;
            let n = u32_at(p, 4) as usize;
            need(8 + n)?;
            Some(Cmd::MakeLibrarySource {
                id: u32_at(p, 0),
                source: std::str::from_utf8(&p[8..8 + n]).map_err(|_| DecodeError::Short(op))?,
            })
        }
        Op::MakeDepthStencil => {
            need(16 + 56)?;
            Some(Cmd::MakeDepthStencil {
                id: u32_at(p, 0),
                desc: std::array::from_fn(|k| u32_at(p, 16 + 4 * k)),
                reply: u64_at(p, 8),
            })
        }
        Op::AfterD3D => Some(Cmd::AfterD3D),
        Op::BeforeD3D => {
            need(16)?;
            Some(Cmd::BeforeD3D {
                fence: u64_at(p, 0),
                reply: u64_at(p, 8),
            })
        }
        Op::Resident => {
            need(8)?;
            Some(Cmd::Resident {
                id: u32_at(p, 0),
                on: u32_at(p, 4) != 0,
            })
        }
    };
    Ok((cmd, size as usize))
}

/// A view of the shared memory: a header and its ring. One producer (the
/// PE side) and one consumer (the Mac side).
pub struct Shared {
    base: *mut u8,
}

// SAFETY: the header is only touched through atomics (and through `fail`'s
// first-writer rule); ring bytes follow the single-producer, single-consumer
// discipline of `push`, `peek` and `consumed`.
unsafe impl Send for Shared {}

impl Shared {
    /// # Safety
    /// `base` points at `RING_OFFSET + ring_bytes` bytes laid out as here,
    /// 8-aligned, that stay mapped for the view's life.
    pub unsafe fn new(base: *mut u8) -> Shared {
        Shared { base }
    }
    /// Lays out a new header over zeroed memory.
    ///
    /// # Safety
    /// As [`Shared::new`], and the memory is zeroed and not yet shared.
    pub unsafe fn init(base: *mut u8, ring_bytes: usize) -> Shared {
        assert!(ring_bytes.is_multiple_of(8) && ring_bytes <= u32::MAX as usize);
        // SAFETY: the caller hands over unshared, zeroed memory of this size.
        unsafe {
            let h = base as *mut Header;
            (*h).version = VERSION;
            (*h).ring_bytes = ring_bytes as u32;
        }
        let s = Shared { base };
        s.header().magic.store(MAGIC, Ordering::Release);
        s
    }
    pub fn header(&self) -> &Header {
        // SAFETY: `new`'s contract.
        unsafe { &*(self.base as *const Header) }
    }
    pub fn base(&self) -> *mut u8 {
        self.base
    }
    fn ring(&self) -> *mut u8 {
        // SAFETY: the ring follows the header page.
        unsafe { self.base.add(RING_OFFSET) }
    }
    fn size(&self) -> usize {
        self.header().ring_bytes as usize
    }

    /// Producer: writes `rec`, calling `idle` while the consumer is behind.
    /// Panics on a record larger than half the ring.
    /// Producer: writes `rec` if the ring has room for it now; false (nothing
    /// written) when the consumer is too far behind.
    pub fn try_push(&self, rec: &Record) -> bool {
        let (size, ring) = (rec.size(), self.size());
        if size > ring / 2 {
            return false;
        }
        let h = self.header();
        let head = h.head.load(Ordering::Relaxed);
        let at = head as usize % ring;
        let wrap = if ring - at < size { ring - at } else { 0 };
        if head + (wrap + size) as u64 - h.tail.load(Ordering::Acquire) > ring as u64 {
            return false;
        }
        // Room now, and only this producer writes: `push` does not wait.
        self.push(rec, || {});
        true
    }

    pub fn push(&self, rec: &Record, mut idle: impl FnMut()) {
        let (size, ring) = (rec.size(), self.size());
        assert!(size <= ring / 2, "metal ring record of {size} bytes");
        let h = self.header();
        let mut head = h.head.load(Ordering::Relaxed);
        let at = head as usize % ring;
        let wrap = if ring - at < size { ring - at } else { 0 };
        while head + (wrap + size) as u64 - h.tail.load(Ordering::Acquire) > ring as u64 {
            idle();
        }
        if wrap != 0 {
            // SAFETY: `at` is 8-aligned, at least 8 bytes remain before the
            // end, and the consumer is past them (checked above).
            unsafe { write_header(self.ring().add(at), Op::Wrap as u32, wrap as u32) };
            head += wrap as u64;
        }
        let at = head as usize % ring;
        // SAFETY: the space from `at` is free (checked above) and does not run
        // past the ring's end.
        unsafe {
            let p = self.ring().add(at);
            write_header(p, rec.op, size as u32);
            std::ptr::copy_nonoverlapping(rec.bytes.as_ptr(), p.add(8), rec.bytes.len());
        }
        h.head.store(head + size as u64, Ordering::Release);
    }

    /// Consumer: the bytes from the next record on, if any; release them
    /// with [`Shared::consumed`].
    pub fn peek(&self) -> Option<&[u8]> {
        let h = self.header();
        let (tail, head) = (
            h.tail.load(Ordering::Relaxed),
            h.head.load(Ordering::Acquire),
        );
        if tail == head {
            return None;
        }
        let ring = self.size();
        let at = tail as usize % ring;
        let len = (ring - at).min((head - tail) as usize);
        // SAFETY: the producer published every byte below `head` (Acquire
        // above) and does not touch them until `tail` passes them.
        Some(unsafe { std::slice::from_raw_parts(self.ring().add(at), len) })
    }
    /// Consumer: releases `size` bytes.
    pub fn consumed(&self, size: usize) {
        let h = self.header();
        h.tail.store(
            h.tail.load(Ordering::Relaxed) + size as u64,
            Ordering::Release,
        );
    }

    /// Records an error; the first one's text is kept.
    pub fn fail(&self, text: &str) {
        let h = self.header();
        if h.errors.fetch_add(1, Ordering::AcqRel) == 0 {
            // SAFETY: only the first failing call writes the text, and readers
            // look at it only after seeing `errors` != 0... which can race with
            // this write; `error` is diagnostic text, so a torn read is harmless.
            unsafe {
                let e = h.error.as_ptr() as *mut u8;
                let n = text.len().min(255);
                std::ptr::copy_nonoverlapping(text.as_ptr(), e, n);
                *e.add(n) = 0;
            }
        }
    }
    /// The first error's text.
    /// How many times the Mac side failed ([`Shared::error`] keeps the
    /// first one's text).
    pub fn errors(&self) -> u32 {
        self.header().errors.load(Ordering::Acquire)
    }
    pub fn error(&self) -> Option<String> {
        let h = self.header();
        (h.errors.load(Ordering::Acquire) != 0).then(|| c_text(&h.error))
    }
    /// Mac side: the device name.
    pub fn set_device(&self, name: &str) {
        // SAFETY: written once, before `alive` is set (Release), and read after it.
        unsafe {
            let d = self.header().device.as_ptr() as *mut u8;
            let n = name.len().min(63);
            std::ptr::copy_nonoverlapping(name.as_ptr(), d, n);
            *d.add(n) = 0;
        }
    }
    pub fn device(&self) -> String {
        c_text(&self.header().device)
    }
    /// PE side: host texture `key` (not 0) of description `d` is being made
    /// now, until [`Shared::close_texture_window`]. One window at a time.
    pub fn open_texture_window(&self, key: u64, d: &TextureDesc) {
        let h = self.header();
        for (slot, w) in h.texture_desc.iter().zip(d.words()) {
            slot.store(w, Ordering::Relaxed);
        }
        h.texture_resource.store(0, Ordering::Relaxed);
        h.texture_type.store(0, Ordering::Relaxed);
        h.texture_key.store(key, Ordering::Release);
    }
    /// Mac side: the window's texture is matched; its `gpuResourceID` and
    /// `MTLTextureType`.
    pub fn set_texture_resource(&self, id: u64, texture_type: u32) {
        let h = self.header();
        h.texture_type.store(texture_type + 1, Ordering::Relaxed);
        h.texture_resource.store(id, Ordering::Release);
    }
    /// PE side, with [`Shared::texture_resource`]: the matched texture's
    /// `MTLTextureType`, if the Mac side told it.
    pub fn texture_type(&self) -> Option<u32> {
        self.header()
            .texture_type
            .load(Ordering::Acquire)
            .checked_sub(1)
    }
    /// PE side, before closing the window: the `gpuResourceID` of the
    /// texture the Mac side matched in it, if it did.
    pub fn texture_resource(&self) -> Option<u64> {
        Some(self.header().texture_resource.load(Ordering::Acquire)).filter(|&id| id != 0)
    }
    /// PE side: the creation is over.
    pub fn close_texture_window(&self) {
        self.header().texture_key.store(0, Ordering::Release);
    }
    /// Mac side: the key and description of the window open now, if one
    /// is (read twice around the description, so the two belong together).
    pub fn texture_window(&self) -> Option<(u64, TextureDesc)> {
        let h = self.header();
        let key = h.texture_key.load(Ordering::Acquire);
        if key == 0 {
            return None;
        }
        let words = std::array::from_fn(|k| h.texture_desc[k].load(Ordering::Relaxed));
        std::sync::atomic::fence(Ordering::Acquire);
        (h.texture_key.load(Ordering::Relaxed) == key)
            .then(|| (key, TextureDesc::from_words(words)))
    }
}

/// # Safety
/// `p` is 8-aligned with 8 writable bytes.
unsafe fn write_header(p: *mut u8, op: u32, size: u32) {
    // SAFETY: the caller's contract.
    unsafe {
        (p as *mut u32).write(op);
        (p.add(4) as *mut u32).write(size);
    }
}

/// The text before the first NUL.
pub fn c_text(b: &[u8]) -> String {
    let n = b.iter().position(|&c| c == 0).unwrap_or(b.len());
    String::from_utf8_lossy(&b[..n]).into_owned()
}

#[cfg(test)]
mod tests {
    use super::*;

    fn shared(ring: usize) -> (Vec<u64>, usize) {
        let mut mem = vec![0u64; (RING_OFFSET + ring) / 8];
        let base = mem.as_mut_ptr() as usize;
        // SAFETY: `mem` is zeroed and large enough; callers keep it alive.
        unsafe { Shared::init(base as *mut u8, ring) };
        (mem, base)
    }

    fn view(base: usize) -> Shared {
        // SAFETY: `base` comes from `shared`, whose memory the test keeps alive.
        unsafe { Shared::new(base as *mut u8) }
    }

    fn drain(s: &Shared, mut f: impl FnMut(Cmd<'_>)) {
        while let Some(rec) = s.peek() {
            let (cmd, size) = decode(rec).unwrap();
            if let Some(c) = cmd {
                f(c);
            }
            s.consumed(size);
        }
    }

    /// A texture window reads back with its description while open, and
    /// not at all once closed.
    #[test]
    fn texture_windows_read_back_while_open() {
        let (_mem, base) = shared(1 << 16);
        let (pe, mac) = (view(base), view(base));
        assert_eq!(mac.texture_window(), None);
        let d = TextureDesc {
            dimension: 3,
            width: 1920,
            height: 1080,
            depth_or_array: 1,
            mips: 11,
            format: 10,
            samples: 1,
            flags: 0x4,
        };
        pe.open_texture_window(7, &d);
        assert_eq!(mac.texture_window(), Some((7, d)));
        assert_eq!(pe.texture_resource(), None);
        mac.set_texture_resource(0x1234, 3);
        assert_eq!(pe.texture_resource(), Some(0x1234));
        assert_eq!(pe.texture_type(), Some(3));
        pe.close_texture_window();
        assert_eq!(mac.texture_window(), None);
        // The next window starts with no texture matched.
        pe.open_texture_window(8, &d);
        assert_eq!(pe.texture_resource(), None);
        assert_eq!(pe.texture_type(), None);
        pe.push(&Record::forget_texture(7), || {});
        let v = TextureView {
            view: 9,
            texture: 7,
            texture_type: 3,
            first_mip: 1,
            mips: 4,
            first_slice: 2,
            slices: 6,
        };
        pe.push(&Record::make_texture_view(&v, 0xabcd_0000), || {});
        let mut got = Vec::new();
        drain(&mac, |c| {
            got.push(match c {
                Cmd::ForgetTexture { id: 7 } => true,
                Cmd::MakeTextureView {
                    view: 9,
                    texture: 7,
                    texture_type: 3,
                    first_mip: 1,
                    mips: 4,
                    first_slice: 2,
                    slices: 6,
                    reply: 0xabcd_0000,
                } => true,
                _ => false,
            })
        });
        assert_eq!(got, [true, true]);
        pe.push(&Record::make_buffer_view(11, 5, 41, 100, 0x1_0000_0014, 0xbeef_0000), || {});
        let mut got = Vec::new();
        drain(&mac, |c| {
            got.push(matches!(
                c,
                Cmd::MakeBufferView {
                    view: 11,
                    buffer: 5,
                    format: 41,
                    elements: 100,
                    offset: 0x1_0000_0014,
                    reply: 0xbeef_0000,
                }
            ))
        });
        assert_eq!(got, [true]);
    }

    /// Texture buffer view asks pushed one after another, then one commit
    /// (the PE side's batch, `native_metal::textures::settle`): the Mac side
    /// sees them in order with the commit after the last, so waiting for
    /// its fence covers every ask before it, however many.
    #[test]
    fn buffer_view_asks_come_before_the_commit_that_waits_for_them() {
        let (_mem, base) = shared(1 << 12);
        let (pe, mac) = (view(base), view(base));
        // More records than the ring holds at once: the consumer runs
        // between rounds as the real Mac side does.
        let mut seen = Vec::new();
        for round in 0..4u32 {
            for k in 0..20u32 {
                let id = round * 20 + k;
                pe.push(&Record::make_buffer_view(id, 5, 41, 8, u64::from(id) * 4, 0), || {});
            }
            drain(&mac, |c| {
                if let Cmd::MakeBufferView { view, .. } = c {
                    seen.push(view);
                }
            });
        }
        pe.push(&Record::commit(9), || {});
        let mut commit = None;
        drain(&mac, |c| {
            if let Cmd::Commit { fence } = c {
                commit = Some((fence, seen.len()));
            }
        });
        assert_eq!(seen, (0..80).collect::<Vec<_>>(), "in order");
        assert_eq!(commit, Some((9, 80)), "after every ask");
    }

    #[test]
    fn every_command_round_trips() {
        let (_mem, base) = shared(1 << 16);
        let s = view(base);
        let binds = [
            Binding {
                buffer: 3,
                index: 0,
                offset: 64,
            },
            Binding {
                buffer: 4,
                index: 7,
                offset: 1 << 40,
            },
        ];
        s.push(&Record::make_buffer(1, 0x1234_5000, 1 << 20), || {});
        s.push(&Record::free_buffer(9), || {});
        s.push(&Record::make_library(2, &[1, 2, 3, 4, 5]), || {});
        s.push(&Record::make_compute(5, 2, "main0"), || {});
        s.push(
            &Record::dispatch(5, [4, 2, 1], [64, 1, 1], &binds, 2, &[7, 7, 7]),
            || {},
        );
        s.push(&Record::commit(42), || {});
        s.push(&Record::barrier(), || {});
        s.push(&Record::resident(3, true), || {});
        s.push(&Record::make_buffer_lift(4, 0x8000, 64, 0x9000), || {});
        let rp = [
            RootParam {
                kind: 1,
                register: 0,
                space: 0,
                value: 4,
                visibility: 0,
            },
            RootParam {
                kind: 4,
                register: 1,
                space: 2,
                value: 2,
                visibility: 0,
            },
        ];
        s.push(
            &Record::make_compute_dxil(7, 3072, &rp, &[[9; 13]], &[1, 2, 3], 0xa000),
            || {},
        );
        s.push(&Record::after_d3d(), || {});
        s.push(&Record::before_d3d(77, 0xb000), || {});
        let mut rd = RenderDesc {
            id: 5,
            mesh: true,
            first: 3,
            fragment: 4,
            targets: 2,
            depth: 40,
            samples: 1,
            topology: 3,
            inputs: false,
            geometry: true,
            gs: 9,
            ..Default::default()
        };
        rd.formats[1] = 28;
        rd.blend[1] = [1, 2, 3, 4, 5, 6, 7, 15];
        s.push(&Record::make_render(&rd, 0xc000), || {});
        let smp = [[1u32; 13], [2u32; 13]];
        s.push(&Record::make_samplers(&smp, 0xd000, 0xe000), || {});
        let ds: DepthStencilDesc = std::array::from_fn(|k| k as u32 + 1);
        s.push(&Record::make_depth_stencil(7, &ds, 0xf000), || {});
        let bind = |buffer, offset| Binding { buffer, index: 0, offset };
        s.push(&Record::clamp_indirect(2, 12, 300, 1 << 20, bind(3, 0x40), Some(bind(4, 0x8)), bind(5, 0x100)), || {});
        s.push(&Record::clamp_indirect(1, 20, 2, 0, bind(3, 0), None, bind(5, 0)), || {});
        let bb = [Binding { buffer: 6, index: 1, offset: 0x10 }];
        s.push(&Record::dispatch_indirect(9, [64, 1, 1], bind(5, 0x18), &bb, 3, &[1, 2, 3, 4]), || {});
        s.push(&Record::make_library_source(11, "kernel void k() {}"), || {});
        let calls = [
            IndirectCall { kind: 3, args: bind(3, 0x40), dest: bind(5, 0x80) },
            IndirectCall { kind: 0, args: bind(4, 0x10), dest: bind(6, 0x20) },
        ];
        s.push(&Record::clamp_indirect_run(65535, &calls), || {});
        let used = [
            TextureUse { texture: 7, write: false },
            TextureUse { texture: 1 << 20, write: true },
        ];
        s.push(&Record::use_textures(&used), || {});
        s.push(&Record::use_textures(&[]), || {});
        let mut n = 0;
        drain(&s, |c| {
            match (n, c) {
                (
                    0,
                    Cmd::MakeBuffer {
                        id: 1,
                        addr: 0x1234_5000,
                        len,
                        reply: 0,
                        lift: false,
                    },
                ) => assert_eq!(len, 1 << 20),
                (1, Cmd::FreeBuffer { id: 9 }) => {}
                (2, Cmd::MakeLibrary { id: 2, bytes }) => assert_eq!(bytes, [1, 2, 3, 4, 5]),
                (
                    3,
                    Cmd::MakeCompute {
                        id: 5,
                        library: 2,
                        name,
                    },
                ) => assert_eq!(name, "main0"),
                (
                    4,
                    Cmd::Dispatch {
                        pipeline: 5,
                        groups,
                        threads,
                        buffers,
                        bytes_index: 2,
                        bytes,
                    },
                ) => {
                    assert_eq!(
                        (groups, threads, bytes),
                        ([4, 2, 1], [64, 1, 1], &[7u8, 7, 7][..])
                    );
                    assert_eq!(buffers.iter().collect::<Vec<_>>(), binds);
                }
                (5, Cmd::Commit { fence: 42 }) => {}
                (6, Cmd::Barrier) => {}
                (7, Cmd::Resident { id: 3, on: true }) => {}
                (
                    8,
                    Cmd::MakeBuffer {
                        id: 4,
                        addr: 0x8000,
                        len: 64,
                        reply: 0x9000,
                        lift: true,
                    },
                ) => {}
                (
                    9,
                    Cmd::MakeComputeDxil {
                        id: 7,
                        stage: STAGE_COMPUTE,
                        flags: 3072,
                        params,
                        samplers,
                        inputs,
                        dxil,
                        reply: 0xa000,
                    },
                ) => {
                    assert!(inputs.is_empty());
                    assert_eq!(root_params(params).collect::<Vec<_>>(), rp);
                    assert_eq!(
                        (samplers.len(), samplers[0], dxil),
                        (52, 9, &[1u8, 2, 3][..])
                    );
                }
                (10, Cmd::AfterD3D) => {}
                (
                    11,
                    Cmd::BeforeD3D {
                        fence: 77,
                        reply: 0xb000,
                    },
                ) => {}
                (
                    12,
                    Cmd::MakeRender {
                        desc,
                        reply: 0xc000,
                    },
                ) => assert_eq!(*desc, rd),
                (
                    13,
                    Cmd::MakeSamplers {
                        samplers,
                        table: 0xd000,
                        reply: 0xe000,
                    },
                ) => assert_eq!(
                    (samplers.len(), samplers[0], samplers[52]),
                    (104, 1, 2)
                ),
                (
                    14,
                    Cmd::MakeDepthStencil {
                        id: 7,
                        desc,
                        reply: 0xf000,
                    },
                ) => assert_eq!(desc, ds),
                (
                    15,
                    Cmd::ClampIndirect {
                        kind: 2,
                        stride: 12,
                        records: 300,
                        widest: 1048576,
                        args,
                        count: Some(count),
                        dest,
                    },
                ) => assert_eq!((args.buffer, args.offset, count.buffer, count.offset, dest.buffer, dest.offset), (3, 0x40, 4, 0x8, 5, 0x100)),
                (16, Cmd::ClampIndirect { kind: 1, count: None, records: 2, .. }) => {}
                (
                    17,
                    Cmd::DispatchIndirect {
                        pipeline: 9,
                        threads: [64, 1, 1],
                        indirect,
                        buffers,
                        bytes_index: 3,
                        bytes,
                    },
                ) => {
                    assert_eq!((indirect.buffer, indirect.offset), (5, 0x18));
                    assert_eq!(buffers.iter().collect::<Vec<_>>(), bb);
                    assert_eq!(bytes, [1, 2, 3, 4]);
                }
                (18, Cmd::MakeLibrarySource { id: 11, source }) => assert_eq!(source, "kernel void k() {}"),
                (19, Cmd::ClampIndirectRun { widest: 65535, calls: got }) => {
                    assert_eq!(got.iter().collect::<Vec<_>>(), calls)
                }
                (20, Cmd::UseTextures { textures }) => {
                    assert_eq!(textures.len(), 2);
                    assert_eq!(textures.iter().collect::<Vec<_>>(), used);
                }
                (21, Cmd::UseTextures { textures }) => assert!(textures.is_empty()),
                (n, c) => panic!("record {n}: {c:?}"),
            }
            n += 1;
        });
        assert_eq!(n, 22);
    }

    /// Many records of varying size through a small ring: wraps land at every
    /// offset, and the producer waits for the consumer.
    #[test]
    fn wraps_and_waits_across_threads() {
        let (_mem, base) = shared(4096);
        const N: u64 = 30_000;
        let consumer = std::thread::spawn(move || {
            let s = view(base);
            let (mut commits, mut libraries) = (0u64, 0u64);
            while commits + libraries < N {
                drain(&s, |c| match c {
                    Cmd::Commit { fence } => {
                        assert_eq!(fence, commits);
                        commits += 1;
                    }
                    Cmd::MakeLibrary { id, bytes } => {
                        assert_eq!(bytes.len(), id as usize % 200);
                        assert!(bytes.iter().all(|&b| b == id as u8));
                        libraries += 1;
                    }
                    c => panic!("{c:?}"),
                });
                std::thread::yield_now();
            }
        });
        let s = view(base);
        let mut fence = 0;
        for i in 0..N {
            if i % 3 == 0 {
                s.push(
                    &Record::make_library(i as u32, &vec![i as u8; (i % 200) as usize]),
                    std::thread::yield_now,
                );
            } else {
                s.push(&Record::commit(fence), std::thread::yield_now);
                fence += 1;
            }
        }
        consumer.join().unwrap();
        assert_eq!(
            s.header().head.load(Ordering::Acquire),
            s.header().tail.load(Ordering::Acquire)
        );
    }

    #[test]
    fn value_writes_round_trip_in_order() {
        let (_mem, base) = shared(1 << 16);
        let s = view(base);
        let writes = [
            ValueWrite {
                buffer: 4,
                bytes: 4,
                offset: 0x10,
                value: 0xdead_beef,
            },
            ValueWrite {
                buffer: 4,
                bytes: 8,
                offset: 0x18,
                value: u64::MAX - 1,
            },
            ValueWrite {
                buffer: 9,
                bytes: 4,
                offset: 0x10,
                value: 7,
            },
        ];
        s.push(&Record::write_values(&writes), || {});
        s.push(&Record::write_values(&[]), || {});
        let mut n = 0;
        drain(&s, |c| {
            match (n, c) {
                (0, Cmd::WriteValues { writes: w }) => {
                    assert_eq!(w.iter().collect::<Vec<_>>(), writes);
                }
                (1, Cmd::WriteValues { writes: w }) => assert!(w.is_empty()),
                (n, c) => panic!("record {n}: {c:?}"),
            }
            n += 1;
        });
        assert_eq!(n, 2);
        // A count past the record is refused, not read beyond it.
        let mut rec = Record::write_values(&writes[..1]);
        rec.bytes[0] = 2;
        let mut raw = vec![rec.op as u8, 0, 0, 0];
        raw.extend_from_slice(&(rec.size() as u32).to_le_bytes());
        raw.extend_from_slice(&rec.bytes);
        raw.resize(rec.size(), 0);
        assert_eq!(decode(&raw), Err(DecodeError::Short(Op::WriteValues)));
    }

    #[test]
    fn buffer_copies_round_trip_in_order() {
        let (_mem, base) = shared(1 << 16);
        let s = view(base);
        let copies = [
            BufferCopy {
                src: 1,
                dst: 2,
                src_offset: 0x40,
                dst_offset: 0x1000,
                len: 64,
                overlapping: false,
            },
            BufferCopy {
                src: 3,
                dst: 3,
                src_offset: 0,
                dst_offset: 4,
                len: 1 << 20,
                overlapping: true,
            },
        ];
        s.push(&Record::copy_buffers(&copies), || {});
        let mut n = 0;
        drain(&s, |c| {
            match c {
                Cmd::CopyBuffers { copies: got } => {
                    assert_eq!(got.iter().collect::<Vec<_>>(), copies);
                }
                c => panic!("{c:?}"),
            }
            n += 1;
        });
        assert_eq!(n, 1);
    }

    #[test]
    fn rejects_bad_records() {
        assert_eq!(decode(&[0; 4]), Err(DecodeError::BadSize(4)));
        let mut rec = [0u8; 16];
        rec[0] = 99;
        rec[4] = 16;
        assert_eq!(decode(&rec), Err(DecodeError::BadOp(99)));
        rec[0] = Op::MakeBuffer as u8;
        assert_eq!(decode(&rec), Err(DecodeError::Short(Op::MakeBuffer)));
        rec[4] = 12;
        assert_eq!(decode(&rec), Err(DecodeError::BadSize(12)));
    }

    #[test]
    fn errors_keep_the_first_text() {
        let (_mem, base) = shared(4096);
        let s = view(base);
        assert_eq!(s.error(), None);
        s.fail("first");
        s.fail("second");
        assert_eq!(s.error().as_deref(), Some("first"));
        assert_eq!(s.header().errors.load(Ordering::Relaxed), 2);
    }

    /// Encodes `r` with its record header, as the ring holds it.
    fn framed(r: &Record) -> Vec<u8> {
        let mut v = Vec::new();
        v.extend_from_slice(&r.op.to_le_bytes());
        v.extend_from_slice(&(r.size() as u32).to_le_bytes());
        v.extend_from_slice(&r.bytes);
        v.resize(r.size(), 0);
        v
    }

    #[test]
    fn render_pass_records_round_trip() {
        let b = |buffer, index, offset| Binding { buffer, index, offset };
        let dec = |r: &Record| framed(r);
        let r = dec(&Record::make_texture(4, 28, 64, 32));
        assert!(matches!(decode(&r).unwrap().0, Some(Cmd::MakeTexture { id: 4, format: 28, width: 64, height: 32 })));
        let r = dec(&Record::read_texture(4, 2, 0x100, 256));
        assert!(matches!(decode(&r).unwrap().0, Some(Cmd::ReadTexture { texture: 4, buffer: 2, offset: 0x100, bytes_per_row: 256 })));
        let r = dec(&Record::make_render_source(5, 1, &[28, 10], 40, "vs", "fsx"));
        let Some(Cmd::MakeRenderSource { id: 5, library: 1, mesh: false, formats, depth: 40, vertex: "vs", fragment: "fsx" }) = decode(&r).unwrap().0 else {
            panic!()
        };
        assert_eq!(formats, [28, 0, 0, 0, 10, 0, 0, 0]);
        let colors = [
            PassColor { texture: 4, load: 1, store: 0, clear: [0.25, 0.5, 0.75, 1.0] },
            PassColor { texture: 6, load: 0, store: 1, clear: [0.0; 4] },
        ];
        let depth = PassDepth { texture: 7, load: 1, store: 1, clear: 0.5, stencil_load: 1, stencil_clear: 3 };
        let r = dec(&Record::begin_pass(&colors, Some(depth)));
        let Some(Cmd::BeginPass { colors: got, depth: Some(d) }) = decode(&r).unwrap().0 else { panic!() };
        assert_eq!((got.iter().collect::<Vec<_>>(), d), (colors.to_vec(), depth));
        let r = dec(&Record::begin_pass(&colors[..1], None));
        assert!(matches!(decode(&r).unwrap().0, Some(Cmd::BeginPass { depth: None, .. })));
        assert!(matches!(decode(&dec(&Record::end_pass())).unwrap().0, Some(Cmd::EndPass)));
        let s = RenderState {
            pipeline: 9,
            depth_stencil: 3,
            raster: Raster { fill: 0, cull: 2, winding: 1, clip: 1, bias: -2.0, slope: 1.5, clamp: 0.25 },
            viewport: [0.0, 0.0, 64.0, 32.0, 0.0, 1.0],
            scissor: [1, 2, 60, 30],
            stencil_ref: 7,
            blend: [0.1, 0.2, 0.3, 0.4],
        };
        assert_eq!(decode(&dec(&Record::render_state(&s))).unwrap().0, Some(Cmd::RenderState(s)));
        let bb = [b(2, 0, 0x40)];
        let r = dec(&Record::draw(3, [3, 1, 0, 0], &bb));
        let Some(Cmd::Draw { primitive: 3, vertices: 3, instances: 1, buffers, .. }) = decode(&r).unwrap().0 else { panic!() };
        assert_eq!(buffers.iter().collect::<Vec<_>>(), bb);
        let r = dec(&Record::draw_indirect(4, b(2, 0, 0x80), &bb));
        let Some(Cmd::DrawIndirect { primitive: 4, indirect, buffers }) = decode(&r).unwrap().0 else { panic!() };
        assert_eq!((indirect.buffer, indirect.offset, buffers.len()), (2, 0x80, 1));
        let r = dec(&Record::make_render_source_as(6, 1, true, &[28], 0, "ms", "fs"));
        assert!(matches!(decode(&r).unwrap().0, Some(Cmd::MakeRenderSource { id: 6, mesh: true, vertex: "ms", .. })));
        let r = dec(&Record::draw_indexed(3, 1, b(3, 0, 0x10), [6, 2, 3], -4, 1, &bb));
        let Some(Cmd::DrawIndexed { primitive: 3, index_type: 1, indices, counts: [6, 2, 3], base_vertex: -4, first_instance: 1, buffers }) = decode(&r).unwrap().0 else { panic!() };
        assert_eq!((indices.buffer, indices.offset, buffers.len()), (3, 0x10, 1));
        let r = dec(&Record::draw_indexed_indirect(3, 0, b(3, 0, 0x20), b(4, 0, 0x30), &[]));
        let Some(Cmd::DrawIndexedIndirect { index_type: 0, indices, indirect, buffers, .. }) = decode(&r).unwrap().0 else { panic!() };
        assert_eq!((indices.offset, indirect.buffer, indirect.offset, buffers.len()), (0x20, 4, 0x30, 0));
        let r = dec(&Record::draw_mesh([2, 1, 1], [1, 1, 1], [32, 1, 1], &bb));
        assert!(matches!(decode(&r).unwrap().0, Some(Cmd::DrawMesh { groups: [2, 1, 1], object: [1, 1, 1], mesh: [32, 1, 1], .. })));
        let r = dec(&Record::draw_mesh_indirect(b(4, 0, 0x40), [1, 1, 1], [32, 1, 1], &bb));
        let Some(Cmd::DrawMeshIndirect { indirect, mesh: [32, 1, 1], buffers, .. }) = decode(&r).unwrap().0 else { panic!() };
        assert_eq!((indirect.buffer, indirect.offset, buffers.len()), (4, 0x40, 1));
    }

}
