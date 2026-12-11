//! mac: the plain command stream the Metal library encodes
//! (tools/macos/metal-bridge.sh, `submit`): 64-bit words, each command a
//! header word (kind in bits 0-15, its length in words, header included, in
//! bits 16-31) and its operands. One stream becomes one Metal command
//! buffer, with one bridge call.
//!
//! A dispatch's root arguments (the converter's top-level argument buffer)
//! are copied into the stream's own byte area as it is recorded; their
//! addresses are written into the commands when the stream is sealed, so
//! the area may grow while recording.

/// Command kinds; tools/macos/metal-bridge.sh has the same.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(u64)]
pub(crate) enum Kind {
    /// pipeline, resource heap, sampler heap, arguments address, argument
    /// bytes, groups x y z, threads x y z.
    Dispatch = 1,
    /// Earlier writes are visible to later commands.
    Barrier = 2,
    /// source buffer, source offset, destination buffer, destination offset, bytes.
    Copy = 3,
    /// buffer, offset, bytes, byte value.
    Fill = 4,
    /// A render pass ([`Stream::pass`]).
    Pass = 5,
    EndPass = 6,
    /// pipeline, depth-stencil state (0: none).
    RenderPipeline = 7,
    /// cull, winding, fill, depth bias, slope, clamp (float bits), depth clip.
    Raster = 8,
    Viewports = 9,
    Scissors = 10,
    BlendColor = 11,
    StencilRef = 12,
    /// stage (0 vertex, 1 fragment, 2 mesh, 3 object, 4 the next mesh
    /// twin's compute program: bound to no stage, [`Kind::MeshCv`]),
    /// arguments address, bytes, resource heap, sampler heap.
    Args = 13,
    /// primitive, vertex start, vertex count, instances, base instance.
    Draw = 14,
    /// primitive, index count, index type (0 16-bit, 1 32-bit), index
    /// buffer, index offset, instances, base vertex, base instance.
    DrawIndexed = 15,
    /// groups x y z, threads per mesh group x y z.
    DrawMesh = 16,
    /// A buffer's rows into a texture region ([`Stream::upload`]).
    Upload = 17,
    /// A texture region into a buffer's rows ([`Stream::download`]).
    Download = 18,
    /// A draw through a geometry pipeline ([`Stream::draw_geometry`]).
    DrawGeometry = 19,
    /// A texture region into another texture ([`Stream::copy_texture`]).
    CopyTexture = 20,
    /// ExecuteIndirect of one argument ([`Stream::indirect`]).
    Indirect = 21,
    /// The title's vertex buffers ([`Stream::vertex_buffers`]).
    VertexBuffers = 22,
    /// Depth-twin sync between a depth/stencil texture and its compute UAV twin.
    SyncDepth = 23,
    /// `VICTORY_AMBIENT=estimate` compute pass (keep/mean/place/gather/raise/air/hold).
    Ambient = 24,
    /// Clear a UAV buffer (u32 pattern) or writable texture (2D/2DArray/3D float/uint/sint).
    ClearUav = 25,
    /// GPU-side rectangle-list vertex expansion for an indirect non-indexed draw.
    ExpandRectsIndirect = 26,
    /// A bilinear upscale of one texture into another.
    SpatialUpscale = 27,
    /// A MetalFX temporal (or spatial) upscale: colour, depth, motion, exposure, reactive mask,
    /// output, the sizes, jitter, motion-vector scale, pre-exposure and sharpness, flags.
    TemporalUpscale = 28,
    /// `VICTORY_METAL_RT`: builds a Metal bottom-level structure ([`Stream::build_bottom`]).
    BuildBottom = 29,
    /// `VICTORY_METAL_RT`: builds a Metal top-level structure of indirect instances ([`Stream::build_top`]).
    BuildTop = 30,
    /// `VICTORY_METAL_RT_VIEW`: traces the map of a top level into the bridge's view texture ([`Stream::rt_view`]).
    RtView = 31,
    /// `VICTORY_METAL_RT_DECODE`: decodes a console input format for the build that follows ([`Stream::rt_decode`]).
    RtDecode = 32,
    /// `VICTORY_METAL_RT_POSITIONS_MB`: copies a geometry's triangles' positions into the pool ([`Stream::rt_positions`]).
    RtPositions = 33,
    /// `VICTORY_METAL_RT_COPY`: copies a Metal structure into another, compacted or not ([`Stream::rt_copy`]).
    RtCopy = 34,
    /// `VICTORY_METAL_RT_COMPACT`: writes a structure's compacted size into a buffer ([`Stream::rt_size`]).
    RtSize = 35,
    /// `VICTORY_DRAIN_BEFORE`: the command buffer is committed here; with 1, the encoding thread
    /// waits until the GPU has run it ([`Stream::drain`]).
    Drain = 42,
    // 27-42 are WinMac's commands; ours follow them (as in `metal-bridge.sh`).
    /// `VICTORY_METAL_QUEUE_CHAINS`: the commands after it are a title queue's (chain index, D3D12 list type,
    /// flags); written by `metal::queue` between segments, never recorded into a list.
    Chain = 43,
    /// `VICTORY_METAL_MESH_CV`: the mesh ExecuteIndirect right after it may
    /// run as its pipeline's twin ([`Stream::mesh_cv`]): compute pipeline,
    /// vertex + pixel pipeline, threads per group, bytes per group, vertices
    /// per group, byte of the output address in the compute arguments (the
    /// stage 4 [`Kind::Args`] before it).
    MeshCv = 44,
    /// `VICTORY_METAL_MESH_MERGE=1`: the mesh ExecuteIndirect right after it
    /// may be drawn with its neighbours as one draw of the pipeline's merged
    /// twin ([`Stream::mesh_merge`]): twin pipeline, bytes of user data in the
    /// mesh and pixel stages' arguments, and the byte in each stage's twin
    /// arguments where the merge table's address goes (`u32::MAX`: none).
    MeshMerge = 45,
    /// Diagnostic begin/end of an occlusion scope, recording, heap and index.
    VisibilityScope = 46,
}

/// The pass of [`Stream::rt_decode`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum RtPass {
    /// Index format 53 as 16-bit indices: 12 bytes a pair of triangles.
    Indices = 0,
    /// Vertex format 16 as packed float3: 12 bytes a vertex.
    Positions = 1,
}

/// One geometry of a bottom level as the library reads it ([`Stream::build_bottom`]): vertex
/// buffer, offset, stride, `MTLAttributeFormat`, index buffer, offset, index type (0 none, 1
/// 16-bit, 2 32-bit), triangles, opaque, transform buffer (0: none), its offset (48 bytes,
/// row-major), the bytes the build reads of the vertex buffer from its offset, and of the
/// index buffer (the library builds a geometry whose buffer is shorter with no triangle).
pub(crate) type RtGeometry = [u64; 13];

/// Operands of a bottom level's build ahead of its geometries ([`Stream::build_bottom`]).
pub(crate) const RT_BOTTOM_HEAD: usize = 5;
/// The operands of a positions' copy ahead of its geometry's words.
pub(crate) const RT_POSITIONS_HEAD: usize = 6;
/// [`Stream::build_bottom`]'s usage bit for a refit where the structure stands (the library's `RT_REFIT`).
pub(crate) const RT_REFIT: u64 = 0x100;
/// Words of a geometry.
pub(crate) const RT_GEOMETRY: usize = 13;

/// What an indirect execution runs per record ([`Stream::indirect`]).
pub(crate) enum Indirect<'a> {
    Draw { primitive: u64 },
    Indexed { primitive: u64, wide: bool, index: (Handle, u64) },
    Dispatch { pipeline: Handle, threads: [u64; 3], heaps: (Handle, Handle), arguments: &'a [u8] },
    Mesh { threads: [u64; 3] },
    Geometry { sizes: GeometrySizes, indices: Option<GeometryIndices> },
    /// Non-indexed `RECTANGLE_LIST` drawn through a native 6-vertex-per-rect
    /// vertex shader (`VICTORY_METAL_RECT_VS=1`): clamp converts `count` (3/rect)
    /// to `(count / 3) * 6` and `start` to `(start / 3) * 6`, drawn as triangles.
    RectDraw,
}

/// A render pass attachment: texture, mip level, array slice, load (0 load,
/// 1 clear, 2 don't care) and store (0 store, 1 don't care).
#[derive(Clone, Copy, Debug, Default)]
pub(crate) struct Attachment {
    pub(crate) texture: Handle,
    pub(crate) level: u16,
    pub(crate) slice: u16,
    pub(crate) load: u8,
    pub(crate) store: u8,
}

impl Attachment {
    fn place(&self) -> u64 {
        u64::from(self.level) | u64::from(self.slice) << 16
    }

    fn actions(&self) -> u64 {
        u64::from(self.load) | u64::from(self.store) << 8
    }
}

/// A Metal shader stage of a render pipeline.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(u64)]
pub(crate) enum RenderStage {
    Vertex = 0,
    Fragment = 1,
    Mesh = 2,
    /// A geometry pipeline's vertex program (the converter's emulation).
    Object = 3,
    /// `VICTORY_METAL_MESH_CV`: a mesh pipeline twin's compute program
    /// ([`Kind::MeshCv`]); the bridge binds them in its own encoder.
    CvCompute = 4,
}

/// A geometry pipeline's draw sizes (`Metal::render_pipeline`): vertices per
/// object thread group, input triangles per mesh thread group, instances of
/// the geometry program.
pub(crate) type GeometrySizes = [u64; 3];

/// A geometry draw's indices: 16-bit or 32-bit (`wide`), at a GPU address.
#[derive(Clone, Copy, Debug)]
pub(crate) struct GeometryIndices {
    pub(crate) wide: bool,
    pub(crate) address: u64,
}

/// Two floats as one word, the first in the low half.
fn pair(a: f32, b: f32) -> u64 {
    u64::from(a.to_bits()) | u64::from(b.to_bits()) << 32
}

/// A handle the library handed out (a retained object), as it sees it.
pub(crate) type Handle = u64;

/// Where a title address resolved when the stream was recorded went in it,
/// to resolve again when it is submitted ([`Stream::resolved`]).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Fix {
    /// `words[handle]` a buffer, `words[offset]` the byte offset in it.
    Place { handle: usize, offset: usize },
    /// `words[word]` a GPU address.
    Gpu { word: usize },
    /// The 8 bytes at byte `byte` of argument unit `unit`: a GPU address.
    Bytes { unit: usize, byte: usize },
    /// The 4 bytes at byte `byte` of argument unit `unit`: a root view's
    /// heap pair index (`pages::pair_index_of(first, id) + uav`).
    PairIndex { unit: usize, byte: usize, first: u32, uav: bool },
    /// The 4 bytes at byte `byte` of argument unit `unit`: a root view's
    /// byte offset in its wrap.
    WrapOffset { unit: usize, byte: usize },
}

/// One argument-buffer fixup collected while building a stage's arguments.
#[derive(Clone, Copy, Debug)]
pub(crate) enum ArgFix {
    Gpu { byte: usize, va: u64, len: u64 },
    PairIndex { byte: usize, va: u64, first: u32, uav: bool },
    WrapOffset { byte: usize, va: u64 },
}

/// A title address (`va`, `len` bytes from it) and where it went.
#[derive(Clone, Copy, Debug)]
pub(crate) struct Fixup {
    pub(crate) va: u64,
    pub(crate) len: u64,
    pub(crate) fix: Fix,
}

/// A recorded stream.
#[derive(Default)]
pub(crate) struct Stream {
    words: Vec<u64>,
    /// Root-argument bytes, 16-byte aligned per dispatch.
    bytes: Vec<u128>,
    /// (word index of an argument address, its offset in `bytes` in units of 16 bytes).
    patches: Vec<(usize, usize)>,
    commands: usize,
    /// Title addresses its commands name. A title records a list once and
    /// may execute it frames on, after remapping pages behind those
    /// addresses: as on D3D12, an address means what is mapped there when
    /// the GPU runs it, so each is resolved again at submission (resolved
    /// once, a list kept GPU addresses of pages the title had given to
    /// other data: the GPU wrote into it and the title crashed, and
    /// released ones faulted the GPU).
    fixups: Vec<Fixup>,
    /// The first operand word of the last command recorded.
    last_op: usize,
    /// The argument unit the last command kept.
    last_kept: usize,
    /// Whether the most recently pushed command was a barrier (deduplicates consecutive barriers).
    last_barrier: bool,
}

impl Stream {
    /// Encoded header word of a standalone `Kind::Barrier` command.
    pub(crate) const BARRIER_WORD: u64 = Kind::Barrier as u64 | (1u64 << 16);
    /// Header word of a `Kind::Chain` command (three operands follow).
    pub(crate) const CHAIN_WORD: u64 = Kind::Chain as u64 | (4u64 << 16);

    fn push(&mut self, kind: Kind, operands: &[u64]) {
        self.last_barrier = matches!(kind, Kind::Barrier);
        self.last_op = self.words.len() + 1;
        let len = operands.len() as u64 + 1;
        self.words.push(kind as u64 | len << 16);
        self.words.extend_from_slice(operands);
        self.commands += 1;
    }

    pub(crate) fn spatial_upscale(&mut self, src: Handle, dst: Handle, input: [u32; 2], output: [u32; 2]) {
        self.push(Kind::SpatialUpscale, &[src, dst, input[0].into(), input[1].into(), output[0].into(), output[1].into()]);
    }

    #[allow(clippy::too_many_arguments)]
    pub(crate) fn temporal_upscale(
        &mut self,
        color: Handle,
        depth: Handle,
        motion: Handle,
        exposure: Handle,
        reactive: Handle,
        dst: Handle,
        input: [u32; 2],
        output: [u32; 2],
        max_render: [u32; 2],
        jitter: [f32; 2],
        mv_scale: [f32; 2],
        pre_exposure: f32,
        sharpness: f32,
        camera: [f32; 4],
        flags: u64,
    ) {
        let pack_u32 = |lo: u32, hi: u32| u64::from(lo) | (u64::from(hi) << 32);
        let pack_f32 = |lo: f32, hi: f32| pack_u32(lo.to_bits(), hi.to_bits());
        self.push(
            Kind::TemporalUpscale,
            &[
                color,
                depth,
                motion,
                exposure,
                reactive,
                dst,
                pack_u32(input[0], input[1]),
                pack_u32(output[0], output[1]),
                pack_u32(max_render[0], max_render[1]),
                pack_f32(jitter[0], jitter[1]),
                pack_f32(mv_scale[0], mv_scale[1]),
                pack_f32(pre_exposure, sharpness),
                flags,
                pack_f32(camera[0], camera[1]),
                pack_f32(camera[2], camera[3]),
            ],
        );
    }

    /// Builds Metal structure `structure` as a bottom level of `geometries` (in their order: a
    /// geometry's index is its place), with `scratch` bytes of the library's scratch. A
    /// geometry's vertex buffer is operands `5 + 13 * i` and `6 + 13 * i`, its index buffer
    /// `9 + 13 * i` and `10 + 13 * i`, for [`Stream::fix_place`]. `unmapped`: the buffer a
    /// title address that is no longer mapped resolves to at submission (0: none); a
    /// geometry that names it is built with no triangle.
    pub(crate) fn build_bottom(&mut self, structure: Handle, usage: u64, scratch: u64, unmapped: Handle, geometries: &[RtGeometry]) {
        let mut o = Vec::with_capacity(RT_BOTTOM_HEAD + RT_GEOMETRY * geometries.len());
        o.extend([structure, usage, scratch, geometries.len() as u64, unmapped]);
        for g in geometries {
            o.extend_from_slice(g);
        }
        self.push(Kind::BuildBottom, &o);
    }

    /// Builds Metal structure `structure` as a top level of the indirect instance records at
    /// `instances` (buffer, offset; 72 bytes each, 3x4 transforms row-major), as many as the
    /// dword at `count` says and at most `most`.
    pub(crate) fn build_top(&mut self, structure: Handle, usage: u64, scratch: u64, instances: (Handle, u64), count: (Handle, u64), most: u64) {
        self.push(Kind::BuildTop, &[structure, usage, scratch, instances.0, instances.1, count.0, count.1, most]);
    }

    /// Decodes a console input format with a compute pass of the library's (`DECODE`
    /// and `POSITIONS`), from `source` (buffer, offset: operands 1 and 2, for
    /// [`Stream::fix_place`]) into `out` (a layer buffer, an offset on 4 bytes). `count`:
    /// triangles or vertices. `argument`: the corner swap (indices), the vertices' stride
    /// (positions). `most`: an index of it or more makes its triangle 0 0 0 (0: any index is kept).
    /// `unmapped`: as for [`Stream::build_bottom`]; such a source is read as zeros.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn rt_decode(&mut self, pass: RtPass, source: (Handle, u64), out: (Handle, u64), count: u32, argument: u32, most: u32, unmapped: Handle) {
        self.push(Kind::RtDecode, &[pass as u64, source.0, source.1, out.0, out.1, u64::from(count), u64::from(argument), u64::from(most), unmapped]);
    }

    /// Copies Metal structure `from` into `to`: a clone (`to` of `from`'s size or more), or compacted
    /// (`to` of the compacted size [`Stream::rt_size`] gave, or more).
    pub(crate) fn rt_copy(&mut self, to: Handle, from: Handle, compact: bool) {
        self.push(Kind::RtCopy, &[to, from, u64::from(compact)]);
    }

    /// Writes the compacted size of `structure`, built earlier on this list or before, as a dword
    /// at `at` (a layer buffer, an offset on 4 bytes).
    pub(crate) fn rt_size(&mut self, structure: Handle, at: (Handle, u64)) {
        self.push(Kind::RtSize, &[structure, at.0, at.1]);
    }

    /// Copies the positions of the triangles of one geometry of a bottom level (`geometry`, its words as
    /// [`Stream::build_bottom`] takes them: operands [`RT_POSITIONS_HEAD`] on, for [`Stream::fix_place`]) into its
    /// copy in the positions' pool: `pool` is the pool's buffer and the copy's offset, `header` the bytes of the
    /// copy's header, `first` the geometry's first triangle in the copy, `vertices` its vertices. `unmapped`: as
    /// for [`Stream::build_bottom`]; such a source is read as zeros.
    pub(crate) fn rt_positions(&mut self, pool: (Handle, u64), header: u64, first: u64, vertices: u32, unmapped: Handle, geometry: &RtGeometry) {
        let mut o = Vec::with_capacity(RT_POSITIONS_HEAD + RT_GEOMETRY);
        o.extend([pool.0, pool.1, header, first, u64::from(vertices), unmapped]);
        o.extend_from_slice(geometry);
        self.push(Kind::RtPositions, &o);
    }

    /// Traces top level `top` straight down into the library's view texture of `size` texels:
    /// `view` is the centre's x and y, half the square's side, the z the rays start at, and the
    /// z range the colours' brightness runs over. `counts` (buffer, offset) gets two dwords
    /// added to: the rays that hit, and the sum of the hit instances' user IDs.
    pub(crate) fn rt_view(&mut self, top: Handle, counts: Option<(Handle, u64)>, size: [u32; 2], view: [f32; 6]) {
        let (buffer, offset) = counts.unwrap_or((0, 0));
        self.push(
            Kind::RtView,
            &[
                top,
                buffer,
                offset,
                u64::from(size[0]) | u64::from(size[1]) << 32,
                pair(view[0], view[1]),
                pair(view[2], view[3]),
                pair(view[4], view[5]),
            ],
        );
    }

    /// Copies `arguments` into the stream's bytes; their place, for a patch.
    fn keep(&mut self, arguments: &[u8]) -> usize {
        let at = self.bytes.len();
        self.last_kept = at;
        let units = arguments.len().div_ceil(16);
        self.bytes.resize(at + units, 0);
        // SAFETY: `bytes` has `units * 16` bytes from `at`; u128 has no
        // invalid bit patterns.
        unsafe {
            std::ptr::copy_nonoverlapping(arguments.as_ptr(), self.bytes.as_mut_ptr().add(at).cast::<u8>(), arguments.len());
        }
        at
    }

    /// A compute dispatch of `pipeline` (its thread-group size `threads`)
    /// with the heaps bound at buffers 0 and 1 and `arguments` at 2.
    pub(crate) fn dispatch(
        &mut self,
        pipeline: Handle,
        threads: [u64; 3],
        heaps: (Handle, Handle),
        arguments: &[u8],
        groups: [u32; 3],
    ) {
        let at = self.keep(arguments);
        self.patches.push((self.words.len() + 4, at));
        self.push(
            Kind::Dispatch,
            &[
                pipeline,
                heaps.0,
                heaps.1,
                0,
                arguments.len() as u64,
                u64::from(groups[0]),
                u64::from(groups[1]),
                u64::from(groups[2]),
                threads[0],
                threads[1],
                threads[2],
            ],
        );
    }

    pub(crate) fn barrier(&mut self) {
        if !self.last_barrier {
            self.push(Kind::Barrier, &[]);
        }
    }

    pub(crate) fn copy(&mut self, from: (Handle, u64), to: (Handle, u64), bytes: u64) {
        self.push(Kind::Copy, &[from.0, from.1, to.0, to.1, bytes]);
    }

    /// ExecuteIndirect of one argument: `records` records `stride` bytes
    /// apart at `at` (buffer, offset), or as many of them as the count word
    /// at `count` says; the library clamps them on the GPU before they run
    /// (`widest`: the most groups in x a dispatch runs).
    pub(crate) fn indirect(
        &mut self,
        what: Indirect<'_>,
        at: (Handle, u64),
        stride: u32,
        records: u32,
        count: Option<(Handle, u64)>,
        widest: u32,
    ) {
        let (kind, rest) = match what {
            Indirect::Draw { primitive } => (0, [primitive, 0, 0, 0, 0, 0, 0, 0]),
            Indirect::Indexed { primitive, wide, index } => (1, [primitive, u64::from(wide), index.0, index.1, 0, 0, 0, 0]),
            Indirect::Dispatch { pipeline, threads, heaps, arguments } => {
                let keep = self.keep(arguments);
                // The arguments' address: operand 11, after the header.
                self.patches.push((self.words.len() + 12, keep));
                (2, [pipeline, heaps.0, heaps.1, 0, arguments.len() as u64, threads[0], threads[1], threads[2]])
            }
            Indirect::Mesh { threads } => (3, [threads[0], threads[1], threads[2], 0, 0, 0, 0, 0]),
            Indirect::Geometry { sizes, indices } => match indices {
                None => (4, [sizes[0], sizes[1], sizes[2], 0, 0, 0, 0, 0]),
                Some(i) => (5, [sizes[0], sizes[1], sizes[2], if i.wide { 2 } else { 1 }, i.address, 0, 0, 0]),
            },
            Indirect::RectDraw => (6, [3, 0, 0, 0, 0, 0, 0, 0]),
        };
        let (count, count_at) = count.unwrap_or((0, 0));
        let words = [
            kind,
            at.0,
            at.1,
            u64::from(stride),
            u64::from(records),
            count,
            count_at,
            u64::from(widest),
            rest[0],
            rest[1],
            rest[2],
            rest[3],
            rest[4],
            rest[5],
            rest[6],
            rest[7],
        ];
        self.push(Kind::Indirect, &words);
    }

    /// Binds vertex buffers for a pipeline with an input layout: per title
    /// slot, the buffer, offset and stride.
    pub(crate) fn vertex_buffers(&mut self, buffers: &[(u32, Handle, u64, u32)]) {
        let mut words = [0u64; 1 + 4 * 16];
        let n = buffers.len().min(16);
        words[0] = n as u64;
        for (i, &(slot, handle, offset, stride)) in buffers[..n].iter().enumerate() {
            let base = 1 + 4 * i;
            words[base] = u64::from(slot);
            words[base + 1] = handle;
            words[base + 2] = offset;
            words[base + 3] = u64::from(stride);
        }
        self.push(Kind::VertexBuffers, &words[..1 + 4 * n]);
    }

    /// Copies `size` texels of `from` (texture, level, slice) at `origin`
    /// into `to` (texture, level, slice) at `at`; same pixel format.
    pub(crate) fn copy_texture(&mut self, from: (Handle, u32, u32), origin: [u32; 3], size: [u32; 3], to: (Handle, u32, u32), at: [u32; 3]) {
        let w = |v: u32| u64::from(v);
        self.push(
            Kind::CopyTexture,
            &[
                from.0,
                w(from.2),
                w(from.1),
                w(origin[0]),
                w(origin[1]),
                w(origin[2]),
                w(size[0]),
                w(size[1]),
                w(size[2]),
                to.0,
                w(to.2),
                w(to.1),
                w(at[0]),
                w(at[1]),
                w(at[2]),
            ],
        );
    }

    pub(crate) fn fill(&mut self, buffer: Handle, offset: u64, bytes: u64, value: u8) {
        self.push(Kind::Fill, &[buffer, offset, bytes, u64::from(value)]);
    }

    /// Begins a render pass on up to 8 colour targets (their clear colours
    /// beside them), a depth and a stencil target; `size` and `samples` (and
    /// `layers`) matter when it has no target.
    pub(crate) fn pass(
        &mut self,
        colors: &[(Attachment, [f32; 4])],
        depth: Option<(Attachment, f32)>,
        stencil: Option<(Attachment, u8)>,
        size: (u32, u32),
        samples: u32,
        layers: u32,
    ) {
        let mut o = [0u64; 52];
        for (i, (a, c)) in colors.iter().take(8).enumerate() {
            o[5 * i..5 * i + 5].copy_from_slice(&[a.texture, a.place(), a.actions(), pair(c[0], c[1]), pair(c[2], c[3])]);
        }
        if let Some((a, clear)) = depth {
            o[40..44].copy_from_slice(&[a.texture, a.place(), a.actions(), u64::from(clear.to_bits())]);
        }
        if let Some((a, clear)) = stencil {
            o[44..48].copy_from_slice(&[a.texture, a.place(), a.actions(), u64::from(clear)]);
        }
        o[48..52].copy_from_slice(&[u64::from(size.0), u64::from(size.1), u64::from(samples), u64::from(layers)]);
        self.push(Kind::Pass, &o);
    }

    pub(crate) fn end_pass(&mut self) {
        self.push(Kind::EndPass, &[]);
    }

    pub(crate) fn render_pipeline(&mut self, pipeline: Handle, depth_stencil: Handle) {
        self.push(Kind::RenderPipeline, &[pipeline, depth_stencil]);
    }

    /// Cull (`MTLCullMode`), winding (`MTLWinding`), fill
    /// (`MTLTriangleFillMode`), depth bias, slope and clamp, depth clip
    /// (`MTLDepthClipMode`).
    pub(crate) fn raster(&mut self, cull: u64, winding: u64, fill: u64, bias: [f32; 3], clip: u64) {
        let b = bias.map(|f| u64::from(f.to_bits()));
        self.push(Kind::Raster, &[cull, winding, fill, b[0], b[1], b[2], clip]);
    }

    /// Viewports: x, y, width, height, near, far each.
    pub(crate) fn viewports(&mut self, viewports: &[[f32; 6]]) {
        let mut o = vec![viewports.len() as u64];
        for v in viewports {
            o.extend([pair(v[0], v[1]), pair(v[2], v[3]), pair(v[4], v[5])]);
        }
        self.push(Kind::Viewports, &o);
    }

    /// Scissor rectangles: x, y, width, height each.
    pub(crate) fn scissors(&mut self, rects: &[[u32; 4]]) {
        let mut o = vec![rects.len() as u64];
        for r in rects {
            o.extend([u64::from(r[0]) | u64::from(r[1]) << 32, u64::from(r[2]) | u64::from(r[3]) << 32]);
        }
        self.push(Kind::Scissors, &o);
    }

    pub(crate) fn blend_color(&mut self, c: [f32; 4]) {
        self.push(Kind::BlendColor, &[pair(c[0], c[1]), pair(c[2], c[3])]);
    }

    pub(crate) fn stencil_ref(&mut self, front: u32, back: u32) {
        self.push(Kind::StencilRef, &[u64::from(front), u64::from(back)]);
    }

    /// Commits the command buffer here ([`Kind::Drain`]); `wait`: and waits for the GPU to run it.
    pub(crate) fn drain(&mut self, wait: bool) {
        self.push(Kind::Drain, &[u64::from(wait)]);
    }

    /// One stage's root arguments (at buffer 2) and heaps (at 0 and 1).
    pub(crate) fn args(&mut self, stage: RenderStage, heaps: (Handle, Handle), arguments: &[u8]) {
        let at = self.keep(arguments);
        self.patches.push((self.words.len() + 2, at));
        self.push(Kind::Args, &[stage as u64, 0, arguments.len() as u64, heaps.0, heaps.1]);
    }

    /// `VICTORY_METAL_MESH_CV`: the next mesh ExecuteIndirect or direct mesh
    /// draw may run as the twin `compute` + `render` ([`Kind::MeshCv`]); its
    /// compute arguments are the stage 4 [`Kind::Args`] before this.
    /// When `igroup_bytes != 0`, draws indexed (`drawIndexedPrimitives`) with
    /// `vgroup_bytes` per group of vertices and `igroup_bytes` per group of
    /// 32-bit indices; otherwise draws non-indexed using `block`.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn mesh_cv(
        &mut self,
        compute: Handle,
        render: Handle,
        threads: u32,
        block: u32,
        group_vertices: u32,
        out_at: u32,
        vgroup_bytes: u32,
        igroup_bytes: u32,
    ) {
        let indexed_pack = u64::from(vgroup_bytes) | (u64::from(igroup_bytes) << 32);
        self.push(
            Kind::MeshCv,
            &[compute, render, u64::from(threads), u64::from(block), u64::from(group_vertices), u64::from(out_at), indexed_pack],
        );
    }

    /// `VICTORY_METAL_MESH_MERGE=1`: the next mesh ExecuteIndirect may be
    /// merged with its neighbours ([`Kind::MeshMerge`];
    /// `crate::pipeline::metal::MergeTwin`).
    pub(crate) fn mesh_merge(&mut self, twin: Handle, user_bytes: [u32; 2], table_at: [u32; 2]) {
        self.push(
            Kind::MeshMerge,
            &[twin, u64::from(user_bytes[0]), u64::from(user_bytes[1]), u64::from(table_at[0]), u64::from(table_at[1])],
        );
    }

    pub(crate) fn visibility_scope(&mut self, begin: bool, recording: u64, heap: u64, index: u32) {
        self.push(Kind::VisibilityScope, &[u64::from(begin), recording, heap, u64::from(index)]);
    }

    /// A diagnostic marker cannot make a segment with no original GPU work
    /// require a new command buffer for its existing completion writes.
    pub(crate) fn discard_visibility_only(&mut self) {
        let commands = self.words.chunks_exact(5);
        if commands.remainder().is_empty()
            && commands.into_iter().all(|words| words[0] == (Kind::VisibilityScope as u64 | 5 << 16))
        {
            *self = Self::default();
        }
    }

    /// `VICTORY_METAL_MESH_CV`: a [`Kind::MeshCv`] of compute pipeline 0: the
    /// next mesh draw's pipeline has no twin made yet (or a refused one), so
    /// the bridge draws no twins from the frame after this one's until a frame
    /// without one has passed (`crate::pipeline::metal::CvDraw::Hold`).
    pub(crate) fn mesh_cv_hold(&mut self) {
        self.push(Kind::MeshCv, &[0; 7]);
    }

    /// Non-indexed draw: `MTLPrimitiveType`, first vertex, vertices,
    /// instances, first instance.
    pub(crate) fn draw(&mut self, primitive: u64, start: u32, count: u32, instances: u32, base_instance: u32) {
        self.push(
            Kind::Draw,
            &[primitive, u64::from(start), u64::from(count), u64::from(instances), u64::from(base_instance)],
        );
    }

    /// Indexed draw from `index` (buffer, byte offset), 32-bit indices when
    /// `wide`.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn draw_indexed(
        &mut self,
        primitive: u64,
        count: u32,
        wide: bool,
        index: (Handle, u64),
        instances: u32,
        base_vertex: i32,
        base_instance: u32,
    ) {
        self.push(
            Kind::DrawIndexed,
            &[
                primitive,
                u64::from(count),
                u64::from(wide),
                index.0,
                index.1,
                u64::from(instances),
                base_vertex as i64 as u64,
                u64::from(base_instance),
            ],
        );
    }

    /// Mesh thread groups, each of `threads` (the program's group size).
    /// A triangle-list draw through a geometry pipeline with `sizes`:
    /// `count` vertices (or indices) per instance from `first`; indexed
    /// draws add `base_vertex`.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn draw_geometry(
        &mut self,
        sizes: GeometrySizes,
        indices: Option<GeometryIndices>,
        count: u32,
        instances: u32,
        first: u32,
        base_vertex: i32,
        base_instance: u32,
    ) {
        let (kind, address) = indices.map_or((0, 0), |i| (if i.wide { 2 } else { 1 }, i.address));
        self.push(
            Kind::DrawGeometry,
            &[
                kind,
                address,
                u64::from(count),
                u64::from(instances),
                u64::from(first),
                base_vertex as i64 as u64,
                u64::from(base_instance),
                sizes[0],
                sizes[1],
                sizes[2],
            ],
        );
    }

    pub(crate) fn draw_mesh(&mut self, groups: [u32; 3], threads: [u64; 3]) {
        self.push(
            Kind::DrawMesh,
            &[u64::from(groups[0]), u64::from(groups[1]), u64::from(groups[2]), threads[0], threads[1], threads[2]],
        );
    }

    /// Converts/copies between a 2D depth/stencil view and its compute-writable twin.
    /// `mode`: 0 u16->depth, 1 depth->u16, 2 u32->depth, 3 depth->u32, 4 u8->stencil, 5 stencil->u8.
    pub(crate) fn sync_depth(&mut self, mode: u64, src: Handle, dst: Handle, width: u32, height: u32) {
        self.push(Kind::SyncDepth, &[mode, src, dst, u64::from(width), u64::from(height)]);
    }

    /// Dispatches one `VICTORY_AMBIENT=estimate` pass (`pass`: 0 keep, 1 mean,
    /// 2 place, 3 gather, 4 raise, 5 air, 6 hold) with constants bytes copied into
    /// the stream.
    pub(crate) fn ambient(&mut self, pass: u64, uav: Handle, srv: Handle, sky: Handle, groups: [u32; 3], constants: &[u8]) {
        let at = self.keep(constants);
        // Header + pass(1) + uav(2) + srv(3) + sky(4) + gx(5) + gy(6) + gz(7) + const_ptr(8) + const_len(9)
        self.patches.push((self.words.len() + 8, at));
        self.push(
            Kind::Ambient,
            &[
                pass,
                uav,
                srv,
                sky,
                u64::from(groups[0]),
                u64::from(groups[1]),
                u64::from(groups[2]),
                0,
                constants.len() as u64,
            ],
        );
    }

    /// Clears a UAV buffer (`mode == 0`) or writable texture view (`mode 1..=9`).
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn clear_uav(&mut self, mode: u64, handle: Handle, p2: u64, p3: u64, p4: u64, values: [u32; 4]) {
        self.push(
            Kind::ClearUav,
            &[
                mode,
                handle,
                p2,
                p3,
                p4,
                u64::from(values[0]) | (u64::from(values[1]) << 32),
                u64::from(values[2]) | (u64::from(values[3]) << 32),
            ],
        );
    }

    /// Schedules GPU-side rectangle-list vertex expansion before the open pass
    /// for the immediately following indirect draw (indexed or non-indexed), and
    /// binds the expanded vertex buffer at `slot` during the pass.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn expand_rects_indirect(
        &mut self,
        slot: u32,
        src_buf: Handle,
        src_off: u64,
        stride: u32,
        src_verts: u32,
        max_rects: u32,
        index: Option<(Handle, u64, bool)>,
        elems: &[u64],
    ) {
        let n = elems.len().min(16);
        let mut words = [0u64; 8 + 16];
        let (idx_buf, idx_off, flags) = match index {
            Some((h, off, wide)) => (h, off, (1u64 << 33) | (u64::from(wide) << 32)),
            None => (0, 0, 0),
        };
        words[0] = u64::from(slot) | flags;
        words[1] = src_buf;
        words[2] = src_off;
        words[3] = u64::from(stride) | (u64::from(src_verts) << 32);
        words[4] = u64::from(max_rects);
        words[5] = n as u64;
        words[6] = idx_buf;
        words[7] = idx_off;
        words[8..8 + n].copy_from_slice(&elems[..n]);
        self.push(Kind::ExpandRectsIndirect, &words[..8 + n]);
    }

    /// Copies rows from `buffer` at `offset` (`row` bytes apart, `image`
    /// bytes per depth slice) into `size` texels of `texture`'s level and
    /// slice at `origin`.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn upload(
        &mut self,
        buffer: Handle,
        offset: u64,
        row: u64,
        image: u64,
        texture: Handle,
        level: u32,
        slice: u32,
        origin: [u32; 3],
        size: [u32; 3],
    ) {
        let o = origin.map(u64::from);
        let n = size.map(u64::from);
        self.push(
            Kind::Upload,
            &[buffer, offset, row, image, texture, u64::from(level), u64::from(slice), o[0], o[1], o[2], n[0], n[1], n[2]],
        );
    }

    /// Copies `size` texels of `texture`'s level and slice at `origin` into
    /// `buffer` at `offset`, `row` bytes apart (`image` per depth slice).
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn download(
        &mut self,
        texture: Handle,
        level: u32,
        slice: u32,
        origin: [u32; 3],
        size: [u32; 3],
        buffer: Handle,
        offset: u64,
        row: u64,
        image: u64,
    ) {
        let o = origin.map(u64::from);
        let n = size.map(u64::from);
        self.push(
            Kind::Download,
            &[texture, u64::from(level), u64::from(slice), o[0], o[1], o[2], n[0], n[1], n[2], buffer, offset, row, image],
        );
    }

    /// [`Stream::download`] of one plane of a depth-stencil texture: its
    /// depth (`stencil` false, four bytes a texel for Depth32Float_Stencil8)
    /// or its stencil (one byte), as Metal's blit options
    /// `DepthFromDepthStencil` (1) and `StencilFromDepthStencil` (2) read
    /// them. The option rides in a 14th operand.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn download_plane(
        &mut self,
        texture: Handle,
        level: u32,
        slice: u32,
        origin: [u32; 3],
        size: [u32; 3],
        buffer: Handle,
        offset: u64,
        row: u64,
        image: u64,
        stencil: bool,
    ) {
        let o = origin.map(u64::from);
        let n = size.map(u64::from);
        let option = if stencil { 2 } else { 1 };
        self.push(
            Kind::Download,
            &[texture, u64::from(level), u64::from(slice), o[0], o[1], o[2], n[0], n[1], n[2], buffer, offset, row, image, option],
        );
    }

    /// Commands recorded.
    #[cfg(test)]
    pub(crate) fn commands(&self) -> usize {
        self.commands
    }

    pub(crate) fn is_empty(&self) -> bool {
        self.commands == 0
    }

    /// The last command's operands `handle` and `offset` (a buffer and an
    /// offset in it) hold where title address `va` (`len` bytes) is.
    pub(crate) fn fix_place(&mut self, handle: usize, offset: usize, va: u64, len: u64) {
        let fix = Fix::Place { handle: self.last_op + handle, offset: self.last_op + offset };
        self.fixups.push(Fixup { va, len, fix });
    }

    /// The last command's operand `operand` holds title address `va`'s GPU
    /// address.
    pub(crate) fn fix_gpu(&mut self, operand: usize, va: u64, len: u64) {
        self.fixups.push(Fixup { va, len, fix: Fix::Gpu { word: self.last_op + operand } });
    }

    /// The last command's argument bytes hold these title-address fixups.
    pub(crate) fn fix_bytes(&mut self, fixes: &[ArgFix]) {
        let unit = self.last_kept;
        for &f in fixes {
            let (va, len, fix) = match f {
                ArgFix::Gpu { byte, va, len } => (va, len, Fix::Bytes { unit, byte }),
                ArgFix::PairIndex { byte, va, first, uav } => (va, 1, Fix::PairIndex { unit, byte, first, uav }),
                ArgFix::WrapOffset { byte, va } => (va, 1, Fix::WrapOffset { unit, byte }),
            };
            self.fixups.push(Fixup { va, len, fix });
        }
    }

    /// The stream as it runs now: when a title address it names resolves
    /// elsewhere than recorded (`resolve`: `(va, len, root_view)` -> buffer,
    /// buffer offset, offset within its wrap/span, GPU address, and page-table
    /// pair id), its words and argument bytes with every one written in, the
    /// argument addresses sealed to those bytes; `None` when nothing moved.
    /// Valid while the returned bytes live.
    pub(crate) fn resolved(&self, resolve: impl Fn(u64, u64, bool) -> (Handle, u64, u64, u64, Option<u32>)) -> Option<(Vec<u64>, Vec<u128>)> {
        if self.fixups.is_empty() {
            return None;
        }
        let read_u64 = |bytes: &[u128], unit: usize, byte: usize| -> u64 {
            // SAFETY: inside the unit run the command kept (8 bytes at a
            // root parameter's offset).
            unsafe { bytes.as_ptr().cast::<u8>().add(unit * 16 + byte).cast::<u64>().read_unaligned() }
        };
        let read_u32 = |bytes: &[u128], unit: usize, byte: usize| -> u32 {
            // SAFETY: inside the unit run the command kept (4 bytes at a
            // root constant's offset).
            unsafe { bytes.as_ptr().cast::<u8>().add(unit * 16 + byte).cast::<u32>().read_unaligned() }
        };
        let mut last_root: Option<(u64, (Handle, u64, u64, u64, Option<u32>))> = None;
        let now: Vec<(Handle, u64, u64, u64, Option<u32>)> = self
            .fixups
            .iter()
            .map(|f| {
                if matches!(f.fix, Fix::PairIndex { .. } | Fix::WrapOffset { .. }) {
                    if let Some((va, res)) = last_root
                        && va == f.va
                    {
                        return res;
                    }
                    let res = resolve(f.va, f.len, true);
                    last_root = Some((f.va, res));
                    res
                } else {
                    resolve(f.va, f.len, false)
                }
            })
            .collect();
        let moved = self.fixups.iter().zip(&now).any(|(f, &(handle, offset, wrap_offset, gpu, id))| match f.fix {
            Fix::Place { handle: h, offset: o } => self.words[h] != handle || self.words[o] != offset,
            Fix::Gpu { word } => self.words[word] != gpu,
            Fix::Bytes { unit, byte } => read_u64(&self.bytes, unit, byte) != gpu,
            Fix::PairIndex { unit, byte, first, uav } => {
                read_u32(&self.bytes, unit, byte) != super::pages::pair_index_of(first, id) + u32::from(uav)
            }
            Fix::WrapOffset { unit, byte } => read_u32(&self.bytes, unit, byte) != wrap_offset as u32,
        });
        if !moved {
            return None;
        }
        let (mut words, mut bytes) = (self.words.clone(), self.bytes.clone());
        for (f, &(handle, offset, wrap_offset, gpu, id)) in self.fixups.iter().zip(&now) {
            match f.fix {
                Fix::Place { handle: h, offset: o } => (words[h], words[o]) = (handle, offset),
                Fix::Gpu { word } => words[word] = gpu,
                // SAFETY: as in `read_u64`.
                Fix::Bytes { unit, byte } => unsafe {
                    bytes.as_mut_ptr().cast::<u8>().add(unit * 16 + byte).cast::<u64>().write_unaligned(gpu);
                },
                // SAFETY: as in `read_u32`.
                Fix::PairIndex { unit, byte, first, uav } => unsafe {
                    let value = super::pages::pair_index_of(first, id) + u32::from(uav);
                    bytes.as_mut_ptr().cast::<u8>().add(unit * 16 + byte).cast::<u32>().write_unaligned(value);
                },
                // SAFETY: as in `read_u32`.
                Fix::WrapOffset { unit, byte } => unsafe {
                    bytes.as_mut_ptr().cast::<u8>().add(unit * 16 + byte).cast::<u32>().write_unaligned(wrap_offset as u32);
                },
            }
        }
        let base = bytes.as_ptr() as u64;
        for &(word, at) in &self.patches {
            words[word] = base + at as u64 * 16;
        }
        Some((words, bytes))
    }

    /// The words as they are: sealed once [`Stream::sealed`] ran and nothing
    /// was recorded since.
    pub(crate) fn words(&self) -> &[u64] {
        &self.words
    }

    /// Explicit buffer reads for the guest query census. Fixups name title
    /// addresses and the submitted words identify surviving native operands.
    pub(crate) fn visibility_query_inputs(
        &self,
        words: &[u64],
        mut visit: impl FnMut(usize, crate::query::metal_census::consumers::Use, crate::query::metal_census::consumers::Region),
    ) {
        use crate::query::metal_census::consumers::{Region, Use};
        let mut places = self.fixups.iter().filter_map(|f| match f.fix {
            Fix::Place { handle, .. } => Some((handle, f)),
            _ => None,
        }).peekable();
        let mut command = 0;
        while let Some(&header) = words.get(command) {
            let len = ((header >> 16) & 0xffff) as usize;
            let kind = header as u16;
            let end = command + len;
            if len == 0 || end > words.len() {
                return;
            }
            while let Some(&(handle, fix)) = places.peek() {
                if handle >= end {
                    break;
                }
                places.next();
                if handle <= command || words[handle] == 0 {
                    continue;
                }
                let usage = match (kind, len, handle - command) {
                    (k, 6, 1) if k == Kind::Copy as u16 && words[command + 3] != 0 => Use::BufferCopy,
                    (k, 17, 2) if k == Kind::Indirect as u16 => Use::IndirectRecords,
                    (k, 17, 6) if k == Kind::Indirect as u16 => Use::IndirectCount,
                    _ => continue,
                };
                if let Some(region) = Region::new(fix.va, fix.len) {
                    visit(command, usage, region);
                }
            }
            command = end;
        }
    }

    /// The words, with the argument addresses written in: valid while
    /// `self` lives unchanged (its buffers do not move when it does).
    pub(crate) fn sealed(&mut self) -> &[u64] {
        let base = self.bytes.as_ptr() as u64;
        for &(word, at) in &self.patches {
            self.words[word] = base + at as u64 * 16;
        }
        &self.words
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn title_addresses_resolve_again_at_submission() {
        let mut s = Stream::default();
        s.copy((7, 0x10), (8, 0x20), 32);
        s.fix_place(0, 1, 0x1000, 32);
        s.fix_place(2, 3, 0x2000, 32);
        let mut args = [0u8; 24];
        args[8..16].copy_from_slice(&0xaaaa_0000u64.to_le_bytes());
        s.dispatch(9, [64, 1, 1], (3, 4), &args, [1, 1, 1]);
        s.fix_bytes(&[ArgFix::Gpu { byte: 8, va: 0x3000, len: 4 }]);
        // Where they were recorded: nothing to patch.
        let same = |va: u64, _len: u64, _root: bool| match va {
            0x1000 => (7, 0x10, 0x10, 0, None),
            0x2000 => (8, 0x20, 0x20, 0, None),
            _ => (0, 0, 0, 0xaaaa_0000, None),
        };
        assert!(s.resolved(same).is_none());
        // The destination remapped: its place and the root view move.
        let moved = |va: u64, _len: u64, _root: bool| match va {
            0x1000 => (7, 0x10, 0x10, 0, None),
            0x2000 => (11, 0x40, 0x40, 0, None),
            _ => (0, 0, 0, 0xbbbb_0000, None),
        };
        let (words, bytes) = s.resolved(moved).expect("patched");
        assert_eq!(&words[1..5], &[7, 0x10, 11, 0x40], "the copy's destination");
        // The dispatch's argument address points into the patched bytes.
        let dispatch = 6;
        assert_eq!(words[dispatch + 4], bytes.as_ptr() as u64);
        // SAFETY: the first unit's 8 bytes at byte 8.
        let gpu = unsafe { bytes.as_ptr().cast::<u8>().add(8).cast::<u64>().read_unaligned() };
        assert_eq!(gpu, 0xbbbb_0000, "the root view's GPU address");
    }

    #[test]
    fn root_view_pair_and_offset_resolve_again_at_submission() {
        let mut s = Stream::default();
        let mut args = [0u8; 16];
        // Pair index for id=5 (first=100, uav=true -> 100 + 2*5 + 1 = 111) and offset 0x40.
        args[0..4].copy_from_slice(&111u32.to_le_bytes());
        args[4..8].copy_from_slice(&0x40u32.to_le_bytes());
        s.dispatch(9, [64, 1, 1], (3, 4), &args, [1, 1, 1]);
        s.fix_bytes(&[
            ArgFix::PairIndex { byte: 0, va: 0x4000, first: 100, uav: true },
            ArgFix::WrapOffset { byte: 4, va: 0x4000 },
        ]);
        assert!(s.resolved(|_, _, root| { assert!(root); (1, 0x10040, 0x40, 0, Some(5)) }).is_none());
        let (_, bytes) = s.resolved(|_, _, root| { assert!(root); (2, 0x20080, 0x80, 0, Some(9)) }).expect("patched");
        // SAFETY: the first unit's two dwords at bytes 0 and 4.
        let pair = unsafe { bytes.as_ptr().cast::<u32>().read_unaligned() };
        let offset = unsafe { bytes.as_ptr().cast::<u32>().add(1).read_unaligned() };
        assert_eq!((pair, offset), (119, 0x80));
    }

    #[test]
    fn commands_are_framed_and_argument_addresses_sealed_in() {
        let mut s = Stream::default();
        s.fill(7, 64, 128, 0xab);
        s.dispatch(9, [64, 1, 1], (3, 4), &[1u8; 20], [2, 1, 1]);
        s.barrier();
        s.copy((7, 0), (8, 16), 32);
        assert_eq!(s.commands(), 4);
        let base = s.bytes.as_ptr() as u64;
        let w = s.sealed().to_vec();
        assert_eq!(w[0], 4 | 5 << 16);
        assert_eq!(&w[1..5], &[7, 64, 128, 0xab]);
        assert_eq!(w[5], 1 | 12 << 16);
        assert_eq!(&w[6..9], &[9, 3, 4]);
        assert_eq!(w[9], base);
        assert_eq!(w[10], 20);
        assert_eq!(&w[11..17], &[2, 1, 1, 64, 1, 1]);
        assert_eq!(w[17], 2 | 1 << 16);
        assert_eq!(w[18], 3 | 6 << 16);
        // SAFETY: the sealed address points at the stream's own bytes.
        let copied = unsafe { std::slice::from_raw_parts(w[9] as *const u8, 20) };
        assert_eq!(copied, &[1u8; 20]);
    }

    #[test]
    fn structure_builds_are_framed_with_their_geometries_and_fix_ups() {
        // A bottom level of two geometries, a top level, the view.
        let mut s = Stream::default();
        let g: RtGeometry = [7, 16, 12, 30, 8, 4, 1, 2, 1, 0, 0, 36, 12];
        s.build_bottom(40, 0, 4096, 77, &[g, [9; 13]]);
        s.fix_place(RT_BOTTOM_HEAD + RT_GEOMETRY, RT_BOTTOM_HEAD + RT_GEOMETRY + 1, 0x5000, 64);
        s.build_top(41, 2, 512, (50, 128), (50, 64), 3);
        s.rt_view(41, None, [384, 256], [1.0, 2.0, 3.0, 4.0, 5.0, 6.0]);
        let w = s.words();
        assert_eq!(w[0], 29 | 32 << 16);
        assert_eq!(&w[1..6], &[40, 0, 4096, 2, 77]);
        assert_eq!(&w[6..19], &g);
        assert_eq!(s.fixups[0].fix, Fix::Place { handle: 19, offset: 20 }, "the second geometry's vertex buffer");
        assert_eq!(w[32], 30 | 9 << 16);
        assert_eq!(&w[33..41], &[41, 2, 512, 50, 128, 50, 64, 3]);
        assert_eq!(w[41], 31 | 8 << 16);
        assert_eq!(w[45], 384 | 256 << 32);
        assert_eq!(w[46], u64::from(1.0f32.to_bits()) | u64::from(2.0f32.to_bits()) << 32);
        // A decode pass: its source is title memory, fixed up as a build's buffers are.
        s.rt_decode(RtPass::Positions, (7, 48), (60, 256), 100, 8, 0, 77);
        s.fix_place(1, 2, 0x6000, 832);
        let w = s.words();
        assert_eq!(w[49], 32 | 10 << 16);
        assert_eq!(&w[50..59], &[1, 7, 48, 60, 256, 100, 8, 0, 77]);
        assert_eq!(s.fixups[1].fix, Fix::Place { handle: 51, offset: 52 }, "the pass's source");
    }
}
