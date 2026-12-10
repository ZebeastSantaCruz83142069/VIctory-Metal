//! mac (`VICTORY_METAL_RT=1`): the title's descriptions of its
//! ray-tracing structures as its calls into the console's builder give them (`crate::bvh`),
//! read at the call into what the Metal backend builds (`crate::metal::rt`).
//!
//! Ported: [`header`], [`describe`], [`geometry`], [`job`], [`built`], [`rehydrated`],
//! [`copied`], [`Refusal`] and the counters. Notes:
//!
//! - A description is not D3D12's, with host addresses of the layer's copies of title
//!   memory. A description keeps the title's addresses and formats: title memory is the
//!   GPU's on this path, and the Metal side turns an address into a buffer and an offset when
//!   the build is recorded.
//! - A top level's instance descriptions are read on the CPU at the call (not in
//!   a compute pass): Metal's instances name a bottom level by resource ID, written where the
//!   instance records are made.
//! - The console's packed indices (index format 53) and quantised positions (vertex format
//!   16) are decoded ahead of the build by passes of the layer's (the roadmap's
//!   Stage 2; `crate::metal::rt`): [`geometry`] sizes the packed buffer with the rule
//!   (`crate::bvh::packed_indices`) and checks that the positions' header, the 32 bytes
//!   before the vertex buffer, can be read. With `VICTORY_METAL_RT_DECODE=0` such a geometry
//!   refuses its bottom level, counted by format ([`Refusal::Packed`],
//!   [`Refusal::Quantised`]), as the roadmap's Stage 1 did.
//! - The update flag is read and counted, and the structure is built in full.
//! - The console's builder still runs (the *beside* mode), so nothing here answers the title:
//!   no prebuild sizes, no compacted sizes, no placement in the title's structure memory.

use std::sync::atomic::{AtomicU64, Ordering};

/// The title's calls: prebuild, build, rehydrate, copy.
pub(crate) const C_CALL_PREBUILDS: usize = 0;
pub(crate) const C_CALL_BUILDS: usize = 1;
pub(crate) const C_CALL_REHYDRATES: usize = 2;
pub(crate) const C_CALL_COPIES: usize = 3;
/// Structures recorded for Metal: bottom levels and top levels (of builds and rehydrates).
pub(crate) const C_BOTTOMS: usize = 4;
pub(crate) const C_TOPS: usize = 5;
/// Of them: asked as updates (flag 0x20) and built in full, and of rehydrate calls.
pub(crate) const C_UPDATES: usize = 6;
pub(crate) const C_REHYDRATES: usize = 7;
/// Copies that share their source's structure; copies whose source has none; copies of a
/// mode other than clone and compact (shared as a clone).
pub(crate) const C_COPIES: usize = 8;
pub(crate) const C_COPY_WITHOUT: usize = 9;
pub(crate) const C_COPY_OTHER_MODE: usize = 10;
/// Calls on a list that is not recording; structures the device made no object or buffer for.
pub(crate) const C_NO_LIST: usize = 11;
pub(crate) const C_NO_MEMORY: usize = 12;
/// Geometry transforms copied at the call.
pub(crate) const C_TRANSFORMS: usize = 13;
/// Bottom levels with no triangle (the stand-in is named in their place).
pub(crate) const C_EMPTY: usize = 14;
/// Instances written; of them naming no built bottom level, and naming none at all (null).
pub(crate) const C_INSTANCES: usize = 15;
pub(crate) const C_UNBUILT: usize = 16;
pub(crate) const C_NULL: usize = 17;
/// Prebuilds with a stream description (the console's, of a dehydrated structure).
pub(crate) const C_PREBUILD_STREAM: usize = 18;
/// Metal structure objects made, and builds into an object that stood at the address.
pub(crate) const C_MADE: usize = 19;
pub(crate) const C_IN_PLACE: usize = 20;
/// Triangles of the bottom levels recorded.
pub(crate) const C_TRIANGLES: usize = 21;
/// Structures taken out of the table because a build at their address was refused.
pub(crate) const C_ENDED: usize = 22;
/// Packed index buffers decoded.
pub(crate) const C_DECODED: usize = 23;
/// Geometries whose quantised positions were decoded, and their vertices.
pub(crate) const C_POSITIONS: usize = 24;
pub(crate) const C_POSITION_VERTICES: usize = 25;
/// Builds refused, by why ([`Refusal::ALL`]).
pub(crate) const C_REFUSED: usize = 26;
/// Prebuilds of inputs a build would refuse, by why.
pub(crate) const C_PREBUILD_REFUSED: usize = C_REFUSED + Refusal::ALL.len();
const COUNTERS: usize = C_PREBUILD_REFUSED + Refusal::ALL.len();

/// The counts since the start.
pub(crate) static C: [AtomicU64; COUNTERS] = [const { AtomicU64::new(0) }; COUNTERS];

/// Adds `n` to count `what`.
pub(crate) fn count(what: usize, n: u64) {
    C[what].fetch_add(n, Ordering::Relaxed);
}

/// The counts now.
pub(crate) fn counts() -> [u64; COUNTERS] {
    std::array::from_fn(|i| C[i].load(Ordering::Relaxed))
}

/// Why a structure gets no Metal structure. Those [`header`] and [`describe`] find (a format,
/// a stride, procedural, the layout, a description that cannot be read) are of the description
/// alone; the others only a build's buffers show.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum Refusal {
    VertexFormat,
    IndexFormat,
    /// A stride that is not a multiple of the vertex format's component (the description), or
    /// a buffer's place that is not on its element's size (the build).
    Alignment,
    /// A vertex or index buffer no wrap of title memory holds.
    NoCopy,
    Procedural,
    /// Descriptions through an array of pointers.
    Layout,
    /// A description that cannot be read.
    Unreadable,
    /// Vertex format 16 whose header (the 32 bytes before the vertex buffer) is not readable
    /// title memory.
    Header,
    /// mac: a geometry with the console's packed indices (index format 53), with the decode
    /// passes off (`VICTORY_METAL_RT_DECODE=0`).
    Packed,
    /// mac: a geometry with the console's quantised positions (vertex format 16), with the
    /// decode passes off (`VICTORY_METAL_RT_DECODE=0`).
    Quantised,
    /// mac: more geometries in a bottom level, or instances in a top level, than one build
    /// command or one read at the call takes ([`MOST_GEOMETRIES`], [`MOST_INSTANCES`]).
    TooMany,
}

impl Refusal {
    pub(crate) const ALL: [Refusal; 11] = [
        Refusal::VertexFormat,
        Refusal::IndexFormat,
        Refusal::Alignment,
        Refusal::NoCopy,
        Refusal::Procedural,
        Refusal::Layout,
        Refusal::Unreadable,
        Refusal::Header,
        Refusal::Packed,
        Refusal::Quantised,
        Refusal::TooMany,
    ];

    pub(crate) fn name(self) -> &'static str {
        match self {
            Refusal::VertexFormat => "vertex format",
            Refusal::IndexFormat => "index format",
            Refusal::Alignment => "alignment",
            Refusal::NoCopy => "no wrap",
            Refusal::Procedural => "procedural",
            Refusal::Layout => "array of pointers",
            Refusal::Unreadable => "unreadable",
            Refusal::Header => "format 16 header",
            Refusal::Packed => "index format 53",
            Refusal::Quantised => "vertex format 16",
            Refusal::TooMany => "too many",
        }
    }

    fn index(self) -> usize {
        Refusal::ALL.iter().position(|r| *r == self).unwrap_or(0)
    }

    /// A build refused.
    pub(crate) fn count(self) {
        count(C_REFUSED + self.index(), 1);
    }

    /// A prebuild of inputs a build would refuse.
    fn prebuild(self) {
        count(C_PREBUILD_REFUSED + self.index(), 1);
    }
}

/// Reads a `T` of title memory at `at` (any title address); None if it is not readable.
pub(crate) fn read<T: Copy + Default>(at: u64) -> Option<T> {
    if at == 0 {
        return None;
    }
    let mut v = T::default();
    // SAFETY: `v` is plain data of that many bytes.
    let bytes = unsafe { std::slice::from_raw_parts_mut((&raw mut v).cast::<u8>(), size_of::<T>()) };
    crate::host::read_into(at as *const u8, bytes).then_some(v)
}

/// The bytes of one component of a vertex format the builder takes, by DXGI number.
pub(crate) fn component(format: u32) -> Option<u64> {
    match format {
        6 | 16 | 24 => Some(4),
        10 | 34 | 13 | 37 | 11 | 35 => Some(2),
        28 | 31 | 49 | 51 => Some(1),
        _ => None,
    }
}

/// The bytes of one vertex of a format [`component`] takes.
pub(crate) fn vertex_bytes(format: u32) -> u64 {
    match format {
        6 => 12,
        16 | 10 | 13 | 11 => 8,
        34 | 37 | 35 | 24 | 28 | 31 => 4,
        _ => 2,
    }
}

/// Bytes of vertex format 16's header before the vertex buffer: the
/// offset (3 floats), a mode dword, the scale (3 floats), a dword.
pub(crate) const HEADER: u64 = 32;

/// Geometries of one bottom level at most: one build command holds them (a command is at
/// most 65,535 words, thirteen a geometry). D3D12 takes 65,536.
pub(crate) const MOST_GEOMETRIES: u32 = 5000;

/// Instances of one top level at most (64 MiB of descriptions read at the call).
pub(crate) const MOST_INSTANCES: u32 = 1 << 20;

/// The 24-byte D3D12 inputs at `at` (type, flags, count, layout, pointer): the level, the
/// D3D12 build flags (the title's bits above them dropped), the count, the title address of
/// the instance or geometry descriptions. A layout other than an array is refused (with
/// descriptions to read).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct Header {
    pub(crate) top: bool,
    pub(crate) flags: u32,
    pub(crate) count: u32,
    pub(crate) descs: u64,
}

pub(crate) fn header(at: u64) -> Result<Header, Refusal> {
    let (Some(kind), Some(flags), Some(count), Some(layout), Some(descs)) =
        (read::<u32>(at), read::<u32>(at + 4), read::<u32>(at + 8), read::<u32>(at + 12), read::<u64>(at + 16))
    else {
        return Err(Refusal::Unreadable);
    };
    if count > 0 && layout != 0 {
        return Err(Refusal::Layout);
    }
    Ok(Header { top: kind == 0, flags: flags & 0x3F, count, descs })
}

/// A geometry description from its 56 bytes alone ([`describe`]): the D3D12 geometry flags
/// (the low two bits: opaque, no duplicate any-hit), the title's index and vertex formats, the
/// description's transform field (a title address, or 0), index and vertex counts, index and
/// vertex buffers (title addresses), stride (the low 15 bits), corner swap (stride bit 15).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct Described {
    pub(crate) flags: u32,
    pub(crate) index_format: u32,
    pub(crate) vertex_format: u32,
    pub(crate) transform: u64,
    pub(crate) indices: u32,
    pub(crate) vertices: u32,
    pub(crate) ib: u64,
    pub(crate) vb: u64,
    pub(crate) stride: u64,
    pub(crate) swap: bool,
}

/// The geometry description (56 bytes: type, flags, transform, index format, vertex format,
/// index count, vertex count, index buffer, vertex buffer, stride) at `g`, reading no buffer.
/// Refused: a procedural geometry, a vertex format the builder does not take, a stride that
/// is not a multiple of the format's component, an index format other than none, 57 (16-bit),
/// 42 (32-bit) and 53 (the console's packed one). No D3D12 description is made here: no
/// Metal call needs one before the build.
pub(crate) fn describe(g: u64) -> Result<Described, Refusal> {
    let r = |at: u64| read::<u32>(at).ok_or(Refusal::Unreadable);
    let r64 = |at: u64| read::<u64>(at).ok_or(Refusal::Unreadable);
    if r(g)? != 0 {
        return Err(Refusal::Procedural);
    }
    let flags = r(g + 4)?;
    let transform = r64(g + 8)?;
    let (index_format, vertex_format) = (r(g + 16)?, r(g + 20)?);
    let (indices, vertices) = (r(g + 24)?, r(g + 28)?);
    let (ib, vb) = (r64(g + 32)?, r64(g + 40)?);
    let stride_word = r64(g + 48)?;
    // The console's stride is the low 15 bits; bit 15 swaps corners 0 and 2 of a packed
    // index buffer's triangles.
    let stride = stride_word & 0x7FFF;
    let swap = stride_word & 0x8000 != 0;
    let comp = component(vertex_format).ok_or(Refusal::VertexFormat)?;
    if vertices > 0 && stride % comp != 0 {
        return Err(Refusal::Alignment);
    }
    if !matches!(index_format, 0 | 57 | 42 | 53) {
        return Err(Refusal::IndexFormat);
    }
    Ok(Described { flags: flags & 3, index_format, vertex_format, transform, indices, vertices, ib, vb, stride, swap })
}

/// One geometry of a bottom level as the Metal backend builds it: its description, the bytes
/// of its vertex and index buffers the build reads, and its transform (the title address and
/// the 48 bytes there at the call). Packed indices (index format 53) are decoded ahead of the
/// build, and so are quantised positions (vertex format 16): the description holds each
/// pass's source and numbers,
/// `index_len` is the packed buffer's bytes, and the positions' header is the [`HEADER`]
/// bytes before `vertex_len`'s.
#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) struct Geometry {
    pub(crate) described: Described,
    /// From the vertex buffer's address: the last vertex's end.
    pub(crate) vertex_len: u64,
    /// From the index buffer's address; 0 without indices. Packed indices: the bytes of the
    /// packed buffer (`crate::bvh::packed_indices`).
    pub(crate) index_len: u64,
    /// The title writes a transform only where it makes the record that holds it, before it
    /// hands the record to the call: its bytes at the call are the
    /// build's.
    pub(crate) transform: Option<(u64, [u32; 12])>,
}

impl Geometry {
    /// Its triangles: none without vertices, else a third of its
    /// indices, or of its vertices where it has no index buffer.
    pub(crate) fn triangles(&self) -> u32 {
        let d = &self.described;
        if d.vertices == 0 || d.vb == 0 {
            0
        } else if d.index_format == 0 {
            d.vertices / 3
        } else {
            d.indices / 3
        }
    }
}

/// The geometry description at `g` with what a build needs of it ([`describe`], the lengths
/// of its buffers, its transform's bytes now), with the decode passes as their switch has
/// them.
pub(crate) fn geometry(g: u64) -> Result<Geometry, Refusal> {
    geometry_with(g, crate::mac_switches::metal_rt_decode())
}

/// [`geometry`]. `decode`: packed indices are sized for their decode pass and the header of
/// quantised positions is read (one that cannot be read refuses the
/// geometry). Without it either format refuses it: packed indices first, so a geometry with
/// both counts as packed.
pub(crate) fn geometry_with(g: u64, decode: bool) -> Result<Geometry, Refusal> {
    let described = describe(g)?;
    if described.index_format == 53 && !decode {
        return Err(Refusal::Packed);
    }
    if described.vertex_format == 16 {
        if !decode {
            return Err(Refusal::Quantised);
        }
        // Its header, before the vertex buffer, is read by the pass with the vertices; it must
        // be readable title memory.
        if described.vertices > 0 {
            let header = described.vb.checked_sub(HEADER).ok_or(Refusal::Header)?;
            read::<[u32; 8]>(header).ok_or(Refusal::Header)?;
        }
    }
    // The title's bytes now: it wrote them before the call and does not again while the
    // record is in use.
    let transform = if described.transform != 0 {
        Some((described.transform, read::<[u32; 12]>(described.transform).ok_or(Refusal::Unreadable)?))
    } else {
        None
    };
    let vertex_len = if described.vertices > 0 {
        u64::from(described.vertices - 1) * described.stride + vertex_bytes(described.vertex_format)
    } else {
        0
    };
    let index_len = match described.index_format {
        57 => u64::from(described.indices) * 2,
        42 => u64::from(described.indices) * 4,
        53 => match crate::bvh::packed_indices(described.ib) {
            0 => return Err(Refusal::Unreadable),
            len => len,
        },
        _ => 0,
    };
    Ok(Geometry { described, vertex_len, index_len, transform })
}

/// One structure of a call, as the Metal backend builds it.
#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) struct Job {
    /// The title address the console's structure is built at: the structure's name.
    pub(crate) dest: u64,
    pub(crate) top: bool,
    /// D3D12's build flags (0x20: an update).
    pub(crate) flags: u32,
    pub(crate) count: u32,
    /// Bottom level: its geometries, in the title's order (a geometry's index is its place).
    pub(crate) geometries: Vec<Geometry>,
    /// Top level: the title's 64-byte instance descriptions as read at the call (transform,
    /// ID and mask, contribution and flags, the bottom level's title address), in the title's
    /// order. Title memory holds them as the CPU wrote them, which is what the build reads.
    pub(crate) instances: Vec<[u32; 16]>,
}

/// The structure the 24-byte inputs at `inputs` describe, to be named `dest`; refused by why
/// (the caller counts it and ends what stood at `dest`).
pub(crate) fn job(dest: u64, inputs: u64) -> Result<Job, Refusal> {
    let Header { top, flags, count, descs: at } = header(inputs)?;
    let mut job = Job { dest, top, flags, count, geometries: Vec::new(), instances: Vec::new() };
    if count == 0 {
        return Ok(job);
    }
    if top {
        if count > MOST_INSTANCES {
            return Err(Refusal::TooMany);
        }
        let mut d = vec![[0u32; 16]; count as usize];
        // SAFETY: plain data of that many bytes.
        let bytes = unsafe { std::slice::from_raw_parts_mut(d.as_mut_ptr().cast::<u8>(), d.len() * 64) };
        if at == 0 || !crate::host::read_into(at as *const u8, bytes) {
            return Err(Refusal::Unreadable);
        }
        job.instances = d;
        return Ok(job);
    }
    if count > MOST_GEOMETRIES {
        return Err(Refusal::TooMany);
    }
    for i in 0..u64::from(count) {
        job.geometries.push(geometry(at + i * 56)?);
    }
    Ok(job)
}

/// The jobs of `count` descriptions `step` bytes apart at `descs`: a destination at +0, the
/// inputs at +8. A refused one is counted and ends the structure at its destination.
fn jobs(count: u32, descs: *const u8, step: u64) -> Vec<Job> {
    let mut jobs = Vec::new();
    for i in 0..u64::from(count.min(4096)) {
        let d = descs as u64 + i * step;
        let Some(dest) = read::<u64>(d).filter(|&a| a != 0) else { continue };
        match job(dest, d + 8) {
            Ok(mut job) => {
                // An update (0x20) from another structure than the destination's own (a build's source is at
                // +0x20 of its 80 bytes) is no update where it stands: built in full.
                if step == 80 && job.flags & 0x20 != 0 && read::<u64>(d + 0x20).is_some_and(|source| source != 0 && source != dest) {
                    crate::rt::count(C_UPDATES, 1);
                    job.flags &= !0x20;
                }
                jobs.push(job)
            }
            Err(r) => {
                r.count();
                crate::metal::rt::ended(dest);
            }
        }
    }
    jobs
}

/// Beside the DLL's `BuildRaytracingAccelerationStructureBatched2X(list, count, descs)`:
/// `count` descriptions of 80 bytes (destination at +0, inputs at +8, scratch at +0x28, then
/// the post-build asks, which the console answers). Each is built as a Metal structure, in
/// the order of the call, on the list the title names.
pub(crate) fn built(list: usize, n: u32, descs: *const u8) {
    count_call(C_CALL_BUILDS);
    let mut jobs = jobs(n, descs, 80);
    // `VICTORY_METAL_RT=only`: the DLL does not answer the title's asks for a compacted size; the layer does,
    // for every description of the call, built or not: (the structure's name, where the answer goes).
    let asks: Vec<(u64, u64)> = if crate::mac_switches::metal_rt_only() {
        (0..u64::from(n.min(4096)))
            .flat_map(|i| {
                let d = descs as u64 + i * 80;
                let dest = read::<u64>(d).unwrap_or(0);
                post_asks(d).into_iter().map(move |ask| (dest, ask))
            })
            .collect()
    } else {
        Vec::new()
    };
    for job in &mut jobs {
        if job.flags & 0x20 != 0 && (job.top || !crate::metal::rt::refit_on()) {
            // An update is built in full, but a bottom level's under `VICTORY_METAL_RT_REFIT`, which
            // `crate::metal::rt` refits where it can.
            count(C_UPDATES, 1);
            job.flags &= !0x20;
        }
    }
    crate::metal::rt::record(list, jobs, false, asks);
}

/// Beside the DLL's `RehydrateRaytracingAccelerationStructureBatched2X(list, count, descs,
/// cpu)`: `count` descriptions of 48 bytes (destination at +0, inputs at +8); full builds
/// from the descriptions' inputs (the Metal build does not read the dehydrated
/// source).
pub(crate) fn rehydrated(list: usize, count: u32, descs: *const u8) {
    count_call(C_CALL_REHYDRATES);
    let mut jobs = jobs(count, descs, 48);
    for job in &mut jobs {
        job.flags &= !0x20;
    }
    crate::metal::rt::record(list, jobs, true, Vec::new());
}

/// Beside the DLL's `CopyRaytracingAccelerationStructure(list, dest, source, mode)`. The
/// host structure is not cloned or compacted into the destination's range: the destination
/// names the source's Metal structure too (an object, shared until either address is built
/// at again): Stage 3 makes real copies and compactions. A mode other than clone (0) and
/// compact (1) is said once and shared as a clone.
pub(crate) fn copied(list: usize, dest: u64, source: u64, mode: u32) {
    count_call(C_CALL_COPIES);
    if mode > 1 {
        count(C_COPY_OTHER_MODE, 1);
        static SAID: std::sync::Mutex<Vec<u32>> = std::sync::Mutex::new(Vec::new());
        let mut said = SAID.lock().unwrap_or_else(|e| e.into_inner());
        if !said.contains(&mode) {
            said.push(mode);
            tracing::warn!(mode, "metal rt: a structure copy of a mode other than clone and compact; shared as a clone");
        }
    }
    crate::metal::rt::copied(list, dest, source, mode == 1);
}

/// Beside the DLL's `GetRaytracingAccelerationStructurePrebuildInfo(inputs, stream, info)`:
/// the DLL has answered; the inputs are read as a build's would be, and those a build would
/// refuse are counted by why (no buffer is read, so only what [`header`] and [`describe`]
/// find, and the two console formats).
pub(crate) fn prebuild_seen(inputs: u64, stream: u64) {
    count_call(C_CALL_PREBUILDS);
    if stream != 0 {
        count(C_PREBUILD_STREAM, 1);
    }
    let seen = header(inputs).and_then(|h| {
        if h.top {
            return Ok(());
        }
        for i in 0..u64::from(h.count.min(MOST_GEOMETRIES)) {
            let d = describe(h.descs + i * 56)?;
            if d.index_format == 53 && !crate::mac_switches::metal_rt_decode() {
                return Err(Refusal::Packed);
            }
            if d.vertex_format == 16 && !crate::mac_switches::metal_rt_decode() {
                return Err(Refusal::Quantised);
            }
        }
        Ok(())
    });
    if let Err(r) = seen {
        r.prebuild();
    }
}

/// The Metal sizes (result, scratch, update scratch) of the 24-byte inputs at `inputs`, from
/// their descriptions alone as a prebuild has them (no buffer is read): a bottom level's
/// geometries by format, stride and triangle count, the console's two formats as their decode
/// leaves them; a top level by its instance count. Refused by why.
fn metal_sizes(inputs: u64) -> Result<[u64; 3], Refusal> {
    let h = header(inputs)?;
    if h.top {
        if h.count > MOST_INSTANCES {
            return Err(Refusal::TooMany);
        }
        return crate::metal::rt::prebuild_sizes(true, h.flags, h.count, &[]).ok_or(Refusal::NoCopy);
    }
    if h.count > MOST_GEOMETRIES {
        return Err(Refusal::TooMany);
    }
    let mut described = Vec::with_capacity(h.count as usize);
    for i in 0..u64::from(h.count) {
        let d = describe(h.descs + i * 56)?;
        if (d.index_format == 53 || d.vertex_format == 16) && !crate::mac_switches::metal_rt_decode() {
            return Err(if d.index_format == 53 { Refusal::Packed } else { Refusal::Quantised });
        }
        described.push(d);
    }
    crate::metal::rt::prebuild_sizes(false, h.flags, h.count, &described).ok_or(Refusal::NoCopy)
}

/// `VICTORY_METAL_RT=only`: in place of the DLL's
/// `GetRaytracingAccelerationStructurePrebuildInfo(inputs, stream, info)`: the sizes the title is
/// told, Metal's; 0 for inputs the layer does not build (counted by why), which the title takes
/// as no structure. A scratch of 0 is the title's word for no structure as much as a result of
/// 0: it is told 256 bytes at least for one that is built.
pub(crate) fn prebuild(inputs: u64, stream: u64) -> [u64; 3] {
    count_call(C_CALL_PREBUILDS);
    if stream != 0 {
        count(C_PREBUILD_STREAM, 1);
    }
    match metal_sizes(inputs) {
        Ok([result, scratch, update]) => {
            PREBUILT[1].fetch_add(result, std::sync::atomic::Ordering::Relaxed);
            [result, if result > 0 { scratch.max(256) } else { scratch }, update]
        }
        Err(r) => {
            r.prebuild();
            [0; 3]
        }
    }
}

/// Result bytes told at prebuilds since the start: the console builder's (beside it, under
/// `VICTORY_METAL_RT_SIZES`) and Metal's (that switch, or `only`); prebuilds compared.
pub(crate) static PREBUILT: [std::sync::atomic::AtomicU64; 3] = [const { std::sync::atomic::AtomicU64::new(0) }; 3];

/// `VICTORY_METAL_RT_SIZES`: the console builder answered `console` for `inputs`; Metal's sizes
/// of them are added beside.
pub(crate) fn prebuild_compared(inputs: u64, console: [u64; 3]) {
    if let Ok(metal) = metal_sizes(inputs) {
        use std::sync::atomic::Ordering::Relaxed;
        PREBUILT[0].fetch_add(console[0], Relaxed);
        PREBUILT[1].fetch_add(metal[0], Relaxed);
        PREBUILT[2].fetch_add(1, Relaxed);
    }
}

/// The compacted-size asks of the 80-byte build description at `d`: its
/// post-build descriptions (count at +0x30, pointer at +0x38; each D3D12's 16 bytes, the
/// destination then the info type; 0 is the compacted size). Asks of another type are counted
/// and not answered.
fn post_asks(d: u64) -> Vec<u64> {
    let (Some(n), Some(at)) = (read::<u32>(d + 0x30), read::<u64>(d + 0x38)) else { return Vec::new() };
    let mut asks = Vec::new();
    for p in 0..u64::from(n.min(16)) {
        let (Some(dest), Some(kind)) = (read::<u64>(at + p * 16), read::<u32>(at + p * 16 + 8)) else { continue };
        if dest == 0 {
            continue;
        }
        if kind == 0 {
            asks.push(dest);
        } else {
            crate::metal::rt::ask_of_another_type(kind);
        }
    }
    asks
}

fn count_call(what: usize) {
    count(what, 1);
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The 24 bytes of D3D12 inputs.
    fn inputs(kind: u32, flags: u32, count: u32, layout: u32, descs: u64) -> Vec<u8> {
        let mut b = Vec::new();
        for w in [kind, flags, count, layout] {
            b.extend(w.to_le_bytes());
        }
        b.extend(descs.to_le_bytes());
        b
    }

    /// The 56 bytes of a geometry description.
    #[allow(clippy::too_many_arguments)]
    fn desc(kind: u32, flags: u32, transform: u64, formats: (u32, u32), counts: (u32, u32), ib: u64, vb: u64, stride: u64) -> Vec<u8> {
        let mut b = Vec::new();
        b.extend(kind.to_le_bytes());
        b.extend(flags.to_le_bytes());
        b.extend(transform.to_le_bytes());
        for w in [formats.0, formats.1, counts.0, counts.1] {
            b.extend(w.to_le_bytes());
        }
        for q in [ib, vb, stride] {
            b.extend(q.to_le_bytes());
        }
        assert_eq!(b.len(), 56);
        b
    }

    fn at(bytes: &[u8]) -> u64 {
        bytes.as_ptr() as u64
    }

    #[test]
    fn inputs_give_the_level_the_d3d12_flags_the_count_and_the_descriptions() {
        let b = inputs(0, 0x1_0024, 7, 0, 0x1234_5678_9000);
        assert_eq!(header(at(&b)), Ok(Header { top: true, flags: 0x24, count: 7, descs: 0x1234_5678_9000 }));
        let b = inputs(1, 2, 3, 0, 0x40);
        assert_eq!(header(at(&b)), Ok(Header { top: false, flags: 2, count: 3, descs: 0x40 }));
        // An array of pointers is refused where there are descriptions to read.
        let b = inputs(1, 0, 3, 1, 0x40);
        assert_eq!(header(at(&b)), Err(Refusal::Layout));
        let b = inputs(1, 0, 0, 1, 0);
        assert!(header(at(&b)).is_ok());
        assert_eq!(header(0), Err(Refusal::Unreadable));
        // An address nothing is mapped at.
        assert_eq!(header(0x10), Err(Refusal::Unreadable));
    }

    #[test]
    fn every_vertex_format_the_builder_takes_is_described_with_its_sizes() {
        // (DXGI number, bytes of a component, bytes of a vertex)
        let formats = [
            (6, 4, 12),
            (24, 4, 4),
            (10, 2, 8),
            (34, 2, 4),
            (13, 2, 8),
            (37, 2, 4),
            (11, 2, 8),
            (35, 2, 4),
            (28, 1, 4),
            (31, 1, 4),
            (49, 1, 2),
            (51, 1, 2),
            (16, 4, 8),
        ];
        for (format, comp, bytes) in formats {
            assert_eq!(component(format), Some(comp), "format {format}");
            assert_eq!(vertex_bytes(format), bytes, "format {format}");
            let stride = bytes + 4 * comp;
            let b = desc(0, 1, 0, (57, format), (30, 100), 0x1000, 0x2000, stride);
            let d = describe(at(&b)).unwrap_or_else(|r| panic!("format {format}: {r:?}"));
            assert_eq!((d.vertex_format, d.index_format, d.indices, d.vertices), (format, 57, 30, 100));
            assert_eq!((d.ib, d.vb, d.stride, d.swap, d.flags), (0x1000, 0x2000, stride, false, 1));
            // A stride off the component's size is refused, but not with no vertex to read.
            if comp > 1 {
                let b = desc(0, 0, 0, (57, format), (30, 100), 0x1000, 0x2000, stride + 1);
                assert_eq!(describe(at(&b)), Err(Refusal::Alignment), "format {format}");
                let b = desc(0, 0, 0, (57, format), (0, 0), 0, 0, stride + 1);
                assert!(describe(at(&b)).is_ok(), "format {format}");
            }
        }
        // Formats the builder does not take: a single float, a depth format, none.
        for format in [41, 40, 0, 2] {
            let b = desc(0, 0, 0, (57, format), (30, 100), 0x1000, 0x2000, 12);
            assert_eq!(describe(at(&b)), Err(Refusal::VertexFormat), "format {format}");
        }
    }

    #[test]
    fn every_index_format_is_described_and_others_are_refused() {
        for format in [0, 57, 42, 53] {
            let b = desc(0, 0, 0, (format, 6), (30, 100), 0x1000, 0x2000, 12);
            assert_eq!(describe(at(&b)).map(|d| d.index_format), Ok(format));
        }
        for format in [1, 41, 56, 62] {
            let b = desc(0, 0, 0, (format, 6), (30, 100), 0x1000, 0x2000, 12);
            assert_eq!(describe(at(&b)), Err(Refusal::IndexFormat), "format {format}");
        }
    }

    #[test]
    fn the_strides_bit_15_is_the_corner_swap_and_not_part_of_the_stride() {
        let b = desc(0, 0, 0, (53, 6), (30, 100), 0x1000, 0x2000, 0x8000 | 24);
        let d = describe(at(&b)).expect("described");
        assert_eq!((d.stride, d.swap), (24, true));
        let b = desc(0, 0, 0, (57, 6), (30, 100), 0x1000, 0x2000, 0x1_0000 | 24);
        let d = describe(at(&b)).expect("described");
        assert_eq!((d.stride, d.swap), (24, false), "bits above 15 are not the stride's");
    }

    #[test]
    fn the_geometry_flags_keep_d3d12s_two_bits() {
        let b = desc(0, 0xFFFF_FFFF, 0, (57, 6), (30, 100), 0x1000, 0x2000, 12);
        assert_eq!(describe(at(&b)).map(|d| d.flags), Ok(3));
    }

    #[test]
    fn a_procedural_geometry_is_refused() {
        let b = desc(1, 0, 0, (0, 0), (0, 0), 0, 0, 0);
        assert_eq!(describe(at(&b)), Err(Refusal::Procedural));
    }

    #[test]
    fn a_geometry_gives_the_bytes_the_build_reads_and_its_transform_as_it_is_now() {
        let transform: [f32; 12] = [1.0, 0.0, 0.0, 5.0, 0.0, 1.0, 0.0, 6.0, 0.0, 0.0, 1.0, 7.0];
        let b = desc(0, 1, transform.as_ptr() as u64, (57, 6), (30, 100), 0x1000, 0x2000, 20);
        let g = geometry(at(&b)).expect("a geometry");
        assert_eq!(g.vertex_len, 99 * 20 + 12);
        assert_eq!(g.index_len, 60);
        assert_eq!(g.triangles(), 10);
        let (address, bytes) = g.transform.expect("a transform");
        assert_eq!(address, transform.as_ptr() as u64);
        assert_eq!(bytes.map(f32::from_bits), transform);
        // 32-bit indices; no indices: a third of the vertices.
        let b = desc(0, 0, 0, (42, 10), (30, 100), 0x1000, 0x2000, 8);
        let g = geometry(at(&b)).expect("a geometry");
        assert_eq!((g.index_len, g.vertex_len, g.triangles(), g.transform), (120, 99 * 8 + 8, 10, None));
        let b = desc(0, 0, 0, (0, 6), (0, 100), 0, 0x2000, 12);
        let g = geometry(at(&b)).expect("a geometry");
        assert_eq!((g.index_len, g.triangles()), (0, 33));
        // No vertices: no triangle and nothing to read.
        let b = desc(0, 0, 0, (57, 6), (30, 0), 0x1000, 0, 12);
        let g = geometry(at(&b)).expect("a geometry");
        assert_eq!((g.vertex_len, g.triangles()), (0, 0));
        // A transform that cannot be read.
        let b = desc(0, 0, 0x10, (57, 6), (30, 100), 0x1000, 0x2000, 12);
        assert_eq!(geometry(at(&b)), Err(Refusal::Unreadable));
    }

    /// A packed index buffer's bytes: `blocks` block records with these index bases, `words`
    /// triangle dwords, and room for the indices the size rule counts.
    fn packed(bases: &[u32], words: u32) -> Vec<u32> {
        let mut b = vec![bases.len() as u32 | 0xABC0_0000, words, 0];
        for base in bases {
            b.extend([(base >> 16 & 1) << 14, base & 0xFFFF, 0, 0]);
        }
        b.extend(std::iter::repeat_n(0, words as usize));
        b
    }

    #[test]
    fn a_packed_index_buffer_is_sized_from_its_header_and_block_records() {
        // One block at 0: the header, its record, the triangle dwords, and a triangle's reach.
        let b = packed(&[0], 10);
        assert_eq!(crate::bvh::packed_indices(b.as_ptr() as u64), 12 + 16 + 40 + 260);
        // No block record to read: the furthest a record could place the indices.
        let b = packed(&[], 10);
        assert_eq!(crate::bvh::packed_indices(b.as_ptr() as u64), 12 + 40 + 2 * 0x1_FFFF + 260);
        // The furthest block's base, 17 bits of it: two bytes an index.
        let b = packed(&[0, 0x1_2345, 300], 7);
        assert_eq!(crate::bvh::packed_indices(b.as_ptr() as u64), 12 + 48 + 28 + 2 * 0x1_2345 + 260);
        // A header that cannot be read.
        assert_eq!(crate::bvh::packed_indices(0), 0);
        assert_eq!(crate::bvh::packed_indices(0x10), 0);
    }

    #[test]
    fn packed_indices_are_sized_for_their_decode_and_refused_by_format_without_it() {
        let ib = packed(&[0, 500], 10);
        let b = desc(0, 0, 0, (53, 6), (30, 100), ib.as_ptr() as u64, 0x2000, 0x8000 | 12);
        let g = geometry_with(at(&b), true).expect("a geometry");
        assert_eq!(g.index_len, 12 + 32 + 40 + 1000 + 260);
        assert_eq!((g.triangles(), g.described.swap, g.vertex_len), (10, true, 99 * 12 + 12));
        assert_eq!(geometry_with(at(&b), false), Err(Refusal::Packed));
        // A packed buffer whose header cannot be read.
        let b = desc(0, 0, 0, (53, 6), (30, 100), 0x10, 0x2000, 12);
        assert_eq!(geometry_with(at(&b), true), Err(Refusal::Unreadable));
    }

    #[test]
    fn quantised_positions_need_a_readable_header_and_are_refused_by_format_without_the_passes() {
        // 32 bytes of header, then 100 vertices 12 bytes apart.
        let memory = vec![0u32; 8 + 300];
        let vb = memory.as_ptr() as u64 + HEADER;
        let b = desc(0, 0, 0, (57, 16), (30, 100), 0x1000, vb, 12);
        let g = geometry_with(at(&b), true).expect("a geometry");
        assert_eq!((g.vertex_len, g.index_len, g.described.vertex_format), (99 * 12 + 8, 60, 16));
        assert_eq!(geometry_with(at(&b), false), Err(Refusal::Quantised));
        // No readable memory before the vertex buffer; a vertex buffer under 32.
        let b = desc(0, 0, 0, (57, 16), (30, 100), 0x1000, 0x2000, 8);
        assert_eq!(geometry_with(at(&b), true), Err(Refusal::Header));
        let b = desc(0, 0, 0, (57, 16), (30, 100), 0x1000, 16, 8);
        assert_eq!(geometry_with(at(&b), true), Err(Refusal::Header));
        // No vertex: no header is read.
        let b = desc(0, 0, 0, (57, 16), (30, 0), 0x1000, 0, 8);
        assert_eq!(geometry_with(at(&b), true).map(|g| g.triangles()), Ok(0));
        // With packed indices too the geometry counts as packed where the passes are off.
        let ib = packed(&[0], 10);
        let b = desc(0, 0, 0, (53, 16), (30, 100), ib.as_ptr() as u64, vb, 8);
        assert_eq!(geometry_with(at(&b), false), Err(Refusal::Packed));
        assert!(geometry_with(at(&b), true).is_ok());
    }

    #[test]
    fn a_bottom_level_job_holds_its_geometries_in_order_and_one_refusal_refuses_it() {
        let mut descs = desc(0, 1, 0, (57, 6), (6, 4), 0x1000, 0x2000, 12);
        descs.extend(desc(0, 0, 0, (42, 13), (12, 8), 0x3000, 0x4000, 8));
        let i = inputs(1, 0x20 | 4, 2, 0, at(&descs));
        let job = job(0xAA00, at(&i)).expect("a job");
        assert_eq!((job.dest, job.top, job.flags, job.count), (0xAA00, false, 0x24, 2));
        assert_eq!(job.geometries.len(), 2);
        assert_eq!(job.geometries[0].described.vb, 0x2000);
        assert_eq!(job.geometries[1].described.vertex_format, 13);
        assert!(job.instances.is_empty());
        // The second geometry procedural: the whole bottom level is refused.
        let mut descs = desc(0, 1, 0, (57, 6), (6, 4), 0x1000, 0x2000, 12);
        descs.extend(desc(1, 0, 0, (0, 0), (0, 0), 0, 0, 0));
        let i = inputs(1, 0, 2, 0, at(&descs));
        assert_eq!(super::job(0xAA00, at(&i)), Err(Refusal::Procedural));
        // An array of pointers.
        let i = inputs(1, 0, 2, 1, at(&descs));
        assert_eq!(super::job(0xAA00, at(&i)), Err(Refusal::Layout));
        // More geometries than a build command holds.
        let i = inputs(1, 0, MOST_GEOMETRIES + 1, 0, at(&descs));
        assert_eq!(super::job(0xAA00, at(&i)), Err(Refusal::TooMany));
        // No geometry: a job with nothing in it.
        let i = inputs(1, 0, 0, 0, 0);
        assert_eq!(super::job(0xAA00, at(&i)).map(|j| j.geometries.len()), Ok(0));
    }

    #[test]
    fn a_top_level_job_reads_its_instance_descriptions_at_the_call() {
        let mut instances = vec![[0u32; 16]; 3];
        for (i, d) in instances.iter_mut().enumerate() {
            d[3] = (10.0 * i as f32).to_bits();
            d[12] = 0x1100_0000 | (0x40 + i as u32);
            d[13] = 0x0400_0000 | (7 * i as u32);
            d[14] = 0xBB00 + 0x100 * i as u32;
        }
        let i = inputs(0, 0, 3, 0, instances.as_ptr() as u64);
        let job = job(0xCC00, at(&i)).expect("a job");
        assert!(job.top && job.geometries.is_empty());
        assert_eq!(job.instances, instances);
        // The title's array changed after the call: the job keeps what it read.
        instances[1][14] = 0;
        assert_eq!(job.instances[1][14], 0xBC00);
        // Descriptions that cannot be read.
        let i = inputs(0, 0, 3, 0, 0x10);
        assert_eq!(super::job(0xCC00, at(&i)), Err(Refusal::Unreadable));
        let i = inputs(0, 0, MOST_INSTANCES + 1, 0, instances.as_ptr() as u64);
        assert_eq!(super::job(0xCC00, at(&i)), Err(Refusal::TooMany));
    }

    #[test]
    fn refusals_have_one_counter_and_one_name_each() {
        let mut names: Vec<&str> = Refusal::ALL.iter().map(|r| r.name()).collect();
        names.sort_unstable();
        names.dedup();
        assert_eq!(names.len(), Refusal::ALL.len());
        for (i, r) in Refusal::ALL.iter().enumerate() {
            assert_eq!(r.index(), i);
        }
        let before = counts()[C_REFUSED + Refusal::Quantised.index()];
        Refusal::Quantised.count();
        assert_eq!(counts()[C_REFUSED + Refusal::Quantised.index()], before + 1);
    }
}
